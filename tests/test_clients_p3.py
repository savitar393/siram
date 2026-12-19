"""Tes Fase 3.2-3.3: klien OpenAI-compatible, pengaman konteks, penghitung token, dan helper server PEFT."""

from __future__ import annotations

import importlib.util
import json
import os
import subprocess
import sys
import tempfile
import threading
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Dict, List, Optional
from unittest import mock

from siram.generation import MockOllamaClient
from siram.generation.b5.server import finish_reason_for, prompt_truncation
from siram.generation.client import (
    ChatResult,
    GenerationError,
    OllamaClient,
    OpenAICompatClient,
    make_client,
    split_thinking,
)
from siram.generation.config import (
    DEFAULT_NUM_CTX,
    GenerationConfig,
    SamplingParams,
)
from siram.generation.runner import _resolve_context_limit, run_generation
from siram.generation.schema import CONTRACT_FIELDS, VALID_VERDICTS, contract_json_schema
from siram.generation.tokens import (
    DEFAULT_TOKENIZER,
    TokenCounter,
    TokenizerUnavailable,
    approximate_token_counter,
    load_token_counter,
    resolve_token_counter,
)
from siram.io_utils import read_jsonl

ROOT = Path(__file__).resolve().parents[1]
BENCHMARK = ROOT / "data" / "benchmark_v1_1"
needs_benchmark = unittest.skipUnless((BENCHMARK / "qrels.jsonl").exists(), "benchmark v1.1 tidak ada")


class FakeServer:
    """Server HTTP lokal yang menyimpan permintaan dan menjawab sesuai skrip."""

    def __init__(self, routes: Dict[str, Any]) -> None:
        self.routes = routes  # "METHOD /path" -> dict | list[dict|(status, dict)] | callable
        self.requests: List[Dict[str, Any]] = []
        outer = self

        class Handler(BaseHTTPRequestHandler):
            def _handle(self, method: str) -> None:
                length = int(self.headers.get("Content-Length") or 0)
                body = json.loads(self.rfile.read(length).decode("utf-8")) if length else None
                outer.requests.append(
                    {"method": method, "path": self.path, "body": body, "auth": self.headers.get("Authorization")}
                )
                route = outer.routes.get(f"{method} {self.path}")
                if route is None:
                    self.send_response(404)
                    self.end_headers()
                    self.wfile.write(b'{"error": "not found"}')
                    return
                if isinstance(route, list):
                    route = route.pop(0) if len(route) > 1 else route[0]
                status, payload = (route if isinstance(route, tuple) else (200, route))
                if callable(payload):
                    payload = payload(body)
                data = json.dumps(payload).encode("utf-8")
                self.send_response(status)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

            def do_GET(self) -> None:  # noqa: N802
                self._handle("GET")

            def do_POST(self) -> None:  # noqa: N802
                self._handle("POST")

            def log_message(self, *args: Any) -> None:
                return

        self.httpd = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.thread = threading.Thread(target=self.httpd.serve_forever, daemon=True)

    def __enter__(self) -> "FakeServer":
        self.thread.start()
        return self

    def __exit__(self, *exc: Any) -> None:
        self.httpd.shutdown()
        self.httpd.server_close()

    @property
    def url(self) -> str:
        return f"http://127.0.0.1:{self.httpd.server_address[1]}"


def completion(content: str = '{"answer": "x"}', finish: str = "stop", prompt: int = 120, completion_tokens: int = 7, **message) -> Dict[str, Any]:
    return {
        "id": "cmpl-1", "model": "qwen3",
        "choices": [{"index": 0, "message": {"role": "assistant", "content": content, **message}, "finish_reason": finish}],
        "usage": {"prompt_tokens": prompt, "completion_tokens": completion_tokens, "total_tokens": prompt + completion_tokens},
    }


MODELS = {"object": "list", "data": [{"id": "qwen3", "root": "Qwen/Qwen3-1.7B", "max_model_len": 12288}]}
MSGS = [{"role": "system", "content": "s"}, {"role": "user", "content": "q"}]
OPTS = {"temperature": 0.2, "top_p": 0.95, "top_k": 20, "repeat_penalty": 1.0, "num_ctx": 12288, "num_predict": 768, "seed": 7}


class OpenAICompatPayloadTest(unittest.TestCase):
    def payload(self, client: Optional[OpenAICompatClient] = None, **kwargs):
        client = client or OpenAICompatClient()
        args = {"messages": MSGS, "options": OPTS, "json_mode": True, "think": False, "model": "qwen3"}
        args.update(kwargs)
        return client.build_payload(**args)

    def test_ollama_style_options_are_mapped(self) -> None:
        payload = self.payload()
        self.assertEqual(
            (payload["temperature"], payload["top_p"], payload["max_tokens"], payload["seed"], payload["top_k"]),
            (0.2, 0.95, 768, 7, 20),
        )
        self.assertEqual(payload["chat_template_kwargs"], {"enable_thinking": False})
        self.assertEqual(payload["response_format"], {"type": "json_object"})
        self.assertFalse(payload["stream"])

    def test_server_side_settings_are_never_sent(self) -> None:
        payload = self.payload()
        for key in ("num_ctx", "keep_alive", "num_predict", "repeat_penalty"):
            self.assertNotIn(key, payload)

    def test_repetition_penalty_only_when_not_neutral(self) -> None:
        self.assertNotIn("repetition_penalty", self.payload())
        opts = dict(OPTS, repeat_penalty=1.1)
        self.assertEqual(self.payload(options=opts)["repetition_penalty"], 1.1)

    def test_think_flag_reaches_the_chat_template(self) -> None:
        self.assertEqual(self.payload(think=True)["chat_template_kwargs"], {"enable_thinking": True})

    def test_extensions_can_be_disabled_for_strict_openai_servers(self) -> None:
        payload = self.payload(OpenAICompatClient(send_extensions=False))
        for key in ("top_k", "chat_template_kwargs", "repetition_penalty"):
            self.assertNotIn(key, payload)

    def test_guided_schema_and_json_mode_off(self) -> None:
        schema = contract_json_schema()
        payload = self.payload(OpenAICompatClient(json_schema=schema))
        self.assertEqual(payload["response_format"]["type"], "json_schema")
        self.assertTrue(payload["response_format"]["json_schema"]["strict"])
        self.assertEqual(payload["response_format"]["json_schema"]["schema"], schema)
        self.assertNotIn("response_format", self.payload(json_mode=False))


class OpenAICompatServerTest(unittest.TestCase):
    def client(self, server: FakeServer, **kwargs) -> OpenAICompatClient:
        return OpenAICompatClient(base_url=f"{server.url}/v1", model="qwen3", retries=kwargs.pop("retries", 0), **kwargs)

    def test_chat_parses_content_usage_and_finish_reason(self) -> None:
        routes = {"POST /v1/chat/completions": completion(prompt=8031, completion_tokens=412)}
        with FakeServer(routes) as server:
            result = self.client(server).chat(MSGS, OPTS, json_mode=True)
            sent = server.requests[0]["body"]
        self.assertEqual((result.content, result.prompt_tokens, result.completion_tokens), ('{"answer": "x"}', 8031, 412))
        self.assertEqual((result.finish_reason, result.prompt_truncated, result.model), ("stop", False, "qwen3"))
        self.assertEqual(result.raw["_timing"], "wall_clock")
        self.assertGreater(result.total_s, 0)
        self.assertEqual(sent["max_tokens"], 768)

    def test_length_finish_reason_is_reported(self) -> None:
        with FakeServer({"POST /v1/chat/completions": completion(finish="length")}) as server:
            self.assertEqual(self.client(server).chat(MSGS, OPTS).finish_reason, "length")

    def test_think_block_is_stripped_and_kept_separately(self) -> None:
        routes = {"POST /v1/chat/completions": completion(content="<think>menimbang</think>\n{\"answer\": \"ok\"}")}
        with FakeServer(routes) as server:
            result = self.client(server).chat(MSGS, OPTS)
        self.assertEqual(result.content, '{"answer": "ok"}')
        self.assertEqual(result.thinking, "menimbang")
        self.assertEqual(split_thinking("tanpa blok"), ("tanpa blok", ""))

    def test_reasoning_content_field_is_captured(self) -> None:
        routes = {"POST /v1/chat/completions": completion(reasoning_content="alasan")}
        with FakeServer(routes) as server:
            self.assertEqual(self.client(server).chat(MSGS, OPTS).thinking, "alasan")

    def test_transient_error_is_retried_then_succeeds(self) -> None:
        routes = {"POST /v1/chat/completions": [(500, {"error": "sibuk"}), completion()]}
        with FakeServer(routes) as server, mock.patch("siram.generation.client.time.sleep"):
            result = self.client(server, retries=1).chat(MSGS, OPTS)
            posts = [r for r in server.requests if r["method"] == "POST"]
        self.assertEqual(result.content, '{"answer": "x"}')
        self.assertEqual(len(posts), 2)

    def test_persistent_error_raises_with_service_name_and_status(self) -> None:
        with FakeServer({"POST /v1/chat/completions": (400, {"error": "prompt terlalu panjang"})}) as server:
            with self.assertRaises(GenerationError) as ctx:
                self.client(server).chat(MSGS, OPTS)
        self.assertIn("HTTP 400", str(ctx.exception))
        self.assertIn("OpenAI-compatible", str(ctx.exception))

    def test_empty_content_raises(self) -> None:
        with FakeServer({"POST /v1/chat/completions": completion(content="")}) as server:
            with self.assertRaises(GenerationError):
                self.client(server).chat(MSGS, OPTS)

    def test_unreachable_server_raises_clear_error(self) -> None:
        with self.assertRaises(GenerationError) as ctx:
            OpenAICompatClient(base_url="http://127.0.0.1:9/v1", retries=0, timeout_s=2).chat(MSGS, OPTS)
        self.assertIn("Tidak dapat menghubungi", str(ctx.exception))

    def test_api_key_goes_in_the_header_only(self) -> None:
        routes = {"POST /v1/chat/completions": completion(), "GET /v1/models": MODELS, "GET /version": {"version": "0.9.0"}}
        with FakeServer(routes) as server:
            client = self.client(server, api_key="rahasia-123")
            client.chat(MSGS, OPTS)
            info = client.server_info()
            posts = [r for r in server.requests if r["method"] == "POST"]
        self.assertEqual(posts[0]["auth"], "Bearer rahasia-123")
        self.assertNotIn("rahasia-123", json.dumps(posts[0]["body"]))
        self.assertNotIn("rahasia-123", json.dumps(info))

    def test_api_key_can_come_from_the_environment(self) -> None:
        with FakeServer({"POST /v1/chat/completions": completion()}) as server, mock.patch.dict(os.environ, {"SIRAM_API_KEY": "dari-env"}):
            self.client(server).chat(MSGS, OPTS)
            self.assertEqual(server.requests[0]["auth"], "Bearer dari-env")

    def test_digest_is_stable_and_distinguishes_models_and_context_settings(self) -> None:
        def digest(models: Dict[str, Any], model: str = "qwen3") -> str:
            with FakeServer({"GET /v1/models": models}) as server:
                return self.client(server).model_digest(model)

        base = digest(MODELS)
        self.assertEqual(base, digest(MODELS))
        other_len = {"data": [dict(MODELS["data"][0], max_model_len=8192)]}
        self.assertNotEqual(base, digest(other_len))
        adapter = {"data": [dict(MODELS["data"][0]), {"id": "b5-s42", "root": "adapters/b5/seed_42", "parent": "qwen3", "max_model_len": 12288}]}
        self.assertNotEqual(base, digest(adapter, "b5-s42"))

    def test_unknown_model_lists_what_is_served(self) -> None:
        with FakeServer({"GET /v1/models": MODELS}) as server:
            with self.assertRaises(GenerationError) as ctx:
                self.client(server).model_digest("tidak-ada")
        self.assertIn("qwen3", str(ctx.exception))

    def test_server_info_and_context_limit(self) -> None:
        routes = {"GET /v1/models": MODELS, "GET /version": {"version": "0.11.2"}}
        with FakeServer(routes) as server:
            client = self.client(server)
            info = client.server_info()
            limit = client.server_context_limit()
        self.assertEqual((info["backend"], info["version"], info["max_model_len"], limit), ("openai-compatible", "0.11.2", 12288, 12288))

    def test_server_info_never_raises_when_endpoints_are_missing(self) -> None:
        with FakeServer({}) as server:
            info = self.client(server).server_info()
        self.assertEqual((info["version"], info["max_model_len"]), ("", None))


class OllamaClientFieldsTest(unittest.TestCase):
    def test_done_reason_and_prompt_truncation_are_parsed(self) -> None:
        reply = {
            "model": "b5-s42", "message": {"role": "assistant", "content": "{}"}, "done": True, "done_reason": "length",
            "prompt_truncated": True, "prompt_eval_count": 8192, "eval_count": 768, "total_duration": 5_000_000_000,
        }
        with FakeServer({"POST /api/chat": reply, "GET /api/version": (404, {})}) as server:
            client = OllamaClient(host=server.url, model="b5-s42", retries=0)
            result = client.chat(MSGS, OPTS)
            info = client.server_info()
        self.assertEqual((result.finish_reason, result.prompt_truncated, result.prompt_tokens), ("length", True, 8192))
        self.assertEqual((info["backend"], info["version"]), ("ollama", ""))

    def test_plain_ollama_reply_defaults_are_safe(self) -> None:
        reply = {"model": "m", "message": {"content": "{}"}, "done": True, "prompt_eval_count": 10, "eval_count": 2}
        with FakeServer({"POST /api/chat": reply}) as server:
            result = OllamaClient(host=server.url, retries=0).chat(MSGS, OPTS)
        self.assertEqual((result.finish_reason, result.prompt_truncated), ("", False))


class FactoryAndSchemaTest(unittest.TestCase):
    def test_make_client_selects_backend(self) -> None:
        kwargs = dict(host="http://h:1", api_base="http://a:2/v1", model="m")
        self.assertIsInstance(make_client("ollama", **kwargs), OllamaClient)
        self.assertIsInstance(make_client("openai", **kwargs), OpenAICompatClient)
        self.assertIsInstance(make_client("VLLM", **kwargs), OpenAICompatClient)
        self.assertEqual(make_client("openai", **kwargs).base_url, "http://a:2/v1")
        with self.assertRaises(ValueError):
            make_client("tidak-ada", **kwargs)

    def test_both_clients_expose_the_same_interface(self) -> None:
        for name in ("chat", "model_digest", "server_info", "close"):
            self.assertTrue(callable(getattr(OllamaClient, name)), name)
            self.assertTrue(callable(getattr(OpenAICompatClient, name)), name)
            self.assertTrue(callable(getattr(MockOllamaClient, name)), name)

    def test_contract_schema_matches_the_contract(self) -> None:
        schema = contract_json_schema()
        self.assertEqual(list(schema["properties"]), list(CONTRACT_FIELDS))
        self.assertEqual(schema["required"], list(CONTRACT_FIELDS))
        self.assertFalse(schema["additionalProperties"])
        self.assertEqual(schema["properties"]["verdict"]["enum"], list(VALID_VERDICTS))
        citation = schema["properties"]["citations"]["items"]
        self.assertEqual(citation["required"], ["doc_id", "section", "quote"])

    def test_few_shot_outputs_satisfy_the_schema(self) -> None:
        from siram.generation.fewshot import load_fewshot_set

        schema = contract_json_schema()
        for example in load_fewshot_set().examples:
            for key in ("output_rag", "output_no_context"):
                output = example[key]
                self.assertEqual(set(output), set(schema["required"]))
                self.assertTrue(all(isinstance(output[f], str) for f in ("answer", "valid_time", "verdict", "abstain_reason")))
                self.assertIn(output["verdict"], schema["properties"]["verdict"]["enum"])
                self.assertTrue(all(set(c) == {"doc_id", "section", "quote"} for c in output["citations"]))


class TokenCounterTest(unittest.TestCase):
    def test_approximate_counter_is_flagged_and_scales_with_length(self) -> None:
        counter = approximate_token_counter()
        self.assertFalse(counter.exact)
        self.assertEqual(counter.count(""), 0)
        self.assertEqual(counter.count("x" * 27), 10)
        self.assertGreater(counter.count_messages(MSGS), counter.count("sq"))

    def test_count_messages_falls_back_when_template_rejects_enable_thinking(self) -> None:
        class OldTokenizer:
            def __call__(self, text, add_special_tokens=False):
                return {"input_ids": list(range(len(text)))}

            def apply_chat_template(self, messages, tokenize=False, add_generation_prompt=True):
                return "".join(m["content"] for m in messages)

        self.assertEqual(TokenCounter(OldTokenizer(), "x").count_messages(MSGS), 2)

    def test_resolve_modes(self) -> None:
        self.assertIsNone(resolve_token_counter("none"))
        self.assertFalse(resolve_token_counter("approx").exact)
        with mock.patch("siram.generation.tokens.load_token_counter", side_effect=TokenizerUnavailable("x")):
            self.assertIsNone(resolve_token_counter("auto"))
            with self.assertRaises(TokenizerUnavailable):
                resolve_token_counter("organisasi/tidak-ada")

    def test_missing_tokenizer_error_is_actionable(self) -> None:
        with self.assertRaises(TokenizerUnavailable) as ctx:
            load_token_counter("organisasi/tokenizer-yang-tidak-ada", local_files_only=True)
        self.assertIn("approx", str(ctx.exception))

    def test_real_qwen_tokenizer_matches_the_measured_prefix_when_cached(self) -> None:
        try:
            counter = load_token_counter(DEFAULT_TOKENIZER)
        except TokenizerUnavailable:
            self.skipTest("tokenizer Qwen3 tidak ada di cache lokal")
        from siram.generation.prompts import build_messages

        self.assertTrue(counter.exact)
        prefix = counter.count_messages(build_messages("b2_rag@v3", "", context=""))
        # diukur 2026-12-19: ±4.4 rb token (system + few-shot + template) dengan format konteks v2
        self.assertTrue(4000 < prefix < 5200, prefix)
        self.assertLess(counter.count_messages(build_messages("b0_zero_shot@v2", "q")), 700)


class PeftServerHelpersTest(unittest.TestCase):
    def test_finish_reason(self) -> None:
        eos = [151645, 151643]
        self.assertEqual(finish_reason_for(768, 768, 1234, eos), "length")
        self.assertEqual(finish_reason_for(768, 768, 151645, eos), "stop")  # selesai tepat di batas
        self.assertEqual(finish_reason_for(100, 768, 1234, eos), "stop")
        self.assertEqual(finish_reason_for(0, 768, None, eos), "stop")

    def test_prompt_truncation(self) -> None:
        self.assertTrue(prompt_truncation(8300, 8192))
        self.assertFalse(prompt_truncation(8192, 8192))
        self.assertFalse(prompt_truncation(8006, DEFAULT_NUM_CTX))


class FixedCounter:
    """Penghitung palsu: jumlah token prompt ditetapkan agar pengaman dapat dipicu."""

    def __init__(self, prompt_tokens: int) -> None:
        self.prompt_tokens = prompt_tokens

    def __call__(self, text: str) -> int:
        return len(text.split())

    def count_messages(self, messages) -> int:
        return self.prompt_tokens

    def describe(self) -> Dict[str, Any]:
        return {"name": "fixed", "exact": True}


class StubRetriever:
    collection_name = "stub"

    def __init__(self, *a: Any, **k: Any) -> None:
        pass

    def retrieve(self, query, filters=None, top_k=None):
        return []

    def close(self) -> None:
        pass


ANSWER = json.dumps({"answer": "", "claims": [], "citations": [], "valid_time": "", "verdict": "unknown", "abstain_reason": "tidak ada"})


@needs_benchmark
class ContextGuardTest(unittest.TestCase):
    def run_b1(self, responses, *, num_ctx=12288, counter=None, strict=False, limit=2):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        cfg = GenerationConfig(
            benchmark_dir=BENCHMARK, results_dir=Path(tmp.name), max_repair_attempts=0,
            sampling=SamplingParams(num_ctx=num_ctx), strict_context=strict,
        )
        client = MockOllamaClient(responses)
        summaries = run_generation("b1", split="dev", runs=1, limit=limit, generation_config=cfg, client=client,
                                   show_progress=False, token_counter=counter)
        rows = read_jsonl(summaries[0].items_path)
        manifest = json.loads(summaries[0].manifest_path.read_text(encoding="utf-8"))
        return rows, manifest

    def test_default_context_covers_the_measured_worst_case(self) -> None:
        report = json.loads((ROOT / "docs" / "prompt_token_report.json").read_text(encoding="utf-8"))
        self.assertGreaterEqual(DEFAULT_NUM_CTX, report["overall"]["num_ctx_recommended"])
        self.assertEqual(SamplingParams().num_ctx, DEFAULT_NUM_CTX)

    def test_clean_run_has_zero_risk_flags(self) -> None:
        rows, manifest = self.run_b1([ANSWER, ANSWER], counter=FixedCounter(1500))
        self.assertTrue(all(not r["context_overflow_risk"] for r in rows))
        self.assertEqual(rows[0]["prompt_tokens_preflight"], 1500)
        self.assertEqual(rows[0]["context_limit"], DEFAULT_NUM_CTX)
        stats = manifest["stats"]
        self.assertEqual((stats["n_context_overflow_risk"], stats["n_output_truncated"], stats["n_prompt_truncated"]), (0, 0, 0))
        self.assertEqual(manifest["generator"]["token_counter"], {"name": "fixed", "exact": True})
        self.assertEqual(manifest["generator"]["context_limit_source"], "config_num_ctx")

    def test_preflight_flags_prompts_that_do_not_fit_with_the_output_budget(self) -> None:
        rows, manifest = self.run_b1([ANSWER, ANSWER], num_ctx=8192, counter=FixedCounter(8006))  # 8006 + 768 > 8192
        self.assertTrue(all(r["context_overflow_risk"] for r in rows))
        self.assertEqual(manifest["stats"]["n_context_overflow_risk"], 2)

    def test_strict_context_stops_the_run_before_calling_the_model(self) -> None:
        client_responses = [ANSWER]
        with self.assertRaises(GenerationError) as ctx:
            self.run_b1(client_responses, num_ctx=8192, counter=FixedCounter(8006), strict=True)
        self.assertIn("melebihi konteks", str(ctx.exception))

    def test_server_reported_prompt_truncation_is_flagged_even_without_a_tokenizer(self) -> None:
        truncated = ChatResult(content=ANSWER, prompt_tokens=12288, completion_tokens=20, prompt_truncated=True, finish_reason="stop")
        rows, manifest = self.run_b1([truncated, ANSWER], counter=None)
        self.assertTrue(rows[0]["context_overflow_risk"] and rows[0]["prompt_truncated"])
        self.assertFalse(rows[1]["context_overflow_risk"])
        self.assertIsNone(rows[0]["prompt_tokens_preflight"])
        self.assertEqual(manifest["stats"]["n_prompt_truncated"], 1)

    def test_call_that_exceeds_the_limit_is_flagged_from_reported_usage(self) -> None:
        heavy = ChatResult(content=ANSWER, prompt_tokens=12000, completion_tokens=700)
        rows, _ = self.run_b1([heavy, ANSWER], counter=None)
        self.assertTrue(rows[0]["context_overflow_risk"])
        self.assertEqual(rows[0]["max_call_tokens"], 12700)

    def test_length_finish_reason_marks_output_truncated(self) -> None:
        cut = ChatResult(content=ANSWER, prompt_tokens=1500, completion_tokens=768, finish_reason="length")
        rows, manifest = self.run_b1([cut, ANSWER])
        self.assertTrue(rows[0]["output_truncated"])
        self.assertTrue(any("terpotong" in w for w in rows[0]["warnings"]))
        self.assertEqual(manifest["stats"]["n_output_truncated"], 1)

    def test_server_limit_smaller_than_config_wins(self) -> None:
        class Small:
            def server_context_limit(self, model=None):
                return 8192

        class Large:
            def server_context_limit(self, model=None):
                return 32768

        cfg = GenerationConfig(sampling=SamplingParams(num_ctx=12288))
        self.assertEqual(_resolve_context_limit(Small(), cfg), (8192, "server_max_model_len"))
        self.assertEqual(_resolve_context_limit(Large(), cfg), (12288, "config_num_ctx"))
        self.assertEqual(_resolve_context_limit(object(), cfg), (12288, "config_num_ctx"))

    def test_run_builds_the_client_from_backend_settings(self) -> None:
        captured: Dict[str, Any] = {}

        def fake_make_client(backend, **kwargs):
            captured.update(backend=backend, **kwargs)
            return MockOllamaClient([ANSWER, ANSWER])

        with tempfile.TemporaryDirectory() as tmp:
            cfg = GenerationConfig(
                benchmark_dir=BENCHMARK, results_dir=Path(tmp), max_repair_attempts=0,
                backend="openai", api_base="http://colab:8000/v1", guided_json=True,
            )
            with mock.patch("siram.generation.runner.make_client", fake_make_client):
                run_generation("b1", split="dev", runs=1, limit=2, generation_config=cfg, show_progress=False)
        self.assertEqual((captured["backend"], captured["api_base"]), ("openai", "http://colab:8000/v1"))
        self.assertEqual(captured["json_schema"], contract_json_schema())

    def test_cli_exposes_backend_options_and_strict_context_needs_a_tokenizer(self) -> None:
        from siram.cli import build_parser, main

        args = build_parser().parse_args(["generate", "--config", "b0"])
        self.assertEqual((args.backend, args.guided_json, args.strict_context, args.tokenizer, args.num_ctx), ("ollama", False, False, "auto", DEFAULT_NUM_CTX))
        code = main(["generate", "--config", "b0", "--split", "dev", "--tokenizer", "none", "--strict-context"])
        self.assertEqual(code, 1)


class MeasureScriptTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        spec = importlib.util.spec_from_file_location("measure_prompt_tokens", ROOT / "scripts" / "measure_prompt_tokens.py")
        cls.module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(cls.module)

    def test_recommendation_covers_the_repair_call(self) -> None:
        rec = self.module.recommend(8377, 768)
        self.assertEqual(rec["first_call_tokens"], 9145)
        self.assertEqual(rec["worst_call_tokens_with_repair"], 8377 + 768 + 300 + 768)
        self.assertEqual(rec["num_ctx_recommended"], 10240)
        self.assertEqual(rec["max_seq_length_recommended"], 9216)
        self.assertEqual(self.module.round_up(2049, 2048), 4096)

    def test_test_split_is_refused(self) -> None:
        result = subprocess.run(
            [sys.executable, str(ROOT / "scripts" / "measure_prompt_tokens.py"), "--splits", "dev", "test"],
            capture_output=True, text=True,
        )
        self.assertEqual(result.returncode, 2)
        self.assertIn("test", result.stdout)

    def test_report_file_is_consistent(self) -> None:
        path = ROOT / "docs" / "prompt_token_report.json"
        if not path.exists():
            self.skipTest("laporan belum dibuat")
        report = json.loads(path.read_text(encoding="utf-8"))
        self.assertNotIn("test", report["splits"])
        self.assertEqual(report["context_format"], 2)
        self.assertTrue(report["tokenizer"]["exact"])
        self.assertGreaterEqual(report["overall"]["num_ctx_recommended"], max(c["first_call_tokens"] for c in report["configs"].values()))


if __name__ == "__main__":
    unittest.main()


class JsonEnforcementReportTest(unittest.TestCase):
    def test_peft_server_reports_that_json_is_not_enforced(self) -> None:
        from siram.generation.b5.server import format_report

        self.assertEqual(format_report("json"), {"format_requested": "json", "format_enforced": False})

    def test_ollama_client_flags_unenforced_json_only_when_json_was_requested(self) -> None:
        reply = {"model": "m", "message": {"content": "{}"}, "done": True, "format_requested": "json", "format_enforced": False}
        with FakeServer({"POST /api/chat": reply}) as server:
            client = OllamaClient(host=server.url, retries=0)
            self.assertTrue(client.chat(MSGS, OPTS, json_mode=True).json_unenforced)
            self.assertFalse(client.chat(MSGS, OPTS, json_mode=False).json_unenforced)

    def test_real_ollama_and_vllm_replies_are_never_flagged(self) -> None:
        plain = {"model": "m", "message": {"content": "{}"}, "done": True}
        with FakeServer({"POST /api/chat": plain, "POST /v1/chat/completions": completion()}) as server:
            self.assertFalse(OllamaClient(host=server.url, retries=0).chat(MSGS, OPTS).json_unenforced)
            self.assertFalse(OpenAICompatClient(base_url=f"{server.url}/v1", retries=0).chat(MSGS, OPTS).json_unenforced)

    @needs_benchmark
    def test_runner_counts_and_warns_about_unenforced_json(self) -> None:
        import io
        from contextlib import redirect_stdout

        unenforced = ChatResult(content=ANSWER, prompt_tokens=1500, completion_tokens=30, json_unenforced=True)
        with tempfile.TemporaryDirectory() as tmp:
            cfg = GenerationConfig(benchmark_dir=BENCHMARK, results_dir=Path(tmp), max_repair_attempts=0)
            buffer = io.StringIO()
            with redirect_stdout(buffer):
                summaries = run_generation("b1", split="dev", runs=1, limit=2, generation_config=cfg,
                                           client=MockOllamaClient([unenforced, ANSWER]), show_progress=False)
            rows = read_jsonl(summaries[0].items_path)
            manifest = json.loads(summaries[0].manifest_path.read_text(encoding="utf-8"))
        self.assertEqual([r["json_unenforced"] for r in rows], [True, False])
        self.assertEqual(manifest["stats"]["n_json_unenforced"], 1)
        self.assertIn("tidak menegakkannya", buffer.getvalue())
