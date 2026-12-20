"""Pastikan notebook Colab 00 berupa JSON valid dan semua sel kodenya lolos parse."""

from __future__ import annotations

import ast
import importlib.util
import json
import re
import shlex
import subprocess
import sys
import unittest
from pathlib import Path

NOTEBOOK = Path(__file__).resolve().parents[1] / "notebooks" / "colab" / "00_Setup_Patch_Index.ipynb"


class ColabNotebookTest(unittest.TestCase):
    def test_notebook_is_valid_and_parses(self) -> None:
        data = json.loads(NOTEBOOK.read_text(encoding="utf-8"))
        self.assertEqual(data["nbformat"], 4)
        code_cells = [c for c in data["cells"] if c["cell_type"] == "code"]
        self.assertGreaterEqual(len(code_cells), 9)
        for index, cell in enumerate(code_cells):
            with self.subTest(cell=index):
                ast.parse("".join(cell["source"]))
                self.assertIsNone(cell["execution_count"])
                self.assertEqual(cell["outputs"], [])

    def test_notebook_guards_every_gate(self) -> None:
        source = "\n".join("".join(c["source"]) for c in json.loads(NOTEBOOK.read_text())["cells"] if c["cell_type"] == "code")
        for needle in ("--recreate", "index_gate.py", "pii_report.py", "--fail-on-found", "assert r.returncode == 0"):
            self.assertIn(needle, source)


if __name__ == "__main__":
    unittest.main()


# --------------------------------------------------------------------------------------
# Notebook 01: runtime vLLM + uji asap B0/B1 (Fase 3.1/3.5)
# --------------------------------------------------------------------------------------
ROOT = Path(__file__).resolve().parents[1]
NOTEBOOK_01 = ROOT / "notebooks" / "colab" / "01_Runtime_vLLM_Smoke.ipynb"


def code_of(path: Path) -> str:
    cells = json.loads(path.read_text(encoding="utf-8"))["cells"]
    return "\n".join("".join(c["source"]) for c in cells if c["cell_type"] == "code")


class RuntimeNotebookTest(unittest.TestCase):
    def test_valid_and_parses_and_has_no_stored_outputs(self) -> None:
        data = json.loads(NOTEBOOK_01.read_text(encoding="utf-8"))
        self.assertEqual(data["nbformat"], 4)
        for index, cell in enumerate(c for c in data["cells"] if c["cell_type"] == "code"):
            with self.subTest(cell=index):
                ast.parse("".join(cell["source"]))
                self.assertIsNone(cell["execution_count"])
                self.assertEqual(cell["outputs"], [])

    def test_pins_match_the_code(self) -> None:
        from siram.config import GENERATOR_MODEL_PROFILES
        from siram.generation.config import DEFAULT_NUM_CTX

        source = code_of(NOTEBOOK_01)
        profile = GENERATOR_MODEL_PROFILES["Qwen/Qwen3-1.7B"]
        self.assertIn(f"MODEL_REV = '{profile['revision']}'", source)
        self.assertIn(f"SERVED    = '{profile['served_name']}'", source)
        self.assertIn(f"MAX_MODEL_LEN = {DEFAULT_NUM_CTX}", source)
        serve_yaml = (ROOT / "configs" / "b5" / "serve.yaml").read_text(encoding="utf-8")
        self.assertIn(profile["revision"], serve_yaml)

    def test_expected_token_count_matches_the_real_tokenizer_when_cached(self) -> None:
        from siram.generation.prompts import build_messages
        from siram.generation.tokens import TokenizerUnavailable, load_token_counter

        match = re.search(r"EXPECTED_B1_PROMPT_TOKENS = (\d+)", code_of(NOTEBOOK_01))
        self.assertIsNotNone(match)
        try:
            counter = load_token_counter("Qwen/Qwen3-1.7B")
        except TokenizerUnavailable:
            self.skipTest("tokenizer Qwen3 tidak ada di cache lokal")
        self.assertEqual(counter.count_messages(build_messages("b1_structured@v2", "Apa itu SKS?")), int(match.group(1)))

    def test_every_gate_and_safety_check_is_present(self) -> None:
        source = code_of(NOTEBOOK_01)
        for needle in (
            "--strict-context", "--tokenizer-download", "is_bf16_supported", "assert local_count == EXPECTED_B1_PROMPT_TOKENS",
            "assert reply.prompt_tokens == local_count", "server_context_limit", "no_context_overflow_risk",
            "no_output_truncated", "no_prompt_truncated", "json_enforced_on_every_call", "same_model_digest_b0_b1", "--revision", "SERVER_CMD",
            "uv venv --python 3.12", "vllm_version", "uv pip freeze", "vllm_env_torch",
        ):
            self.assertIn(needle, source)

    def test_never_touches_the_test_split_or_hardcodes_secrets(self) -> None:
        source = code_of(NOTEBOOK_01)
        self.assertIn("SMOKE_CONFIGS = ['b0', 'b1']", source)
        self.assertIn("SMOKE_SPLIT, SMOKE_RUNS = 'dev', 3", source)
        self.assertNotRegex(source, r"--split\s+test")
        self.assertNotRegex(source.lower(), r"(api[_-]?key|token|password)\s*=\s*['\"][^'\"]{8,}")
        self.assertNotIn("hf_", source.split("MODEL_REV")[0])

    def test_notebook_commands_are_accepted_by_the_real_cli_parser(self) -> None:
        from siram.cli import build_parser

        parser = build_parser()
        args = parser.parse_args(shlex.split(
            "generate --config b1 --split dev --runs 3 --backend openai --api-base http://localhost:8000/v1 "
            "--model qwen3-1.7b --benchmark-dir /content/work/benchmark_v1_1 --results-dir /content/work/results/phase3_smoke "
            "--num-ctx 12288 --tokenizer Qwen/Qwen3-1.7B --tokenizer-download --strict-context --no-progress"
        ))
        self.assertEqual((args.backend, args.num_ctx, args.tokenizer_download, args.strict_context), ("openai", 12288, True, True))
        args = parser.parse_args(shlex.split(
            "generate --config b0 --split dev --runs 3 --backend ollama --ollama-host http://127.0.0.1:11435 --model qwen3-1.7b"
        ))
        self.assertEqual((args.backend, args.ollama_host), ("ollama", "http://127.0.0.1:11435"))
        parser.parse_args(shlex.split(
            "eval-answer --results-dir /x --benchmark-dir /y --configs b0 b1 --output-dir /x/report"
        ))
        # sumber notebook memakai persis flag ini
        source = code_of(NOTEBOOK_01)
        for flag in ("--backend openai", "--backend ollama --ollama-host", "eval-answer --results-dir"):
            self.assertIn(flag, source)

    def test_peft_fallback_script_accepts_the_flags_the_notebook_uses(self) -> None:
        result = subprocess.run(
            [sys.executable, str(ROOT / "scripts" / "b5" / "serve.py"), "--help"], capture_output=True, text=True
        )
        self.assertEqual(result.returncode, 0, result.stderr)
        for flag in ("--no-4bit", "--revision", "--base-only", "--model-name", "--port", "--config"):
            self.assertIn(flag, result.stdout)
            self.assertIn(flag, code_of(NOTEBOOK_01))


class PackScriptTest(unittest.TestCase):
    def test_zip_contains_everything_the_notebooks_need(self) -> None:
        spec = importlib.util.spec_from_file_location("pack_colab_inputs", ROOT / "scripts" / "pack_colab_inputs.py")
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        try:
            names = {p.relative_to(ROOT).as_posix() for p in module.tracked_and_new_files()}
        except (subprocess.CalledProcessError, FileNotFoundError):
            self.skipTest("git tidak tersedia atau bukan repositori git")
        required = {
            "src/siram/generation/tokens.py", "src/siram/generation/client.py", "src/siram/generation/fewshot_v1.json",
            "src/siram/retrieval/taxonomy_v1_1.json", "scripts/b5/serve.py", "scripts/measure_prompt_tokens.py",
            "configs/b5/serve.yaml", "prompts/registry.yaml", "pyproject.toml",
        }
        self.assertEqual(sorted(required - names), [])
        self.assertFalse([n for n in names if n.startswith("data/") or n.endswith(".pyc") or "__pycache__" in n])
        self.assertFalse([n for n in names if n.startswith("tests/")])


# --------------------------------------------------------------------------------------
# Notebook 02: Fase 4 (A1, A2, B0-B3 pada split dev)
# --------------------------------------------------------------------------------------
NOTEBOOK_02 = ROOT / "notebooks" / "colab" / "02_Phase4_Retrieval_Baselines_Dev.ipynb"


class Phase4NotebookTest(unittest.TestCase):
    def test_valid_and_parses_and_has_no_stored_outputs(self) -> None:
        data = json.loads(NOTEBOOK_02.read_text(encoding="utf-8"))
        self.assertEqual(data["nbformat"], 4)
        code_cells = [c for c in data["cells"] if c["cell_type"] == "code"]
        self.assertGreaterEqual(len(code_cells), 10)
        for index, cell in enumerate(code_cells):
            with self.subTest(cell=index):
                ast.parse("".join(cell["source"]))
                self.assertIsNone(cell["execution_count"])
                self.assertEqual(cell["outputs"], [])

    def test_pins_match_the_code(self) -> None:
        from siram.config import DEFAULT_EMBEDDING_MODEL, DEFAULT_RERANKER_MODEL, GENERATOR_MODEL_PROFILES
        from siram.generation.config import DEFAULT_NUM_CTX

        source = code_of(NOTEBOOK_02)
        profile = GENERATOR_MODEL_PROFILES["Qwen/Qwen3-1.7B"]
        self.assertIn(f"MODEL_REV = '{profile['revision']}'", source)
        self.assertIn(f"SERVED    = '{profile['served_name']}'", source)
        self.assertIn(f"MAX_MODEL_LEN = {DEFAULT_NUM_CTX}", source)
        self.assertIn(f"EMBEDDING_MODEL = '{DEFAULT_EMBEDDING_MODEL}'", source)
        self.assertIn(f"RERANKER_MODEL  = '{DEFAULT_RERANKER_MODEL}'", source)
        self.assertIn("EXPECTED_B1_PROMPT_TOKENS = 1486", source)

    def test_every_gate_and_safety_check_is_present(self) -> None:
        source = code_of(NOTEBOOK_02)
        for needle in (
            "qdrant_snapshot_v1_1.tar.gz",
            "phase1_freeze.json",
            "chunk_texts_sha256",
            "uv pip freeze",
            "vllm_env_torch",
            "--strict-context",
            "--tokenizer-download",
            "is_bf16_supported",
            "server_context_limit",
            "no_context_overflow_risk",
            "no_output_truncated",
            "no_prompt_truncated",
            "json_enforced_on_every_call",
            "same_model_digest_b0_to_b3",
            "g2_verified_on_qdrant",
            "vllm_lock_complete",
            "expanded_passages",
            "--no-json-mode",
            "phase4_summary.json",
        ):
            self.assertIn(needle, source)

    def test_never_touches_the_test_split_or_hardcodes_secrets(self) -> None:
        source = code_of(NOTEBOOK_02)
        self.assertIn("DEV_SPLIT       = 'dev'", source)
        self.assertNotRegex(source, r"--split\s+test")
        self.assertNotRegex(source.lower(), r"(api[_-]?key|token|password)\s*=\s*['\"][^'\"]{8,}")
        self.assertNotIn("hf_", source.split("MODEL_REV")[0])

    def test_notebook_commands_are_accepted_by_the_real_cli_parser(self) -> None:
        from siram.cli import build_parser

        parser = build_parser()
        parser.parse_args(shlex.split(
            "eval-retrieval --strategy section_aware --qdrant-url http://localhost:6333 "
            "--processed-dir /content/work/processed_v1_1 --benchmark-dir /content/work/benchmark_v1_1 "
            "--split dev --mode hybrid_rerank --no-query-filters "
            "--embedding-model intfloat/multilingual-e5-small --reranker-model BAAI/bge-reranker-v2-m3 "
            "--output /content/work/results/phase4/retrieval/a2.json"
        ))
        parser.parse_args(shlex.split(
            "generate --config b2 --runs 3 --strategy hierarchical --retrieval-mode dense --no-query-filters "
            "--allow-preset-override --backend openai --api-base http://localhost:8000/v1 --model qwen3-1.7b "
            "--split dev --num-ctx 12288 --tokenizer Qwen/Qwen3-1.7B --tokenizer-download --strict-context --no-progress"
        ))
        parser.parse_args(shlex.split(
            "generate --config b3 --runs 3 --strategy section_aware --backend openai --api-base http://localhost:8000/v1 "
            "--model qwen3-1.7b --split dev --num-ctx 12288 --tokenizer Qwen/Qwen3-1.7B --strict-context"
        ))
        parser.parse_args(shlex.split(
            "generate --config b0 --runs 3 --no-json-mode --backend openai --api-base http://localhost:8000/v1 "
            "--model qwen3-1.7b --split dev --num-ctx 12288 --tokenizer Qwen/Qwen3-1.7B --strict-context"
        ))
        parser.parse_args(shlex.split(
            "eval-answer --results-dir /x --benchmark-dir /y --configs b0 b1 b2 b3a b3 --output-dir /x/report"
        ))


# --------------------------------------------------------------------------------------
# Notebook 03: Fase 5.1 (verifier NLI, penilai klaim, baseline B2/B3a/B3)
# --------------------------------------------------------------------------------------
NOTEBOOK_03 = ROOT / "notebooks" / "colab" / "03_Phase5_Verifier_Judge.ipynb"


class Phase5NotebookTest(unittest.TestCase):
    def test_valid_and_parses_and_has_no_stored_outputs(self) -> None:
        data = json.loads(NOTEBOOK_03.read_text(encoding="utf-8"))
        self.assertEqual(data["nbformat"], 4)
        code_cells = [c for c in data["cells"] if c["cell_type"] == "code"]
        self.assertGreaterEqual(len(code_cells), 10)
        for index, cell in enumerate(code_cells):
            with self.subTest(cell=index):
                ast.parse("".join(cell["source"]))
                self.assertIsNone(cell["execution_count"])
                self.assertEqual(cell["outputs"], [])

    def test_uses_pinned_models_dev_only_and_final_pipeline(self) -> None:
        source = code_of(NOTEBOOK_03)
        for needle in (
            "DEFAULT_NLI_VERIFIER_MODEL",
            "DEFAULT_NLI_JUDGE_MODEL",
            "sentencepiece",
            "judge-claims",
            "--strict-context",
            "--num-predict {NUM_PREDICT}",
            "phase5a_summary.json",
            "THRESHOLDS",
            "kappa",
        ):
            self.assertIn(needle, source)
        self.assertIn("DEV_SPLIT       = 'dev'", source)
        self.assertNotRegex(source, r"--split\s+test")
        self.assertNotRegex(source.lower(), r"(api[_-]?key|token|password)\s*=\s*['\"][^'\"]{8,}")

    def test_commands_are_accepted_by_the_real_cli_parser(self) -> None:
        from siram.cli import build_parser

        parser = build_parser()
        parser.parse_args(shlex.split(
            "generate --config b3 --runs 3 --strategy section_aware --backend openai --api-base http://localhost:8000/v1 "
            "--model qwen3-1.7b --split dev --num-ctx 12288 --num-predict 1024 --tokenizer Qwen/Qwen3-1.7B --strict-context"
        ))
        parser.parse_args(shlex.split("judge-claims --results-dir /x --configs b2 b3a b3 --device cuda"))
        parser.parse_args(shlex.split(
            "generate --config b4 --runs 3 --strategy section_aware --verifier nli --nli-threshold 0.6 "
            "--nli-top-windows 6 --no-prune-answer --max-quote-chars 250 --backend openai "
            "--api-base http://localhost:8000/v1 --model qwen3-1.7b --split dev"
        ))


NOTEBOOK_04 = Path(__file__).resolve().parents[1] / "notebooks" / "colab" / "04_Phase5_2_Adaptive_Calibration.ipynb"


class Phase52NotebookTest(unittest.TestCase):
    def test_valid_and_parses_and_has_no_stored_outputs(self) -> None:
        data = json.loads(NOTEBOOK_04.read_text(encoding="utf-8"))
        self.assertEqual(data["nbformat"], 4)
        code_cells = [c for c in data["cells"] if c["cell_type"] == "code"]
        self.assertGreaterEqual(len(code_cells), 7)
        for index, cell in enumerate(code_cells):
            with self.subTest(cell=index):
                ast.parse("".join(cell["source"]))
                self.assertIsNone(cell["execution_count"])
                self.assertEqual(cell["outputs"], [])

    def test_probe_only_no_test_split_no_generation_server(self) -> None:
        source = code_of(NOTEBOOK_04)
        for needle in ("--probe-retrieval", "select_threshold", "phase5b_calibration.json", "max_easy_retry_rate=0.25"):
            self.assertIn(needle, source)
        self.assertIn("STRATEGIES      = ['section_aware']", source)
        self.assertIn("for split in ('train', 'dev')", source)
        self.assertNotRegex(source, r"--split\s+test")
        self.assertNotIn("vllm serve", source)
        self.assertNotRegex(source.lower(), r"(api[_-]?key|token|password)\s*=\s*['\"][^'\"]{8,}")

    def test_probe_command_is_accepted_by_the_real_cli_parser(self) -> None:
        from siram.cli import build_parser

        parser = build_parser()
        args = parser.parse_args(shlex.split(
            "generate --config b4 --strategy section_aware --probe-retrieval --split train "
            "--qdrant-url http://localhost:6333 --processed-dir /p --benchmark-dir /b "
            "--embedding-model intfloat/multilingual-e5-small --reranker-model BAAI/bge-reranker-v2-m3 "
            "--adaptive-max-retries 1 --planner entity --results-dir /r --probe-output /r/probe_train.jsonl"
        ))
        self.assertTrue(args.probe_retrieval)
        self.assertEqual(args.planner, "entity")
        self.assertEqual(args.adaptive_max_retries, 1)

    def test_uses_github_and_pinned_hf_artifacts_without_repo_zip(self) -> None:
        source = code_of(NOTEBOOK_04)
        for needle in (
            "https://github.com/savitar393/siram.git",
            "ratama/siram-v1-1-artifacts",
            "af07362b971d31810c8f75bc1e198de7c78ad027",
            "colab_bootstrap",
            "download_hf_artifacts",
            "ensure_qdrant_running",
            "rebuild_and_verify_chunks",
            "git_provenance",
        ):
            self.assertIn(needle, source)
        self.assertNotIn("siram_repo.zip", source)


class ColabBootstrapTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        import sys

        scripts_dir = str(ROOT / "scripts")
        if scripts_dir not in sys.path:
            sys.path.insert(0, scripts_dir)
        import colab_bootstrap

        cls.mod = colab_bootstrap

    def test_resolve_workspace_paths_uses_git_benchmark_and_custom_outputs(self) -> None:
        import tempfile

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            paths = self.mod.resolve_workspace_paths(
                repo_dir=root / "siram",
                work_dir=root / "work",
                output_drive_dir=root / "my_drive" / "outputs",
            )
            self.assertEqual(paths["bench"], root / "siram" / "data" / "benchmark_v1_1")
            self.assertEqual(paths["freeze"], root / "siram" / "data" / "phase1" / "phase1_freeze.json")
            self.assertEqual(paths["manifests"], root / "my_drive" / "outputs" / "manifests")
            self.assertTrue(paths["manifests"].is_dir())
            self.assertTrue(paths["results"].is_dir())

            fallback = self.mod.resolve_workspace_paths(
                repo_dir=root / "siram",
                work_dir=root / "work2",
                output_drive_dir=None,
            )
            self.assertEqual(fallback["outputs"], root / "work2" / "outputs")

    def test_download_hf_artifacts_verifies_sha_and_skips_when_cached(self) -> None:
        import hashlib
        import tempfile

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            remote = root / "remote"
            (remote / "processed_v1_1").mkdir(parents=True)
            corpus_bytes = b'{"doc_id":"d1"}\n'
            (remote / "processed_v1_1" / "corpus_structured.jsonl").write_bytes(corpus_bytes)
            (remote / "processed_v1_1" / "source_register.json").write_text("[]\n", encoding="utf-8")
            (remote / "processed_v1_1" / "ingestion_stats.json").write_text("{}\n", encoding="utf-8")
            (remote / "qdrant_snapshot_v1_1.tar.gz").write_bytes(b"fake-tar")

            freeze_path = root / "phase1_freeze.json"
            freeze_path.write_text(
                json.dumps({"corpus_file_sha256": hashlib.sha256(corpus_bytes).hexdigest()}),
                encoding="utf-8",
            )

            calls = []

            def fake_downloader(repo_id: str, filename: str, revision: str) -> str:
                calls.append((repo_id, filename, revision))
                return str(remote / filename)

            info1 = self.mod.download_hf_artifacts(
                proc_dir=root / "proc",
                snapshot_path=root / "work" / "qdrant_snapshot_v1_1.tar.gz",
                freeze_path=freeze_path,
                repo_id="ratama/siram-v1-1-artifacts",
                revision="deadbeef",
                downloader=fake_downloader,
            )
            self.assertEqual(len(calls), 4)
            self.assertTrue(info1["snapshot_ready"])
            self.assertEqual(len(info1["downloaded"]), 4)

            info2 = self.mod.download_hf_artifacts(
                proc_dir=root / "proc",
                snapshot_path=root / "work" / "qdrant_snapshot_v1_1.tar.gz",
                freeze_path=freeze_path,
                repo_id="ratama/siram-v1-1-artifacts",
                revision="deadbeef",
                downloader=fake_downloader,
            )
            self.assertEqual(len(calls), 4)
            self.assertEqual(info2["downloaded"], [])

    def test_download_hf_artifacts_rejects_corrupted_corpus_sha(self) -> None:
        import tempfile

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            remote = root / "remote"
            (remote / "processed_v1_1").mkdir(parents=True)
            (remote / "processed_v1_1" / "corpus_structured.jsonl").write_bytes(b"corrupted\n")
            (remote / "processed_v1_1" / "source_register.json").write_text("[]\n", encoding="utf-8")
            (remote / "processed_v1_1" / "ingestion_stats.json").write_text("{}\n", encoding="utf-8")
            freeze_path = root / "phase1_freeze.json"
            freeze_path.write_text(json.dumps({"corpus_file_sha256": "0" * 64}), encoding="utf-8")

            with self.assertRaises(ValueError):
                self.mod.download_hf_artifacts(
                    proc_dir=root / "proc",
                    snapshot_path=root / "snap.tar.gz",
                    freeze_path=freeze_path,
                    include_snapshot=False,
                    downloader=lambda _r, filename, _rev: str(remote / filename),
                )

    def test_safe_extract_tar_blocks_path_traversal(self) -> None:
        import io
        import tarfile
        import tempfile

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            archive = root / "bad.tar.gz"
            with tarfile.open(archive, "w:gz") as tf:
                ti = tarfile.TarInfo("../escape.txt")
                payload = b"bad"
                ti.size = len(payload)
                tf.addfile(ti, io.BytesIO(payload))
            with self.assertRaises(ValueError):
                self.mod._safe_extract_tar(archive, root / "out")

    def test_git_provenance_reads_current_repo(self) -> None:
        if not (ROOT / ".git").exists():
            self.skipTest(".git tidak tersedia")
        prov = self.mod.git_provenance(ROOT)
        self.assertGreaterEqual(len(prov["git_commit"]), 12)
        self.assertTrue(bool(prov["git_branch"]))


# --------------------------------------------------------------------------------------
# Notebook 05: Fase 5.3 (B4 end-to-end, Ablation A3 Verifier, Ablation A6 Adaptive Policy)
# --------------------------------------------------------------------------------------
NOTEBOOK_05 = ROOT / "notebooks" / "colab" / "05_Phase5_3_B4_A3_A6.ipynb"


class Phase53NotebookTest(unittest.TestCase):
    def test_valid_and_parses_and_has_no_stored_outputs(self) -> None:
        data = json.loads(NOTEBOOK_05.read_text(encoding="utf-8"))
        self.assertEqual(data["nbformat"], 4)
        code_cells = [c for c in data["cells"] if c["cell_type"] == "code"]
        self.assertGreaterEqual(len(code_cells), 11)
        for index, cell in enumerate(code_cells):
            with self.subTest(cell=index):
                ast.parse("".join(cell["source"]))
                self.assertIsNone(cell["execution_count"])
                self.assertEqual(cell["outputs"], [])

    def test_pins_and_frozen_b4_defaults_match_the_code(self) -> None:
        from siram.config import DEFAULT_EMBEDDING_MODEL, DEFAULT_RERANKER_MODEL, GENERATOR_MODEL_PROFILES
        from siram.generation.config import DEFAULT_NUM_CTX, AdaptiveConfig

        source = code_of(NOTEBOOK_05)
        profile = GENERATOR_MODEL_PROFILES["Qwen/Qwen3-1.7B"]
        adaptive = AdaptiveConfig()
        self.assertIn(f"MODEL_REV                 = '{profile['revision']}'", source)
        self.assertIn(f"SERVED                    = '{profile['served_name']}'", source)
        self.assertIn("VLLM_VERSION_PIN          = '0.35.0'", source)
        self.assertIn(f"MAX_MODEL_LEN             = {DEFAULT_NUM_CTX}", source)
        self.assertIn(f"EMBEDDING_MODEL = '{DEFAULT_EMBEDDING_MODEL}'", source)
        self.assertIn(f"RERANKER_MODEL  = '{DEFAULT_RERANKER_MODEL}'", source)
        self.assertIn("EXPECTED_B1_PROMPT_TOKENS = 1486", source)
        self.assertIn(f"FROZEN_PLANNER       = '{adaptive.planner}'", source)
        self.assertIn(f"FROZEN_SUF_THRESHOLD = {adaptive.sufficiency_threshold}", source)
        self.assertIn(f"FROZEN_NLI_THRESHOLD = {adaptive.nli_threshold}", source)
        self.assertIn(f"FROZEN_MAX_RETRIES   = {adaptive.max_retrieval_retries}", source)
        self.assertIn("DEFAULT_NLI_VERIFIER_MODEL", source)
        self.assertIn("DEFAULT_NLI_JUDGE_MODEL", source)

    def test_uses_github_and_pinned_hf_artifacts_without_repo_zip(self) -> None:
        source = code_of(NOTEBOOK_05)
        for needle in (
            "https://github.com/savitar393/siram.git",
            "ratama/siram-v1-1-artifacts",
            "af07362b971d31810c8f75bc1e198de7c78ad027",
            "colab_bootstrap",
            "download_hf_artifacts",
            "ensure_qdrant_running",
            "rebuild_and_verify_chunks",
            "git_provenance",
        ):
            self.assertIn(needle, source)
        self.assertNotIn("siram_repo.zip", source)

    def test_every_gate_ablation_and_dev_only_guard_is_present(self) -> None:
        source = code_of(NOTEBOOK_05)
        for needle in (
            "DEV_SPLIT            = 'dev'",
            "VRAM_GB >= 20",
            "is_bf16_supported",
            "server_context_limit",
            "b4_full",
            "b4_noverifier",
            "b4_fixed",
            "b4_tau03",
            "b4_tau07",
            "b4_no_attr",
            "--no-verifier",
            "--adaptive-max-retries 0",
            "--no-attribution-check",
            "--strict-context",
            "--resume",
            "judge-claims",
            "eval-answer",
            "A3_DELTA",
            "A6_DELTA",
            "ATTR_DELTA",
            "phase5c_summary.json",
            "no_context_overflow_risk",
            "no_prompt_truncated",
            "json_enforced_on_every_call",
            "same_model_digest_all_variants",
            "g7_easy_retry_b4_full_le_0.25",
        ):
            self.assertIn(needle, source)
        self.assertNotRegex(source, r"--split\s+test")
        self.assertNotRegex(source.lower(), r"(api[_-]?key|token|password)\s*=\s*['\"][^'\"]{8,}")
        self.assertNotIn("hf_", source.split("MODEL_REV")[0])

    def test_phase53_commands_are_accepted_by_the_real_cli_parser(self) -> None:
        from siram.cli import build_parser

        parser = build_parser()
        common = (
            "--config b4 --runs 3 --strategy section_aware --split dev "
            "--backend openai --api-base http://localhost:8000/v1 --model qwen3-1.7b "
            "--qdrant-url http://localhost:6333 --processed-dir /p --benchmark-dir /b "
            "--embedding-model intfloat/multilingual-e5-small --reranker-model BAAI/bge-reranker-v2-m3 "
            "--num-ctx 12288 --num-predict 1024 --tokenizer Qwen/Qwen3-1.7B --tokenizer-download "
            "--strict-context --no-progress --resume --results-dir /r"
        )
        full = parser.parse_args(
            shlex.split(
                f"generate {common} --planner none --adaptive-max-retries 1 "
                "--adaptive-sufficiency-threshold 0.95 --verifier nli --nli-threshold 0.5 --nli-device cuda"
            )
        )
        self.assertEqual((full.planner, full.adaptive_max_retries, full.adaptive_sufficiency_threshold), ("none", 1, 0.95))
        self.assertEqual((full.verifier, full.nli_threshold, full.no_verifier, full.no_attribution_check), ("nli", 0.5, False, False))

        nover = parser.parse_args(
            shlex.split(
                f"generate {common} --planner none --adaptive-max-retries 1 "
                "--adaptive-sufficiency-threshold 0.95 --no-verifier"
            )
        )
        self.assertTrue(nover.no_verifier)

        fixed = parser.parse_args(
            shlex.split(
                f"generate {common} --planner none --adaptive-max-retries 0 "
                "--verifier nli --nli-threshold 0.5 --nli-device cuda"
            )
        )
        self.assertEqual(fixed.adaptive_max_retries, 0)

        tau03 = parser.parse_args(
            shlex.split(
                f"generate {common} --planner none --adaptive-max-retries 1 "
                "--adaptive-sufficiency-threshold 0.95 --verifier nli --nli-threshold 0.3 --nli-device cuda"
            )
        )
        tau07 = parser.parse_args(
            shlex.split(
                f"generate {common} --planner none --adaptive-max-retries 1 "
                "--adaptive-sufficiency-threshold 0.95 --verifier nli --nli-threshold 0.7 --nli-device cuda"
            )
        )
        self.assertEqual((tau03.nli_threshold, tau07.nli_threshold), (0.3, 0.7))

        no_attr = parser.parse_args(
            shlex.split(
                f"generate {common} --planner none --adaptive-max-retries 1 "
                "--adaptive-sufficiency-threshold 0.95 --verifier nli --nli-threshold 0.5 --nli-device cuda "
                "--no-attribution-check"
            )
        )
        self.assertTrue(no_attr.no_attribution_check)

        parser.parse_args(shlex.split("judge-claims --results-dir /r --configs b4 --device cuda"))
        parser.parse_args(shlex.split("eval-answer --results-dir /r --benchmark-dir /b --configs b4 --output-dir /r/report"))


# --------------------------------------------------------------------------------------
# Notebook 06: Fase 6 (B5 LoRA BF16 v4, Screening Seri C0..C7, Ablation A4 ID vs OOD)
# --------------------------------------------------------------------------------------
NOTEBOOK_06 = ROOT / "notebooks" / "colab" / "06_Phase6_B5_LoRA_A4.ipynb"


class Phase6NotebookTest(unittest.TestCase):
    def test_valid_and_parses_and_has_no_stored_outputs(self) -> None:
        data = json.loads(NOTEBOOK_06.read_text(encoding="utf-8"))
        self.assertEqual(data["nbformat"], 4)
        code_cells = [c for c in data["cells"] if c["cell_type"] == "code"]
        self.assertGreaterEqual(len(code_cells), 12)
        for index, cell in enumerate(code_cells):
            with self.subTest(cell=index):
                ast.parse("".join(cell["source"]))
                self.assertIsNone(cell["execution_count"])
                self.assertEqual(cell["outputs"], [])

    def test_pins_and_frozen_b4_defaults_match_the_code(self) -> None:
        from siram.config import DEFAULT_EMBEDDING_MODEL, DEFAULT_RERANKER_MODEL, GENERATOR_MODEL_PROFILES
        from siram.generation.config import DEFAULT_NUM_CTX, AdaptiveConfig

        source = code_of(NOTEBOOK_06)
        profile = GENERATOR_MODEL_PROFILES["Qwen/Qwen3-1.7B"]
        adaptive = AdaptiveConfig()
        self.assertIn(f"MODEL_REV                 = '{profile['revision']}'", source)
        self.assertIn(f"SERVED                    = '{profile['served_name']}'", source)
        self.assertIn("VLLM_VERSION_PIN          = '0.35.0'", source)
        self.assertIn(f"MAX_MODEL_LEN             = {DEFAULT_NUM_CTX}", source)
        self.assertIn("MAX_SEQ_LENGTH            = 9216", source)
        self.assertIn(f"EMBEDDING_MODEL = '{DEFAULT_EMBEDDING_MODEL}'", source)
        self.assertIn(f"RERANKER_MODEL  = '{DEFAULT_RERANKER_MODEL}'", source)
        self.assertIn("EXPECTED_B1_PROMPT_TOKENS = 1486", source)
        self.assertIn(f"FROZEN_PLANNER         = '{adaptive.planner}'", source)
        self.assertIn(f"FROZEN_SUF_THRESHOLD   = {adaptive.sufficiency_threshold}", source)
        self.assertIn(f"FROZEN_NLI_THRESHOLD   = {adaptive.nli_threshold}", source)
        self.assertIn(f"FROZEN_MAX_RETRIES     = {adaptive.max_retrieval_retries}", source)
        self.assertIn(f"FROZEN_CHECK_ATTR      = {adaptive.check_attribution}", source)

    def test_uses_github_and_pinned_hf_artifacts_without_repo_zip(self) -> None:
        source = code_of(NOTEBOOK_06)
        for needle in (
            "https://github.com/savitar393/siram.git",
            "ratama/siram-v1-1-artifacts",
            "af07362b971d31810c8f75bc1e198de7c78ad027",
            "colab_bootstrap",
            "download_hf_artifacts",
            "ensure_qdrant_running",
            "rebuild_and_verify_chunks",
            "git_provenance",
        ):
            self.assertIn(needle, source)
        self.assertNotIn("siram_repo.zip", source)

    def test_every_seri_c_ood_a4_and_dev_only_guard_is_present(self) -> None:
        source = code_of(NOTEBOOK_06)
        for needle in (
            "DEV_SPLIT              = 'dev'",
            "SERI_C = ['c0', 'c1', 'c2', 'c3', 'c4', 'c5', 'c6', 'c7']",
            "FINAL_SEEDS = [42, 43, 44]",
            "VRAM_GB >= 20",
            "is_bf16_supported",
            "prepare_data.py",
            "--strict-context",
            "make_synthetic.py",
            "--use-retriever",
            "--nli-gate",
            "audit_leakage.py",
            "--strict",
            "scripts/b5/train.py",
            "--enable-lora",
            "--max-lora-rank",
            "--lora-modules",
            "--no-attribution-check",
            "paired_bootstrap_ci",
            "judge-claims",
            "eval-answer",
            "A4_GAIN",
            "A4_OVERFIT",
            "A4_RESOURCE",
            "A4_ID_VS_OOD",
            "b6_parent_recommendation",
            "g8_winner_frozen_and_hashed",
            "phase6_b5_summary.json",
        ):
            self.assertIn(needle, source)
        self.assertNotRegex(source, r"--split\s+test")
        self.assertNotRegex(source.lower(), r"(api[_-]?key|token|password)\s*=\s*['\"][^'\"]{8,}")
        self.assertNotIn("hf_", source.split("MODEL_REV")[0])

    def test_phase6_commands_are_accepted_by_the_real_cli_parser(self) -> None:
        from siram.cli import build_parser

        parser = build_parser()
        args = parser.parse_args(
            shlex.split(
                "generate --config b5 --runs 1 --seed 43 --model b5_c3_s43 "
                "--backend openai --api-base http://localhost:8000/v1 --split dev --strategy section_aware "
                "--qdrant-url http://localhost:6333 --processed-dir /p --benchmark-dir /b "
                "--embedding-model intfloat/multilingual-e5-small --reranker-model BAAI/bge-reranker-v2-m3 "
                "--planner none --adaptive-max-retries 1 --adaptive-sufficiency-threshold 0.95 "
                "--verifier nli --nli-threshold 0.5 --nli-device cuda --no-attribution-check "
                "--num-ctx 12288 --num-predict 1024 --tokenizer Qwen/Qwen3-1.7B --tokenizer-download "
                "--strict-context --no-progress --resume --results-dir /r"
            )
        )
        self.assertEqual(args.config, "b5")
        self.assertEqual((args.runs, args.seed, args.model), (1, 43, "b5_c3_s43"))
        self.assertTrue(args.no_attribution_check)
        parser.parse_args(shlex.split("judge-claims --results-dir /r --configs b5 --device cuda"))
        parser.parse_args(shlex.split("eval-answer --results-dir /r --benchmark-dir /b --configs b5 --output-dir /r/report"))

    def test_bootstrap_calls_match_real_function_signatures(self) -> None:
        import inspect

        scripts_dir = str(ROOT / "scripts")
        if scripts_dir not in sys.path:
            sys.path.insert(0, scripts_dir)
        import colab_bootstrap
        from siram.eval.answer_metrics import evaluate_run_dir, load_gold_map
        from siram.generation.b5.train import _encode_example, _length_summary
        from siram.generation.client import make_client
        from siram.generation.prompts import build_messages
        from siram.generation.tokens import load_token_counter

        targets = {
            "resolve_workspace_paths": colab_bootstrap.resolve_workspace_paths,
            "download_hf_artifacts": colab_bootstrap.download_hf_artifacts,
            "ensure_qdrant_running": colab_bootstrap.ensure_qdrant_running,
            "rebuild_and_verify_chunks": colab_bootstrap.rebuild_and_verify_chunks,
            "git_provenance": colab_bootstrap.git_provenance,
            "run_streamed": colab_bootstrap.run_streamed,
            "make_client": make_client,
            "build_messages": build_messages,
            "load_token_counter": load_token_counter,
            "_encode_example": _encode_example,
            "_length_summary": _length_summary,
            "evaluate_run_dir": evaluate_run_dir,
            "load_gold_map": load_gold_map,
        }
        tree = ast.parse(code_of(NOTEBOOK_06))
        seen = set()
        for node in ast.walk(tree):
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id in targets:
                fn = targets[node.func.id]
                sig = inspect.signature(fn)
                seen.add(node.func.id)
                kwargs = {kw.arg: object() for kw in node.keywords if kw.arg is not None}
                args = [object() for _ in node.args]
                sig.bind(*args, **kwargs)
        self.assertEqual(seen, set(targets))
