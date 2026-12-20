"""Training LoRA BF16 / QLoRA NF4 B5 (PEFT) dengan loop PyTorch minimal.

Modul ini sengaja tidak memakai ``trl``/``Trainer`` agar dependensi lebih kecil
dan perilaku masking prompt/loss mudah diaudit. Mendukung mode BF16 penuh
(Colab Pro L4, ADR-07: ``load_in_4bit=False``, ``adamw_torch_fused``) maupun
QLoRA 4-bit NF4 (GPU kecil lokal). Semua import berat dilakukan di dalam fungsi
sehingga modul data dan helper tetap bisa diuji di CPU tanpa GPU.
"""

from __future__ import annotations

import math
import os
import statistics
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple, Union

# Harus diset sebelum CUDA diinisialisasi. Mengurangi fragmen reserved memory
# yang terlihat pada smoke test RTX 4050 6 GB.
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

from siram.generation.b5.config import B5TrainConfig
from siram.io_utils import compute_file_sha256, read_jsonl, write_json


def _normalize_target_modules(raw: Any) -> Union[str, List[str]]:
    """Normalkan target_modules PEFT; pertahankan string khusus seperti 'all-linear'."""
    if isinstance(raw, str):
        cleaned = raw.strip()
        return cleaned or ["q_proj", "k_proj", "v_proj", "o_proj"]
    if raw:
        return [str(m) for m in raw]
    return ["q_proj", "k_proj", "v_proj", "o_proj"]


def _build_optimizer(trainable: Sequence[Any], cfg: B5TrainConfig) -> Any:
    """Bangun optimizer dengan weight_decay yang selalu diteruskan."""
    import torch

    lr = float(cfg.learning_rate)
    wd = float(cfg.weight_decay)
    name = str(cfg.optimizer or "adamw_torch_fused").strip().lower()
    if name == "paged_adamw_8bit":
        try:
            from bitsandbytes.optim import PagedAdamW8bit

            return PagedAdamW8bit(trainable, lr=lr, weight_decay=wd)
        except Exception:
            return torch.optim.AdamW(trainable, lr=lr, weight_decay=wd)
    if name == "adamw_torch_fused":
        try:
            return torch.optim.AdamW(
                trainable,
                lr=lr,
                weight_decay=wd,
                fused=bool(torch.cuda.is_available()),
            )
        except (RuntimeError, TypeError):
            return torch.optim.AdamW(trainable, lr=lr, weight_decay=wd)
    return torch.optim.AdamW(trainable, lr=lr, weight_decay=wd)


def _length_summary(lengths: Sequence[int]) -> Dict[str, Any]:
    if not lengths:
        return {"min": 0, "median": 0.0, "p95": 0, "max": 0}
    ordered = sorted(int(x) for x in lengths)
    p95_idx = min(len(ordered) - 1, max(0, math.ceil(0.95 * len(ordered)) - 1))
    return {
        "min": ordered[0],
        "median": round(float(statistics.median(ordered)), 1),
        "p95": ordered[p95_idx],
        "max": ordered[-1],
    }


def _dir_size_mb(path: Path) -> float:
    if not path.exists():
        return 0.0
    total = sum(p.stat().st_size for p in path.rglob("*") if p.is_file())
    return round(total / (1024.0 * 1024.0), 3)


def _torch_dtype(name: str = "bf16") -> Any:
    import torch

    if name == "bf16" and torch.cuda.is_available() and torch.cuda.is_bf16_supported():
        return torch.bfloat16
    if name in ("bf16", "fp16"):
        return torch.float16
    return torch.float32


def _apply_chat_template(
    tokenizer: Any,
    messages: Sequence[Dict[str, str]],
    *,
    add_generation_prompt: bool,
) -> str:
    kwargs = {
        "tokenize": False,
        "add_generation_prompt": add_generation_prompt,
    }
    try:
        return tokenizer.apply_chat_template(messages, enable_thinking=False, **kwargs)
    except TypeError:
        return tokenizer.apply_chat_template(messages, **kwargs)


def _encode_example(
    tokenizer: Any,
    messages: Sequence[Dict[str, str]],
    max_seq_length: int,
) -> Optional[Dict[str, List[int]]]:
    """Tokenisasi chat; mask seluruh token prompt, loss hanya pada assistant."""
    if len(messages) < 3 or messages[-1].get("role") != "assistant":
        return None
    full_text = _apply_chat_template(tokenizer, messages, add_generation_prompt=False)
    prompt_text = _apply_chat_template(tokenizer, messages[:-1], add_generation_prompt=True)

    prompt_ids = tokenizer(prompt_text, add_special_tokens=False)["input_ids"]
    if full_text.startswith(prompt_text):
        completion_text = full_text[len(prompt_text) :]
        completion_ids = tokenizer(completion_text, add_special_tokens=False)["input_ids"]
        input_ids = list(prompt_ids) + list(completion_ids)
    else:
        # Fallback bila template menambahkan sesuatu yang tidak persis prefix.
        input_ids = tokenizer(full_text, add_special_tokens=False)["input_ids"]

    if len(input_ids) < 2 or len(prompt_ids) >= len(input_ids):
        return None
    if len(input_ids) > max_seq_length:
        return None

    labels = list(input_ids)
    prompt_len = min(len(prompt_ids), len(labels))
    labels[:prompt_len] = [-100] * prompt_len
    if all(label == -100 for label in labels):
        return None
    return {
        "input_ids": input_ids,
        "attention_mask": [1] * len(input_ids),
        "labels": labels,
    }


def _tokenizer_snapshot(tokenizer: Any) -> str:
    """Ambil commit snapshot HF dari path cache tokenizer (bila tersedia)."""
    for key in ("vocab_file", "tokenizer_file", "merges_file"):
        value = str((getattr(tokenizer, "init_kwargs", {}) or {}).get(key) or "")
        parts = Path(value).parts
        if "snapshots" in parts:
            index = parts.index("snapshots")
            if index + 1 < len(parts):
                return parts[index + 1]
    return ""


def _load_rows(
    tokenizer: Any,
    paths: Sequence[Path],
    max_seq_length: int,
) -> Tuple[List[Dict[str, List[int]]], Dict[str, Any]]:
    encoded: List[Dict[str, List[int]]] = []
    lengths: List[int] = []
    stats: Dict[str, Any] = {
        "files": [],
        "n_rows": 0,
        "n_encoded": 0,
        "n_skipped": 0,
        "skipped": [],
    }
    for path in paths:
        rows = read_jsonl(path)
        stats["files"].append({"path": str(path), "sha256": compute_file_sha256(path), "n": len(rows)})
        stats["n_rows"] += len(rows)
        for row in rows:
            messages = row.get("messages") or []
            item = _encode_example(tokenizer, messages, max_seq_length)
            if item is None:
                stats["n_skipped"] += 1
                if len(stats["skipped"]) < 20:
                    stats["skipped"].append(row.get("id"))
                continue
            encoded.append(item)
            lengths.append(len(item["input_ids"]))
            stats["n_encoded"] += 1
    stats["token_lengths"] = _length_summary(lengths)
    return encoded, stats


class _ChatDataset:
    """Dataset minimal agar tidak perlu dependensi ``datasets``."""

    def __init__(self, items: Sequence[Dict[str, List[int]]]) -> None:
        self.items = list(items)

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, index: int) -> Dict[str, List[int]]:
        return self.items[index]


class _Collator:
    def __init__(self, pad_token_id: int) -> None:
        self.pad_token_id = int(pad_token_id)

    def __call__(self, batch: Sequence[Dict[str, List[int]]]) -> Dict[str, Any]:
        import torch

        max_len = max(len(item["input_ids"]) for item in batch)
        input_ids = torch.full(
            (len(batch), max_len), self.pad_token_id, dtype=torch.long
        )
        attention_mask = torch.zeros((len(batch), max_len), dtype=torch.long)
        labels = torch.full((len(batch), max_len), -100, dtype=torch.long)
        for row, item in enumerate(batch):
            length = len(item["input_ids"])
            input_ids[row, :length] = torch.tensor(item["input_ids"], dtype=torch.long)
            attention_mask[row, :length] = torch.tensor(item["attention_mask"], dtype=torch.long)
            labels[row, :length] = torch.tensor(item["labels"], dtype=torch.long)
        return {
            "input_ids": input_ids,
            "attention_mask": attention_mask,
            "labels": labels,
        }


def _load_model_and_tokenizer(cfg: B5TrainConfig) -> Tuple[Any, Any, Any]:
    import torch
    import transformers
    from peft import LoraConfig, get_peft_model
    from transformers import AutoModelForCausalLM, AutoTokenizer

    quant = cfg.quantization or {}
    use_4bit = bool(quant.get("load_in_4bit", False))
    dtype = _torch_dtype(str(quant.get("compute_dtype", "bf16")))
    revision = cfg.model_revision or None
    tokenizer = AutoTokenizer.from_pretrained(
        cfg.base_model,
        revision=revision,
        use_fast=True,
        trust_remote_code=False,
    )
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"

    dtype_keyword = "dtype" if int(transformers.__version__.split(".", 1)[0]) >= 5 else "torch_dtype"
    load_kwargs: Dict[str, Any] = {
        "revision": revision,
        "device_map": {"": 0},
        "low_cpu_mem_usage": True,
        "trust_remote_code": False,
        dtype_keyword: dtype,
    }
    if use_4bit:
        from peft import prepare_model_for_kbit_training
        from transformers import BitsAndBytesConfig

        load_kwargs["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type=str(quant.get("quant_type", "nf4")),
            bnb_4bit_use_double_quant=bool(quant.get("double_quant", True)),
            bnb_4bit_compute_dtype=dtype,
        )
    else:
        load_kwargs["attn_implementation"] = "sdpa"

    try:
        model = AutoModelForCausalLM.from_pretrained(cfg.base_model, **load_kwargs)
    except TypeError:
        load_kwargs.pop("attn_implementation", None)
        model = AutoModelForCausalLM.from_pretrained(cfg.base_model, **load_kwargs)

    if use_4bit:
        model = prepare_model_for_kbit_training(
            model,
            use_gradient_checkpointing=bool(cfg.gradient_checkpointing),
        )
    elif cfg.gradient_checkpointing:
        model.enable_input_require_grads()

    lora = cfg.lora
    peft_config = LoraConfig(
        r=int(lora.get("r", 16)),
        lora_alpha=int(lora.get("alpha", 32)),
        lora_dropout=float(lora.get("dropout", 0.05)),
        target_modules=_normalize_target_modules(lora.get("target_modules")),
        bias=str(lora.get("bias", "none")),
        task_type="CAUSAL_LM",
    )
    model = get_peft_model(model, peft_config)
    model.config.use_cache = False
    if cfg.gradient_checkpointing:
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.print_trainable_parameters()
    print(
        f"[memory] mode={'qlora-4bit' if use_4bit else 'lora-bf16'} "
        f"gradient_checkpointing={getattr(model, 'is_gradient_checkpointing', None)} "
        f"allocated={torch.cuda.memory_allocated() / (1024**3):.2f} GiB "
        f"reserved={torch.cuda.memory_reserved() / (1024**3):.2f} GiB"
    )
    return model, tokenizer, dtype


def _make_loader(
    items: Sequence[Dict[str, List[int]]],
    pad_token_id: int,
    batch_size: int,
    shuffle: bool,
) -> Any:
    from torch.utils.data import DataLoader

    return DataLoader(
        _ChatDataset(items),
        batch_size=int(batch_size),
        shuffle=shuffle,
        collate_fn=_Collator(pad_token_id),
        drop_last=False,
    )


def _forward_loss(
    model: Any,
    batch: Dict[str, Any],
    dtype: Any,
    *,
    chunk_size: int = 0,
    backward_scale: Optional[float] = None,
) -> Any:
    """Hitung loss hanya pada posisi completion.

    ``logits_to_keep`` membatasi proyeksi ``lm_head`` ke token assistant. Bila
    ``chunk_size <= 0`` (disarankan di GPU 24 GB seperti L4), ``cross_entropy``
    dihitung dalam satu pass tanpa ``retain_graph=True``. Untuk GPU 6 GB, set
    ``chunk_size > 0`` (mis. 128) agar puncak memori logits tetap kecil.

    ``backward_scale`` diisi ``1 / actual_accum`` saat training.
    Return selalu tensor scalar yang sudah detached (aman untuk logging).
    """
    import torch
    import torch.nn.functional as F

    chunk_size = int(chunk_size)
    labels = batch["labels"]
    keep_mask = torch.zeros_like(labels, dtype=torch.bool)
    keep_mask[:, :-1] = labels[:, 1:] != -100
    targets = labels[:, 1:][keep_mask[:, :-1]].long()
    if targets.numel() == 0:
        raise ValueError("Batch tanpa token completion; cek masking prompt.")

    def _finish(loss: Any, batch_size: int) -> Any:
        if backward_scale is not None:
            (loss * float(backward_scale)).backward()
        return (loss.detach() / max(1, int(batch_size))).detach()

    with torch.autocast(device_type="cuda", dtype=dtype):
        try:
            outputs = model(
                input_ids=batch["input_ids"],
                attention_mask=batch["attention_mask"],
                logits_to_keep=keep_mask,
            )
        except TypeError:
            loss = model(**batch).loss
            return _finish(loss, 1)

        logits = outputs.logits
        if logits.ndim == 2 and int(logits.shape[0]) == int(targets.numel()):
            total_items = int(targets.numel())
            if chunk_size <= 0 or total_items <= chunk_size:
                loss = F.cross_entropy(logits.float(), targets, reduction="mean")
                if backward_scale is not None:
                    (loss * float(backward_scale)).backward()
                return loss.detach()

            total_loss = torch.zeros((), device=logits.device, dtype=torch.float32)
            for start in range(0, total_items, chunk_size):
                end = min(start + chunk_size, total_items)
                chunk_logits = logits[start:end].float()
                chunk_targets = targets[start:end]
                chunk_loss = F.cross_entropy(
                    chunk_logits,
                    chunk_targets,
                    reduction="sum",
                )
                if backward_scale is not None:
                    (chunk_loss * (float(backward_scale) / total_items)).backward(
                        retain_graph=end < total_items
                    )
                total_loss = total_loss + chunk_loss.detach()
                del chunk_logits, chunk_targets, chunk_loss
            return (total_loss / total_items).detach()

        loss = model(**batch).loss
        return _finish(loss, 1)


def _evaluate(model: Any, loader: Any, dtype: Any, chunk_size: int = 256) -> Optional[float]:
    import torch

    if loader is None or len(loader.dataset) == 0:  # type: ignore[attr-defined]
        return None
    model.eval()
    losses: List[float] = []
    with torch.no_grad():
        for batch in loader:
            batch = {key: value.to("cuda") for key, value in batch.items()}
            losses.append(
                float(_forward_loss(model, batch, dtype, chunk_size=chunk_size).detach().cpu())
            )
    model.train()
    return sum(losses) / len(losses) if losses else None


def train_one_seed(
    cfg: B5TrainConfig,
    *,
    seed: int,
    max_steps_override: int = 0,
    output_dir_override: Optional[Path] = None,
) -> Dict[str, Any]:
    """Latih satu adapter dan kembalikan manifest training."""
    import torch
    from transformers import get_cosine_schedule_with_warmup

    started = time.perf_counter()
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

    model, tokenizer, dtype = _load_model_and_tokenizer(cfg)
    resolved_revision = str(
        getattr(getattr(model, "config", None), "_commit_hash", "") or ""
    ) or _tokenizer_snapshot(tokenizer)
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()

    train_paths = [cfg.data_dir / name for name in cfg.train_files]
    missing = [str(path) for path in train_paths if not path.exists()]
    if missing:
        raise FileNotFoundError(
            "File training tidak ditemukan: " + ", ".join(missing) + ". "
            "Jalankan scripts/b5/prepare_data.py dan make_synthetic.py lebih dulu."
        )
    train_items, train_stats = _load_rows(tokenizer, train_paths, cfg.max_seq_length)
    if not train_items:
        raise ValueError(
            "Semua contoh training terpotong/terlewati. Naikkan max_seq_length atau cek format messages."
        )
    skipped_ratio = train_stats["n_skipped"] / max(1, train_stats["n_rows"])
    if skipped_ratio > 0.2:
        print(
            f"[WARN] {train_stats['n_skipped']}/{train_stats['n_rows']} contoh training "
            f"terlewati karena > max_seq_length={cfg.max_seq_length}. "
            "Naikkan max_seq_length atau periksa data."
        )

    dev_path = cfg.data_dir / cfg.dev_file
    dev_items: List[Dict[str, List[int]]] = []
    dev_stats: Dict[str, Any] = {"files": [], "n_rows": 0, "n_encoded": 0, "n_skipped": 0}
    if dev_path.exists():
        dev_items, dev_stats = _load_rows(tokenizer, [dev_path], cfg.max_seq_length)

    batch_size = int(cfg.per_device_batch_size)
    grad_accum = max(1, int(cfg.gradient_accumulation_steps))
    train_loader = _make_loader(train_items, tokenizer.pad_token_id, batch_size, shuffle=True)
    dev_loader = (
        _make_loader(dev_items, tokenizer.pad_token_id, batch_size, shuffle=False)
        if dev_items
        else None
    )

    trainable = [parameter for parameter in model.parameters() if parameter.requires_grad]
    if not trainable:
        raise RuntimeError("Tidak ada parameter trainable; cek target_modules LoRA.")
    optimizer = _build_optimizer(trainable, cfg)

    updates_per_epoch = max(1, math.ceil(len(train_loader) / grad_accum))
    max_steps = int(max_steps_override or cfg.max_steps)
    planned_steps = max_steps if max_steps > 0 else updates_per_epoch * int(cfg.num_train_epochs)
    warmup_steps = max(1, int(planned_steps * float(cfg.warmup_ratio)))
    scheduler = get_cosine_schedule_with_warmup(
        optimizer,
        num_warmup_steps=warmup_steps,
        num_training_steps=max(planned_steps, 1),
    )

    seed_dir = Path(output_dir_override) if output_dir_override else cfg.output_dir / f"seed_{seed}"
    seed_dir.mkdir(parents=True, exist_ok=True)
    best_dir = seed_dir / "best"
    last_dir = seed_dir / "last"
    history: List[Dict[str, Any]] = []
    best_eval = float("inf")
    best_epoch = 0
    patience_left = int(cfg.early_stopping_patience)
    global_step = 0
    started_training = time.perf_counter()
    model.train()

    for epoch in range(1, int(cfg.num_train_epochs) + 1):
        epoch_losses: List[float] = []
        n_batches = len(train_loader)
        optimizer.zero_grad(set_to_none=True)
        for batch_idx, batch in enumerate(train_loader, start=1):
            group_start = ((batch_idx - 1) // grad_accum) * grad_accum
            actual_accum = min(grad_accum, n_batches - group_start)
            batch = {key: value.to("cuda") for key, value in batch.items()}
            loss = _forward_loss(
                model,
                batch,
                dtype,
                chunk_size=cfg.loss_chunk_size,
                backward_scale=1.0 / max(1, actual_accum),
            )
            epoch_losses.append(float(loss.detach().cpu()))

            is_last_micro = batch_idx == n_batches
            if batch_idx % grad_accum == 0 or is_last_micro:
                torch.nn.utils.clip_grad_norm_(trainable, float(cfg.max_grad_norm))
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad(set_to_none=True)
                global_step += 1
                if cfg.logging_steps > 0 and (
                    global_step % int(cfg.logging_steps) == 0 or global_step == 1
                ):
                    print(
                        f"[seed {seed}] epoch {epoch} step {global_step}/{planned_steps} "
                        f"loss={epoch_losses[-1]:.4f} lr={scheduler.get_last_lr()[0]:.2e}"
                    )
                if max_steps > 0 and global_step >= max_steps:
                    break

        eval_loss = _evaluate(model, dev_loader, dtype, chunk_size=cfg.loss_chunk_size)
        mean_train = sum(epoch_losses) / len(epoch_losses) if epoch_losses else None
        history.append(
            {
                "epoch": epoch,
                "global_step": global_step,
                "train_loss": round(mean_train, 6) if mean_train is not None else None,
                "dev_loss": round(eval_loss, 6) if eval_loss is not None else None,
            }
        )
        print(
            f"[seed {seed}] epoch {epoch}: train_loss={mean_train} "
            f"dev_loss={eval_loss} step={global_step}"
        )

        if eval_loss is not None and eval_loss < best_eval:
            best_eval = eval_loss
            best_epoch = epoch
            model.save_pretrained(best_dir, safe_serialization=True)
            tokenizer.save_pretrained(best_dir)
            patience_left = int(cfg.early_stopping_patience)
        elif eval_loss is not None:
            patience_left -= 1
            if patience_left < 0:
                print(f"[seed {seed}] early stop di epoch {epoch}")
                break
        if max_steps > 0 and global_step >= max_steps:
            print(f"[seed {seed}] berhenti karena max_steps={max_steps}")
            break

    model.save_pretrained(last_dir, safe_serialization=True)
    tokenizer.save_pretrained(last_dir)
    if not best_dir.exists():
        model.save_pretrained(best_dir, safe_serialization=True)
        tokenizer.save_pretrained(best_dir)

    elapsed = time.perf_counter() - started
    peak_vram_mb = (
        round(torch.cuda.max_memory_allocated() / (1024.0 * 1024.0), 2)
        if torch.cuda.is_available()
        else None
    )
    manifest = {
        "schema_version": "1.1",
        "created_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "seed": seed,
        "config": cfg.as_dict(),
        "config_hash": cfg.config_hash(),
        "base_model": cfg.base_model,
        "model_revision": cfg.model_revision,
        "resolved_model_revision": resolved_revision,
        "train": train_stats,
        "dev": dev_stats,
        "history": history,
        "best_epoch": best_epoch,
        "best_dev_loss": best_eval if best_eval != float("inf") else None,
        "global_step": global_step,
        "planned_steps": planned_steps,
        "elapsed_s": round(elapsed, 2),
        "training_elapsed_s": round(time.perf_counter() - started_training, 2),
        "peak_vram_mb": peak_vram_mb,
        "adapter": {
            "best": str(best_dir),
            "last": str(last_dir),
            "best_size_mb": _dir_size_mb(best_dir),
            "best_sha256": compute_file_sha256(best_dir / "adapter_model.safetensors")
            if (best_dir / "adapter_model.safetensors").exists()
            else "",
        },
        "versions": _versions(),
    }
    write_json(manifest, seed_dir / "training_manifest.json")
    print(f"[seed {seed}] adapter terbaik: {best_dir}")
    print(f"[seed {seed}] manifest: {seed_dir / 'training_manifest.json'}")
    return manifest


def _versions() -> Dict[str, str]:
    import importlib.metadata as metadata

    versions: Dict[str, str] = {}
    for name in ("torch", "transformers", "peft", "bitsandbytes", "accelerate"):
        try:
            versions[name] = metadata.version(name)
        except metadata.PackageNotFoundError:
            versions[name] = "not-installed"
    return versions
