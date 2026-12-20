#!/usr/bin/env python
"""Bangun `prompts/registry.yaml` dari `PROMPT_REGISTRY` (gerbang G10, tata kelola §10).

Setiap prompt tercatat dengan `prompt_id@versi`, teks lengkap, fingerprint SHA-256, dan
konfigurasi yang memakainya. Prompt lama tetap dicatat (status `superseded`) agar hasil run
lama dapat dirujuk; perubahan prompt apa pun = versi baru, bukan edit di tempat.

Pemakaian:
    python scripts/build_prompt_registry.py            # tulis berkas
    python scripts/build_prompt_registry.py --check    # gagal bila berkas tidak sinkron dengan kode
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict, List

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from siram.generation.config import CONFIG_PRESETS, CONFIG_PROMPTS  # noqa: E402
from siram.generation.fewshot import FEWSHOT_SETS, load_fewshot_set  # noqa: E402
from siram.generation.prompts import PROMPT_REGISTRY, prompt_fingerprint, uses_context  # noqa: E402
from siram.generation.rag import CONTEXT_FORMAT_VERSION  # noqa: E402

OUT = ROOT / "prompts" / "registry.yaml"
HEADER = (
    "# Prompt registry SIRAM (dibuat oleh scripts/build_prompt_registry.py; jangan edit manual).\n"
    "# Perubahan prompt = versi baru. Verifikasi: python scripts/build_prompt_registry.py --check\n"
)


def scalar(value: Any) -> str:
    """Skalar YAML aman memakai JSON (string dikutip, bool/null baku)."""
    return json.dumps(value, ensure_ascii=False)


def block(text: str, indent: int) -> str:
    pad = " " * indent
    lines = text.split("\n")
    return "|-\n" + "\n".join((pad + line) if line else "" for line in lines)


def build() -> str:
    used_by: Dict[str, List[str]] = {}
    for config, prompt_id in CONFIG_PROMPTS.items():
        used_by.setdefault(prompt_id, []).append(config)

    out: List[str] = [HEADER, "registry_version: 1", "prompts:"]
    for prompt_id in sorted(PROMPT_REGISTRY):
        template = PROMPT_REGISTRY[prompt_id]
        configs = used_by.get(prompt_id, [])
        out.append(f"  - prompt_id: {scalar(template.prompt_id)}")
        out.append(f"    version: {scalar(template.version)}")
        out.append(f"    status: {scalar('active' if configs else 'superseded')}")
        out.append(f"    configs: {scalar(configs)}")
        out.append(f"    allow_citations: {scalar(template.allow_citations)}")
        out.append(f"    requires_fewshot_legacy: {scalar(template.requires_fewshot)}")
        out.append(f"    fewshot_set: {scalar(template.fewshot_set)}")
        out.append(f"    fewshot_mode: {scalar(template.fewshot_mode)}")
        out.append(f"    context_format: {scalar(CONTEXT_FORMAT_VERSION if (template.fewshot_set and uses_context(template)) else None)}")
        out.append(f"    fingerprint_sha256: {scalar(prompt_fingerprint(prompt_id))}")
        out.append(f"    system: {block(template.system, 6)}")
        out.append(f"    user_template: {block(template.user_template, 6)}")

    out.append("fewshot_sets:")
    for name in sorted(FEWSHOT_SETS):
        fewshot = load_fewshot_set(name)
        out.append(f"  - name: {scalar(fewshot.name)}")
        out.append(f"    sha256: {scalar(fewshot.sha256)}")
        out.append("    source_split: \"train\"")
        out.append("    examples:")
        for example in fewshot.describe():
            out.append(f"      - {scalar(example)}")

    out.append("retrieval_presets:")
    for config in sorted(CONFIG_PRESETS):
        preset = CONFIG_PRESETS[config]
        out.append(
            f"  {config}: "
            + scalar({"mode": preset.mode, "strategy": preset.strategy, "use_query_filters": preset.use_query_filters})
        )
    from siram.generation.b6 import PROMPT_ID, Policy, controller_prompt

    out.append("agent_controllers:")
    for size in (4, 5, 6):
        meta = Policy("b4", size).describe()
        out.append(f"  - prompt_id: {scalar(PROMPT_ID)}")
        out.append(f"    tool_count: {size}")
        out.append(f"    fingerprint_sha256: {scalar(meta['controller_sha256'])}")
        out.append(f"    system: {block(controller_prompt(size), 6)}")
    from siram.generation import b6_v2

    for size in (4, 5, 6):
        meta = b6_v2.PolicyV2("b4", size).describe()
        out.append(f"  - prompt_id: {scalar(b6_v2.PROMPT_ID)}")
        out.append(f"    tool_count: {size}")
        out.append(f"    fingerprint_sha256: {scalar(meta['controller_sha256'])}")
        out.append(f"    system: {block(b6_v2.controller_prompt(size), 6)}")
    return "\n".join(out) + "\n"


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    args = parser.parse_args()
    text = build()
    if args.check:
        current = OUT.read_text(encoding="utf-8") if OUT.exists() else ""
        if current == text:
            print(f"OK: {OUT.relative_to(ROOT)} sinkron dengan kode")
            return 0
        print(f"BEDA: {OUT.relative_to(ROOT)} tidak sinkron; jalankan scripts/build_prompt_registry.py")
        return 1
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(text, encoding="utf-8", newline="\n")
    print(f"Ditulis {OUT} ({len(PROMPT_REGISTRY)} prompt)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
