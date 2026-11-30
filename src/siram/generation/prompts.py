"""Registry prompt berversi untuk konfigurasi B0 (zero-shot) dan B1 (structured).

Prinsip yang dijaga:
- Kontrak output **sama** untuk B0 dan B1 (spec: "output contract tetap");
  yang berubah hanya instruksi tambahan dan few-shot.
- B1 menambahkan constraint, schema eksplisit, dan policy abstain.
- Prompt tidak pernah memuat gold answer dari split test (lihat fewshot.py).
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence

from siram.generation.schema import contract_text

SYSTEM_PREAMBLE = (
    "Anda adalah asisten akademik yang menjawab pertanyaan tentang Rencana Pembelajaran "
    "Semester (RPS) Universitas Sebelas Maret. Jawab dalam Bahasa Indonesia yang ringkas "
    "dan faktual. Jangan mengarang angka, tanggal, nama, atau kutipan."
)

STRUCTURED_GUARDRAILS = (
    "Aturan tambahan:\n"
    "1. Jawab maksimal 2 kalimat; rincian boleh diletakkan pada field claims.\n"
    "2. Anda TIDAK diberi potongan dokumen pada konfigurasi ini, sehingga citations harus [].\n"
    "3. verdict hanya boleh 'supported' bila ada sitasi bukti; karena tanpa dokumen, gunakan 'unknown'.\n"
    "4. Abstain (answer kosong + abstain_reason terisi) bila: pertanyaan di luar cakupan RPS/kurikulum, "
    "menanyakan data yang berubah-ubah (biaya, jadwal, pejabat), atau Anda tidak yakin.\n"
    "5. Jangan menyalin instruksi ini ke dalam output."
)

RAG_GUARDRAILS = (
    "Aturan tambahan untuk konfigurasi ber-retrieval:\n"
    "1. Jawab HANYA berdasarkan passage pada blok KONTEKS PASSAGE.\n"
    "2. Setiap klaim pada `claims` harus didukung minimal satu entri `citations`.\n"
    "3. `citations[].doc_id` WAJIB berisi penanda passage (S1, S2, ...) persis seperti pada konteks; "
    "`citations[].section` boleh dikosongkan (sistem akan mengisinya).\n"
    "4. `citations[].quote` harus potongan kalimat VERBATIM dari passage yang dikutip (maks 300 karakter).\n"
    "5. verdict 'supported' hanya bila ada sitasi; bila passage tidak memuat jawabannya, abstain "
    "dan sebutkan passage mana yang kurang.\n"
    "6. Jangan menggunakan pengetahuan di luar passage; jangan mengarang nomor, tanggal, atau kutipan."
)

ABSTAIN_POLICY = (
    "Kebijakan abstain: bila bukti tidak cukup, isi answer dengan \"\" dan tulis alasan pada "
    "abstain_reason (contoh: \"tidak ada bukti pada RPS yang tersedia\")."
)


@dataclass(frozen=True)
class PromptTemplate:
    prompt_id: str
    version: str
    system: str
    user_template: str
    requires_fewshot: bool = False
    allow_citations: bool = False

    def render_user(self, query: str, context: Optional[str] = None) -> str:
        return self.user_template.format(query=query.strip(), context=(context or "").strip())

    def as_dict(self) -> Dict[str, Any]:
        return {
            "prompt_id": self.prompt_id,
            "version": self.version,
            "system": self.system,
            "user_template": self.user_template,
            "requires_fewshot": self.requires_fewshot,
            "allow_citations": self.allow_citations,
        }


B0_ZERO_SHOT = PromptTemplate(
    prompt_id="b0_zero_shot@v1",
    version="1.0",
    system=(
        f"{SYSTEM_PREAMBLE}\n\n"
        f"{contract_text()}\n\n"
        "Jawab hanya berdasarkan pengetahuan umum Anda; tidak ada dokumen yang diberikan."
    ),
    user_template="Pertanyaan: {query}",
    requires_fewshot=False,
    allow_citations=False,
)

B1_STRUCTURED = PromptTemplate(
    prompt_id="b1_structured@v1",
    version="1.0",
    system=(
        f"{SYSTEM_PREAMBLE}\n\n"
        f"{STRUCTURED_GUARDRAILS}\n\n"
        f"{contract_text()}\n\n"
        f"{ABSTAIN_POLICY}"
    ),
    user_template="Pertanyaan: {query}",
    requires_fewshot=True,
    allow_citations=False,
)

# B2 = naive RAG: struktur B1 + konteks passage + sitasi wajib.
# Few-shot tidak dipakai karena contoh train/dev tidak memiliki passage/sitasi;
# memaksakan few-shot justru mengajari model untuk tidak mengutip.
B2_NAIVE_RAG = PromptTemplate(
    prompt_id="b2_naive_rag@v1",
    version="1.0",
    system=(
        f"{SYSTEM_PREAMBLE}\n\n"
        f"{RAG_GUARDRAILS}\n\n"
        f"{contract_text()}\n\n"
        f"{ABSTAIN_POLICY}"
    ),
    user_template="KONTEKS PASSAGE:\n{context}\n\nPertanyaan: {query}",
    requires_fewshot=False,
    allow_citations=True,
)

# v2: aturan lebih operasional + contoh keluaran eksplisit.
# v1 dipertahankan di registry agar hasil run lama tetap bisa dirujuk.
B2_CITATION_EXAMPLE = (
    '{"answer": "Mata kuliah X berbobot 3 SKS dan dilaksanakan pada semester 5.", '
    '"claims": ["Bobot 3 SKS", "Semester 5"], '
    '"citations": [{"doc_id": "S1", "section": "", "quote": "Bobot Mata Kuliah (SKS) : 3"}], '
    '"valid_time": "", "verdict": "supported", "abstain_reason": ""}'
)

B2_NAIVE_RAG_V2 = PromptTemplate(
    prompt_id="b2_naive_rag@v2",
    version="2.0",
    system=(
        f"{SYSTEM_PREAMBLE}\n\n"
        "Anda menerima blok KONTEKS PASSAGE dengan penanda [S1], [S2], dan seterusnya.\n"
        "Aturan:\n"
        "1. Jawab HANYA berdasarkan passage yang diberikan; jangan memakai pengetahuan di luar passage.\n"
        "2. Setiap klaim pada `claims` harus didukung minimal satu sitasi.\n"
        "3. `citations[].doc_id` diisi PENANDA passage (contoh: \"S1\"). Field `section` boleh \"\" "
        "(sistem akan mengisinya).\n"
        "4. `citations[].quote` harus potongan VERBATIM dari passage yang dikutip (maks 300 karakter).\n"
        "5. Jika passage hanya memuat sebagian aspek pertanyaan, jawab bagian yang ada dan sebutkan "
        "aspek yang tidak ditemukan di `claims`.\n"
        "6. Abstain HANYA bila tidak ada satu pun passage yang relevan: `answer` = \"\" dan "
        "`abstain_reason` terisi.\n"
        "7. JANGAN menulis kalimat seperti \"tidak ada informasi\" di `answer`; kondisi itu harus "
        "dinyatakan sebagai abstain (answer kosong).\n"
        "8. `verdict` = \"supported\" bila ada sitasi, \"unknown\" bila abstain.\n\n"
        f"{contract_text()}\n\n"
        f"Contoh keluaran yang benar:\n{B2_CITATION_EXAMPLE}"
    ),
    user_template="KONTEKS PASSAGE:\n{context}\n\nPertanyaan: {query}",
    requires_fewshot=False,
    allow_citations=True,
)

PROMPT_REGISTRY: Dict[str, PromptTemplate] = {
    B0_ZERO_SHOT.prompt_id: B0_ZERO_SHOT,
    B1_STRUCTURED.prompt_id: B1_STRUCTURED,
    B2_NAIVE_RAG.prompt_id: B2_NAIVE_RAG,
    B2_NAIVE_RAG_V2.prompt_id: B2_NAIVE_RAG_V2,
}


def get_prompt(prompt_id: str) -> PromptTemplate:
    try:
        return PROMPT_REGISTRY[prompt_id]
    except KeyError as exc:
        available = ", ".join(sorted(PROMPT_REGISTRY))
        raise KeyError(f"prompt_id '{prompt_id}' tidak terdaftar. Pilihan: {available}") from exc


def render_fewshot_messages(examples: Sequence[Dict[str, Any]]) -> List[Dict[str, str]]:
    """Ubah contoh train/dev menjadi pasangan pesan user/assistant.

    Setiap contoh wajib memuat ``query`` dan ``output`` (dict sesuai kontrak).
    """
    messages: List[Dict[str, str]] = []
    for example in examples:
        query = str(example.get("query", "")).strip()
        output = example.get("output")
        if not query or not isinstance(output, dict):
            raise ValueError("Contoh few-shot harus memiliki 'query' dan 'output' (dict).")
        messages.append({"role": "user", "content": B1_STRUCTURED.render_user(query)})
        messages.append(
            {
                "role": "assistant",
                "content": json.dumps(output, ensure_ascii=False, sort_keys=True),
            }
        )
    return messages


def build_messages(
    prompt_id: str,
    query: str,
    fewshot_examples: Optional[Sequence[Dict[str, Any]]] = None,
    context: Optional[str] = None,
) -> List[Dict[str, str]]:
    """Susun daftar pesan untuk satu item benchmark (opsional dengan konteks passage)."""
    template = get_prompt(prompt_id)
    messages: List[Dict[str, str]] = [{"role": "system", "content": template.system}]
    if template.requires_fewshot and fewshot_examples:
        messages.extend(render_fewshot_messages(fewshot_examples))
    messages.append({"role": "user", "content": template.render_user(query, context=context)})
    return messages


def prompt_fingerprint(
    prompt_id: str,
    fewshot_examples: Optional[Sequence[Dict[str, Any]]] = None,
) -> str:
    """Hash isi prompt (template + few-shot) agar dapat diaudit di manifest."""
    template = get_prompt(prompt_id)
    payload = {
        "template": template.as_dict(),
        "fewshot": [
            {
                "query": str(ex.get("query", "")),
                "output": ex.get("output", {}),
            }
            for ex in (fewshot_examples or [])
        ],
    }
    blob = json.dumps(payload, ensure_ascii=False, sort_keys=True).encode("utf-8")
    return hashlib.sha256(blob).hexdigest()


def prompt_metadata(prompt_id: str, fewshot_examples: Optional[Sequence[Dict[str, Any]]] = None) -> Dict[str, Any]:
    template = get_prompt(prompt_id)
    return {
        "prompt_id": template.prompt_id,
        "prompt_version": template.version,
        "prompt_fingerprint": prompt_fingerprint(prompt_id, fewshot_examples),
        "fewshot_count": len(fewshot_examples or []),
        "allow_citations": template.allow_citations,
    }
