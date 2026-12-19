"""Registry prompt berversi untuk konfigurasi B0-B5.

Prinsip yang dijaga:
- Kontrak output **sama** untuk seluruh konfigurasi (spec: "output contract tetap");
  yang berubah hanya instruksi tambahan, few-shot, dan konteks.
- B1 menambahkan constraint, schema eksplisit, dan policy abstain.
- Prompt tidak pernah memuat gold answer dari split test (lihat fewshot.py).

Kerangka tunggal (P6), dipakai ``b0@v2``, ``b1@v2`` dan ``b2_rag@v3`` (B2-B5):

    system  = PERAN + KONTRAK JSON v2 + [KEBIJAKAN ABSTAIN] + ATURAN SUMBER
    few-shot= 4 pasang user/assistant dari ``fewshot_v1`` (B1: tanpa konteks, B2-B5: berkonteks)
    user    = [KONTEKS PASSAGE] + Pertanyaan

Hanya blok ATURAN SUMBER dan ada/tidaknya konteks yang berbeda antar konfigurasi sehingga
selisih skor B0->B1->B2 dapat diatribusikan ke satu sebab. B3a/B3/B4/B5 memakai teks prompt
B2 apa adanya. Versi lama (v1/v2) tetap terdaftar agar hasil lama dapat dirujuk.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence

from siram.generation.fewshot import example_context, example_output, load_fewshot_set
from siram.generation.rag import CONTEXT_FORMAT_VERSION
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
    # Set few-shot tetap berversi (mis. "fewshot_v1"); bila terisi, contoh selalu dari set ini
    # dan ``fewshot_mode`` menentukan apakah contoh dirender dengan konteks passage.
    fewshot_set: Optional[str] = None
    fewshot_mode: str = "none"  # "none" | "no_context" | "with_context"

    def render_user(self, query: str, context: Optional[str] = None) -> str:
        return self.user_template.format(query=query.strip(), context=(context or "").strip())

    def as_dict(self) -> Dict[str, Any]:
        data = {
            "prompt_id": self.prompt_id,
            "version": self.version,
            "system": self.system,
            "user_template": self.user_template,
            "requires_fewshot": self.requires_fewshot,
            "allow_citations": self.allow_citations,
        }
        if self.fewshot_set:  # kunci baru hanya untuk prompt baru: fingerprint prompt lama tetap
            data["fewshot_set"] = self.fewshot_set
            data["fewshot_mode"] = self.fewshot_mode
        return data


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

# ---------------------------------------------------------------------------
# Kerangka tunggal v2/v3 (P6)
# ---------------------------------------------------------------------------
NO_DOC_RULES_V2 = (
    "Aturan sumber (tanpa dokumen):\n"
    "1. Tidak ada dokumen yang diberikan: citations harus [], verdict 'unknown', dan valid_time \"\" "
    "karena versi dan tanggal efektif RPS hanya dapat dipastikan dari dokumen.\n"
    "2. Jangan mengarang angka, tanggal, nama, atau kutipan."
)

B1_GUARDRAILS_V2 = (
    "Aturan tambahan:\n"
    "1. Jawab maksimal 2 kalimat; rincian atomik diletakkan pada claims.\n"
    "2. claims hanya berisi klaim faktual positif; keterbatasan jawaban dinyatakan di answer.\n"
    "3. Abstain (answer kosong + abstain_reason terisi) bila: pertanyaan di luar cakupan RPS/kurikulum, "
    "menanyakan data yang berubah-ubah (biaya, jadwal, pejabat), menanyakan versi atau tanggal efektif "
    "RPS tertentu, atau Anda tidak yakin.\n"
    "4. Jangan menyalin instruksi ini ke dalam output."
)

RAG_RULES_V3 = (
    "Anda menerima blok KONTEKS PASSAGE dengan penanda [S1], [S2], dan seterusnya.\n"
    "Aturan sumber:\n"
    "1. Jawab HANYA berdasarkan passage yang diberikan; jangan memakai pengetahuan di luar passage.\n"
    "2. Setiap klaim pada claims harus didukung minimal satu sitasi; claims hanya berisi klaim faktual "
    "positif.\n"
    "3. citations[].doc_id diisi PENANDA passage (contoh: \"S1\"); section boleh \"\" (sistem akan "
    "mengisinya).\n"
    "4. citations[].quote harus potongan VERBATIM dari passage yang dikutip (maks 300 karakter).\n"
    "5. Jika passage hanya memuat sebagian aspek pertanyaan, jawab bagian yang ada dan nyatakan aspek "
    "yang tidak ditemukan di dalam answer (bukan di claims).\n"
    "6. Abstain HANYA bila tidak ada satu pun passage yang relevan: answer \"\" dan abstain_reason "
    "terisi. Jangan menulis \"tidak ada informasi\" di answer sebagai pengganti abstain.\n"
    "7. valid_time: salin versi dan tanggal efektif dari 'Versi:' dan 'Efektif:' pada header passage yang "
    "dipakai, berformat \"YYYY-vN, efektif YYYY-MM-DD\". Wajib diisi bila pertanyaan menyangkut versi, "
    "tanggal, atau keberlakuan RPS. Bila passage memuat lebih dari satu versi, pilih versi yang ditanyakan "
    "dan jangan menyebut versi lain. Bila ditanya apakah RPS efektif tahun tertentu sudah ada dan passage "
    "hanya memuat versi lain, jawab bahwa belum ada dan sebutkan versi yang tercatat.\n"
    "8. verdict = \"supported\" bila ada sitasi, \"unknown\" bila abstain."
)

B0_ZERO_SHOT_V2 = PromptTemplate(
    prompt_id="b0_zero_shot@v2",
    version="2.0",
    system=(
        f"{SYSTEM_PREAMBLE}\n\n"
        f"{contract_text(2)}\n\n"
        f"{NO_DOC_RULES_V2}\n"
        "Jawab hanya berdasarkan pengetahuan umum Anda."
    ),
    user_template="Pertanyaan: {query}",
    requires_fewshot=False,
    allow_citations=False,
)

B1_STRUCTURED_V2 = PromptTemplate(
    prompt_id="b1_structured@v2",
    version="2.0",
    system=(
        f"{SYSTEM_PREAMBLE}\n\n"
        f"{contract_text(2)}\n\n"
        f"{ABSTAIN_POLICY}\n\n"
        f"{NO_DOC_RULES_V2}\n\n"
        f"{B1_GUARDRAILS_V2}"
    ),
    user_template="Pertanyaan: {query}",
    requires_fewshot=False,
    allow_citations=False,
    fewshot_set="fewshot_v1",
    fewshot_mode="no_context",
)

# B2 = B1 + konteks retrieval. Dipakai juga oleh B3a, B3, B4, dan B5 (retrieval/verifier/adapter
# yang berubah, bukan prompt), sehingga delta antar-konfigurasi tidak tercampur efek prompt.
B2_RAG_V3 = PromptTemplate(
    prompt_id="b2_rag@v3",
    version="3.0",
    system=(
        f"{SYSTEM_PREAMBLE}\n\n"
        f"{contract_text(2)}\n\n"
        f"{ABSTAIN_POLICY}\n\n"
        f"{RAG_RULES_V3}"
    ),
    user_template="KONTEKS PASSAGE:\n{context}\n\nPertanyaan: {query}",
    requires_fewshot=False,
    allow_citations=True,
    fewshot_set="fewshot_v1",
    fewshot_mode="with_context",
)

PROMPT_REGISTRY: Dict[str, PromptTemplate] = {
    B0_ZERO_SHOT.prompt_id: B0_ZERO_SHOT,
    B1_STRUCTURED.prompt_id: B1_STRUCTURED,
    B2_NAIVE_RAG.prompt_id: B2_NAIVE_RAG,
    B2_NAIVE_RAG_V2.prompt_id: B2_NAIVE_RAG_V2,
    B0_ZERO_SHOT_V2.prompt_id: B0_ZERO_SHOT_V2,
    B1_STRUCTURED_V2.prompt_id: B1_STRUCTURED_V2,
    B2_RAG_V3.prompt_id: B2_RAG_V3,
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


def uses_context(template: PromptTemplate) -> bool:
    return "{context}" in template.user_template


def fewshot_set_messages(template: PromptTemplate) -> List[Dict[str, str]]:
    """Pasangan user/assistant dari set few-shot tetap milik ``template``."""
    if not template.fewshot_set or template.fewshot_mode == "none":
        return []
    with_context = template.fewshot_mode == "with_context"
    messages: List[Dict[str, str]] = []
    for example in load_fewshot_set(template.fewshot_set).examples:
        context = example_context(example) if with_context else None
        messages.append({"role": "user", "content": template.render_user(example["query"], context=context)})
        messages.append(
            {
                "role": "assistant",
                # urutan field = urutan kontrak (answer lebih dulu); bukan sort_keys
                "content": json.dumps(example_output(example, with_context), ensure_ascii=False),
            }
        )
    return messages


def build_messages(
    prompt_id: str,
    query: str,
    fewshot_examples: Optional[Sequence[Dict[str, Any]]] = None,
    context: Optional[str] = None,
) -> List[Dict[str, str]]:
    """Susun daftar pesan untuk satu item benchmark (opsional dengan konteks passage).

    Prompt dengan ``fewshot_set`` selalu memakai set tetapnya; ``fewshot_examples`` hanya
    berlaku untuk prompt lama ``requires_fewshot=True``.
    """
    template = get_prompt(prompt_id)
    messages: List[Dict[str, str]] = [{"role": "system", "content": template.system}]
    if template.fewshot_set:
        messages.extend(fewshot_set_messages(template))
    elif template.requires_fewshot and fewshot_examples:
        messages.extend(render_fewshot_messages(fewshot_examples))
    messages.append({"role": "user", "content": template.render_user(query, context=context)})
    return messages


def prompt_fingerprint(
    prompt_id: str,
    fewshot_examples: Optional[Sequence[Dict[str, Any]]] = None,
) -> str:
    """Hash isi prompt (template + few-shot) agar dapat diaudit di manifest."""
    template = get_prompt(prompt_id)
    payload: Dict[str, Any] = {
        "template": template.as_dict(),
        "fewshot": [
            {
                "query": str(ex.get("query", "")),
                "output": ex.get("output", {}),
            }
            for ex in (fewshot_examples or [])
        ],
    }
    if template.fewshot_set:
        payload["fewshot_set_sha256"] = load_fewshot_set(template.fewshot_set).sha256
    if template.fewshot_set and uses_context(template):
        # format baris penanda memengaruhi teks prompt (termasuk konteks few-shot) walau template sama.
        # Hanya prompt baru yang memuatnya agar fingerprint prompt lama (v1/v2) tidak berubah.
        payload["context_format"] = CONTEXT_FORMAT_VERSION
    blob = json.dumps(payload, ensure_ascii=False, sort_keys=True).encode("utf-8")
    return hashlib.sha256(blob).hexdigest()


def prompt_metadata(prompt_id: str, fewshot_examples: Optional[Sequence[Dict[str, Any]]] = None) -> Dict[str, Any]:
    template = get_prompt(prompt_id)
    meta = {
        "prompt_id": template.prompt_id,
        "prompt_version": template.version,
        "prompt_fingerprint": prompt_fingerprint(prompt_id, fewshot_examples),
        "fewshot_count": len(fewshot_examples or []),
        "allow_citations": template.allow_citations,
    }
    if template.fewshot_set and uses_context(template):
        meta["context_format"] = CONTEXT_FORMAT_VERSION
    if template.fewshot_set:
        fewshot = load_fewshot_set(template.fewshot_set)
        meta.update(
            {
                "fewshot_count": len(fewshot.examples),
                "fewshot_set": fewshot.name,
                "fewshot_set_sha256": fewshot.sha256,
                "fewshot_mode": template.fewshot_mode,
            }
        )
    return meta
