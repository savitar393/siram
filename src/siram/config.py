"""Konfigurasi jalur direktori dan parameter pipeline SIRAM."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, Optional, Tuple, Union

DEFAULT_EMBEDDING_MODEL = "intfloat/multilingual-e5-small"
# Revisi model yang dipakai saat artefak benchmark dibuat. Pin ini menjaga
# embedding tetap sama meskipun upstream mengubah branch main.
EMBEDDING_MODEL_REVISIONS: Dict[str, str] = {
    "intfloat/multilingual-e5-small": "614241f622f53c4eeff9890bdc4f31cfecc418b3",
}
# P3: reranker multibahasa. Model lama (ms-marco-MiniLM-L-6-v2) hanya dilatih untuk bahasa Inggris
# dan tetap terdaftar di RERANKER_MODEL_PROFILES agar hasil lama dapat direproduksi.
DEFAULT_RERANKER_MODEL = "BAAI/bge-reranker-v2-m3"
# Revisi diambil dari API metadata Hugging Face pada 2026-12-19 (model tidak digated).
RERANKER_MODEL_PROFILES: Dict[str, Dict[str, Any]] = {
    "BAAI/bge-reranker-v2-m3": {
        "revision": "953dc6f6f85a1b2dbfca4c34a2796e7dde08d41e",
        "max_length": 1024,
    },
    "cross-encoder/ms-marco-MiniLM-L-6-v2": {"revision": None, "max_length": 512, "legacy": True},
}
# 5.1: penilai NLI. Verifier B4 dan penilai metrik SENGAJA berbeda (arsitektur dan data latih berbeda)
# agar `Unsupported_Claim_Rate` tidak dinilai oleh model yang sama dengan yang memangkas klaim.
# Verifier: varian multibahasa yang dilatih juga pada bahasa Indonesia (`id` ada di daftar bahasa model;
# mDeBERTa-v3-base-mnli-xnli pilihan desain awal TIDAK memuat `id`). Revisi dari API metadata Hugging
# Face (2026-12-20); semua model tidak digated.
DEFAULT_NLI_VERIFIER_MODEL = "MoritzLaurer/mDeBERTa-v3-base-xnli-multilingual-nli-2mil7"
DEFAULT_NLI_JUDGE_MODEL = "joeddav/xlm-roberta-large-xnli"
NLI_MODEL_PROFILES: Dict[str, Dict[str, Any]] = {
    "MoritzLaurer/mDeBERTa-v3-base-xnli-multilingual-nli-2mil7": {
        "revision": "b5113eb38ab63efdd7f280f8c144ea8b13f978ce",
        "max_length": 512,
        "role": "verifier",
    },
    "joeddav/xlm-roberta-large-xnli": {
        "revision": "b227ee8435ceadfa86dc1368a34254e2838bf242",
        "max_length": 512,
        "role": "judge",
        # Repo ini hanya punya sentencepiece.bpe.model (tanpa tokenizer.json); mengubahnya butuh
        # protobuf yang cocok dan gagal di Colab (protobuf 6.x vs gencode 7.x). Berkas
        # sentencepiece.bpe.model repo ini IDENTIK dengan milik FacebookAI/xlm-roberta-large
        # (git blob sha1 db9af13b..., 5.069.051 byte, dicek via API Hugging Face 2026-12-20),
        # yang menyediakan tokenizer.json siap pakai. Dipakai hanya bila tokenizer asli gagal dimuat.
        "tokenizer_fallback": {
            "name": "FacebookAI/xlm-roberta-large",
            "revision": "c23d21b0620b635a76227c604d44e43a9f0ee389",
        },
    },
    "MoritzLaurer/mDeBERTa-v3-base-mnli-xnli": {
        "revision": "8adb042d524ecd5c26d3e3ba0e3fbcf7e2d0864c",
        "max_length": 512,
        "role": "legacy-design",
    },
}
# Model generator (B0-B6). Revisi di-pin (dari API metadata Hugging Face, 2026-12-19; model tidak digated)
# supaya Colab (vLLM) dan laptop (server PEFT) memuat bobot yang persis sama.
GENERATOR_MODEL_PROFILES: Dict[str, Dict[str, Any]] = {
    "Qwen/Qwen3-1.7B": {
        "revision": "70d244cc86ccca08cf5af4e1e306ecf908b1ad5e",
        "params": 2031739904,
        "served_name": "qwen3-1.7b",
    },
}
DEFAULT_QDRANT_URL = "http://localhost:6333"
DEFAULT_COLLECTION_PREFIX = "siram"
DEFAULT_GENERATION_MODEL = "qwen3:1.7B"
DEFAULT_OLLAMA_HOST = "http://localhost:11434"

# Profil model embedding: dimensi, batas token, dan prefix yang wajib dipakai
# konsisten saat indexing (`passage: `) maupun saat query (`query: `).
# Catatan: paraphrase-multilingual-MiniLM-L12-v2 hanya mendukung 128 token sehingga
# memotong mayoritas isi chunk (median 1.000-2.000 karakter) — jangan dipakai lagi.
EMBEDDING_MODEL_PROFILES: Dict[str, Dict[str, Any]] = {
    "intfloat/multilingual-e5-small": {
        "dim": 384,
        "max_seq_length": 512,
        "query_prefix": "query: ",
        "passage_prefix": "passage: ",
        "slug": "e5small",
    },
    "intfloat/multilingual-e5-base": {
        "dim": 768,
        "max_seq_length": 512,
        "query_prefix": "query: ",
        "passage_prefix": "passage: ",
        "slug": "e5base",
    },
    "BAAI/bge-m3": {
        "dim": 1024,
        "max_seq_length": 8192,
        "query_prefix": "",
        "passage_prefix": "",
        "slug": "bgem3",
    },
    "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2": {
        "dim": 384,
        "max_seq_length": 128,
        "query_prefix": "",
        "passage_prefix": "",
        "slug": "minilmmulti",
        "legacy": True,
    },
}
DEFAULT_CHUNKING_STRATEGIES: Tuple[str, ...] = (
    "fixed_small",
    "fixed_large",
    "section_aware",
    "hierarchical",
)

KNOWN_FAKULTAS_DIRS = {
    "FAPERTA",
    "FP",
    "FATISDA",
    "FEB",
    "FH",
    "FIB",
    "FK",
    "FKIP",
    "FMIPA",
    "FSRD",
    "FT",
    "SV",
    "FISIP",
    "FKOR",
    "FPSI",
    "FAPET",
    "SPS",
    "FAKULTAS_KEDOKTERAN",
    "FAKULTAS_MATEMATIKA_DAN_ILMU_PENGETAHUAN_ALAM",
}

_IGNORED_SCAN_DIRS = {".git", ".venv", "venv", "__pycache__", "node_modules", ".pytest_cache"}


def _contains_faculty_dirs(directory: Path) -> bool:
    try:
        return any(
            child.is_dir() and child.name.upper() in KNOWN_FAKULTAS_DIRS
            for child in directory.iterdir()
        )
    except OSError:
        return False


def _unwrap_nested_dataset_dir(candidate: Path) -> Path:
    """Buka satu lapis folder 'dataset/dataset' jika struktur dataset bersarang."""
    if _contains_faculty_dirs(candidate):
        return candidate
    nested = candidate / "dataset"
    if nested.is_dir() and _contains_faculty_dirs(nested):
        return nested
    return candidate


def resolve_dataset_dir(custom_path: Optional[Union[str, Path]] = None) -> Path:
    """Deteksi otomatis root direktori dataset RPS (lokal maupun Google Colab)."""
    if custom_path:
        p = Path(custom_path)
        if p.exists() and p.is_dir():
            return _unwrap_nested_dataset_dir(p)

    candidates = [
        Path("dataset/dataset"),
        Path("dataset"),
        Path("nlp/dataset"),
        Path("../dataset"),
        Path("../nlp/dataset"),
        Path("data/dataset"),
        Path("data/raw_rps"),
        Path("/content/dataset"),
        Path("/content/nlp/dataset"),
        Path("/content/drive/MyDrive/nlp/dataset"),
        Path("/content/drive/MyDrive/dataset"),
        Path("/content/drive/My Drive/nlp/dataset"),
        Path("/content/drive/My Drive/dataset"),
    ]
    for cand in candidates:
        if cand.exists() and cand.is_dir():
            return _unwrap_nested_dataset_dir(cand)

    search_roots = [Path.cwd(), Path("/content")]
    for root in search_roots:
        if not root.exists():
            continue
        try:
            for d in root.rglob("*"):
                if not d.is_dir():
                    continue
                if any(part in _IGNORED_SCAN_DIRS for part in d.parts):
                    continue
                if d.name.upper() in KNOWN_FAKULTAS_DIRS:
                    return d.parent
                if d.name.lower() in ("dataset", "raw_rps"):
                    return _unwrap_nested_dataset_dir(d)
        except OSError:
            continue

    return Path("dataset")


@dataclass
class PipelineConfig:
    """Konfigurasi terpusat untuk pipeline ingestion, chunking, indexing, dan evaluasi IR."""

    dataset_dir: Optional[Path] = None
    processed_dir: Path = Path("data/processed")
    chroma_dir: Path = Path("data/chroma_db")  # dipertahankan agar artefak lama tetap terbaca
    embeddings_dir: Path = Path("data/embeddings")
    qdrant_url: str = DEFAULT_QDRANT_URL
    collection_prefix: str = DEFAULT_COLLECTION_PREFIX
    benchmark_dir: Path = Path("data/benchmark")
    use_sample: bool = False
    sample_size: int = 50
    random_seed: int = 42
    near_dup_threshold: float = 0.92
    embedding_model_name: str = DEFAULT_EMBEDDING_MODEL
    reranker_model_name: str = DEFAULT_RERANKER_MODEL
    chunking_strategies: Tuple[str, ...] = field(default_factory=lambda: DEFAULT_CHUNKING_STRATEGIES)
    batch_size: int = 64
    max_benchmark_queries: int = 60

    def __post_init__(self) -> None:
        if self.dataset_dir is None:
            self.dataset_dir = resolve_dataset_dir()
        else:
            self.dataset_dir = _unwrap_nested_dataset_dir(Path(self.dataset_dir))
        self.processed_dir = Path(self.processed_dir)
        self.chroma_dir = Path(self.chroma_dir)
        self.embeddings_dir = Path(self.embeddings_dir)
        self.benchmark_dir = Path(self.benchmark_dir)

    def ensure_dirs(self) -> None:
        self.processed_dir.mkdir(parents=True, exist_ok=True)
        self.chroma_dir.mkdir(parents=True, exist_ok=True)
        self.embeddings_dir.mkdir(parents=True, exist_ok=True)
        self.benchmark_dir.mkdir(parents=True, exist_ok=True)

    @property
    def corpus_path(self) -> Path:
        return self.processed_dir / "corpus_structured.jsonl"

    @property
    def ingestion_stats_path(self) -> Path:
        return self.processed_dir / "ingestion_stats.json"

    @property
    def source_register_path(self) -> Path:
        return self.processed_dir / "source_register.json"

    @property
    def index_manifest_path(self) -> Path:
        return self.processed_dir / "index_manifest.json"

    @property
    def qdrant_manifest_path(self) -> Path:
        return self.processed_dir / "index_manifest_qdrant.json"

    @property
    def benchmark_path(self) -> Path:
        return self.processed_dir / "benchmark_queries.jsonl"

    @property
    def report_path(self) -> Path:
        return self.processed_dir / "evaluation_report.json"

    def chunks_path(self, strategy: str) -> Path:
        return self.processed_dir / f"chunks_{strategy}.jsonl"

    def embeddings_path(self, strategy: str, model_name: Optional[str] = None) -> Path:
        """Path berkas embedding (npz) untuk satu strategi chunking."""
        model_name = model_name or self.embedding_model_name
        slug = embedding_slug(model_name)
        return self.embeddings_dir / f"{strategy}_{slug}.npz"

    def collection_name(self, strategy: str, model_name: Optional[str] = None) -> str:
        """Nama koleksi Qdrant yang memuat strategi + model + dimensi (anti-tabrakan)."""
        model_name = model_name or self.embedding_model_name
        profile = EMBEDDING_MODEL_PROFILES.get(model_name, {})
        slug = embedding_slug(model_name)
        dim = profile.get("dim", "dim")
        return f"{self.collection_prefix}_{strategy}_{slug}_{dim}"


def embedding_slug(model_name: str) -> str:
    """Slug pendek dari nama model embedding, dipakai pada nama berkas/koleksi."""
    profile = EMBEDDING_MODEL_PROFILES.get(model_name)
    if profile and profile.get("slug"):
        return str(profile["slug"])
    return "".join(ch for ch in model_name.split("/")[-1].lower() if ch.isalnum())[:24] or "model"
