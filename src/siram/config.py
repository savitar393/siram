"""Konfigurasi jalur direktori dan parameter pipeline SIRAM."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional, Tuple, Union

DEFAULT_EMBEDDING_MODEL = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
DEFAULT_RERANKER_MODEL = "cross-encoder/ms-marco-MiniLM-L-6-v2"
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
    chroma_dir: Path = Path("data/chroma_db")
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
        self.benchmark_dir = Path(self.benchmark_dir)

    def ensure_dirs(self) -> None:
        self.processed_dir.mkdir(parents=True, exist_ok=True)
        self.chroma_dir.mkdir(parents=True, exist_ok=True)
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
    def benchmark_path(self) -> Path:
        return self.processed_dir / "benchmark_queries.jsonl"

    @property
    def report_path(self) -> Path:
        return self.processed_dir / "evaluation_report.json"

    def chunks_path(self, strategy: str) -> Path:
        return self.processed_dir / f"chunks_{strategy}.jsonl"

    def collection_name(self, strategy: str) -> str:
        return f"rps_{strategy}"
