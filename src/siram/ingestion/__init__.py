"""Submodul ingestion: pemindaian dataset, ekstraksi PDF, parsing metadata, dan deduplikasi."""

from siram.ingestion.corpus import (
    build_source_register,
    build_structured_corpus,
    compute_corpus_content_sha256,
    compute_word_shingles,
    jaccard_similarity,
    load_corpus,
    save_corpus,
    save_source_register,
)
from siram.ingestion.extractor import (
    PDF_BACKEND,
    derive_effective_date,
    extract_rps_metadata_and_sections,
    extract_text_from_pdf,
    normalize_rps_text,
    parse_filename_fallback,
)
from siram.ingestion.scanner import (
    FAKULTAS_CANONICAL_MAP,
    normalize_fakultas_folder,
    parse_prodi_folder,
    scan_dataset_directory,
    select_stratified_sample,
)

__all__ = [
    "FAKULTAS_CANONICAL_MAP",
    "PDF_BACKEND",
    "build_source_register",
    "build_structured_corpus",
    "compute_corpus_content_sha256",
    "compute_word_shingles",
    "derive_effective_date",
    "extract_rps_metadata_and_sections",
    "extract_text_from_pdf",
    "jaccard_similarity",
    "load_corpus",
    "normalize_fakultas_folder",
    "normalize_rps_text",
    "parse_filename_fallback",
    "parse_prodi_folder",
    "save_corpus",
    "save_source_register",
    "scan_dataset_directory",
    "select_stratified_sample",
]
