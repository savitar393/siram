"""Utilitas B5 (LoRA/QLoRA) yang tidak membutuhkan torch.

Modul ini sengaja dipisahkan dari dependensi training agar pipeline data,
validasi, dan audit leakage bisa diuji tanpa GPU. Import ``torch``,
``transformers``, dan ``peft`` hanya dilakukan di dalam fungsi training/serving.
"""

from siram.generation.b5.config import (
    B5DataConfig,
    B5ServeConfig,
    B5TrainConfig,
    load_b5_data_config,
    load_b5_serve_config,
    load_b5_train_config,
)
from siram.generation.b5.data import (
    B5_PROMPT_ID,
    assert_no_leakage,
    attach_oracle_evidence,
    build_target_from_record,
    build_training_example,
    corpus_by_doc_id,
    excluded_doc_and_course_ids,
    load_corpus_docs,
    normalize_ws,
    split_sentences,
    validate_messages,
    validate_target,
)
from siram.generation.b5.synthetic import generate_synthetic_examples

__all__ = [
    "B5DataConfig",
    "B5ServeConfig",
    "B5TrainConfig",
    "B5_PROMPT_ID",
    "assert_no_leakage",
    "attach_oracle_evidence",
    "build_target_from_record",
    "build_training_example",
    "corpus_by_doc_id",
    "excluded_doc_and_course_ids",
    "generate_synthetic_examples",
    "load_b5_data_config",
    "load_b5_serve_config",
    "load_b5_train_config",
    "load_corpus_docs",
    "normalize_ws",
    "split_sentences",
    "validate_messages",
    "validate_target",
]
