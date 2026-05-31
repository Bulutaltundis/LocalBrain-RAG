"""
Embedding factory
=================
Tek bir yerden embedding nesnesi üretir. KRİTİK KURAL:
ingest (indeksleme) ve query (sorgu) AYNI embedding modelini kullanmalıdır,
aksi halde retrieval bozulur. Bu fonksiyonu hem ingest hem engine kullanır,
böylece tutarlılık garanti altına alınır.
"""
from __future__ import annotations
import sys

# config'i hem paket içinden hem kök dizinden çalışınca bulabilmek için
try:
    import config
except ImportError:  # pragma: no cover
    from .. import config  # type: ignore


def get_embeddings():
    """Aktif backend'e göre LangChain Embeddings nesnesi döndürür."""
    backend = config.EMBEDDING_BACKEND.lower()

    if backend == "ollama":
        from langchain_ollama import OllamaEmbeddings
        return OllamaEmbeddings(
            model=config.OLLAMA_EMBEDDING_MODEL,
            base_url=config.OLLAMA_BASE_URL,
        )

    # Varsayılan: HuggingFace / sentence-transformers (lokal)
    from langchain_huggingface import HuggingFaceEmbeddings
    return HuggingFaceEmbeddings(
        model_name=config.HF_EMBEDDING_MODEL,
        model_kwargs={"device": "cpu"},          # GPU varsa "cuda" yapabilirsin
        encode_kwargs={"normalize_embeddings": True},
    )


def embedding_fingerprint() -> str:
    """DB ile sorgunun aynı modelle yapıldığını doğrulamak için imza üretir."""
    if config.EMBEDDING_BACKEND.lower() == "ollama":
        return f"ollama::{config.OLLAMA_EMBEDDING_MODEL}"
    return f"hf::{config.HF_EMBEDDING_MODEL}"
