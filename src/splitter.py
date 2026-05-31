"""
Akıllı parçalama (chunking)
==========================
Dosya tipine göre farklı splitter seçer:
 - Kod dosyaları  -> RecursiveCharacterTextSplitter.from_language(...) (dil-bazlı,
   fonksiyon/class sınırlarını korumaya çalışır = "semantic-ish chunking")
 - Doküman/metin  -> standart RecursiveCharacterTextSplitter

Bu, planındaki "Chunking Stratejisi" sırrının uygulanmış halidir.
"""
from __future__ import annotations

from langchain_text_splitters import RecursiveCharacterTextSplitter, Language

try:
    import config
except ImportError:  # pragma: no cover
    from .. import config  # type: ignore


# config'teki dil isimlerini LangChain Language enum'una eşle
_LANG_ENUM = {
    "python": Language.PYTHON,
    "js": Language.JS,
    "ts": Language.TS,
    "cpp": Language.CPP,
    "c": Language.C,
    "java": Language.JAVA,
    "go": Language.GO,
    "rust": Language.RUST,
    "ruby": Language.RUBY,
    "php": Language.PHP,
    "csharp": Language.CSHARP,
    "swift": Language.SWIFT,
    "kotlin": Language.KOTLIN,
    "scala": Language.SCALA,
    "sol": Language.SOL,
    "html": Language.HTML,
    "markdown": Language.MARKDOWN,
}


def get_splitter_for(lang: str) -> RecursiveCharacterTextSplitter:
    """
    Verilen dil/tip etiketine uygun bir splitter döndürür.
    lang: config.EXTENSION_MAP değerlerinden biri (örn. "python", "markdown", "text", "pdf").
    """
    enum = _LANG_ENUM.get(lang)
    if enum is not None:
        # Dil-bazlı: ayraçlar o dilin sözdizimine göre seçilir (def, class, {} vb.)
        return RecursiveCharacterTextSplitter.from_language(
            language=enum,
            chunk_size=config.CODE_CHUNK_SIZE,
            chunk_overlap=config.CODE_CHUNK_OVERLAP,
        )

    # Genel metin/doküman (text, pdf, json, yaml...)
    return RecursiveCharacterTextSplitter(
        chunk_size=config.CHUNK_SIZE,
        chunk_overlap=config.CHUNK_OVERLAP,
        separators=["\n\n", "\n", ". ", " ", ""],
    )
