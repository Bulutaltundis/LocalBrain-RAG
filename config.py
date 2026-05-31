"""
LocalBrain RAG - Merkezi Yapılandırma
=====================================
Tüm ayarlar tek yerden. İstediğin değeri ortam değişkeni (.env) ile de override edebilirsin.
"""
from __future__ import annotations
import os
from pathlib import Path

# ---------------------------------------------------------------------------
# OFFLINE MOD (internet yokken kritik!)
# ---------------------------------------------------------------------------
# HuggingFace, model cache'de olsa bile başlangıçta "güncel mi?" diye internete
# HEAD isteği atar. İnternet yoksa bu 5 kez retry edip uzun gecikme yaratır.
# Aşağıdaki ayarlar HF'i tamamen offline'a alır -> cache'deki modeli direkt kullanır.
# İnternetin varsa ve modeli güncellemek istersen: .env -> LB_OFFLINE=false
_OFFLINE = os.getenv("LB_OFFLINE", "true").lower() in {"1", "true", "yes"}
if _OFFLINE:
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
    os.environ.setdefault("HF_DATASETS_OFFLINE", "1")
    # gereksiz telemetri/bağlantı denemelerini de kapat
    os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")

# --- Dizinler ---
BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = Path(os.getenv("LB_DATA_DIR", BASE_DIR / "data"))      # indekslenecek dosyalar
DB_DIR = Path(os.getenv("LB_DB_DIR", BASE_DIR / "db"))            # ChromaDB kalıcı depo
COLLECTION_NAME = os.getenv("LB_COLLECTION", "localbrain")

# --- LLM (Ollama) ---
OLLAMA_BASE_URL = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")
LLM_MODEL = os.getenv("LB_LLM_MODEL", "qwen2.5-coder:7b")
LLM_TEMPERATURE = float(os.getenv("LB_LLM_TEMPERATURE", "0.1"))

# --- Embedding ---
# Seçenekler:
#   "hf"     -> sentence-transformers (lokal, Ollama'dan bağımsız)  [VARSAYILAN/ÖNERİLEN]
#   "ollama" -> Ollama üzerinden (örn. nomic-embed-text)
EMBEDDING_BACKEND = os.getenv("LB_EMBEDDING_BACKEND", "hf")

# HF backend modeli. bge-m3 çok dilli + kod/doküman için güçlü.
# Daha hafif/hızlı isteğe: "sentence-transformers/all-MiniLM-L6-v2"
HF_EMBEDDING_MODEL = os.getenv("LB_HF_EMBEDDING_MODEL", "BAAI/bge-m3")

# Ollama backend modeli (EMBEDDING_BACKEND="ollama" ise kullanılır)
OLLAMA_EMBEDDING_MODEL = os.getenv("LB_OLLAMA_EMBEDDING_MODEL", "nomic-embed-text")

# --- Chunking ---
CHUNK_SIZE = int(os.getenv("LB_CHUNK_SIZE", "1000"))
CHUNK_OVERLAP = int(os.getenv("LB_CHUNK_OVERLAP", "150"))
CODE_CHUNK_SIZE = int(os.getenv("LB_CODE_CHUNK_SIZE", "1200"))
CODE_CHUNK_OVERLAP = int(os.getenv("LB_CODE_CHUNK_OVERLAP", "200"))

# --- Retrieval ---
TOP_K = int(os.getenv("LB_TOP_K", "4"))

# --- Hibrit arama (BM25 + vektör) ---
# True ise EnsembleRetriever (sparse BM25 + dense vektör) kullanılır.
HYBRID_SEARCH = os.getenv("LB_HYBRID_SEARCH", "true").lower() in {"1", "true", "yes"}
# Ağırlıklar: [BM25, vektör]. Toplamı 1 olması gerekmez ama önerilir.
BM25_WEIGHT = float(os.getenv("LB_BM25_WEIGHT", "0.4"))
VECTOR_WEIGHT = float(os.getenv("LB_VECTOR_WEIGHT", "0.6"))
# Hibrit/aday aşamada kaç doküman çekilsin (reranker'a girecek havuz).
FETCH_K = int(os.getenv("LB_FETCH_K", "12"))

# --- Reranker (cross-encoder) ---
# True ise aday havuzu reranker ile yeniden sıralanır, en iyi TOP_K kalır.
USE_RERANKER = os.getenv("LB_USE_RERANKER", "true").lower() in {"1", "true", "yes"}
RERANKER_MODEL = os.getenv("LB_RERANKER_MODEL", "BAAI/bge-reranker-v2-m3")

# --- Streaming ---
STREAMING = os.getenv("LB_STREAMING", "true").lower() in {"1", "true", "yes"}

# --- Desteklenen dosya uzantıları -> tip eşleşmesi ---
# "code" tipindekiler dil-bazlı splitter ile, "doc" olanlar genel splitter ile bölünür.
EXTENSION_MAP: dict[str, str] = {
    # Kod
    ".py": "python",
    ".js": "js",
    ".ts": "ts",
    ".jsx": "js",
    ".tsx": "ts",
    ".cpp": "cpp",
    ".cc": "cpp",
    ".cxx": "cpp",
    ".h": "cpp",
    ".hpp": "cpp",
    ".ino": "cpp",        # Arduino / ESP32
    ".c": "c",
    ".java": "java",
    ".go": "go",
    ".rs": "rust",
    ".rb": "ruby",
    ".php": "php",
    ".cs": "csharp",
    ".swift": "swift",
    ".kt": "kotlin",
    ".scala": "scala",
    ".sol": "sol",
    ".html": "html",
    # Doküman
    ".md": "markdown",
    ".markdown": "markdown",
    ".txt": "text",
    ".rst": "text",
    ".pdf": "pdf",
    ".json": "text",
    ".yaml": "text",
    ".yml": "text",
    ".csv": "text",
}

# LangChain Language enum'una doğrudan map edilebilenler (dil-bazlı kod bölme)
LANGCHAIN_CODE_LANGUAGES = {
    "python", "js", "ts", "cpp", "c", "java", "go", "rust", "ruby",
    "php", "csharp", "swift", "kotlin", "scala", "sol", "html", "markdown",
}


def describe() -> str:
    """Aktif yapılandırmayı okunaklı string olarak döndürür (CLI/WebUI'de gösterim için)."""
    if EMBEDDING_BACKEND == "ollama":
        emb = f"Ollama: {OLLAMA_EMBEDDING_MODEL}"
    else:
        emb = f"HuggingFace: {HF_EMBEDDING_MODEL}"
    retrieval = "Hibrit (BM25+vektör)" if HYBRID_SEARCH else "Sadece vektör"
    rerank = f"Açık ({RERANKER_MODEL})" if USE_RERANKER else "Kapalı"
    return (
        f"LLM         : {LLM_MODEL} (temp={LLM_TEMPERATURE}) @ {OLLAMA_BASE_URL}\n"
        f"Embedding   : {emb}\n"
        f"Vektör DB   : {DB_DIR}  [collection: {COLLECTION_NAME}]\n"
        f"Veri klasörü: {DATA_DIR}\n"
        f"Chunk       : doc={CHUNK_SIZE}/{CHUNK_OVERLAP}  code={CODE_CHUNK_SIZE}/{CODE_CHUNK_OVERLAP}\n"
        f"Retrieval   : {retrieval}  (fetch_k={FETCH_K} -> top_k={TOP_K})\n"
        f"Reranker    : {rerank}\n"
        f"Streaming   : {'Açık' if STREAMING else 'Kapalı'}"
    )
