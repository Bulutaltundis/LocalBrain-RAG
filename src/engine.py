"""
RAG Motoru (Faz 3) — Hibrit arama + Reranker + Streaming
========================================================
ChromaDB + Ollama LLM'i birbirine bağlar. Güncel LangChain API'si (LCEL).
 - Retrieval: src/retriever.build_retriever (hibrit BM25+vektör, reranker)
 - Streaming: token token cevap (ask_stream)
deprecated RetrievalQA / qa.run() KULLANILMAZ.
"""
from __future__ import annotations
from typing import Any, Iterator

try:
    import config
    from src.embeddings import get_embeddings
    from src.retriever import build_retriever
except ImportError:
    import config  # type: ignore
    from embeddings import get_embeddings  # type: ignore
    from retriever import build_retriever  # type: ignore


SYSTEM_PROMPT = (
    "Aşağıdaki BAĞLAM, kullanıcının kendi belgelerinden alınmış GERÇEK ve GÜVENİLİR "
    "metin parçalarıdır. Görevin: SORUYU bu bağlamdaki bilgileri kullanarak Türkçe, "
    "açık ve ayrıntılı şekilde cevaplamaktır.\n\n"
    "KURALLAR:\n"
    "1. Bağlamda soruyla ilgili bilgi VARSA, onu özetleyerek/açıklayarak cevap ver. "
    "Bilgi orada olduğu sürece ASLA 'bilgi yok' deme.\n"
    "2. Bağlam İngilizce/kod olsa bile içeriğini anla ve Türkçe açıkla.\n"
    "3. Yalnızca bağlam soruyla TAMAMEN alakasızsa "
    "'Bu konuda elimdeki belgelerde bilgi yok.' de.\n"
    "4. Cevabın sonunda kullandığın kaynak dosya adını belirt.\n\n"
    "BAĞLAM:\n{context}\n\n"
    "SORU: {question}\n\n"
    "CEVAP (bağlamdaki bilgileri kullanarak):"
)


class RAGEngine:
    def __init__(self):
        self._db = None
        self._llm = None
        self._retriever = None

    # --- lazy init: ağır nesneleri ilk kullanımda kur ---
    def _ensure(self):
        if self._retriever is not None:
            return
        from langchain_chroma import Chroma
        from langchain_ollama import OllamaLLM

        embeddings = get_embeddings()
        self._db = Chroma(
            collection_name=config.COLLECTION_NAME,
            embedding_function=embeddings,
            persist_directory=str(config.DB_DIR),
        )
        self._retriever = build_retriever(self._db)
        self._llm = OllamaLLM(
            model=config.LLM_MODEL,
            base_url=config.OLLAMA_BASE_URL,
            temperature=config.LLM_TEMPERATURE,
        )

    def refresh(self):
        """Canlı indeksleme sonrası retriever'ı (BM25 dahil) yeniden kur."""
        self._db = None
        self._retriever = None
        self._ensure()

    def count(self) -> int:
        self._ensure()
        try:
            return self._db._collection.count()
        except Exception:
            return -1

    # --- ortak yardımcılar ---
    def _retrieve(self, question: str):
        self._ensure()
        return self._retriever.invoke(question)

    @staticmethod
    def _build_prompt(question: str, docs) -> str:
        context = "\n\n---\n\n".join(
            f"[Kaynak: {d.metadata.get('source','?')}]\n{d.page_content}" for d in docs
        )
        return SYSTEM_PROMPT.format(context=context or "(bağlam boş)", question=question)

    @staticmethod
    def _format_sources(docs) -> list[dict]:
        out = []
        for d in docs:
            out.append({
                "source": d.metadata.get("source", "?"),
                "filetype": d.metadata.get("filetype", "?"),
                "chunk": d.metadata.get("chunk", "?"),
                "preview": (d.page_content[:300] + "…") if len(d.page_content) > 300 else d.page_content,
            })
        return out

    # --- normal (tek seferde) cevap ---
    def ask(self, question: str) -> dict[str, Any]:
        docs = self._retrieve(question)
        answer = self._llm.invoke(self._build_prompt(question, docs))
        return {"answer": answer, "sources": self._format_sources(docs)}

    # --- streaming cevap ---
    def ask_stream(self, question: str) -> tuple[Iterator[str], list[dict]]:
        """
        (token_iterator, sources) döndürür.
        Kaynaklar retrieval anında hazırdır; tokenlar LLM'den akar.
        """
        docs = self._retrieve(question)
        sources = self._format_sources(docs)
        prompt = self._build_prompt(question, docs)

        def _gen() -> Iterator[str]:
            for chunk in self._llm.stream(prompt):
                # OllamaLLM.stream str parça döndürür
                yield chunk if isinstance(chunk, str) else str(chunk)

        return _gen(), sources


# basit singleton
_engine: RAGEngine | None = None


def get_engine() -> RAGEngine:
    global _engine
    if _engine is None:
        _engine = RAGEngine()
    return _engine
