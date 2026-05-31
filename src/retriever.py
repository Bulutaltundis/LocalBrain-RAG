"""
Gelişmiş Retriever Kurulumu
===========================
İki teknik birleştirilir:

  1. Hibrit arama (EnsembleRetriever):
       - BM25 (sparse / keyword) + Vektör (dense / semantic)
       - Reciprocal Rank Fusion ile sonuçlar birleştirilir, ağırlıklandırılır.
       BM25, kesin anahtar kelime / kod sembolü eşleşmelerinde güçlüdür;
       vektör arama anlamsal benzerlikte. İkisi birlikte daha sağlam sonuç verir.

  2. Reranker (ContextualCompressionRetriever + CrossEncoderReranker):
       - Geniş aday havuzu (fetch_k) cross-encoder ile yeniden sıralanır,
         en alakalı TOP_K parça bırakılır.

config ile her ikisi de açılıp kapatılabilir; hepsi kapalıysa düz vektör retriever döner.
"""
from __future__ import annotations

try:
    import config
except ImportError:  # pragma: no cover
    from .. import config  # type: ignore


def _all_docs_from_chroma(db):
    """BM25'i beslemek için Chroma'daki tüm parçaları Document olarak döndürür."""
    from langchain_core.documents import Document
    got = db.get(include=["documents", "metadatas"])
    docs = []
    for text, meta in zip(got.get("documents", []) or [], got.get("metadatas", []) or []):
        if text:
            docs.append(Document(page_content=text, metadata=meta or {}))
    return docs


def _import_ensemble():
    """EnsembleRetriever'ı farklı LangChain sürüm yollarından dener."""
    for mod in ("langchain.retrievers", "langchain.retrievers.ensemble",
                "langchain_community.retrievers"):
        try:
            m = __import__(mod, fromlist=["EnsembleRetriever"])
            return getattr(m, "EnsembleRetriever")
        except (ImportError, AttributeError):
            continue
    raise ImportError("EnsembleRetriever bulunamadı (langchain paketi eksik olabilir)")


def _import_bm25():
    for mod in ("langchain_community.retrievers", "langchain.retrievers"):
        try:
            m = __import__(mod, fromlist=["BM25Retriever"])
            return getattr(m, "BM25Retriever")
        except (ImportError, AttributeError):
            continue
    raise ImportError("BM25Retriever bulunamadı (rank-bm25 + langchain-community gerekir)")


def _import_reranker_bits():
    """(HuggingFaceCrossEncoder, CrossEncoderReranker, ContextualCompressionRetriever)"""
    enc = None
    for mod in ("langchain_community.cross_encoders", "langchain.cross_encoders"):
        try:
            enc = getattr(__import__(mod, fromlist=["HuggingFaceCrossEncoder"]),
                          "HuggingFaceCrossEncoder")
            break
        except (ImportError, AttributeError):
            continue

    rer = None
    for mod in ("langchain.retrievers.document_compressors",
                "langchain_community.document_compressors"):
        try:
            rer = getattr(__import__(mod, fromlist=["CrossEncoderReranker"]),
                          "CrossEncoderReranker")
            break
        except (ImportError, AttributeError):
            continue

    ccr = None
    for mod in ("langchain.retrievers", "langchain_core.retrievers"):
        try:
            ccr = getattr(__import__(mod, fromlist=["ContextualCompressionRetriever"]),
                          "ContextualCompressionRetriever")
            break
        except (ImportError, AttributeError):
            continue

    if not all((enc, rer, ccr)):
        raise ImportError("Reranker sınıfları bulunamadı (langchain paketi eksik olabilir)")
    return enc, rer, ccr


def build_retriever(db):
    """
    Verilen Chroma db üzerinden config'e göre nihai retriever'ı kurar.
    Döndürülen nesne .invoke(query) -> list[Document] destekler.
    """
    # 1) Dense (vektör) retriever — aday havuzu için fetch_k çeker
    base_k = config.FETCH_K if (config.HYBRID_SEARCH or config.USE_RERANKER) else config.TOP_K
    vector_retriever = db.as_retriever(search_kwargs={"k": base_k})

    retriever = vector_retriever

    # 2) Hibrit: BM25 + vektör
    if config.HYBRID_SEARCH:
        try:
            BM25Retriever = _import_bm25()
            EnsembleRetriever = _import_ensemble()

            all_docs = _all_docs_from_chroma(db)
            if all_docs:
                bm25 = BM25Retriever.from_documents(all_docs)
                bm25.k = base_k
                retriever = EnsembleRetriever(
                    retrievers=[bm25, vector_retriever],
                    weights=[config.BM25_WEIGHT, config.VECTOR_WEIGHT],
                )
                print(f"  ✓ Hibrit arama aktif (BM25 + vektör, {len(all_docs)} doküman)")
        except Exception as e:  # rank-bm25 yoksa düz vektöre düş
            print(f"  ! Hibrit arama kurulamadı, vektöre düşülüyor: {e}")

    # 3) Reranker (cross-encoder) ile yeniden sıralama
    if config.USE_RERANKER:
        try:
            HuggingFaceCrossEncoder, CrossEncoderReranker, ContextualCompressionRetriever = \
                _import_reranker_bits()

            encoder = HuggingFaceCrossEncoder(model_name=config.RERANKER_MODEL)
            compressor = CrossEncoderReranker(model=encoder, top_n=config.TOP_K)
            retriever = ContextualCompressionRetriever(
                base_compressor=compressor,
                base_retriever=retriever,
            )
            print("  ✓ Reranker aktif (cross-encoder)")
        except Exception as e:  # model indirilemezse rerankersız devam
            print(f"  ! Reranker kurulamadı, rerankersız devam: {e}")

    return retriever
