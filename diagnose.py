"""
LocalBrain RAG — Teşhis Aracı
=============================
Retrieval / DB sorunlarını adım adım gösterir.

Kullanım:
    python diagnose.py
    python diagnose.py -q "ESP32 güç tasarrufu yöntemleri nelerdi?"
"""
from __future__ import annotations
import argparse
import sys

import config
from src.embeddings import get_embeddings, embedding_fingerprint


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("-q", "--question", default="ESP32 güç tasarrufu yöntemleri nelerdi?")
    args = ap.parse_args()

    print("=" * 64)
    print("LocalBrain RAG — TEŞHİS")
    print("=" * 64)
    print(config.describe())
    print("-" * 64)

    # 1) DB'ye bağlan
    from langchain_chroma import Chroma
    emb = get_embeddings()
    db = Chroma(
        collection_name=config.COLLECTION_NAME,
        embedding_function=emb,
        persist_directory=str(config.DB_DIR),
    )

    # 2) Kaç parça var?
    try:
        count = db._collection.count()
    except Exception as e:
        count = -1
        print(f"[!] count hatası: {e}")
    print(f"\n[1] DB'deki parça sayısı: {count}")
    if count == 0:
        print("    ❌ DB BOŞ! Çözüm:  python -m src.ingest --reset")
        print("    (data/ klasöründe dosya olduğundan emin ol.)")
        sys.exit(1)

    # 3) Hangi koleksiyonlar var? (yanlış collection adı sık hata)
    try:
        import chromadb
        client = chromadb.PersistentClient(path=str(config.DB_DIR))
        cols = [c.name for c in client.list_collections()]
        print(f"\n[2] Mevcut koleksiyonlar: {cols}")
        if config.COLLECTION_NAME not in cols:
            print(f"    ❌ Aranan koleksiyon '{config.COLLECTION_NAME}' YOK!")
            print(f"    İndeksleme farklı adla yapılmış olabilir.")
    except Exception as e:
        print(f"\n[2] Koleksiyon listesi alınamadı: {e}")

    # 4) Embedding imza tutarlılığı (ingest vs query aynı model mi?)
    print(f"\n[3] Aktif embedding imzası: {embedding_fingerprint()}")
    try:
        sample = db.get(limit=1, include=["metadatas"])
        metas = sample.get("metadatas") or []
        if metas:
            stored = metas[0].get("emb", "(yok)")
            print(f"    DB'deki örnek parçanın imzası: {stored}")
            if stored not in ("(yok)", embedding_fingerprint()):
                print("    ⚠️  UYUMSUZ! İndeksleme farklı embedding ile yapılmış.")
                print("    Çözüm:  python -m src.ingest --reset")
    except Exception as e:
        print(f"    metadata okunamadı: {e}")

    # 5) Saf vektör benzerlik araması (skorlu)
    print(f"\n[4] Soru: {args.question!r}")
    print("    --- Saf vektör benzerlik (skorlu) ---")
    try:
        hits = db.similarity_search_with_score(args.question, k=config.TOP_K)
        if not hits:
            print("    ❌ Hiç sonuç dönmedi!")
        for i, (doc, score) in enumerate(hits, 1):
            src = doc.metadata.get("source", "?")
            print(f"    {i}. skor={score:.4f}  kaynak={src}")
            print(f"       {doc.page_content[:120].strip()!r}")
    except Exception as e:
        print(f"    ❌ similarity_search hatası: {e}")

    # 6) Tam retriever (hibrit + reranker) ne getiriyor?
    print("\n[5] --- Tam retriever (hibrit+reranker dahil) ---")
    try:
        from src.retriever import build_retriever
        r = build_retriever(db)
        docs = r.invoke(args.question)
        print(f"    Getirilen parça: {len(docs)}")
        for i, d in enumerate(docs, 1):
            print(f"    {i}. {d.metadata.get('source','?')} : "
                  f"{d.page_content[:100].strip()!r}")
        if not docs:
            print("    ❌ Retriever BOŞ döndü → model 'bilgi yok' der.")
    except Exception as e:
        print(f"    ❌ retriever hatası: {e}")

    # 7) GERÇEK LLM cevabı — bağlam modele gidiyor mu, model ne diyor?
    print("\n[6] --- Gerçek LLM cevabı (bağlam + prompt + model) ---")
    try:
        from src.engine import get_engine, SYSTEM_PROMPT
        eng = get_engine()
        # bağlamı göster (modele giden tam prompt'un bağlam kısmı)
        docs2 = eng._retrieve(args.question)
        prompt = eng._build_prompt(args.question, docs2)
        print(f"    Modele giden prompt uzunluğu: {len(prompt)} karakter, "
              f"{len(docs2)} parça bağlam")
        print("    Cevap üretiliyor (Ollama)...")
        res = eng.ask(args.question)
        print("\n    🤖 MODEL CEVABI:")
        print("    " + res["answer"].strip().replace("\n", "\n    "))
        if "bilgi yok" in res["answer"].lower() or "bilmiyorum" in res["answer"].lower():
            print("\n    ⚠️  Model bağlamı GÖRDÜĞÜ HALDE reddetti!")
            print("    -> Prompt fazla katı VEYA model talimatı yanlış yorumluyor.")
            print("    -> Streamlit'i yeniden başlat (yeni prompt yüklensin).")
            print("    -> Hâlâ olursa: .env'de farklı bir model dene (örn. qwen2.5:7b).")
    except Exception as e:
        print(f"    ❌ LLM hatası: {e}")
        print("    -> Ollama açık mı? (ollama serve)  Model var mı? (ollama list)")

    print("\n" + "=" * 64)
    print("Teşhis bitti. Yukarıdaki ❌/⚠️ işaretlerine bak.")


if __name__ == "__main__":
    main()
