"""
Veri İşleme Hattı (Faz 2)
=========================
data/ klasörünü tarar, dosya tipine göre yükler ve parçalar, embedding'leyip
ChromaDB'ye kalıcı olarak kaydeder.

Kullanım:
    python -m src.ingest                 # data/ klasörünü indeksle
    python -m src.ingest --reset         # önce DB'yi sıfırla
    python -m src.ingest --path /yol     # farklı klasör
"""
from __future__ import annotations
import argparse
import shutil
import sys
from pathlib import Path

try:
    import config
    from src.embeddings import get_embeddings, embedding_fingerprint
    from src.splitter import get_splitter_for
except ImportError:  # paket içinden çalıştırma fallback
    import config  # type: ignore
    from embeddings import get_embeddings, embedding_fingerprint  # type: ignore
    from splitter import get_splitter_for  # type: ignore

from langchain_core.documents import Document


# ---------------------------------------------------------------------------
# Yükleme
# ---------------------------------------------------------------------------
def _read_text_file(path: Path) -> str | None:
    try:
        return path.read_text(encoding="utf-8")
    except UnicodeDecodeError:
        try:
            return path.read_text(encoding="latin-1")
        except Exception:
            return None
    except Exception:
        return None


def _load_pdf(path: Path) -> list[Document]:
    try:
        from langchain_community.document_loaders import PyPDFLoader
        return PyPDFLoader(str(path)).load()
    except Exception as e:  # pypdf yoksa veya bozuk PDF
        print(f"  ! PDF atlandı ({path.name}): {e}")
        return []


def load_documents(root: Path) -> list[Document]:
    """root altındaki desteklenen tüm dosyaları Document listesine çevirir."""
    docs: list[Document] = []
    files = [p for p in root.rglob("*") if p.is_file()]
    if not files:
        print(f"  (uyarı) {root} içinde dosya bulunamadı.")
    for path in files:
        ext = path.suffix.lower()
        ftype = config.EXTENSION_MAP.get(ext)
        if ftype is None:
            continue  # desteklenmeyen uzantı

        rel = str(path.relative_to(root))
        if ftype == "pdf":
            for d in _load_pdf(path):
                d.metadata.update({"source": rel, "filetype": "pdf"})
                docs.append(d)
        else:
            text = _read_text_file(path)
            if not text or not text.strip():
                continue
            docs.append(Document(
                page_content=text,
                metadata={"source": rel, "filetype": ftype},
            ))
    return docs


# ---------------------------------------------------------------------------
# Parçalama (tip-bazlı)
# ---------------------------------------------------------------------------
def split_documents(docs: list[Document]) -> list[Document]:
    chunks: list[Document] = []
    for doc in docs:
        ftype = doc.metadata.get("filetype", "text")
        # pdf içeriği düz metin gibi davranır
        lang = "text" if ftype == "pdf" else ftype
        splitter = get_splitter_for(lang)
        for i, piece in enumerate(splitter.split_documents([doc])):
            piece.metadata["chunk"] = i
            chunks.append(piece)
    return chunks


# ---------------------------------------------------------------------------
# Ana akış
# ---------------------------------------------------------------------------
def ingest(data_dir: Path | None = None, reset: bool = False) -> int:
    data_dir = Path(data_dir) if data_dir else config.DATA_DIR
    db_dir = config.DB_DIR

    print("=" * 60)
    print("LocalBrain RAG — İndeksleme")
    print("=" * 60)
    print(config.describe())
    print("-" * 60)

    if reset and db_dir.exists():
        print(f"DB sıfırlanıyor: {db_dir}")
        shutil.rmtree(db_dir)

    print(f"Belgeler yükleniyor: {data_dir}")
    docs = load_documents(data_dir)
    print(f"  -> {len(docs)} belge yüklendi")

    if not docs:
        print("Hiç belge yok. data/ klasörüne dosya ekleyip tekrar dene.")
        return 0

    print("Parçalanıyor (tip-bazlı splitter)...")
    chunks = split_documents(docs)
    print(f"  -> {len(chunks)} parça (chunk) oluştu")

    # embedding imzasını her parçaya yaz (tutarlılık kontrolü için)
    fp = embedding_fingerprint()
    for c in chunks:
        c.metadata["emb"] = fp

    print("Embedding modeli yükleniyor (ilk seferde indirme olabilir)...")
    embeddings = get_embeddings()

    print("ChromaDB'ye yazılıyor...")
    from langchain_chroma import Chroma
    db = Chroma(
        collection_name=config.COLLECTION_NAME,
        embedding_function=embeddings,
        persist_directory=str(db_dir),
    )
    # büyük setlerde batch'leyerek ekle
    BATCH = 256
    for i in range(0, len(chunks), BATCH):
        db.add_documents(chunks[i:i + BATCH])
        print(f"  yazıldı: {min(i + BATCH, len(chunks))}/{len(chunks)}")

    print("-" * 60)
    print(f"✅ Tamamlandı. {len(chunks)} parça '{config.COLLECTION_NAME}' koleksiyonunda.")
    return len(chunks)


def add_files(paths: list[Path], copy_into_data: bool = True) -> int:
    """
    Canlı indeksleme: tek tek dosyaları (WebUI yüklemesi gibi) DB'ye ekler.
    copy_into_data=True ise dosyalar data/ klasörüne de kopyalanır (kalıcılık +
    sol panelde görünürlük için). Eklenen chunk sayısını döndürür.
    """
    from langchain_core.documents import Document

    data_dir = config.DATA_DIR
    data_dir.mkdir(parents=True, exist_ok=True)

    docs: list[Document] = []
    for path in paths:
        path = Path(path)
        if not path.is_file():
            continue
        ext = path.suffix.lower()
        ftype = config.EXTENSION_MAP.get(ext)
        if ftype is None:
            print(f"  ! desteklenmeyen uzantı atlandı: {path.name}")
            continue

        dest = data_dir / path.name
        if copy_into_data and path.resolve() != dest.resolve():
            try:
                shutil.copy2(path, dest)
            except Exception:
                dest = path  # kopyalanamazsa orijinali kullan
        target = dest if copy_into_data else path
        rel = target.name

        if ftype == "pdf":
            for d in _load_pdf(target):
                d.metadata.update({"source": rel, "filetype": "pdf"})
                docs.append(d)
        else:
            text = _read_text_file(target)
            if text and text.strip():
                docs.append(Document(page_content=text, metadata={"source": rel, "filetype": ftype}))

    if not docs:
        return 0

    chunks = split_documents(docs)
    fp = embedding_fingerprint()
    for c in chunks:
        c.metadata["emb"] = fp

    from langchain_chroma import Chroma
    db = Chroma(
        collection_name=config.COLLECTION_NAME,
        embedding_function=get_embeddings(),
        persist_directory=str(config.DB_DIR),
    )
    db.add_documents(chunks)
    return len(chunks)


def main():
    ap = argparse.ArgumentParser(description="LocalBrain RAG indeksleyici")
    ap.add_argument("--path", help="İndekslenecek klasör (varsayılan: config.DATA_DIR)")
    ap.add_argument("--reset", action="store_true", help="Önce DB'yi sıfırla")
    args = ap.parse_args()
    ingest(data_dir=args.path, reset=args.reset)


if __name__ == "__main__":
    main()
