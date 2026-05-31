"""
LocalBrain RAG — CLI
====================
Terminalden çalışan basit ama sağlam RAG sohbet döngüsü.

Kullanım:
    python cli.py                      # interaktif sohbet
    python cli.py -q "tek soru"        # tek sefer sor, çık
    python cli.py --check              # ortam/DB kontrolü
"""
from __future__ import annotations
import argparse
import sys

import config
from src.engine import get_engine


def check() -> int:
    print(config.describe())
    print("-" * 60)
    eng = get_engine()
    try:
        n = eng.count()
        if n <= 0:
            print("⚠️  DB boş görünüyor. Önce indeksle:  python -m src.ingest --reset")
            return 1
        print(f"✅ DB hazır — {n} parça mevcut.")
        return 0
    except Exception as e:
        print(f"❌ Bağlantı/DB hatası: {e}")
        print("   - Ollama çalışıyor mu?  (ollama serve)")
        print("   - Model indirildi mi?   (ollama pull qwen2.5-coder:7b)")
        return 2


def _print_sources(sources: list) -> None:
    if sources:
        print("\n📚 Kaynaklar:")
        seen = set()
        for s in sources:
            key = s["source"]
            if key in seen:
                continue
            seen.add(key)
            print(f"   • {s['source']}  ({s['filetype']}, chunk {s['chunk']})")
    print("-" * 60)


def _print_answer(res: dict) -> None:
    print("\n🤖 " + res["answer"].strip())
    _print_sources(res["sources"])


def _stream_answer(eng, question: str) -> None:
    """Token token ekrana yazar."""
    tokens, sources = eng.ask_stream(question)
    print("\n🤖 ", end="", flush=True)
    for tok in tokens:
        print(tok, end="", flush=True)
    _print_sources(sources)


def interactive() -> int:
    eng = get_engine()
    print("=" * 60)
    print("  🧠 LocalBrain RAG — CLI")
    print("  Çıkmak için: exit / quit / Ctrl+C")
    print("=" * 60)
    while True:
        try:
            q = input("\n💬 Soru> ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nGörüşürüz!")
            return 0
        if not q:
            continue
        if q.lower() in {"exit", "quit", "çık", "q"}:
            print("Görüşürüz!")
            return 0
        try:
            if config.STREAMING:
                _stream_answer(eng, q)
            else:
                _print_answer(eng.ask(q))
        except Exception as e:
            print(f"❌ Hata: {e}")


def main():
    ap = argparse.ArgumentParser(description="LocalBrain RAG CLI")
    ap.add_argument("-q", "--question", help="Tek soru sor ve çık")
    ap.add_argument("--check", action="store_true", help="Ortam ve DB kontrolü")
    args = ap.parse_args()

    if args.check:
        sys.exit(check())
    if args.question:
        eng = get_engine()
        if config.STREAMING:
            _stream_answer(eng, args.question)
        else:
            _print_answer(eng.ask(args.question))
        sys.exit(0)
    sys.exit(interactive())


if __name__ == "__main__":
    main()
