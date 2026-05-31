# Katkı Rehberi

LocalBrain RAG'e katkıda bulunmak istediğin için teşekkürler! 🎉

## Nasıl Katkı Sağlanır

1. **Fork** et ve kendi branch'ini oluştur:
   ```bash
   git checkout -b feature/harika-ozellik
   ```
2. Değişikliklerini yap ve test et:
   ```bash
   python -m py_compile config.py cli.py app.py diagnose.py src/*.py
   python diagnose.py            # ortam çalışıyorsa
   ```
3. Anlamlı bir commit mesajıyla **commit** et:
   ```bash
   git commit -m "feat: konuşma hafızası eklendi"
   ```
4. **Push** et ve bir **Pull Request** aç.

## Kod Stili

- Python 3.10+ tip ipuçları (`from __future__ import annotations`)
- Modüller arası tutarlılık için ayarları `config.py`'de tut
- Yeni embedding/retriever eklerken `src/` altındaki factory desenini izle
- Yorumları açıklayıcı ve Türkçe tut (mevcut stille uyumlu)

## Issue Açarken

- **Hata raporu:** `python diagnose.py` çıktısını ekle (özellikle `[1]`–`[6]` adımları)
- **Özellik isteği:** Kullanım senaryosunu ve beklenen davranışı açıkla

## Geliştirme Ortamı

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
ollama pull qwen2.5-coder:7b
```

Teşekkürler! 🧠
