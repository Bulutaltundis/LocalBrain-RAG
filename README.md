<div align="center">

# 🧠 LocalBrain RAG

### Kişisel Bilgi Asistanı — %100 Yerel, %100 Gizli

Kendi kod ve dokümanlarını indeksle, **internet olmadan** doğal dille sorgula.
Cevaplar kaynaklarıyla birlikte gelir. Tüm veriler senin makinende kalır.

[![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![LangChain](https://img.shields.io/badge/LangChain-0.3-1C3C3C?logo=langchain&logoColor=white)](https://www.langchain.com/)
[![Ollama](https://img.shields.io/badge/Ollama-local%20LLM-000000?logo=ollama&logoColor=white)](https://ollama.com/)
[![Streamlit](https://img.shields.io/badge/Streamlit-WebUI-FF4B4B?logo=streamlit&logoColor=white)](https://streamlit.io/)
[![ChromaDB](https://img.shields.io/badge/ChromaDB-vector%20store-FFB300)](https://www.trychroma.com/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)
[![Offline](https://img.shields.io/badge/100%25-offline-success)]()

</div>

---

## ✨ Neden LocalBrain?

ChatGPT'ye kişisel notlarını, özel kodunu yapıştırmak istemiyor musun? **LocalBrain RAG**
tüm bunları senin bilgisayarında, **bulut yok, API anahtarı yok, veri sızıntısı yok** şekilde yapar:

- 🔒 **%100 Yerel & Gizli** — Hiçbir veri makineni terk etmez. İnternet bile gerekmez.
- 🧩 **Karışık veri** — Kod (Python, C++, ESP32/Arduino…) + doküman (PDF, Markdown, txt) bir arada.
- 🎯 **İsabetli retrieval** — Hibrit arama (BM25 + vektör) + cross-encoder reranker.
- ⚡ **Streaming** — Cevaplar token token akar, beklemezsin.
- 📚 **Kaynaklı cevaplar** — Her cevabın hangi dosyadan geldiğini gösterir.
- 🎨 **Modern WebUI** — Açık/koyu temaya otomatik uyum sağlayan şık arayüz + CLI.

---

## 🖼️ Mimari

```
                ┌──────────────┐
   data/  ─────▶│  ingest.py   │  tip-bazlı chunking (kod=dil-bazlı, doküman=genel)
 (kod+doc)      └──────┬───────┘
                       ▼
                ┌──────────────┐   aynı embedding modeli (KRİTİK tutarlılık)
                │  embeddings  │◀──────────────┐
                └──────┬───────┘               │
                       ▼                        │
                ┌──────────────┐                │
                │   ChromaDB   │  (db/ klasörü) │
                └──────┬───────┘                │
                       ▼                        │
   soru ─▶ ┌──────────────────────────┐        │
           │  retriever.py            │        │
           │  BM25 + Vektör (Ensemble)│        │
           │  + Cross-Encoder Reranker│        │
           └──────────┬───────────────┘        │
                      ▼                          │
           ┌──────────────┐    ┌──────────────┐ │
           │  engine.py   │───▶│  Ollama LLM  │─┘──▶ cevap + kaynaklar
           │ (prompt+LCEL)│    │ qwen2.5-coder│       (CLI / WebUI, streaming)
           └──────────────┘    └──────────────┘
```

| Katman | Teknoloji | Görev |
|---|---|---|
| **LLM** | Ollama (`qwen2.5-coder:7b`) | Mantık yürütme & cevap üretme |
| **Vektör DB** | ChromaDB | Embedding'leri yerel depolama |
| **Embedding** | `BAAI/bge-m3` (sentence-transformers) | Metni vektöre çevirme (çok dilli) |
| **Retrieval** | BM25 + Vektör + Reranker | İsabetli bağlam getirme |
| **Arayüz** | Streamlit + CLI | Kullanıcı etkileşimi |

---

## 🚀 Hızlı Başlangıç

### 1. Gereksinimler
- Python **3.10+**
- [Ollama](https://ollama.com/) kurulu ve çalışıyor

### 2. Kurulum
```bash
git clone https://github.com/<kullanici-adin>/localbrain-rag.git
cd localbrain-rag

python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

### 3. LLM modelini indir
```bash
ollama pull qwen2.5-coder:7b
ollama serve                      # arka planda çalışır
```

### 4. Verini ekle & indeksle
```bash
# Kendi dosyalarını data/ klasörüne koy, sonra:
python -m src.ingest --reset
```

### 5. Çalıştır
```bash
streamlit run app.py             # Modern WebUI → http://localhost:8501
# veya
python cli.py                    # Terminal sohbeti
```

---

## 💬 Kullanım

### WebUI (önerilen)
```bash
streamlit run app.py
```
- **Sol panel:** Dosya yükle & canlı indeksle, dosya listesi, ayarlar, DB durumu
- **Orta:** Streaming sohbet penceresi
- **Kaynaklar:** Her cevabın altında genişleyebilir "Source" kutucukları

### CLI
```bash
python cli.py --check                          # ortam & DB sağlık kontrolü
python cli.py                                  # interaktif sohbet
python cli.py -q "ESP32 güç tasarrufu yöntemleri nelerdi?"
```

### Teşhis (sorun giderme)
```bash
python diagnose.py               # DB, embedding, retrieval ve LLM'i adım adım test eder
```

---

## ⚡ Öne Çıkan Özellikler

<details>
<summary><b>🔀 Hibrit Arama + Reranker</b></summary>

İki aşamalı, daha isabetli retrieval:

```
soru ──▶ ┌─ BM25 (keyword/kod sembolü) ─┐
         │                              ├─▶ Ensemble (RRF) ─▶ fetch_k aday
         └─ Vektör (anlamsal benzerlik) ┘                       │
                                                                ▼
                                    Cross-Encoder Reranker ─▶ en iyi top_k
```

- **BM25**: `ESP32`, `setCpuFrequencyMhz` gibi tam kelime/sembol eşleşmesinde güçlü
- **Vektör**: anlamsal benzerlikte güçlü ("pil ömrü" ↔ "güç tasarrufu")
- **Reranker** (`bge-reranker-v2-m3`): aday havuzunu yeniden sıralar, gürültüyü azaltır

> Kütüphaneler yoksa otomatik olarak düz vektör aramaya **düşer** (çökmez).
</details>

<details>
<summary><b>⚡ Streaming Cevaplar</b></summary>

LLM cevabı token token akar (`OllamaLLM.stream`). CLI ve WebUI'de aktif.
Kapatmak için: `.env` → `LB_STREAMING=false`
</details>

<details>
<summary><b>📥 Canlı İndeksleme (WebUI'den)</b></summary>

Sol panelden sürükle-bırak dosya ekle → "İndeksle" → anında DB'ye yazılır,
retriever (BM25 dahil) tazelenir. Yeniden başlatma gerekmez.
</details>

<details>
<summary><b>🌐 Tam Offline Çalışma</b></summary>

İnternet yokken HuggingFace'in gereksiz "model güncel mi?" isteklerini engeller
(`HF_HUB_OFFLINE=1`). Model cache'deyse anında açılır. `.env` → `LB_OFFLINE=false`
ile internetliyken model güncellemesine izin verebilirsin.
</details>

<details>
<summary><b>🔪 Akıllı Chunking</b></summary>

`src/splitter.py` dosya tipine göre splitter seçer:
- **Kod** → `RecursiveCharacterTextSplitter.from_language(...)` (fonksiyon bütünlüğü korunur)
- **Doküman** → paragraf/cümle ayraçlı genel splitter
</details>

---

## 🗂️ Proje Yapısı

```
localbrain-rag/
├── app.py               # Modern Streamlit WebUI (3 panel, açık/koyu tema)
├── cli.py               # Terminal arayüzü (streaming + --check)
├── diagnose.py          # Teşhis aracı (DB/retrieval/LLM testi)
├── config.py            # Merkezi yapılandırma + offline mod
├── requirements.txt
├── .env.example         # .env olarak kopyalanabilir
├── src/
│   ├── embeddings.py    # Embedding factory (hf | ollama) — tutarlılık garantisi
│   ├── splitter.py      # Tip-bazlı akıllı chunking
│   ├── retriever.py     # Hibrit arama (BM25+vektör) + reranker, dayanıklı import
│   ├── ingest.py        # Veri hattı (yükle→böl→vektörle→kaydet) + canlı ekleme
│   └── engine.py        # RAG motoru (retriever + prompt + LLM, LCEL, streaming)
└── data/                # Buraya kendi kod/doküman dosyalarını koy (örnekler dahil)
```

---

## ⚙️ Yapılandırma

Tüm ayarlar `config.py`'de; istediğini `.env` ile override edebilirsin (`cp .env.example .env`).

| Değişken | Varsayılan | Açıklama |
|---|---|---|
| `LB_LLM_MODEL` | `qwen2.5-coder:7b` | Ollama model adı (tag dahil!) |
| `LB_EMBEDDING_BACKEND` | `hf` | `hf` (lokal) veya `ollama` |
| `LB_HF_EMBEDDING_MODEL` | `BAAI/bge-m3` | Çok dilli embedding modeli |
| `LB_TOP_K` | `4` | Cevaba giren parça sayısı |
| `LB_HYBRID_SEARCH` | `true` | BM25 + vektör hibrit arama |
| `LB_USE_RERANKER` | `true` | Cross-encoder reranker |
| `LB_STREAMING` | `true` | Token token cevap |
| `LB_OFFLINE` | `true` | HuggingFace offline mod |

> ⚠️ **Altın kural:** İndeksleme ile sorgu **aynı** embedding modelini kullanmalı.
> Embedding modelini değiştirdiysen `python -m src.ingest --reset` ile yeniden indeksle.

---

## 🛠️ Desteklenen Dosya Türleri

**Kod:** `.py .js .ts .jsx .tsx .cpp .c .h .hpp .ino .java .go .rs .rb .php .cs .swift .kt .scala .sol .html`
**Doküman:** `.md .txt .rst .pdf .json .yaml .yml .csv`

---

## ❓ Sorun Giderme

| Belirti | Çözüm |
|---|---|
| `Connection refused` / 404 | `ollama serve` çalışıyor mu? `ollama list` ile model görünüyor mu? |
| "Belgelerde bilgi yok" | `python diagnose.py` çalıştır; Streamlit'i yeniden başlat (yeni prompt) |
| İnternet yokken `Retrying 1/5` | `LB_OFFLINE=true` (varsayılan) — model cache'de olmalı |
| Alakasız cevaplar | Embedding değiştirdiysen `python -m src.ingest --reset` |
| `No module named 'langchain.retrievers'` | `pip install -U langchain rank-bm25` |

---

## 🧭 Yol Haritası

- [x] Tip-bazlı akıllı chunking
- [x] Hibrit arama (BM25 + vektör) + reranker
- [x] Streaming cevaplar
- [x] WebUI'den canlı indeksleme
- [x] Tam offline çalışma
- [ ] Konuşma hafızası (history-aware retriever)
- [ ] Sorgu genişletme (query expansion / HyDE)
- [ ] Çoklu koleksiyon / proje desteği

---

## 🤝 Katkı

Katkılar memnuniyetle karşılanır! Issue açabilir veya PR gönderebilirsin.
Büyük değişiklikler için önce bir issue ile tartışmaya açman önerilir.

## 📄 Lisans

[MIT](LICENSE) — Dilediğin gibi kullan, değiştir, dağıt.

---

<div align="center">

**LocalBrain RAG** ile bilgilerin senin makinende, senin kontrolünde kalır. 🧠🔒

⭐ Beğendiysen yıldız vermeyi unutma!

</div>
