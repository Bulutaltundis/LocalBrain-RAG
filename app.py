"""
LocalBrain RAG — Modern WebUI (Streamlit)
=========================================
Çalıştırma:
    streamlit run app.py

Özel koyu tema + 3 bölge:
  • Sol panel : indekslenmiş dosya listesi + ayar özeti
  • Orta      : sohbet penceresi (stream benzeri)
  • Kaynaklar : her cevabın altında genişleyebilir "Source" kutucukları
"""
from __future__ import annotations
from pathlib import Path
import streamlit as st

import tempfile
import config
from src.engine import get_engine
from src.ingest import add_files

st.set_page_config(
    page_title="LocalBrain RAG",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="expanded",
)

# --------------------------------------------------------------------------
# Havalı / modern özel CSS (koyu, neon-accent, cam efekti)
# --------------------------------------------------------------------------
st.markdown(
    """
    <style>
      :root {
        --lb-accent:#6ee7ff; --lb-accent2:#a78bfa;
      }
      /* --- Açık tema (varsayılan): koyu yazı, açık zemin --- */
      :root {
        --lb-bg:#f4f6fb; --lb-bg2:#ffffff; --lb-panel:#ffffff;
        --lb-text:#11151c; --lb-muted:#5a6477; --lb-border:rgba(0,0,0,.10);
        --lb-soft:rgba(0,0,0,.03);
      }
      /* --- Koyu tema: açık yazı, koyu zemin --- */
      @media (prefers-color-scheme: dark) {
        :root {
          --lb-bg:#0b0f17; --lb-bg2:#16213a; --lb-panel:#121826;
          --lb-text:#ffffff; --lb-muted:#9aa6ba; --lb-border:rgba(255,255,255,.08);
          --lb-soft:rgba(255,255,255,.03);
        }
      }

      .stApp { background: radial-gradient(1200px 600px at 20% -10%, var(--lb-bg2) 0%, var(--lb-bg) 55%); color: var(--lb-text); }
      #MainMenu, footer {visibility:hidden;}
      .lb-hero {
        background: linear-gradient(120deg, rgba(110,231,255,.12), rgba(167,139,250,.12));
        border:1px solid rgba(110,231,255,.25); border-radius:18px;
        padding:18px 22px; margin-bottom:14px; backdrop-filter: blur(6px);
      }
      .lb-hero h1 { margin:0; font-size:1.5rem;
        background:linear-gradient(90deg,var(--lb-accent),var(--lb-accent2));
        -webkit-background-clip:text; -webkit-text-fill-color:transparent; }
      .lb-hero p { margin:.25rem 0 0; color:var(--lb-muted); font-size:.85rem; }
      .lb-card { background:var(--lb-panel); border:1px solid var(--lb-border);
        border-radius:14px; padding:12px 14px; margin-bottom:10px; }
      .lb-file { font-size:.82rem; padding:6px 10px; margin:4px 0; border-radius:9px;
        color:var(--lb-text);
        background:var(--lb-soft); border:1px solid var(--lb-border);
        display:flex; justify-content:space-between; }
      .lb-badge { font-size:.7rem; color:#0b0f17; background:var(--lb-accent);
        border-radius:6px; padding:1px 7px; font-weight:600; }
      .lb-src { background:var(--lb-panel); border-left:3px solid var(--lb-accent2);
        border-radius:8px; padding:8px 12px; margin:6px 0; font-size:.8rem;
        color:var(--lb-text); }
      .lb-src code { color:var(--lb-accent); }
      .stChatMessage { background:var(--lb-soft); border-radius:14px; }
      /* --- Sohbet & genel metin rengini TEMAYA GÖRE ayarla (dinamik) --- */
      .stChatMessage, .stChatMessage *,
      .stChatMessage p, .stChatMessage li, .stChatMessage span,
      .stMarkdown, .stMarkdown p, .stMarkdown li {
        color:var(--lb-text) !important;
      }
      /* satır içi kod accent kalsın */
      .stChatMessage code { color:var(--lb-accent) !important; }
      /* sohbet giriş kutusu yazısı da temaya göre */
      .stChatInput textarea, .stChatInput input { color:var(--lb-text) !important; }
    </style>
    """,
    unsafe_allow_html=True,
)

# --------------------------------------------------------------------------
# Yardımcılar
# --------------------------------------------------------------------------
@st.cache_data(show_spinner=False)
def list_indexed_files() -> list[tuple[str, str]]:
    """data/ klasöründeki desteklenen dosyaları (yol, tip) olarak döndürür."""
    out = []
    root = config.DATA_DIR
    if root.exists():
        for p in sorted(root.rglob("*")):
            if p.is_file() and p.suffix.lower() in config.EXTENSION_MAP:
                out.append((str(p.relative_to(root)), config.EXTENSION_MAP[p.suffix.lower()]))
    return out


def db_count() -> int:
    try:
        return get_engine().count()
    except Exception:
        return -1


# --------------------------------------------------------------------------
# Header
# --------------------------------------------------------------------------
st.markdown(
    """
    <div class="lb-hero">
      <h1>🧠 LocalBrain RAG</h1>
      <p>Kişisel Bilgi Asistanı · %100 yerel · Ollama + ChromaDB</p>
    </div>
    """,
    unsafe_allow_html=True,
)

# --------------------------------------------------------------------------
# SOL PANEL — dosyalar + ayarlar + durum
# --------------------------------------------------------------------------
with st.sidebar:
    # --- Canlı dosya yükleme + indeksleme ---
    st.markdown("### ⬆️ Dosya Yükle & İndeksle")
    uploaded = st.file_uploader(
        "Kod veya doküman ekle",
        accept_multiple_files=True,
        type=[e.lstrip(".") for e in config.EXTENSION_MAP.keys()],
        label_visibility="collapsed",
    )
    if uploaded and st.button("📥 Yüklenenleri indeksle", use_container_width=True):
        tmp_paths = []
        tmpdir = tempfile.mkdtemp(prefix="lb_upload_")
        for uf in uploaded:
            p = Path(tmpdir) / uf.name
            p.write_bytes(uf.getbuffer())
            tmp_paths.append(p)
        with st.spinner(f"{len(tmp_paths)} dosya indeksleniyor…"):
            try:
                added = add_files(tmp_paths, copy_into_data=True)
                get_engine().refresh()          # BM25 dahil retriever'ı tazele
                list_indexed_files.clear()
                st.success(f"✅ {added} parça eklendi.")
                st.rerun()
            except Exception as e:
                st.error(f"İndeksleme hatası: {e}")

    st.divider()
    st.markdown("### 📁 İndekslenen Dosyalar")
    files = list_indexed_files()
    if files:
        for name, ftype in files[:200]:
            st.markdown(
                f'<div class="lb-file"><span>{name}</span><span class="lb-badge">{ftype}</span></div>',
                unsafe_allow_html=True,
            )
        st.caption(f"Toplam {len(files)} dosya · data/ klasörü")
    else:
        st.info("data/ klasörü boş. Dosya ekleyip indeksleyin.")

    st.divider()
    st.markdown("### ⚙️ Yapılandırma")
    st.code(config.describe(), language="text")

    n = db_count()
    if n > 0:
        st.success(f"Vektör DB hazır · {n} parça")
    elif n == 0:
        st.warning("DB boş — terminalden indeksleyin:\n`python -m src.ingest --reset`")
    else:
        st.error("Engine'e ulaşılamadı (Ollama kapalı olabilir).")

    if st.button("🔄 Dosya listesini yenile"):
        list_indexed_files.clear()
        st.rerun()

# --------------------------------------------------------------------------
# ORTA — Sohbet
# --------------------------------------------------------------------------
if "messages" not in st.session_state:
    st.session_state.messages = []

# geçmişi göster
for msg in st.session_state.messages:
    with st.chat_message(msg["role"], avatar="🧑" if msg["role"] == "user" else "🧠"):
        st.markdown(msg["content"])
        if msg.get("sources"):
            with st.expander(f"📚 {len(msg['sources'])} kaynak"):
                for s in msg["sources"]:
                    st.markdown(
                        f'<div class="lb-src">📄 <code>{s["source"]}</code> '
                        f'· {s["filetype"]} · chunk {s["chunk"]}<br>'
                        f'<span style="color:#c8d0de">{s["preview"]}</span></div>',
                        unsafe_allow_html=True,
                    )

# giriş
prompt = st.chat_input("Belgelerine bir şey sor… (örn. ESP32 güç tasarrufu yöntemleri)")
if prompt:
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user", avatar="🧑"):
        st.markdown(prompt)

    with st.chat_message("assistant", avatar="🧠"):
        try:
            if config.STREAMING:
                with st.spinner("Bağlam getiriliyor…"):
                    tokens, sources = get_engine().ask_stream(prompt)
                # token token akıt ve nihai metni topla
                answer = st.write_stream(tokens)
            else:
                with st.spinner("Düşünüyor…"):
                    res = get_engine().ask(prompt)
                    answer = res["answer"]
                    sources = res["sources"]
                st.markdown(answer)
        except Exception as e:
            answer = (
                f"❌ Hata: {e}\n\n"
                "Kontrol et: Ollama açık mı (`ollama serve`), model var mı "
                "(`ollama pull qwen2.5-coder:7b`), DB indekslendi mi "
                "(`python -m src.ingest --reset`)?"
            )
            sources = []
            st.markdown(answer)
        if sources:
            with st.expander(f"📚 {len(sources)} kaynak"):
                for s in sources:
                    st.markdown(
                        f'<div class="lb-src">📄 <code>{s["source"]}</code> '
                        f'· {s["filetype"]} · chunk {s["chunk"]}<br>'
                        f'<span style="color:#c8d0de">{s["preview"]}</span></div>',
                        unsafe_allow_html=True,
                    )

    st.session_state.messages.append(
        {"role": "assistant", "content": answer, "sources": sources}
    )
