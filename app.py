# =========================================================
# SISTEM REKOMENDASI KAPAL PHINISI LABUAN BAJO
# Sentence-BERT + Content-Based Filtering
# UI: Modern Dark Luxury Edition
#
# INSTALL:
#   pip install streamlit pandas sentence-transformers scikit-learn pillow torch
#
# JALANKAN:
#   streamlit run app.py
#
# CSV COLUMNS:
#   nama_kapal | kategori | harga | durasi | kapasitas
#   destinasi  | fasilitas | layanan | deskripsi | image_local
#   image_url  | link | content
# =========================================================

import streamlit as st
import pandas as pd
import numpy as np
import os
from pathlib import Path
from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity

# ─────────────────────────────────────────────────────────
# PAGE CONFIG
# ─────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Phinisi · Labuan Bajo",
    page_icon="🚢",
    layout="wide",
    initial_sidebar_state="collapsed"
)

# ─────────────────────────────────────────────────────────
# LOAD DATA & MODEL
# ─────────────────────────────────────────────────────────
@st.cache_data
def load_data():
    # Coba beberapa nama file CSV
    for fname in [
        "labuan_bajo_boats.csv",
        "output_bajo/labuan_bajo_boats.csv",
        "dataset_kapal_preprocessing.csv",
    ]:
        if os.path.exists(fname):
            df = pd.read_csv(fname)
            df["content"] = df["content"].fillna("")
            # Pastikan kolom image_url ada
            if "image_url" not in df.columns and "image_local" in df.columns:
                df["image_url"] = df["image_local"]
            # Pastikan kolom nama_paket ada (fallback ke nama_kapal)
            if "nama_paket" not in df.columns:
                df["nama_paket"] = df["nama_kapal"]
            return df
    st.error("❌  File CSV tidak ditemukan. Jalankan scraper terlebih dahulu.")
    st.stop()

@st.cache_resource
def load_model():
    return SentenceTransformer("paraphrase-multilingual-MiniLM-L12-v2")

@st.cache_data
def build_embeddings(_model, contents):
    return _model.encode(list(contents), show_progress_bar=False)

df         = load_data()
model      = load_model()
corpus_emb = build_embeddings(model, df["content"].tolist())


# ─────────────────────────────────────────────────────────
# FUNGSI REKOMENDASI
# ─────────────────────────────────────────────────────────
def recommend(query: str, top_k: int = 5, kategori: str = "Semua") -> pd.DataFrame:
    q_emb  = model.encode([query])
    scores = cosine_similarity(q_emb, corpus_emb)[0]
    out    = df.copy()
    out["skor"] = scores
    if kategori != "Semua":
        out = out[out["kategori"] == kategori]
    return out.sort_values("skor", ascending=False).head(top_k).reset_index(drop=True)


# ─────────────────────────────────────────────────────────
# FUNGSI EVALUASI
# ─────────────────────────────────────────────────────────
def precision_at_k(retrieved, relevant, k):
    if k == 0:
        return 0.0
    hits = sum(1 for item in retrieved[:k] if item in relevant)
    return hits / k

def recall_at_k(retrieved, relevant, k):
    if not relevant:
        return 0.0
    hits = sum(1 for item in retrieved[:k] if item in relevant)
    return hits / len(relevant)

def average_precision(retrieved, relevant):
    if not relevant:
        return 0.0
    hits, total = 0, 0.0
    for idx, item in enumerate(retrieved, start=1):
        if item in relevant:
            hits += 1
            total += hits / idx
    return total / len(relevant)

def evaluate(query, kategori, k_values, threshold):
    q_emb  = model.encode([query])
    scores = cosine_similarity(q_emb, corpus_emb)[0]
    pool   = df.copy()
    pool["_skor"] = scores
    if kategori != "Semua":
        pool = pool[pool["kategori"] == kategori]
    pool_sorted   = pool.sort_values("_skor", ascending=False).reset_index()
    retrieved_ids = pool_sorted["index"].tolist()
    relevant_ids  = set(
        pool_sorted.loc[pool_sorted["_skor"] >= threshold, "index"].tolist()
    )
    if not relevant_ids:
        top_n = max(1, int(len(pool_sorted) * 0.20))
        relevant_ids = set(pool_sorted.head(top_n)["index"].tolist())
    prec, rec = {}, {}
    for k in k_values:
        k_eff   = min(k, len(retrieved_ids))
        prec[k] = precision_at_k(retrieved_ids, relevant_ids, k_eff)
        rec[k]  = recall_at_k(retrieved_ids, relevant_ids, k_eff)
    ap = average_precision(retrieved_ids, relevant_ids)
    return {
        "precision_at_k": prec,
        "recall_at_k":    rec,
        "ap":             ap,
        "map":            ap,
        "n_relevant":     len(relevant_ids),
        "n_pool":         len(retrieved_ids),
        "threshold":      threshold,
    }


# ─────────────────────────────────────────────────────────
# HELPERS
# ─────────────────────────────────────────────────────────
KAT_META = {
    "VVIP":             ("#FFD700", "#2a1f00", "👑"),
    "VIP":              ("#C084FC", "#1e0a2e", "💎"),
    "LUXURY":           ("#38BDF8", "#021627", "✦"),
    "LUXURY_CHARTER":   ("#38BDF8", "#021627", "✦"),
    "PREMIUM_LUXURY":   ("#F472B6", "#2a0a1a", "🌸"),
    "DELUXE":           ("#34D399", "#012a1a", "⚡"),
    "SUPERIOR_CHARTER": ("#FB923C", "#2a1200", "🔱"),
    "OPEN_TRIP":        ("#A3E635", "#0f1f00", "🌿"),
    "SHARED_TRIP":      ("#60A5FA", "#001127", "🐳"),
}

def kat_style(k):
    k = str(k).upper()
    for key, val in KAT_META.items():
        if key in k:
            return val
    return ("#94A3B8", "#111827", "🚢")

def rank_medal(i):
    return {0: "🥇", 1: "🥈", 2: "🥉"}.get(i, f"#{i+1}")

def parse_chips(raw):
    if pd.isna(raw) or str(raw).strip() == "":
        return []
    return [x.strip() for x in str(raw).split(",") if x.strip()]

def score_color(v):
    if v >= 0.65: return "#10B981"
    if v >= 0.35: return "#F59E0B"
    return "#EF4444"

def get_image(row):
    """Coba image_local dulu, fallback ke image_url."""
    local = str(row.get("image_local", ""))
    if local and local != "TIDAK ADA" and os.path.exists(local):
        return local
    url = str(row.get("image_url", ""))
    if url and url != "TIDAK ADA" and url.startswith("http"):
        return url
    return None


# ─────────────────────────────────────────────────────────
# SESSION STATE
# ─────────────────────────────────────────────────────────
for key, val in [
    ("results", None), ("last_query", ""), ("eval_data", None)
]:
    if key not in st.session_state:
        st.session_state[key] = val


# ─────────────────────────────────────────────────────────
# GLOBAL CSS — Dark Luxury Nautical
# ─────────────────────────────────────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Cormorant+Garamond:ital,wght@0,400;0,600;0,700;1,400&family=DM+Sans:wght@300;400;500;600&family=JetBrains+Mono:wght@400;500&display=swap');

:root {
    --bg:          #080C14;
    --bg2:         #0D1220;
    --bg3:         #111827;
    --border:      rgba(56,189,248,0.12);
    --border2:     rgba(56,189,248,0.22);
    --gold:        #E8C96A;
    --sky:         #38BDF8;
    --sky2:        #0EA5E9;
    --muted:       #64748B;
    --text:        #E2E8F0;
    --text2:       #94A3B8;
    --card:        rgba(13,18,32,0.95);
    --radius:      20px;
    --radius-sm:   12px;
}

*, *::before, *::after { box-sizing: border-box; margin: 0; padding: 0; }

.stApp {
    background: var(--bg) !important;
    color: var(--text) !important;
    font-family: 'DM Sans', sans-serif !important;
}
.stApp::before {
    content: '';
    position: fixed; inset: 0; z-index: 0; pointer-events: none;
    background:
        radial-gradient(ellipse 80% 50% at 10% -10%, rgba(14,165,233,0.07) 0%, transparent 60%),
        radial-gradient(ellipse 60% 40% at 90% 100%, rgba(232,201,106,0.05) 0%, transparent 60%);
}

#MainMenu, footer, header, .stDeployButton { display: none !important; }
.block-container { padding: 0 2rem 5rem !important; max-width: 1380px !important; position: relative; z-index: 1; }
[data-testid="column"] { padding: 0 8px !important; }

/* Scrollbar */
::-webkit-scrollbar { width: 5px; }
::-webkit-scrollbar-track { background: var(--bg2); }
::-webkit-scrollbar-thumb { background: rgba(56,189,248,0.3); border-radius: 99px; }

/* ── HERO ── */
.hero {
    text-align: center;
    padding: 60px 20px 16px;
    margin-bottom: 40px;
    position: relative;
}
.hero-anchor {
    font-family: 'JetBrains Mono', monospace;
    font-size: 11px; letter-spacing: .22em; text-transform: uppercase;
    color: var(--sky); opacity: .8; margin-bottom: 20px;
    display: flex; align-items: center; justify-content: center; gap: 16px;
}
.hero-anchor::before, .hero-anchor::after {
    content: ''; flex: 0 0 48px; height: 1px;
    background: linear-gradient(90deg, transparent, rgba(56,189,248,.4));
}
.hero-anchor::after { transform: scaleX(-1); }

.hero-title {
    font-family: 'Cormorant Garamond', serif;
    font-size: clamp(36px, 6vw, 72px); font-weight: 700;
    line-height: 1.05; letter-spacing: -.01em;
    background: linear-gradient(160deg, #fff 0%, var(--sky) 50%, var(--gold) 100%);
    -webkit-background-clip: text; -webkit-text-fill-color: transparent;
    background-clip: text; margin-bottom: 8px;
}
.hero-sub {
    font-size: 13px; color: var(--muted); letter-spacing: .14em;
    text-transform: uppercase; margin-bottom: 16px;
    font-family: 'JetBrains Mono', monospace;
}
.hero-desc {
    font-size: 15.5px; font-weight: 300; color: var(--text2);
    line-height: 1.85; max-width: 520px; margin: 0 auto 0;
}
.hero-rule {
    width: 1px; height: 56px;
    background: linear-gradient(180deg, var(--sky), transparent);
    margin: 28px auto 0;
}

/* ── STAT BAR ── */
.stat-bar {
    display: flex; align-items: center; justify-content: center;
    gap: 0; margin-bottom: 40px; flex-wrap: wrap;
}
.stat-item {
    display: flex; flex-direction: column; align-items: center;
    padding: 14px 32px; border-right: 1px solid var(--border);
    min-width: 110px;
}
.stat-item:last-child { border-right: none; }
.stat-val {
    font-family: 'Cormorant Garamond', serif; font-size: 28px;
    font-weight: 700; color: var(--sky); line-height: 1;
}
.stat-lbl { font-size: 10px; color: var(--muted); letter-spacing: .14em; text-transform: uppercase; margin-top: 4px; font-family: 'JetBrains Mono', monospace; }

/* ── SEARCH PANEL ── */
.search-panel {
    background: var(--bg2);
    border: 1px solid var(--border2);
    border-radius: var(--radius);
    padding: 32px 36px 26px;
    margin-bottom: 16px;
    position: relative; overflow: hidden;
}
.search-panel::before {
    content: '';
    position: absolute; top: 0; left: 0; right: 0; height: 2px;
    background: linear-gradient(90deg, transparent, var(--sky), var(--gold), var(--sky), transparent);
}
.sp-head { font-family: 'JetBrains Mono', monospace; font-size: 10px; letter-spacing: .18em; text-transform: uppercase; color: var(--sky); margin-bottom: 6px; }
.sp-hint { font-size: 13.5px; font-weight: 300; color: var(--muted); margin-bottom: 20px; line-height: 1.7; }
.ex-label { font-family: 'JetBrains Mono', monospace; font-size: 9px; letter-spacing: .18em; text-transform: uppercase; color: var(--muted); margin-bottom: 10px; }
.ex-wrap { display: flex; flex-wrap: wrap; gap: 7px; }
.ex-chip {
    font-size: 11.5px; padding: 5px 13px;
    background: rgba(56,189,248,0.06);
    border: 1px solid rgba(56,189,248,0.18);
    border-radius: 99px; color: var(--sky2); cursor: default;
    transition: background .2s;
}
.ex-chip:hover { background: rgba(56,189,248,0.12); }

/* ── INPUTS ── */
.stTextArea textarea {
    background: rgba(255,255,255,0.04) !important;
    border: 1px solid rgba(56,189,248,0.2) !important;
    border-radius: 14px !important;
    color: var(--text) !important;
    font-family: 'DM Sans', sans-serif !important;
    font-size: 15px !important; line-height: 1.75 !important;
    padding: 16px 20px !important;
    transition: border-color .2s, box-shadow .2s;
}
.stTextArea textarea:focus {
    border-color: var(--sky) !important;
    box-shadow: 0 0 0 3px rgba(56,189,248,0.12) !important;
}
.stTextArea textarea::placeholder { color: #475569 !important; }
.stTextArea label { display: none !important; }

.stSelectbox > div > div {
    background: rgba(255,255,255,0.04) !important;
    border: 1px solid rgba(56,189,248,0.2) !important;
    border-radius: 12px !important;
    color: var(--text) !important;
    font-family: 'DM Sans', sans-serif !important;
}
.stSelectbox label, .stNumberInput label, .stSlider label, .stMultiSelect label {
    color: #4B5563 !important; font-size: 10px !important;
    font-weight: 600 !important; letter-spacing: .16em !important;
    text-transform: uppercase !important;
    font-family: 'JetBrains Mono', monospace !important;
}
.stNumberInput > div > div {
    background: rgba(255,255,255,0.04) !important;
    border: 1px solid rgba(56,189,248,0.2) !important;
    border-radius: 12px !important; color: var(--text) !important;
}
.stMultiSelect > div > div {
    background: rgba(255,255,255,0.04) !important;
    border: 1px solid rgba(56,189,248,0.2) !important;
    border-radius: 12px !important; color: var(--text) !important;
}
.stSlider > div { padding: 0 !important; }

.stButton > button {
    background: linear-gradient(135deg, #0369A1 0%, #0284C7 50%, #38BDF8 100%) !important;
    color: #fff !important; border: none !important;
    border-radius: 14px !important; padding: 14px 28px !important;
    font-family: 'DM Sans', sans-serif !important;
    font-weight: 600 !important; font-size: 14.5px !important;
    letter-spacing: .03em !important; width: 100% !important;
    box-shadow: 0 4px 24px rgba(56,189,248,0.22) !important;
    transition: all .25s !important;
}
.stButton > button:hover {
    box-shadow: 0 6px 36px rgba(56,189,248,0.40) !important;
    transform: translateY(-2px) !important;
}

/* ── RESULT HEADER ── */
.rh {
    display: flex; align-items: center; justify-content: space-between;
    flex-wrap: wrap; gap: 12px;
    margin: 40px 0 24px; padding-bottom: 16px;
    border-bottom: 1px solid var(--border);
}
.rh-title {
    font-family: 'Cormorant Garamond', serif;
    font-size: 26px; font-weight: 700; color: #fff;
}
.rh-qtag {
    display: inline-flex; align-items: center; gap: 8px;
    padding: 7px 16px; border-radius: 10px;
    background: rgba(56,189,248,0.08);
    border: 1px solid rgba(56,189,248,0.2);
    font-size: 12.5px; color: var(--sky2);
    max-width: 420px; overflow: hidden;
    white-space: nowrap; text-overflow: ellipsis;
}

/* ── EVAL PANEL ── */
.eval-wrap {
    background: var(--bg2);
    border: 1px solid rgba(232,201,106,0.18);
    border-radius: var(--radius); padding: 30px 32px 26px;
    margin-bottom: 32px; position: relative; overflow: hidden;
}
.eval-wrap::before {
    content: '';
    position: absolute; top: 0; left: 0; right: 0; height: 2px;
    background: linear-gradient(90deg, transparent, var(--gold), transparent);
}
.eval-title {
    font-family: 'Cormorant Garamond', serif;
    font-size: 22px; font-weight: 700; color: var(--gold); margin-bottom: 6px;
}
.eval-meta { font-size: 12.5px; color: var(--muted); line-height: 1.8; margin-bottom: 26px; }
.eval-meta b { color: var(--sky); }

.mcard {
    background: rgba(255,255,255,0.03);
    border: 1px solid rgba(255,255,255,0.07);
    border-radius: 16px; padding: 22px 16px 18px; text-align: center;
}
.mcard-icon { font-size: 24px; margin-bottom: 10px; }
.mcard-lbl { font-family: 'JetBrains Mono', monospace; font-size: 9px; letter-spacing: .18em; text-transform: uppercase; color: var(--muted); margin-bottom: 12px; }
.mcard-val { font-family: 'Cormorant Garamond', serif; font-size: 38px; font-weight: 700; line-height: 1; margin-bottom: 6px; }
.mcard-desc { font-size: 11px; color: #4B5563; line-height: 1.6; }

.etable { width: 100%; border-collapse: collapse; font-size: 13px; }
.etable th {
    background: rgba(232,201,106,0.06);
    color: var(--gold); font-size: 9.5px;
    font-family: 'JetBrains Mono', monospace;
    letter-spacing: .14em; text-transform: uppercase;
    padding: 10px 18px; text-align: center;
    border-bottom: 1px solid rgba(232,201,106,0.15);
}
.etable td { padding: 9px 18px; text-align: center; border-bottom: 1px solid var(--border); font-weight: 500; color: var(--text2); }
.etable tr:last-child td { border-bottom: none; }

.brow { display: flex; align-items: center; gap: 10px; margin-bottom: 8px; }
.blbl { width: 72px; font-size: 11px; font-weight: 500; color: var(--muted); text-align: right; flex-shrink: 0; font-family: 'JetBrains Mono', monospace; }
.btrack { flex: 1; height: 7px; background: rgba(255,255,255,0.06); border-radius: 99px; overflow: hidden; }
.bfill-p { height: 100%; border-radius: 99px; background: linear-gradient(90deg,#0369a1,#38bdf8); }
.bfill-r { height: 100%; border-radius: 99px; background: linear-gradient(90deg,#059669,#34d399); }
.bnum { width: 40px; font-size: 11px; font-weight: 600; text-align: right; font-family: 'JetBrains Mono', monospace; }

.eval-note {
    background: rgba(245,158,11,0.06);
    border: 1px solid rgba(245,158,11,0.2);
    border-left: 3px solid #F59E0B;
    border-radius: 0 10px 10px 0;
    padding: 12px 18px; font-size: 12px;
    color: #92400E; line-height: 1.8; margin-top: 22px;
    color: #D97706;
}

/* ── VESSEL CARD ── */
.vcard {
    background: var(--card);
    border: 1px solid var(--border);
    border-radius: var(--radius);
    margin-bottom: 28px; overflow: hidden;
    position: relative;
    transition: border-color .3s, box-shadow .3s;
    box-shadow: 0 8px 32px rgba(0,0,0,0.36);
}
.vcard:hover {
    border-color: rgba(56,189,248,0.3);
    box-shadow: 0 16px 56px rgba(0,0,0,0.5), 0 0 0 1px rgba(56,189,248,0.12);
}
.vcard-glow {
    position: absolute; top: 0; left: 0; right: 0; height: 3px;
    background: linear-gradient(90deg, transparent 0%, var(--accent-color) 50%, transparent 100%);
}
.vcard-body { padding: 28px 30px 24px; }

.rank-wrap { display: flex; align-items: center; gap: 10px; margin-bottom: 16px; }
.rank-num { font-family: 'JetBrains Mono', monospace; font-size: 11px; color: var(--muted); letter-spacing: .1em; }

.score-wrap { margin-top: 18px; }
.score-row { display: flex; justify-content: space-between; align-items: baseline; margin-bottom: 8px; }
.score-lbl { font-family: 'JetBrains Mono', monospace; font-size: 9px; letter-spacing: .16em; text-transform: uppercase; color: var(--muted); }
.score-val { font-family: 'JetBrains Mono', monospace; font-size: 15px; font-weight: 500; }
.score-track { height: 4px; background: rgba(255,255,255,0.07); border-radius: 99px; overflow: hidden; }
.score-fill { height: 100%; border-radius: 99px; background: linear-gradient(90deg, #0369a1, #38bdf8, var(--gold)); }

.kat-badge {
    display: inline-flex; align-items: center; gap: 5px;
    padding: 4px 12px; border-radius: 99px;
    font-family: 'JetBrains Mono', monospace;
    font-size: 9px; letter-spacing: .16em; text-transform: uppercase;
    font-weight: 600; margin-bottom: 14px;
}
.vname { font-family: 'Cormorant Garamond', serif; font-size: 26px; font-weight: 700; color: #fff; line-height: 1.15; margin-bottom: 4px; }
.vship { font-size: 12.5px; color: var(--muted); margin-bottom: 22px; }
.vship b { color: var(--sky2); font-weight: 500; }

.igrid { display: grid; grid-template-columns: 1fr 1fr; gap: 10px; margin-bottom: 20px; }
.iitem {
    background: rgba(255,255,255,0.03); border: 1px solid rgba(255,255,255,0.06);
    border-radius: 12px; padding: 12px 14px;
}
.ilbl { font-family: 'JetBrains Mono', monospace; font-size: 9px; letter-spacing: .14em; text-transform: uppercase; color: var(--muted); margin-bottom: 6px; }
.ival { font-size: 14px; font-weight: 500; color: var(--text); }
.ival.gold { color: var(--gold); }
.ival.sky  { color: var(--sky); }
.ival.grn  { color: #34D399; }

.stag {
    display: flex; align-items: center; gap: 10px;
    font-family: 'JetBrains Mono', monospace;
    font-size: 9px; letter-spacing: .16em; text-transform: uppercase;
    color: var(--muted); margin-bottom: 10px;
}
.stag::after { content: ''; flex: 1; height: 1px; background: var(--border); }

.dest-row { display: flex; align-items: center; gap: 8px; margin-bottom: 18px; }
.dest-dot { width: 5px; height: 5px; border-radius: 50%; background: var(--sky); flex-shrink: 0; }
.dest-txt { font-size: 13.5px; color: var(--text2); }

.chip-fas {
    display: inline-block; padding: 5px 11px; margin: 3px;
    background: rgba(56,189,248,0.07); border: 1px solid rgba(56,189,248,0.15);
    border-radius: 8px; font-size: 11.5px; color: var(--sky2);
}
.chip-lay {
    display: inline-block; padding: 5px 11px; margin: 3px;
    background: rgba(52,211,153,0.07); border: 1px solid rgba(52,211,153,0.15);
    border-radius: 8px; font-size: 11.5px; color: #34D399;
}

.divider { height: 1px; margin: 20px 0; background: var(--border); }

.desc-box {
    background: rgba(255,255,255,0.025);
    border-left: 2px solid rgba(56,189,248,0.25);
    border-radius: 0 12px 12px 0;
    padding: 14px 18px; font-size: 13.5px;
    color: var(--text2); line-height: 1.9; font-weight: 300;
    margin-bottom: 22px;
}

.stLinkButton a {
    background: rgba(56,189,248,0.1) !important;
    color: var(--sky) !important;
    border: 1px solid rgba(56,189,248,0.25) !important;
    border-radius: 11px !important; padding: 10px 24px !important;
    font-family: 'DM Sans', sans-serif !important;
    font-weight: 500 !important; font-size: 13px !important;
    text-decoration: none !important;
    transition: all .2s !important;
}

/* ── LANDING / EMPTY ── */
.land { text-align: center; padding: 80px 20px 60px; }
.land-icon { font-size: 56px; margin-bottom: 20px; opacity: .7; }
.land-h { font-family: 'Cormorant Garamond', serif; font-size: 30px; font-weight: 700; color: #fff; margin-bottom: 12px; }
.land-p { font-size: 14.5px; color: var(--muted); line-height: 1.9; max-width: 440px; margin: 0 auto 36px; }
.feat-grid { display: flex; justify-content: center; gap: 14px; flex-wrap: wrap; }
.feat-item {
    background: var(--bg2); border: 1px solid var(--border);
    border-radius: 16px; padding: 20px 24px; text-align: center; min-width: 130px;
}
.feat-icon { font-size: 26px; margin-bottom: 10px; }
.feat-lbl { font-family: 'JetBrains Mono', monospace; font-size: 10px; letter-spacing: .14em; text-transform: uppercase; color: var(--sky); }
.feat-sub { font-size: 11px; color: var(--muted); margin-top: 4px; }

/* ── FOOTER ── */
.footer {
    text-align: center; padding: 48px 20px 24px;
    border-top: 1px solid var(--border); margin-top: 64px;
}
.foot-title { font-family: 'Cormorant Garamond', serif; font-size: 20px; color: var(--gold); margin-bottom: 6px; }
.foot-sub { font-family: 'JetBrains Mono', monospace; font-size: 10px; color: var(--muted); letter-spacing: .14em; text-transform: uppercase; }

/* Dark overrides for streamlit widgets */
[data-testid="stExpander"] {
    background: var(--bg2) !important;
    border: 1px solid var(--border) !important;
    border-radius: 14px !important;
}
[data-testid="stExpander"] summary { color: var(--text2) !important; }
.stSlider [data-baseweb="slider"] { background: transparent !important; }
</style>
""", unsafe_allow_html=True)


# ─────────────────────────────────────────────────────────
# HERO
# ─────────────────────────────────────────────────────────
total_kapal = len(df)
cat_count   = df["kategori"].nunique() if "kategori" in df.columns else 0
img_count   = len(df[df.get("image_status", pd.Series()) == "ADA"]) if "image_status" in df.columns else 0

st.markdown(f"""
<div class="hero">
    <div class="hero-anchor">⚓ &nbsp; Sentence-BERT · Content-Based Filtering · Labuan Bajo</div>
    <div class="hero-title">Temukan Kapal<br>Phinisi Impian Anda</div>
    <div class="hero-sub">Nusa Tenggara Timur · Komodo · Flores</div>
    <div class="hero-desc">
        Deskripsikan wisata impian Anda dalam kata-kata. Sistem rekomendasi
        berbasis kecerdasan semantik akan menemukan kapal terbaik untuk Anda.
    </div>
    <div class="hero-rule"></div>
</div>

<div class="stat-bar">
    <div class="stat-item">
        <div class="stat-val">{total_kapal}</div>
        <div class="stat-lbl">Total Kapal</div>
    </div>
    <div class="stat-item">
        <div class="stat-val">{cat_count}</div>
        <div class="stat-lbl">Kategori</div>
    </div>
    <div class="stat-item">
        <div class="stat-val">SBERT</div>
        <div class="stat-lbl">Model AI</div>
    </div>
    <div class="stat-item">
        <div class="stat-val">Cosine</div>
        <div class="stat-lbl">Similarity</div>
    </div>
</div>
""", unsafe_allow_html=True)


# ─────────────────────────────────────────────────────────
# SEARCH PANEL
# ─────────────────────────────────────────────────────────
st.markdown("""
<div class="search-panel">
    <div class="sp-head">🔍 &nbsp; Deskripsikan Wisata Impian Anda</div>
    <div class="sp-hint">
        Tulis dalam Bahasa Indonesia atau Inggris. Semakin detail deskripsi Anda
        — tujuan, aktivitas, fasilitas, durasi, anggaran — semakin relevan hasilnya.
    </div>
""", unsafe_allow_html=True)

query_input = st.text_area(
    "q",
    placeholder=(
        "Contoh: Ingin honeymoon 4 hari di Komodo, kapal VVIP mewah dengan "
        "jacuzzi, sunset cruise, snorkeling di Pink Beach, kapasitas 2 orang..."
    ),
    height=120,
    key="query_area",
    label_visibility="collapsed"
)

st.markdown("""
    <div class="ex-label">💡 Contoh Query</div>
    <div class="ex-wrap">
        <span class="ex-chip">🤿 Snorkeling &amp; diving Komodo</span>
        <span class="ex-chip">🏝️ Island hopping 5 hari keluarga</span>
        <span class="ex-chip">👑 Honeymoon VVIP jacuzzi sunset</span>
        <span class="ex-chip">🐉 Trekking Rinca komodo dragon</span>
        <span class="ex-chip">📸 Sunset cruise Labuan Bajo</span>
        <span class="ex-chip">💰 Open trip budget backpacker</span>
        <span class="ex-chip">🌊 Manta Point Castle Rock diving</span>
    </div>
</div>
""", unsafe_allow_html=True)


# ─────────────────────────────────────────────────────────
# FILTER + SEARCH BUTTON
# ─────────────────────────────────────────────────────────
fc1, fc2, fc3 = st.columns([2.0, 0.85, 1.05])

with fc1:
    kat_opts = ["Semua"] + sorted(df["kategori"].dropna().unique().tolist())
    kat = st.selectbox("FILTER KATEGORI", kat_opts, key="kat_sel")

with fc2:
    topk = st.number_input("JUMLAH HASIL", min_value=1, max_value=20, value=5, step=1, key="topk_num")

with fc3:
    st.markdown("<div style='height:26px'></div>", unsafe_allow_html=True)
    btn_search = st.button("🔍  Cari Rekomendasi", use_container_width=True, key="btn_s")


# ─────────────────────────────────────────────────────────
# EVALUASI EXPANDER
# ─────────────────────────────────────────────────────────
with st.expander("📊  Panel Evaluasi — Precision · Recall · MAP", expanded=False):
    ev1, ev2 = st.columns([1.6, 1])
    with ev1:
        threshold = st.slider(
            "Threshold relevansi (cosine similarity ≥ nilai ini = relevan)",
            min_value=0.10, max_value=0.90, value=0.30, step=0.05,
            key="thresh_sl"
        )
        k_values = st.multiselect(
            "Nilai K yang dievaluasi",
            options=[1, 3, 5, 10, 15, 20],
            default=[1, 3, 5, 10],
            key="kvals_ms"
        )
    with ev2:
        st.markdown("""
        <div style="background:rgba(232,201,106,.06);border:1px solid rgba(232,201,106,.15);
            border-radius:14px;padding:16px 18px;font-size:12.5px;color:#94A3B8;line-height:1.9;">
            <span style="color:#E8C96A;font-weight:600">📖 Metrik Evaluasi</span><br>
            <b style="color:#94A3B8">Precision@K</b> — proporsi relevan di top-K<br>
            <b style="color:#94A3B8">Recall@K</b> — cakupan dokumen relevan<br>
            <b style="color:#94A3B8">AP</b> — kualitas urutan ranking<br>
            <b style="color:#94A3B8">MAP</b> — Mean AP (= AP untuk 1 query)
        </div>
        """, unsafe_allow_html=True)
    btn_eval = st.button("📊  Hitung Evaluasi", use_container_width=True, key="btn_eval_run")


# ─────────────────────────────────────────────────────────
# PROCESS
# ─────────────────────────────────────────────────────────
if btn_search:
    if not query_input.strip():
        st.warning("⚠️  Masukkan deskripsi wisata terlebih dahulu.")
    else:
        with st.spinner("🧠  Memproses embedding & cosine similarity..."):
            res = recommend(query_input.strip(), top_k=int(topk), kategori=kat)
        st.session_state.results    = res
        st.session_state.last_query = query_input.strip()
        st.session_state.eval_data  = None

if btn_eval:
    q = query_input.strip() or st.session_state.last_query
    if not q:
        st.warning("⚠️  Jalankan pencarian terlebih dahulu.")
    else:
        kv = sorted(k_values) if k_values else [1, 3, 5, 10]
        with st.spinner("📊  Menghitung metrik evaluasi..."):
            st.session_state.eval_data = evaluate(
                query=q, kategori=kat, k_values=kv, threshold=threshold
            )


# ─────────────────────────────────────────────────────────
# RENDER HASIL
# ─────────────────────────────────────────────────────────
results    = st.session_state.results
last_query = st.session_state.last_query

# ════ ADA HASIL ════
if results is not None and len(results) > 0:

    qd = last_query[:65] + ("…" if len(last_query) > 65 else "")
    st.markdown(f"""
    <div class="rh">
        <div class="rh-title">✦ &nbsp;{len(results)} Rekomendasi Terbaik</div>
        <div class="rh-qtag">🔍 "{qd}"</div>
    </div>
    """, unsafe_allow_html=True)

    # ── EVAL PANEL ──────────────────────────────────────
    ev = st.session_state.eval_data
    if ev is not None:
        k_list = sorted(ev["precision_at_k"].keys())
        best_k = max(k_list)
        p_best = ev["precision_at_k"][best_k]
        r_best = ev["recall_at_k"][best_k]
        ap_val = ev["ap"]
        map_val= ev["map"]

        st.markdown('<div class="eval-wrap">', unsafe_allow_html=True)
        st.markdown(f"""
        <div class="eval-title">📊 Hasil Evaluasi Sistem</div>
        <div class="eval-meta">
            Query: <i>"{last_query[:85]}{'…' if len(last_query)>85 else ''}"</i>
            &nbsp;·&nbsp; Threshold: <b>{ev['threshold']}</b>
            &nbsp;·&nbsp; Relevan: <b>{ev['n_relevant']}</b> / <b>{ev['n_pool']}</b> dokumen
        </div>
        """, unsafe_allow_html=True)

        mc1, mc2, mc3, mc4 = st.columns(4)
        cards = [
            (mc1, "🎯", f"Precision@{best_k}", p_best, f"{p_best*100:.1f}% dari top-{best_k} relevan"),
            (mc2, "🔁", f"Recall@{best_k}",    r_best, f"{r_best*100:.1f}% dokumen relevan ditemukan"),
            (mc3, "📈", "Avg Precision",        ap_val, "Kualitas ranking query ini"),
            (mc4, "🗺️", "MAP Score",            map_val, "Mean Average Precision"),
        ]
        for col, icon, lbl, val, desc in cards:
            with col:
                c = score_color(val)
                st.markdown(f"""
                <div class="mcard">
                    <div class="mcard-icon">{icon}</div>
                    <div class="mcard-lbl">{lbl}</div>
                    <div class="mcard-val" style="color:{c}">{val:.3f}</div>
                    <div class="mcard-desc">{desc}</div>
                </div>
                """, unsafe_allow_html=True)

        st.markdown("<div style='height:28px'></div>", unsafe_allow_html=True)

        tcol, bcol = st.columns([1, 1.5])
        with tcol:
            st.markdown('<div class="stag">📋 Tabel K-Metrics</div>', unsafe_allow_html=True)
            rows = ""
            for k in k_list:
                p = ev["precision_at_k"][k]
                r = ev["recall_at_k"][k]
                rows += (
                    f"<tr><td><b>K = {k}</b></td>"
                    f"<td style='color:{score_color(p)};font-weight:700'>{p:.4f}</td>"
                    f"<td style='color:{score_color(r)};font-weight:700'>{r:.4f}</td></tr>"
                )
            st.markdown(f"""
            <table class="etable">
                <thead><tr><th>K</th><th>Precision@K</th><th>Recall@K</th></tr></thead>
                <tbody>{rows}</tbody>
            </table>
            """, unsafe_allow_html=True)

        with bcol:
            st.markdown('<div class="stag">📊 Visualisasi Bar</div>', unsafe_allow_html=True)
            for k in k_list:
                p = ev["precision_at_k"][k]
                r = ev["recall_at_k"][k]
                pc = score_color(p); rc = score_color(r)
                st.markdown(f"""
                <div style="margin-bottom:16px">
                    <div style="font-family:'JetBrains Mono',monospace;font-size:9px;
                        letter-spacing:.14em;text-transform:uppercase;color:#38BDF8;margin-bottom:8px">K = {k}</div>
                    <div class="brow">
                        <div class="blbl">Precision</div>
                        <div class="btrack"><div class="bfill-p" style="width:{p*100:.1f}%"></div></div>
                        <div class="bnum" style="color:{pc}">{p:.3f}</div>
                    </div>
                    <div class="brow">
                        <div class="blbl">Recall</div>
                        <div class="btrack"><div class="bfill-r" style="width:{r*100:.1f}%"></div></div>
                        <div class="bnum" style="color:{rc}">{r:.3f}</div>
                    </div>
                </div>
                """, unsafe_allow_html=True)

        st.markdown(f"""
        <div class="eval-note">
            ⚠️ <b>Catatan:</b> Evaluasi menggunakan <b>proxy ground-truth berbasis cosine similarity</b>
            (threshold ≥ {ev['threshold']}). Untuk akurasi lebih tinggi, siapkan
            <code>ground_truth.csv</code> dengan anotasi manual.
        </div>
        """, unsafe_allow_html=True)
        st.markdown("</div>", unsafe_allow_html=True)
        st.markdown("<div style='height:10px'></div>", unsafe_allow_html=True)

    # ── VESSEL CARDS ────────────────────────────────────
    for i, row in results.iterrows():
        score    = float(row.get("skor", 0))
        score_pct= round(min(score * 100, 100), 1)
        medal    = rank_medal(i)
        acc, abg, aicon = kat_style(row.get("kategori", ""))

        st.markdown(
            f'<div class="vcard">'
            f'<div class="vcard-glow" style="--accent-color:{acc}"></div>'
            f'<div class="vcard-body">',
            unsafe_allow_html=True
        )

        img_col, det_col = st.columns([1.0, 1.6])

        with img_col:
            st.markdown(
                f'<div class="rank-wrap">'
                f'<span style="font-size:24px">{medal}</span>'
                f'<span class="rank-num">Rank #{i+1}</span>'
                f'</div>',
                unsafe_allow_html=True
            )

            img_src = get_image(row)
            if img_src:
                try:
                    st.image(img_src, use_container_width=True)
                except Exception:
                    st.markdown(
                        '<div style="height:200px;background:rgba(56,189,248,0.06);'
                        'border:1px solid rgba(56,189,248,0.12);border-radius:14px;'
                        'display:flex;align-items:center;justify-content:center;'
                        'font-size:44px;color:rgba(56,189,248,0.3);">🚢</div>',
                        unsafe_allow_html=True
                    )
            else:
                st.markdown(
                    '<div style="height:200px;background:rgba(56,189,248,0.04);'
                    'border:1px solid rgba(56,189,248,0.1);border-radius:14px;'
                    'display:flex;flex-direction:column;align-items:center;'
                    'justify-content:center;gap:8px;">'
                    '<span style="font-size:44px;opacity:.3">🚢</span>'
                    '<span style="font-size:11px;color:#374151;font-family:monospace">No Image</span>'
                    '</div>',
                    unsafe_allow_html=True
                )

            st.markdown(f"""
            <div class="score-wrap">
                <div class="score-row">
                    <span class="score-lbl">Skor Kesamaan</span>
                    <span class="score-val" style="color:{score_color(score)}">{score:.4f}</span>
                </div>
                <div class="score-track">
                    <div class="score-fill" style="width:{score_pct}%"></div>
                </div>
            </div>
            """, unsafe_allow_html=True)

        with det_col:
            st.markdown(
                f'<div class="kat-badge" style="background:{abg};color:{acc};'
                f'border:1px solid {acc}33">{aicon} {row.get("kategori","")}</div>',
                unsafe_allow_html=True
            )

            nama_display = row.get("nama_paket", row.get("nama_kapal", "-"))
            nama_kapal   = row.get("nama_kapal", "-")
            st.markdown(
                f'<div class="vname">{nama_display}</div>'
                f'<div class="vship">Kapal: <b>{nama_kapal}</b></div>',
                unsafe_allow_html=True
            )

            st.markdown(f"""
            <div class="igrid">
                <div class="iitem">
                    <div class="ilbl">💰 Harga</div>
                    <div class="ival gold">{row.get('harga', '-')}</div>
                </div>
                <div class="iitem">
                    <div class="ilbl">⏱ Durasi</div>
                    <div class="ival sky">{row.get('durasi', '-')}</div>
                </div>
                <div class="iitem">
                    <div class="ilbl">👥 Kapasitas</div>
                    <div class="ival grn">{row.get('kapasitas', '-')}</div>
                </div>
                <div class="iitem">
                    <div class="ilbl">📊 Kategori</div>
                    <div class="ival">{row.get('kategori', '-')}</div>
                </div>
            </div>
            """, unsafe_allow_html=True)

            # Destinasi
            dest = str(row.get("destinasi", "-"))
            st.markdown(
                f'<div class="stag">📍 Destinasi</div>'
                f'<div class="dest-row">'
                f'<div class="dest-dot"></div>'
                f'<div class="dest-txt">{dest}</div>'
                f'</div>',
                unsafe_allow_html=True
            )

            # Fasilitas
            fas_list = parse_chips(row.get("fasilitas", ""))
            st.markdown('<div class="stag">✨ Fasilitas</div>', unsafe_allow_html=True)
            if fas_list:
                chips = "".join(f'<span class="chip-fas">✦ {x}</span>' for x in fas_list)
                st.markdown(f'<div style="margin-bottom:16px">{chips}</div>', unsafe_allow_html=True)
            else:
                st.markdown('<div style="font-size:13px;color:#374151;margin-bottom:16px">—</div>', unsafe_allow_html=True)

            # Layanan
            lay_list = parse_chips(row.get("layanan", ""))
            st.markdown('<div class="stag">🏄 Layanan</div>', unsafe_allow_html=True)
            if lay_list:
                chips2 = "".join(f'<span class="chip-lay">◈ {x}</span>' for x in lay_list)
                st.markdown(f'<div>{chips2}</div>', unsafe_allow_html=True)
            else:
                st.markdown('<div style="font-size:13px;color:#374151">—</div>', unsafe_allow_html=True)

        # Deskripsi + CTA
        desc = str(row.get("deskripsi", "-"))
        st.markdown(
            f'<div style="padding:0 4px 4px">'
            f'<div class="divider"></div>'
            f'<div class="stag">📋 Deskripsi Paket</div>'
            f'<div class="desc-box">{desc}</div>'
            f'</div>',
            unsafe_allow_html=True
        )
        link = str(row.get("link", "#"))
        st.link_button("⚓  Lihat Detail & Booking", link)
        st.markdown("</div></div><div style='height:6px'></div>", unsafe_allow_html=True)


# ════ EMPTY ════
elif results is not None and len(results) == 0:
    st.markdown("""
    <div class="land">
        <div class="land-icon">⚓</div>
        <div class="land-h">Tidak Ada Hasil</div>
        <div class="land-p">
            Tidak ada kapal yang cocok dengan query dan filter ini.<br>
            Coba deskripsi berbeda atau ubah filter kategori.
        </div>
    </div>
    """, unsafe_allow_html=True)


# ════ LANDING ════
else:
    st.markdown("""
    <div class="land">
        <div class="land-icon" style="font-size:64px">🚢</div>
        <div class="land-h">Mulai Petualangan Anda</div>
        <div class="land-p">
            Ketikkan deskripsi wisata di kotak di atas, lalu klik
            <strong style="color:#38BDF8">Cari Rekomendasi</strong>.<br>
            Sistem akan menemukan kapal phinisi terbaik di Labuan Bajo untuk Anda.
        </div>
        <div class="feat-grid">
            <div class="feat-item">
                <div class="feat-icon">🧠</div>
                <div class="feat-lbl">Sentence-BERT</div>
                <div class="feat-sub">Semantic understanding</div>
            </div>
            <div class="feat-item">
                <div class="feat-icon">📐</div>
                <div class="feat-lbl">Cosine Similarity</div>
                <div class="feat-sub">Relevance scoring</div>
            </div>
            <div class="feat-item">
                <div class="feat-icon">🎯</div>
                <div class="feat-lbl">Content-Based</div>
                <div class="feat-sub">Smart filtering</div>
            </div>
            <div class="feat-item">
                <div class="feat-icon">📍</div>
                <div class="feat-lbl">Labuan Bajo Only</div>
                <div class="feat-sub">Verified location</div>
            </div>
        </div>
    </div>
    """, unsafe_allow_html=True)


# ─────────────────────────────────────────────────────────
# FOOTER
# ─────────────────────────────────────────────────────────
st.markdown("""
<div class="footer">
    <div class="foot-title">⚓ Phinisi Recommendation System</div>
    <div class="foot-sub">
        Sentence-BERT · Content-Based Filtering · Labuan Bajo · Komodo · NTT
    </div>
</div>
""", unsafe_allow_html=True)
