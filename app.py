import re
from pathlib import Path
from collections import defaultdict, Counter

import numpy as np
import pandas as pd
import streamlit as st
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from Sastrawi.Stemmer.StemmerFactory import StemmerFactory
stemmer = StemmerFactory().create_stemmer()

st.set_page_config(page_title="KosSearch — IR Kos Bandung", layout="wide")

DATASET_PATH = Path("data/Dataset_ReviewKos_v1.csv")

STOPWORDS = set([
    "yang","dan","di","ke","dari","untuk","pada","dengan","ini","itu","juga","karena","atau","agar","sebagai","adalah",
    "saya","kami","kamu","dia","mereka","nya","lah","pun","jadi","lebih","sudah","belum","tidak","ya","kok","banget",
    "dalam","akan","bisa","dapat","saat","ketika","seperti","karna","gak","nggak","tp","tapi"
])

def normalize_text(text: str) -> str:
    text = str(text).lower()
    text = re.sub(r"[^a-zA-Zà-ÿ\s]", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text

def tokenize_and_stem(text: str):
    text = normalize_text(text)
    toks = [t for t in text.split() if t and t not in STOPWORDS]
    toks_stem = [stemmer.stem(t) for t in toks]
    toks_final = [t for t in toks_stem if t and t not in STOPWORDS]
    return toks_final

def split_sentences(text: str):
    parts = re.split(r'(?<=[.!?])\s+', str(text).strip())
    return [p.strip() for p in parts if p.strip()]

def identity(x):
    return x

@st.cache_resource(show_spinner=False)
def build_resources():
    if not DATASET_PATH.exists():
        raise FileNotFoundError(f"Dataset tidak ditemukan: {DATASET_PATH.resolve()}")

    df = pd.read_csv(DATASET_PATH)
    df["doc_id"] = df["doc_id"].astype(str).str.strip()

    # Validasi anti human-error
    if df.shape[0] != 30:
        raise ValueError(f"Jumlah dokumen harus 30 (D1..D30). Sekarang: {df.shape[0]}")
    if df["doc_id"].nunique() != 30:
        raise ValueError("doc_id harus unik.")
    if "review_text" not in df.columns:
        raise ValueError("Kolom 'review_text' wajib ada.")
    if df["review_text"].isna().any() or (df["review_text"].astype(str).str.strip() == "").any():
        raise ValueError("review_text tidak boleh kosong/NaN.")

    df["tokens"] = df["review_text"].astype(str).apply(tokenize_and_stem)

    # Inverted index
    inv = defaultdict(list)
    for did, toks in zip(df["doc_id"], df["tokens"]):
        c = Counter(toks)
        for term, tf in c.items():
            inv[term].append((did, int(tf)))

    # TF-IDF (VSM)
    vectorizer = TfidfVectorizer(
        tokenizer=identity,
        preprocessor=identity,
        token_pattern=None,
        lowercase=False
    )
    X = vectorizer.fit_transform(df["tokens"])
    terms = np.array(vectorizer.get_feature_names_out())
    term_to_idx = {t: i for i, t in enumerate(terms)}

    # Feature selection view (Top-IDF)
    idf_df = pd.DataFrame({"term": terms, "idf": vectorizer.idf_}).sort_values("idf", ascending=False).reset_index(drop=True)
    return df, inv, vectorizer, X, term_to_idx, idf_df

def sentence_score(sentence: str, doc_vec, term_to_idx: dict):
    toks = tokenize_and_stem(sentence)
    idxs = [term_to_idx[t] for t in toks if t in term_to_idx]
    if not idxs:
        return 0.0
    return float(np.sum([doc_vec[0, j] for j in idxs]))

def summarize(text: str, doc_vec, term_to_idx: dict, n_sent: int = 2):
    sents = split_sentences(text)
    if len(sents) <= n_sent:
        return " ".join(sents)
    scored = [(sentence_score(s, doc_vec, term_to_idx), i, s) for i, s in enumerate(sents)]
    scored.sort(key=lambda x: x[0], reverse=True)
    best = sorted(scored[:n_sent], key=lambda x: x[1])
    return " ".join([b[2] for b in best])

def search(query: str, df: pd.DataFrame, vectorizer: TfidfVectorizer, X, term_to_idx: dict, top_k: int, n_sent: int):
    q_tokens = tokenize_and_stem(query)
    q_vec = vectorizer.transform([q_tokens])
    sims = cosine_similarity(q_vec, X).flatten()

    res = df[["doc_id", "nama_kos", "lokasi_kecamatan", "review_text"]].copy()
    res["score"] = sims
    res = res.sort_values("score", ascending=False).reset_index(drop=True)
    res.insert(0, "rank", np.arange(1, len(res) + 1))

    top = res.head(top_k).copy()
    summaries = []
    for did in top["doc_id"].tolist():
        idx = df.index[df["doc_id"] == did][0]
        summaries.append(summarize(df.loc[idx, "review_text"], X[idx], term_to_idx, n_sent=n_sent))
    top["summary"] = summaries
    return q_tokens, top, res

# --- CSS (Google-like) ---
st.markdown("""
<style>
.kossearch-center { max-width: 820px; margin: 10vh auto 0 auto; text-align: center; }
.kossearch-logo { font-size: 46px; font-weight: 800; letter-spacing: -1px; }
.kossearch-subtitle { margin-top: 6px; font-size: 14px; opacity: 0.75; }
.kossearch-searchbox { margin: 28px auto 12px auto; max-width: 720px; }
.result-card { border: 1px solid rgba(120,120,120,0.25); border-radius: 14px; padding: 14px 16px; margin: 10px 0; }
.result-title { font-size: 16px; font-weight: 700; }
.result-meta { font-size: 12px; opacity: 0.7; margin-top: 2px; }
.result-snippet { margin-top: 10px; font-size: 14px; line-height: 1.5; }
.score-pill { display: inline-block; padding: 2px 10px; border-radius: 999px; border: 1px solid rgba(120,120,120,0.25); font-size: 12px; margin-left: 8px; }
</style>
""", unsafe_allow_html=True)

# Load resources
with st.spinner("Menyiapkan indeks & model..."):
    df, inv, vectorizer, X, term_to_idx, idf_df = build_resources()

# Sidebar settings
with st.sidebar:
    st.header("Pengaturan")
    top_k = st.slider("Top-K hasil", 1, 30, 5, 1)
    n_sent = st.slider("Jumlah kalimat ringkasan", 1, 5, 2, 1)
    st.divider()
    st.subheader("Debug / Audit (opsional)")
    term_check = st.text_input("Cek inverted index (term)", value="wifi")
    if term_check.strip():
        t = term_check.strip().lower()
        postings = inv.get(t, [])
        st.caption(f"df('{t}') = {len(postings)}")
        if postings:
            st.dataframe(pd.DataFrame(postings, columns=["doc_id", "tf"]).sort_values(["tf","doc_id"], ascending=[False, True]), use_container_width=True)
        else:
            st.info("Term tidak ditemukan.")
    st.divider()
    st.subheader("Feature Selection")
    top_n = st.number_input("Tampilkan Top-N term (IDF tertinggi)", 10, min(500, len(idf_df)), min(200, len(idf_df)), 10)
    st.dataframe(idf_df.head(int(top_n)), use_container_width=True)

# Mode state
if "mode" not in st.session_state:
    st.session_state.mode = "home"

if st.session_state.mode == "home":
    st.markdown('<div class="kossearch-center">', unsafe_allow_html=True)
    st.markdown('<div class="kossearch-logo">KosSearch</div>', unsafe_allow_html=True)
    st.markdown('<div class="kossearch-subtitle">Search engine review kos Bandung (TF‑IDF + cosine) • stemming Sastrawi</div>', unsafe_allow_html=True)

    st.markdown('<div class="kossearch-searchbox">', unsafe_allow_html=True)
    query = st.text_input(" ", placeholder="Ketik query… contoh: murah dekat kampus", label_visibility="collapsed")
    colA, colB, colC = st.columns([1, 1, 1])
    with colB:
        go = st.button("Search", use_container_width=True, type="primary")
    st.markdown("</div>", unsafe_allow_html=True)
    st.markdown("</div>", unsafe_allow_html=True)

    if go and query.strip():
        st.session_state.query = query.strip()
        st.session_state.mode = "results"
        st.rerun()
    elif go and not query.strip():
        st.warning("Query tidak boleh kosong.")
else:
    query = st.session_state.get("query", "")
    top_bar = st.columns([6, 1])
    with top_bar[0]:
        new_q = st.text_input(" ", value=query, label_visibility="collapsed")
    with top_bar[1]:
        if st.button("Search", type="primary", use_container_width=True):
            st.session_state.query = new_q.strip()
            st.rerun()

    st.caption("Tip: gunakan kata yang sering muncul di review (murah, dekat, kampus, wifi, bersih, aman, fasilitas).")

    if not st.session_state.query.strip():
        st.info("Masukkan query untuk mulai mencari.")
    else:
        q_tokens, top, full = search(st.session_state.query.strip(), df, vectorizer, X, term_to_idx, top_k=top_k, n_sent=n_sent)
        st.markdown(f"**Query tokens (setelah preprocessing + stemming):** `{', '.join(q_tokens) if q_tokens else '(kosong)'}`")

        for _, r in top.iterrows():
            title = r.get("nama_kos", "")
            if pd.isna(title) or str(title).strip() == "":
                title = r["doc_id"]
            meta = f"{r['doc_id']} • {r.get('lokasi_kecamatan','')}"
            score = float(r["score"])
            snippet = str(r.get("summary","")).strip() or (str(r.get("review_text",""))[:200] + "…")

            st.markdown(
                f"""
                <div class="result-card">
                  <div class="result-title">{title}<span class="score-pill">cosine: {score:.6f}</span></div>
                  <div class="result-meta">{meta}</div>
                  <div class="result-snippet">{snippet}</div>
                </div>
                """,
                unsafe_allow_html=True
            )

        col1, col2, col3 = st.columns([1, 1, 2])
        with col1:
            if st.button("⬅ Kembali", use_container_width=True):
                st.session_state.mode = "home"
                st.rerun()
        with col2:
            with st.expander("Lihat full ranking (semua dokumen)"):
                st.dataframe(full[["rank","doc_id","nama_kos","lokasi_kecamatan","score"]], use_container_width=True)
