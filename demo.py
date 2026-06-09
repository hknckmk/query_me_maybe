"""
MS MARCO Retrieval Demo
========================
Streamlit UI for BM25 / Champion List retrieval + Neural Reranker.

Run with:
    streamlit run demo_app.py

Edit the CONFIG block below to point at your files/modules.
"""

import time
import importlib
import streamlit as st

# ─────────────────────────────────────────────
# CONFIG — edit these to match your environment
# ─────────────────────────────────────────────
CHAMPION_PKL    = "./runs/impact_champions_m10000.pkl"
TERRIER_INDEX   = "./indices/msmarco_passage/data.properties"
RERANKER_MODULE = "reranker"   # your partner's Python module name
RERANKER_FN     = "rerank"     # function: rerank(query, candidates) -> list[dict]
DEFAULT_TOP_K   = 10
# ─────────────────────────────────────────────

st.set_page_config(
    page_title="IR Demo — MS MARCO",
    page_icon="🔍",
    layout="wide",
)

# ── Styling ──────────────────────────────────────────────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=IBM+Plex+Mono:wght@400;600&family=IBM+Plex+Sans:wght@300;400;600&display=swap');

html, body, [class*="css"] { font-family: 'IBM Plex Sans', sans-serif; }
h1, h2, h3 { font-family: 'IBM Plex Mono', monospace; }

.result-card {
    background: #0f1117;
    border: 1px solid #2a2d3a;
    border-left: 3px solid #4f8ef7;
    border-radius: 6px;
    padding: 14px 18px;
    margin-bottom: 10px;
}
.result-card.reranked { border-left-color: #f7a84f; }
.rank-badge {
    font-family: 'IBM Plex Mono', monospace;
    font-size: 11px;
    color: #8892a4;
    margin-bottom: 4px;
}
.passage-text { font-size: 14px; line-height: 1.6; color: #dde1ea; }
.score-chip {
    display:inline-block;
    background:#1c2030;
    border:1px solid #3a3f52;
    border-radius:4px;
    padding:1px 8px;
    font-family:'IBM Plex Mono', monospace;
    font-size:11px;
    color:#8be0c4;
    margin-left:8px;
}
.metrics-box {
    background:#0a0c12;
    border:1px solid #2a2d3a;
    border-radius:6px;
    padding:12px 16px;
    font-family:'IBM Plex Mono', monospace;
    font-size:12px;
    color:#8892a4;
    line-height:1.8;
}
.pipeline-tag {
    display:inline-block;
    background:#1e2540;
    color:#4f8ef7;
    border-radius:4px;
    padding:2px 10px;
    font-size:11px;
    font-family:'IBM Plex Mono', monospace;
    margin-bottom:12px;
}
</style>
""", unsafe_allow_html=True)

# ── Resource loading (cached) ─────────────────────────────────────────────────

@st.cache_resource(show_spinner="Loading champion list…")
def load_champion_list(path: str):
    import pickle
    with open(path, "rb") as f:
        return pickle.load(f)

@st.cache_resource(show_spinner="Loading MS MARCO passage text lookup…")
def load_passage_lookup() -> dict:
    """Loads MS MARCO passages via ir_datasets (cached after first run)."""
    import ir_datasets
    dataset = ir_datasets.load("msmarco-passage")
    return {str(doc.doc_id): doc.text for doc in dataset.docs_iter()}

@st.cache_resource(show_spinner="Initialising PyTerrier BM25…")
def load_bm25(index_path: str):
    import pyterrier as pt
    pt.java.init()
    retriever = pt.terrier.Retriever(
        index_path,
        wmodel="BM25",
        num_results=1000,
        controls={
            "terrierql":      "off",
            "parsecontrols":  "off",
            "parseql":        "off",
            "matchopql":      "on",
        },
    )
    return retriever

@st.cache_resource(show_spinner="Loading neural reranker…")
def load_reranker():
    mod = importlib.import_module(RERANKER_MODULE)
    return getattr(mod, RERANKER_FN)

# ── Preprocessing ─────────────────────────────────────────────────────────────

@st.cache_data(show_spinner=False)
def preprocess_query(query: str) -> list[str]:
    """Lowercase → tokenise → stopword removal → Porter stemming (Terrier)."""
    import re
    try:
        from jnius import autoclass
        PorterStemmer = autoclass("org.terrier.terms.PorterStemmer")
        stemmer = PorterStemmer()
        stem = lambda w: stemmer.stem(w)
    except Exception:
        # Fallback: nltk PorterStemmer if Terrier not available
        try:
            from nltk.stem import PorterStemmer as NltkPorter
            _ps = NltkPorter()
            stem = _ps.stem
        except Exception:
            stem = lambda w: w

    STOPWORDS = {
        "a","an","the","and","or","but","in","on","at","to","for","of","with",
        "is","it","its","this","that","are","was","were","be","been","being",
        "have","has","had","do","does","did","will","would","could","should",
        "not","no","from","by","as","up","if","about","into","than","then",
        "so","also","just","can","may","more","some","any","all","each","what",
        "which","who","how","when","where","i","you","we","they","he","she",
    }

    tokens = re.findall(r"[a-z0-9]+", query.lower())
    tokens = [t for t in tokens if t not in STOPWORDS and len(t) > 1]
    tokens = [stem(t) for t in tokens]
    return tokens

# ── Retrieval ─────────────────────────────────────────────────────────────────

def bm25_safe_query(raw_query: str) -> str:
    import re
    import pyterrier as pt
    toks = re.findall(r"[A-Za-z0-9]+", raw_query.lower())
    return " ".join(pt.terrier.Retriever.matchop(tok) for tok in toks)

def bm25_search(raw_query: str, top_k: int, index_path: str = TERRIER_INDEX) -> tuple[list[dict], dict]:
    retriever = load_bm25(index_path)
    safe_query = bm25_safe_query(raw_query)

    t0 = time.perf_counter()
    res = retriever.search(safe_query)
    elapsed = time.perf_counter() - t0

    results = []
    for _, row in res.head(top_k).iterrows():
        results.append({
            "rank": int(row.get("rank", len(results) + 1)),
            "docno": str(row["docno"]),
            "score": float(row["score"]),
        })

    meta = {
        "retrieval_time_ms": round(elapsed * 1000, 1),
        "candidates_returned": len(res),
        "method": "BM25",
    }
    return results, meta

def champion_search(raw_query: str, top_k: int, champ_path: str = CHAMPION_PKL) -> tuple[list[dict], dict]:
    import heapq
    champ_list = load_champion_list(champ_path)
    tokens = preprocess_query(raw_query)

    t0 = time.perf_counter()
    scores: dict = {}
    postings_touched = 0

    for term in tokens:
        item = champ_list.get(term)
        if item is None:
            continue
        postings = item["postings"]   # list of (docid, tf, impact)
        postings_touched += len(postings)
        for docid, _tf, impact in postings:
            scores[docid] = scores.get(docid, 0.0) + impact

    top = heapq.nlargest(top_k, scores.items(), key=lambda x: x[1])
    elapsed = time.perf_counter() - t0

    results = [
        {"rank": i + 1, "docno": str(docid), "score": float(score)}
        for i, (docid, score) in enumerate(top)
    ]
    meta = {
        "retrieval_time_ms": round(elapsed * 1000, 1),
        "candidates_returned": len(scores),
        "postings_touched": postings_touched,
        "query_terms": tokens,
        "method": "Impact Champion List",
    }
    return results, meta

def lookup_texts(results: list[dict]) -> list[dict]:
    passages = load_passage_lookup()
    for r in results:
        r["text"] = passages.get(str(r["docno"]), "⚠️ passage text not found")
    return results

def do_rerank(raw_query: str, candidates: list[dict]) -> tuple[list[dict], float]:
    rerank_fn = load_reranker()
    t0 = time.perf_counter()
    reranked = rerank_fn(raw_query, candidates)
    elapsed = time.perf_counter() - t0
    for i, r in enumerate(reranked):
        r["rank"] = i + 1
    return reranked, round(elapsed * 1000, 1)

# ── UI ────────────────────────────────────────────────────────────────────────

st.title("🔍  MS MARCO Retrieval Demo")
st.caption("BM25 · Champion List · Neural Reranking — dev/small")

# Sidebar controls
with st.sidebar:
    st.header("Pipeline")
    mode = st.selectbox(
        "Retrieval mode",
        ["BM25 baseline",
         "Champion list",
         "BM25 + Reranker",
         "Champion list + Reranker"],
    )
    top_k = st.slider("Top-K results", min_value=5, max_value=100, value=DEFAULT_TOP_K, step=5)
    
    reranker_model = st.selectbox(
        "Reranker model",
        [
            "cross-encoder/ms-marco-MiniLM-L6-v2",
            "cross-encoder/ms-marco-MiniLM-L12-v2",
            "cross-encoder/ms-marco-electra-base",
        ],
    )
    st.session_state["reranker_model"] = reranker_model

    st.divider()
    st.header("Files")
    champ_path = st.text_input("Champion list (.pkl)", value=CHAMPION_PKL)
    index_path  = st.text_input("Terrier index path", value=TERRIER_INDEX)
    st.caption("Edit paths here or in the CONFIG block at the top of demo_app.py")

    # Persist live path overrides in session state so retrieval functions use them
    st.session_state["champ_path"]  = champ_path
    st.session_state["index_path"]  = index_path

    st.divider()
    with st.expander("About"):
        st.markdown("""
**Pipeline stages**
1. Query preprocessing (lower → tokenise → stopwords → Porter stem)
2. Stage 1 retrieval: BM25 or champion-list impact scoring
3. Passage text lookup from ir_datasets
4. (Optional) Stage 2: neural cross-encoder reranking

**Note:** This UI only runs the retrieval logic, not the full batch loops.
        """)

# Main query input
with st.form("search_form"):
    query = st.text_input(
        "Enter query",
        placeholder="e.g. what causes thunder",
        label_visibility="collapsed",
    )
    run_btn = st.form_submit_button(
        "Search",
        type="primary",
        use_container_width=True,
    )

if run_btn and query.strip():
    use_champ   = "Champion" in mode
    use_reranker = "Reranker" in mode

    with st.spinner("Running pipeline…"):
        # Resolve live paths from sidebar inputs
        active_champ_path = st.session_state.get("champ_path", CHAMPION_PKL)
        active_index_path = st.session_state.get("index_path", TERRIER_INDEX)

        # Stage 1 retrieval
        try:
            if use_champ:
                results, meta = champion_search(query, top_k, active_champ_path)
            else:
                results, meta = bm25_search(query, top_k, active_index_path)
        except Exception as e:
            st.error(f"Stage 1 retrieval failed: {e}")
            st.stop()

        # Text lookup
        try:
            results = lookup_texts(results)
        except Exception as e:
            st.warning(f"Could not load passage texts: {e}")
            for r in results:
                r.setdefault("text", "")

        # Stage 2 reranking
        rerank_time_ms = None
        if use_reranker:
            try:
                results, rerank_time_ms = do_rerank(query, results)
            except Exception as e:
                st.warning(f"Reranker unavailable: {e}. Showing Stage 1 results.")

    # ── Results layout ──────────────────────────────────────────
    col_results, col_metrics = st.columns([3, 1])

    with col_results:
        tag_label = mode
        st.markdown(f'<div class="pipeline-tag">{tag_label}</div>', unsafe_allow_html=True)

        for r in results:
            card_class = "result-card reranked" if use_reranker and rerank_time_ms else "result-card"
            score_str = f"{r['score']:.4f}"
            text_preview = r.get("text", "")
            st.markdown(f"""
<div class="{card_class}">
  <div class="rank-badge">
    #{r['rank']} &nbsp;·&nbsp; docno: {r['docno']}
    <span class="score-chip">{score_str}</span>
  </div>
  <div class="passage-text">{text_preview}</div>
</div>
""", unsafe_allow_html=True)

    with col_metrics:
        st.markdown("### Metrics")

        lines = [
            f"<b>Method:</b> {meta['method']}",
            f"<b>Stage 1 time:</b> {meta['retrieval_time_ms']} ms",
            f"<b>Candidates:</b> {meta['candidates_returned']}",
            f"<b>Shown (K):</b> {top_k}",
        ]
        if "postings_touched" in meta:
            lines.append(f"<b>Postings hit:</b> {meta['postings_touched']}")
        if "query_terms" in meta:
            terms = ", ".join(meta["query_terms"])
            lines.append(f"<b>Terms after pre-proc:</b><br>{terms}")
        if rerank_time_ms:
            lines.append(f"<b>Reranker time:</b> {rerank_time_ms} ms")
            total = meta['retrieval_time_ms'] + rerank_time_ms
            lines.append(f"<b>Total time:</b> {total:.1f} ms")

        st.markdown(
            '<div class="metrics-box">' + "<br>".join(lines) + "</div>",
            unsafe_allow_html=True,
        )

        # Preprocessed tokens (champion mode already in metrics, surface for BM25 too)
        if "query_terms" not in meta:
            tokens = preprocess_query(query)
            st.markdown(
                '<div class="metrics-box" style="margin-top:8px">'
                f"<b>Processed terms:</b><br>{'&nbsp;·&nbsp;'.join(tokens)}"
                "</div>",
                unsafe_allow_html=True,
            )

elif run_btn and not query.strip():
    st.warning("Please enter a query.")