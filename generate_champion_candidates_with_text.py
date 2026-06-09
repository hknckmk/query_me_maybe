
"""
generate_champion_candidates_with_text.py

Generate query-level Champion List retrieval outputs from a precomputed
impact champion pickle.

Input:
  runs/impact_champions_m1000.pkl

Outputs:
  <out-prefix>_fast.csv
  <out-prefix>_with_text.csv

The output format is compatible with run_stage2_reranking_timed.py.

Example:
  python generate_champion_candidates_with_text.py ^
    --champions ./runs/impact_champions_m1000.pkl ^
    --index ./indices/msmarco_passage/data.properties ^
    --dataset msmarco-passage/dev/small ^
    --top-k 1000 ^
    --out-prefix precomputed_impact_champions_top1000_m1000

Then rerank:
  python run_stage2_reranking_timed.py ^
    --fast precomputed_impact_champions_top1000_m1000_fast.csv ^
    --with-text precomputed_impact_champions_top1000_m1000_with_text.csv ^
    --dataset msmarco-passage/dev/small ^
    --use-reranker ^
    --rerank-depth 100 ^
    --reranker-model cross-encoder/ms-marco-MiniLM-L6-v2 ^
    --out results_champion_m1000_minilm_l6_depth100
"""

from __future__ import annotations

import argparse
import csv
import pickle
import re
import time
from collections import defaultdict
from pathlib import Path
from typing import Dict, List


STOPWORDS = {
    "a","an","and","are","as","at","be","by","for","from","has","he",
    "in","is","it","its","of","on","that","the","to","was","were",
    "will","with","what","who","when","where","why","how","s","u"
}


def tokenize(text: str) -> List[str]:
    toks = re.findall(r"[A-Za-z0-9]+", text.lower())
    return [t for t in toks if t not in STOPWORDS]


class ChampionRetriever:
    def __init__(self, champions_path: str, index_path: str, dataset_name: str):
        import ir_datasets
        import pyterrier as pt

        try:
            pt.java.init()
        except Exception:
            try:
                pt.init()
            except Exception:
                pass

        self.pt = pt

        # Use NLTK stemmer by default to avoid Terrier PorterStemmer class issues
        # in some Colab / PyTerrier installations.
        try:
            from nltk.stem import PorterStemmer as NltkPorterStemmer
            self.stemmer = NltkPorterStemmer()
            self._stem = lambda x: self.stemmer.stem(x)
        except Exception:
            self._stem = lambda x: x

        with open(champions_path, "rb") as f:
            self.champions = pickle.load(f)

        self.index = pt.IndexFactory.of(index_path)
        try:
            self.meta = self.index.getMetaIndex()
        except Exception:
            self.meta = None

        self.dataset = ir_datasets.load(dataset_name)
        self.docs_store = self.dataset.docs_store()

    def normalize_query(self, query: str) -> List[str]:
        return [self._stem(tok) for tok in tokenize(query)]

    def docid_to_docno(self, docid: int) -> str:
        if self.meta is not None:
            try:
                return str(self.meta.getItem("docno", int(docid)))
            except Exception:
                pass
        return str(docid)

    def get_text(self, docno: str) -> str:
        try:
            doc = self.docs_store.get(str(docno))
            return getattr(doc, "text", None) or getattr(doc, "body", None) or str(doc)
        except Exception:
            return ""

    def retrieve(self, qid: str, query: str, top_k: int) -> List[Dict]:
        terms = self.normalize_query(query)

        scores = defaultdict(float)
        selected_postings = 0

        start = time.perf_counter()

        for term in terms:
            item = self.champions.get(term)
            if item is None:
                continue

            postings = item.get("postings", [])
            selected_postings += len(postings)

            # Expected tuple format from build_impact_champs.py:
            # (docid, tf, impact)
            for docid, tf, impact in postings:
                scores[int(docid)] += float(impact)

        latency_ms = (time.perf_counter() - start) * 1000.0
        ranked = sorted(scores.items(), key=lambda x: x[1], reverse=True)[:top_k]

        rows = []
        for rank, (docid, score) in enumerate(ranked):
            docno = self.docid_to_docno(docid)
            rows.append({
                "docid": docid,
                "docno": docno,
                "rank": rank,
                "score": float(score),
                "selected_postings": selected_postings,
                "candidate_docs": len(scores),
                "qid": str(qid),
                "query": query,
                "text": self.get_text(docno),
                "stage1_latency_ms": latency_ms,
            })

        return rows


def load_topics(dataset_name: str, max_queries: int | None):
    import ir_datasets

    ds = ir_datasets.load(dataset_name)

    # Keep only query ids with positive qrels so evaluation works.
    qrel_qids = set()
    for qr in ds.qrels_iter():
        if int(qr.relevance) > 0:
            qrel_qids.add(str(qr.query_id))

    topics = []
    for q in ds.queries_iter():
        qid = str(q.query_id)
        if qid not in qrel_qids:
            continue
        text = getattr(q, "text", None) or getattr(q, "title", None) or str(q)
        topics.append((qid, text))
        if max_queries is not None and len(topics) >= max_queries:
            break

    return topics


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--champions", default="./runs/impact_champions_m1000.pkl")
    parser.add_argument("--index", default="./indices/msmarco_passage/data.properties")
    parser.add_argument("--dataset", default="msmarco-passage/dev/small")
    parser.add_argument("--top-k", type=int, default=1000)
    parser.add_argument("--max-queries", type=int, default=None)
    parser.add_argument("--out-prefix", default="precomputed_impact_champions_top1000_m1000")
    args = parser.parse_args()

    print("Loading topics...", flush=True)
    topics = load_topics(args.dataset, args.max_queries)
    print(f"Topics: {len(topics)}", flush=True)

    print("Loading champion retriever...", flush=True)
    retriever = ChampionRetriever(args.champions, args.index, args.dataset)

    fast_path = Path(f"{args.out_prefix}_fast.csv")
    text_path = Path(f"{args.out_prefix}_with_text.csv")

    fast_fields = ["docid", "docno", "rank", "score", "selected_postings", "candidate_docs", "qid", "query"]
    text_fields = fast_fields + ["text", "stage1_latency_ms"]

    total_rows = 0
    total_start = time.perf_counter()

    with fast_path.open("w", encoding="utf-8", newline="") as f_fast, \
         text_path.open("w", encoding="utf-8", newline="") as f_text:

        fast_writer = csv.DictWriter(f_fast, fieldnames=fast_fields)
        text_writer = csv.DictWriter(f_text, fieldnames=text_fields)
        fast_writer.writeheader()
        text_writer.writeheader()

        for i, (qid, query) in enumerate(topics, start=1):
            if i == 1 or i % 10 == 0:
                print(f"Retrieving query {i}/{len(topics)}: {qid}", flush=True)

            rows = retriever.retrieve(qid, query, args.top_k)
            total_rows += len(rows)

            for row in rows:
                fast_writer.writerow({k: row[k] for k in fast_fields})
                text_writer.writerow({k: row[k] for k in text_fields})

    seconds = time.perf_counter() - total_start
    print("\nDONE.", flush=True)
    print(f"Rows written: {total_rows}", flush=True)
    print(f"Fast CSV: {fast_path}", flush=True)
    print(f"With-text CSV: {text_path}", flush=True)
    print(f"Total seconds: {seconds:.2f}", flush=True)
    print(f"Avg seconds/query: {seconds / max(1, len(topics)):.4f}", flush=True)


if __name__ == "__main__":
    main()
