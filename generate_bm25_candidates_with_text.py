
"""
generate_bm25_candidates_with_text.py

Generate BM25 top-K candidate files for MS MARCO dev/small, compatible with
run_stage2_reranking_timed.py.

Outputs:
  bm25_top1000_fast.csv
  bm25_top1000_with_text.csv

Expected columns:
  docid, docno, rank, score, selected_postings, candidate_docs, qid, query
  + text in with_text

Usage:
  python generate_bm25_candidates_with_text.py ^
    --index ./pt_index ^
    --dataset msmarco-passage/dev/small ^
    --top-k 1000 ^
    --out-prefix bm25_top1000

Then rerank:
  python run_stage2_reranking_timed.py ^
    --fast bm25_top1000_fast.csv ^
    --with-text bm25_top1000_with_text.csv ^
    --dataset msmarco-passage/dev/small ^
    --use-reranker ^
    --rerank-depth 100 ^
    --out results_bm25_rerank_depth100_timed
"""

from __future__ import annotations

import argparse
import csv
import math
import re
import time
from collections import defaultdict
from pathlib import Path
from typing import Dict, List

import pandas as pd


STOPWORDS = {
    "a","an","and","are","as","at","be","by","for","from","has","he",
    "in","is","it","its","of","on","that","the","to","was","were",
    "will","with","what","who","when","where","why","how","s","u"
}


def tokenize(text: str) -> List[str]:
    toks = re.findall(r"[A-Za-z0-9]+", text.lower())
    return [t for t in toks if t not in STOPWORDS]


class ManualBM25Retriever:
    def __init__(self, index_path: str, dataset_name: str, k1: float = 1.2, b: float = 0.75):
        import ir_datasets
        import pyterrier as pt

        try:
            pt.java.init()
        except Exception:
            try:
                pt.init()
            except Exception:
                pass

        from nltk.stem import PorterStemmer as NltkPorterStemmer
        self.stemmer = NltkPorterStemmer()
        self._stem = lambda x: self.stemmer.stem(x)

        self.pt = pt
        self.index_path = str(index_path)
        self.index = pt.IndexFactory.of(self.index_path)

        self.lexicon = self.index.getLexicon()
        self.posting_index = self.index.getInvertedIndex()
        self.doc_index = self.index.getDocumentIndex()
        self.stats = self.index.getCollectionStatistics()

        try:
            self.meta = self.index.getMetaIndex()
        except Exception:
            self.meta = None

        IterablePosting = pt.java.autoclass("org.terrier.structures.postings.IterablePosting")
        self.EOL = IterablePosting.EOL

        self.N = int(self.stats.getNumberOfDocuments())
        try:
            self.avgdl = float(self.stats.getAverageDocumentLength())
        except Exception:
            self.avgdl = float(self.stats.getNumberOfTokens()) / max(1, self.N)

        self.k1 = k1
        self.b = b

        self.dataset = ir_datasets.load(dataset_name)
        self.docs_store = self.dataset.docs_store()

    def normalize_query(self, query: str) -> List[str]:
        return [self._stem(tok) for tok in tokenize(query)]

    def bm25_score(self, tf: int, df: int, dl: int) -> float:
        idf = math.log(1.0 + (self.N - df + 0.5) / (df + 0.5))
        denom = tf + self.k1 * (1.0 - self.b + self.b * dl / self.avgdl)
        return idf * ((tf * (self.k1 + 1.0)) / denom)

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
        touched_postings = 0

        start = time.perf_counter()

        for term in terms:
            entry = self.lexicon.getLexiconEntry(term)
            if entry is None:
                continue

            df = int(entry.getDocumentFrequency())
            postings = self.posting_index.getPostings(entry)

            while postings.next() != self.EOL:
                docid = int(postings.getId())
                tf = int(postings.getFrequency())
                dl = int(self.doc_index.getDocumentLength(docid))
                scores[docid] += self.bm25_score(tf, df, dl)
                touched_postings += 1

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
                "selected_postings": touched_postings,   # for BM25 this means touched postings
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

    # Use qrel-bearing query ids so evaluation has labels.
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
    parser.add_argument("--index", default="./pt_index", help="Terrier index folder or data.properties path.")
    parser.add_argument("--dataset", default="msmarco-passage/dev/small")
    parser.add_argument("--top-k", type=int, default=1000)
    parser.add_argument("--max-queries", type=int, default=None)
    parser.add_argument("--out-prefix", default="bm25_top1000")
    args = parser.parse_args()

    print("Loading topics...", flush=True)
    topics = load_topics(args.dataset, args.max_queries)
    print(f"Topics: {len(topics)}", flush=True)

    print("Loading index and retriever...", flush=True)
    retriever = ManualBM25Retriever(args.index, args.dataset)
    print(retriever.stats.toString(), flush=True)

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
