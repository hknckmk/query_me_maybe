
"""
run_stage2_reranking_timed.py

Final-stage script for the Query Me Maybe project.

Stage 1 input:
  Precomputed impact champion retrieval CSV:
    docid, docno, rank, score, selected_postings, candidate_docs, qid, query

Stage 2:
  Optional CrossEncoder neural re-ranking using with_text CSV:
    same columns + text

Outputs:
  - summary.csv
  - summary_table.md
  - timing.json
  - per_query_impact_champion.csv
  - per_query_cross_encoder.csv if reranking is used
  - TREC run files

Example:
  python run_stage2_reranking_timed.py --fast precomputed_impact_champions_top1000_m10000_fast.csv --with-text precomputed_impact_champions_top1000_m10000_with_text.csv --dataset msmarco-passage/dev/small --use-reranker --rerank-depth 20 --max-queries 100 --out results_stage2_rerank_100_depth20
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import statistics
import time
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Optional

import pandas as pd


TEXT_COL_CANDIDATES = ["text", "doc_text", "passage", "body", "contents", "content"]


def load_qrels(dataset_name: str) -> Dict[str, Dict[str, int]]:
    import ir_datasets
    ds = ir_datasets.load(dataset_name)
    qrels = defaultdict(dict)
    for qr in ds.qrels_iter():
        rel = int(qr.relevance)
        if rel > 0:
            qrels[str(qr.query_id)][str(qr.doc_id)] = rel
    return qrels


def average_precision(ranked_docnos: List[str], rels: Dict[str, int]) -> float:
    if not rels:
        return 0.0
    hits = 0
    total = 0.0
    for i, docno in enumerate(ranked_docnos, start=1):
        if docno in rels:
            hits += 1
            total += hits / i
    return total / len(rels)


def dcg_at_k(ranked_docnos: List[str], rels: Dict[str, int], k: int) -> float:
    total = 0.0
    for i, docno in enumerate(ranked_docnos[:k], start=1):
        gain = rels.get(docno, 0)
        if gain > 0:
            total += (2**gain - 1) / math.log2(i + 1)
    return total


def ndcg_at_k(ranked_docnos: List[str], rels: Dict[str, int], k: int) -> float:
    if not rels:
        return 0.0
    dcg = dcg_at_k(ranked_docnos, rels, k)
    ideal_gains = sorted(rels.values(), reverse=True)[:k]
    idcg = sum((2**g - 1) / math.log2(i + 1) for i, g in enumerate(ideal_gains, start=1))
    return dcg / idcg if idcg > 0 else 0.0


def recall_at_k(ranked_docnos: List[str], rels: Dict[str, int], k: int) -> float:
    if not rels:
        return 0.0
    return sum(1 for d in ranked_docnos[:k] if d in rels) / len(rels)


def reciprocal_rank(ranked_docnos: List[str], rels: Dict[str, int]) -> float:
    for i, docno in enumerate(ranked_docnos, start=1):
        if docno in rels:
            return 1.0 / i
    return 0.0


def evaluate_group(qid: str, group: pd.DataFrame, qrels: Dict[str, Dict[str, int]]) -> Dict[str, float]:
    g = group.sort_values("rank")
    ranked = [str(x) for x in g["docno"].tolist()]
    rels = qrels.get(str(qid), {})
    return {
        "AP": average_precision(ranked, rels),
        "nDCG@10": ndcg_at_k(ranked, rels, 10),
        "Recall@100": recall_at_k(ranked, rels, 100),
        "MRR": reciprocal_rank(ranked, rels),
    }


def mean(xs):
    xs = list(xs)
    return sum(xs) / len(xs) if xs else 0.0


def find_text_column(df: pd.DataFrame) -> Optional[str]:
    lower_to_original = {c.lower(): c for c in df.columns}
    for c in TEXT_COL_CANDIDATES:
        if c in lower_to_original:
            return lower_to_original[c]
    return None


def write_trec_run(df: pd.DataFrame, path: Path, run_name: str):
    with path.open("w", encoding="utf-8") as f:
        for _, row in df.sort_values(["qid", "rank"]).iterrows():
            qid = str(row["qid"])
            docno = str(row["docno"])
            rank = int(row["rank"]) + 1
            score = float(row["score"])
            f.write(f"{qid} Q0 {docno} {rank} {score:.6f} {run_name}\n")


def summarize_per_query(per_query: pd.DataFrame, name: str, df: pd.DataFrame, timing: Optional[Dict[str, float]] = None) -> Dict[str, float]:
    selected_postings = []
    candidate_docs = []

    for _, g in df.groupby("qid"):
        if "selected_postings" in g.columns:
            selected_postings.append(float(g["selected_postings"].iloc[0]))
        if "candidate_docs" in g.columns:
            candidate_docs.append(float(g["candidate_docs"].iloc[0]))

    row = {
        "configuration": name,
        "queries": int(per_query.shape[0]),
        "MAP": mean(per_query["AP"]),
        "nDCG@10": mean(per_query["nDCG@10"]),
        "Recall@100": mean(per_query["Recall@100"]),
        "MRR": mean(per_query["MRR"]),
        "avg_selected_postings": mean(selected_postings),
        "avg_candidate_docs": mean(candidate_docs),
        "rerank_total_seconds": "",
        "avg_rerank_ms_per_query": "",
        "avg_rerank_ms_per_pair": "",
        "reranked_pairs": "",
    }

    if timing is not None:
        row.update({
            "rerank_total_seconds": timing.get("rerank_total_seconds", 0.0),
            "avg_rerank_ms_per_query": timing.get("avg_rerank_ms_per_query", 0.0),
            "avg_rerank_ms_per_pair": timing.get("avg_rerank_ms_per_pair", 0.0),
            "reranked_pairs": timing.get("reranked_pairs", 0),
        })

    return row


def evaluate_df(df: pd.DataFrame, qrels: Dict[str, Dict[str, int]]) -> pd.DataFrame:
    rows = []
    for qid, g in df.groupby("qid"):
        metrics = evaluate_group(str(qid), g, qrels)
        rows.append({
            "qid": str(qid),
            "query": str(g["query"].iloc[0]) if "query" in g.columns else "",
            **metrics,
            "selected_postings": float(g["selected_postings"].iloc[0]) if "selected_postings" in g.columns else 0.0,
            "candidate_docs": float(g["candidate_docs"].iloc[0]) if "candidate_docs" in g.columns else 0.0,
        })
    return pd.DataFrame(rows)


def rerank_cross_encoder(df: pd.DataFrame, model_name: str, rerank_depth: int):
    from sentence_transformers import CrossEncoder

    text_col = find_text_column(df)
    if text_col is None:
        raise ValueError(
            "No document text column found in --with-text file. "
            "Expected one of: " + ", ".join(TEXT_COL_CANDIDATES)
        )

    print(f"Using text column: {text_col}", flush=True)
    print(f"Loading CrossEncoder: {model_name}", flush=True)

    model_load_start = time.perf_counter()
    model = CrossEncoder(model_name)
    model_load_seconds = time.perf_counter() - model_load_start

    reranked_groups = []
    per_query_timing = []
    total_pairs = 0

    start_total = time.perf_counter()

    for i, (qid, g) in enumerate(df.groupby("qid"), start=1):
        if i == 1 or i % 10 == 0:
            print(f"Reranking query {i}: {qid}", flush=True)

        g = g.sort_values("rank").copy()
        head = g.head(rerank_depth).copy()
        tail = g.iloc[rerank_depth:].copy()

        pairs = []
        for _, row in head.iterrows():
            pairs.append((str(row["query"]), str(row[text_col])))

        q_start = time.perf_counter()
        scores = model.predict(pairs, batch_size=128)
        q_seconds = time.perf_counter() - q_start

        total_pairs += len(pairs)
        per_query_timing.append({
            "qid": str(qid),
            "reranked_pairs": len(pairs),
            "rerank_seconds": q_seconds,
            "rerank_ms": q_seconds * 1000.0,
            "rerank_ms_per_pair": (q_seconds * 1000.0 / len(pairs)) if pairs else 0.0,
        })

        head["score"] = [float(s) for s in scores]
        head = head.sort_values("score", ascending=False).copy()

        merged = pd.concat([head, tail], ignore_index=True)
        merged["rank"] = list(range(len(merged)))
        reranked_groups.append(merged)

    rerank_total_seconds = time.perf_counter() - start_total

    out = pd.concat(reranked_groups, ignore_index=True)
    timing = {
        "model_load_seconds": model_load_seconds,
        "rerank_total_seconds": rerank_total_seconds,
        "queries": len(per_query_timing),
        "reranked_pairs": total_pairs,
        "avg_rerank_ms_per_query": (rerank_total_seconds * 1000.0 / len(per_query_timing)) if per_query_timing else 0.0,
        "avg_rerank_ms_per_pair": (rerank_total_seconds * 1000.0 / total_pairs) if total_pairs else 0.0,
        "rerank_depth": rerank_depth,
    }

    print(f"Model load seconds: {model_load_seconds:.2f}", flush=True)
    print(f"Reranking total seconds: {rerank_total_seconds:.2f}", flush=True)
    print(f"Avg rerank ms/query: {timing['avg_rerank_ms_per_query']:.2f}", flush=True)
    print(f"Avg rerank ms/pair: {timing['avg_rerank_ms_per_pair']:.2f}", flush=True)

    return out, timing, pd.DataFrame(per_query_timing)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--fast", required=True, help="Precomputed impact champion fast CSV.")
    ap.add_argument("--with-text", default=None, help="Optional CSV with document text for reranking.")
    ap.add_argument("--dataset", default="msmarco-passage/dev/small")
    ap.add_argument("--out", default="results_stage2_reranking")
    ap.add_argument("--max-queries", type=int, default=None)
    ap.add_argument("--use-reranker", action="store_true")
    ap.add_argument("--rerank-depth", type=int, default=50)
    ap.add_argument("--reranker-model", default="cross-encoder/ms-marco-MiniLM-L6-v2")
    args = ap.parse_args()

    script_start = time.perf_counter()

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    print("Loading fast CSV...", flush=True)
    df = pd.read_csv(args.fast)
    required = {"docid", "docno", "rank", "score", "qid", "query"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"Missing required columns in fast CSV: {sorted(missing)}")

    df["qid"] = df["qid"].astype(str)
    df["docno"] = df["docno"].astype(str)
    df["rank"] = df["rank"].astype(int)

    if args.max_queries is not None:
        keep_qids = list(df["qid"].drop_duplicates().head(args.max_queries))
        df = df[df["qid"].isin(keep_qids)].copy()

    print(f"Rows: {len(df)}")
    print(f"Queries: {df['qid'].nunique()}")

    print("Loading qrels...", flush=True)
    qrels = load_qrels(args.dataset)

    print("Evaluating precomputed impact champion run...", flush=True)
    eval_start = time.perf_counter()
    per_query = evaluate_df(df, qrels)
    eval_seconds = time.perf_counter() - eval_start

    summary = [summarize_per_query(per_query, "impact_champion_precomputed", df)]
    per_query.to_csv(out_dir / "per_query_impact_champion.csv", index=False)
    write_trec_run(df, out_dir / "run_impact_champion_precomputed.trec", "impact_champion_precomputed")

    all_timing = {
        "fast_csv": args.fast,
        "with_text_csv": args.with_text,
        "dataset": args.dataset,
        "max_queries": args.max_queries,
        "input_rows": int(len(df)),
        "input_queries": int(df["qid"].nunique()),
        "stage1_evaluation_seconds": eval_seconds,
        "note": "Stage 1 retrieval latency is not measured here because the retrieval output was precomputed. Efficiency for Stage 1 is represented by selected_postings and candidate_docs. Stage 2 reranking latency is measured below when reranking is enabled.",
    }

    if args.use_reranker:
        if args.with_text is None:
            raise ValueError("--use-reranker needs --with-text CSV.")

        print("Loading with_text CSV...", flush=True)
        df_text = pd.read_csv(args.with_text)
        df_text["qid"] = df_text["qid"].astype(str)
        df_text["docno"] = df_text["docno"].astype(str)
        df_text["rank"] = df_text["rank"].astype(int)

        if args.max_queries is not None:
            keep_qids = list(df["qid"].drop_duplicates())
            df_text = df_text[df_text["qid"].isin(keep_qids)].copy()

        reranked, rerank_timing, per_query_rerank_timing = rerank_cross_encoder(
            df_text, args.reranker_model, args.rerank_depth
        )

        reranked.to_csv(out_dir / "reranked_cross_encoder.csv", index=False)
        per_query_rerank_timing.to_csv(out_dir / "per_query_rerank_timing.csv", index=False)
        write_trec_run(reranked, out_dir / "run_impact_champion_cross_encoder.trec", "impact_champion_cross_encoder")

        per_query_rr = evaluate_df(reranked, qrels)
        per_query_rr.to_csv(out_dir / "per_query_cross_encoder.csv", index=False)
        summary.append(summarize_per_query(per_query_rr, "impact_champion+cross_encoder", reranked, rerank_timing))

        all_timing["reranking"] = rerank_timing

    all_timing["script_total_seconds"] = time.perf_counter() - script_start

    summary_df = pd.DataFrame(summary)
    summary_df.to_csv(out_dir / "summary.csv", index=False)

    md = []
    md.append("| Configuration | Queries | MAP | nDCG@10 | Recall@100 | MRR | Avg. selected postings | Avg. candidate docs | Rerank ms/query | Rerank ms/pair |")
    md.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|")
    for _, r in summary_df.iterrows():
        def fmt_optional(x):
            if x == "" or pd.isna(x):
                return "-"
            return f"{float(x):.2f}"

        md.append(
            f"| {r['configuration']} | {int(r['queries'])} | "
            f"{float(r['MAP']):.4f} | {float(r['nDCG@10']):.4f} | "
            f"{float(r['Recall@100']):.4f} | {float(r['MRR']):.4f} | "
            f"{float(r['avg_selected_postings']):.1f} | {float(r['avg_candidate_docs']):.1f} | "
            f"{fmt_optional(r.get('avg_rerank_ms_per_query', ''))} | {fmt_optional(r.get('avg_rerank_ms_per_pair', ''))} |"
        )

    (out_dir / "summary_table.md").write_text("\n".join(md), encoding="utf-8")
    (out_dir / "timing.json").write_text(json.dumps(all_timing, indent=2), encoding="utf-8")

    print("\nDONE.", flush=True)
    print("Output dir:", out_dir, flush=True)
    print((out_dir / "summary_table.md").read_text(encoding="utf-8"), flush=True)
    print("\nTiming saved to:", out_dir / "timing.json", flush=True)


if __name__ == "__main__":
    main()
