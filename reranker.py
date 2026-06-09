"""
reranker.py

CrossEncoder reranker module for the Streamlit MS MARCO Retrieval Demo.

The demo expects this contract:

    rerank(query: str, candidates: list[dict]) -> list[dict]

Each candidate dict should contain:
    rank, docno, score, text

This module returns the same candidates sorted by CrossEncoder relevance score.
The returned score field is replaced with the neural reranker score, while the
original Stage-1 score is preserved as stage1_score.

Environment variables:
    RERANKER_MODEL       default: cross-encoder/ms-marco-MiniLM-L6-v2
    RERANKER_BATCH_SIZE  default: 64
"""

from __future__ import annotations

import os
from typing import Any, Dict, List

from sentence_transformers import CrossEncoder


_MODEL = None
_MODEL_NAME = None


def _get_model() -> CrossEncoder:
    global _MODEL, _MODEL_NAME

    try:
        import streamlit as st
        model_name = st.session_state.get(
            "reranker_model",
            "cross-encoder/ms-marco-MiniLM-L6-v2",
        )
    except Exception:
        model_name = os.environ.get(
            "RERANKER_MODEL",
            "cross-encoder/ms-marco-MiniLM-L6-v2",
        )

    if _MODEL is None or _MODEL_NAME != model_name:
        _MODEL = CrossEncoder(model_name)
        _MODEL_NAME = model_name

    return _MODEL


def _get_batch_size() -> int:
    raw = os.environ.get("RERANKER_BATCH_SIZE", "64")
    try:
        return max(1, int(raw))
    except ValueError:
        return 64


def rerank(query: str, candidates: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """
    Re-rank candidate passages using a CrossEncoder.

    Args:
        query: User query.
        candidates: List of candidate dicts. Each candidate should include a
                    "text" field. Other fields are preserved.

    Returns:
        Candidate list sorted by neural relevance score descending.
    """
    if not candidates:
        return []

    model = _get_model()
    batch_size = _get_batch_size()

    pairs = []
    safe_candidates = []

    for cand in candidates:
        c = dict(cand)
        text = str(c.get("text", "") or "")
        pairs.append((query, text))
        safe_candidates.append(c)

    scores = model.predict(pairs, batch_size=batch_size)

    reranked = []
    for cand, score in zip(safe_candidates, scores):
        cand["stage1_score"] = cand.get("score")
        cand["score"] = float(score)
        cand["reranker_model"] = _MODEL_NAME
        reranked.append(cand)

    reranked.sort(key=lambda x: x["score"], reverse=True)

    for i, cand in enumerate(reranked, start=1):
        cand["rank"] = i

    return reranked
