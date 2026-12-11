"""Ranking features for ALS retrieval candidates."""

from __future__ import annotations

from datetime import date
from typing import TYPE_CHECKING, Any

import numpy as np
import polars as pl
from scipy.sparse import csr_matrix

from src.data.mappings import IdMapping, add_indices_to_interactions
from src.features.interactions import build_csr_matrix, build_interactions
from src.ranking.common import (
    labels_from_candidate_pool,
    sample_users_for_ranker,
    split_holdout_interactions,
)
from src.retrieval.als.model import ALSModel
from src.retrieval.als.retrieve import generate_candidates

if TYPE_CHECKING:
    from src.evaluation.progress import ProgressLogger

FEATURE_COLS = ["als_score", "log_popularity", "log_user_activity"]
RETRIEVER_NAME = "als"


def _popularity_frame(train_df: pl.DataFrame) -> pl.DataFrame:
    return (
        train_df.group_by("article_id")
        .agg(pl.len().alias("purchase_count"))
        .with_columns(pl.col("purchase_count").log1p().alias("log_popularity"))
        .select("article_id", "log_popularity")
    )


def _activity_frame(train_df: pl.DataFrame) -> pl.DataFrame:
    return (
        train_df.group_by("customer_id")
        .agg(pl.len().alias("activity_count"))
        .with_columns(pl.col("activity_count").log1p().alias("log_user_activity"))
        .select("customer_id", "log_user_activity")
    )


def _context_seen_matrix(
    context_df: pl.DataFrame,
    user_map: IdMapping,
    item_map: IdMapping,
    config: dict[str, Any],
    reference_date: date,
) -> csr_matrix:
    weight_cfg = config["interaction_weighting"]
    interactions = build_interactions(
        context_df,
        method=weight_cfg["method"],
        reference_date=reference_date,
        recency_lambda=weight_cfg.get("lambda", 0.01),
    )
    indexed = add_indices_to_interactions(interactions, user_map, item_map)
    return build_csr_matrix(indexed, user_map.size, item_map.size)


def _attach_als_scores(
    frame: pl.DataFrame,
    model: ALSModel,
    user_map: IdMapping,
    item_map: IdMapping,
) -> pl.DataFrame:
    featured = (
        frame.join(
            user_map.forward.rename({"original_id": "customer_id", "idx": "user_idx"}),
            on="customer_id",
            how="inner",
        )
        .join(
            item_map.forward.rename({"original_id": "article_id", "idx": "item_idx"}),
            on="article_id",
            how="inner",
        )
    )
    if featured.height == 0:
        return featured

    user_idx = featured["user_idx"].to_numpy()
    item_idx = featured["item_idx"].to_numpy()
    als_scores = np.einsum(
        "ij,ij->i",
        model.user_factors[user_idx],
        model.item_factors[item_idx],
    )
    return featured.with_columns(pl.Series("als_score", als_scores))


def build_training_pairs(
    train_df: pl.DataFrame,
    model: ALSModel,
    user_map: IdMapping,
    item_map: IdMapping,
    max_users: int | None = 50_000,
    negatives_per_positive: int = 5,
    random_state: int = 42,
    *,
    reference_date: date | None = None,
    config: dict[str, Any] | None = None,
    candidate_k: int | None = None,
    filter_seen: bool = True,
) -> pl.DataFrame:
    """Build LambdaMART training rows from retrieval pools (train-serving aligned)."""
    del negatives_per_positive  # negatives come from the candidate pool
    k = candidate_k or 200
    holdout, context = split_holdout_interactions(train_df, random_state=random_state)
    if holdout.height == 0 or config is None or reference_date is None:
        return pl.DataFrame(
            schema={
                "customer_id": pl.Utf8,
                "article_id": pl.Utf8,
                "label": pl.Int64,
                "als_score": pl.Float64,
                "log_popularity": pl.Float64,
                "log_user_activity": pl.Float64,
            }
        )

    sampled = sample_users_for_ranker(holdout, max_users=max_users, random_state=random_state)
    user_indices = [user_map.to_idx(uid) for uid in sampled]
    user_indices = [u for u in user_indices if u is not None]
    seen_matrix = _context_seen_matrix(context, user_map, item_map, config, reference_date)

    if filter_seen:
        candidates = _generate_with_context_matrix(
            model,
            user_indices,
            user_map,
            item_map,
            k,
            seen_matrix,
        )
    else:
        candidates = generate_candidates(
            model,
            user_indices,
            user_map,
            item_map,
            k=k,
            filter_seen=False,
        )

    labeled = labels_from_candidate_pool(
        candidates, holdout.filter(pl.col("customer_id").is_in(sampled))
    )
    users_with_pos = labeled.filter(pl.col("label") == 1).select("customer_id").unique()
    labeled = labeled.join(users_with_pos, on="customer_id", how="inner")
    if labeled.height == 0:
        return pl.DataFrame(
            schema={
                "customer_id": pl.Utf8,
                "article_id": pl.Utf8,
                "label": pl.Int64,
                "als_score": pl.Float64,
                "log_popularity": pl.Float64,
                "log_user_activity": pl.Float64,
            }
        )

    scored = _attach_als_scores(labeled, model, user_map, item_map)
    return (
        scored.join(_popularity_frame(train_df), on="article_id", how="left")
        .join(_activity_frame(train_df), on="customer_id", how="left")
        .with_columns(
            pl.col("log_popularity").fill_null(0.0),
            pl.col("log_user_activity").fill_null(0.0),
        )
        .select(
            "customer_id",
            "article_id",
            "label",
            "als_score",
            "log_popularity",
            "log_user_activity",
        )
    )


def _generate_with_context_matrix(
    model: ALSModel,
    user_indices: list[int],
    user_map: IdMapping,
    item_map: IdMapping,
    k: int,
    seen_matrix: csr_matrix,
) -> pl.DataFrame:
    batch = model.recommend_batch(
        user_indices,
        k,
        filter_seen=True,
        seen_user_item_matrix=seen_matrix,
    )
    if not batch:
        return generate_candidates(model, [], user_map, item_map, k=k, filter_seen=False)

    user_idx_col: list[int] = []
    item_idx_col: list[int] = []
    score_col: list[float] = []
    rank_col: list[int] = []

    for user_idx, (item_indices, scores) in batch.items():
        n = len(item_indices)
        if n == 0:
            continue
        user_idx_col.extend([user_idx] * n)
        item_idx_col.extend(int(i) for i in item_indices)
        score_col.extend(float(s) for s in scores)
        rank_col.extend(range(1, n + 1))

    if not user_idx_col:
        return generate_candidates(model, [], user_map, item_map, k=k, filter_seen=False)

    raw = pl.DataFrame(
        {
            "user_idx": user_idx_col,
            "item_idx": item_idx_col,
            "retrieval_score": score_col,
            "rank": rank_col,
        }
    )
    return (
        raw.join(
            user_map.forward.rename({"idx": "user_idx", "original_id": "customer_id"}),
            on="user_idx",
            how="left",
        )
        .join(
            item_map.forward.rename({"idx": "item_idx", "original_id": "article_id"}),
            on="item_idx",
            how="left",
        )
        .filter(pl.col("customer_id").is_not_null() & pl.col("article_id").is_not_null())
        .with_columns(pl.lit(RETRIEVER_NAME).alias("retriever"))
    )


def add_features_to_candidates(
    candidates: pl.DataFrame,
    model: ALSModel,
    user_map: IdMapping,
    item_map: IdMapping,
    train_df: pl.DataFrame,
    progress: ProgressLogger | None = None,
) -> pl.DataFrame:
    if candidates.height == 0:
        return pl.DataFrame(
            schema={
                "customer_id": pl.Utf8,
                "article_id": pl.Utf8,
                "retrieval_score": pl.Float64,
                "retrieval_rank": pl.Int64,
                "als_score": pl.Float64,
                "log_popularity": pl.Float64,
                "log_user_activity": pl.Float64,
            }
        )

    base_cols = [
        c
        for c in ("customer_id", "article_id", "retrieval_score", "rank")
        if c in candidates.columns
    ]
    featured = _attach_als_scores(
        candidates.select(base_cols),
        model,
        user_map,
        item_map,
    )
    featured = (
        featured.join(_popularity_frame(train_df), on="article_id", how="left")
        .join(_activity_frame(train_df), on="customer_id", how="left")
        .with_columns(
            pl.col("log_popularity").fill_null(0.0),
            pl.col("log_user_activity").fill_null(0.0),
        )
    )
    if "rank" in featured.columns:
        featured = featured.rename({"rank": "retrieval_rank"})
    if progress is not None:
        progress.update(featured.height, force=True)
    return featured.select(
        "customer_id",
        "article_id",
        "retrieval_score",
        "retrieval_rank",
        "als_score",
        "log_popularity",
        "log_user_activity",
    )