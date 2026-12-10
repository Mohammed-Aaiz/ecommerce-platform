"""Community-aware content recommendation engine."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

from src.data.products import DEFAULT_CSV, load_catalog


def _normalize_tokens(values: list[str] | tuple[str, ...] | str | None) -> list[str]:
    if values is None:
        return []
    if isinstance(values, str):
        values = [values]
    return [str(value).strip().lower() for value in values if str(value).strip()]


def recommend_products(user_profile: dict, csv_path: str | Path = DEFAULT_CSV, top_n: int = 10) -> list[dict]:
    """Return top product recommendations with a human-readable explanation."""

    df = load_catalog(csv_path)
    if user_profile.get("try_on_only"):
        if "image" not in df:
            return []
        df = df[df["image"].ne("")]
    df["community_norm"] = df["community"].str.lower()
    df["category_norm"] = df["category"].str.lower()
    df["tags_norm"] = df["tags"].fillna("").str.lower().str.replace(",", " ", regex=False)

    community = str(user_profile.get("community", "")).strip().lower()
    preferred_categories = _normalize_tokens(user_profile.get("preferred_categories", []))
    past_purchases = _normalize_tokens(user_profile.get("past_purchases", []))
    # Prior purchases can be named, referenced by product ID, or supplied as tags.
    known = df[df["product_id"].str.lower().isin(past_purchases) | df["name"].str.lower().isin(past_purchases)]
    purchase_terms = " ".join(past_purchases + known["category_norm"].tolist() + known["tags_norm"].tolist()).split()
    min_price, max_price = user_profile.get("price_range", (0, float("inf")))

    allowed_communities = [community, "all"] if user_profile.get("include_shared") else [community]
    pool = df if community in {"", "all"} else df[df["community_norm"].isin(allowed_communities)]
    pool = pool.loc[pool["price"].between(min_price, max_price)].copy()
    if pool.empty or top_n <= 0:
        return []

    user_text = " ".join(preferred_categories + purchase_terms)
    pool["combined_features"] = pool["category_norm"] + " " + pool["tags_norm"]
    vectorizer = TfidfVectorizer()
    matrix = vectorizer.fit_transform(pool["combined_features"].tolist() + [user_text or community])
    pool["relevance_score"] = cosine_similarity(matrix[-1], matrix[:-1]).flatten()

    pool["category_match"] = pool["category_norm"].isin(preferred_categories).astype(float)
    pool["community_match"] = (community not in {"", "all"}) & (pool["community_norm"] == community)
    pool["final_score"] = (
        0.52 * pool["relevance_score"]
        + 0.28 * (pool["rating"] / 5.0)
        + 0.14 * pool["category_match"]
        + 0.06 * pool["community_match"]
    )

    ranked = pool.sort_values(["final_score", "rating", "product_id"], ascending=[False, False, True]).head(top_n)
    return [_row_to_result(row, preferred_categories, purchase_terms) for _, row in ranked.iterrows()]


def _row_to_result(row: pd.Series, preferred_categories: list[str], past_purchases: list[str]) -> dict:
    tags = set(row["tags_norm"].split())
    matches = sorted(tags.intersection(set(preferred_categories + past_purchases)))
    reasons = []
    if row["community_match"]:
        reasons.append(f"community fit: {row['community']}")
    if row["category_norm"] in preferred_categories:
        reasons.append(f"preferred category: {row['category']}")
    if matches:
        reasons.append(f"tag match: {', '.join(matches[:4])}")
    if row["rating"] >= 4.6:
        reasons.append(f"strong rating: {row['rating']}/5")
    if not reasons:
        reasons.append("within your budget and ranked by relevance and rating")

    return {
        "product_id": row["product_id"],
        "name": row["name"],
        "community": row["community"],
        "category": row["category"],
        "price": int(row["price"]),
        "rating": float(row["rating"]),
        "score": round(float(row["final_score"]), 3),
        "explanation": "Recommended because " + "; ".join(reasons) + ".",
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Run community-aware product recommendations.")
    parser.add_argument("--profile-json", help="Inline JSON user profile.")
    parser.add_argument("--csv", default=str(DEFAULT_CSV), help="Product catalog CSV path.")
    args = parser.parse_args()

    profile = json.loads(args.profile_json) if args.profile_json else {
        "community": "Muslim",
        "preferred_categories": ["abaya", "headwear"],
        "price_range": [100, 2500],
        "past_purchases": ["cotton", "embroidered"],
    }
    print(json.dumps(recommend_products(profile, args.csv), indent=2))


if __name__ == "__main__":
    main()
