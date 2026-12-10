"""Train a small logistic ranker on weak catalog labels and export its weights."""

import hashlib
import json
from itertools import product
from typing import get_args

from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, ndcg_score
from sklearn.model_selection import GroupShuffleSplit

from src.commerce.catalog import CATALOG_FILE, Community, load_products
from src.commerce.ranking import FEATURES, MODEL_PATH, Preferences, eligible, features, tags


def profiles():
    return [
        Preferences(category, community, style, budget)
        for category, community, style, budget in product(
            ("all", "top", "kurta", "abaya", "dress", "bottom", "full_length", "headwear",
             "accessory", "saree", "ceremonial", "decor", "beauty", "personal_care", "gift"),
            get_args(Community),
            ("", "cotton", "festive embroidered", "linen", "everyday modest", "eid", "diwali", "christmas", "gurpurab", "vesak"),
            (1200, 2500, 6000),
        )
        if category != "all" or style
    ]


def weak_label(item, profile: Preferences) -> int:
    category_match = item.category == profile.category
    word_match = bool(tags(profile.style) & tags(" ".join(item.tags)))
    if profile.category == "all":
        return int(word_match)
    if not profile.style:
        return int(category_match)
    return int(category_match and (word_match or item.rating >= 4.5))


def main() -> None:
    catalog = load_products()
    rows = [
        (query, item.id, features(item, profile), weak_label(item, profile), item.rating)
        for query, profile in enumerate(profiles())
        for item in catalog.values()
        if eligible(item, profile)
    ]
    values = [row[2] for row in rows]
    labels = [row[3] for row in rows]
    train, held_out = next(GroupShuffleSplit(n_splits=1, test_size=.24, random_state=42).split(
        values, labels, groups=[row[1] for row in rows],
    ))
    model = LogisticRegression(max_iter=400, class_weight="balanced", random_state=42)
    model.fit([values[index] for index in train], [labels[index] for index in train])
    validation_scores = model.predict_proba([values[index] for index in held_out])[:, 1]
    groups = {}
    for index, score in zip(held_out, validation_scores, strict=True):
        row = rows[index]
        groups.setdefault(row[0], []).append((row[3], score, row[4]))
    valid_groups = [group for group in groups.values() if len(group) >= 2 and any(row[0] for row in group)]

    def mean_ndcg(score_index: int) -> float:
        return sum(ndcg_score([[row[0] for row in group]], [[row[score_index] for row in group]], k=5)
                   for group in valid_groups) / len(valid_groups)

    evaluation = {
        "label_source": "Weak relevance labels derived from catalog metadata and generated profiles",
        "split": "Held-out product IDs",
        "train_products": len({rows[index][1] for index in train}),
        "held_out_products": len({rows[index][1] for index in held_out}),
        "weak_label_pairs": len(rows),
        "held_out_rankable_profiles": len(valid_groups),
        "average_precision": round(float(average_precision_score(
            [labels[index] for index in held_out], validation_scores)), 4),
        "ndcg_at_5": round(float(mean_ndcg(1)), 4),
        "rating_baseline_ndcg_at_5": round(float(mean_ndcg(2)), 4),
    }
    model.fit(values, labels)
    artifact = {
        "algorithm": "LogisticRegression",
        "features": FEATURES,
        "weights": model.coef_[0].tolist(),
        "bias": float(model.intercept_[0]),
        "catalog_sha256": hashlib.sha256(CATALOG_FILE.read_bytes()).hexdigest(),
        "evaluation": evaluation,
    }
    MODEL_PATH.parent.mkdir(exist_ok=True)
    MODEL_PATH.write_text(json.dumps(artifact, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(evaluation, indent=2))


if __name__ == "__main__":
    main()
