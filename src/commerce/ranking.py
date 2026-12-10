"""Runtime scoring shared by the ranker and its training script."""

import json
import math
import re
from dataclasses import dataclass
from pathlib import Path

from src.commerce.catalog import ROOT, Community, Product, in_community


MODEL_PATH = ROOT / "models" / "catalog_ranker.json"
FEATURES = ("category_match", "tag_overlap", "community_match", "rating", "budget_headroom")


@dataclass(frozen=True)
class Preferences:
    category: str = "all"
    community: Community = "All"
    style: str = ""
    max_price: int = 6000
    min_price: int = 0


def tags(text: str) -> set[str]:
    return set(re.findall(r"[a-z0-9]+", text.lower()))


def eligible(product: Product, profile: Preferences) -> bool:
    return in_community(product.community, profile.community) and profile.min_price <= product.price <= profile.max_price


def features(product: Product, profile: Preferences) -> tuple[float, ...]:
    wanted = tags(profile.style)
    product_tags = tags(" ".join(product.tags))
    return (
        float(product.category == profile.category),
        len(wanted & product_tags) / max(1, len(wanted)),
        float(profile.community != "All" and product.community == profile.community),
        product.rating / 5,
        1 - product.price / max(profile.max_price, 1),
    )


class Ranker:
    def __init__(self, path: Path = MODEL_PATH):
        model = json.loads(path.read_text(encoding="utf-8"))
        if tuple(model["features"]) != FEATURES or len(model["weights"]) != len(FEATURES):
            raise ValueError("Recommendation model features do not match the storefront.")
        self.weights = model["weights"]
        self.bias = model["bias"]

    def recommend(self, products, profile: Preferences, limit: int) -> list[tuple[Product, list[str]]]:
        ranked = []
        for product in products:
            if not eligible(product, profile):
                continue
            values = features(product, profile)
            score = self.bias + math.fsum(a * b for a, b in zip(self.weights, values, strict=True))
            reasons = []
            if values[0]:
                reasons.append("Matches your preferred garment type")
            common = sorted(tags(profile.style) & tags(" ".join(product.tags)))
            if common:
                reasons.append("Matches your style: " + ", ".join(common[:3]))
            if values[2]:
                reasons.append(f"Fits your {product.community} preference")
            ranked.append((score, product, reasons or ["Within your selected budget"]))
        ranked.sort(key=lambda item: (-item[0], -item[1].rating, item[1].id))
        return [(product, reasons) for _, product, reasons in ranked[:limit]]
