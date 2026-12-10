"""Product metadata, size charts, and the demo stock fixture."""

import csv
from dataclasses import dataclass
from pathlib import Path
from typing import Literal


ROOT = Path(__file__).resolve().parents[2]
CATALOG_FILE = ROOT / "data" / "products.csv"
STOCK_FILE = ROOT / "data" / "demo_inventory.csv"
SIZES = ("S", "M", "L", "XL")
LONG_TRY_ON_CATEGORIES = frozenset({"abaya", "dress", "kurta"})
Community = Literal["All", "Muslim", "Hindu", "Christian", "Sikh", "Buddhist", "South Asian", "Middle Eastern"]


def in_community(product_community: str, selected: Community) -> bool:
    return selected == "All" or product_community in (selected, "All")


@dataclass(frozen=True)
class Product:
    id: str
    name: str
    community: str
    category: str
    price: int
    rating: float
    tags: tuple[str, ...]
    image: str
    chart: tuple[tuple[str, float, float], ...]

    @property
    def image_url(self) -> str | None:
        if not self.image:
            return None
        return f"/garments/{Path(self.image).relative_to('asset').as_posix()}"

    @property
    def supports_try_on(self) -> bool:
        return bool(self.image and (self.category in LONG_TRY_ON_CATEGORIES or self.chart))

    def public(self, inventory: dict[tuple[str, str], int]) -> dict:
        return {
            "id": self.id,
            "name": self.name,
            "community": self.community,
            "category": self.category,
            "price": self.price,
            "rating": self.rating,
            "tags": self.tags,
            "image": self.image_url,
            "try_on": self.supports_try_on,
            "has_size_chart": bool(self.chart),
            "variants": [
                {"size": size, "stock": inventory.get((self.id, size), 0),
                 "shoulder_max": shoulder, "hip_max": hip}
                for size, shoulder, hip in (self.chart or (
                    (("One size", None, None),) if (self.id, "One size") in inventory else ()
                ))
            ],
        }


def load_products() -> dict[str, Product]:
    with CATALOG_FILE.open(encoding="utf-8-sig", newline="") as stream:
        products = {}
        for row in csv.DictReader(stream):
            chart = ()
            if row["demo_shoulder_limits_cm"]:
                chart = tuple(zip(
                    SIZES,
                    map(float, row["demo_shoulder_limits_cm"].split("|")),
                    map(float, row["demo_hip_limits_cm"].split("|")),
                    strict=True,
                ))
            product = Product(
                row["product_id"], row["name"], row["community"], row["category"],
                int(row["price"]), float(row["rating"]), tuple(row["tags"].split()),
                row["image"], chart,
            )
            if product.id in products:
                raise ValueError(f"Duplicate product ID {product.id}")
            products[product.id] = product
    return products


def seed_stock(products: dict[str, Product]) -> list[tuple[str, str, int]]:
    with STOCK_FILE.open(encoding="utf-8-sig", newline="") as stream:
        return [
            (product.id, size, int(row[size]))
            for row in csv.DictReader(stream)
            for product in [products[row["product_id"]]]
            for size in (SIZES if product.chart else ("One size",))
            if row[size]
        ]


def recommend_size(product: Product, shoulder: float, hip: float, fit: str) -> dict:
    allowance = {"close": 0.0, "regular": 1.0, "relaxed": 2.5}[fit]
    size = next(
        (size for size, max_shoulder, max_hip in product.chart
         if shoulder + allowance <= max_shoulder and hip + allowance <= max_hip),
        None,
    )
    return {
        "size": size,
        "shoulder_cm": round(shoulder, 1),
        "hip_cm": round(hip, 1),
        "fit": fit,
        "chart_type": "illustrative",
    }
