"""Read storefront and recommendation data from the same catalog."""

from pathlib import Path

import pandas as pd


ROOT = Path(__file__).resolve().parents[2]
DEFAULT_CSV = ROOT / "data" / "products.csv"
DEMO_SIZES = ("S", "M", "L", "XL")


def load_catalog(csv_path: str | Path = DEFAULT_CSV) -> pd.DataFrame:
    return pd.read_csv(csv_path, keep_default_na=False)


def demo_size_chart(product: dict) -> list[tuple[str, float, float]]:
    """Return maximum body widths in cm for each sample size."""
    if not product["demo_shoulder_limits_cm"]:
        return []
    return list(zip(
        DEMO_SIZES,
        map(float, product["demo_shoulder_limits_cm"].split("|")),
        map(float, product["demo_hip_limits_cm"].split("|")),
        strict=True,
    ))
