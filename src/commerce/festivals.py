"""Dated demo shopping campaigns and their checkout pricing."""

import json
from datetime import date, datetime, timedelta, timezone

from src.commerce.catalog import ROOT, Product

INDIA = timezone(timedelta(hours=5, minutes=30))
with (ROOT / "data" / "festivals.json").open(encoding="utf-8") as file:
    CAMPAIGNS = json.load(file)


def today_in_store() -> date:
    return datetime.now(INDIA).date()


def festival_edits(community: str, today: date):
    edits = []
    for campaign in CAMPAIGNS:
        if community not in ("All", campaign["community"]):
            continue
        start, end = date.fromisoformat(campaign["start"]), date.fromisoformat(campaign["end"])
        status = "active" if start <= today <= end else "upcoming" if today < start else "ended"
        edits.append({**campaign, "status": status})
    return sorted(edits, key=lambda edit: ({"active": 0, "upcoming": 1, "ended": 2}[edit["status"]], edit["start"]))


def offer(product: Product, today: date):
    matches = [
        campaign for campaign in CAMPAIGNS
        if product.community == campaign["community"] and campaign["tag"] in product.tags
        and campaign["start"] <= today.isoformat() <= campaign["end"]
    ]
    return max(matches, key=lambda campaign: campaign["discount"], default=None)


def sale_price(product: Product, today: date) -> int:
    campaign = offer(product, today)
    return (product.price * (100 - campaign["discount"]) + 50) // 100 if campaign else product.price
