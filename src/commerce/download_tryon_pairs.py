"""Fetch the pinned VITON-HD research shards into the ignored training cache."""

import argparse
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import requests


TRAIN_REVISION = "4c5319bd57a39c6f94ccd4dad0c665d65a2a4011"
TEST_REVISION = "7712fa5e0d822120c21e6b47496138505d38b082"
TRAIN_BASE = f"https://huggingface.co/datasets/forgeml/viton_hd/resolve/{TRAIN_REVISION}/data/"
TEST_BASE = f"https://huggingface.co/datasets/SaffalPoosh/VITON-HD-test/resolve/{TEST_REVISION}/data/"
TRAIN_SHARD = "train-00000-of-00008-6453a8909f0bec19.parquet"
VALIDATION_SHARD = "train-00007-of-00008-89e4bafae18c9c43.parquet"
SHARDS = (
    (TRAIN_SHARD, 429575234, TRAIN_BASE + TRAIN_SHARD),
    (VALIDATION_SHARD, 424033938, TRAIN_BASE + VALIDATION_SHARD),
    ("official-test-first.parquet", 365234680, TEST_BASE + "train-00000-of-00002-d373a9018965c120.parquet"),
    ("official-test-second.parquet", 363819194, TEST_BASE + "train-00001-of-00002-853a3dc7abd2e85d.parquet"),
)


def download(folder: Path, shard: tuple[str, int, str]) -> None:
    name, expected_size, url = shard
    target = folder / name
    if target.is_file() and target.stat().st_size == expected_size:
        print(f"{name}: cached", flush=True)
        return
    partial = target.with_suffix(".part")
    for attempt in range(3):
        try:
            # A fresh resolver URL avoids stale signed CDN redirects.
            with requests.get(url, params={"download": "true", "nonce": time.time_ns()},
                              stream=True, timeout=(25, 90)) as response:
                response.raise_for_status()
                with partial.open("wb") as stream:
                    for chunk in response.iter_content(1024 * 1024):
                        stream.write(chunk)
            if partial.stat().st_size != expected_size:
                raise ValueError(f"Unexpected byte count for {name}")
            partial.replace(target)
            print(f"{name}: downloaded", flush=True)
            return
        except (requests.RequestException, ValueError) as exc:
            if attempt == 2:
                raise RuntimeError(f"Could not download {name}") from exc
            time.sleep(2)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("instance/tryon-training"))
    args = parser.parse_args()
    args.data.mkdir(parents=True, exist_ok=True)
    with ThreadPoolExecutor(max_workers=len(SHARDS)) as pool:
        list(pool.map(lambda shard: download(args.data, shard), SHARDS))
