"""Fetch training garment labels without downloading the full VITON-HD ZIP."""

import argparse
import io
import time
from functools import lru_cache
from pathlib import Path, PurePosixPath
from zipfile import ZIP_DEFLATED, ZipFile

import requests


ARCHIVE = (
    "https://huggingface.co/datasets/arelsulistyo/viton_hd_full/resolve/"
    "62274f6b14621d4dbef563991bf3340f90693f3a/viton_hd_full.zip"
)
ARCHIVE_SIZE = 4874439819
BLOCK_SIZE = 4 * 1024 * 1024


class RemoteZip(io.RawIOBase):
    def __init__(self, session: requests.Session):
        self.session = session
        self.offset = 0

    def readable(self) -> bool:
        return True

    def seekable(self) -> bool:
        return True

    def tell(self) -> int:
        return self.offset

    def seek(self, offset: int, whence: int = io.SEEK_SET) -> int:
        start = {io.SEEK_SET: 0, io.SEEK_CUR: self.offset, io.SEEK_END: ARCHIVE_SIZE}[whence]
        self.offset = max(0, start + offset)
        return self.offset

    @lru_cache(maxsize=8)
    def block(self, index: int) -> bytes:
        start = index * BLOCK_SIZE
        end = min(start + BLOCK_SIZE, ARCHIVE_SIZE) - 1
        response = self.session.get(ARCHIVE, params={"download": "true", "nonce": time.time_ns()},
                                    headers={"Range": f"bytes={start}-{end}"}, timeout=(20, 70), stream=True)
        with response:
            if response.status_code != 206 or response.headers.get("Content-Range") != f"bytes {start}-{end}/{ARCHIVE_SIZE}":
                raise OSError("The training mirror did not return the requested byte range.")
            return response.content

    def read(self, size: int = -1) -> bytes:
        end = min(ARCHIVE_SIZE, self.offset + size) if size >= 0 else ARCHIVE_SIZE
        chunks = []
        while self.offset < end:
            block, inner = divmod(self.offset, BLOCK_SIZE)
            count = min(end - self.offset, BLOCK_SIZE - inner)
            chunks.append(self.block(block)[inner:inner + count])
            self.offset += count
        return b"".join(chunks)


def fetch(output: Path) -> None:
    if output.exists():
        print(f"{output}: cached")
        return
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_suffix(".part")
    with requests.Session() as session, ZipFile(RemoteZip(session)) as source:
        labels = [
            entry for entry in source.infolist()
            if PurePosixPath(entry.filename).parts[:2] == ("train", "image-parse-v3")
            and PurePosixPath(entry.filename).suffix.lower() == ".png"
        ]
        if not labels:
            raise RuntimeError("The training archive contains no garment parsing masks.")
        with ZipFile(temporary, "w", compression=ZIP_DEFLATED, compresslevel=1) as destination:
            for index, entry in enumerate(sorted(labels, key=lambda item: item.header_offset), 1):
                destination.writestr(PurePosixPath(entry.filename).name, source.read(entry))
                if index % 2500 == 0:
                    print(f"{index} training garment masks downloaded", flush=True)
    temporary.replace(output)
    print(f"{len(labels)} training garment masks ready", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("instance/tryon-training/viton-hd-original-parsing.zip"))
    args = parser.parse_args()
    fetch(args.output)
