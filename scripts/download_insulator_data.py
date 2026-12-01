from __future__ import annotations

import hashlib
from pathlib import Path

import requests


PROJECT_ROOT = Path(__file__).resolve().parents[1]
OUTPUT = PROJECT_ROOT / "datasets" / "source" / "insulator_data.zip"
URL = (
    "https://www.modelscope.cn/api/v1/datasets/yxizhong/insulator_data/repo"
    "?Revision=master&FilePath=insulator_data.zip"
)
EXPECTED_SHA256 = "62ab24c952e8681a25cbfe09881e42610445aaa6e1c24b40b7ef89c671867928"


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def main() -> None:
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    if OUTPUT.exists() and sha256_file(OUTPUT) == EXPECTED_SHA256:
        print(f"Dataset archive already verified: {OUTPUT.relative_to(PROJECT_ROOT)}")
        return

    partial = OUTPUT.with_suffix(".zip.part")
    with requests.get(URL, stream=True, timeout=60) as response:
        response.raise_for_status()
        total = int(response.headers.get("content-length", "0"))
        downloaded = 0
        with partial.open("wb") as handle:
            for chunk in response.iter_content(chunk_size=1024 * 1024):
                if not chunk:
                    continue
                handle.write(chunk)
                downloaded += len(chunk)
                if total and downloaded % (100 * 1024 * 1024) < len(chunk):
                    print(f"{downloaded / (1024 ** 2):.0f}/{total / (1024 ** 2):.0f} MiB")

    actual = sha256_file(partial)
    if actual != EXPECTED_SHA256:
        partial.unlink(missing_ok=True)
        raise SystemExit(f"SHA-256 mismatch: expected {EXPECTED_SHA256}, got {actual}")
    partial.replace(OUTPUT)
    print(f"Downloaded and verified: {OUTPUT.relative_to(PROJECT_ROOT)}")


if __name__ == "__main__":
    main()
