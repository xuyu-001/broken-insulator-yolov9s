from __future__ import annotations

import argparse
import hashlib
import json
import zipfile
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_ARCHIVE = PROJECT_ROOT / "datasets" / "source" / "insulator_data.zip"
DEFAULT_OUTPUT = PROJECT_ROOT / "datasets" / "source" / "insulator_data"
EXPECTED_SHA256 = "62ab24c952e8681a25cbfe09881e42610445aaa6e1c24b40b7ef89c671867928"


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Verify and extract the ModelScope insulator dataset.")
    parser.add_argument("--archive", type=Path, default=DEFAULT_ARCHIVE)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--expected-sha256", default=EXPECTED_SHA256)
    parser.add_argument(
        "--skip-hash",
        action="store_true",
        help="Skip the full archive hash only when the file was verified earlier.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    archive = args.archive.resolve()
    output = args.output.resolve()
    if not archive.exists():
        raise SystemExit(f"Archive not found: {archive}")

    actual_sha = "skipped" if args.skip_hash else sha256_file(archive)
    if not args.skip_hash and actual_sha != args.expected_sha256:
        raise SystemExit(
            "Archive SHA-256 mismatch. "
            f"expected={args.expected_sha256} actual={actual_sha}"
        )

    with zipfile.ZipFile(archive) as zf:
        bad_file = zf.testzip()
        if bad_file:
            raise SystemExit(f"Corrupt archive member: {bad_file}")
        members = [
            item
            for item in zf.infolist()
            if item.filename.startswith("insulator_data/detect/") and not item.is_dir()
        ]
        if not members:
            raise SystemExit("The archive does not contain insulator_data/detect/.")

        output.mkdir(parents=True, exist_ok=True)
        zf.extractall(output.parent, members=members)

    report = {
        "archive": archive.relative_to(PROJECT_ROOT).as_posix()
        if archive.is_relative_to(PROJECT_ROOT)
        else archive.name,
        "archive_bytes": archive.stat().st_size,
        "sha256": actual_sha,
        "expected_sha256": args.expected_sha256,
        "output": (output.parent / "insulator_data").relative_to(PROJECT_ROOT).as_posix()
        if (output.parent / "insulator_data").is_relative_to(PROJECT_ROOT)
        else (output.parent / "insulator_data").name,
        "members": len(members),
    }
    report_path = PROJECT_ROOT / "reports" / "dataset_extraction.json"
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
