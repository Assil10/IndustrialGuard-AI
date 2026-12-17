"""Download NASA C-MAPSS text files from a public mirror.

The data is not committed to Git. Checksums are recorded locally so later stages can
verify that preprocessing used the exact files that were downloaded.
"""

from __future__ import annotations

import argparse
import hashlib
import sys
import time
from pathlib import Path

import requests

# Allow direct execution from the repository root without installation.
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from industrialguard.config import PROJECT_ROOT, load_config  # noqa: E402
from industrialguard.data.parser import parse_cmapss_file, parse_rul_file  # noqa: E402
from industrialguard.logging_utils import setup_logging  # noqa: E402
from industrialguard.utils.io import utc_now, write_json  # noqa: E402

logger = setup_logging("industrialguard.download")


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def download_file(url: str, destination: Path, *, retries: int = 3) -> str:
    """Download ``url`` to ``destination`` with simple retry/backoff."""
    destination.parent.mkdir(parents=True, exist_ok=True)
    last_error: Exception | None = None
    for attempt in range(1, retries + 1):
        try:
            response = requests.get(url, timeout=30, stream=True)
            response.raise_for_status()
            with destination.open("wb") as handle:
                for chunk in response.iter_content(chunk_size=1024 * 1024):
                    if chunk:
                        handle.write(chunk)
            return sha256_file(destination)
        except (requests.RequestException, OSError) as exc:
            last_error = exc
            logger.warning("Download attempt %d/%d failed for %s: %s", attempt, retries, url, exc)
            if destination.exists():
                destination.unlink(missing_ok=True)
            if attempt < retries:
                time.sleep(2**attempt)
    raise RuntimeError(f"Failed to download {url} after {retries} attempts: {last_error}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--subsets",
        nargs="+",
        default=["FD001"],
        help="C-MAPSS subsets to download (default: FD001)",
    )
    parser.add_argument("--force", action="store_true", help="Re-download existing files")
    parser.add_argument("--retries", type=int, default=3)
    args = parser.parse_args()

    config = load_config("data")
    base_url = str(config.get_nested("dataset.base_url")).rstrip("/")
    raw_dir = config.path("paths.raw_dir", create=True)

    checksums_path = raw_dir / "checksums.json"
    checksums = {}
    if checksums_path.exists() and not args.force:
        import json

        with checksums_path.open("r", encoding="utf-8") as handle:
            checksums = json.load(handle)

    for subset in [value.upper() for value in args.subsets]:
        suffix = subset[2:]
        files = {
            f"train_{subset}.txt": str(config.get_nested("dataset.files.train")).format(subset=subset),
            f"test_{subset}.txt": str(config.get_nested("dataset.files.test")).format(subset=subset),
            f"RUL_FD{suffix}.txt": str(config.get_nested("dataset.files.rul")).format(id=suffix),
        }
        for filename, remote_name in files.items():
            destination = raw_dir / filename
            if destination.exists() and not args.force:
                logger.info("Using existing %s", destination.relative_to(PROJECT_ROOT))
                checksums[filename] = sha256_file(destination)
                continue
            digest = download_file(f"{base_url}/{remote_name}", destination, retries=args.retries)
            checksums[filename] = digest
            logger.info("Downloaded %s sha256=%s", filename, digest[:16])

        # Validate downloaded content immediately.
        parse_cmapss_file(raw_dir / f"train_{subset}.txt")
        parse_cmapss_file(raw_dir / f"test_{subset}.txt")
        parse_rul_file(raw_dir / f"RUL_FD{suffix}.txt")
        logger.info("Validated parsed structure for %s", subset)

    checksums["_downloaded_at"] = utc_now()
    checksums["_source"] = base_url
    write_json(checksums, checksums_path)
    logger.info("Checksums written to %s", checksums_path.relative_to(PROJECT_ROOT))


if __name__ == "__main__":
    main()
