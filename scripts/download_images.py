"""Download the 640 px TACO images while preserving the COCO file layout."""

from __future__ import annotations

import argparse
import json
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import requests


def download_one(image: dict, output: Path, retries: int = 3) -> tuple[str, str]:
    target = output / image["file_name"]
    if target.exists() and target.stat().st_size > 0:
        return image["file_name"], "exists"
    target.parent.mkdir(parents=True, exist_ok=True)
    urls = [image.get("flickr_640_url"), image.get("flickr_url")]
    for attempt in range(retries):
        for url in filter(None, urls):
            try:
                response = requests.get(url, timeout=45)
                if response.ok and response.content:
                    temp = target.with_suffix(target.suffix + ".part")
                    temp.write_bytes(response.content)
                    temp.replace(target)
                    return image["file_name"], "downloaded"
            except requests.RequestException:
                pass
        time.sleep(2**attempt)
    return image["file_name"], "failed"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--annotations", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=12)
    args = parser.parse_args()
    dataset = json.loads(args.annotations.read_text(encoding="utf-8"))
    args.output.mkdir(parents=True, exist_ok=True)
    counts = {"downloaded": 0, "exists": 0, "failed": 0}
    failures: list[str] = []
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        futures = [pool.submit(download_one, image, args.output) for image in dataset["images"]]
        for index, future in enumerate(as_completed(futures), 1):
            name, status = future.result()
            counts[status] += 1
            if status == "failed":
                failures.append(name)
            if index % 100 == 0 or index == len(futures):
                print(f"{index}/{len(futures)} {counts}")
    if failures:
        (args.output.parent / "download_failures.txt").write_text("\n".join(failures), encoding="utf-8")
        raise SystemExit(f"Failed to download {len(failures)} images; rerun to retry")


if __name__ == "__main__":
    main()

