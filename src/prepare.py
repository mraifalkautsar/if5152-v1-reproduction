"""Download the six UCF101 classes needed from a ZIP mirror using HTTP ranges."""
import argparse
import csv
import hashlib
import os
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path, PurePosixPath
import re
import zipfile

import requests

CLASSES = ("ApplyEyeMakeup", "ApplyLipstick", "Archery", "Basketball", "BasketballDunk", "Biking")
SPLITS_URL = "https://www.crcv.ucf.edu/data/UCF101/UCF101TrainTestSplits-RecognitionTask.zip"
SPLITS_SHA256 = "5c0d1a53b8ed364a2ac830a73f405e51bece7d98ce1254fd19ed4a36b224bd27"
VIDEO_URL = ("https://huggingface.co/datasets/quchenyuan/UCF101-ZIP/resolve/"
             "04d4e5ca1dc93606cb58752b0c08331e598743a4/UCF-101.zip")
TAIL_BYTES = 2 * 1024 * 1024


def download_range(url, extent):
    with requests.get(url, headers={"Range": f"bytes={extent}", "Accept-Encoding": "identity"},
                      stream=True, timeout=(20, 120)) as response:
        response.raise_for_status()
        match = re.fullmatch(r"bytes (\d+)-(\d+)/(\d+)", response.headers.get("Content-Range", ""))
        if response.status_code != 206 or match is None:
            raise RuntimeError(f"Source did not honor Range {extent}: HTTP {response.status_code}")
        start, end, total = map(int, match.groups())
        if extent.startswith("-"):
            expected = (max(total - int(extent[1:]), 0), total - 1)
        else:
            expected = tuple(map(int, extent.split("-")))
        if (start, end) != expected:
            raise RuntimeError(f"Requested {extent}, server returned bytes {start}-{end}/{total}")
        content = response.content
        if len(content) != end - start + 1:
            raise RuntimeError(f"Truncated range {extent}")
    return start, total, content


def read_split(root, split_url):
    archive = root / "splits.zip"
    if not archive.exists():
        response = requests.get(split_url, timeout=30)
        response.raise_for_status()
        archive.write_bytes(response.content)
    if hashlib.sha256(archive.read_bytes()).hexdigest() != SPLITS_SHA256:
        raise RuntimeError("UCF101 recognition split archive did not match its pinned SHA-256")
    rows = []
    with zipfile.ZipFile(archive) as splits:
        for split in ("train", "test"):
            lines = splits.read(f"ucfTrainTestlist/{split}list01.txt").decode().splitlines()
            for line in lines:
                path = PurePosixPath(line.split()[0])
                if path.parts[0] in CLASSES:
                    rows.append({"split": split, "class": path.parts[0], "video": str(path)})
    train_groups = {(r["class"], r["video"].rsplit("_", 1)[0]) for r in rows if r["split"] == "train"}
    test_groups = {(r["class"], r["video"].rsplit("_", 1)[0]) for r in rows if r["split"] == "test"}
    if train_groups & test_groups:
        raise RuntimeError("A source-video group appears in both splits")
    return rows


def fetch_videos(root, rows, video_url):
    missing = {r["video"] for r in rows if not (root / "videos" / r["video"]).is_file()}
    if not missing:
        return
    start, total, tail = download_range(video_url, f"-{TAIL_BYTES}")
    # A sparse file preserves ZIP64 offsets while using disk space only for fetched bytes.
    scratch = root / "ranges.zip"
    with scratch.open("wb") as file:
        file.seek(start)
        file.write(tail)

    with zipfile.ZipFile(scratch) as archive:
        entries = sorted(archive.infolist(), key=lambda info: info.header_offset)
        spans = []
        selected = {}
        for entry, following in zip(entries, entries[1:]):
            path = str(PurePosixPath(*PurePosixPath(entry.filename).parts[-2:]))
            if path not in missing:
                continue
            selected[path] = entry.filename
            first, last = entry.header_offset, following.header_offset - 1
            if spans and first <= spans[-1][1] + 8192 and last - spans[-1][0] < 12 * 1024**2:
                spans[-1] = (spans[-1][0], last)
            else:
                spans.append((first, last))
        if selected.keys() != missing:
            raise RuntimeError(f"Archive is missing split entries: {sorted(missing - selected.keys())[:5]}")
        print(f"Downloading {len(selected)} AVIs in {len(spans)} ranges "
              f"({sum(end - begin + 1 for begin, end in spans) / 1024**2:.1f} MiB)", flush=True)

        def fetch(span):
            begin, end = span
            offset, size, content = download_range(video_url, f"{begin}-{end}")
            if size != total:
                raise RuntimeError("Archive size changed between range requests")
            with scratch.open("r+b", buffering=0) as file:
                file.seek(offset)
                file.write(content)

        with ThreadPoolExecutor(max_workers=6) as pool:
            list(pool.map(fetch, spans))
        for path, name in sorted(selected.items()):
            destination = root / "videos" / path
            destination.parent.mkdir(parents=True, exist_ok=True)
            temporary = destination.with_suffix(".tmp")
            temporary.write_bytes(archive.read(name))  # verifies ZIP CRC
            os.replace(temporary, destination)
    scratch.unlink()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data"))
    parser.add_argument("--video-url", default=VIDEO_URL)
    parser.add_argument("--splits-url", default=SPLITS_URL)
    args = parser.parse_args()
    args.data.mkdir(parents=True, exist_ok=True)
    rows = read_split(args.data, args.splits_url)
    fetch_videos(args.data, rows, args.video_url)
    manifest = args.data / "manifest.csv"
    with manifest.open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=("split", "class", "video", "sha256"), lineterminator="\n")
        writer.writeheader()
        for row in rows:
            writer.writerow({**row, "sha256": hashlib.sha256(
                (args.data / "videos" / row["video"]).read_bytes()).hexdigest()})
    print(f"Wrote {len(rows)} videos to {manifest}", flush=True)


if __name__ == "__main__":
    main()
