"""Compare targeted AVI seeking and the corrected loader against sequential decode."""
import argparse
import csv
from pathlib import Path

import cv2
import numpy as np

from experiment import WINDOW, decode_window, write_csv


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data"))
    parser.add_argument("--out", type=Path, default=Path("results/decode_audit.csv"))
    args = parser.parse_args()
    cv2.setNumThreads(1)
    with (args.data / "manifest.csv").open(newline="") as file:
        sample = list(csv.DictReader(file))[::9]
    output = []
    for record in sample:
        path = args.data / "videos" / record["video"]
        decoded, _, length = decode_window(path)
        first = max(0, (length - WINDOW) // 2)
        if first == 0:
            continue
        reader = cv2.VideoCapture(str(path), cv2.CAP_FFMPEG)
        try:
            for _ in range(first + 1):
                ok, reference = reader.read()
                if not ok:
                    raise RuntimeError(f"Sequential decode failed: {path}")
        finally:
            reader.release()
        seeker = cv2.VideoCapture(str(path), cv2.CAP_FFMPEG)
        try:
            seek_ok = seeker.set(cv2.CAP_PROP_POS_FRAMES, first)
            read_ok, after_seek = seeker.read()
        finally:
            seeker.release()
        output.append({"video": record["video"], "target_zero_based_frame": first,
                       "seek_ok": seek_ok, "seek_read_ok": read_ok,
                       "original_seek_matches_reference": read_ok and np.array_equal(after_seek, reference),
                       "corrected_grab_matches_reference": np.array_equal(decoded[0], reference)})
    args.out.parent.mkdir(parents=True, exist_ok=True)
    write_csv(args.out, output)
    failures_before = sum(not row["original_seek_matches_reference"] for row in output)
    failures_after = sum(not row["corrected_grab_matches_reference"] for row in output)
    print(f"Compared {len(output)} clips. Mismatches before/after correction: {failures_before}/{failures_after}.")
    if failures_after:
        raise SystemExit("Corrected decoder disagrees with sequential reference")


if __name__ == "__main__":
    main()
