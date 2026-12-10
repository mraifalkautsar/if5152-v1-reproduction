"""Measure a full 400-way R(2+1)D-18 training step on the local CUDA device."""
import argparse
import json
import statistics
import time
from pathlib import Path

import torch
from torchvision.models.video import r2plus1d_18

from experiment import device_info


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--batch", type=int, required=True)
    parser.add_argument("--frames", type=int, required=True)
    parser.add_argument("--out", type=Path, default=Path("results"))
    args = parser.parse_args()
    device = torch.device("cuda")
    torch.manual_seed(5152)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.cuda.reset_peak_memory_stats(device)
    report = {"environment": device_info(device), "model": "torchvision R(2+1)D-18",
              "batch": args.batch, "frames": args.frames, "height": 112, "width": 112,
              "num_classes": 400, "precision": "FP32 (TF32 disabled)", "input": "synthetic",
              "optimizer": "SGD (lr=0.01, momentum=0.9)", "stage": "setup"}
    warmups, repeats = (0, 1) if args.batch == 32 else (3, 5)
    try:
        model = r2plus1d_18(weights=None).to(device)
        optimizer = torch.optim.SGD(model.parameters(), lr=0.01, momentum=0.9)
        clips = torch.randn(args.batch, 3, args.frames, 112, 112, device=device)
        labels = torch.arange(args.batch, device=device) % 400
        durations = []
        for _ in range(warmups + repeats):
            start = time.perf_counter()
            optimizer.zero_grad(set_to_none=True)
            report["stage"] = "forward"
            logits = model(clips)
            if args.batch == 32:
                torch.cuda.synchronize(device)
                print(f"Forward completed. Peak allocated: "
                      f"{torch.cuda.max_memory_allocated(device) / 1024**2:.1f} MiB.", flush=True)
            report["stage"] = "backward"
            torch.nn.functional.cross_entropy(logits, labels).backward()
            report["stage"] = "optimizer"
            optimizer.step()
            torch.cuda.synchronize(device)
            durations.append(time.perf_counter() - start)
        timings = durations[warmups:]
        report.update(status="ok", stage="complete", warmups=warmups, step_seconds=timings,
                      median_step_seconds=statistics.median(timings))
    except torch.cuda.OutOfMemoryError as error:
        report.update(status="cuda_out_of_memory", error=str(error))
    report["peak_allocated_mib"] = torch.cuda.max_memory_allocated(device) / 1024**2
    report["peak_reserved_mib"] = torch.cuda.max_memory_reserved(device) / 1024**2
    args.out.mkdir(parents=True, exist_ok=True)
    content = json.dumps(report, indent=2) + "\n"
    (args.out / f"stress_b{args.batch}_t{args.frames}.json").write_text(content)
    print(content, end="")


if __name__ == "__main__":
    main()
