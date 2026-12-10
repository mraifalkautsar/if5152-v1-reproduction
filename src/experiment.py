"""Run the UCF101 transfer probes and the clip-length by sampling-stride ablation."""
import argparse
import csv
import hashlib
import json
import platform
import random
import subprocess
import time
from pathlib import Path

import cv2
import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset
from torchvision import __version__ as vision_version
from torchvision.models import video

from prepare import CLASSES

MODELS = {
    "R3D-18": (video.r3d_18, video.R3D_18_Weights.KINETICS400_V1),
    "MC3-18": (video.mc3_18, video.MC3_18_Weights.KINETICS400_V1),
    "R(2+1)D-18": (video.r2plus1d_18, video.R2Plus1D_18_Weights.KINETICS400_V1),
}
CONDITIONS = ((8, 1), (8, 2), (16, 1), (16, 2))
SIDE = 112
WINDOW = 31
CLASS_TO_ID = {name: index for index, name in enumerate(CLASSES)}


def clip_indices(length, frames, stride):
    span = 1 + (frames - 1) * stride
    return np.clip((length - span) // 2 + np.arange(frames) * stride, 0, length - 1)


def decode_window(path):
    capture = cv2.VideoCapture(str(path), cv2.CAP_FFMPEG)
    try:
        length = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
        fps = capture.get(cv2.CAP_PROP_FPS)
        if not capture.isOpened() or length <= 0 or fps <= 0:
            raise RuntimeError(f"Could not read metadata from {path}")
        first = max(0, (length - WINDOW) // 2)
        for index in range(first):
            if not capture.grab():
                raise RuntimeError(f"Could not advance to frame {index} in {path}")
        decoded = []
        for _ in range(min(WINDOW, length)):
            success, frame = capture.read()
            if not success:
                raise RuntimeError(f"Unexpected decode stop in {path}")
            decoded.append(frame)
    finally:
        capture.release()
    return decoded, fps, length


def read_video(path):
    begin = time.perf_counter()
    decoded, fps, length = decode_window(path)
    decoded_at = time.perf_counter()
    frames = []
    left = (171 - SIDE) // 2
    top = (128 - SIDE) // 2
    for frame in decoded:
        resized = cv2.resize(frame, (171, 128), interpolation=cv2.INTER_LINEAR)
        crop = resized[top:top + SIDE, left:left + SIDE]
        frames.append(cv2.cvtColor(crop, cv2.COLOR_BGR2RGB))
    window = np.stack(frames)
    # Pad the common window symmetrically so that all temporal conditions share a center.
    missing = WINDOW - len(window)
    if missing:
        window = np.pad(window, ((missing // 2, missing - missing // 2), (0, 0), (0, 0), (0, 0)),
                        mode="edge")
    return window, fps, length, decoded_at - begin, time.perf_counter() - decoded_at


class Clips(Dataset):
    def __init__(self, base, records):
        self.base = base
        self.records = records

    def __len__(self):
        return len(self.records)

    def __getitem__(self, index):
        path = self.base / self.records[index]["video"]
        window, fps, frames, decode, preprocess = read_video(path)
        return index, torch.from_numpy(window), fps, frames, decode, preprocess


class Head(nn.Module):
    def __init__(self, features):
        super().__init__()
        self.register_buffer("mean", features.mean(0))
        self.register_buffer("scale", features.std(0, unbiased=False).clamp_min(0.05))
        self.linear = nn.Linear(features.shape[1], len(CLASSES))
        nn.init.zeros_(self.linear.weight)
        nn.init.zeros_(self.linear.bias)

    def forward(self, features):
        return self.linear((features.float() - self.mean) / self.scale)


def fit_head(features, labels):
    head = Head(features)
    optimizer = torch.optim.LBFGS(head.parameters(), lr=1.0, max_iter=100,
                                  line_search_fn="strong_wolfe")

    def closure():
        optimizer.zero_grad()
        logits = head(features)
        loss = nn.functional.cross_entropy(logits, labels) + 0.01 * head.linear.weight.square().sum()
        loss.backward()
        return loss

    optimizer.step(closure)
    return head.eval()


def model_input(windows, offsets, mean, std):
    frames = windows.index_select(1, offsets).permute(0, 4, 1, 2, 3)
    frames = frames.contiguous(memory_format=torch.channels_last_3d).float().div_(255)
    return frames.sub_(mean).div_(std)


def device_info(device):
    info = {
        "platform": platform.platform(),
        "python": platform.python_version(),
        "torch": torch.__version__,
        "torchvision": vision_version,
        "cuda_runtime": torch.version.cuda,
        "cudnn": torch.backends.cudnn.version(),
        "opencv": cv2.__version__,
        "numpy": np.__version__,
        "device": str(device),
    }
    if device.type == "cuda":
        props = torch.cuda.get_device_properties(device)
        info.update(gpu=props.name, vram_mib=props.total_memory / 1024**2)
        cmd = ["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"]
        try:
            info["driver"] = subprocess.check_output(cmd, text=True).strip()
        except (FileNotFoundError, subprocess.CalledProcessError):
            info["driver"] = None
    return info


def write_csv(path, rows):
    with path.open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def count_macs(model, example):
    counts = []

    def count(module, args, output):
        if isinstance(module, nn.Conv3d):
            kernel_weights = module.weight[0].numel()
        else:
            kernel_weights = module.in_features
        counts.append(output.numel() * kernel_weights)

    handles = [module.register_forward_hook(count) for module in model.modules()
               if isinstance(module, (nn.Conv3d, nn.Linear))]
    try:
        model(example)
    finally:
        for handle in handles:
            handle.remove()
    return sum(counts)


@torch.inference_mode()
def benchmark(model, example, repeats, device):
    use_cuda = device.type == "cuda"
    with torch.autocast(device_type=device.type, enabled=use_cuda, dtype=torch.float16):
        macs = count_macs(model, example)
        for _ in range(20):
            model(example)
        if use_cuda:
            torch.cuda.synchronize(device)
            torch.cuda.reset_peak_memory_stats(device)
            events = [torch.cuda.Event(enable_timing=True) for _ in range(repeats + 1)]
            events[0].record()
            for event in events[1:]:
                model(example)
                event.record()
            events[-1].synchronize()
            durations = [start.elapsed_time(end) for start, end in zip(events, events[1:])]
            peak = torch.cuda.max_memory_allocated(device) / 1024**2
        else:
            durations = []
            for _ in range(repeats):
                start = time.perf_counter()
                model(example)
                durations.append(1000 * (time.perf_counter() - start))
            peak = None
    median = float(np.median(durations))
    return {
        "gmacs": macs / 1e9,
        "gflops": 2 * macs / 1e9,
        "median_ms": median,
        "p95_ms": float(np.percentile(durations, 95)),
        "clips_per_second": 1000 / median,
        "fps": example.shape[2] * 1000 / median,
        "inference_peak_mib": peak,
    }, durations


def run(args):
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.set_num_threads(2)
    cv2.setNumThreads(1)
    device = torch.device(args.device or ("cuda" if torch.cuda.is_available() else "cpu"))
    torch.backends.cudnn.benchmark = False

    args.out.mkdir(parents=True, exist_ok=True)
    manifest = args.data / "manifest.csv"
    with manifest.open(newline="") as file:
        records = list(csv.DictReader(file))
    labels = torch.tensor([CLASS_TO_ID[row["class"]] for row in records])
    train = torch.tensor([row["split"] == "train" for row in records])
    test = ~train
    info = device_info(device)
    info.update(seed=args.seed, batch_size=args.batch_size, workers=args.workers,
                benchmark_repeats=args.repeats, precision="FP16 autocast" if device.type == "cuda" else "FP32",
                manifest_sha256=hashlib.sha256(manifest.read_bytes()).hexdigest(),
                weights={name: weights.url for name, (_, weights) in MODELS.items()})
    (args.out / "environment.json").write_text(json.dumps(info, indent=2) + "\n")

    models = {}
    for name, (builder, weights) in MODELS.items():
        model = builder(weights=weights).eval().requires_grad_(False)
        model.fc = nn.Identity()
        models[name] = model.to(device, memory_format=torch.channels_last_3d)
    preset = next(iter(MODELS.values()))[1].transforms()
    mean = torch.tensor(preset.mean, device=device).view(1, 3, 1, 1, 1)
    std = torch.tensor(preset.std, device=device).view(1, 3, 1, 1, 1)
    offsets = {key: torch.as_tensor(clip_indices(WINDOW, *key), device=device) for key in CONDITIONS}

    stream = DataLoader(Clips(args.data / "videos", records), batch_size=args.batch_size,
                        num_workers=args.workers, pin_memory=device.type == "cuda",
                        multiprocessing_context="spawn" if args.workers else None)
    cache = {(name, *key): torch.empty(len(records), 512) for name in models for key in CONDITIONS}
    io_rows = []
    real_window = None
    start = time.perf_counter()
    with torch.inference_mode():
        for batch, (indices, windows, fps, lengths, decode, preprocess) in enumerate(stream):
            windows = windows.to(device, non_blocking=True)
            if real_window is None:
                real_window = windows[:1].clone()
            for key in CONDITIONS:
                inputs = model_input(windows, offsets[key], mean, std)
                with torch.autocast(device_type=device.type, enabled=device.type == "cuda", dtype=torch.float16):
                    for name, model in models.items():
                        cache[(name, *key)][indices] = model(inputs).float().cpu()
            for index, rate, length, decoded, prepared in zip(indices.tolist(), fps.tolist(), lengths.tolist(),
                                                              decode.tolist(), preprocess.tolist()):
                io_rows.append({"video": records[index]["video"], "source_fps": rate,
                                "source_frames": length, "decode_ms": decoded * 1000,
                                "resize_crop_ms": prepared * 1000})
            if batch % 10 == 0 or batch == len(stream) - 1:
                print(f"Extracted {len(io_rows)}/{len(records)} videos in {time.perf_counter() - start:.1f} s",
                      flush=True)
    info["feature_extraction_seconds"] = time.perf_counter() - start
    (args.out / "environment.json").write_text(json.dumps(info, indent=2) + "\n")
    write_csv(args.out / "io.csv", io_rows)

    fit_results = {}
    predictions = []
    for (name, frames, stride), features in cache.items():
        head = fit_head(features[train], labels[train])
        with torch.no_grad():
            logits = head(features)
        correct = logits.argmax(1) == labels
        fit_results[(name, frames, stride)] = (head, int(correct[train].sum()), int(correct[test].sum()))
        for i, record in enumerate(records):
            if record["split"] != "test":
                continue
            predicted = int(logits[i].argmax())
            predictions.append({
                "model": name, "frames": frames, "stride": stride, "video": record["video"],
                "actual": record["class"], "predicted": CLASSES[predicted],
                "confidence": float(logits[i].softmax(0)[predicted]),
            })
    write_csv(args.out / "predictions.csv", predictions)

    # Store only one backbone on GPU at a time for isolated inference VRAM measurements.
    for model in models.values():
        model.cpu()
    if device.type == "cuda":
        torch.cuda.empty_cache()
    results = []
    timings = []
    n_train, n_test = int(train.sum()), int(test.sum())
    for name, model in models.items():
        model.to(device, memory_format=torch.channels_last_3d)
        for frames, stride in CONDITIONS:
            head, train_count, test_count = fit_results[(name, frames, stride)]
            joint = nn.Sequential(model, head.to(device)).eval()
            inputs = model_input(real_window, offsets[(frames, stride)], mean, std)
            profile, durations = benchmark(joint, inputs, args.repeats, device)
            row = {"model": name, "frames": frames, "stride": stride, "span_frames": 1 + (frames - 1) * stride,
                   "train_correct": train_count, "train_total": n_train, "test_correct": test_count,
                   "test_total": n_test, "train_top1_pct": 100 * train_count / n_train,
                   "test_top1_pct": 100 * test_count / n_test,
                   "parameters": sum(parameter.numel() for parameter in joint.parameters()), **profile}
            results.append(row)
            for i, value in enumerate(durations):
                timings.append({"model": name, "frames": frames, "stride": stride,
                                "iteration": i + 1, "forward_ms": value})
            print(f"{name:12} T={frames:2} S={stride} Top-1 {row['test_top1_pct']:6.2f}% "
                  f"{row['gflops']:6.2f} GFLOPs {row['fps']:7.1f} FPS", flush=True)
        model.cpu()
    write_csv(args.out / "ablation.csv", results)
    write_csv(args.out / "latency.csv", timings)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data"))
    parser.add_argument("--out", type=Path, default=Path("results"))
    parser.add_argument("--device", choices=("cuda", "cpu"))
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--workers", type=int, default=3)
    parser.add_argument("--repeats", type=int, default=60)
    parser.add_argument("--seed", type=int, default=5152)
    run(parser.parse_args())


if __name__ == "__main__":
    main()
