"""Build the report tables and figures from measured runs."""
import argparse
import csv
import json
from collections import Counter, defaultdict
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from experiment import CONDITIONS, MODELS, WINDOW, clip_indices, read_video, write_csv
from prepare import CLASSES

COLORS = {"R3D-18": "#0072B2", "MC3-18": "#009E73", "R(2+1)D-18": "#D55E00"}


def read_csv(path):
    with path.open(newline="") as file:
        return list(csv.DictReader(file))


def source_group(video):
    return video.rsplit("_", 1)[0]


def paired_differences(predictions):
    correct = defaultdict(dict)
    for row in predictions:
        key = (row["model"], int(row["frames"]), int(row["stride"]))
        correct[key][row["video"]] = int(row["actual"] == row["predicted"])
    videos = sorted(next(iter(correct.values())))
    if any(set(row) != set(videos) for row in correct.values()):
        raise RuntimeError("Predictions differ in held-out video coverage")
    groups = defaultdict(lambda: defaultdict(list))
    for index, video in enumerate(videos):
        groups[video.split("/", 1)[0]][source_group(video)].append(index)
    rng = np.random.default_rng(5152)
    replicates = 10000
    weights = np.zeros((replicates, len(videos)), dtype=np.int16)
    for category_groups in groups.values():
        draw = rng.integers(len(category_groups), size=(replicates, len(category_groups)))
        for group, indices in enumerate(category_groups.values()):
            weights[:, indices] = (draw == group).sum(axis=1)[:, None]
    sizes = weights.sum(axis=1)

    contrasts = []
    for model in MODELS:
        contrasts.extend(((model, 8, stride), (model, 16, stride)) for stride in (1, 2))
        contrasts.extend(((model, frames, 1), (model, frames, 2)) for frames in (8, 16))
    for frames, stride in CONDITIONS:
        contrasts.extend(((base, frames, stride), ("R(2+1)D-18", frames, stride))
                         for base in ("R3D-18", "MC3-18"))
    rows = []
    for baseline, treatment in contrasts:
        diff = np.array([correct[treatment][path] - correct[baseline][path] for path in videos])
        interval = np.percentile(100 * (weights @ diff) / sizes, [2.5, 97.5])
        rows.append(dict(baseline="/".join(map(str, baseline)), treatment="/".join(map(str, treatment)),
                         delta_pp=100 * diff.mean(), ci_low_pp=float(interval[0]),
                         ci_high_pp=float(interval[1]), recovered=int((diff == 1).sum()),
                         regressed=int((diff == -1).sum())))
    return rows


def plot_tradeoffs(rows, out):
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.5), layout="constrained", sharey=True)
    x_axes = (("gflops", "GFLOPs per clip"), ("fps", "Sampled frames / second"),
              ("clips_per_second", "Clips / second"))
    markers = {8: "o", 16: "^"}
    for index, (ax, (x, label)) in enumerate(zip(axes, x_axes)):
        for model, color in COLORS.items():
            for stride in (1, 2):
                selected = [item for item in rows if item["model"] == model and int(item["stride"]) == stride]
                ys = [float(item["test_top1_pct"]) for item in selected]
                xs = [float(item[x]) for item in selected]
                ax.plot(xs, ys, linestyle="-" if stride == 1 else "--", color=color, alpha=0.65)
                for item, px, py in zip(selected, xs, ys):
                    ax.scatter(px, py, marker=markers[int(item["frames"])], s=54,
                               facecolor=color if stride == 1 else "white", edgecolor=color, zorder=3)
        ax.set_xlabel(label)
        ax.grid(alpha=0.2)
        if index == 0:
            ax.set_ylabel("Held-out Top-1 (%)")
    from matplotlib.lines import Line2D
    handles = [Line2D([], [], color=color, label=name) for name, color in COLORS.items()]
    handles += [Line2D([], [], color="0.25", marker=marker, linestyle="none", label=f"{n} frames")
                for n, marker in markers.items()]
    handles += [Line2D([], [], color="0.25", ls=style, label=f"stride {n}")
                for n, style in ((1, "-"), (2, "--"))]
    fig.legend(handles=handles, loc="outside lower center", ncol=7, frameon=False, fontsize=9)
    fig.savefig(out / "tradeoffs.png", dpi=190)
    plt.close(fig)


def plot_examples(predictions, data, out):
    model = "R(2+1)D-18"
    conditions = [(8, 1), (16, 2)]
    rows_by_condition = [
        {row["video"]: row for row in predictions if row["model"] == model
         and (int(row["frames"]), int(row["stride"])) == key}
        for key in conditions
    ]
    shorter, longer = rows_by_condition

    def correct(row):
        return row["actual"] == row["predicted"]

    recovered = sorted(path for path in shorter if not correct(shorter[path]) and correct(longer[path]))
    regressed = sorted(path for path in shorter if correct(shorter[path]) and not correct(longer[path]))
    paths = recovered[:1] + regressed[:1]
    if not paths:
        paths = sorted(shorter)[:1]
    examples = []
    fig, axes = plt.subplots(len(paths) * 2, 4, figsize=(10, len(paths) * 2.95), squeeze=False)
    fig.subplots_adjust(left=0.24, right=0.985, top=0.97, bottom=0.04, hspace=0.34, wspace=0.07)
    offsets_to_show = (0, 1/3, 2/3, 1)
    for example, path in enumerate(paths):
        frames, _, length, _, _ = read_video(data / "videos" / path)
        center_start = max(0, (length - WINDOW) // 2) - max(0, WINDOW - length) // 2
        for i, (key, selected) in enumerate(zip(conditions, rows_by_condition)):
            row = selected[path]
            examples.append(row)
            offsets = clip_indices(WINDOW, *key)
            axs = axes[2 * example + i]
            label = f"{key[0]} frames · stride {key[1]}\nTrue {row['actual']}\nPred. {row['predicted']}"
            for ax, fraction in zip(axs, offsets_to_show):
                offset = offsets[round(fraction * (key[0] - 1))]
                ax.imshow(frames[offset])
                ax.set_title(f"Frame {int(np.clip(center_start + offset, 0, length - 1))}", fontsize=8)
                ax.set_axis_off()
            axs[0].text(-0.10, 0.55, label, ha="right", va="center", fontsize=9, transform=axs[0].transAxes)
    fig.savefig(out / "failure_examples.png", dpi=170)
    plt.close(fig)
    write_csv(out / "failure_examples.csv", examples)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data"))
    parser.add_argument("--out", type=Path, default=Path("results"))
    args = parser.parse_args()
    predictions = read_csv(args.out / "predictions.csv")
    ablation = read_csv(args.out / "ablation.csv")
    manifest = read_csv(args.data / "manifest.csv")
    io = read_csv(args.out / "io.csv")
    by_split = Counter((row["class"], row["split"]) for row in manifest)
    groups = defaultdict(set)
    for row in manifest:
        groups[(row["class"], row["split"])].add(source_group(row["video"]))
    write_csv(args.out / "split_summary.csv",
              [dict(action=category, train=by_split[(category, "train")], test=by_split[(category, "test")],
                    train_groups=len(groups[(category, "train")]), test_groups=len(groups[(category, "test")]))
               for category in CLASSES])
    write_csv(args.out / "paired_differences.csv", paired_differences(predictions))
    stats = {}
    for column in ("source_fps", "source_frames", "decode_ms", "resize_crop_ms"):
        values = [float(row[column]) for row in io]
        stats[column] = dict(min=min(values), median=float(np.median(values)),
                             p95=float(np.percentile(values, 95)), max=max(values))
    (args.out / "io_summary.json").write_text(json.dumps(stats, indent=2) + "\n")
    plot_tradeoffs(ablation, args.out)
    plot_examples(predictions, args.data, args.out)
    print(f"Analyzed {len(predictions)} held-out predictions across {len(ablation)} configurations.")


if __name__ == "__main__":
    main()
