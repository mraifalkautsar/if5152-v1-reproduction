# IF5152 Stream 1, V1 · Factorized 3D CNNs

This project checks whether the architecture and clip-length trends in Table 2 of Tran et al. (CVPR 2018) carry over to a six-class UCF101 transfer task. It compares R3D-18, MC3-18, and R(2+1)D-18 across 8 and 16 frames at input sampling strides 1 and 2. The [report](report.pdf) includes all twelve settings, the paper comparison, and a CUDA memory stress test. [Tran et al., CVPR 2018](https://openaccess.thecvf.com/content_cvpr_2018/html/Tran_A_Closer_Look_CVPR_2018_paper.html)

## How the reproduction works

1. **Build a common split.** Read UCF101 recognition split 01 and keep ApplyEyeMakeup, ApplyLipstick, Archery, Basketball, BasketballDunk, and Biking. This yields 576 training and 227 held-out test videos, with disjoint source groups. The downloader fetches only the needed byte ranges from a pinned AVI mirror and records each file's SHA-256. [UCF101](https://www.crcv.ucf.edu/data/UCF101/UCF101.htm) · [AVI mirror](https://huggingface.co/datasets/quchenyuan/UCF101-ZIP)
2. **Change temporal coverage.** Decode one center window per video. Resize each frame to 128 × 171, take a 112 × 112 center crop, and apply the Kinetics normalization. Sample every first or second frame. The four settings span 8, 15, 16, and 31 positions in the source video. At a fixed clip length, doubling the sampling stride changes the frames supplied to the model while keeping the input tensor shape and theoretical compute fixed.
3. **Fit the same classifier for every setting.** Load each torchvision Kinetics-400 checkpoint, freeze its backbone, discard the 400-class head, and extract the 512-dimensional pooled embedding. Fit a six-class linear classifier with cross-entropy and L2 regularization using the training embeddings only. Train a separate classifier for each architecture and temporal setting. Predict once per held-out video. [Torchvision 0.23 video ResNets](https://github.com/pytorch/vision/blob/v0.23.0/torchvision/models/video/resnet.py)
4. **Measure accuracy and cost.** Top-1 is the correct fraction of the 227 test clips. GFLOPs count two floating-point operations per convolution or linear-layer multiply–accumulate. FPS is sampled input frames processed per second in a synchronized batch-one forward pass with a clip already on the device. Clips/s, p95 latency, and decoder timing are also saved.
5. **Compare trends with the paper.** Table 2 trains all backbones from scratch on Kinetics. This project tests their transfer to a reduced label space. An FP32 training stress test keeps the paper's 400 outputs, 112 × 112 crops, and per-GPU batch size to verify the local memory limit.

## Reproduce locally

Use Python 3.12 and an NVIDIA GPU driver compatible with CUDA 12.8. The saved run used an RTX 3050 Laptop GPU with 4 GiB. Allow roughly 1 GB of working space for videos and checkpoints, plus space for the Python environment and CUDA wheels.

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python src/prepare.py
python src/audit_decode.py
python -u src/experiment.py --device cuda
python src/analyze.py
python src/stress.py --batch 32 --frames 16
python src/stress.py --batch 32 --frames 8
python src/stress.py --batch 4 --frames 8
python src/stress.py --batch 4 --frames 16
```

If the split archive or videos are already on disk, place `splits.zip` in `data/` and the videos in `data/videos/<class>/<video>.avi` before running `prepare.py`.

## Build the report PDF

Install GNU Make, Pandoc, and XeLaTeX. Run this command from the repository root.

```bash
make report
```

The build uses `report.md` and the saved figures in `results/`. It regenerates `report.pdf` when any of those inputs changes. Use `make -B report` to force a fresh build.

## Run in Colab

Download this private repository as a ZIP. Open [stream1_v1.ipynb](notebooks/stream1_v1.ipynb) in Colab, select a GPU runtime, and upload the repository ZIP when prompted. The notebook installs the pinned dependencies, prepares the six-class split, runs the experiment and decoder audit, and generates the figures. The saved notebook outputs come from the local RTX 3050 run. The paper-batch stress test is enabled through a separate notebook flag because the outcome depends on the allocated GPU.

## Evidence

| Artifact | Contents |
| --- | --- |
| [Ablation](results/ablation.csv) and [latency samples](results/latency.csv) | All architecture and temporal settings, measured runtime, and allocated VRAM |
| [Predictions](results/predictions.csv) and [paired differences](results/paired_differences.csv) | Per-video predictions and class-stratified source-group bootstrap intervals |
| [Subset manifest](results/manifest.csv) and [split summary](results/split_summary.csv) | Exact split membership, source-file hashes, and group counts |
| [Environment](results/environment.json), [experiment log](results/run.log), [stress log](results/stress.log), and [batch-32 retry](results/stress_retry.log) | Runtime versions, GPU settings, and FP32 training-step evidence |
| [Decode audit](results/decode_audit.csv) and [I/O timing](results/io.csv) | Regression check for frame selection and per-video CPU preparation timings |
| [Trade-off plot](results/tradeoffs.png) and [failure examples](results/failure_examples.png) | Accuracy against cost and two cases where temporal sampling changed the prediction |
