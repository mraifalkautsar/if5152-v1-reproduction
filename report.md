---
title: "Do factorized 3D CNNs keep their advantage on UCF101?"
subtitle: "IF5152 Deep Learning for Computer Vision · Stream 1, V1"
date: "10 December 2026"
documentclass: article
papersize: a4
geometry: margin=20mm
fontsize: 11pt
colorlinks: true
linkcolor: blue
urlcolor: blue
header-includes:
- \usepackage{microtype}
- \usepackage{float}
- \usepackage{multicol}
- \floatplacement{figure}{H}
- \setlength{\emergencystretch}{3em}
---

# 1. Paper claim and reproduction target

Tran et al. found that an 18-layer residual network with factorized spatial and temporal convolutions outperformed full 3D and mixed-convolution alternatives on Kinetics. This project tests whether the same ordering and the gains from 16-frame inputs carry over to six UCF101 classes when classifiers are fit on top of frozen Kinetics-400 features. R(2+1)D-18 led both 8-frame comparisons. R3D-18 led both 16-frame comparisons and reached 226/227 correct on the widest sampling window. At matched 8-frame input, the factorized model used about the same counted compute as R3D but took 1.58 times as long per forward pass on the local RTX 3050. [1] [Glossary](#glossary)

**Paper reference.** Table 2 compares 18-layer RGB networks trained from scratch on the Kinetics training set and evaluated on its validation set. Figure 4 relates video Top-1 to forward compute. Table 3 reports an 11.8-hour 8-frame R(2+1)D-18 training run on 64 GPUs in parallel, or 755.2 GPU-hours. The paper gives the GPU count for Table 3. It does not specify a GPU model there or explicitly give the Table 2 GPU count. Table 6 provides full-dataset transfer context. Its Kinetics-pretrained RGB R(2+1)D-34 reached 96.8% on UCF101 and 74.5% on HMDB51. [1]

**Table 1. Published Table 2 values on Kinetics validation, in percent.**

| Architecture | 8f Clip@1 | 8f Video@1 | 16f Clip@1 | 16f Video@1 |
|:--|--:|--:|--:|--:|
| R3D-18 | 49.4 | 61.8 | 52.5 | 64.2 |
| MC3-18 | 50.7 | 62.9 | 53.7 | 64.7 |
| R(2+1)D-18 | **52.8** | **64.8** | **56.8** | **68.0** |

**Original protocol.** The paper uses about 240,000 training videos, 1 million sampled clips per epoch, and 45 epochs of synchronous distributed SGD in Caffe2. The batch size is 32 clips per GPU. Its base learning rate is 0.01, with a first-10-epoch warm-up and tenfold drops every ten epochs. Frames are resized to 128 × 171, training crops are 112 × 112, and temporal jitter selects consecutive frames. Video Top-1 averages predictions from ten uniformly spaced center-cropped clips. The archived Facebook Research VMZ repository provides the Caffe2 model family and model zoo. [1, 2]

**Architecture under test.** R3D uses $3\times3\times3$ filters throughout the residual stages. MC3 uses 3D convolutions in the stem and first residual stage, then switches to $1\times3\times3$ convolutions and spatial-only downsampling. R(2+1)D replaces each spatiotemporal operation with a spatial filter followed by a temporal filter, with batch normalization and ReLU between them. Tran et al. chose the intermediate width to approximately match the parameter count of the 3D kernel. Torchvision reuses the first convolution's intermediate width in the second convolution of a residual block. This changes widths at channel transitions and contributes to its 31.5M parameters versus the paper's 33.3M. [1, 3]

\newpage

# 2. How the reproduction works

**Data.** The reproduction uses every clip from six declared UCF101 classes in official recognition split 01. ApplyEyeMakeup and ApplyLipstick share close-up grooming cues, Basketball and BasketballDunk share a sports setting, and Archery and Biking add distinct actions. The subset has 576 training videos in 108 source groups and 227 held-out videos in 42 source groups. The `gXX` group IDs are disjoint between train and test within each class. The recognition archive and all selected AVI files are verified by the split checksum and recorded file hashes. [4, 5]

**Table 2. Official split 01 membership for the six selected classes.**

| Class | Train clips | Test clips | Train groups | Test groups |
|:--|--:|--:|--:|--:|
| ApplyEyeMakeup | 101 | 44 | 18 | 7 |
| ApplyLipstick | 82 | 32 | 18 | 7 |
| Archery | 104 | 41 | 18 | 7 |
| Basketball | 99 | 35 | 18 | 7 |
| BasketballDunk | 94 | 37 | 18 | 7 |
| Biking | 96 | 38 | 18 | 7 |
| **Total** | **576** | **227** | **108** | **42** |

**Frames and temporal stride.** For each video, the loader decodes the central 31-frame window beginning at `floor((video_length − 31)/2)`. It resizes each decoded image with OpenCV bilinear interpolation, takes a 112 × 112 center crop with top and left offsets 8 and 29, converts BGR to RGB, and normalizes RGB values using the checkpoint means and standard deviations. For length $T$ and input stride $s$, the first-to-last span is $1+(T-1)s$ source-frame positions. Within the 31-frame window, the four conditions have spans of 8, 15, 16, and 31 positions. At the median source rate of 25 Hz, the first-to-last elapsed times are 0.28, 0.56, 0.60, and 1.20 s. All 803 videos had at least 35 frames. This stride changes which source frames occupy the $T$ model input slots. The architectural convolution strides remain fixed. [3]

**Fit and evaluate.** Each model loads torchvision 0.23.0's published `KINETICS400_V1` weights. The frozen backbone runs in evaluation mode and returns one 512-dimensional average-pooled feature vector per condition and per video. For each of the twelve settings, a six-way linear head standardizes features with training-set statistics and a standard-deviation floor of 0.05. The head starts at zero and uses full-batch L-BFGS, learning rate 1, strong-Wolfe line search, up to 100 iterations, and cross-entropy plus $0.01\lVert W\rVert^2$. The head is fit only on the 576 training features. Top-1 is the number of correct held-out predictions divided by 227. One centered clip contributes each prediction. The torchvision checkpoints use a separate Kinetics recipe documented with 15 Hz, 16 frames, and five test clips per video. [3]

**Runtime.** The host ran Linux under WSL2, Python 3.12.13, PyTorch 2.8.0+cu128, torchvision 0.23.0+cu128, OpenCV 4.12.0, CUDA runtime 12.8, cuDNN 9.10.2, and NVIDIA driver 581.57. The RTX 3050 Laptop GPU had 4,096 MiB of reported VRAM. Feature extraction used FP16 autocast, an eight-clip batch, three decoder workers, and seed 5152. Head fitting used FP32 on the CPU. The CUDA compiler was absent from the shell path. The experiment used prebuilt kernels without compiling custom CUDA code.

\newpage

# 3. Reproduction results and temporal ablation

**Table 3. Paper Clip@1 and measured UCF101 held-out Top-1, at stride 1.** The numerical differences show the change in protocol and label space. They are descriptive, since the two columns measure different classification tasks.

| Architecture | 8f paper | 8f subset | Gap pp | 16f paper | 16f subset | Gap pp |
|:--|--:|--:|--:|--:|--:|--:|
| R3D-18 | 49.4 | 95.59 | +46.19 | 52.5 | **97.80** | +45.30 |
| MC3-18 | 50.7 | 95.59 | +44.89 | 53.7 | 96.48 | +42.78 |
| R(2+1)D-18 | 52.8 | **97.36** | +44.56 | 56.8 | 96.04 | +39.24 |

At stride 1, R(2+1)D classified four more of the 227 test videos correctly than R3D with 8 frames (+1.76 percentage points, or pp), and four fewer with 16 frames (−1.76 pp). In the paper, R(2+1)D led by 3.4 pp at 8 frames and 4.3 pp at 16 frames.

To estimate how much those gaps depend on which videos we tested, we used a bootstrap. In each draw, we sampled seven test groups per class, allowing groups to repeat. This kept clips from the same source together and gave both models the same clips. The middle 95% of the gaps across 10,000 draws ran from −2.30 to +5.91 pp at 8 frames and from −6.06 to +2.32 pp at 16 frames. Both ranges include a tie and a lead for either model. Each interval applies to one comparison. Across many comparisons, some can appear convincing by chance. The random seed (5152) makes the draws repeatable.

**Table 4. Full 3 × 2 × 2 ablation on UCF101, with batch-one GPU timing.**

| Architecture | Frames | Stride | Correct | Top-1 % | GFLOPs | FPS | ms/clip |
|:--|--:|--:|--:|--:|--:|--:|--:|
| R3D-18 | 8 | 1 | 217 | 95.59 | 40.70 | 1,147 | 6.97 |
| R3D-18 | 8 | 2 | 220 | 96.92 | 40.70 | 1,147 | 6.97 |
| R3D-18 | 16 | 1 | 222 | 97.80 | 81.39 | 1,420 | 11.27 |
| R3D-18 | 16 | 2 | 226 | **99.56** | 81.39 | 1,416 | 11.30 |
| MC3-18 | 8 | 1 | 217 | 95.59 | 43.34 | 1,147 | 6.97 |
| MC3-18 | 8 | 2 | 220 | 96.92 | 43.34 | 1,146 | 6.98 |
| MC3-18 | 16 | 1 | 219 | 96.48 | 86.68 | 1,363 | 11.74 |
| MC3-18 | 16 | 2 | 217 | 95.59 | 86.68 | 1,365 | 11.72 |
| R(2+1)D-18 | 8 | 1 | 221 | 97.36 | 40.52 | 725 | 11.04 |
| R(2+1)D-18 | 8 | 2 | 223 | **98.24** | 40.52 | 726 | 11.02 |
| R(2+1)D-18 | 16 | 1 | 218 | 96.04 | 81.04 | 898 | 17.81 |
| R(2+1)D-18 | 16 | 2 | 219 | 96.48 | 81.04 | 900 | 17.77 |

**Performance measurement.** Layer callbacks count multiply–accumulates (MACs) from the output shapes of convolutions and the linear head. One MAC contributes two FLOPs. Batch normalization, pooling, activation functions, preprocessing, and I/O are outside this count. Each rate comes from the median of 60 CUDA-event forward timings after 20 warm-ups, with a real clip already on the GPU. The benchmark wraps the backbone and head in FP16 autocast and uses a channels-last 3D memory layout. The reported accuracy uses the FP32 head on extracted features. FPS is $T$ divided by seconds per clip. A longer clip can yield more FPS and fewer clips per second because each prediction covers more frames. The repository includes per-forward latency, p95 latency, and peak allocator statistics.

\newpage

# 4. What the ablation reveals

![Accuracy, counted compute, and device-only throughput for the twelve settings. Points with the same architecture and frame count overlap in the compute panel when their accuracies coincide.](results/tradeoffs.png){width=94%}

**Clip length and stride.** At stride 2, increasing length from 8 to 16 frames helped R3D by +2.64 pp (95% interval [+0.43, +5.63]) and reduced R(2+1)D by −1.76 pp (interval [−3.56, −0.42]). MC3 changed by −1.32 pp (interval [−3.51, +0.45]). At fixed length, moving to stride 2 expands temporal coverage at the same counted compute. Its eight-frame accuracy changes were +1.32 pp for R3D, +1.32 pp for MC3, and +0.88 pp for R(2+1)D. The 16-frame stride changes were +1.76, −0.88, and +0.44 pp, respectively. Each fixed-length interval includes or touches zero, so these data give limited evidence for a general stride effect.

**Compute and observed throughput.** The factorized and dense models stay within 0.5% of each other in GFLOPs at each length. Their GPU latency separates by about 58% at matched inputs. Two stages with intermediate batch normalization, activations, and memory traffic can narrow the throughput achievable at a given FLOP count. The run measured whole-model latency and did not attribute time to specific kernels. MC3 has 11.49M six-way parameters, versus 33.17M for R3D, but MC3 keeps the time dimension in later stages and has the highest counted compute here. This result is tied to these torchvision implementations and the tested execution environment. [3]

![Two R(2+1)D-18 errors on ApplyEyeMakeup. Top pair: the longer, wider window corrects the short-window error. Bottom pair: the wider window introduces an error. Four zero-indexed frames are shown per input. The wider window samples different hand positions, and each setting uses its own trained head.](results/failure_examples.png){width=81%}

\newpage

\small
\setlength{\parskip}{2pt plus 1pt}

# 5. Failure analysis

**The paper-scale failure is an activation-memory and throughput constraint.** The controlled probe takes a randomly initialized torchvision R(2+1)D-18 with 400 outputs and executes forward, cross-entropy backward, and SGD at 112 × 112. With FP32, TF32 disabled, and 32 clips of 16 frames, CUDA raised an out-of-memory error during forward, requesting an additional 882 MiB with zero free bytes reported. PyTorch recorded a 10,057 MiB peak allocated under WSL2. This allocator statistic exceeds the device's physical memory and should not be interpreted as resident VRAM. An implausible non-PyTorch usage field in the error string is retained in the raw log only. The same network ran at a microbatch of four (Table 5), which provides a measured basis for estimating local training time.

**Table 5. FP32 full-network stress measurements.** Batch-four medians use five synchronized steps after three warm-ups. The 32-clip, 8-frame retry measures one cold step.

| Frames | Batch | Outcome | Peak allocated MiB | Median step s |
|--:|--:|:--|--:|--:|
| 8 | 4 | Completed | 1,322 | 0.732 |
| 16 | 4 | Completed | 2,273 | 1.477 |
| 8 | 32 | Completed one cold step | 7,863 | 72.504 |
| 16 | 32 | CUDA OOM in forward | 10,057 | — |

An initial eight-step, 32-clip trial at 8 frames was stopped after 240 seconds. The one-step retry confirms that 8 frames can complete under this WSL2 setup, at a latency far above the warmed four-clip step. Warm-up, batch size, and memory behavior differ between these two timings.

The 45-million-clip paper schedule would take roughly 2,288 hours at the measured 8-frame, four-clip rate and 4,617 hours at the 16-frame rate. This is a throughput extrapolation for this single GPU, using device-resident synthetic inputs and omitting data loading and validation. Microbatching also changes batch-normalization statistics. The fact that four clips fit therefore establishes a viable stress test, with the optimization and distributed schedule still far from Table 2.

**Decoder I/O.** Across the 803 videos, sequential decode of the selected window, including reading and advancing past earlier frames, took a median of 15.67 ms per video (p95 33.37 ms). Resizing, cropping, and color conversion took 2.86 ms median (p95 5.38 ms). This CPU work was shared across all twelve feature-extraction settings and measured inside the loader workers. It is excluded from the batch-one forward FPS and cannot be added directly to the measured GPU latency to estimate a pipelined system's throughput.

# 6. AI coding tool audit and interpretation

**AI tool audit.** OpenAI Codex drafted the range-based subset downloader, the torchvision feature extraction and benchmarking code, and the scripts that assemble diagnostics and plots. Its first loader relied on a successful `VideoCapture.set(CAP_PROP_POS_FRAMES, start)` call as proof that it had reached the desired frame. A comparison against sequential decoding checked every ninth manifest entry across the six classes. In 3 of 90 checked videos, the seek and subsequent read both returned success but the target pixels differed from the sequential reference. The failures were one Basketball clip and two Biking clips. Advancing sequentially with `grab()` before decoding the window reduced mismatches to 0 of 90. All reported metrics were regenerated with the corrected loader. For example, the corrected R(2+1)D-18 8-frame stride-1 run yielded 221 correct rather than the draft run's 222. The audit CSV records the clip, target frame, and both comparisons.

**Interpretation.** The matched-compute comparison and the factorized model's lead carry over at 8 frames on this split. The ranking and clip-length benefit depend on the tested architecture at 16 frames. All heads fit their training clips perfectly. The small six-label, single-split task and the use of transferred features limit conclusions about optimization from scratch and generalization across UCF101 splits or full Kinetics. The source-group intervals describe the held-out clips only. They cannot establish which dataset, training recipe, or architecture detail caused the difference from Table 2.

**References**

1. Tran et al. *A Closer Look at Spatiotemporal Convolutions for Action Recognition*, CVPR 2018, §§3–4. [Paper](https://openaccess.thecvf.com/content_cvpr_2018/papers/Tran_A_Closer_Look_CVPR_2018_paper.pdf)
2. Facebook Research. *VMZ: Model Zoo for Video Modeling*. [Official implementation](https://github.com/facebookresearch/VMZ/tree/main/c2)
3. PyTorch. *Torchvision video ResNet implementation and Kinetics-400 weights*, v0.23.0. [Source](https://github.com/pytorch/vision/blob/v0.23.0/torchvision/models/video/resnet.py)
4. Soomro, Zamir, and Shah. *UCF101: A Dataset of 101 Human Actions Classes From Videos in the Wild*, 2012. [Dataset and official splits](https://www.crcv.ucf.edu/data/UCF101/UCF101.htm)
5. UCF101 AVI mirror, revision 04d4e5c. [Archive revision](https://huggingface.co/datasets/quchenyuan/UCF101-ZIP/tree/04d4e5ca1dc93606cb58752b0c08331e598743a4)

\newgeometry{top=17mm,bottom=17mm,left=16mm,right=16mm}
\normalsize

# Glossary

~~~{=latex}
\begingroup
\footnotesize
\setlength{\columnsep}{14pt}
\setlength{\parskip}{1pt plus 1pt}
\setlength{\multicolsep}{4pt plus 1pt}
\begin{multicols}{2}
~~~

**Video and datasets**

**Action recognition and class.** Predicting an action label, such as Archery, from a video.

**Kinetics-400, UCF101, HMDB51.** Action datasets with 400, 101, and 51 classes. This study transfers Kinetics weights to six UCF101 classes.

**Frame, clip, source frame rate.** A frame is one image. A clip is the sequence used for one prediction. Source rate in Hz counts frames per second of video.

**Sampling stride, span, temporal jitter.** Stride is the index step between sampled frames. Eight frames at stride 2 span 15 source positions. Jitter varies where training clips start.

**Split, validation, held-out test set.** A split assigns data to training, validation during development, or final testing. Related clips form *source groups* and stay together in this study.

**Decoding, seeking, preprocessing.** Decoding turns video files into frames. Seeking jumps to a frame index. Preprocessing prepares frames for the model, including cropping the center.

**Bilinear resize, RGB/BGR, normalization.** Bilinear resize estimates new pixels from nearby ones. RGB/BGR specify color channel order. Normalization uses a mean and standard deviation to rescale inputs.

**Models**

**Architecture, CNN, convolution.** Architecture is how layers connect. A convolutional neural network (CNN) slides learned filters, or *kernels*, across positions. A 3D filter spans time, height, and width.

**R3D, MC3, R(2+1)D.** R3D uses joint space-time filters. MC3 switches to spatial filters in later stages. R(2+1)D splits joint filters into spatial then temporal operations. “-18” indicates nominal depth.

**Stem, residual block, stage.** The stem processes the input first. A residual block adds its input via a shortcut. A stage groups blocks at the same scale.

**Channels, downsampling, convolution stride.** Channels are parallel feature maps. Width counts channels. Downsampling shrinks dimensions. Convolution stride sets filter spacing inside the model.

**Activation, ReLU, batch normalization.** Activations are intermediate values. ReLU clips negatives to zero. Batch normalization rescales activations using batch statistics in training and stored statistics in evaluation.

**Parameters, checkpoint, pretraining.** Parameters are learned weights and biases. A checkpoint saves model state. Pretraining learns weights on an earlier task. Training from scratch starts with random weights here.

**Backbone, feature vector, pooling, head.** The backbone extracts features. Average pooling summarizes each final feature map as a number. A linear head maps the resulting vector to class scores.

**Transfer learning and freezing.** Transfer learning reuses a model on another task. Here the backbone's weights stay fixed while the head learns the new labels.

**Training**

**Forward pass, inference, backpropagation.** A forward pass computes scores. Inference predicts from them. Backpropagation computes gradients showing how changes to weights affect loss.

**Loss, cross-entropy, L2 regularization.** Loss measures prediction error. Cross-entropy penalizes low probability for the correct label. L2 regularization adds a cost for large weights.

**Standardization and standard-deviation floor.** Subtract the training mean and divide by the training standard deviation, with a minimum divisor of 0.05 here.

**Batch, microbatch, training step, epoch.** A batch groups examples processed together. A smaller microbatch saves memory. A step updates weights. An epoch groups a set number of training draws.

**SGD, L-BFGS, and line search.** Both optimizers update weights. Stochastic gradient descent (SGD) uses sampled batches. Synchronous distributed SGD combines workers' gradients. L-BFGS uses recent gradients to propose updates. A strong-Wolfe line search checks the loss and slope to choose a step size.

**Learning rate, warm-up, generalization.** Learning rate scales updates. A training warm-up gradually increases it. Generalization measures performance on unseen data. Overfitting is strong training performance that fails to carry over.

**Evaluation and benchmarking**

**Ablation, stress test.** An ablation varies specific factors, here clip length and stride. A stress test probes a system limit, here training memory.

**Top-1, Clip@1, Video@1, pp.** Top-1 is the share of highest-scoring labels that are correct. Clip@1 scores individual clips. Video@1 scores each whole video. From 95% to 97% is two percentage points (pp).

**MAC, FLOP, GMAC, GFLOPs.** Multiply–accumulate (MAC) means `sum += weight * value`. We count the multiplication and addition as two floating-point operations (FLOPs). GMAC and GFLOPs count billions of MACs and FLOPs per clip, respectively. At fixed model and clip shape, sampling stride leaves the count unchanged.

**Latency, p95, FPS, clips/s.** Latency is time per prediction. P95 is the value at or below which 95% of times fall. Throughput is work per second. FPS counts frames processed per second. Clips/s counts predictions per second.

**Paired bootstrap, interval, seed.** Draw test groups with repeats and score both models on each draw. The middle 95% of gaps gives the interval. The seed makes the draws repeatable. Many comparisons increase the chance of a misleading gap.

**GPU timing and warm-up.** CUDA events time GPU work. Synchronization waits for work to finish. Warm-up runs precede timing. A cold step runs before warm-up.

**Hardware and software**

**GPU, VRAM, OOM, peak allocation.** A GPU processes many calculations in parallel. VRAM is GPU memory. OOM means a memory allocation failed. Peak allocated MiB is the highest PyTorch-tracked allocation total in units of $2^{20}$ bytes.

**FP32, FP16, TF32, autocast.** FP32 and FP16 use 32 and 16 bits. TF32 accelerates selected FP32 calculations at reduced precision. Autocast selects precision per operation.

**CUDA, cuDNN, WSL2.** CUDA supports computing on NVIDIA GPUs. cuDNN provides neural network operations. WSL2 ran the Linux environment on Windows.

**PyTorch, torchvision, Caffe2, OpenCV.** PyTorch and Caffe2 are deep learning frameworks. Torchvision provides models. OpenCV decodes and resizes video here.

**Tensor, channels-last, I/O.** A tensor is a multidimensional array. Channels-last stores a position's channels together. Video I/O covers file reads. Decoder workers prepare frames in parallel.

**GPU kernel, synthetic input, extrapolation.** A GPU kernel runs a routine on the GPU. Synthetic inputs are generated for testing. Extrapolation projects a measured rate onto a larger workload.

~~~{=latex}
\end{multicols}
\endgroup
~~~
