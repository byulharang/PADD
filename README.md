<h1 align="center">Physics-Aware Deepfake Detection via Distance–Speech Consistency</h1>

<p align="center">
  <strong>INTERSPEECH 2026</strong> &nbsp;·&nbsp; KAIST &amp; POSTECH<br>
  <a href="https://byulharang.github.io/">Kyeongrae Kim</a> &nbsp;·&nbsp; Kim Sung-Bin &nbsp;·&nbsp; Oh Hyun-Bin &nbsp;·&nbsp; Tae-Hyun Oh<sup>†</sup><br>
  <sup>†</sup> Corresponding author
</p>

<p align="center">
  <a href="https://www.isca-archive.org/interspeech_2026/kim26m_interspeech.pdf"><strong>Paper</strong></a> &nbsp; / &nbsp;
  <a href="https://arxiv.org/abs/2610.18485"><strong>arXiv</strong></a> &nbsp; / &nbsp;
  <a href="https://byulharang.github.io/PADD/"><strong>Project page</strong></a> &nbsp; / &nbsp;
  <a href="assets/poster.pdf"><strong>Poster (corrected)</strong></a>
</p>

<h2 align="center"><strong>Does the speaker sound louder as they move closer to the camera?</strong></h2>

![Figure 3. Relative distance, signal-to-noise ratio and speech clarity over time in authentic and deepfake videos](assets/qualitative.png)

**Finding.** In the real video (left), the signal-to-noise ratio (SNR) and speech clarity (C₅₀) rise as the speaker moves closer. In the deepfake (right), SNR falls and clarity fluctuates despite a similar approach.

We explore how the consistency between speaker distance and speech acoustics can help detect deepfakes when occlusion makes lip-sync cues unreliable.

![PADD combines face depth and separated audio into distance-conditioned statistics for a small classifier](assets/method.png)

[Quick start](#quick-start) · [Video inference](code/README.md) · [Benchmark](benchmark/README.md) · [Results](results/README.md) · [Ablations](results/ablation/README.md) · [Citation](#citation)

## Quick start

Evaluate the bundled classifier on precomputed features with Python 3.11 and a CPU. The command works offline after installation. Run from the repository root.

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python code/padd.py
```

```text
df24_test: 173/180 complete rows
rw_test: 329/329 complete rows
df24_test ROC-AUC = 0.7281
rw_test ROC-AUC = 0.6731
```

> **Which run is this?** The bundled weights come from a separate 300 ms run. The paper reports 0.7329 on DF24 and 0.6510 on RW. See [coverage and run differences](results/README.md#what-the-released-model-computes) before comparing results.

### Score your own video

Complete the [video setup](code/README.md#video-setup) once to install the visual and audio models. Then run the following command with a single-speaker clip.

```bash
python code/padd.py --video clip.mp4 --retina checkpoints/Resnet50_Final.pth --output outputs/clip.csv
```

The output includes the measured statistics, `padd_logit` and `fake_score`. A higher score indicates stronger evidence for the fake class. Close microphones, rapidly changing background noise and unreliable face or depth estimates can weaken this cue.

### Configuration

| Component | Setting |
|:---|:---|
| Video | RetinaFace, 2D facial landmarks, MiDaS Small |
| Audio | SAM Audio Base with the prompt `speech`, 16 kHz analysis, 300 ms windows |
| Features | Variance and entropy of C₅₀ and SNR across up to 10 distance quantiles, plus the SNR-to-C₅₀ variance ratio |
| Classifier | Robust scaling, 5 inputs → 8 sigmoid units → 1 fake score |
| Archived training | L-BFGS, α = 1.0 |

[Use pre-separated audio or train a new head](code/README.md) · [Score a feature CSV](benchmark/README.md#csv-schema)

## Paper results

ROC-AUC from Tables 1 and 2. Bold marks the best reported score in each column.

| Method | DF-Dynamic | DF24 | RW |
|:---|---:|---:|---:|
| SpeechForensics | 0.5096 | 0.6957 | 0.7819 |
| AuViRe | 0.5517 | 0.6890 | 0.6430 |
| **PADD** | **0.7449** | 0.7329 | 0.6510 |
| PADD + SpeechForensics | — | 0.7786 | **0.7971** |
| PADD + AuViRe | — | **0.7797** | 0.6634 |

On DF-Dynamic, PADD achieves 0.7449 ROC-AUC across 40 videos with noticeable speaker motion. Averaging PADD and lip-sync scores gives the strongest results on the two full benchmarks. A dash indicates an unreported combination.

- [Tables 1–2 and Figure 3](results/README.md) cover the dynamic subset, the full benchmarks and examples of real and fake speech.
- [Tables 3–4](results/ablation/README.md) report all feature and sound separation ablations, with changes calculated from the reported ROC-AUC values.

## Repository

| Path | Contents |
|:---|:---|
| [code/](code/README.md) | Inference, video feature extraction, classifier training and frozen JSON weights |
| [benchmark/](benchmark/README.md) | Dataset access, split sizes and evaluation features |
| [results/](results/README.md) | Paper tables, qualitative examples and [ablations](results/ablation/README.md) |
| [assets/](assets/) | Figures and poster shared with the [project page](index.html) |

## Citation

```bibtex
@inproceedings{kim2026physics,
  title     = {Physics-Aware Deepfake Detection via Distance--Speech Consistency},
  author    = {Kim, Kyeongrae and Kim, Sung-Bin and Oh, Hyun-Bin and Oh, Tae-Hyun},
  booktitle = {Proc. Interspeech 2026},
  year      = {2026},
  pages     = {2424--2428},
  doi       = {10.21437/Interspeech.2026-1541}
}
```

Code is released under the [MIT license](LICENSE). See [data sources and use](benchmark/README.md#data-sources-and-use) for benchmark terms.

## Note on DF24 data use

The [DF24 data card in effect in January 2026](https://huggingface.co/datasets/nuriachandra/Deepfake-Eval-2024/blob/49555435ccc454d085669d87ace38193d3da02df/README.md) listed generative model training as out of scope and did not specify an evaluation-only restriction for detectors. The [original DF24 paper](https://arxiv.org/pdf/2503.02857v4#page=7) described a 60/40 split for fine-tuning and evaluation. All 300 training videos and 180 test videos in our study matched their [official split assignments](benchmark/README.md#data-sources-and-use).

On [March 1, 2026 (KST)](https://huggingface.co/datasets/nuriachandra/Deepfake-Eval-2024/commit/0ba3d7ad6f78cbbf1f966e379a70741554869277), the dataset maintainers added an evaluation-only restriction to the access form. Under the [current terms](https://huggingface.co/datasets/nuriachandra/Deepfake-Eval-2024), **use DF24 for evaluation only**.
