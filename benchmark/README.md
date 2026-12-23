# Benchmark

[Overview](../README.md) · [Paper results](../results/README.md) · [Run the model](../code/README.md)

The paper evaluates videos collected in the wild. DF24 mixes static and dynamic scenes. RW mostly contains static speakers. DF-Dynamic draws examples from both test sets, so its 40 videos should not be added to the total test count.

| Split | Paper | Archived rows | Complete rows | Real / fake among complete rows |
|:---|---:|---:|---:|---:|
| DF24 train · historical | 300 | 300 | 293 | 18 / 275 |
| [DF24 test](df24_test.csv) | 180 | 180 | 173 | 16 / 157 |
| [RW test](rw_test.csv) | 330 | 329 | 329 | 215 / 114 |
| DF-Dynamic · manually selected for speaker motion | 40 | — | — | — |

The release includes the two evaluation tables only. The archived 300 ms run excluded seven DF24 training rows and seven DF24 test rows with undefined statistics. The test CSV keeps those rows with blank fields. No statistics were imputed. The RW archive contains one fewer row than the paper count. The exact final DF-Dynamic membership could not be verified.

## Data sources and use

- **DF24** · [Deepfake-Eval-2024](https://huggingface.co/datasets/nuriachandra/Deepfake-Eval-2024) by Chandra et al. ([paper](https://arxiv.org/abs/2503.02857)). The original [video metadata](https://huggingface.co/datasets/nuriachandra/Deepfake-Eval-2024/blob/49555435ccc454d085669d87ace38193d3da02df/video-metadata-publish-with-links.csv) assigns each video to a `Finetuning Set`. All 300 DF24 training IDs and 180 test IDs in the archived experiment match their respective `train` and `test` assignments.
    - The [data card in January 2026](https://huggingface.co/datasets/nuriachandra/Deepfake-Eval-2024/blob/49555435ccc454d085669d87ace38193d3da02df/README.md) lists [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/) and identifies generative model training as out of scope.
    - The [28 February 2026 update (UTC)](https://huggingface.co/datasets/nuriachandra/Deepfake-Eval-2024/commit/0ba3d7ad6f78cbbf1f966e379a70741554869277) introduced an evaluation-only condition on the access form. Use this release's DF24 features for evaluation only.
- **RW** · [AuViRe RealWorld](https://github.com/mever-team/auvire#real-world-analysis) by Koutlis and Papadopoulos. Follow the original download instructions to retrieve available media. Source URLs may change.

Each evaluation CSV pairs video filenames and binary labels with derived acoustic statistics. The DF24 table credits the source above and retains its CC BY-SA 4.0 license. Dataset terms and third-party model licenses remain separate from the software license. This repository contains no benchmark video or audio files.

## CSV schema

| Column | Meaning |
|:---|:---|
| `video` | Unique filename or ID |
| `label` | 0 for real, 1 for fake. Omit for unlabeled prediction. |
| `c50_var`, `snr_var` | Mean within-bin variance of C₅₀ and SNR |
| `snr_entropy`, `c50_entropy` | Mean within-bin histogram entropy of SNR and C₅₀ |

The model reads named columns. It derives the fifth feature as `snr_var / (abs(c50_var) + 1e-10)`. Each statistic must be finite and nonnegative. Missing values are excluded with a count.

```bash
python code/padd.py --features benchmark/df24_test.csv --output outputs/df24.csv
```

ROC-AUC is computed only when both labels are present. Without labels, the command returns per-video scores.
