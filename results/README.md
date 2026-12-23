# Results

[Repository](../README.md) · [Benchmark](../benchmark/README.md) · [Tables 3–4](ablation/README.md) · [Paper](https://www.isca-archive.org/interspeech_2026/kim26m_interspeech.pdf)

All scores in Tables 1–4 come from the paper. Higher ROC-AUC is better. PADD denotes the method labeled “Ours”.

## Table 1 · DF-Dynamic

| Method | ROC-AUC |
|:---|---:|
| SpeechForensics | 0.5096 |
| AuViRe | 0.5517 |
| **PADD** | **0.7449** |

On 40 videos selected for noticeable speaker motion, PADD improves over the stronger lip-sync baseline by 0.1932 ROC-AUC.

## Table 2 · In-the-wild benchmarks

| Method | DF24 · in-domain | RW · cross-dataset |
|:---|---:|---:|
| SpeechForensics | 0.6957 | 0.7819 |
| AuViRe | 0.6890 | 0.6430 |
| PADD | 0.7329 | 0.6510 |
| PADD + SpeechForensics | 0.7786 | **0.7971** |
| PADD + AuViRe | **0.7797** | 0.6634 |

The paper trains PADD and fine-tunes both baselines on DF24. Each ensemble averages the scores of two detectors. PADD has the best standalone score on DF24, while SpeechForensics leads on the mostly static RW set.

### Zero scores in the baseline evaluation

We preprocessed the evaluation videos using the respective pipelines provided by SpeechForensics and AuViRe. The archived DF24 predictions contain 70 exact zeros from SpeechForensics and none from AuViRe. We interpreted these cases as a limitation of the detectors and retained the zero scores when computing ROC-AUC. One possible explanation is that the detectors could not extract sufficient visual cues from lip movements.

## Figure 3 · Distance and acoustics over time

![Time traces of distance, SNR and C50 for a real video on the left and a deepfake on the right](../assets/qualitative.png)

In the authentic example, the speaker moves closer and the acoustic measures rise. The deepfake example shows how distance and speech can change inconsistently. These examples illustrate the cue. A single trajectory cannot establish authenticity.

## Tables 3 and 4 · Ablations

The [ablation report](ablation/README.md) covers all five feature removals, the full model, both audio settings and the printed changes in ROC-AUC.
