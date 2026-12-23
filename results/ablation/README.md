# Ablation studies

[Main results](../README.md) · [Paper, page 4](https://www.isca-archive.org/interspeech_2026/kim26m_interspeech.pdf#page=4)

The ROC-AUC values come from the paper. We calculate each Δ by subtracting the full model’s ROC-AUC from the displayed ablation score. The release includes no ablation runs or separate ablation weights.

## Table 3 · Physical features

| Removed from PADD | DF24 | Δ DF24 | RW | Δ RW |
|:---|---:|---:|---:|---:|
| Nothing (full model) | 0.7329 | — | 0.6510 | — |
| SNR variance and entropy | 0.7187 | −0.0142 | 0.6528 | +0.0018 |
| C₅₀ variance and entropy | 0.6160 | −0.1169 | 0.6090 | −0.0420 |
| Both variances | 0.6646 | −0.0683 | 0.6246 | −0.0264 |
| Both entropies | 0.7097 | −0.0232 | 0.6021 | −0.0489 |
| Variance ratio | 0.7136 | −0.0193 | 0.6495 | −0.0015 |

Removing C₅₀ statistics causes the largest drop on DF24. On RW, removing both entropy features has the largest effect. Removing the SNR statistics slightly improves the RW score.

## Table 4 · Sound separation

| Input | DF24 | RW |
|:---|---:|---:|
| With SAM Audio | **0.7329** | **0.6510** |
| Without SAM Audio | 0.5945 | 0.5671 |

Using separated audio improves ROC-AUC by 0.1384 on DF24 and 0.0839 on RW.
