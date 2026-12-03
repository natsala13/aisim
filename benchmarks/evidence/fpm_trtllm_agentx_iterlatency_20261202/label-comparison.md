### B only on the test half: mean / median / 95th-percentile error (passes)

| Role | Pass type | Forward-only GPU label (25 November) | Iteration timer (2 December) |
| --- | --- | ---: | ---: |
| Aggregated | All | 5.17% / 3.47% / 16.37% (124,568) | 6.01% / 4.29% / 16.64% (125,990) |
| Aggregated | Decode-only | 5.24% / 3.50% / 16.46% (121,802) | 5.84% / 4.32% / 16.66% (123,267) |
| Aggregated | Mixed | 2.27% / 1.01% / 6.65% (2,462) | 2.68% / 1.10% / 7.76% (2,431) |
| Aggregated | Prefill-only | 3.49% / 0.67% / 14.84% (304) | 105.28% / 0.94% / 659.33% (292) |
| P/D prefill | All | 2.06% / 1.51% / 4.72% (26,673) | 6.27% / 1.88% / 6.97% (26,433) |
| P/D decode | All | 4.76% / 3.64% / 16.01% (196,462) | 6.19% / 4.87% / 17.16% (195,181) |

### B+C on the replayed half: mean / median / 95th-percentile error

| Role | Model | Forward-only GPU label (25 November) | Iteration timer (2 December) |
| --- | --- | ---: | ---: |
| Aggregated | Frozen seed | 5.17% / 3.34% / 17.61% | 6.42% / 5.05% / 16.75% |
| Aggregated | Online, planner rule | 6.03% / 3.01% / 20.50% | 7.74% / 4.93% / 23.10% |
| Aggregated | Labels admitted / idle ticks | 406 / 10 | 391 / 12 |
| P/D prefill | Frozen seed | 2.13% / 1.49% / 4.80% | 3.78% / 1.74% / 7.30% |
| P/D prefill | Online, planner rule | 2.22% / 1.52% / 5.18% | 3.57% / 1.82% / 7.44% |
| P/D prefill | Labels admitted / idle ticks | 419 / 12 | 418 / 12 |
| P/D decode | Frozen seed | 4.76% / 3.45% / 15.58% | 6.22% / 4.84% / 16.61% |
| P/D decode | Online, planner rule | 6.61% / 4.15% / 21.94% | 7.49% / 5.19% / 22.67% |
| P/D decode | Labels admitted / idle ticks | 584 / 61 | 578 / 41 |

### Passes that follow an idle period, in the selected passes

| Role | Label | Selected passes | After an idle period | Label of 1 s or more | Longest label | Share of all label time | Median label: after idle / other |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Aggregated | Forward-only GPU | 249,137 | 52 | 2 | 1.11 s | 0.28% | 134.6 ms / 8.89 ms |
| Aggregated | Iteration timer | 251,982 | 50 | 48 | 278.34 s | 11.93% | 1851.1 ms / 9.53 ms |
| P/D prefill | Forward-only GPU | 53,346 | 199 | 0 | 0.32 s | 0.48% | 74.3 ms / 69.87 ms |
| P/D prefill | Iteration timer | 52,867 | 193 | 188 | 286.42 s | 30.89% | 3294.7 ms / 73.97 ms |
| P/D decode | Forward-only GPU | 392,925 | 242 | 0 | 0.01 s | 0.06% | 11.2 ms / 11.22 ms |
| P/D decode | Iteration timer | 390,362 | 244 | 0 | 0.03 s | 0.09% | 16.1 ms / 12.22 ms |

### B only, passes after an idle period and all other passes: mean / median / 95th percentile (passes)

| Role | Label | After an idle period | All other passes |
| --- | --- | ---: | ---: |
| Aggregated | Forward-only GPU | 10.69% / 4.76% / 28.31% (22) | 5.17% / 3.47% / 16.37% (124,546) |
| Aggregated | Iteration timer | 64.27% / 77.64% / 95.11% (21) | 6.00% / 4.29% / 16.62% (125,969) |
| P/D prefill | Forward-only GPU | 4.92% / 2.87% / 14.24% (99) | 2.05% / 1.51% / 4.70% (26,574) |
| P/D prefill | Iteration timer | 70.48% / 70.31% / 98.35% (92) | 6.04% / 1.87% / 6.74% (26,341) |
| P/D decode | Forward-only GPU | 21.09% / 21.96% / 33.46% (120) | 4.75% / 3.64% / 15.94% (196,342) |
| P/D decode | Iteration timer | 36.64% / 38.99% / 53.41% (115) | 6.17% / 4.87% / 17.10% (195,066) |

### Aggregated worker, prefill-only passes of the B-only test half (passes)

| Label | After an idle period | All other prefill-only passes |
| --- | ---: | ---: |
| Forward-only GPU | 10.69% / 4.76% / 28.31% (22) | 2.93% / 0.62% / 14.29% (282) |
| Iteration timer | 64.27% / 77.64% / 95.11% (21) | 108.46% / 0.89% / 919.24% (271) |
