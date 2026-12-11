### B only on the test half: mean / median / 95th-percentile error (passes)

| Role | Pass type | Forward-only GPU label (25 November) | Iteration timer (2 December) |
| --- | --- | ---: | ---: |
| Aggregated | All | 5.17% / 3.47% / 16.37% (124,456) | 5.91% / 4.29% / 16.63% (125,878) |
| Aggregated | Decode-only | 5.24% / 3.50% / 16.46% (121,802) | 5.84% / 4.32% / 16.66% (123,267) |
| Aggregated | Mixed | 2.27% / 1.01% / 6.65% (2,462) | 2.68% / 1.10% / 7.76% (2,431) |
| Aggregated | Prefill-only | 3.21% / 0.56% / 9.91% (192) | 99.84% / 2.51% / 447.32% (180) |
| P/D prefill | All | 2.05% / 1.53% / 4.74% (23,199) | 4.78% / 1.82% / 6.65% (22,959) |
| P/D decode | All | 4.74% / 3.64% / 15.97% (196,345) | 6.16% / 4.91% / 17.12% (195,063) |

### B+C on the replayed half: mean / median / 95th-percentile error

| Role | Model | Forward-only GPU label (25 November) | Iteration timer (2 December) |
| --- | --- | ---: | ---: |
| Aggregated | Frozen seed | 5.32% / 3.50% / 17.43% | 6.26% / 4.95% / 16.87% |
| Aggregated | Online, planner rule | 6.67% / 4.05% / 20.93% | 7.17% / 4.69% / 21.27% |
| Aggregated | Labels admitted / idle ticks | 406 / 10 | 388 / 14 |
| P/D prefill | Frozen seed | 2.07% / 1.50% / 4.73% | 3.79% / 1.73% / 7.88% |
| P/D prefill | Online, planner rule | 2.14% / 1.54% / 5.12% | 3.90% / 1.79% / 7.67% |
| P/D prefill | Labels admitted / idle ticks | 365 / 68 | 364 / 69 |
| P/D decode | Frozen seed | 4.67% / 3.43% / 15.16% | 6.20% / 4.88% / 16.55% |
| P/D decode | Online, planner rule | 6.60% / 4.05% / 22.27% | 7.67% / 5.20% / 22.67% |
| P/D decode | Labels admitted / idle ticks | 558 / 104 | 552 / 67 |

### Passes that follow an idle period, in the selected passes

| Role | Label | Selected passes | After an idle period | Label of 1 s or more | Longest label | Share of all label time | Median label: after idle / other |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Aggregated | Forward-only GPU | 248,913 | 50 | 1 | 1.07 s | 0.24% | 132.8 ms / 8.89 ms |
| Aggregated | Iteration timer | 251,758 | 49 | 47 | 10.22 s | 4.79% | 1850.1 ms / 9.52 ms |
| P/D prefill | Forward-only GPU | 46,398 | 195 | 0 | 0.32 s | 0.54% | 74.1 ms / 69.86 ms |
| P/D prefill | Iteration timer | 45,918 | 189 | 184 | 226.80 s | 27.14% | 3234.5 ms / 74.09 ms |
| P/D decode | Forward-only GPU | 392,690 | 32 | 0 | 0.01 s | 0.01% | 10.9 ms / 11.22 ms |
| P/D decode | Iteration timer | 390,127 | 33 | 0 | 0.03 s | 0.01% | 16.7 ms / 12.22 ms |

### B only, passes after an idle period and all other passes: mean / median / 95th percentile (passes)

| Role | Label | After an idle period | All other passes |
| --- | --- | ---: | ---: |
| Aggregated | Forward-only GPU | 5.86% / 3.46% / 11.90% (21) | 5.17% / 3.47% / 16.37% (124,435) |
| Aggregated | Iteration timer | 59.83% / 79.98% / 94.36% (21) | 5.90% / 4.29% / 16.62% (125,857) |
| P/D prefill | Forward-only GPU | 4.63% / 2.80% / 8.26% (98) | 2.04% / 1.53% / 4.73% (23,101) |
| P/D prefill | Iteration timer | 78.06% / 85.17% / 99.59% (97) | 4.47% / 1.81% / 6.41% (22,862) |
| P/D decode | Forward-only GPU | 22.22% / 20.96% / 31.93% (18) | 4.73% / 3.64% / 15.96% (196,327) |
| P/D decode | Iteration timer | 43.39% / 41.07% / 57.60% (13) | 6.16% / 4.91% / 17.11% (195,050) |

### Aggregated worker, prefill-only passes of the B-only test half (passes)

| Label | After an idle period | All other prefill-only passes |
| --- | ---: | ---: |
| Forward-only GPU | 5.86% / 3.46% / 11.90% (21) | 2.88% / 0.52% / 9.84% (171) |
| Iteration timer | 59.83% / 79.98% / 94.36% (21) | 105.12% / 1.95% / 543.90% (159) |
