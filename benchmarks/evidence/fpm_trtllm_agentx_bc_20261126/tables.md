### Captures

| Role | Client seed | Job | Selected passes | B only: train / test | B+C: seed / replay |
| --- | ---: | --- | ---: | ---: | ---: |
| Aggregated | 42 | 6418388 | 249,137 | 124,569 / 124,568 | 124,568 / 124,569 |
| Aggregated | 7 | 6418389 | 249,857 | 124,929 / 124,928 | 124,928 / 124,929 |
| Aggregated | 11 | 6418390 | 272,957 | 136,479 / 136,478 | 136,478 / 136,479 |
| P/D prefill | 42 | 6418391 | 53,346 | 26,673 / 26,673 | 26,673 / 26,673 |
| P/D prefill | 7 | 6418392 | 52,913 | 26,457 / 26,456 | 26,456 / 26,457 |
| P/D prefill | 11 | 6418394 | 54,704 | 27,352 / 27,352 | 27,352 / 27,352 |
| P/D decode | 42 | 6418391 | 392,925 | 196,463 / 196,462 | 196,462 / 196,463 |
| P/D decode | 7 | 6418392 | 429,204 | 214,602 / 214,602 | 214,602 / 214,602 |
| P/D decode | 11 | 6418394 | 406,535 | 203,268 / 203,267 | 203,267 / 203,268 |

### B only: mean / median / 95th-percentile error on the test half

| Role | Pass type | Seed 42 | Seed 7 | Seed 11 | Test passes (seed 42) |
| --- | --- | ---: | ---: | ---: | ---: |
| Aggregated | All | 5.17% / 3.47% / 16.37% | 5.02% / 3.51% / 16.69% | 5.01% / 3.38% / 16.71% | 124,568 |
| Aggregated | Decode-only | 5.24% / 3.50% / 16.46% | 5.06% / 3.53% / 16.73% | 5.05% / 3.39% / 16.78% | 121,802 |
| Aggregated | Mixed | 2.27% / 1.01% / 6.65% | 2.33% / 1.07% / 7.82% | 1.75% / 1.04% / 4.64% | 2,462 |
| Aggregated | Prefill-only | 3.49% / 0.67% / 14.84% | 5.78% / 0.94% / 32.86% | 4.71% / 0.72% / 17.45% | 304 |
| P/D prefill | All | 2.06% / 1.51% / 4.72% | 1.98% / 1.48% / 4.62% | 2.22% / 1.71% / 5.17% | 26,673 |
| P/D decode | All | 4.76% / 3.64% / 16.01% | 5.00% / 3.88% / 16.39% | 4.73% / 3.54% / 15.43% | 196,462 |

### B+C: mean / median / 95th-percentile error on the replayed half

| Role | Client seed | Replayed passes | Labels admitted | Frozen seed | Online, planner rule |
| --- | ---: | ---: | ---: | ---: | ---: |
| Aggregated | 42 | 124,569 | 406 | 5.17% / 3.34% / 17.61% | 6.03% / 3.01% / 20.50% |
| Aggregated | 7 | 124,929 | 387 | 6.22% / 3.39% / 18.99% | 6.38% / 2.93% / 22.56% |
| Aggregated | 11 | 136,479 | 342 | 4.86% / 3.13% / 17.42% | 7.44% / 3.44% / 26.51% |
| P/D prefill | 42 | 26,673 | 419 | 2.13% / 1.49% / 4.80% | 2.22% / 1.52% / 5.18% |
| P/D prefill | 7 | 26,457 | 417 | 2.06% / 1.52% / 4.73% | 2.19% / 1.56% / 5.00% |
| P/D prefill | 11 | 27,352 | 434 | 2.18% / 1.67% / 4.97% | 2.33% / 1.70% / 5.26% |
| P/D decode | 42 | 196,463 | 584 | 4.76% / 3.45% / 15.58% | 6.61% / 4.15% / 21.94% |
| P/D decode | 7 | 214,602 | 598 | 4.70% / 3.53% / 16.03% | 6.64% / 3.86% / 22.97% |
| P/D decode | 11 | 203,268 | 585 | 4.72% / 3.48% / 15.85% | 5.89% / 3.83% / 19.38% |

### B+C by pass type on the aggregated worker

| Client seed | Pass type | Replayed passes | Labels admitted | Frozen seed | Online, planner rule |
| ---: | --- | ---: | ---: | ---: | ---: |
| 42 | Decode-only | 120,712 | 302 | 5.22% / 3.37% / 17.67% | 6.15% / 3.13% / 20.64% |
| 42 | Mixed | 3,721 | 102 | 3.67% / 1.87% / 9.91% | 2.23% / 1.33% / 6.52% |
| 42 | Prefill-only | 136 | 2 | 6.71% / 0.56% / 15.21% | 6.75% / 0.57% / 15.21% |
| 7 | Decode-only | 122,267 | 328 | 6.26% / 3.41% / 19.02% | 6.44% / 2.99% / 22.66% |
| 7 | Mixed | 2,523 | 58 | 4.06% / 1.58% / 10.95% | 3.31% / 1.35% / 9.03% |
| 7 | Prefill-only | 139 | 1 | 10.06% / 1.10% / 52.90% | 10.06% / 1.09% / 52.90% |
| 11 | Decode-only | 134,723 | 300 | 4.87% / 3.15% / 17.47% | 7.48% / 3.48% / 26.58% |
| 11 | Mixed | 1,607 | 37 | 3.82% / 1.51% / 7.09% | 3.76% / 1.41% / 7.14% |
| 11 | Prefill-only | 149 | 5 | 7.89% / 0.76% / 13.38% | 8.08% / 0.78% / 13.96% |

### The planner rule against the control and the diagnostic

| Role | Client seed | Frozen seed | Planner rule | FPM Gym's rule (control) | Planner rule without labels before a publication gap |
| --- | ---: | ---: | ---: | ---: | ---: |
| Aggregated | 42 | 5.17% / 3.34% / 17.61% | 6.03% / 3.01% / 20.50% (406 labels) | 6.76% / 3.59% / 22.77% (411 labels) | 6.04% / 2.94% / 20.68% (340 labels) |
| Aggregated | 7 | 6.22% / 3.39% / 18.99% | 6.38% / 2.93% / 22.56% (387 labels) | 7.19% / 3.35% / 24.79% (394 labels) | not run |
| Aggregated | 11 | 4.86% / 3.13% / 17.42% | 7.44% / 3.44% / 26.51% (342 labels) | 8.53% / 4.07% / 29.71% (351 labels) | not run |
| P/D prefill | 42 | 2.13% / 1.49% / 4.80% | 2.22% / 1.52% / 5.18% (419 labels) | 2.23% / 1.54% / 5.00% (420 labels) | 2.22% / 1.53% / 5.22% (417 labels) |
| P/D prefill | 7 | 2.06% / 1.52% / 4.73% | 2.19% / 1.56% / 5.00% (417 labels) | 2.17% / 1.56% / 4.89% (418 labels) | not run |
| P/D prefill | 11 | 2.18% / 1.67% / 4.97% | 2.33% / 1.70% / 5.26% (434 labels) | 2.49% / 1.71% / 5.22% (435 labels) | not run |
| P/D decode | 42 | 4.76% / 3.45% / 15.58% | 6.61% / 4.15% / 21.94% (584 labels) | 6.83% / 4.21% / 22.06% (636 labels) | 5.25% / 3.53% / 17.73% (314 labels) |
| P/D decode | 7 | 4.70% / 3.53% / 16.03% | 6.64% / 3.86% / 22.97% (598 labels) | 6.48% / 3.82% / 22.49% (635 labels) | 5.47% / 3.21% / 20.46% (414 labels) |
| P/D decode | 11 | 4.72% / 3.48% / 15.85% | 5.89% / 3.83% / 19.38% (585 labels) | 6.00% / 3.81% / 20.24% (621 labels) | 4.73% / 3.28% / 16.54% (346 labels) |

### The planner rule at other tick phases

| Role | Client seed | Tick grid moved by | Labels admitted | Decode-only labels before a publication gap | Decode-only label bias | Frozen seed | Online, planner rule |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Aggregated | 42 | 0 s | 406 | 55 of 302 | +0.0% | 5.17% / 3.34% / 17.61% | 6.03% / 3.01% / 20.50% |
| Aggregated | 42 | 1.25 s | 406 | 52 of 300 | +1.2% | 5.17% / 3.34% / 17.61% | 7.08% / 3.63% / 21.87% |
| Aggregated | 42 | 2.5 s | 404 | 44 of 306 | +1.4% | 5.17% / 3.34% / 17.61% | 6.33% / 3.44% / 20.54% |
| Aggregated | 42 | 3.75 s | 406 | 37 of 312 | +1.6% | 5.17% / 3.34% / 17.61% | 7.03% / 3.68% / 23.10% |
| Aggregated | 7 | 0 s | 387 | 71 of 328 | +0.3% | 6.22% / 3.39% / 18.99% | 6.38% / 2.93% / 22.56% |
| Aggregated | 7 | 1.25 s | 386 | 85 of 316 | +1.0% | 6.22% / 3.39% / 18.99% | 6.12% / 3.11% / 20.40% |
| Aggregated | 7 | 2.5 s | 385 | 88 of 309 | +1.3% | 6.22% / 3.39% / 18.99% | 6.33% / 3.33% / 21.31% |
| Aggregated | 7 | 3.75 s | 385 | 171 of 318 | +4.3% | 6.22% / 3.39% / 18.99% | 9.74% / 4.13% / 28.94% |
| Aggregated | 11 | 0 s | 342 | 157 of 300 | +4.7% | 4.86% / 3.13% / 17.42% | 7.44% / 3.44% / 26.51% |
| Aggregated | 11 | 1.25 s | 339 | 20 of 300 | +1.1% | 4.86% / 3.13% / 17.42% | 5.91% / 2.91% / 22.37% |
| Aggregated | 11 | 2.5 s | 341 | 22 of 300 | +0.2% | 4.86% / 3.13% / 17.42% | 5.43% / 2.84% / 20.56% |
| Aggregated | 11 | 3.75 s | 337 | 15 of 288 | +0.6% | 4.86% / 3.13% / 17.42% | 5.67% / 2.82% / 21.97% |
| P/D decode | 42 | 0 s | 584 | 270 of 584 | +4.1% | 4.76% / 3.45% / 15.58% | 6.61% / 4.15% / 21.94% |
| P/D decode | 42 | 1.25 s | 596 | 257 of 596 | +4.2% | 4.76% / 3.45% / 15.58% | 6.61% / 4.22% / 21.81% |
| P/D decode | 42 | 2.5 s | 586 | 553 of 586 | +4.7% | 4.76% / 3.45% / 15.58% | 6.59% / 4.11% / 21.81% |
| P/D decode | 42 | 3.75 s | 603 | 306 of 603 | +5.1% | 4.76% / 3.45% / 15.58% | 6.65% / 4.30% / 21.40% |

### The labels the planner rule admitted

| Role | Client seed | Pass type | Mean of all passes | Mean of admitted | Label bias | Passes before a publication gap | Admitted labels before a publication gap | Frozen signed error | Online signed error |
| --- | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Aggregated | 42 | mixed | 135.82 ms | 134.77 ms | +0.4% | 6.56% | 11 of 102 | +1.01% | +0.33% |
| Aggregated | 42 | decode-only | 10.34 ms | 10.49 ms | +0.0% | 1.80% | 55 of 302 | -1.08% | +0.08% |
| Aggregated | 7 | mixed | 135.74 ms | 133.06 ms | +0.4% | 9.75% | 16 of 58 | +1.91% | +0.92% |
| Aggregated | 7 | decode-only | 9.55 ms | 9.64 ms | +0.3% | 2.47% | 71 of 328 | -1.81% | +0.67% |
| Aggregated | 11 | mixed | 133.36 ms | 130.51 ms | +1.6% | 4.85% | 3 of 37 | +2.44% | +2.08% |
| Aggregated | 11 | decode-only | 9.18 ms | 9.78 ms | +4.7% | 0.56% | 157 of 300 | -0.03% | +2.85% |
| P/D prefill | 42 | prefill-only | 73.67 ms | 75.47 ms | -0.6% | 0.30% | 2 of 419 | -0.16% | -0.19% |
| P/D prefill | 7 | prefill-only | 73.89 ms | 74.14 ms | -0.2% | 0.32% | 4 of 417 | -0.10% | -0.04% |
| P/D prefill | 11 | prefill-only | 74.40 ms | 75.50 ms | -0.4% | 0.33% | 3 of 434 | +0.22% | +0.20% |
| P/D decode | 42 | decode-only | 11.91 ms | 12.43 ms | +4.1% | 5.73% | 270 of 584 | +0.01% | +2.21% |
| P/D decode | 7 | decode-only | 11.18 ms | 11.76 ms | +3.4% | 4.04% | 184 of 598 | -0.03% | +1.76% |
| P/D decode | 11 | decode-only | 11.58 ms | 12.03 ms | +3.2% | 5.11% | 239 of 585 | +0.67% | +1.46% |

### Gaps in published records during the replays

| Role | Client seed | Gaps under 1 s | Median gap | Records arriving together after one | Pass time of those records | Share of the replay's time | Idle periods of 1 s or more | Their share of the time |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Aggregated | 42 | 2,405 | 115 ms | 6.2 | 91 ms | 16% | 11 | 3% |
| Aggregated | 7 | 3,230 | 115 ms | 5.0 | 66 ms | 22% | 39 | 5% |
| Aggregated | 11 | 811 | 115 ms | 6.9 | 100 ms | 7% | 24 | 6% |
| P/D prefill | 42 | 79 | 125 ms | 1.6 | 155 ms | 1% | 1 | 3% |
| P/D prefill | 7 | 83 | 240 ms | 1.8 | 188 ms | 1% | 1 | 3% |
| P/D prefill | 11 | 90 | 240 ms | 1.7 | 192 ms | 1% | 1 | 4% |
| P/D decode | 42 | 11,107 | 115 ms | 7.0 | 87 ms | 40% | 144 | 13% |
| P/D decode | 7 | 8,558 | 115 ms | 7.1 | 86 ms | 31% | 119 | 10% |
| P/D decode | 11 | 10,262 | 115 ms | 7.1 | 87 ms | 38% | 115 | 11% |

### Guide step 5 as written: the B-only model updated from a later job

| Role | Later job's passes | Labels admitted | Frozen B-only model | Online, planner rule |
| --- | ---: | ---: | ---: | ---: |
| Aggregated | 272,957 | 697 | 5.02% / 3.31% / 17.43% | 5.57% / 2.77% / 21.27% |
| P/D prefill | 54,704 | 912 | 2.32% / 1.72% / 5.75% | 2.42% / 1.78% / 6.06% |
| P/D decode | 406,535 | 1,109 | 5.41% / 3.79% / 19.15% | 5.75% / 3.59% / 20.50% |

### The same procedure on the SGLang P/D example (job 5520049)

| Role | B only (test passes) | B+C frozen seed | B+C online, planner rule | Frozen / online signed error |
| --- | ---: | ---: | ---: | ---: |
| P/D prefill | 3.88% / 2.96% / 10.51% (10,127) | 3.31% / 2.83% / 6.85% | 3.32% / 2.74% / 7.05% | +1.42% / +1.14% |
| P/D decode | 3.13% / 2.58% / 7.58% (305,795) | 4.98% / 4.33% / 11.11% | 4.39% / 3.58% / 10.51% | +3.61% / +2.14% |
