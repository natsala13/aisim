Label: `wall_time = iterLatencyMS / 1000`. Scoring root: `selfservice-iterlatency`.

### Captures

| Role | Client seed | Job | Selected passes | B only: train / test | B+C: seed / replay |
| --- | ---: | --- | ---: | ---: | ---: |
| Aggregated | 42 | 6762899 | 251,982 | 125,992 / 125,990 | 125,991 / 125,991 |
| P/D prefill | 42 | 6762900 | 52,867 | 26,434 / 26,433 | 26,433 / 26,434 |
| P/D decode | 42 | 6762900 | 390,362 | 195,181 / 195,181 | 195,181 / 195,181 |

### B only: mean / median / 95th-percentile error on the test half

| Role | Pass type | Seed 42 | Test passes (seed 42) |
| --- | --- | ---: | ---: |
| Aggregated | All | 6.01% / 4.29% / 16.64% | 125,990 |
| Aggregated | Decode-only | 5.84% / 4.32% / 16.66% | 123,267 |
| Aggregated | Mixed | 2.68% / 1.10% / 7.76% | 2,431 |
| Aggregated | Prefill-only | 105.28% / 0.94% / 659.33% | 292 |
| P/D prefill | All | 6.27% / 1.88% / 6.97% | 26,433 |
| P/D decode | All | 6.19% / 4.87% / 17.16% | 195,181 |

### B+C: mean / median / 95th-percentile error on the replayed half

| Role | Client seed | Replayed passes | Labels admitted | Frozen seed | Online, planner rule |
| --- | ---: | ---: | ---: | ---: | ---: |
| Aggregated | 42 | 125,991 | 391 | 6.42% / 5.05% / 16.75% | 7.74% / 4.93% / 23.10% |
| P/D prefill | 42 | 26,434 | 418 | 3.78% / 1.74% / 7.30% | 3.57% / 1.82% / 7.44% |
| P/D decode | 42 | 195,181 | 578 | 6.22% / 4.84% / 16.61% | 7.49% / 5.19% / 22.67% |

### B+C by pass type on the aggregated worker

| Client seed | Pass type | Replayed passes | Labels admitted | Frozen seed | Online, planner rule |
| ---: | --- | ---: | ---: | ---: | ---: |
| 42 | Decode-only | 122,494 | 298 | 6.38% / 5.11% / 16.87% | 7.74% / 5.13% / 23.24% |
| 42 | Mixed | 3,377 | 92 | 2.27% / 1.48% / 6.90% | 2.15% / 1.40% / 6.55% |
| 42 | Prefill-only | 120 | 1 | 165.16% / 0.74% / 141.46% | 164.86% / 0.76% / 136.25% |

In the two tables below a publication gap is found by subtracting the next pass's label from the time
between two records. On aggregated and prefill workers this label includes the wait for a request,
so a gap that ends an idle period is not counted there. The idle columns use record spacing alone.

### The labels the planner rule admitted

| Role | Client seed | Pass type | Mean of all passes | Mean of admitted | Label bias | Passes before a publication gap | Admitted labels before a publication gap | Frozen signed error | Online signed error |
| --- | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Aggregated | 42 | mixed | 137.95 ms | 135.38 ms | +0.0% | 7.08% | 11 of 92 | -0.71% | -0.22% |
| Aggregated | 42 | decode-only | 10.71 ms | 11.02 ms | +1.4% | 1.42% | 32 of 298 | +0.68% | +2.17% |
| P/D prefill | 42 | prefill-only | 80.43 ms | 79.17 ms | -5.4% | 0.20% | 2 of 418 | +1.24% | +0.86% |
| P/D decode | 42 | decode-only | 13.04 ms | 13.62 ms | +4.1% | 5.81% | 282 of 578 | +0.45% | +1.74% |

### Gaps in published records during the replays

| Role | Client seed | Gaps under 1 s | Median gap | Records arriving together after one | Pass time of those records | Share of the replay's time | Idle periods of 1 s or more | Their share of the time |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Aggregated | 42 | 1,966 | 116 ms | 6.6 | 105 ms | 14% | 12 | 4% |
| P/D prefill | 42 | 54 | 240 ms | 1.7 | 217 ms | 1% | 1 | 3% |
| P/D decode | 42 | 11,227 | 115 ms | 7.1 | 97 ms | 42% | 111 | 10% |

### Passes that follow an idle period

A pass follows an idle period when the record directly before it in the worker's trace is an idle record.
Every pass is kept and scored; this section only counts them and scores them apart.

| Role | Client seed | Selected passes | After an idle period | Label of 1 s or more | Label of 5 s or more | Longest label | Their share of all label time | Median label: after idle / other |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Aggregated | 42 | 251,982 | 50 | 48 | 12 | 278.3 s | 11.9% | 1851 ms / 9.5 ms |
| P/D prefill | 42 | 52,867 | 193 | 188 | 64 | 286.4 s | 30.9% | 3295 ms / 74.0 ms |
| P/D decode | 42 | 390,362 | 244 | 0 | 0 | 27 ms | 0.1% | 16 ms / 12.2 ms |

### Error after an idle period and on all other passes: mean / median / 95th percentile (passes)

| Role | Client seed | Result | Passes after an idle period | All other passes |
| --- | ---: | --- | ---: | ---: |
| Aggregated | 42 | B only, test half | 64.27% / 77.64% / 95.11% (21) | 6.00% / 4.29% / 16.62% (125,969) |
| Aggregated | 42 | B+C, frozen seed | 92.07% / 91.99% / 97.42% (12) | 6.41% / 5.04% / 16.74% (125,979) |
| Aggregated | 42 | B+C, online | 92.09% / 91.99% / 97.42% (12) | 7.73% / 4.93% / 23.09% (125,979) |
| P/D prefill | 42 | B only, test half | 70.48% / 70.31% / 98.35% (92) | 6.04% / 1.87% / 6.74% (26,341) |
| P/D prefill | 42 | B+C, frozen seed | 98.69% / 98.69% / 98.69% (1) | 3.77% / 1.74% / 7.30% (26,433) |
| P/D prefill | 42 | B+C, online | 98.69% / 98.69% / 98.69% (1) | 3.56% / 1.82% / 7.44% (26,433) |
| P/D decode | 42 | B only, test half | 36.64% / 38.99% / 53.41% (115) | 6.17% / 4.87% / 17.10% (195,066) |
| P/D decode | 42 | B+C, frozen seed | 38.36% / 38.87% / 51.36% (111) | 6.20% / 4.84% / 16.53% (195,070) |
| P/D decode | 42 | B+C, online | 33.22% / 35.50% / 50.59% (111) | 7.47% / 5.18% / 22.61% (195,070) |

### Labels the planner rule admitted after an idle period

| Role | Client seed | Labels admitted | Of them after an idle period | Of them with a label of 1 s or more | Replayed passes after an idle period |
| --- | ---: | ---: | ---: | ---: | ---: |
| Aggregated | 42 | 391 | 0 | 0 | 12 of 125,991 |
| P/D prefill | 42 | 418 | 0 | 0 | 1 of 26,434 |
| P/D decode | 42 | 578 | 24 | 0 | 111 of 195,181 |

### The same procedure on the SGLang P/D example (job 5520049)

SGLang's label is its forward time and holds no wait for a request. The TRT-LLM label above is the
iteration timer, which does on aggregated and prefill workers, so the two are not the same kind of label.

| Role | B only (test passes) | B+C frozen seed | B+C online, planner rule | Frozen / online signed error |
| --- | ---: | ---: | ---: | ---: |
| P/D prefill | 3.88% / 2.96% / 10.51% (10,127) | 3.31% / 2.83% / 6.85% | 3.32% / 2.74% / 7.05% | +1.42% / +1.14% |
| P/D decode | 3.13% / 2.58% / 7.58% (305,795) | 4.98% / 4.33% / 11.11% | 4.39% / 3.58% / 10.51% | +3.61% / +2.14% |
