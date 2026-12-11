Label: `wall_time = iterLatencyMS / 1000`. Scoring root: `selfservice-iterlatency-nowarmup`.

### Captures

| Role | Client seed | Job | Selected passes | B only: train / test | B+C: seed / replay |
| --- | ---: | --- | ---: | ---: | ---: |
| Aggregated | 42 | 6762899 | 251,758 | 125,880 / 125,878 | 125,879 / 125,879 |
| P/D prefill | 42 | 6762900 | 45,918 | 22,959 / 22,959 | 22,959 / 22,959 |
| P/D decode | 42 | 6762900 | 390,127 | 195,064 / 195,063 | 195,063 / 195,064 |

### B only: mean / median / 95th-percentile error on the test half

| Role | Pass type | Seed 42 | Test passes (seed 42) |
| --- | --- | ---: | ---: |
| Aggregated | All | 5.91% / 4.29% / 16.63% | 125,878 |
| Aggregated | Decode-only | 5.84% / 4.32% / 16.66% | 123,267 |
| Aggregated | Mixed | 2.68% / 1.10% / 7.76% | 2,431 |
| Aggregated | Prefill-only | 99.84% / 2.51% / 447.32% | 180 |
| P/D prefill | All | 4.78% / 1.82% / 6.65% | 22,959 |
| P/D decode | All | 6.16% / 4.91% / 17.12% | 195,063 |

### B+C: mean / median / 95th-percentile error on the replayed half

| Role | Client seed | Replayed passes | Labels admitted | Frozen seed | Online, planner rule |
| --- | ---: | ---: | ---: | ---: | ---: |
| Aggregated | 42 | 125,879 | 388 | 6.26% / 4.95% / 16.87% | 7.17% / 4.69% / 21.27% |
| P/D prefill | 42 | 22,959 | 364 | 3.79% / 1.73% / 7.88% | 3.90% / 1.79% / 7.67% |
| P/D decode | 42 | 195,064 | 552 | 6.20% / 4.88% / 16.55% | 7.67% / 5.20% / 22.67% |

### B+C by pass type on the aggregated worker

| Client seed | Pass type | Replayed passes | Labels admitted | Frozen seed | Online, planner rule |
| ---: | --- | ---: | ---: | ---: | ---: |
| 42 | Decode-only | 122,412 | 295 | 6.33% / 5.04% / 17.00% | 7.27% / 4.87% / 21.38% |
| 42 | Mixed | 3,347 | 91 | 2.25% / 1.48% / 6.66% | 2.16% / 1.43% / 6.13% |
| 42 | Prefill-only | 120 | 2 | 47.79% / 0.78% / 99.58% | 45.13% / 0.78% / 98.99% |

In the two tables below a publication gap is found by subtracting the next pass's label from the time
between two records. On aggregated and prefill workers this label includes the wait for a request,
so a gap that ends an idle period is not counted there. The idle columns use record spacing alone.

### The labels the planner rule admitted

| Role | Client seed | Pass type | Mean of all passes | Mean of admitted | Label bias | Passes before a publication gap | Admitted labels before a publication gap | Frozen signed error | Online signed error |
| --- | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Aggregated | 42 | mixed | 137.97 ms | 136.54 ms | +0.0% | 7.08% | 12 of 91 | -0.42% | +0.02% |
| Aggregated | 42 | decode-only | 10.71 ms | 11.03 ms | +1.7% | 1.41% | 37 of 295 | +0.52% | +1.40% |
| P/D prefill | 42 | prefill-only | 78.25 ms | 78.27 ms | +1.2% | 0.24% | 1 of 364 | +1.12% | +1.14% |
| P/D decode | 42 | decode-only | 13.04 ms | 13.53 ms | +2.4% | 5.75% | 235 of 552 | +0.43% | +2.06% |

### Gaps in published records during the replays

| Role | Client seed | Gaps under 1 s | Median gap | Records arriving together after one | Pass time of those records | Share of the replay's time | Idle periods of 1 s or more | Their share of the time |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Aggregated | 42 | 1,962 | 116 ms | 6.6 | 105 ms | 14% | 12 | 4% |
| P/D prefill | 42 | 54 | 240 ms | 1.8 | 214 ms | 1% | 1 | 16% |
| P/D decode | 42 | 11,212 | 115 ms | 7.1 | 98 ms | 42% | 1 | 11% |

### Passes that follow an idle period

A pass follows an idle period when the record directly before it in the worker's trace is an idle record.
Every selected pass is kept and scored; this section only counts them and scores them apart.

| Role | Client seed | Selected passes | After an idle period | Label of 1 s or more | Label of 5 s or more | Longest label | Their share of all label time | Median label: after idle / other |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Aggregated | 42 | 251,758 | 49 | 47 | 11 | 10.2 s | 4.8% | 1850 ms / 9.5 ms |
| P/D prefill | 42 | 45,918 | 189 | 184 | 60 | 226.8 s | 27.1% | 3235 ms / 74.1 ms |
| P/D decode | 42 | 390,127 | 33 | 0 | 0 | 27 ms | 0.0% | 17 ms / 12.2 ms |

### Error after an idle period and on all other passes: mean / median / 95th percentile (passes)

| Role | Client seed | Result | Passes after an idle period | All other passes |
| --- | ---: | --- | ---: | ---: |
| Aggregated | 42 | B only, test half | 59.83% / 79.98% / 94.36% (21) | 5.90% / 4.29% / 16.62% (125,857) |
| Aggregated | 42 | B+C, frozen seed | 91.35% / 92.03% / 96.52% (12) | 6.25% / 4.95% / 16.86% (125,867) |
| Aggregated | 42 | B+C, online | 91.35% / 92.20% / 96.55% (12) | 7.17% / 4.69% / 21.27% (125,867) |
| P/D prefill | 42 | B only, test half | 78.06% / 85.17% / 99.59% (97) | 4.47% / 1.81% / 6.41% (22,862) |
| P/D prefill | 42 | B+C, frozen seed | none | 3.79% / 1.73% / 7.88% (22,959) |
| P/D prefill | 42 | B+C, online | none | 3.90% / 1.79% / 7.67% (22,959) |
| P/D decode | 42 | B only, test half | 43.39% / 41.07% / 57.60% (13) | 6.16% / 4.91% / 17.11% (195,050) |
| P/D decode | 42 | B+C, frozen seed | 35.66% / 35.66% / 35.66% (1) | 6.20% / 4.88% / 16.55% (195,063) |
| P/D decode | 42 | B+C, online | 35.60% / 35.60% / 35.60% (1) | 7.67% / 5.20% / 22.67% (195,063) |

### Labels the planner rule admitted after an idle period

| Role | Client seed | Labels admitted | Of them after an idle period | Of them with a label of 1 s or more | Replayed passes after an idle period |
| --- | ---: | ---: | ---: | ---: | ---: |
| Aggregated | 42 | 388 | 0 | 0 | 12 of 125,879 |
| P/D prefill | 42 | 364 | 0 | 0 | 0 of 22,959 |
| P/D decode | 42 | 552 | 0 | 0 | 1 of 195,064 |

### The same procedure on the SGLang P/D example (job 5520049)

SGLang's label is its forward time and holds no wait for a request. The TRT-LLM label above is the
iteration timer, which does on aggregated and prefill workers, so the two are not the same kind of label.

| Role | B only (test passes) | B+C frozen seed | B+C online, planner rule | Frozen / online signed error |
| --- | ---: | ---: | ---: | ---: |
| P/D prefill | 3.88% / 2.96% / 10.51% (10,127) | 3.31% / 2.83% / 6.85% | 3.32% / 2.74% / 7.05% | +1.42% / +1.14% |
| P/D decode | 3.13% / 2.58% / 7.58% (305,795) | 4.98% / 4.33% / 11.11% | 4.39% / 3.58% / 10.51% | +3.61% / +2.14% |
