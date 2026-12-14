# Agent Memory and Self-Improvement Benchmark

Run status **complete**.
Model **qwen2.5-coder-3b-instruct-q4_k_m.gguf**. Runtime **llama-cpp-python 0.3.38 (CPU)**.
Compared **24** complete task-and-seed pairs. Excluded **0** partial pairs.

## Held-out results

| Condition | Solved | Pass rate | Δ vs. retries (pp) | Attempts per solved task | Seconds | Prompt tokens | Completion tokens |
|---|---:|---:|---:|---:|---:|---:|---:|
| Single attempt | 8/24 | 33.3% | -8.3 | 1.00 | 263.7 | 4,022 | 3,493 |
| Retries without memory | 10/24 | 41.7% | +0.0 | 1.20 | 719.7 | 16,949 | 8,474 |
| Retries with memory | 10/24 | 41.7% | +0.0 | 1.20 | 708.5 | 17,015 | 8,286 |

Condition time and tokens include the shared first attempt in each condition. Local inference incurred USD 0 in API fees. A dash marks an undefined rate or mean.

### Seed 42

| Condition | Solved | Pass rate | Δ vs. retries (pp) | Attempts per solved task | Seconds | Prompt tokens | Completion tokens |
|---|---:|---:|---:|---:|---:|---:|---:|
| Single attempt | 3/12 | 25.0% | +0.0 | 1.00 | 142.4 | 2,011 | 1,915 |
| Retries without memory | 3/12 | 25.0% | +0.0 | 1.00 | 387.5 | 9,358 | 4,531 |
| Retries with memory | 3/12 | 25.0% | +0.0 | 1.00 | 397.4 | 9,437 | 4,670 |

### Seed 123

| Condition | Solved | Pass rate | Δ vs. retries (pp) | Attempts per solved task | Seconds | Prompt tokens | Completion tokens |
|---|---:|---:|---:|---:|---:|---:|---:|
| Single attempt | 5/12 | 41.7% | -16.7 | 1.00 | 121.4 | 2,011 | 1,578 |
| Retries without memory | 7/12 | 58.3% | +0.0 | 1.29 | 332.3 | 7,591 | 3,943 |
| Retries with memory | 7/12 | 58.3% | +0.0 | 1.29 | 311.1 | 7,578 | 3,616 |

## Paired retry outcomes

| Outcome | All pairs | Pairs with retrieved advice |
|---|---:|---:|
| Helped | 0 | 0 |
| Unchanged | 24 | 3 |
| Worse | 0 | 0 |

Outcomes compare final pass/fail for retries without memory and retries with memory. The public-test history shows what each retry saw before private scoring.

| Seed | Task | Retry → memory | Outcome | Attempts (retry / memory) | Shared first attempt | Retry feedback | Memory feedback | Lessons |
|---:|---|---|---|---|---|---|---|---|
| 42 | allocate_weighted_units | failed → failed | unchanged | 2 / 2 | 1 remainder-order | 2 public pass | 2 public pass | — |
| 42 | balances_with_resets | failed → failed | unchanged | 3 / 3 | 1 keyed-state | 2 keyed-state, 3 keyed-state | 2 keyed-state, 3 keyed-state | — |
| 42 | count_present_columns | solved → solved | unchanged | 1 / 1 | 1 public pass | — | — | — |
| 42 | dedupe_labels | failed → failed | unchanged | 3 / 3 | 1 blank-after-strip | 2 blank-after-strip, 3 blank-after-strip | 2 blank-after-strip, 3 blank-after-strip | — |
| 42 | filter_status_changes | failed → failed | unchanged | 3 / 3 | 1 keyed-state | 2 keyed-state, 3 keyed-state | 2 keyed-state, 3 keyed-state | — |
| 42 | merge_normalized_config | failed → failed | unchanged | 3 / 3 | 1 later-overrides | 2 later-overrides, 3 later-overrides | 2 later-overrides, 3 later-overrides | — |
| 42 | merge_sorted_events | failed → failed | unchanged | 3 / 3 | 1 stable-ties | 2 stable-ties, 3 stable-ties | 2 stable-ties, 3 stable-ties | rank_word_frequencies:17:2 |
| 42 | rank_records | solved → solved | unchanged | 1 / 1 | 1 public pass | — | — | — |
| 42 | rolling_maxima | solved → solved | unchanged | 1 / 1 | 1 public pass | — | — | — |
| 42 | round_cash_amounts | failed → failed | unchanged | 3 / 3 | 1 half-ties | 2 half-ties, 3 half-ties | 2 half-ties, 3 half-ties | — |
| 42 | split_range | failed → failed | unchanged | 3 / 3 | 1 right-exclusive | 2 right-exclusive, 3 right-exclusive | 2 right-exclusive, 3 right-exclusive | — |
| 42 | transpose_with_fill | failed → failed | unchanged | 3 / 3 | 1 empty-input | 2 empty-input, 3 empty-input | 2 empty-input, 3 empty-input | — |
| 123 | allocate_weighted_units | failed → failed | unchanged | 3 / 3 | 1 remainder-order | 2 remainder-order, 3 remainder-order | 2 remainder-order, 3 remainder-order | — |
| 123 | balances_with_resets | failed → failed | unchanged | 3 / 3 | 1 keyed-state | 2 keyed-state, 3 keyed-state | 2 keyed-state, 3 keyed-state | — |
| 123 | count_present_columns | solved → solved | unchanged | 1 / 1 | 1 public pass | — | — | — |
| 123 | dedupe_labels | solved → solved | unchanged | 2 / 2 | 1 blank-after-strip | 2 public pass | 2 public pass | — |
| 123 | filter_status_changes | solved → solved | unchanged | 1 / 1 | 1 public pass | — | — | — |
| 123 | merge_normalized_config | solved → solved | unchanged | 1 / 1 | 1 public pass | — | — | — |
| 123 | merge_sorted_events | failed → failed | unchanged | 3 / 3 | 1 stable-ties | 2 stable-ties, 3 stable-ties | 2 stable-ties, 3 stable-ties | rank_word_frequencies:17:2 |
| 123 | rank_records | failed → failed | unchanged | 3 / 3 | 1 stable-ties | 2 stable-ties, 3 stable-ties | 2 stable-ties, 3 stable-ties | rank_word_frequencies:17:2 |
| 123 | rolling_maxima | solved → solved | unchanged | 1 / 1 | 1 public pass | — | — | — |
| 123 | round_cash_amounts | failed → failed | unchanged | 3 / 3 | 1 half-ties | 2 half-ties, 3 half-ties | 2 half-ties, 3 half-ties | — |
| 123 | split_range | solved → solved | unchanged | 1 / 1 | 1 public pass | — | — | — |
| 123 | transpose_with_fill | solved → solved | unchanged | 2 / 2 | 1 empty-input | 2 public pass | 2 public pass | — |

### Retrieved advice

**Unchanged**

- **merge_sorted_events**, seed 42. The memory condition received rank_word_frequencies:17:2 (“In debugging, it's essential to carefully review the expected and actual outputs to identify discrepancies.”).

No worse outcomes were observed among complete pairs.

### Trace review

- **Event merge, seed 42.** The shared attempt put the second stream first on an equal timestamp. Both retry conditions reached a later public case. The baseline still interleaved equal timestamps incorrectly, while the memory condition raised `IndexError`. Both submissions failed.
- **Event merge and record ranking, seed 123.** The advice was a general reminder to compare expected and actual outputs. The memory retries retained the original tie-order errors. The event-merge baseline produced duplicate events, and the record-ranking baseline retained the same tie-order error.
- **Retry gains, seed 123.** Transposing ragged rows and deduplicating normalized labels each passed on attempt two in both retry conditions. Neither task received the stable-ordering lesson.

The memory comparison reflects one generic lesson and three exposed pairs. The trace shows different generated code in some retries and zero changes in final pass/fail.

## Run costs

- Development and lesson building took 81.3 seconds.
- Held-out evaluation took 1164.5 seconds.
- Final run wall time took 1249.0 seconds.
- The run reused 27 earlier development attempts and includes their tokens. Those attempts took 325.1 seconds before the final run began.
- Development used 7,902 prompt and 4,845 completion tokens in actual model calls.
- Held-out evaluation used 29,942 prompt and 13,267 completion tokens in actual model calls.
- The frozen development memory contains 1 lesson.
- Model SHA-256 `724fb256bec1ff062b2f65e4569e871ad2e95ab2a3989723d1769c54294730b7`.
