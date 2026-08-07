# Dream RELAY evaluation results

## MATH-500 and MBPP

All models were evaluated on the 500 examples from
`HuggingFaceH4/MATH-500`. The four original step-200 runs used two H100
workers and batch size 2 per GPU. The pretrained Dream baseline used two H100s
and batch size 8 per GPU; the absolute-threshold RELAY run used four H100s and
batch size 8 per GPU. The fixed-count RELAY step-400 and step-600 runs used six
H100s and batch size 8 per GPU. Every final artifact contains exactly 500
predictions, with zero answer-parse, gold-parse, or verification failures.

Accuracy is `math_equal_at_1`, computed with `math_verify.parse` and
`math_verify.verify`. Average NFE is the mean number of model evaluations used
to generate one prediction.

MBPP uses the 378 tasks from EvalPlus 0.3.1. `MBPP` is pass@1 on the original
tests, while `MBPP+` requires passing both the original and additional
EvalPlus tests. The fixed-decoding runs used two H100 workers, 512 generated
tokens, 512 denoising steps, one global block, and greedy token and position
selection. Each final artifact contains exactly 378 unique predictions.
The confidence-based MBPP runs used four H100 workers, batch size 8 per GPU,
and an absolute confidence threshold of $\tau=0.85$.


### Fixed decoding

| Model          | MATH-500 accuracy ↑ | MATH Avg. NFE ↓ | MBPP pass@1 ↑     | MBPP+ pass@1 ↑    | MBPP Avg. NFE ↓ |
| -------------- | ------------------- | --------------- | ----------------- | ----------------- | --------------- |
| Dream          | **38.4%** (4)       | 175.80          | 35.71% (0)        | 29.10% (0)        | 277.10          |
| SFT (200)      | ++37.4%++ (4)       | 180.99          | ++58.73%++ (0)    | ++46.83%++ (0)    | 132.48          |
| RELAY sg (200) | 36.8% (4)           | 182.91          | **59.26%** (0)    | **48.68%** (0)    | ++101.81++      |
| RELAY (600)    | 35.4% (4)           | **164.16**      | —                 | —                 | —               |
| RELAY (400)    | 35.0% (4)           | ++172.72++      | —                 | —                 | —               |
| Rollout (200)  | 34.6% (4)           | 178.71          | —                 | —                 | —               |
| RELAY (200)    | 34.6% (4)           | 179.23          | 52.12% (0)        | 44.71% (0)        | **80.05**       |

### Confidence-based decoding ($\tau=0.85$)

| Model          | MATH-500 accuracy ↑ | MATH Avg. NFE ↓ | MBPP pass@1 ↑  | MBPP+ pass@1 ↑ | MBPP Avg. NFE ↓ |
| -------------- | ------------------- | --------------- | -------------- | --------------- | --------------- |
| Dream          | —                   | —               | 9.26% (0)      | 7.94% (0)       | 67.84           |
| SFT (200)      | —                   | —               | **28.31%** (0) | **21.69%** (0)  | 50.44           |
| RELAY sg (200) | —                   | —               | 9.79% (0)      | 8.20% (0)       | 45.21           |
| RELAY (200)    | 33.4% (4)           | **77.97**       | 16.67% (0)     | 14.55% (0)      | **38.44**       |

### Analysis

- The pretrained Dream baseline has the highest accuracy at 38.4%. Vanilla at
step 200 is second at 37.4% and remains close to the fastest fixed-count run,
giving it the strongest accuracy-efficiency tradeoff among the trained
checkpoints.
- RELAY stop-gradient is only three correct answers behind vanilla. On paired
examples, vanilla alone is correct 45 times and RELAY stop-gradient alone is
correct 42 times. A two-sided exact paired test gives $p \approx 0.83$, so
the observed 0.6-point gap is not meaningful evidence that either model is
better.
- Vanilla beats both rollout and full RELAY by 14 answers, or 2.8 percentage
points. The paired results are directional but not statistically decisive:
$p \approx 0.17$ against rollout and $p \approx 0.18$ against full RELAY.
- Full RELAY provides no aggregate gain over rollout: both achieve 34.6%.
RELAY stop-gradient is 2.2 points better than full RELAY, suggesting that the
stop-gradient formulation is preferable at this checkpoint.
- Continuing full RELAY training from step 200 to step 400 improves accuracy
from 34.6% to 35.0% (two additional correct answers) while reducing average
NFE from 179.23 to 172.72. The gain is positive but small, and step-400
RELAY remains 2.4 points behind step-200 vanilla.
- Continuing to step 600 produces another two correct answers, reaching 35.4%,
  while reducing average NFE further to 164.16. Relative to step 200, this is
  a 0.8-point accuracy gain and 8.4% fewer model evaluations, though step-600
  RELAY remains 2.0 points behind step-200 vanilla.
- Among the four fixed-count step-200 runs, rollout has the lowest average NFE
at 178.71, while RELAY stop-gradient has the highest at 182.91. This narrow
compute range does not explain their larger accuracy differences.
- Absolute-threshold RELAY decoding uses 97.82 fewer model evaluations on
average than the pretrained baseline, a 55.6% NFE reduction.
- This efficiency comes with a clear accuracy cost: threshold RELAY answers
25 fewer problems correctly, a decrease of 5.0 percentage points from the
pretrained Dream baseline.
- Relative to the earlier full-RELAY step-200 result with fixed-count decoding,
the threshold run is 1.2 points lower in accuracy (33.4% versus 34.6%) while
requiring 56.5% fewer model evaluations (77.97 versus 179.23 NFE).
- The threshold result was completed without duplicating examples: the
original distributed run saved 455 predictions before stalling, and recovery
job `102850` generated exactly the remaining 45 dataset indices. The four
rank shards were then merged and scored as one 500-example artifact.
- On MBPP, RELAY stop-gradient has the highest accuracy: 59.26% on the
original tests and 48.68% on MBPP+. It improves over vanilla by 0.53 and
1.85 percentage points, respectively, while reducing average NFE by 23.2%.
- Full RELAY has the lowest MBPP NFE at 80.05, a 71.1% reduction from the
pretrained baseline and a 39.6% reduction from vanilla. Its accuracy is
nevertheless 6.61 points below vanilla on MBPP and 2.12 points below it on
MBPP+.
- Unlike MATH-500, adaptation produces a large gain on code generation:
RELAY stop-gradient improves over the pretrained baseline by 23.55 points
on MBPP and 19.58 points on MBPP+.

On MATH-500, the pretrained baseline is strongest when accuracy is the
priority, while vanilla is the best step-200 checkpoint. Absolute $\tau=0.85$
RELAY decoding is substantially more step-efficient, but its 5-point accuracy
loss relative to the pretrained baseline is too large to treat it as a
drop-in replacement for standard confidence decoding. On MBPP, RELAY
stop-gradient provides the strongest accuracy-efficiency balance, while full
RELAY trades some accuracy for the lowest NFE.
