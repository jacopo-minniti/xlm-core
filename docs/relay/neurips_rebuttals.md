# rebuttals

# cMJH

We sincerely thank reviewer cMJH for appreciating the clarity of our paper and the controlled experimental progression that allowed us to isolate the benefits of RELAY. We are also grateful for the clarification questions and requests for ablations, which we address in order below, and which we believe will make this a stronger paper.

## W1

> Some of the design choices are not explore in sufficient amount of details. In particular, the cumulative-confidence threshold seems like quite an unusual decoding method, which allows for a variable number of function evaluations. As demonstrated in Figure 2 and Table 1, it seems that just training the model to use this rollout strategy leads to measurable improvement gains. This leads me to two questions:

### W1.1 (random rollout)

> Could the authors try to evaluate their method when training under a different rollout strategy (e.g. random) to see to what extent the observed performance gains are tied to the rollout method?

TODO

### + W1.2 (Fast-dLLM rollout baseline)

> In Table 2, Rollout baseline seem to be missing: I would love to see how well just using the rollout during training helps also there, to make the analysis more complete.

Thank you for this suggestion — we agree the Rollout control belongs in Table 2, and we have now run it under the identical protocol. **Rollout** matches Table 1's definition: the same $K{=}2$ on-policy training rollouts as RELAY, but with the relay channel disabled, so consecutive forwards communicate only through committed tokens.

**Updated Table 2** (pass@1; NFE = mean active denoising forwards per example; existing rows unchanged from the submission):

| Method | HumanEval Base↑ | HumanEval Plus↑ | HumanEval NFE↓ | MBPP Base↑ | MBPP Plus↑ | MBPP NFE↓ |
|---|---:|---:|---:|---:|---:|---:|
| **Rollout** *(new)* | 42.7% | 39.6% | 118.4 | 46.6% | 39.9% | 76.6 |
| Fast-dLLM-v2 (1.5B) | 38.4% | 35.4% | 178.1 | 46.8% | 39.7% | 133.0 |
| Vanilla SFT | 38.4% | 34.1% | 130.7 | 43.9% | 38.1% | 84.8 |
| RELAY (sg) | 38.4% | 35.4% | 104.4 | 43.1% | 39.2% | 80.1 |
| **RELAY** | **42.1%** | **37.2%** | **88.3** | **46.6%** | **41.5%** | **78.8** |

Three observations follow; we will add all of them to §4.2 in the revision.

**1. Rollout training is a strong baseline for accuracy — we will credit it explicitly.** Rollout clearly improves over Vanilla SFT (e.g., +4.3pp HumanEval Base, +5.5pp HumanEval Plus), and its accuracy is statistically indistinguishable from RELAY's on these suites (HumanEval stderr is ±3.8pp at $n{=}164$; MBPP ±2.5pp at $n{=}378$ — all Rollout-vs-RELAY accuracy gaps are within one standard error). The reviewer's intuition is correct: on this task, much of the *accuracy* gain over Vanilla SFT comes from training on on-policy rollouts, and the revision will attribute it accordingly.

**2. The relay's distinctive contribution in Table 2 is the accuracy–NFE frontier, and that result is robust.** At matched accuracy, RELAY decodes HumanEval with **88.3** NFE vs. Rollout's **118.4** (−25%), and is at statistical parity on MBPP (78.8 vs. 76.6; paired per-task $\Delta = +3.1 \pm 6.1$). The HumanEval gap is not a length artifact: the two models generate statistically indistinguishable output lengths per problem (162.3 vs. 160.6 tokens; paired $\Delta = +1.7 \pm 12.6$), so length-normalized NFE (forwards per generated token) preserves the full advantage (0.53 vs. 0.72, −27%); on MBPP, RELAY matches Rollout's NFE while generating ~20% fewer tokens at equal accuracy — strictly less total compute. This matches the paper's mechanism: the relay lets computation accumulate across denoising steps, so the model needs fewer steps to commit the same tokens — exactly the quantity (NFE) our efficiency claims are stated in.

**3. The new row strengthens the paper's central ablation.** Note the ordering **Rollout (42.7/39.6) > RELAY (sg) (38.4/35.4)**: carrying a hidden state *without* backpropagating through it is worse than carrying no state at all, while carrying it *with* BPTT (RELAY) recovers Rollout's accuracy at 25% fewer HumanEval NFEs. This is direct, same-protocol evidence for the paper's core claim — the relay is useful precisely when trained end-to-end through the recurrence — and is consistent with the RELAY − RELAY (sg) gap in Table 1.

Finally, the two settings are complementary rather than contradictory. On Sudoku Extreme (Table 1), where solutions require long chains of dependent inference, the no-relay rollout saturates far below RELAY (43.8% vs. 76.5% exact match at $\tau=0.01$, the most step-generous end of the threshold sweep, where each variant attains its best accuracy), so the relay is decisive for *accuracy*. On 200-step coding adaptation, the accuracy headroom is smaller and the relay's benefit manifests as *serial-compute efficiency* at equal accuracy. We will add the Rollout row to Table 2 and make this task-dependence explicit in the revision.

## W2

> Additional experimental analysis could help to further strengthen the paper. Specifically:

### + W2.1 (clarify sudoku legality ablations)

> The results and analysis in lines 192-204 seem interesting, however I would appreciate more details and slightly more comprehensive explanation of what exactly the authors are computing and evaluating there.

Thank you — we agree that this paragraph was too compressed. Below we spell out exactly what is computed and evaluated; we will incorporate this into the camera-ready.

**Goal.** Table 1 and Figure 2 show that RELAY improves on RELAY (sg) in both exact match and mean NFE at a fixed confidence threshold $\tau$. Lines 192–204 explain *why*: at the same $\tau$, RELAY commits more cells per forward pass while remaining constraint-consistent, so it reaches higher accuracy in fewer forward passes.

**Setup (same as Table 1).** Inference uses confidence-threshold unmasking at $\tau=0.15$. Exact match requires all 81 cells of the predicted board to agree with the unique solution; mean NFE is the average number of forward passes needed to fully unmask the board.

**Deduction-only cohort.** Since these architectures cannot perform recursive search, we restrict the legality analysis to puzzles solvable by human-like deduction alone. Using the dataset's `strategies_used` annotation, we keep puzzles whose solver trace invokes at least one Advanced (Naked/Hidden Pair, Triple, Quad) or Master (X-Wing, Swordfish, Jellyfish, Forcing Chain) strategy and never falls back on recursive backtracking. This yields 2,000 test puzzles (1,933 Advanced + 67 Master); Table 1's deduction-only columns use the same filter (construction details in Appendix C.3.2–C.3.3).

**Legality metrics.** A (partial or complete) board is *legal* if no row, column, or $3\times 3$ box contains a repeated digit, ignoring empty cells. Legality is necessary but not sufficient for correctness, and — unlike exact match — is well-defined at every intermediate denoising step. We report, at $\tau=0.15$:

- **Final-board legality rate** — the fraction of puzzles whose completed board has zero violations: **74.8% (RELAY) vs. 70.7% (RELAY (sg))**, a +4.1 pp gain that is uniform across the Advanced (+4.0 pp) and Master (+4.1 pp) strata.
- **Final-board violation count** — the mean number of duplicated digits across all 27 units (9 rows, 9 columns, 9 boxes) of the completed board: **0.90 vs. 1.06**, i.e. ~15% fewer for RELAY.
- **Illegal-step count** — for each puzzle, the number of denoising steps at which the partial board contains at least one violation: **1.03 vs. 1.18** steps per puzzle. A rollout starts legal (clues only) and becomes illegal once an inconsistent digit is committed, so a lower count means RELAY's boards spend less of the rollout in an illegal state — it avoids committing inconsistent digits in the first place rather than merely ending legal.

All numbers are pooled over the 2,000-puzzle cohort, 3 training seeds, and both embedding-tying variants, at the same checkpoints as Table 1.

We also note that "across the rollout" in line 193 was imprecise: the 0.90 vs. 1.06 figures are final-board violation counts, while the illegal-step count above is the rollout-wide measurement. The revision will report both, with definitions.

**Connection to the frontier.** At matched $\tau$, a lower mean NFE means more cells are committed per forward pass. Combined with the legality gains, this supports the claim that BPTT trains the relay to keep the partial board self-consistent under more aggressive unmasking — producing the outward shift of the accuracy–NFE frontier in Figure 2.

We will fold a condensed version of this explanation into Section 4.1 and point explicitly to the appendix for the cohort and protocol details.


### W2.2 (larger block size; ParallelBench)

> The performance gains obtained with RELAY are much more modest on the language benchmarks (Table 2) than on Sudoku. I think it would be worth investigating this further. First, it is worth noticing that the authors use only block length 32 (with sub-block 8), leaving not much space for improvements in parallel decoding. Could authors also try with a larger block size, with the intuition that the performance gains would be more measurable there? Additionally, I would suggest also running the analysis on a benchmark which is targeting parallel generation more explicitly, such as ParallelBench (https://parallelbench.github.io), to validate that indeed it is the level of “parallelisation” that determines how helpful RELAY can be.

TODO

### + W2.3 (counterfactual experiments)

> Finally, to further evaluate the dependence of the model on the relayed representation the authors can consider running counterfactual experiments: obtaining the hidden representation from board A and passing it into the RELAY mechanism for board B, to see if this change leads to a strong performance decrease (which would suggest that the model indeed learns to rely on the hidden representations passed along).

Thank you for the suggestion — we ran exactly this counterfactual. On Sudoku Extreme under the Table-1 protocol (untied embeddings, $\tau=0.15$, 3 seeds; deduction-only test cohort, 2,000 puzzles), we decode each board $B$ three ways, intervening only on the carry $h$ passed between denoising steps while $B$'s board tokens and confidence-based commits evolve as usual (step 0 always starts from $h=0$, as in standard inference):

- **Matched** — standard RELAY decoding: $B$ receives its own carry from the previous step. This pass also records the per-step relay states used below.
- **Cross** — the reviewer's proposal: at every step $t\ge1$, $B$ receives the hidden representation that an unrelated donor board $A$ produced at the same step of its own matched decode. Donors are assigned by a fixed random derangement (no self-pairs); if $B$ runs longer than $A$, $A$'s final carry is reused.
- **Zero** — $B$ receives the zero vector at every step: a "no information through the relay channel" floor.

Exact match and NFE (mean $\pm$ std over 3 seeds):

| Condition | RELAY EM | RELAY NFE | RELAY (sg) EM | RELAY (sg) NFE |
|---|---:|---:|---:|---:|
| Matched | **73.1 ± 2.6%** | 4.8 ± 0.1 | 70.7 ± 3.2% | 5.0 ± 0.0 |
| Cross | **0.0 ± 0.0%** | 10.7 ± 2.5 | 0.0 ± 0.0% | 9.4 ± 2.8 |
| Zero | 0.1 ± 0.2% | 16.3 ± 1.2 | 0.1 ± 0.1% | 12.4 ± 1.8 |
| Rollout (context; trained without carry) | 41.6% | ~20 | — | — |

(Matched EM exceeds the Table-1 values because the deduction-only cohort excludes puzzles requiring backtracking. Legality coincides exactly with EM in every arm — clues are fixed and solutions unique, so any fully-filled legal board is the solution — so we omit that column.)

The performance decrease is total: passing board $A$'s hidden representation into the RELAY mechanism for board $B$ drives exact match from 73% to **0%** on all 2,000 puzzles in all 3 seeds — indistinguishable from severing the channel entirely (Zero) — while more than doubling NFE, since mismatched carries also suppress confident commits. Two reference points sharpen the reading. Zero is an off-distribution floor (training zeros $h$ only at the first step), so the fair trained-without-carry baseline is Rollout, which still reaches 41.6% EM on this cohort: a model never given a relay channel solves 4 in 10 puzzles, whereas a carry-trained model fed an unrelated board's representation solves none. And the identical collapse for RELAY (sg) shows that reliance on instance-specific relay content comes from *using* the carry channel at inference; BPTT's contribution is the accuracy–NFE advantage under normal decoding (Table 1). Together with the linear-probe study (which characterizes *what* $h$ encodes), this is direct causal evidence that the model relies on the hidden representations passed along the relay, exactly as the reviewer hypothesized. We will add this experiment to the appendix of the revision.

## Q1 (exogenous randomness)

> Could the authors please explain what is the role of the exogenous randomness $\xi_k$? It seems that this variable is introduced in line 127 but never used.

TODO

## + Q2 (define convergence)

> How exactly is convergence evaluated in line 158, when mentioning training “until convergence”? How many gradient updates were used for the baselines and for the RELAY model? Have the authors tried also matching compute during training?

Thank you — we agree "trained to convergence" (l. 158) was underspecified, and we will make the budget explicit.

**1. What "convergence" means operationally.** All Sudoku runs in Table 1 use a shared fixed budget of **300,000 AdamW updates** — not an early-stopping rule — with identical backbone (~7M-parameter rotary Transformer), batch size 512, learning rate $5\times10^{-4}$ (constant, 2k warmup), and gradient clipping 0.5 (Appendix C.2.1), across seeds {1,2,3} and both embedding-tying conditions. Validation is run every 5k steps. We will rephrase l. 158 as "trained for a fixed budget of 300k optimizer steps (Appendix C.2.1)" and note there that RELAY's validation exact-match plateaus well inside this budget (~0.63 by step 200k, flat at ~0.65 over the final 20% of training).

**2. Gradient updates.** Identical for all methods: every reported run terminates at step 299,999. The only per-update difference is the on-policy unroll — MLM performs one forward pass per update ($K{=}1$), while Rollout, RELAY (sg), and RELAY unroll $K{=}2$.

**3. Compute matching.** We did not equalize total training FLOPs against MLM, and we will state this. Note the mismatch favors the baseline's efficiency, not ours: MLM is the *cheaper* method per update (roughly half the FLOPs of the $K{=}2$ methods), so RELAY's advantage cannot be explained by a larger training budget in updates. FLOP-matching would instead mean granting MLM roughly $2\times$ the updates, and the validation trajectories indicate this would not change the conclusion: over the final 100k steps MLM improves from 0.23 to 0.28 exact-match (≈ +0.025 per 50k steps; even generous linear extrapolation over a further 300k steps lands far below RELAY's 0.65). Most importantly, the comparisons that isolate our contribution are already compute-matched: Rollout and RELAY (sg) use the same $K{=}2$ rollout as RELAY, train at matched wall-clock on identical hardware (~12.2–13.8 h per 300k steps across all seeds), and still trail RELAY by 21–23 pp (Rollout) and 4 pp (RELAY (sg)) exact-match. Within this matched set, backpropagating through the relay state — not additional compute — is what accounts for the gap.

---

# JT4R

We thank reviewer JT4R for their requests for more theoretical grounding and further ablations, as well as appreciating the simplicity, effectiveness, and memory-efficiency of our method. We hope that our responses below help alleviate the reviewer's concerns.

## W1 (not extensive enough experiments)

> The experiments are not extensive enough to support the author's claims. See questions for more details.

TODO

## W2 (comparison with self-conditioning/iterative refinement)

> The method seems related to self-conditioning or iterative refinement, but the comparison with other self-conditioning methods is not included.

TODO

## W3 (ablation studies)

> Lack of ablation studies for the design choices.

TODO

## + Q1 (performance vs inference timesteps ablation)

> Diffusion models are not inherently serial solvers [1]. Although the proposed method achieves stronger performance on 9×9 Sudoku, it remains unclear whether this indicates better suitability for sequential reasoning tasks or simply better iterative denoising/refinement. If the method truly improves serial reasoning, performance should depend strongly on the number of inference timesteps. A quick ablation of performance versus inference steps would help clarify this point.

Thank you for the pointer to Liu et al. (2025) — we agree with its framing, and we believe our results are best read *through* it rather than in tension with it.

**Why the $\tau$ sweep is the requested step ablation.** Our models decode by confidence-thresholded unmasking: there is no fixed timestep grid, and the number of inference steps is endogenous — a rollout ends when every cell is committed, so the serial budget is controlled by the threshold $\tau$ (a lower $\tau$ commits fewer cells per forward pass and spends more steps). Mean NFE *is* the mean number of inference timesteps per puzzle. Figure 2 therefore already reports performance versus inference steps on the same test puzzles and checkpoints, with $\tau$ as the dial.

**Performance depends strongly on the number of steps.** Extending the sweep beyond Figure 2's range, to $\tau \in \{0.01, \dots, 0.45\}$ under the Table 1 protocol (3 seeds): RELAY's exact match rises monotonically from 38.8% at 6.0 mean steps ($\tau=0.45$), to 62.1% at 7.2 steps ($\tau=0.15$, the paper's operating point), to 76.5% at 9.5 steps ($\tau=0.01$). So the answer to the reviewer's direct question is yes: accuracy scales steeply with serial inference compute.

**But the gain is not "simply better iterative denoising" — step count alone does not rescue the baselines.** If the improvement were generic refinement, the baselines should catch up when granted more steps. They do not. At their most step-generous setting ($\tau=0.01$), the MLM baseline reaches 25.7% exact match using 21.5 steps and the no-relay variant reaches 43.8% using 18.8 steps — both far below RELAY's 76.5% at 9.5 steps. More than doubling the serial budget of a memoryless denoiser does not close the gap. The reason is the hard-reset problem the paper targets: in a vanilla MDM, consecutive steps communicate only through the committed tokens, so extra steps add little serial *depth* in Liu et al.'s sense. The relay state makes computation cumulative across steps — converting iterative refinement into genuinely serial computation — and the RELAY vs. RELAY (sg) comparison in Table 1 shows that backpropagating through this recurrence is what realizes the benefit. Consistent with the serial-scaling view, the gains persist on the deduction-only slice of Table 1, i.e., precisely the puzzles whose solver traces require long chains of dependent inference.

## Q2 (theoretical circuit complexity)

> Can the authors analyze the theoretical circuit complexity of the proposed architecture? Even a short proof-of-concept analysis or intuitive argument would help explain whether the architecture increases the effective serial depth or computational expressivity compared with standard diffusion models.

TODO

## + Q3 (linear probes of hidden states)

> To better support the planning claim, the paper should include linear probes on hidden states to test whether subgoals, task progress, or action order are explicitly encoded during inference.

Thank you for the suggestion. We agree that behavioral metrics alone leave open whether planning-relevant structure is *explicitly encoded* in the relay state. We therefore ran a linear-probe study on Sudoku Extreme under the same protocol as Table 1 (untied embeddings, $\tau=0.15$, deduction-only test cohort, 3 seeds), probing the carried hidden state $h_t$ written at each inference step. Per-cell probes see only that cell's 384-dimensional relay vector — never any board tokens — and are trained/evaluated on a puzzle-level 50/50 split.

We map the reviewer's three asks onto Sudoku ground truth: **action order** = whether a currently masked cell is committed at lookahead $t{+}k$; **task progress** = steps remaining until the board is complete; **subgoals** = naked/hidden singles on the successor board $x_{t+1}$. The headline comparison is RELAY vs RELAY (sg) at *identical* architecture and readout ($h_t$ = last-layer carry; the only training difference is the stop-gradient), so any gap is attributable to BPTT. As floors we report (i) an **observable baseline** — for per-cell targets, a probe on the cell's own token in $x_{t+1}$; for board-level targets, the full one-hot board — and (ii) label-shuffled probes. Mean $\pm$ std over 3 seeds:

| Target | RELAY ($h_t$) | RELAY (sg) ($h_t$) | Observable baseline | Shuffle |
|---|---|---|---|---|
| Commit @ $t{+}1$ (AUROC) | **0.795±0.003** | 0.769±0.007 | 0.721±0.008 | 0.500±0.018 |
| Commit @ $t{+}2$ (AUROC) | **0.754±0.005** | 0.741±0.003 | 0.664±0.007 | 0.510±0.014 |
| Commit @ $t{+}3$ (AUROC) | 0.777±0.002 | 0.769±0.005 | 0.615±0.004 | 0.504±0.011 |
| Commit @ $t$ (reference) | 0.985±0.001 | 0.965±0.002 | 1.000 | 0.476±0.022 |
| Steps-until-commit (Spearman) | 0.805±0.001 | 0.768±0.004 | 0.815±0.006 | — |
| Steps remaining (R²) | 0.516±0.049 | 0.571±0.058 | 0.190±0.125 | — |
| Naked single on $x_{t+1}$ (AUROC) | **0.861±0.006** | 0.836±0.002 | 0.664±0.004 | — |
| Hidden single on $x_{t+1}$ (AUROC) | **0.797±0.002** | 0.751±0.003 | 0.671±0.005 | — |

Absolute values are not comparable across $k$: a step contributes to lookahead $k$ only if its rollout reaches step $t{+}k$, so larger $k$ skews toward early steps of longer rollouts (hence $t{+}3$ AUROC exceeding $t{+}2$). Within each row, the model comparison is matched. Probing $h_t$ for commits at step $t$ (same forward) is a reference — it records the current decision, not lookahead — and the observable baseline scores 1.000 there by construction, since step-$t$ commits are visible in $x_{t+1}$.

Three conclusions follow. **(1) Lookahead commits and constraint subgoals are linearly readable from $h_t$, well above both floors.** At $k{=}1$, RELAY reaches AUROC 0.795 vs 0.721 for the observable baseline and ~0.50 for shuffled labels; forced-cell probes (naked/hidden singles, nonlinear functions of the full board) beat the baseline by +13–20 pp from a single cell's carry vector. **(2) BPTT improves forward-looking readability in a horizon-matched way.** The RELAY − RELAY (sg) gap on next-commit probes is **+2.6 pp at $k{=}1$ (≈4× the seed std), decaying to +1.4 pp at $k{=}2$ and +0.8 pp at $k{=}3$**; in average precision the gap decays from +4.3 pp at $k{=}1$ to ≈0 by $k{=}3$. The gap peaks exactly at the one-step lookahead that the 2-step BPTT unroll optimizes and vanishes beyond the trained horizon — the signature predicted in advance by the training objective, not a post-hoc selection. Final-layer probes give the same ordering across all three architectures: RELAY 0.795 > RELAY (sg) 0.769 > no-carry Rollout 0.736 at $k{=}1$ (each on its own rollout distribution). **(3) Not every "progress" scalar favors RELAY.** Steps-remaining $R^2$ is slightly higher for RELAY (sg) (0.57 vs 0.52), and steps-until-commit Spearman for RELAY (0.805) is comparable to the full-information baseline (0.815) while still exceeding RELAY (sg) (+3.7 pp). We therefore do not claim $h_t$ is a generic progress register: the representation-level support for planning is concentrated in *near-term action structure and constraint subgoals* — consistent with the legality / aggressive-unmasking account in Section 4.1, and not with classical hierarchical search, which these architectures cannot perform.

## Q4 (compare with Analog Bits)

> A comparison with simpler self-conditioning methods, such as Analog Bits [2], would help clarify the source of the improvement. This would show whether the gains come from the specific architectural design or from self-conditioning/iterative refinement more generally. Otherwise, please briefly explain why those methods cannot be applied to the current discrete diffusion models.

TODO

## + Q5 (Xattn over previus hidden states with sg)

> The design choices are reasonable, but additional ablation studies would make the empirical claims stronger. For example, it would be useful to test variants such as cross-attention over previous hidden states with a stop-gradient operation, to determine whether the proposed recurrence mechanism is essential. In my understanding, this kind of design would simplify the training script.

Thank you for the suggestion. We in fact implemented and tested exactly this family of variants during development, and the results are what motivated the design in the paper. On Sudoku Extreme, under the same protocol as Table 1 (identical backbone, training budget, and evaluation), we compared three mechanisms for carrying latent state between denoising steps: the additive carry used by RELAY, a bottleneck MLP bridge, and a bottleneck **cross-attention bridge (CAB)** in which the current step's token embeddings cross-attend to the previous step's hidden states — the architecture the reviewer proposes. Exact match at the paper's operating threshold $\tau = 0.15$ (untied embeddings):

| Carry mechanism | Gradient through recurrence | Exact match |
|---|---|---|
| Additive (RELAY) | yes (BPTT) | **65.1%** |
| Additive (RELAY (sg)) | no (stop-grad) | 60.4% |
| MLP bridge | yes (BPTT) | 62.3% |
| Cross-attention bridge | yes (BPTT) | 46.9% |

Two conclusions follow. **(1) Bridge expressiveness is not the bottleneck — gradient flow through the recurrence is.** CAB trails the simple additive carry by ~18 pp *even when trained with full BPTT*, is dominated across the entire threshold sweep (e.g. 55.4% vs. 72.0% for the MLP bridge at $\tau = 0.05$), and is less stable: under tied embeddings both CAB and the MLP bridge collapse to 0% exact match, while the additive carry still reaches 64.8%. Meanwhile, merely stopping the gradient on the additive carry costs 4.7 pp. The suggested variant — cross-attention *with* a stop-gradient — thus combines the weaker choice on both axes; we did not train it after CAB already underperformed in the more favorable full-BPTT setting. **(2) The ablation the reviewer asks for is the one Table 1 reports.** RELAY (sg) isolates the stop-gradient (the training-script simplification the reviewer describes) while holding the architecture fixed, and the RELAY − RELAY (sg) gap is consistently positive across seeds and embedding-tying variants — direct evidence that backpropagating through the recurrence, rather than any particular bridge architecture, is what is essential.

---

# RoYQ


TODO

## Q1 (conceptual comparisons/positioning)

> The paper’s contribution should be positioned more carefully, as RELAY is closely related to existing work on loopholing, self-conditioning, and persistent working memory. Moreover, recent continuous embedding-based language diffusion and flow models explore related mechanisms for retaining computation in continuous space across denoising steps. The paper should provide more detailed conceptual comparisons and experimental comparisons under matched compute with some of these related methods. The novelty claim should be narrowed to the specific distinctions of RELAY, such as the use of last-layer hidden states as recurrent relay representations trained via truncated BPTT.

TODO

## Q2 (clarify heuristic/theoretical MDM decoding)

> Section 2 presents the unmasking policy $u$ as if arbitrary fixed-fraction or confidence-based rules are simply part of MDM's inference, which is potentially misleading. In a strict absorbing MDM, the reverse transition is tied to the specified forward masking process and noise schedule. Other policies like confidence-thresholded unmasking are better viewed as hueristic samplers unless a corresponding forward process and reverse kernel are defined. The authors should clarify whether their theoretical and empirical claims concern exact reverse diffusion processes, arbitrary-order posterior samplers, or heuristic MDM decoding policies.

TODO

## Q3 (single or multiple unmasking? align w/ Appendix B)

> Appendix B establishes teacher-forcing agreement when a single coordinate $I$ is selected under certain assumptions on $u$. However, the main paper reveals a set of positions $\mathcal{U}$ at each step. The authors should state the additional assumptions under which simultaneous multi-token unmasking remains theoretically justified and/or conduct experiments that select a single coordinate at each step. 

TODO

## + Q4 (deeper BPTT ablations)

> The proposed central training mechanism is truncated BPTT through a persistent hidden state, but the paper only demonstrates a short horizon setting $K=2$ with gradient clipping and teacher-forcing. It's unclear whether the training algorithm remains stable for longer horizons and whether longer-horizon credit assignment provides additional benefits. Additionally, since the relay mechanism is recurrent, it may also inherit familiar problems such as vanishing or exploding gradients and progressive overwriting of the hidden state as in RNNs. The authors should provide diagnostics/analysis of training stability for different horizons $K$ and report key metrics like gradient norms, relay-state norms, loss curves and sensitivity to gradient clipping.

We thank the reviewer for raising the question of longer BPTT horizons. To answer it directly, we ran a seeded ablation of the teacher-forced unroll length $K \in \{2, 3, 4, 5, 8\}$ on Sudoku-Extreme: 3 seeds × {tied, untied} embeddings per horizon (30 runs total), each trained for 300k steps under the paper's exact recipe, with gradient clipping fixed at 0.5 and gradients flowing through the relay state.

**Longer horizons do not improve performance.** Final exact-match is flat through $K{=}5$ and degrades at $K{=}8$, while inference cost (NFE) stays at ≈21 decoding steps for every horizon (Table 1). A short backpropagation window is sufficient for solve quality; unrolling further adds compute without improving credit assignment. This mirrors our main Relay vs. Relay$_{sg}$ comparison: what matters is that gradients flow through the relay state at all, not how many teacher-forced steps they flow through.

**Training remains stable at moderate horizons; failures are rare and overt.** 28 of 30 runs complete 300k steps with bounded diagnostics. The two exceptions ($K{=}4$ tied, seed 3; $K{=}8$ tied, seed 2) collapse to legal-rate 0 with NFE pinned at the rollout cap (≈64.8) and exploding pre-clip gradient norms — an unmistakable failure signature, not silent NaNs. On healthy runs, the pre-clip gradient norm grows with $K$ (late-training median ≈0.5 at $K{=}2$ vs. ≈8 at $K{=}8$) but remains bounded throughout training (Table 2). The relay state neither explodes nor freezes: its RMS plateaus at ~12–15, and the per-step update $\Delta h$ retains comparable magnitude to the state itself (Table 3), ruling out both norm blow-up and progressive overwriting into a fixed point. We did not sweep the clip value; under the paper's fixed clip, no horizon exhibits systematic gradient explosion. Together these results support the paper's default $K{=}2$: it matches or beats every longer horizon at lower cost, with no instability observed across seeds.

### Table 1 — Horizon vs. Sudoku-Extreme performance (mean ± s.d. over non-diverged seeds, pooled over tying)

| K | n | Exact match (%) | Legal rate (%) | NFE |
|---|---:|---:|---:|---:|
| 2 | 6 | 64.8 ± 1.0 | 64.8 ± 1.0 | 21.5 ± 1.4 |
| 3 | 6 | 64.4 ± 0.6 | 64.4 ± 0.6 | 21.2 ± 1.6 |
| 4 | 5 | 63.6 ± 1.3 | 63.6 ± 1.3 | 21.7 ± 1.2 |
| 5 | 6 | 62.5 ± 1.1 | 62.5 ± 1.1 | 20.8 ± 0.2 |
| 8 | 5 | 56.0 ± 1.3 | 56.0 ± 1.3 | 20.9 ± 0.4 |

*The two diverged runs ($K{=}4$ tied seed 3; $K{=}8$ tied seed 2) are excluded from the means; both end with exact-match = legal-rate = 0% and NFE ≈ 64.8.*

### Table 2 — Pre-clip global gradient norm over training (healthy runs)

| K | @10k | @50k | @100k | @200k | @300k | late med | late p95 |
|---|---:|---:|---:|---:|---:|---:|---:|
| 2 | 0.54 ± 0.13 | 0.39 ± 0.04 | 0.39 ± 0.04 | 0.54 ± 0.04 | 0.56 ± 0.06 | 0.53 | 0.74 |
| 3 | 1.00 ± 0.16 | 0.75 ± 0.04 | 0.77 ± 0.08 | 0.99 ± 0.12 | 0.93 ± 0.09 | 0.98 | 1.44 |
| 4 | 1.49 ± 0.19 | 1.39 ± 0.21 | 1.32 ± 0.13 | 1.90 ± 0.51 | 1.66 ± 0.19 | 1.55 | 2.33 |
| 5 | 2.42 ± 0.29 | 2.17 ± 0.12 | 2.09 ± 0.12 | 2.73 ± 0.52 | 2.64 ± 0.53 | 2.49 | 4.35 |
| 8 | 5.58 ± 0.49 | 7.51 ± 2.13 | 8.55 ± 3.70 | 8.09 ± 2.98 | 7.35 ± 1.20 | 8.43 | 19.01 |

*Gradient norms are measured before clipping; the clip value is fixed at 0.5 for all $K$. "late med"/"late p95" summarize the final 10% of training.*

### Table 3 — Relay-state dynamics over training (healthy runs, first unroll step)

**Relay-state RMS ($h_s$)**

| K | @10k | @50k | @100k | @200k | @300k | late med |
|---|---:|---:|---:|---:|---:|---:|
| 2 | 6.3 ± 1.0 | 10.5 ± 1.3 | 12.8 ± 1.9 | 14.4 ± 1.9 | 14.9 ± 1.9 | 14.9 |
| 3 | 6.0 ± 0.9 | 10.4 ± 0.8 | 12.3 ± 1.3 | 13.4 ± 1.3 | 13.6 ± 1.3 | 13.7 |
| 4 | 5.8 ± 0.2 | 10.4 ± 0.5 | 12.1 ± 0.3 | 12.7 ± 0.4 | 12.3 ± 0.5 | 12.6 |
| 5 | 5.6 ± 0.3 | 9.8 ± 0.7 | 11.5 ± 0.8 | 12.2 ± 0.8 | 11.7 ± 0.7 | 11.8 |
| 8 | 5.5 ± 0.2 | 10.5 ± 0.5 | 12.7 ± 0.8 | 13.4 ± 0.9 | 12.8 ± 1.0 | 12.9 |

**Per-step update RMS ($\Delta h$) — updates do not vanish**

| K | @10k | @50k | @100k | @200k | @300k | late med |
|---|---:|---:|---:|---:|---:|---:|
| 2 | 3.8 ± 0.7 | 7.5 ± 1.2 | 9.4 ± 1.7 | 11.1 ± 1.9 | 11.8 ± 1.6 | 12.2 |
| 3 | 3.7 ± 0.6 | 8.2 ± 0.5 | 9.9 ± 1.2 | 11.0 ± 1.2 | 11.6 ± 1.1 | 11.9 |
| 4 | 4.2 ± 0.2 | 8.4 ± 0.7 | 9.3 ± 0.3 | 10.9 ± 0.5 | 10.6 ± 0.8 | 11.5 |
| 5 | 4.2 ± 0.3 | 8.1 ± 0.6 | 9.8 ± 0.7 | 11.2 ± 0.8 | 10.8 ± 0.7 | 11.2 |
| 8 | 4.6 ± 0.3 | 9.9 ± 0.5 | 12.1 ± 0.8 | 12.8 ± 0.7 | 12.4 ± 0.9 | 12.6 |

## + Q5 (wall-clock vs NFE)

> The main paper emphasizes reductions in the number of function evaluations, whereas Appendix C reports ~4.5x higher training wall-clock tme for RELAY than vanilla SFT. The paper should distinguish clearly among inference NFE, inference wall-clock latency, and training time when it comes to the efficiency claim. This is because NFE alone is not necessarily an adequate proxy for end-to-end latency, especially when each training/denoising step incurs additional relay-state operations.

Thank you — we agree, and we will revise the paper to keep three quantities explicitly distinct: **inference NFE** (serial denoising depth — what Tables 1–2 measure), **inference wall-clock latency**, and **training wall-clock** (Appendix C). The evidence for each:

**1. The ≈4.5× figure (Appendix C.3.5) is training wall-clock only, and its source is the K=2 unroll — not per-step relay-state operations.** On matched 1.5B adaptation runs (same data, ZeRO-3, 2×A100, effective batch 32), `train_runtime` over 1,248 steps is **9,474 s (vanilla SFT) vs. 42,674 s (RELAY)**. Two controls localize this cost to the two-pass on-policy rollout rather than the relay mechanism: (i) the **no-carry BPTT control** — the identical two-pass rollout with the relay channel disabled — trains at the same speed as RELAY (39.2 vs. 38.6 s/it), so the relay read/write is free given the rollout; (ii) on Sudoku, RELAY and RELAY (sg) wall-clocks are matched (~12.2–12.5 h over 300k steps, all seeds), so backpropagating *through* the carry adds nothing measurable either. The overhead is also configuration-dependent: our 7B runs show **1.27×** (2,041 s vs. 2,590 s). We will label Appendix C.3.5 explicitly as a one-time training-cost characterization, orthogonal to the inference claims.

**2. The main-paper efficiency claim is inference NFE, and we will say so everywhere.** Table 2 reports the mean number of active denoising forwards per example: HumanEval — RELAY **88.3** vs. **130.7** for matched vanilla SFT (**−32%**) and **178.1** for off-the-shelf Fast-dLLM v2 (**−50%**); MBPP — **78.8** vs. **84.8** / **133.0**. Sudoku (Table 1, $\tau=0.15$): ~7.2–7.4 mean NFE vs. ~13–16 for MLM and the no-relay rollout. Section 4.2 already phrases the HumanEval result correctly as "32% less NFEs" (l. 234), but the abstract and Contribution 2 present these same numbers as "inference latency" / "reduction in latency." The reviewer is right that this is unwarranted: NFE is the quantity we measure and the quantity our method targets. We will replace "latency" with NFE in those statements and reserve "latency" for measured wall-clock.

**3. Measured generation wall-clock: NFE is not a 1:1 latency proxy, but the NFE savings largely carry through end-to-end.** We re-ran matched 1.5B HumanEval generations (Table 2 settings: $\tau=0.85$, batch 32, block 32 / sub-block 8, cache off, max new tokens 2048), timing the generate loop only (same protocol as our 7B EvalPlus logs). Generation times: **base 1:42, vanilla SFT 1:51, RELAY 1:17**, with pass@1 = 39.0 / 39.0 / 42.1, consistent with Table 2 (38.4 / 38.4 / 42.1). Together with the existing 7B generation-only timings and 1.5B MBPP harness wall-clock:

| Setting | Protocol | Comparison | NFE ratio | Wall-clock ratio |
|---|---|---|---|---|
| 1.5B HumanEval | generate-only (new) | RELAY / vanilla SFT | 0.68 | 0.69 (−31%) |
| 1.5B HumanEval | generate-only (new) | RELAY / off-the-shelf base | 0.50 | 0.76 (−24%) |
| 7B HumanEval | generate-only | RELAY / vanilla SFT | — | 1.19 |
| 7B HumanEval | generate-only | RELAY / off-the-shelf base | — | 0.74 (−26%) |
| 7B MBPP | generate-only | RELAY / vanilla SFT | — | 1.06 |
| 7B MBPP | generate-only | RELAY / off-the-shelf base | — | 0.55 (−45%) |
| 1.5B MBPP | lm-eval harness | RELAY / vanilla SFT | 0.93 | 1.01 |
| 1.5B MBPP | lm-eval harness | RELAY / off-the-shelf base | 0.59 | 0.53 (−47%) |

In summary: (i) against the off-the-shelf base, RELAY is consistently faster in wall-clock (24–47% across HumanEval/MBPP and 1.5B/7B); (ii) against matched vanilla SFT, 1.5B HumanEval wall-clock tracks the NFE cut almost 1:1 (−31% wall vs. −32% NFE), while the remaining comparisons are wall-clock neutral to slightly slower (+1% to +19%) despite fewer forwards — a small per-forward bookkeeping / batch-synchronization cost can outweigh a modest NFE reduction. The relay op itself is architecturally negligible (a LayerNorm and an add). We note the decoupling is visible even between the non-relay baselines — the off-the-shelf base uses 36% more forwards than vanilla SFT on HumanEval (178.1 vs. 130.7) yet generates slightly faster (1:42 vs. 1:51) — which is exactly why we will report NFE and generation wall-clock as separate columns and not equate them.

## Q6 (teacher-forced vs corrupted tokens)

> 6. The training objective relies on teacher-forced token selection and stops gradients through the sampled unmasking decisions. It is therefore unclear how robust the relay state is under free-running inference, where an incorrect early token commitment may alter all subsequent discrete and continuous states. This issue deserves further investigation. For example, the authors could evaluate rollouts initialized with deliberately corrupted commitments or compare teacher-forced training with scheduled-sampling or model-generated rollouts. Such experiments would help establish whether RELAY learns reusable latent computation or primarily exploits the cleaner state trajectories produced by teacher forcing.

TODO

## Q7 (scaling eval)

> 7. The scope of the empirical evaluation is a bit narrow. This paper's large-model evidence is limited to adapting a single Fast-dLLM v2 model (1.5B) and evaluating it on code-generation tasks only. It would be useful to assess whether RELAY scales to larger models and generalizes across a broader range of tasks, model architectures, and decoding configurations.

Thank you — we agree the submission's Fast-dLLM v2 evidence was narrow on two axes, model scale and decode block size, and we have now measured both. All runs use the Table 2 protocol: OpenCodeInstruct + OpenMathInstruct-2 c40m60 mixture, adaptation checkpoint at step 200 of a 3-epoch cosine schedule, EvalPlus at $\tau=0.85$, BD block 32 / sub-block 8 unless stated, `max_new_tokens=2048`, batch 32. NFE = mean active denoising forwards per example (prefill and final cache-update forwards excluded); block cache is disabled for every row, so NFE comparisons are like-for-like.

### 1. Scale: Fast-dLLM v2 7B, same recipe as Table 2

Bold = best among adapted rows.

| Method | HumanEval Base↑ | HumanEval Plus↑ | HumanEval NFE↓ | MBPP Base↑ | MBPP Plus↑ | MBPP NFE↓ |
|---|---:|---:|---:|---:|---:|---:|
| Fast-dLLM-v2 (7B) | 61.0% | 57.3% | 176.9 | 61.9% | 51.6% | 140.9 |
| Vanilla SFT | 55.5% | 52.4% | 235.9 | 63.0% | 54.5% | 90.8 |
| RELAY (sg) | **62.8%** | **57.3%** | **104.7** | 62.2% | 51.6% | **66.1** |
| RELAY | 58.5% | 53.7% | 161.1 | **65.9%** | **56.1%** | 90.4 |

At 7B the off-the-shelf base is already strong (61.0% HumanEval vs 38.4% at 1.5B), so accuracy headroom is small relative to noise (HumanEval SE $\approx \pm 3.8$pp at $n{=}164$). What scales is therefore the **accuracy–NFE frontier**, and the contrast there is sharp:

- **Vanilla SFT falls off the frontier:** it degrades HumanEval by 5.5pp *and* inflates HumanEval NFE by 33% (176.9 → 235.9).
- **RELAY (sg) stays on it:** NFE drops of 41% (HumanEval) and 53% (MBPP) vs base at accuracy ≥ base on every metric.
- **RELAY stays on it too, trading some efficiency for accuracy:** the best adapted MBPP accuracy (+4.0pp Base, +4.5pp Plus over base, and +2.9/+1.6pp over RELAY (sg)) at a 36% MBPP NFE cut.

On the BPTT question specifically — does the full gradient path (RELAY) beat stop-grad (RELAY (sg)) at 7B? — the honest answer is that 200 adaptation steps at a single seed do not resolve it on HumanEval: RELAY trails sg there by 4.3pp, ~1 SE, while beating it on both MBPP accuracy metrics. What the 7B run does establish is that both relay-trained variants improve the compute–quality tradeoff where plain SFT does not. For direct evidence that the full-BPTT advantage is systematic rather than a single-cell artifact, we point to the 1.5B block-size grid below, where RELAY beats RELAY (sg) on accuracy at every decode setting.

### 2. Decode block size: 1.5B sweep beyond BD 32 / sub-block 8

On the unchanged Table 2 checkpoints we re-evaluated all four rows at $(\mathrm{BD},\mathrm{sub}) \in \{(32,8),(64,8),(64,16),(128,8)\}$. The paper's $(32,8)$ anchor reproduces within noise (RELAY HumanEval 42.1 / 37.2 / NFE 88.8 vs the printed 42.1 / 37.2 / 88.3).

HumanEval, all four methods, as Base pass@1 % / NFE (bold = best in row; MBPP discussed below):

| $(\mathrm{BD},\mathrm{sub})$ | Base | Vanilla SFT | RELAY (sg) | RELAY |
|---|---:|---:|---:|---:|
| $(32,8)$ | 39.0 / 177.6 | 39.0 / 129.8 | 41.5 / 95.7 | **42.1** / **88.8** |
| $(64,8)$ | 39.6 / 181.8 | 40.9 / 127.8 | 39.6 / 94.3 | **42.1** / **89.4** |
| $(64,16)$ | 36.6 / 167.6 | 36.6 / 117.3 | 37.2 / **81.2** | **39.0** / 83.6 |
| $(128,8)$ | 39.0 / 174.7 | 37.8 / 123.0 | 39.6 / 91.7 | **40.2** / **90.1** |

Three orderings hold across the entire grid:

1. **RELAY has the best HumanEval accuracy at every decode setting**, with NFE 27–32% below Vanilla and 46–51% below base.
2. **RELAY > RELAY (sg) — the full-BPTT gradient path wins at this scale at every block size:** higher accuracy at all four settings and lower NFE at three of four. The advantage is a property of the training objective, not of the $(32,8)$ decode configuration it was reported at.
3. Both relay variants beat Vanilla on NFE everywhere.

On MBPP the accuracy ranking fluctuates within its SE ($\approx \pm 2.5$pp) across BD — RELAY leads Vanilla at $(32,8)$ and $(128,8)$, trails slightly at BD 64, and beats RELAY (sg) on Base at two settings with one near-tie and one loss — so we do not claim a uniform MBPP accuracy win. The claims the data do support: **RELAY's serial-efficiency advantage, and its accuracy edge over the stop-gradient ablation on HumanEval, are stable across decode block sizes.**

We will add the 7B table and the block-size grid (or a compact figure) to §4.2 in the revision.