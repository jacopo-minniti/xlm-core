

# Learned Relay Representations for Forward-Thinking Discrete Diffusion Models

*Benjamin Rozonoyer¹*†, *Jacopo Minniti²*†, *Dhruvesh Patel¹*, *Neil Band³*, *Avishek Joey Bose⁴˒⁵*, *Tim G. J. Rudner²˒⁶*, and *Andrew McCallum¹*

¹ University of Massachusetts Amherst  
² University of Toronto  
³ Stanford University  
⁴ Imperial College London  
⁵ Mila  
⁶ Vector Institute

† Equal contribution. Correspondence: brozonoyer@umass.edu.

## Abstract

When Masked Diffusion Models (MDMs) generate sequences through iterative refinement, the

rich internal computation over masked positions is discarded-forcing every subsequent refinement

step to recompute the valuable internal information stored as model representations. To avoid

a hard reset between denoising rounds, we propose Learned Relay Representations (Relay), a

method that allows MDMs to be "forward-thinking" when denoising-explicitly learning how to
propagate latent information for the benefit of future denoising steps. Relay introduces a differ-
entiable per-token channel that passes information between forward passes and is trained via

truncated backpropagation through time (BPTT). We show that this framework can be scaled to

state-of-the-art Diffusion Language Models (DLMs), and is seamlessly compatible with techniques

like block diffusion and KV caching. We first provide a thorough justification of the design choices

in Relay on a challenging Sudoku-based planning task. We then scale Relay to Fast-dLLM v2, a

state-of-the-art DLM, outperforming standard supervised finetuning on coding tasks while reducing

the inference latency by up to 32%. Our empirical results demonstrate that state-of-the-art DLMs

can be explicitly trained to relay latent information forward across decoding steps, advancing the
performance-latency Pareto frontier. We provide code for all our experiments.

## 1. Introduction

Masked Diffusion Models (MDMs) generate discrete sequences via iterative denoising [Austin et al.,

2021, Campbell et al., 2022, Sahoo et al., 2024, Shi et al., 2024]: starting from a fully masked canvas,

each forward pass unmasks a fraction of the remaining positions. The Transformer computes hidden

states at every position-including those still masked-but discards them at the end of each step,

beginning the next pass from the partially unmasked sequence alone. We call this the hard reset
problem: the only information that persists across steps is the discrete tokens just committed, leaving

MDMs with no way to accumulate intermediate continuous computation.

This matters because recurrent computation-unrolling a fixed-parameter model across many steps-

is exactly the structural property that recent work has tied to improved performance on difficult

reasoning tasks, as it effectively expands the function class the model can approximate [Gatmiry

et al., 2024, Saunshi et al., 2025, Li et al., 2024]. MDMs already perform many forward passes per

generation; the hard reset is what prevents any of that compute from being reused.

This raises a natural question: How can the sequential unmasking structure of MDMs support

recurrent computation that carries richer information across steps?

Our answer is Learned Relay Representations (Relay), a method that makes discrete diffusion models

forward-thinking: at each denoising step, alongside any newly unmasked tokens, the model carries its
last-layer hidden states forward as a learned relay, giving the next forward pass direct access to the
prior step's continuous computation. Simply piping these states forward, however, does not by itself

ensure they encode anything useful for what follows. Relay therefore trains the relay end-to-end

with truncated backpropagation through time [BPTT; Werbos, 1990], shaping it to be maximally

informative for the next several denoising steps and enabling a form of latent chain-of-thought across

the unmasking trajectory.

Contributions. We introduce Relay, which equips MDMs with learned relay representations-

continuous latent states passed forward across decoding steps and trained end-to-end via truncated

BPTT. Relay is architecture-agnostic and leaves the inference-time decoding procedure of MDMs

(unmasking schedule, sampling) unchanged; the only addition at inference is forwarding the relay

alongside the committed tokens. It is also compatible with prevalent DLM acceleration techniques,

including block diffusion [Arriola et al., 2025] and KV caching [Wu et al., 2025a,b].

To summarize, our key contributions are as follows:

1. We propose Relay, a general method for incorporating recurrent computation in MDMs by training

the model-via truncated BPTT-to pass a learned latent relay forward across decoding steps.

1. can train an MDMfromscratch or adapt a pre-trained MDMthrough lightweight adaptation.

2. We validate Relay at LLM scale through full-parameter adaptation of Fast-dLLM v2 1.5B [Wu

1. al., 2025b], outperforming standard supervised finetuning on coding tasks while reducing

inference latency by up to 32%.

3. We perform extensive ablations that map out the design space of Relay and validate our choices.

## 2. Background: Masked Diffusion Models

We tackle the hard reset problem in masked diffusion models by training them to pass along a

learned relay state. Before presenting our approach, Relay, we review the training and inference

procedure for Masked Diffusion Models (MDMs) [Shi et al., 2024, Sahoo et al., 2024] that Relay

builds upon.

Notation. We denote the vocabulary as V, including the [M] token. The space of sequences of length
L over the vocabulary is VL. Superscripts denote the position in the sequence, e.g., xi is the i-th token
in the sequence x ∈ VL. M(x) ⊆ [L] denotes the set of masked positions in the sequence x.

Training. The noising process proceeds by sampling a time t ∈ [0, 1] and masking each position in a
clean sequence x0 ∈ (V \ {[M]})L independently with probability αt, to obtain the noised (partially
masked) sequence xt. The coordinate-wise posterior distribution P(Xi0 = x i0 |Xt = xt) is denoted as
p(xi0 | xt). As noted in Zheng et al. [2024], this posterior depends on xt only through its masked
pattern and revealed tokens, not on the time t itself. The coordinate-wise posterior is parameterized
by a neural network denoted as piθ(· | xt) ∈ ∆ for i ∈M(xt) and is trained by minimizing the
1
weighted sum of cross-entropy losses for each masked position

-  1X  L(θ) = E x0,t,xt t i:xit=[M]

- - log piθ(xi0 | xt) . (1)

d
The coordinate-wise parametric posterior is implemented using embedding Embθ : V → R , un-
d |V| L×d
embedding UnEmbθ : R → R , and a transformer backbone fθ : VL → R that produce the
posterior distribution:

piθ(w | xt) =

eℓi(w)
P
w′∈V eℓi(w′) ,

We have assumed a linear noise schedule.

1

where ℓi(w) = UnEmbθ(fθ(Embθ(xt)))iw.

2

Inference. Generation proceeds along a decreasing time grid 1 = t0 > t1 > · · · > tK = 0, iteratively
unmasking positions from the all-masked sequence xt0 = ([M],...,[M])toafullyunmaskedsequence
xtK ∈ (V \ {[M]})L. At each step k, given the current partially masked sequence xtk, the model
computes logits ℓk for the per-position posterior distribution for each masked position i ∈M(xtk)
and token w ∈ V. An unmasking policy u(· | ℓk, xtk), which may be stochastic, then selects a set
of positions Uk ⊆M(xtk) to reveal, producing the next partially masked sequence xtk+1. Common
choices for u(· | ℓk, xtk) include unmasking a fixed fraction of the remaining masks at each step [Nie
et al., 2025] and confidence-based rules [Ben-Hamu et al., 2025, Kim et al., 2025, Patel et al.,

2025].

The Hard Reset Problem. After each inference step, MDMs discard the entire computational state

used to choose the newly revealed tokens. The next step starts again from xtk+1 alone. Thus, standard
MDM inference treats each partially masked sequence as a fresh prediction problem-a hard reset-
rather than as a continuation of an ongoing computation. Because models can only perform a constant

number of FLOPs in each forward pass, hard reset prevents the model from amortizing reasoning

across steps effectively. In the next section, we propose our solution to this problem: we learn a

continuous latent state that is passed across the steps of MDM inference.

## 3. Learned Relay Representations

To address the hard reset problem, we introduce a continuous differentiable state that is carried across
MDM inference steps and can circumvent the hard reset.

### 3.1. Augmented State Trajectories

The training of MDMs proceeds by sampling a data point x0 ∼ pdata, a time t ∼ U(0,1), and a
partially masked sequence xt under the noise schedule given the time t and the data point x0. During
inference, we have a discretized time grid 1 = t0 > · · · > tn = 0, and the corresponding inference
trajectory xt0,...,xtn obtained by using some unmasking policy u, where xt0 = {[M]}L. We wish to
pass a continuous state forward across decoding steps, that can carry intermediate computations

from the previous step which have not yet been realized as a decoded token. We can break down this

behavior into two primitives: amodel must produce a relay state hk at inference step k, and learn to
consume that relay state at step k+1. Figure 1 shows a schematic of the augmented state trajectory

produced by the model, where sk = (xtk,hk) is the augmented state at step k.

### 3.2. Training

Architecture. We parameterize the augmented dynamics with a backbone fθ, relay module Rθ, token
embedding Embθ, and unembedding head UnEmbθ (see Figure 1). At step k, the model maps the
current pair (xtk,hk) to the next relay state and per-position logits via

hk+1 = fθ(Embθ(xtk) +Rθ(hk)), ℓk = UnEmbθ(hk+1), (2)

initialized with h0 = 0. The per-position posterior piθ(· | xtk,hk) is read off from ℓk by a softmax,
exactly as in standard MDMs.

Since we only care about the terminal state xtn, we continue to provide supervision using the same
cross-entropy loss as in standard MDMs, and train the model to produce useful relay states hk that
help improve predictions K steps ahead using truncated BPTT. Specifically, instead of sampling

xt as in standard MDMs, we start from an all masked sequence xt0 = {[M]}L and roll out under
Equation (2) together with an unmasking policy u (see below), producing the augmented trajectory

(xt0,h0),...,(xtn,hn). The total training loss is the expected sum of per-step cross-entropies over

3

a [M][M] d [M] f

a b c d [M] f

Algorithm 1: Relay Training

<table>
 <tr>
  <th></th>
  <th>Input: model fθ, relay module Rθ,</th>
  <th>horizon K, UnEmb θ</th>
  <th></th>
 </tr>
 <tr>
  <td></td>
  <td></td>
  <td></td>
  <td></td>
 </tr>
 <tr>
  <td></td>
  <td>u,</td>
  <td>N,</td>
  <td></td>
 </tr>
 <tr>
  <td></td>
  <td>rate η</td>
  <td></td>
  <td></td>
 </tr>
 <tr>
  <td>1</td>
  <td>for t ∈ {1,...,N}do</td>
  <td>fθ</td>
  <td>fθ</td>
 </tr>
 <tr>
  <td></td>
  <td>= =</td>
  <td></td>
  <td></td>
 </tr>
 <tr>
  <td>3</td>
  <td>x0 ∼ pdata,</td>
  <td>h←0 + Rθ</td>
  <td>+ Rθ</td>
 </tr>
 <tr>
  <td>4</td>
  <td>end</td>
  <td></td>
  <td></td>
 </tr>
 <tr>
  <td>5</td>
  <td>L←0</td>
  <td>Emb</td>
  <td></td>
 </tr>
 <tr>
  <td>6</td>
  <td>∈ . . .</td>
  <td></td>
  <td></td>
 </tr>
 <tr>
  <td></td>
  <td></td>
  <td></td>
  <td></td>
 </tr>
 <tr>
  <td>7</td>
  <td></td>
  <td>x t k a [M][M] d [M][M] x tk+1 a</td>
  <td>d [M] f</td>
 </tr>
 <tr>
  <td>8</td>
  <td>ℓ←UnEmbθ(h)</td>
  <td></td>
  <td></td>
 </tr>
 <tr>
  <td>9</td>
  <td></td>
  <td>positions only</td>
  <td></td>
 </tr>
 <tr>
  <td>10</td>
  <td>U ∼</td>
  <td></td>
  <td></td>
 </tr>
 <tr>
  <td></td>
  <td></td>
  <td></td>
  <td></td>
 </tr>
 <tr>
  <td></td>
  <td></td>
  <td></td>
  <td></td>
 </tr>
 <tr>
  <td></td>
  <td></td>
  <td></td>
  <td></td>
 </tr>
 <tr>
  <td></td>
  <td></td>
  <td></td>
  <td></td>
 </tr>
 <tr>
  <td></td>
  <td></td>
  <td>both unembedded into logits for the</td>
  <td>cross-entropy loss and</td>
 </tr>
 <tr>
  <td></td>
  <td></td>
  <td></td>
  <td></td>
 </tr>
 <tr>
  <td></td>
  <td></td>
  <td>forwarded through the relay module</td>
  <td>Rθ (orange path) into</td>
 </tr>
 <tr>
  <td>14</td>
  <td></td>
  <td>the next step. Tokens are</td>
  <td>unmasked between</td>
 </tr>
 <tr>
  <td>15</td>
  <td></td>
  <td>steps (e.g. [M]→f at step k,</td>
  <td>at step k+1), while</td>
 </tr>
 <tr>
  <td></td>
  <td></td>
  <td></td>
  <td></td>
 </tr>
</table>

[M]→b,c
h provides a continuous, differentiable channel for informa-
tion that has not yet been committed to a discrete token.

the trajectory:

 n-1
X

k=0



L(θ) = E (3)
x0,ξ0:n-1

- log pi xi | x
θ 0 tk, hk,

X

i∈M(xtk)

where ξ0:n-1 denotes the exogenous randomness used by the unmasking policy along the rollout.
Unlike an externally observed conditioning variable, hk is an internal artifact of the rollout, part
of the computational trajectory rather than of the generated object. At inference time each step

carries forward the realized pair (xtk,hk), but only xtk is eventually decoded into text, while hk
serves as a differentiable memory channel for future predictions. The full procedure is summarized

in Algorithm 1; we derive the gradient estimator below.

Constructing rollouts. In order to perform truncated BPTT, we need to construct rollouts of the aug-

mented state trajectory under an unmasking policy u. Given the current augmented state (xtk,hk),
one step of rollout proceeds as follows:

- Position selection: Sample which positions to unmask, U ∼ u(· | ℓk, xtk). The policy may use the model's own logits ℓk.

- Token forcing: For each i ∈ U, commit the token from ground truth: x = x

- itk+1

- i0.

We teacher-force the token values (rather than sampling from the model's posterior piθ(· | xtk,hk))
because sampled values would inject errors that the rollout has no mechanism to correct. The position
sampler, by contrast, may use the model's own posterior without affecting the ideal minimizer: in

absence of the continuous channel this leaves the standard MDM training objective (Equation (1))

unchanged [Kim et al., 2026], and for the augmented-state trajectory the same argument applies

but a formal proof requires additional assumptions and is more involved.

Gradient estimation. We now derive the gradient estimator for one K-step window of the recurrence
Equation (2). Let ξk denote the exogenous randomness used in the sampled unmasking step at

1. :

Uk ∼ u(· | ℓk, xtk), and x itk+1 ←xi0 ∀i ∈ Uk. (4)

Conditioning on the realized ξ0:K-1, the per-window loss is

K-1

LK(θ;x0,ξ0:K-1) =XLk(ℓk,x0), (5)

k=0

4

where Lk is the per-step cross-entropy at step k (summed over the masked positions of xtk), and
ℓk, hk+1 are computed from (xtk,hk) via Equation (2). The discrete update xtk →xtk+1 is treated
as fixed after the rollout is sampled. Equivalently, this estimator sets ∂xtk+1/∂ℓk = 0 and does not
differentiate through the sampled unmasking decisions. The BPTT adjoints over the differentiable

relay state are then defined by

λK = 0,

⊤

λk = (∂hkℓk)

⊤

∇ℓkLk(ℓk,x0) +(∂hkhk+1)

λk+1, k =K-1,...,0. (6)

Throughout, ∂hkℓk and ∂θℓk denote the total derivatives along the single-step chain hk →hk+1 →ℓk,

i.e., ∂hkℓk = (∂hk+1UnEmbθ)(∂hkhk+1), and analogously for θ; the companion factor (∂θhk+1)⊤λk+1

below uses the direct partial of step k's transition only (hk held fixed). The boundary λK = 0 therefore
reads as "no downstream losses past step K-1." The corresponding sampled gradient estimator

is

K-1" ⊤ ⊤
(∂θℓk) ∇ℓkLk(ℓk,x0) + (∂θhk+1) λk+1

#

| {z } | {z } . (7)

∇θLK =X

BPTT through relay state

direct gradient from immediate cross-entropy

k=0

For a two-step truncation beginning at step k, we have λk+2 = 0, so the only downstream adjoint
is

λk+1 = ∂hk+1ℓk+1⊤ ∇ℓk+1Lk+1(ℓk+1,x0). (8)

The two-step gradient is therefore

k+1

X(∂θℓj)⊤∇ℓjLj(ℓj,x0)

- ⊤

- + (∂θhk+1)

∇θ (Lk +Lk+1) =

λk+1 .
}

j=k | {z

BPTT through relay state

| {z }

direct gradient from immediate cross-entropy

Thus, each step receives the local cross-entropy gradient through its logits ℓk, and the additional
recurrent gradient is back-propagated through the differentiable relay path hk →hk+1.

## 4. Experiments

Through our experiments we seek to address the following research questions:

RQ1 Does training to be forward-thinking with BPTT improve performance and latency?

RQ2 Does weight-tying Embθ and UnEmbθ have an impact on Relay, since fθ at the first layer
must learn to consume the UnEmbθ-aligned relay h from the last layer?

RQ3 Can we efficiently adapt state-of-the-art DLMs to use relay representations and improve

their performance-latency frontiers with negligible additional training FLOPs?

We first motivate the design choices for Relay with a thorough ablation on Sudoku. Subsequently, we

post-train Fast-dLLM v2 [Wu et al., 2025b], a state-of-the-art DLM, demonstrating the effectiveness

of Relay on model adaptation for DLMs.

### 4.1. Sudoku

Dataset. The objective of a Sudoku puzzle is to fill in a 9x9 board (of nine 3x3 sub-squares) with

digits 1-9 such that each row, column, and 3x3 square contains all the nine unique digits. A puzzle

has a minimum of 17 clues, which is a mathematical prerequisite for it to have a unique solution

[McGuire et al., 2012].

Setup. We choose the Sudoku-Extreme dataset [Wang et al., 2025] as a challenging benchmark that

allows us to focus on modeling choices without the risk of overfitting. We release a derived version

2

https://huggingface.co/datasets/brozonoyer/sapientinc-sudoku-extreme-timvink-sudoku-solver

2

5

80%

72%

64%

56%

48%

Sudoku Token Accuracy

20

25 30
Average rollout steps

35

75%

60%

45%

30%

15%

40

Sudoku Exact Match

- ♦ MLM

- ■ Rollout

- Relay (sg)

- ▲ Relay

- tied

- untied

- size ∝ τ

20

25 30
Average rollout steps

35

40

Figure 2: Accuracy-NFE frontier on Sudoku-Extreme validation. Each curve traces a single training method as

we sweep the inference confidence threshold τ ∈ {0.05,0.10,0.15,0.20,0.25}. A lower τ commits fewer cells per
forward pass and so spends more NFEs (rightward), and vice-versa. Shaded ribbons denote ±1 sample standard
deviation across three training seeds.

that augments each puzzle with a step-by-step solver trajectory, step count, and the set of deduction

strategies invoked, obtained by running the Sudoku solver of Vink [2024]

over every example;

3

the strategies field underpins the deduction-only evaluation slice in Table 1. For the experiments in
Figure 2we evaluate on the first 50k examples of the test split, which are representative in difficulty

(Appendix A.1.1). All methods use the same small Transformer backbone (∼ 7M parameters; full
architecture in Appendix A) with rotary position embeddings and are trained to convergence, in line

with our experimental protocol of comparing methods by their test-time performance versus latency

4
frontiers. Our predictor uses top-probabilities as confidence values ci, sorts by increasing 1 - ci,
and unmasks all positions whose cumulative confidence falls below a threshold τ, falling back on the

argmax if no such position exists. For Relay's on-policy training rollout we use a stochastic threshold

τ ∼N(µ = 0.15,σ = 0.1) for robustness (the threshold is a hyperparameter of the sampling decision
U ∼ u(· | ℓ, z) in Algorithm 1 line 10).

Baselines and ablations. We compare four training objectives that progressively turn on the com-

ponents of Algorithm 1, each instantiated with both tied and untied embeddings (whether Embθ and
UnEmbθ share weights). MLM [Sahoo et al., 2024, Shi et al., 2024] is standard uniform masked diffu-
sion: a single forward pass per training step (K=1), no relay (Rθ ≡0, so h←fθ(Embθ(z))), and no
inner rollout. Instead, the masked input z is drawn fresh each step by sampling t ∼ U(0,1) and mask-
ing each token of x0 independently with probability t. The remaining three objectives all share Relay's
on-policy position sampler u(· | ℓ, z) (Algorithm 1 line 10) and teacher-force the committed positions to
the values in x0 between passes (line 11), differing only in whether and how the relay channel is used

(a related rollout training procedure is studied by Kim et al., 2026). Rollout unrolls K=2 inner steps
but keeps Rθ ≡0soeachsteprecomputes h from Embθ(z) alone; this isolates the contribution of which
positions get committed between forward passes. Relay (sg) additionally enables the relay path Rθ(h)
inside the inner loop but stop-gradients h before feeding it back, so the backbone receives no temporal
credit across the K steps. Relay is the full method: K=2 BPTT through the relay (Algorithm 1). At
inference we sweep deterministic thresholds τ ∈ {0.05,0.10,0.15,0.20,0.25} and trace each method's
accuracy-NFE frontier; lower τ commits fewer cells per forward pass and so spends more NFEs.

**Results and analysis.** Figure 2 plots validation metrics at the latest checkpoint for each seed. Replac-

ing uniform masking (MLM) with the on-policy confidence-thresholded sampler under teacher forcing

of the unmasked values (Rollout) yields the first improvement. Turning the relay channel on (Relay

(sg)) contributes the next big jump, highlighting the importance of a soft state carried between

forward passes. Finally, replacing the stop-gradient with K=2 BPTT through the relay (Relay,
Algorithm 1) yields a further separation and the best accuracy-NFE frontier across thresholds.

We are able to trace this last separation of Relay over Relay (sg) to the fact that, at the same threshold

https://github.com/timvink/sudoku-solver
We use the xLM package (https://github.com/dhruvdcoder/xlm-core) for all small-scale experiments on Sudoku.

3

4

6

<table>
 <tr>
  <th></th>
  <th>Acc (%)</th>
  <th>Mean NFE</th>
  <th>Acc (%)</th>
  <th>Mean NFE</th>
 </tr>
 <tr>
  <td>Objective Tying</td>
  <td>unfiltered</td>
  <td>unfiltered</td>
  <td>deduction-only</td>
  <td>deduction-only</td>
 </tr>
 <tr>
  <td></td>
  <td></td>
  <td></td>
  <td></td>
  <td></td>
 </tr>
 <tr>
  <td></td>
  <td></td>
  <td></td>
  <td></td>
  <td></td>
 </tr>
 <tr>
  <td>×</td>
  <td></td>
  <td></td>
  <td></td>
  <td></td>
 </tr>
 <tr>
  <td>✓</td>
  <td>38.70%±2.09%</td>
  <td>12.54±0.31</td>
  <td>52.93%±3.08%</td>
  <td>10.45±0.33</td>
 </tr>
 <tr>
  <td>×</td>
  <td>35.55%±1.15%</td>
  <td>13.94±0.46</td>
  <td>54.35%±4.32%</td>
  <td>11.13±0.23</td>
 </tr>
 <tr>
  <td></td>
  <td></td>
  <td></td>
  <td></td>
  <td></td>
 </tr>
 <tr>
  <td></td>
  <td></td>
  <td></td>
  <td></td>
  <td></td>
 </tr>
 <tr>
  <td>×</td>
  <td></td>
  <td></td>
  <td></td>
  <td></td>
 </tr>
 <tr>
  <td></td>
  <td></td>
  <td></td>
  <td></td>
  <td></td>
 </tr>
 <tr>
  <td></td>
  <td></td>
  <td></td>
  <td></td>
  <td></td>
 </tr>
 <tr>
  <td>×</td>
  <td></td>
  <td></td>
  <td></td>
  <td></td>
 </tr>
</table>

Table 1: Sudoku exact match and mean NFE at τ = 0.15. Unfiltered reports performance on puzzles iterated from
the test split in dataset order; deduction-only restricts to puzzles whose solver trace requires Advanced/Master
heuristics (no recursive backtracking). Accuracies are % exact match, with sample s.d. across 3 training seeds.

See Appendix A.1.1 for more details.

τ, Relay commits more cells per forward pass while keeping the partial board legal - where a
board is legal when no row, column, or 3×3 box yet contains a repeated digit. Legality is a necessary
condition for correctness, and is well-defined at every intermediate denoising step, not only at the end.

Since the studied architectures cannot perform recursive search, we restrict this qualitative analysis

to a deduction-only cohort of 2,000 test puzzles for which the solver uses only human-like deduction
strategies (Advanced or Master heuristics; cohort construction detailed in Appendix A.1.1).

At the matched threshold τ = 0.15, Relay produces a fully legal final board 74.8% of the time versus

70.7% for Relay (sg) (+4.1 pp), and incurs 15% fewer row/column/box violations across the rollout

(0.90 vs. 1.06 on average per puzzle); these legality gains are uniform across the Advanced (+4.0 pp)
and Master (+4.1 pp) strata. In other words, BPTT teaches the relay to keep the partial board self-
consistent under more aggressive unmasking: at the same confidence threshold τ, Relay commits

more cells per forward pass while still honoring the row/column/box constraints, so the rollout

reaches the same accuracy in fewer total forward passes - producing the strict outward shift of the

(τ → accuracy-NFE) frontier in Figure 2. Table 1 reports the corresponding exact match and mean NFE
at τ = 0.15 on both the unfiltered test split and the deduction-only cohort: Relay attains the highest
exact match and the lowest mean NFE in every (slice, tying) cell, with a +4 to +6 pp gain over Relay

(sg) at uniformly lower NFE. Tying versus untying Embθ and UnEmbθ has only a marginal effect on any
objective (≤ 3 pp exact match across all rows), consistent with the small Sudoku vocabulary leaving

the residual stream ample capacity to carry both predictive and relay-bearing information.

### 4.2. Pretrained Model Adaptation: Fast-dLLM v2

Next, we investigate whether state-of-the-art DLMs can be efficiently adapted into Relay diffusion

models with a limited amount of finetuning, and whether this adaptation can improve their accuracy-

latency frontiers.

Base model. As our base model, we choose Fast-dLLM v2 (1.5B parameters) [Wu et al., 2025b], a

state-of-the-art DLM adapted from Qwen2.5 [Yang et al., 2024] by finetuning on the LLaMA-Nemotron

dataset [Bercovich et al., 2025].

Training. For Relay adaptation we apply supervised fine-tuning to all parameters for 200 optimizer
steps at effective batch size 32 on a 60,000-example mixture of filtered OpenCodeInstruct and

OpenMathInstruct-2 examples with a 40/60 code/math proportion (dataset and hardware details
in Appendix A.2.3). To make Algorithm 1 compatible with state-of-the-art DLMs that combine

block-autoregressive decoding with KV caching, we make two careful adaptations to the on-policy

rollout. First, we run the K=2 relay rollout only inside the active block of Fast-dLLM v2's BD3-LM-style
doubled (block-causal ⊕ block-bidirectional) attention [Arriola et al., 2025, Wu et al., 2025b], leaving

previously decoded blocks frozen so their inter-block KV cache is reused unchanged across both

passes. Second, within the active block we update the relay state h only at positions that are still

7

<table>
 <tr>
  <th>Method HumanEval MBPP</th>
 </tr>
 <tr>
  <td>Base↑ Plus↑ NFE↓ Base↑ Plus↑ NFE↓</td>
 </tr>
 <tr>
  <td>Fast-dLLM-v2 (1.5B) 38.4% 35.4% 178.1 46.8% 39.7% 133.0</td>
 </tr>
 <tr>
  <td>Vanilla SFT 38.4% 34.1% 130.7 43.9% 38.1% 84.8</td>
 </tr>
 <tr>
  <td>Relay (sg) 38.4% 35.4% 104.4 43.1% 39.2% 80.1</td>
 </tr>
 <tr>
  <td>Relay 42.1% 37.2% 88.3 46.6% 41.5% 78.8</td>
 </tr>
</table>

Table 2: Pretrained adaptation on Fast-dLLM-v2 (1.5B), evaluated at threshold 0.85. Average NFE is computed
as the mean per-example count of active denoising forward calls during batched sample generation, excluding

prompt prefill and final cache-update next-token forwards. Bold values are selected among adapted rows only,

excluding the off-the-shelf baseline.

masked: clean (already-committed) sub-block tokens contribute attention but their relay entries are
not overwritten, which keeps within-block sub-block KV cache entries valid as the block fills in.

Evaluation. Inference follows Fast-dLLM v2's confidence-based parallel decoding [Wu et al., 2025b]:

within each block, the backbone applies the token-shift head so masked positions are read from the

preceding token's logit row, samples are drawn with top-p filtering (p=0.95, temperature 0), and
a position unmasks when the probability of its sampled token exceeds a confidence threshold

τ,

while the argmax masked position in each active sub-block is always unmasked so every forward

makes progress. We use block length 32, sub-block length 8, and τ=0.85 for all HumanEval/MBPP
numbers below (including NFE in Table 2). The Plus columns report HumanEval+ and MBPP+ from
5
EvalPlus [Liu et al., 2023]-expanded unit-test suites released with the EvalPlus framework -in the

same Base/Plus layout used for code results in Wu et al. [2025b].

As in Sudoku, Relay pushes the accuracy-NFE frontier here: it attains the best raw NFE among

adapted methods on both HumanEval and MBPP, while also reaching the best accuracies. Notably,

on HumanEval, Relay even surpasses the vanilla SFT accuracy at 32% less NFEs (88.3 vs. 130.7),
demonstrating that the Relay improves both accuracy and the number of denoising steps required to

reach it.

#### 4.2.1. Training memory overhead

A natural concern is that BPTT through K=2 forward passes inflates training memory. Figure 3
profiles one micro-step on an A100 80GB. Each regime is shown with two curves: the solid trace

samples live GPU memory at every transformer-layer hook, and the dashed trace is its running

maximum, a high-water mark whose final value is the peak the run actually demanded.

Thus a

short-lived allocation can lift the dashed trace even if it is freed before the next solid-line sample.

The largest such transient-and the binding peak of the whole micro-step in both regimes-is the

cross-entropy backward through the vocabulary-projection head (lm_head), which materializes a
B×T×V fp32 grad-of-logits buffer at the start of bwd.

Relay's second forward raises the live trace by ≈5GiBthroughfwd2: the saved activations of forward 1
and the relay state h coexist with forward 2 to route credit through both passes (Algorithm 1). Most

of that elevation is autograd intermediates rather than saved-for-backward state, and PyTorch releases

it in a single step before the lm_head spike fires-live drops by ≈7GiB for Relay versus ≈2.7GiB
for vanilla, leaving the two regimes within ≈0.5GiB of each other just before the spike. Adding
the spike yields nearly identical peaks, 20.1GiB for Relay versus 21.2GiB for vanilla SFT-in fact,

Relay's larger pre-spike drop edges its peak slightly below vanilla's. This near-tie is structural rather

than incidental: Fast-dLLM v2's vanilla SFT forward already doubles both the sequence and the batch

(BD3-LM's [xt ∥x0] layout plus a complementary-mask copy along the batch), so each of Relay's two
forwards runs at half vanilla's per-pass batch and the two together demand memory comparable to

vanilla's single doubled forward. BPTT through K=2 thus does not double peak memory in this setup
(gradient checkpointing, ZeRO-3, non-fused CE)-Relay trades vanilla's in-forward batch doubling

https://github.com/evalplus/evalplus

5

8

<table>
 <tr>
  <th></th>
  <th></th>
  <th></th>
  <th>CUDA</th>
  <th></th>
  <th></th>
  <th></th>
  <th>micro-step</th>
 </tr>
 <tr>
  <td></td>
  <td></td>
  <td></td>
  <td></td>
  <td></td>
  <td>bwd</td>
  <td></td>
  <td></td>
 </tr>
 <tr>
  <td></td>
  <td></td>
  <td></td>
  <td></td>
  <td></td>
  <td></td>
  <td></td>
  <td></td>
 </tr>
 <tr>
  <td>10000</td>
  <td>fwd<br/>fwd</td>
  <td></td>
  <td></td>
  <td></td>
  <td></td>
  <td></td>
  <td></td>
 </tr>
 <tr>
  <td></td>
  <td></td>
  <td></td>
  <td>index<br/>SFT<br/>SFT</td>
  <td>alloc)</td>
  <td>RELAY<br/>RELAY</td>
  <td>alloc)</td>
  <td>175</td>
 </tr>
</table>

Figure 3: GPU memory during one training micro-step of Fast-dLLM v2 on an A100 80GB. Solid lines show the

live GPU memory at every decoder-layer forward/backward hook. Dashed lines show the running maximum of

live memory within the same micro-step (high-water mark). Phase labels (fwd, fwd2, bwd) mark each phase's
plateau. Relay carries higher live memory through fwd2, but its peak (≈ 20.1GiB) lands within ≈1GiB of
vanilla SFT's (≈21.2GiB); see main text and Appendix B for the mechanism.

for an explicit second pass-and we expect peak memory to stay comparable whenever the vanilla

baseline already pays a doubled-batch forward and the lm_head backward dominates. Per-phase
numbers and the profiling protocol are deferred to Appendix B.

## 5. Related Work

Discrete diffusion models [Austin et al., 2021], which apply the iterative denoising principles of

continuous diffusion [Ho et al., 2020, Song et al., 2020] to categorical sequences, have emerged as a

strong framework for language modeling. In particular, Masked Diffusion Models (MDMs) [Sahoo

et al., 2024, Shi et al., 2024], which generate sequences by iterative unmasking have been shown to

scaled well to larger models sizes [Nie et al., 2025, Ye et al., 2025, Wu et al., 2025a,b]. The same

diffusion style training that makes MDMs simple also limits what can be communicated between

denoising steps: rich internal representations are collapsed into sampled tokens before the next

step begins. Some recent works term the collapse of internal information as a "sampling wall" or

"information island" [Jo et al., 2025, Xia et al., 2026].

To address this, several recent approaches use a continuous relaxation or augmenteded state trajecto-

ries. CADD [Zheng et al., 2025] pairs each position with a continuous diffusion process. Soft-Masked

Diffusion [Hersche et al., 2025] pass output distributions or top-k predictions from the previous
step back into the input to the model for the next step. CADD [Zheng et al., 2025] augments each

discrete variable with a continuous variable that is trained using a continuous diffusion process in the

embedding space. VADD [Xie et al., 2025], on the other hand, trains a VAE atop discrete diffusion. All

these approaches rely on leveraging a continuous diffusion process to carry more information across

steps even though we ultimately only care about the discrete variables. In contrast, our approach

provides supervision through the discrete variables only.

MetaState [Xia et al., 2026] and Loopholing [Jo et al., 2025] introduce a continuous pathway that

carries hidden state across steps and train it without relying on continuous diffusion, which is quite

similar to our approach. MetaState adds a fixed-size working memory to frozen dLLMs and trains

it over multi-step denoising rollouts. Loopholing, on the other hand, simply injects the hidden

state from the previous step into the input of the current step, like our Relay (sg) setting in the

ablations, and trains the entire model. This allows the model to learn to use the hidden state for

9

future predictions. Relay goes one step further by training the hidden state end-to-end via BPTT

which allows the model to also learn to save the hidden state for future predictions.

## 6. Discussion

Summary of results. Masked diffusion models suffer from a hard reset between denoising steps: the
Transformer computes rich hidden states at every position-including those still masked-but discards

them at the end of each forward pass, so the only information that persists is the discrete tokens just

committed. Relay addresses this by carrying the last-layer hidden states forward as a learned relay

and training it end-to-end via truncated BPTT, so the model is explicitly rewarded for writing hidden

states that will be useful to future denoising steps. Empirically, the three components that constitute

Relay-a rollout-based training procedure, passing the hidden state forward across denoising steps,

and training the hidden state end-to-end via BPTT-each push the performance-latency frontier

on their own, and combine constructively. On Sudoku-Extreme, the full method attained the best

accuracy-per-NFE point on the Pareto frontier (Figure 2); on Fast-dLLM v2 it outperformed standard

supervised fine-tuning on coding tasks while reducing inference latency by up to 32%.

Limitations. Relay introduces two computational trade-offs. First, the relay mechanism adds a small

per-step overhead for reading and writing the continuous relay state, though the reduced number of

forward passes needed to reach a given accuracy can still yield a net inference-latency improvement.

Second, two-step BPTT during training increases live activation memory and per-step compute. In

our Fast-dLLM v2 profile, however, each Relay forward runs at half the batch of vanilla SFT's doubled

forward, so this added activation stays below the peak set by the vocabulary-projection (lm_head)
backward (Section 4.2.1, Appendix B), leaving observed peak GPU memory nearly unchanged.

Overall, while Relay requires more training time than vanilla MLM training, this training-time gap

can be amortized by improvements to the inference-time accuracy-latency frontier, and narrowed

with more careful engineering.

Outlook and future work. Relay is a meaningful step towards a non-greedy, forward-thinking

approach to iterative non-autoregressive generation, and there are several natural follow-up directions.

The relay state gives a diffusion model a continuous substrate on which to carry intermediate

computation across denoising steps; understanding what this state encodes, and whether it can be

probed or steered, is a promising direction for interpreting and improving latent reasoning in MDMs.

Because the relay mechanism is largely architecture- and modality-agnostic, applying it beyond

text-for example, to image or molecular discrete diffusion-is also a natural next step.

## 7. Conclusion

We introduced Relay to address the hard reset problem in MDMs by passing a continuous, differ-

entiable latent state across inference steps. By training a relay channel via truncated BPTT, we

demonstrated that discrete diffusion models can explicitly optimize intermediate representations for

future unmasking decisions, advancing the performance-latency Pareto frontier.

## Acknowledgments

DP, BR, and AM thank Michael Boratko for helpful initial discussions. DP and BR acknowledge support

from IBM under IBM Research Collaboration Agreement No. W1668553andfromtheNationalScience

Foundation under grant IIS-2106391. NB acknowledges support from an NSF Graduate Research

Fellowship, Quad Fellowship, and Mercor Graduate Fellowship. TGJR acknowledges support provided,

in part, by the Province of Ontario, the Government of Canada through CIFAR, the Vector Institute

for Artificial Intelligence, and by the Digital Research Alliance of Canada (alliancecan.ca).

10

### References

Jacob Austin, Daniel D. Johnson, Jonathan Ho, Daniel Tarlow, and Rianne van den Berg. Structured

denoising diffusion models in discrete state-spaces. In Neural Information Processing Systems, pages
17981-17993, 2021.

Andrew Campbell, Joe Benton, Valentin De Bortoli, Tom Rainforth, George Deligiannidis, and

A. Doucet. A continuous time framework for discrete denoising models. In Neural Information
Processing Systems, pages 28266-28279. Neural Information Processing Systems Foundation, Inc.

(NeurIPS), 2022. doi: 10.48550/arXiv.2205.14987. URL https://openreview.net/forum?id=
DmT862YAieY.

Subham Sekhar Sahoo, Marianne Arriola, Yair Schiff, Aaron Gokaslan, Edgar Marroquin, Justin T.

Chiu, Alexander Rush, and Volodymyr Kuleshov. Simple and effective masked diffusion language

models, 2024. URL http://arxiv.org/abs/2406.07524.

Jiaxin Shi, Kehang Han, Zhe Wang, Arnaud Doucet, and Michalis K. Titsias. Simplified and generalized

masked diffusion for discrete data, 2024. URL http://arxiv.org/abs/2406.04329.

Khashayar Gatmiry, Nikunj Saunshi, Sashank J. Reddi, Stefanie Jegelka, and Sanjiv Kumar.

Can

looped transformers learn to implement multi-step gradient descent for in-context learning?

In

Ruslan Salakhutdinov, Zico Kolter, Katherine Heller, Adrian Weller, Nuria Oliver, Jonathan Scarlett,

and Felix Berkenkamp, editors, International Conference on Machine Learning, volume 235 of
Proceedings of Machine Learning Research, pages 15130-15152. PMLR, 21-27 Jul 2024. doi:

10.48550/arXiv.2410.08292. URL https://proceedings.mlr.press/v235/gatmiry24b.html.

Nikunj Saunshi, Nishanth Dikkala, Zhiyuan Li, Sanjiv Kumar, and Sashank J. Reddi. Reasoning with

latent thoughts: On the power of looped transformers. In International Conference on Learning
Representations, 2025. doi: 10.48550/arXiv.2502.17416.

Zhiyuan Li, Hong Liu, Denny Zhou, and Tengyu Ma. Chain of thought empowers transformers to

solve inherently serial problems. In International Conference on Learning Representations, 2024.
doi: 10.48550/arXiv.2402.12875.

Paul J. Werbos. Backpropagation through time: what it does and how to do it. Proceedings of the
IEEE, 78(10):1550-1560, 1990. doi: 10.1109/5.58337.

Marianne Arriola, Aaron Gokaslan, Justin T Chiu, Zhihan Yang, Zhi-Hong Qi, Jiaqi Han, S. Sahoo,

and V. Kuleshov. Block diffusion: Interpolating between autoregressive and diffusion language

models, 2025. URL http://arxiv.org/abs/2503.09573.

Chengyue Wu, Hao Zhang, Shuchen Xue, Zhijian Liu, Shizhe Diao, Ligeng Zhu, Ping Luo, Song

Han, and Enze Xie. Fast-dllm: Training-free acceleration of diffusion llm by enabling kv cache and

parallel decoding. arXiv.org, 2025a. doi: 10.48550/arXiv.2505.22618.

Chengyue Wu, Hao Zhang, Shuchen Xue, Shizhe Diao, Yonggan Fu, Zhijian Liu, Pavlo Molchanov,

Ping Luo, Song Han, and Enze Xie.

https://arxiv.org/abs/2509.26328.

Fast-dllm v2: Efficient block-diffusion llm, 2025b. URL

Kaiwen Zheng, Yongxin Chen, Hanzi Mao, Ming-Yu Liu, Jun Zhu, and Qinsheng Zhang.

Masked

diffusion models are secretly time-agnostic masked models and exploit inaccurate categorical

sampling. In International Conference on Learning Representations, 2024. doi: 10.48550/arXiv.
2409.02908. URL https://openreview.net/forum?id=CTC7CmirNr.

Shen Nie, Fengqi Zhu, Chao You, Xiaojie Zhang, Jingyang Ou, and Jun Zhu. LLaDA: Large language

diffusion with autoregressive initialization, 2025. URL http://arxiv.org/abs/2502.09992.

Heli Ben-Hamu, Itai Gat, Daniel Severo, Niklas Nolte, and Brian Karrer. Accelerated Sampling from

Masked Diffusion Models via Entropy Bounded Unmasking, 2025.

Jaeyeon Kim, Kulin Shah, Vasilis Kontonis, Sham M. Kakade, and Sitan Chen. Train for the worst,

plan for the best: Understanding token ordering in masked diffusions. In International Conference
on Machine Learning, 2025. doi: 10.48550/arXiv.2502.06768. URL https://openreview.net/
forum?id=DjJmre5IkP.

11

Dhruvesh Patel, Tahira Naseem, Gaurav Pandey, M. Sultan, Andrew McCallum, and Ramón Fernandez.

Improved sampling from masked diffusion models with position contrastive guidance. In NeurIPS
2025 Workshop on Structured Probabilistic Inference & Generative Modeling, 2025. URL https:
//openreview.net/forum?id=e0WmOrWbtc.

Jaeyeon Kim, Jonathan Geuter, David Alvarez-Melis, S. Kakade, and Sitan Chen.

Stop training

for the worst: Progressive unmasking accelerates masked diffusion training, 2026. URL http:

//arxiv.org/abs/2602.10314.

Gary McGuire, Bastian Tugemann, and Gilles Civario. There is no 16-clue sudoku: Solving the sudoku

minimum number of clues problem via hitting set enumeration. Experimental Mathematics, 23(2):
190-217, 2012. doi: 10.1080/10586458.2013.870056.

Guan Wang, Jin Li, Yuhao Sun, Xing Chen, Chang-Le Liu, Yue Wu, Meng Lu, Sen Song, and Yasin

Abbasi-Yadkori. Hierarchical reasoning model. arXiv.org, 2025. doi: 10.48550/arXiv.2506.21734.

Tim Vink. sudoku-solver: a python Sudoku solver that traces the human-style strategies it uses.

https://github.com/timvink/sudoku-solver, 2024.

Qwen An Yang, Baosong Yang, Beichen Zhang, Binyuan Hui, Bo Zheng, Bowen Yu, Chengyuan

Li, Dayiheng Liu, Fei Huang, Guanting Dong, et al.

https://arxiv.org/abs/2412.15115.

Qwen2.5 technical report, 2024.

URL

1. Bercovich, Itay Levy, Izik Golan, Mohammad Dabbah, Ran El-Yaniv, Omri Puny, Ido Galil, Zach

Moshe, Tomer Ronen, Najeeb Nabwani, et al.

1. -nemotron: Efficient reasoning models.

arXiv.org, 2025. doi: 10.48550/arXiv.2505.00949.

Jiawei Liu, Chunqiu Steven Xia, Yuyao Wang, and Lingming Zhang.

Is your code generated by

ChatGPT really correct? rigorous evaluation of large language models for code generation. In

Neural Information Processing Systems, pages 21558-21572. Neural Information Processing Systems
Foundation, Inc. (NeurIPS), 2023. doi: 10.52202/075280-0943. URL https://openreview.net/
forum?id=1qvx610Cu7.

Jonathan Ho, Ajay Jain, and Pieter Abbeel. Denoising diffusion probabilistic models, 2020. URL

http://arxiv.org/abs/2006.11239.

Yang Song, Jascha Sohl-Dickstein, Diederik P. Kingma, Abhishek Kumar, Stefano Ermon, and Ben

Poole. Score-based generative modeling through stochastic differential equations, 2020. URL

http://arxiv.org/abs/2011.13456.

Jiacheng Ye, Zhihui Xie, Lin Zheng, Jiahui Gao, Zirui Wu, Xin Jiang, Zhenguo Li, and Lingpeng Kong.

Dream 7b: Diffusion large language models, 2025. URL https://arxiv.org/abs/2508.15487.

Mingyu Jo, Jaesik Yoon, Justin Deschenaux, Caglar Gulcehre, and Sungjin Ahn. Loopholing discrete

diffusion: Deterministic bypass of the sampling wall, 2025. URL http://arxiv.org/abs/2510.19304.

Kejing Xia, Mingzhe Li, Lixuan Wei, Zhenbang Du, Xiangchi Yuan, Qirui Jin, and Wenke Lee.

MetaState: Persistent working memory for discrete diffusion language models, 2026. URL http:

//arxiv.org/abs/2603.01331.

Huangjie Zheng, Shansan Gong, Ruixiang Zhang, Tianrong Chen, Jiatao Gu, Mingyuan Zhou,

Navdeep Jaitly, and Yizhe Zhang. Continuously augmented discrete diffusion model for categorical

generative modeling, 2025. URL http://arxiv.org/abs/2510.01329.

Michael Hersche, Samuel Moor-Smith, Thomas Hofmann, and Abbas Rahimi. Soft-masked diffusion

language models, 2025. URL http://arxiv.org/abs/2510.17206.

Tianyu Xie, Shuchen Xue, Zijin Feng, Tianyang Hu, Jiacheng Sun, Zhenguo Li, and Cheng Zhang.

Variational autoencoding discrete diffusion with enhanced dimensional correlations modeling,

2025. URL http://arxiv.org/abs/2505.17384.

Shansan Gong, Mukai Li, Jiangtao Feng, Zhiyong Wu, and LingPeng Kong.

Generative recursive

reasoning models. In International Conference on Learning Representations (ICLR), 2025. URL
https://openreview.net/pdf?id=Vxu6kcIjwV.

Dhruvesh Patel, Durga Prasad Maram, Sai Sreenivas Chintha, Benjamin Rozonoyer, and Andrew

McCallum. xLM: A python package for non-autoregressive language models. In Danilo Croce,

12

Jochen Leidner, and Nafise Sadat Moosavi, editors, Proceedings of the 19th Conference of the European
Chapter of the ACL (Volume 3: System Demonstrations), pages 445-456, Rabat, Morocco, March
2026. Association for Computational Linguistics. doi: 10.18653/v1/2026.eacl-demo.31. URL

https://aclanthology.org/2026.eacl-demo.31/.

13

## Appendix

### Contents

1 Introduction

2 Background: Masked Diffusion Models

3 Learned Relay Representations

3.1 Augmented State Trajectories . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . .

3.2 Training . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . .

4 Experiments

4.1 Sudoku . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . . .

4.2 Pretrained Model Adaptation: Fast-dLLM v2 . . . . . . . . . . . . . . . . . . . . . . .

1. Training memory overhead . . . . . . . . . . . . . . . . . . . . . . . . . . . .

1

1. 

3

1. 

3

1. 

5

1. 

8

5 Related Work

9

6 Discussion

10

7 Conclusion

10

Appendix

14

A Experimental Details

<table>
 <tr>
  <th>A.1 Sudoku . . . . . . . . . . . . . . . . . . . .</th>
  <th>. . . . . . . .</th>
  <th>.</th>
  <th>. 15</th>
 </tr>
 <tr>
  <td></td>
  <td></td>
  <td></td>
  <td></td>
 </tr>
 <tr>
  <td>A.1.1 Dataset . . . . . . . . . . . . . . . .</td>
  <td>. . . . . . . .</td>
  <td>.</td>
  <td>. 15</td>
 </tr>
 <tr>
  <td></td>
  <td></td>
  <td></td>
  <td></td>
 </tr>
 <tr>
  <td>A.1.2 Model Architecture . . . . . . . . . .</td>
  <td>. . . . . . . .</td>
  <td>.</td>
  <td>. 15</td>
 </tr>
 <tr>
  <td></td>
  <td></td>
  <td></td>
  <td></td>
 </tr>
 <tr>
  <td>A.1.3 Training Hyperparameters . . . . . .</td>
  <td>. . . . . . . .</td>
  <td>.</td>
  <td>. 16</td>
 </tr>
 <tr>
  <td></td>
  <td></td>
  <td></td>
  <td></td>
 </tr>
 <tr>
  <td>A.2 Fast-dLLM v2 . . . . . . . . . . . . . . . . .</td>
  <td>. . . . . . . .</td>
  <td>.</td>
  <td>. 16</td>
 </tr>
 <tr>
  <td></td>
  <td></td>
  <td></td>
  <td></td>
 </tr>
 <tr>
  <td>A.2.1 Dataset . . . . . . . . . . . . . . . .</td>
  <td>. . . . . . . .</td>
  <td>.</td>
  <td>. 16</td>
 </tr>
 <tr>
  <td></td>
  <td></td>
  <td></td>
  <td></td>
 </tr>
 <tr>
  <td>A.2.2 Model Architecture . . . . . . . . . .</td>
  <td>. . . . . . . .</td>
  <td>.</td>
  <td>. 16</td>
 </tr>
 <tr>
  <td></td>
  <td></td>
  <td></td>
  <td></td>
 </tr>
 <tr>
  <td>A.2.3 Fast-dLLM v2 hardware and</td>
  <td>. .</td>
  <td>.</td>
  <td>. 17</td>
 </tr>
 <tr>
  <td></td>
  <td></td>
  <td></td>
  <td></td>
 </tr>
</table>

15

B Fast-dLLM v2 memory profiling

17

14

### A. Experimental Details

#### A.1. Sudoku

##### A.1.1. Dataset

Sudoku Extreme. We train and evaluate on our derived dataset built on top of Sudoku-Extreme [Gong

1
et al., 2025, Wang et al., 2025] by running the solver of Vink [2024] over every puzzle.

The base

dataset consists of 9×9 Sudoku puzzles with 17 given clues, the minimum number compatible with a
uniquely solvable puzzle [McGuire et al., 2012]. Each puzzle is represented as a flat sequence of

length L=81 over a vocabulary of |V|=11 task tokens: digits {1,...,9},ablank/zerotokenfor unfilled
cells, and a mask token. The clue positions are treated as fixed and are not modified during inference;

the remaining 64 positions are mutable. Our derived version augments each puzzle with:

- trajectory: step-by-step board states from question to solution

- num_steps: number of solver calls to reach the solution

- strategies_used: set of human-like deduction strategies invoked cohort below)

(used by the deduction-only

We use the training split (3,831,994 puzzles) and evaluate on the test split (422,786 puzzles), and

validate on the first 100 batches at batch size 512 (51,200 puzzles) per checkpoint.

Deduction-only cohort. For the qualitative legality analysis of Section 4.1 we use the strategies_used
field described above to filter puzzles. Since the studied architectures cannot perform recursive search,

we keep only puzzles whose solver trace contains Advanced (Naked Pair, Hidden Pair, Naked Triple,
Hidden Triple, Naked Quad, Hidden Quad) or Master (X-Wing, Swordfish, Jellyfish, Forcing Chain)
strategies and never falls back on recursive backtracking. The resulting cohort contains 2,000 test

puzzles (1,933 Advanced + 67 Master).

Evaluation protocol for Table 1. Each cell of Table 1 aggregates the first N=2000 puzzles from the
Hugging Face test split in dataset order; for the deduction-only cohort, we keep the first 2,000 examples

whose solver trace uses Advanced or Master strategies without recursive backtracking.

##### A.1.2. Model Architecture

The backbone for all Sudoku experiments (Table 1) is a shallow rotary Transformer:

- Depth / width: L=4 layers, hidden dimension dmodel=384, feedforward width 4dmodel=1536

- Attention: H=6 heads (head dimension dmodel/H=64), rotary positional embeddings (rotary width 64)

- MLP: ReLU nonlinearities, dropout 0.1

- Vocabulary: digits {0, . . . , 9} plus special tokens, |V|=17

The Relay variant adds a differentiable carry channel following Jo et al. [2025]. At each inference

step the relay tensor ht from the previous step is normalized by an affine LayerNorm (εLN=10-5),
yielding δt = LNrelay(ht), and injected additively into the residual stream before layer zero: x←
Embed(xt)+δt. The outgoing relay state ht+1 is read from the final transformer block, while logits are
always produced from the same terminal hidden states. We initialize LNrelay with PyTorch defaults
(γrelay ←1,βrelay ←0). We implement all the models using the xLM [Patel et al., 2026] package,

which provides a unified interface for training and inference of non-autoregressive language models

making the ablations and experiments easy to reproduce.

Parameter counts (with and without weight tying) are:

• Baseline (MLM / rollout-buffer only): 7,105,536 untied; 7,099,008 tied

1
Derived dataset: https://huggingface.co/datasets/brozonoyer/sapientinc-sudoku-extreme-timvink-sudoku-solver.
Solver code: https://github.com/timvink/sudoku-solver.

15

- Relay: 7,106,304 untied; 7,099,776 tied

##### A.1.3. Training Hyperparameters

- Batch size: 512 (single GPU, bf16 mixed precision)

- Optimizer: AdamW, learning rate 5 × 10-4, weight decay 10-2

- LR schedule: constant with 2,000-step linear warmup, no decay thereafter

- Gradient clipping: global Frobenius norm 0.5

- BPTT unroll horizon: K=2 steps (Relay runs only)

- Confidence threshold: τ=0.15 (maximum softmax probability), perturbed by N (0, 0.12) during training and fixed at inference

- Validation: every 5,000 steps on 100 batches; threshold sweep τ ∈ {0.05,0.10,...,0.25}

- Total steps: 300,000; results reported in Table 1

#### A.2. Fast-dLLM v2

##### A.2.1. Dataset

**OpenCode/OpenMath c40m60 mixture for Fast-dLLM v2 adaption.**

For Fast-dLLM v2 adap-

tation, we use a 60k-example supervised fine-tuning mixture from nvidia/OpenCodeInstruct2
and nvidia/OpenMathInstruct-23, with 24k code examples and 36k math examples. We filter for
high-quality prompt-answer pairs, remove held-out evaluation contamination, format examples as

one-turn conversations, and cap sequences at 2048 tokens.

##### A.2.2. Model Architecture

Unlike standard MDMs, which denoise the entire token sequence globally, Fast-dLLM v2 models

[Wu et al., 2025b] a block-wise Markov process. By partitioning the sequence into blocks of size

D, it targets the local conditional distribution pθ(xb|xb t ,x<b 0 ). This localizes the diffusion process
while anchoring it to an autoregressive prefix, successfully bypassing the immense pretraining costs

associated with full-attention MDMs.

The core architectural shift lies in its attention topology. Fast-dLLM v2 concatenates the noised xt and
clean x0 sequences into a 2L-length tensor, governed by a full attention mask Mfull ∈ {0, 1}2L×2L
[Arriola et al., 2025]. This mask explicitly splits into three distinct functional roles:

- MBD: Enables intra-block bidirectional attention within each block.

- MOBC: Allows the noised block to attend to the completely denoised, clean prefix x<b. 0

- MBC: Enforces standard left-to-right causality among the clean tokens.

The 2L concatenation lets the noised and clean views be processed in a single forward pass. On top
of this, a complementary masking strategy trains on both a sampled mask m and its complement

m¯ = 1-m,sothatevery token in the input contributes supervision rather than only those masked
under m.

At inference, this topology enables hierarchical Key-Value caching-a major advantage over standard

MDMs, which typically require full-sequence recomputation at every denoising step. Completely

denoised blocks x<b are saved as read-only context, while a DualCache handles prefix and suffix
0
activations within the active, partially noised block xb t .

https://huggingface.co/datasets/nvidia/OpenCodeInstruct
https://huggingface.co/datasets/nvidia/OpenMathInstruct-2

2

3

16

##### A.2.3. Fast-dLLM v2 training hardware and parallelism

All adaptation runs use DeepSpeed ZeRO-3 with bf16 mixed precision and gradient checkpointing on

two NVIDIA A100 80GB GPUs, with per-device batch size 2 and gradient accumulation 16 (effective
batch size 32). For Relay adaptation, LNrelay uses zero-initialized γrelay (with βrelay=0), so early
forward passes approximate an identity relay until training updates γrelay [Wu et al., 2025b].

### B. Fast-dLLM v2 memory profiling

This section gives the protocol and per-phase numbers behind Figure 3, repeated below.

<table>
 <tr>
  <th></th>
  <th></th>
  <th></th>
  <th>CUDA</th>
  <th></th>
  <th></th>
  <th></th>
  <th>micro-step</th>
 </tr>
 <tr>
  <td></td>
  <td></td>
  <td></td>
  <td></td>
  <td></td>
  <td>bwd</td>
  <td></td>
  <td></td>
 </tr>
 <tr>
  <td></td>
  <td></td>
  <td></td>
  <td></td>
  <td></td>
  <td></td>
  <td></td>
  <td></td>
 </tr>
 <tr>
  <td>10000</td>
  <td>fwd<br/>fwd</td>
  <td></td>
  <td></td>
  <td></td>
  <td></td>
  <td></td>
  <td></td>
 </tr>
 <tr>
  <td></td>
  <td></td>
  <td></td>
  <td>index<br/>SFT<br/>SFT</td>
  <td>alloc)</td>
  <td>RELAY<br/>RELAY</td>
  <td>alloc)</td>
  <td>175</td>
 </tr>
</table>

Setup. We profile a single training micro-step of Fast-dLLM v2 on the OpenCode/OpenMath c40m60
mixture under the same hardware and parallelism as the main runs (Appendix A.2.3): two A100 80GB

GPUs, DeepSpeed ZeRO-3, bf16, and gradient checkpointing, with sequence length 2048 and per-
device batch size 2. Production runs use gradient accumulation 16; profiling forces accumulation
to 1 and replaces optimizer.step with a no-op so that the recorded peak is attributable to a single
forward/backward pair rather than to optimizer-state allocation.

Instrumentation. On every decoder-layer forward and backward hook we log memory_allocated
and max_memory_allocated from torch.cuda-the solid and dashed traces in Figure 3, respectively;
we call reset_peak_memory_stats() once at the start of the profiled micro-step so the dashed series
is a within-step high-water mark rather than a long-run accumulator. All measurements are taken in

eager mode with torch.compile and FlashAttention 2 disabled, so steps in the dashed roof correspond
directly to discrete kernel-level allocations. Phase labels (fwd, fwd2, bwd) are placed at each phase's
plateau in the dashed series. Horizontal axes are profiler event indices (88 for vanilla SFT, 174 for

Relay) and are not directly comparable across the two curves.

Per-phase peaks. The dashed all-time peaks settle at 20,618MiB (≈ 20.1GiB) for Relay versus
21,683MiB (≈21.2GiB) for vanilla SFT. In both regimes the peak is set at the start of bwd, when the
cross-entropy backward through lm_head transiently allocates a B×T×V gradient-of-logits buffer
that HuggingFace materializes in fp32 for numerical stability, on top of the bf16 logits tensor it is

differentiating. The effective batch B is not the same in the two regimes: Fast-dLLM v2's vanilla SFT
forward applies BD3-LM's complementary-mask doubling along the batch dimension-in addition

to the [xt ∥x0] doubling along the sequence dimension that both regimes share-whereas each of
Relay's two rollout forwards runs at the undoubled batch. At per-device batch size 2 (with T=2048,
V=151936), the fp32 buffer is therefore [4, 2048, 151936]×4B≈4.6GiB for vanilla but only half
that, ≈2.3GiB, for Relay. Relay offsets this smaller spike by retaining two forwards' activations: its
second forward elevates the live trace by ≈5GiB through fwd2-saved activations of forward 1 plus
the relay state hmust coexist with forward 2 to provide credit through both passes (Algorithm 1)-
reaching 17,057MiB at relay_fwd2_end, still below the 20,618MiB peak that the CE backward sets

17

one event later, so the live plateau through fwd2 does not become the binding peak. These two
asymmetries-vanilla's larger CE buffer versus Relay's heavier retained activations-roughly cancel,

leaving the peaks within ≈1GiB. The residual gap in Relay's favor is structural rather than allocator
noise: more autograd intermediates from forward 1 are released by the time the CE backward fires

than vanilla releases by the analogous event (∆live=-7,119MiB across this transition for Relay vs.
-2,727MiB for vanilla). Rank-1 traces reproduce both peaks within <0.1MiB, so Figure 3 shows
only rank 0.

18
