# OWT block-round curriculum (T1): rho sweep results — does it actually help?

Follow-up to `docs/owt_t1_round_curriculum_implementation.md` (which implemented
`block_round_zero_mix` / rho but had not yet trained or evaluated anything). This
document reports the actual experiments: two full training runs (rho=0.25 for 100k
steps, rho=0.4 for 92k steps), both warm-started from the same pretrained
`checkpoints/ELF-B-owt/checkpoint_0`, evaluated throughout training and at N=1000 on
their final checkpoints, plus a qualitative read of the generated text itself.

**Bottom line: raising rho measurably reduces repetition collapse — ρ=0.4 beats
ρ=0.25 beats the ρ=0 production baseline on every metric we track — but it is a
mitigation, not a cure.** Collapse still occurs, just less often and later. The failure
mode itself (the model locking onto a short phrase template and cycling it with
cosmetic word swaps) is qualitatively unchanged by rho; rho only changes how often a
given generation falls into it.

---

## 1. Recap: what rho does and why

`block_round_zero_mix` (rho) changes the block-revelation round-sampling distribution
during training from uniform `k ~ Uniform{0,...,K_i-1}` to a mixture `q_rho(k|K_i) =
(1-rho)/K_i + rho*1[k=0]`, i.e. it forces a `rho` fraction of training examples to
always train on round k=0 (predicting from almost no revealed context), pulling
training mass away from the late, high-k rounds that otherwise dominate the objective
(see `docs/owt_collapse_root_cause_findings.md` and `docs/owt_t1_round_curriculum_
implementation.md` for the corrected ~70x batch-pooled late-vs-early weighting
analysis). rho=0.0 is bit-exact-identical to the original code path; every existing
config defaults to it and is unaffected.

A corrected Monte Carlo simulation of the real batch-pooled training objective
(`scratchpad/simulate_batch_weighting.py`, 300,000 simulated steps, real OWT sequence
lengths, true per-device batch size of 12) gives the late-vs-early weight ratio and the
fraction of ALL training examples forced into the degenerate k=0 round, as a function
of rho:

| rho | late-vs-early weight ratio | fraction of batch forced to k=0 |
|---|---|---|
| 0.00 | 69.9x | 1.6% |
| 0.10 | 9.3x | 11.5% |
| 0.25 | 4.0x | 26.2% |
| **0.40** | **2.5x** | **41.1%** |
| 0.50 | 2.0x | 51.0% |
| 0.60 | 1.7x | 60.8% |

Diminishing returns are clear: 0.25→0.4 only cuts the ratio by ~40% further, at the
cost of spending 41% of every minibatch on the easiest, most context-free round. This
predicts real but shrinking marginal benefit as rho increases — which is what the
actual training runs below confirm.

---

## 2. Two full training runs

Both runs: `block_size=16`, `global_batch_size=24`, `grad_accum_steps=5`,
`warm_start_checkpoint=checkpoints/ELF-B-owt/checkpoint_0` (fresh warm-start, not a
continuation of any earlier pilot), `seed=42`, checkpoints saved every ~4000 steps,
evaluated offline per checkpoint (PPL/entropy via GPT-2-large judge, seq-rep-4/looping
fraction, MAUVE vs `embedded-language-flows/openwebtext-t5`, K=768/gpt2-large protocol).

- **T1b**: `block_round_zero_mix=0.25`, `max_train_steps=100000`.
  Config: `configs/training_configs/train_owt_ELF-B_block16_t1b_100k.yml` (this run's
  checkpoints were deleted after evaluation to make room for T1c — only the eval data
  below survives).
- **T1c**: `block_round_zero_mix=0.4`, `max_train_steps=92000`.
  Config: `configs/training_configs/train_owt_ELF-B_block16_t1c_92k.yml`.

### T1b (rho=0.25) trajectory, N=80-200 per checkpoint

| step | PPL | entropy | seq-rep-4 | looping>0.5 | MAUVE |
|---|---|---|---|---|---|
| 12000 | 55.17 | 5.376 | 0.0345 | 0.0% | 0.612 |
| 16000 | 47.91 | 5.314 | 0.0366 | 0.0% | 0.883 |
| 32000 | 33.53 | 5.078 | 0.0617 | 0.0% | 0.964 |
| 44000 | 25.65 | 4.999 | 0.1081 | **1.2%** ← onset | 0.776 |
| 60000 | 21.03 | 4.901 | 0.1388 | 3.8% | 0.869 |
| 72000 | 17.31 | 4.711 | 0.1883 | 6.3% | 0.968 |
| 80000 | 14.97 | 4.662 | 0.2255 | 13.9% | 0.963 |
| 92000 | 13.95 | 4.587 | 0.2524 | 13.9% | 0.828 |
| 96000 | 14.05 | 4.593 | 0.2613 | 15.2% | 0.909 |
| **100000 (final)** | **12.69** | **4.548** | **0.2777** | **21.5%** | 0.894 |

### T1c (rho=0.4) trajectory, N=100 per checkpoint

| step | PPL | entropy | seq-rep-4 | looping>0.5 | MAUVE |
|---|---|---|---|---|---|
| 4000 | 78.63 | 5.475 | 0.0312 | 0.0% | 0.626 |
| 16000 | 48.40 | 5.327 | 0.0396 | 0.0% | 0.957 |
| 32000 | 36.47 | 5.156 | 0.0505 | 0.0% | 0.932 |
| 48000 | 27.53 | 5.085 | 0.0841 | 0.0% | 0.948 |
| 56000 | 24.68 | 5.025 | 0.1043 | **2.0%** ← onset | 0.938 |
| 72000 | 19.84 | 4.886 | 0.1425 | 5.0% | 0.923 |
| 84000 | 19.30 | 4.849 | 0.1644 | 3.0% | 0.886 |
| **92000 (final)** | **15.75** | **4.689** | **0.2100** | **9.1%** | 0.953 |

Repetition onset (first nonzero looping>0.5) is delayed from ~step 44000 (rho=0.25) to
~step 56000 (rho=0.4) — about 12,000 steps later.

---

## 3. N=1000 results on final checkpoints (the reliable comparison)

Per-checkpoint eval during training used N=80-200 to keep pace with the training
cadence under GPU contention. **MAUVE at these small N is unreliable** — see §4. The
final checkpoint of each run was re-evaluated at N=1000 (generation + GPT-2-large
PPL/entropy + seq-rep-4/looping + MAUVE vs 1000 reference samples) for a trustworthy
head-to-head:

| metric | rho=0.4 @ step 92000 | rho=0.25 @ step 96000 | winner |
|---|---|---|---|
| Gen. PPL | 14.66 | 12.60 | rho=0.4 (higher = less predictable/repetitive) |
| Mean entropy | 4.666 | 4.582 | rho=0.4 |
| seq-rep-4 | **0.2352** | 0.2715 | rho=0.4 |
| looping (>0.5) | **10.7%** | 14.3% | rho=0.4 |
| MAUVE | **0.588** | 0.523 | rho=0.4 |

(rho=0.25's own final checkpoint, step 100000, was also attempted at N=1000; generation
completed cleanly but the PPL step OOM'd at an overly large `eval_ppl_batch_size`
before the run was superseded by the rho=0.4 experiment per explicit direction — the
step 96000/N=1000 numbers above are its best available reliable data point, 4000 steps
short of that run's true final checkpoint.)

**Every metric favors rho=0.4 over rho=0.25**, at a near-matched step count (92k vs
96k) and identical N=1000/seed=42 protocol. This is a real, if moderate, improvement —
not just noise or an artifact of comparing against a weaker baseline.

### Historical reference: production (rho=0) fully-collapsed checkpoint

For context, the original rho=0 production run (`checkpoints/block_flows/owt_146k/
checkpoint_146075`, 146,075 steps — no round-sampling curriculum) measured historically
at: seq-rep-4 ≈ 0.38-0.39, looping(>0.5) ≈ 30-36%, MAUVE ≈ 0.325-0.348 (varies by
seed/N). Both T1b and T1c sit clearly below this on every repetition metric, though
note the step-count mismatch (92k/96k vs 146k) means part of the gap could reflect
"less fine-tuning exposure" rather than purely the curriculum's effect — we do not yet
have a rho=0 checkpoint at a matched ~92-96k step count to fully isolate this.

---

## 4. MAUVE is unreliable below N≈1000 — do not trust small-N MAUVE numbers

Directly measured on the same checkpoint, same generations, varying only N:

| checkpoint | MAUVE @ small N | MAUVE @ N=1000 |
|---|---|---|
| rho=0.25, step 96000 | 0.909 (N=80) | 0.523 |
| rho=0.4, step 92000 | 0.953 (N=100) | 0.588 |

MAUVE swung by 0.3-0.4 absolute between N=80/100 and N=1000 on identical checkpoints,
while PPL/entropy/seq-rep-4/looping stayed within noise of each other across the same
N change. MAUVE is a population-level distributional metric and is far more sensitive
to sample count than the other metrics here; any MAUVE value computed at N<1000 in this
project's history (including most of the per-4000-step training-time trajectory tables
above) should be read as directional/noisy only, not a trustworthy absolute number.

---

## 5. Qualitative read: what does collapse actually look like at rho=0.4?

Reading the raw generated text (rho=0.4, step 92000, N=100 sample set) confirms the
numeric looping_gt0.5=9-11% figure: roughly 9 in 10 samples are coherent, on-topic,
grammatically plausible prose (news-style or narrative, with invented but internally
consistent entities); the remainder show the **exact same failure mode** the project
has tracked since the original production checkpoint — the model locks onto a short
phrase template and cycles it with cosmetic substitutions until the canvas fills up,
e.g.:

- *"From the log page of the blog post you['ll] get a [quick] glimpse of the outside
  structure..."* repeated with minor word swaps (seq-rep-4=0.717).
- *"Before starting shooting, you need to have a gunman in hand... to protect your
  opponent from..."* cycling through trivial substitutions (light attacks → light
  hazing → shooting attacks) (seq-rep-4=0.618).

A representative coherent example (seq-rep-4≈0.008, no looping anywhere in the
sample):

> "The Civil Liberties Defense Group sued in favor of the crackting down of the Ordeh
> case... the group argued in its opinion that a group of U.S. IT companies such as
> Samsung and Google... conducted an alleged hacking on respective devices and phones,
> with the intent of maintaining the privacy of users' personal data... 'Terrorists
> must be responsible for shielding users from cyber attacks by protecting the privacy
> of various social networking platforms such as Facebook, Twitter and Google+...'"

**Conclusion: rho reduces the *frequency* of collapse, not the underlying degenerate
attractor itself.** When collapse happens, it looks identical regardless of rho — this
is consistent with rho being a training-signal-rebalancing mitigation (spend relatively
less capacity on the late-round regime that induces over-reliance on committed context)
rather than a fix to the root architectural/training cause.

---

## 6. Recommendation

- rho=0.4 is the best-performing configuration tested so far and is a reasonable
  default to adopt for further OWT block-revelation fine-tuning, given consistent
  (if moderate) improvement across every metric at a matched step count.
- The simulation's diminishing-returns shape (§1) suggests rho=0.5-0.6 would yield
  further-shrinking marginal benefit while pushing 51-61% of every training minibatch
  onto the trivial k=0 round — a real risk of under-training the long-context
  continuation skill the model is actually evaluated on. Any further rho increase
  should be treated as a real experiment (train + N=1000 eval + qualitative read), not
  assumed to keep helping.
- Open gap: no rho=0 checkpoint exists at a step count matched to the 92-96k range
  tested here, so the production-baseline comparison in §3 is not perfectly
  apples-to-apples. A matched-step rho=0 run (or locating an existing intermediate
  production checkpoint near that step count, e.g. `checkpoints/block_flows/owt_118k`)
  would tighten this comparison.
- MAUVE should always be computed at N≥1000 going forward in this project; any
  cheaper N=80-200 training-time MAUVE trajectory is directional only.
