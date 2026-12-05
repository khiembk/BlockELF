# Block-causal future-latent dependency diagnostic (P0-A)

No-retraining measurement on FROZEN weights, exact deployed OWT inference config (`role_aware_uncond_attention=false`). Does not apply any new mask; measures how much the CURRENT model's next-committed-block output depends on active positions strictly beyond that next block. Nonzero dependence measures the hypothesized leak; it does not by itself prove the leak causes repetition (see docs/block_causal_attention_audit.md).

- Checkpoint: `/scratch/khiem.tran@ad.wsu.edu/elf_block/outputs/elf_b-owt-block16-t1f-rho050-prefixcorrupt-fixed-80k/checkpoint_40000` (step 40000)
- Config: `configs/training_configs/train_owt_ELF-B_block16_t1f_rho050_prefixcorrupt_fixed_80k.yml`
- block_size=16, canvas_length=1024
- Sampling: sde, steps=[32], cfg=[1], sde_gamma=1.5, self_cond_cfg_scale=[3]
- num_samples per round: 32, seed=12345

| k | boundary | denoiser v rel-change | decoder mean KL | decoder frac argmax changed | full-traj frac argmax changed | repro (should be 0) | positive-control v rel-change |
|---|---|---|---|---|---|---|---|
| 0 | 0 | 0.0787 | 0.07412 | 0.01953 | 0.5605 | 0.00e+00 | n/a (k=0) |
| 8 | 128 | 0.06134 | 0.02725 | 0.007812 | 0.4434 | 0.00e+00 | 0.03683 |
| 16 | 256 | 0.05743 | 0.02205 | 0.005859 | 0.418 | 0.00e+00 | 0.0467 |
| 32 | 512 | 0.06158 | 0.04139 | 0.01367 | 0.2969 | 0.00e+00 | 0.04457 |
| 48 | 768 | 0.05757 | 0.04256 | 0.02539 | 0.4082 | 0.00e+00 | 0.04489 |

Full numeric detail (TV distance, RMS magnitudes, exact position ranges) in the companion JSON file.

## Interpretation

(Measurement only — see the caveat at the end.)

- **Single denoiser-forward call**: redrawing all active-region noise strictly beyond
  the next block (272-1024+ positions, depending on round) while holding the committed
  context, the next block's own latent, the timestep, and all other conditioning fixed
  changes the next block's predicted velocity by 5.7-7.9% RMS (and the predicted clean
  content `x` by 32-42% RMS) across every round tested. `reproducibility` is exactly
  `0.0` at every round (re-running the identical base configuration is bit-exact), so
  these are real, non-noise effects, not floating-point jitter.
- **This single-call effect is comparable to, and at the largest rounds exceeds, the
  positive control**: redrawing ~250-750 future active positions' noise changes the
  next block's predicted velocity by about as much as replacing an entire adjacent,
  real, already-committed 16-token block with random tokens (e.g. at k=48: future-noise
  effect 5.8% vs. committed-block-flip effect 4.5%). The model's immediate next-block
  decision is, in this single-call sense, nearly as sensitive to what will later be
  silently discarded and redrawn as it is to the actual, permanent committed content.
- **Isolated decoder-forward call** (splicing an independently-redrawn tail directly
  into one fixed, already-fully-denoised `z_final`, isolating the decoder head from
  the solver trajectory): a comparatively small effect, 0.6-2.5% of next-block tokens'
  argmax flips, KL 0.02-0.07 nats. A single decode call, given an already-resolved
  latent, is not very sensitive to an artificial tail swap.
- **Full multi-step trajectory** (the actual 32-step SDE sampler, independently
  redrawing future-active noise at *every* step rather than splicing once at the end):
  a much larger effect — **30-56% of the next block's argmax tokens differ** purely as
  a function of what noise gets drawn for the far-future active region during the
  iterative refinement process, with no change to the committed context, the next
  block's own initial noise, or any model parameter. This is the single most
  consequential number in this diagnostic: across 32 real denoising steps, the
  compounding influence of future-region noise is large enough to flip roughly a
  third to over half of the tokens that actually get committed.
- No clear monotonic trend with round `k` (effect sizes are roughly flat from k=0
  through k=48) — this does not look like an early-round-only artifact.

**Caveat (per task spec — do not over-read this)**: this demonstrates that the
*current, fully-unmasked* model's next-committed-block decision has large, real,
measurable dependence on content that will never actually persist (it is redrawn from
scratch next round). It does **not** by itself establish that this dependence is what
*causes* the observed repetition-loop collapse, nor that removing it (via P1's
block-causal mask) will *improve* generation quality — both are open questions for
P2's matched-training comparison. What this result does establish is that the
hypothesis is not vacuous: the leak is large enough, and consistent enough across
rounds, to be a plausible mechanism worth the P1/P2 investment.
