# Block-causal attention task — deliverables summary

Covers all 7 required deliverables from the task spec ("Claude Code task — Diagnose
future-block leakage and implement optional block-causal attention in BlockELF").
Repo state throughout: branch `main`, started at HEAD `938110d`; all code changes in
this task are currently uncommitted (not committed/pushed per standing instructions —
awaiting explicit request).

## 1. Code audit (BlockELF vs. BD3-LM)

`docs/block_causal_attention_audit.md`. Key findings, each with exact file/line
citations in that doc:

- `modules/model.py`'s `ELF.__call__` runs one shared, identically-masked transformer
  body for both the denoiser (`output`) and decoder (`decoder_logits`) heads.
- Fix A (`utils/block_utils.py::build_committed_context`, frozen T5 encoder) and Fix C
  (`modules/model.py` lines 149-171, ELF's own self-attention) both restrict clean
  queries to clean keys, but let every active query see **every** active key with no
  internal ordering — the gap the task targets.
- **The decoder/CE path was completely unmasked, in training (`train_step.py`'s
  `_decoder_branch`) and inference (`utils/generation_utils.py`'s
  `_dlm_decode_logits_batch`), under every existing config/flag.** This was the
  single largest, previously-unquantified finding.
- Self-conditioning/CFG helpers in `train_step.py` all correctly mirror the main
  denoiser's masking — no separate leak there.
- BD3-LM's exact `block_diff_mask` (`models/dit.py:30-74`, kuleshov-group/bd3lms)
  decomposed into M_BD/M_OBC/M_BC and compared term-by-term to BlockELF's mechanisms;
  BlockELF's committed/clean region is fully bidirectional across blocks (unlike
  BD3-LM's causal-across-blocks clean side, which is what licenses BD3-LM's
  KV-caching — a difference, not something this task changes).
- Frozen T5 encoder future-target-leakage: `x0_target` (the flow-matching regression
  label) is itself computed via bidirectional self-attention over the full active
  region, so it already depends on other active positions' true future content — a
  block-causal mask on the **model's** attention cannot remove this from the
  **training label**. Documented, not fixed (per the spec's explicit instruction not
  to touch T5/targets here).
- Special-token policy: existing Fix C already treats all prepended special tokens
  (time/self-cond-cfg/model-mode) as permanently "clean" queries that can never see
  active content — so they cannot relay active-region information today. This
  property is preserved by design in the new mechanism (§3) and re-verified for the
  decoder path specifically by a P1-A test (§4), since the decoder had never been
  exercised under any mask before this task.

## 2. Future-latent perturbation diagnostic (P0-A)

- Script: `src/scripts/block_causal_future_influence_probe.py` (reusable, re-runnable
  with `--rounds`/`--num_samples`/`--seed` args; writes a full JSON run manifest).
- Results: `docs/block_causal_future_influence.json`, explanatory
  `docs/block_causal_future_influence.md`.
- Run against **frozen T1f@40k weights**, exact deployed OWT inference config
  (`role_aware_uncond_attention=false`), rounds k=0/8/16/32/48, N=32 samples/round.
- **Headline result**: redrawing noise in the not-yet-committed future-active region
  at every step of the real 32-step SDE sampler changes **30-56% of the next
  committed block's argmax tokens** — purely a function of content that gets
  discarded and redrawn next round, with the committed context, the next block's own
  initial noise, and every model parameter held fixed. Even a single isolated
  denoiser forward call shows a future-noise sensitivity (5.7-7.9% RMS) comparable
  to, and at the largest round exceeding, a positive control that corrupts an entire
  real adjacent committed block (4.5-4.7% RMS). Reproducibility checks were exactly
  `0.0` at every round, confirming these are real effects, not numerical noise.
- Per the spec's explicit caveat: this establishes the hypothesis is **not vacuous**
  (the leak is large and consistent across rounds) — it does **not** by itself prove
  this dependence *causes* the repetition collapse, nor that removing it improves
  quality. That remains an open, untested question (see §7).

## 3. Opt-in block-causal mask builder + propagation

- `configs/config.py`: new `block_attention_mode: str = "legacy"` field
  (`"legacy" | "block_causal_denoiser" | "block_causal_both"`), independent of and
  orthogonal to the existing `block_train_legacy_attention`/`role_aware_uncond_attention`
  flags (neither flag's meaning was changed).
- `utils/block_utils.py`: two new pure functions —
  `compute_active_block_id(active_mask, boundary, block_size)` (per-position block
  index in target coordinates, `-1` sentinel off-active) and
  `build_role_attention_mask(is_clean, active_block_id=None)` (the shared, testable
  pairwise mask builder implementing the spec's exact `allow(q,j)` formula;
  `active_block_id=None` reproduces the original Fix C formula bit-for-bit).
- `modules/model.py`: `ELF.__call__` gained one new optional parameter
  (`role_active_block_id`), and its existing Fix-C mask construction now calls
  `build_role_attention_mask` instead of inlining the old two-line formula — a
  minimal, backward-compatible diff.
- `train_step.py`: `role_active_block_id` computed alongside `role_clean_mask` (gated
  on `block_attention_mode != "legacy"`), threaded through `get_z_input`,
  `get_sc_cond_and_uncond` (hence self-cond-CFG), and `_denoiser_branch`'s
  `state.apply_fn` calls. `_decoder_branch` only receives any mask at all when
  `block_attention_mode == "block_causal_both"` — `"block_causal_denoiser"` leaves it
  exactly as before (unmasked), by design (an explicit ablation of the denoiser only,
  not a claim that the committed output itself becomes block-causal).
- `utils/sampling_utils.py` / `utils/generation_utils.py`: `role_active_block_id`
  threaded through `_forward_sample_self_cond`, `_forward_sample`, `_ode_step`,
  `_sde_step`, `_sample_step_for_scan`, `_generate_samples_single_batch`, and
  `_dlm_decode_logits_batch`/`_dlm_decode_batch` (the latter two gained the ability to
  receive a mask for the first time ever). `generate_block_uncond` computes the mask
  per round and passes it to the denoiser sampler whenever `block_attention_mode !=
  "legacy"`, and additionally to the decoder calls only under `"block_causal_both"`.
- **Not wired**: `generate_block_cond` (WMT14/XSum) was left untouched — the spec's
  absolute constraint #4 says not to change those paths, and since
  `block_attention_mode` defaults to `"legacy"` and no non-OWT config ever sets it
  (enforced by `_validate_block_attention_mode`'s OWT-only guard), this is a safe,
  intentional scope decision, not an oversight.
- `train.py`: new `_validate_block_attention_mode` validator (mirrors the existing
  `_validate_block_train_legacy_attention` pattern exactly): rejects invalid mode
  strings, requires `use_block_revelation=True`/`use_staggered_noise=False`/
  `block_train_legacy_attention=False`/OWT-only data path whenever a non-`"legacy"`
  mode is set.

## 4. Tests

`src/tests/test_block_attention_mode.py`, 11 new tests, all passing, covering all 8
P1-A categories: pure mask-builder connectivity (4 blocks of 16, lower-block-triangular,
all-ones diagonal), legacy-formula bit-exactness, boundary/edge cases (k=0, partial
final block, padding combination), explicit committed/active connectivity assertions,
**actual model-output invariance** for both the denoiser (`block_causal_denoiser`) and
decoder (`block_causal_both`) heads under future-block perturbation (contrasted against
`legacy`, which is correctly shown to remain sensitive — a positive control proving the
test harness works), at 3 perturbation amplitudes and depth=4 (multi-layer), a smoke
train step (finite loss, params move) for both new modes, a loss-changes-vs-legacy
wiring proof, and `_validate_block_attention_mode`'s accept/reject matrix.

Full regression: **85/85 tests pass** (74 pre-existing + 11 new) — `legacy` mode is
confirmed bit-exact with every prior checkpoint's training behavior. A real end-to-end
smoke run of `generate_block_uncond` (fresh/untrained weights, tiny canvas) also
completed without error across all three modes, confirming the inference wiring beyond
the isolated-model unit tests.

## 5. Three minimal experiment configs

`src/configs/training_configs/train_owt_ELF-B_block16_armA_legacy_control_60k.yml`,
`..._armB_causal_denoiser_60k.yml`, `..._armC_causal_both_60k.yml`. All three are
byte-identical to T1f's own hyperparameters (`block_round_zero_mix=0.5`,
`prefix_corrupt_prob=0.15`, `prefix_corrupt_preserve_active_targets=true`, optimizer/
LR/schedule, batch size, seed=42, same pretrained fresh warm-start checkpoint,
`role_aware_uncond_attention=false`) except: `max_train_steps` lowered 80000→60000 (the
spec's recommended dense-checkpointing range), `checkpoint_keep` made explicit (16, vs.
T1f's implicit default 10, so none of the ~15 checkpoints across [4000,60000] get
silently pruned), `block_attention_mode` (the one deliberate per-arm difference:
`legacy`/`block_causal_denoiser`/`block_causal_both`), and `output_dir`/
`wandb_run_name`. All three validated cleanly against `train._validate_*`. **None of
these runs have been launched** — authoring only, per the standing gate.

## 6. What's implemented / tested / NOT yet tested

**Implemented and unit-tested**: the mask builder, its exact `allow(q,j)` semantics,
propagation to the denoiser (training + self-cond/CFG + inference sampler) and,
conditionally, the decoder (training + inference) — all under an opt-in flag that is a
no-op for every existing config/checkpoint (verified bit-exact).

**Measured (not just hypothesized)**: the magnitude of the current, unmasked model's
real dependence on future-active-block content, via the real-weights P0-A diagnostic
(§2) — large and consistent across rounds.

**NOT yet tested** (explicitly flagged, not silently skipped):
- **Phase 1 of P2** (inference-only diagnostic on frozen T1f@40k with the NEW masks
  swapped in at inference, small N=16-100, per the spec) has **not** been run. This is
  cheap (no training, reuses the existing checkpoint and the now-working mask
  plumbing) and would be the natural next step before committing to Phase 2's full
  training runs — see the recommendation below.
- **Phase 2** itself (the three authored configs, §5) has not been launched — no GPU
  training time has been spent under this task beyond the P0-A diagnostic forward
  passes.
- Whether `block_causal_both`'s decoder masking changes MAUVE/repetition/coherence in
  a matched-training setting is **completely open** — nothing in this task
  establishes that yet, by design (that's exactly what Phase 2 is for).
- The frozen-T5-target-leakage phenomenon (§1) is documented and its mechanism is
  understood, but no diagnostic was run to quantify *how much* of it survives a
  block-causal-trained model's actual loss landscape (e.g., by comparing training-loss
  curves or target-vs-prediction disagreement specifically attributable to it) — the
  spec explicitly scoped this as "document findings and design diagnostic tests," not
  "run and quantify," and no further action was taken beyond the audit doc's analysis.
- Special-token-as-relay: verified for the specific perturbation tested in P1-A test 5
  (decoder invariance under `block_causal_both`), but not exhaustively across every
  possible special-token configuration (e.g. `num_model_mode_tokens=0`,
  `num_self_cond_cfg_tokens=0` variants) — the mechanism (special tokens are always
  "clean," per Fix C's pre-existing convention, carried over unchanged) makes this
  low-risk, but it was not separately stress-tested for every token-count combination.

## 7. Recommendation

**Do not jump straight to launching the full Phase 2 three-way training comparison.**
The evidence collected so far (§2) establishes that the hypothesized leak is real,
large, and measurable — enough to justify building and testing the mechanism (§3-5),
which is now done and verified. It does **not** establish that removing the leak
improves generation quality; that is a distinct, unanswered question, and the spec is
explicit that "a quality drop from unseen masks is not proof against training with
that mask" (i.e. the reverse is equally true: a frozen-weight diagnostic showing a
masked model's degraded next-block distribution would say nothing about a *matched-
trained* masked model).

Concretely, the recommended next step is the spec's own **Phase 1 inference-only
diagnostic**: run `legacy`/`block_causal_denoiser`/`block_causal_both` inference on
frozen T1f@40k at small N (16-100), reporting repetition metrics, next-block
sensitivity (directly comparable to the P0-A numbers already measured), sample text,
and NFE. This costs little (no training, the plumbing is already built and tested) and
would catch an obviously-broken or obviously-promising mask-mode before committing GPU
time to three full 60k-step training runs. If that diagnostic is not clearly
disqualifying, the three authored Phase-2 configs (§5) are ready to launch as-is,
pending explicit approval — they are not blocked on any further code work.

**No claim is made that bidirectional/unmasked attention causes the repetition
collapse.** The project's own prior findings (T1f vs. ablation-B's LR-schedule result,
and the owt_146k discrepancy, where the *most* collapsed checkpoint ever measured had
the *lowest* PPL) already show that training dynamics (LR schedule, round-sampling
curriculum) have large, confirmed effects on this collapse independent of attention
structure. This task adds a second, independently plausible mechanism (future-block
attention leakage) to the list of candidates — it has not shown it is *the* cause, or
even *a* cause, of the observed collapse; only that it exists, is large, and is now
testable.
