# OWT Stage-1 conservative-finetune task: findings, implementation, and status

Scope: OWT Stage 1 only. This document is the deliverable summary for the task
"Fix BlockELF Stage-1 OWT Training Degeneration (Without Changing Sampling)." Per the
task's own invariant ("Do not launch multi-hour GPU training without the user's
approval"), **no new training was launched**. Everything below is: a code audit,
small opt-in implementations with unit tests, authored-but-not-launched ablation
configs, and one offline re-evaluation (inference, not training) that resolved a
flagged discrepancy.

Branch: `main`. Starting commit: `1c4a3ab` (clean working tree, confirmed via
`git status` before any edits, per the task's own invariant 6).

---

## 1. Audit findings: confirmed facts vs. hypotheses

### 1.1 Confirmed: the LR schedule horizon ignores `max_train_steps`

`train.py` computed `num_train_steps = steps_per_epoch * config.epochs` (full-epoch
horizon) unconditionally, then derived `num_optimizer_steps = num_train_steps //
grad_accum_steps` and fed that into `create_learning_rate_fn` as the schedule's
horizon. `config.max_train_steps` was read nowhere in this computation — it only caps
the training LOOP (`hit_max_train_steps = global_step >= config.max_train_steps`),
breaking out early. **Confirmed by direct code reading, not assumption.**

Impact: **zero** for every existing config — all of them use
`lr_schedule="constant"`, which is horizon-independent. This only matters for an
opt-in `lr_schedule="cosine"` pilot run combined with `max_train_steps` (e.g. a
40k-60k-step ablation) — the schedule would decay over the full ~405716-step OWT
epoch instead of the intended short horizon, meaning a "cosine to a low floor by
step 50k" pilot would barely have decayed at all by then.

The unit-conversion side (minibatch → optimizer-update units via `//
grad_accum_steps`) was already correct — confirmed by tracing `current_lr =
lr_schedule((global_step - 1) // grad_accum_steps)`'s logging-only usage and
`num_optimizer_steps = num_train_steps // grad_accum_steps`'s existing floor-division
convention. Only the horizon *value* fed into that already-correct machinery was wrong.

**Fix**: `utils.train_utils.compute_effective_train_microsteps` (new, pure, unit
tested) + opt-in `config.lr_schedule_respect_max_train_steps: bool = False`. Default
False is bit-exact with history for every existing config. See §2.

### 1.2 Confirmed: `blr`→`lr` derivation and effective LR

`config.lr = config.blr * (total_batch_size * grad_accum_steps) / 256` only fires
when `config.lr is None or config.lr <= 0`. T1f's `blr=0.001`, `global_batch_size=24`,
`grad_accum_steps=5` → effective `lr = 0.001 * (24*5)/256 = 0.00046875`, matching the
task spec's own stated figure exactly. An explicit positive `lr:` in a YAML bypasses
this derivation entirely (confirmed: Ablation B/D's `lr: 5.0e-5` is read as-is, `blr`
is never consulted). Confirmed via direct computation and config-loading test (see §2).

### 1.3 Confirmed: `optax.MultiSteps` / gradient accumulation semantics

`get_optimizer` wraps the inner optimizer (`muon`/`adamw`) in
`optax.MultiSteps(inner, every_k_schedule=grad_accum_steps)` whenever
`grad_accum_steps > 1`. The inner optimizer's own step counter (which the LR schedule
reads) only advances on an actual flushed update, i.e. once per `grad_accum_steps`
minibatches — this is exactly why `num_train_steps` must be converted to
optimizer-update units (`// grad_accum_steps`) before being handed to
`create_learning_rate_fn`, which the existing code already did correctly (§1.1).
`optax.contrib.muon` itself was not modified or re-examined beyond confirming it's
used exactly as before — no optimizer-algorithm changes were made, per the task's own
instruction not to change it in the first ablation.

### 1.4 Confirmed: `role_clean_mask` is hardcoded in training, independent of `role_aware_uncond_attention`

`train_step.py` sets `role_clean_mask = clean_mask[:, :, 0]` unconditionally whenever
`use_block_revelation=True and not use_staggered_noise` — this is **training-time**
Fix C, and it is **completely independent** of `config.role_aware_uncond_attention`,
which only affects `utils.generation_utils.generate_block_uncond` (inference). This
means **every existing OWT block-revelation checkpoint was trained with role-aware
denoiser self-attention, but is evaluated at inference with
`role_aware_uncond_attention: false` (legacy, unrestricted)** — a train/inference
attention *mismatch* that has never been tested as a controlled variable before.
Confirmed by reading every one of the six places `role_clean_mask`/
`denoiser_attention_mask` are consumed in `train_step.py` (self-conditioning pre-pass,
`get_sc_cond_and_uncond`, main denoiser branch) — all six read from the single
assignment point, and `modules/model.py`'s own docstring confirms
`role_clean_mask=None` reproduces *exactly* the same fully-unmasked attention
semantics `role_aware_uncond_attention=false` already uses at inference (not an
approximation).

**Not touched**: the frozen T5 encoder's own `encoder_attention_mask` /
`build_committed_context` (Fix A, preventing active-target leakage into the clean
committed-prefix embedding) is a *completely separate* mechanism, computed before
`role_clean_mask` is even assigned, and is never read by anything this task changed.

**Fix (an independent, controlled ablation — NOT a claim it's better)**: opt-in
`config.block_train_legacy_attention: bool = False`. Default False is bit-exact with
history. See §3.

### 1.5 Confirmed: `prefix_corrupt_preserve_active_targets` is already correctly isolating targets

Pre-existing fix from the prior MAUVE-audit task (`docs/prefix_corruption_isolation_results.md`)
— **not undone, not touched**. T1f's own config already has it `true`. T1f mixes
`block_round_zero_mix=0.5` and `prefix_corrupt_prob=0.15` changes simultaneously
relative to T1e — confirmed there is no existing clean one-variable A/B for either of
those two parameters alone; Ablations A/B/C/D hold both fixed at T1f's values so they
isolate LR and attention only, not rho/corruption (see §4).

### 1.6 Confirmed: warm-start vs. resume auto-detection

`train.py`: if `config.resume` is falsy, it checks `config.output_dir` for existing
checkpoints and silently sets `config.resume` to `output_dir` if any are found
(auto-resume) — **only then** does
`if config.warm_start_checkpoint and not config.resume` decide whether to warm-start.
This logic was previously inline and untested in isolation; extracted into
`utils.checkpoint_utils.resolve_auto_resume` (pure, now unit tested — see §7) without
changing its behavior. Confirmed: a genuinely fresh/unique `output_dir` (every
Ablation A/B/C/D config uses one, verified never pre-existing on disk) cannot
auto-resume a different run's checkpoints — there is nothing there to find.

### 1.7 Disputed / open hypotheses (NOT claimed as proven)

- Whether `block_train_legacy_attention=true` (Ablation C) measurably changes
  repetition/MAUVE is **untested** — authored, not run.
- Whether a low, cosine-decayed LR (Ablation B) prevents or delays the
  repetition-collapse-with-more-steps pattern is **untested** — authored, not run.
- Whether rho=0.5 specifically (vs. the target-isolation fix) drives T1f@80000's
  local-incoherence pattern (documented in
  `docs/t1f_checkpoint_sweep_and_mauve_repetition_findings.md` §4) remains
  unisolated — no new experiment in this task addresses it directly (Ablations
  A/B/C/D hold rho fixed).

---

## 2. LR schedule horizon fix

**Files changed**: `src/utils/train_utils.py` (new `compute_effective_train_microsteps`;
new cosine-only validation in `create_learning_rate_fn`), `src/configs/config.py` (new
`lr_schedule_respect_max_train_steps: bool = False`), `src/train.py` (new
`_validate_lr_schedule_horizon`, called alongside the existing validators; swapped
`num_train_steps = steps_per_epoch * config.epochs` for the new helper call).

Default (`lr_schedule_respect_max_train_steps=False`, the only value every existing
config has) is bit-exact with history for any `max_train_steps` value — verified by a
dedicated test (`tests/test_lr_schedule_horizon.py`), not just by code reading.

New cosine-only safety checks (never engage for `schedule="constant"`, so no existing
config is newly constrained): reject `num_warmup_steps >= num_train_steps`; reject
`min_lr > learning_rate`.

## 3. `block_train_legacy_attention` opt-in training ablation

**Files changed**: `src/configs/config.py` (new
`block_train_legacy_attention: bool = False`), `src/train_step.py` (one conditional
assignment: `role_clean_mask = None if legacy_train_attention else clean_mask[:, :, 0]`
— every downstream consumer reads this single variable, so the fully-unmasked
behavior propagates identically to all three forward-pass sites without further
changes), `src/train.py` (new `_validate_block_train_legacy_attention`, mirroring the
existing `block_next_loss_weight`/`prefix_corrupt_prob` validators' OWT-only /
`use_block_revelation`-required / `use_staggered_noise`-incompatible preconditions).

Mechanism proof (`tests/test_block_train_legacy_attention.py`,
`test_role_clean_mask_none_lifts_fix_c_restriction`): directly on `modules.model.ELF`,
confirms `role_clean_mask=<mask>` keeps "clean" (committed) position outputs invariant
to active-position content changes, and `role_clean_mask=None` makes them sensitive —
i.e. the flag genuinely lifts the restriction, not a silent no-op. (Required one
model-initialization fix: `FinalLayer`'s output kernel is zero-initialized, so a
freshly-initialized model's output is exactly zero everywhere regardless of input,
which would make any such comparison vacuous — worked around with one manual gradient
step against a nonzero target before comparing, the same pattern already established
in this repo's other tests for the identical reason.)

## 4. Checkpoint retention for dense early checkpointing

**File changed**: `src/configs/config.py` (new `checkpoint_keep: int = 10`, threaded
through all three periodic `save_checkpoint(...)` call sites in `src/train.py` via
`keep=getattr(config, "checkpoint_keep", 10)`; the separate `best/`-tracker
`save_checkpoint(..., keep=1)` calls are untouched, by design). Default 10 is
bit-exact with the previous hardcoded value. Without this, a dense 2k-4k-step
checkpoint cadence over a 40k-60k horizon (15-25 saves) would have the earliest
checkpoints silently pruned by the historical `keep=10` default well before training
finishes — exactly the failure that left only `checkpoint_92000` for T1c earlier in
this project. Ablations A/B/C/D all set `checkpoint_keep: 15`.

## 5. Ablation configs A/B/C/D — authored, NOT launched

| ID | File | LR | Train attention | vs. A |
|---|---|---|---|---|
| A (matched control) | `configs/training_configs/train_owt_ELF-B_block16_ablationA_matched_control_50k.yml` | blr=0.001, constant (≈4.6875e-4, matches T1f) | role-aware (current, default) | — |
| B (low LR) | `..._ablationB_lowlr_cosine_50k.yml` | lr=5e-5, cosine → min_lr=5e-6, `lr_schedule_respect_max_train_steps: true` | role-aware (unchanged from A) | LR only |
| C (train/infer match) | `..._ablationC_legacy_train_attention_50k.yml` | same as A | `block_train_legacy_attention: true` | attention only |
| D (combined, **gated**) | `..._ablationD_combined_GATED_50k.yml` | same as B | same as C | both — **do not run until B and C individually show evidence** |

All four: fresh warm start from the same pretrained `ELF-B-OWT checkpoint_0` as every
prior run in this lineage; `block_round_zero_mix=0.5`, `prefix_corrupt_prob=0.15`,
`prefix_corrupt_preserve_active_targets=true` held fixed (matching T1f, so rho/
corruption/target-isolation are not re-litigated by this task); `max_train_steps=50000`;
`save_freq=0.009859` (every 4000 steps, same cadence/step-alignment as T1f, so results
are directly comparable to T1f's own 40000/44000/48000 checkpoints); `checkpoint_keep=15`;
`role_aware_uncond_attention: false` (inference, untouched, per invariant 3); unique,
never-before-used `output_dir`s (verified via script: none exist on disk yet, no
collision with T1f or any other run). All four configs load and pass every validator
without error (verified directly, see §7).

Per the task's own gate, **none of these have been launched.** Section 8 lists exact
commands to do so, pending explicit approval.

## 6. `owt_146k`/`checkpoint_146075` discrepancy — resolved

Full writeup: `docs/owt_checkpoint_146k_repro_audit.md`. Summary: the historical
RESULTS.md numbers (PPL 7.88-9.04, entropy 4.44, "coherent... grammatical") and this
session's first re-evaluation (PPL 3.90, entropy 3.70, MAUVE 0.080, 77.9% heavy
looping) are not the same measurement protocol — `owt_146k/config.yml` was written
*before* `role_aware_uncond_attention` existed as a config field at all (confirmed by
git commit timestamps: the field was added the day after this checkpoint's files were
created), so loading it with the current codebase silently inherited the class
default (`True`, role-aware) rather than the `false` every other OWT config in this
project explicitly declares. This session's own separate role-aware-vs-legacy
inference ablation already showed role-aware attention substantially worsens
repetition on every checkpoint tested — fully consistent with this checkpoint's
measured collapse being the same artifact, not a true property of 146k training
steps.

**Resolved**: re-ran with `role_aware_uncond_attention=false` explicitly forced
(matching every other N=1000 comparison's own protocol). Result: Gen. PPL=9.12,
entropy=4.459 (both nearly identical to the historical RESULTS.md's 9.04/4.44,
confirming the attention mismatch was indeed the dominant cause of the first
re-evaluation's 0.080 MAUVE / 77.9% heavy-looping numbers), but MAUVE=0.424 and
loop>0.5=33.1% — still substantially more repetitive than T1f@40000 (loop>0.5=0.1%)
or T1c@92000 (loop>0.5=10.7%), consistent with (not contradicting) this project's
established "quality degrades with more training" pattern at 146,075 steps (roughly
3.6x T1f@40000's step count). **The `.080` MAUVE number must not be used as a data
point for anything going forward -- use PPL=9.12/MAUVE=0.424/loop>0.5=33.1% instead.**
See `docs/owt_checkpoint_146k_repro_audit.md` for full detail. Separately, the user's
own 200k-step checkpoint could not be located on disk for the same check (see that
doc §4) -- its own provenance remains unverified.

## 7. Tests

New/modified test files, all CPU-only (`JAX_PLATFORMS=cpu`, no GPU needed):

- `tests/test_lr_schedule_horizon.py` (10 tests) — schedule horizon computation,
  cosine validation, end-to-end schedule value verification against the exact
  closed-form `optax.cosine_decay_schedule` output (not "looks about right"),
  `_validate_lr_schedule_horizon` acceptance/rejection.
- `tests/test_block_train_legacy_attention.py` (7 tests) — mechanism proof (model
  level), bit-exact-default regression, end-to-end wiring (loss actually changes),
  decoder-branch isolation, frozen-encoder-mask isolation, validator
  acceptance/rejection, full train_step smoke test.
- `tests/test_resume_warm_start_semantics.py` (6 tests) — numeric (not lexicographic)
  checkpoint-step sorting, explicit-resume-always-wins, fresh-output-dir-never-auto-
  resumes, existing-checkpoint-correctly-detected, two-independent-output-dirs-
  never-cross-contaminate.

Full existing regression suite (`pytest tests/ --ignore=tests/test_mauve_eval.py`,
`JAX_PLATFORMS=cpu`, forced off-GPU to avoid contention with the concurrent 146k
re-evaluation below) re-run after all changes above:

```
74 passed, 2 warnings in 290.22s (0:04:50)
```

(74 = 51 pre-existing + 10 new LR-schedule tests + 7 new attention-ablation tests +
6 new resume-semantics tests. Zero failures, zero regressions. An earlier run of this
same suite, done without forcing CPU, showed 16 spurious GPU-OOM failures caused by a
concurrent eval job saturating the GPU this suite also tried to use — confirmed by
re-running the affected tests in isolation once the GPU was free, and by the fact the
failures spanned files this task never touched; not a real regression, and not
reported as one.)

All four ablation configs independently loaded via `load_config_from_yaml` and run
through every `_validate_*` function with no errors, and confirmed to have four
distinct, not-yet-existing `output_dir`s (verified directly, not assumed).

## 8. What requires GPU/approval — STOPPING HERE

Per the task's own invariant ("Do not launch multi-hour GPU training without the
user's approval"): **no training was launched for Ablations A/B/C/D.** Exact commands
to launch each, once approved (run from `src/`, each ~50k steps — expect roughly the
same order of wall-clock time T1f's own 80k-step run took, i.e. several hours to
~half a day per config on this node's GPUs):

```bash
PY=/scratch/khiem.tran@ad.wsu.edu/conda_envs/blockelf/bin/python
$PY train.py --config configs/training_configs/train_owt_ELF-B_block16_ablationA_matched_control_50k.yml
$PY train.py --config configs/training_configs/train_owt_ELF-B_block16_ablationB_lowlr_cosine_50k.yml
$PY train.py --config configs/training_configs/train_owt_ELF-B_block16_ablationC_legacy_train_attention_50k.yml
# Ablation D: ONLY after B and C are both evaluated and at least one shows improvement
$PY train.py --config configs/training_configs/train_owt_ELF-B_block16_ablationD_combined_GATED_50k.yml
```

Evaluation template (same audited pipeline used throughout this project, reusable for
any of A/B/C/D's checkpoints once trained):

```bash
PY=/scratch/khiem.tran@ad.wsu.edu/conda_envs/blockelf/bin/python
CONFIG=configs/training_configs/train_owt_ELF-B_block16_ablationA_matched_control_50k.yml
CKPT=/scratch/khiem.tran@ad.wsu.edu/elf_block/outputs/elf_b-owt-block16-ablationA-matched-control-50k/checkpoint_N

$PY eval_block_uncond.py --config $CONFIG --checkpoint_path $CKPT \
  --num_samples 1000 --batch_size 200 --seed 42 --out_path gen.jsonl
$PY eval_repetition_diagnostics.py --generated_path gen.jsonl --report_path rep.json
$PY eval_mauve.py --generated_path gen.jsonl \
  --reference_dataset embedded-language-flows/openwebtext-t5 \
  --reference_split_label train --allow_train_split_as_reference \
  --reference_manifest_path <the saved reference manifest from docs/mauve_audit_results.md> \
  --num_reference_samples 1000 --mauve_seed 42 --report_path mauve.json
```

Report, per checkpoint: Gen. PPL, entropy, seq_rep_4 mean, loop fractions at
0.3/0.5/0.7, length/EOS/truncation stats, MAUVE with cluster seed and effective N —
and read 20 random samples to separate within-sentence gibberish from repetition
(see `docs/t1f_checkpoint_sweep_and_mauve_repetition_findings.md` §4 for this
project's own prior example of doing exactly that). Compare against T1f@40000
(MAUVE=0.718, seq_rep_4=0.069, loop>0.5=0.1% — the best measured checkpoint in this
project) using matched settings (same SDE sampler, gamma=1.5, 32 steps,
self-cond-CFG scale 3, legacy inference attention, same reference manifest). Do not
select a checkpoint by minimum PPL alone (see `docs/phase3_checkpoint_diagnostics.md`
and `docs/t1f_checkpoint_sweep_and_mauve_repetition_findings.md` for why that
criterion has already been shown to pick the worst checkpoints in this project, twice).

No results are invented or implied above beyond what is explicitly measured and
cited. This document and its two companions
(`docs/owt_checkpoint_146k_repro_audit.md`,
`docs/t1f_checkpoint_sweep_and_mauve_repetition_findings.md`) are the complete record
of what's known as of this task.
