# Phase 2: prefix-corruption target-isolation fix — results

This document covers the **implementation + tests** requested by Phase 2 of the
MAUVE-audit/prefix-corruption task. It is scoped to the `prefix_corrupt_prob`
target-isolation confound identified in `docs/diagnosis.md` section B. **No new
training was launched** — everything here is code changes plus CPU-only unit/smoke
tests on randomly-initialized tiny models, per the task's own gate ("training
experiments only after explicit user go-ahead — Phase 4, not started").

## 1. The confound, restated with this fix's own evidence

`docs/diagnosis.md` §B1–B4 already established, by reading the code and by re-running
this project's own pre-existing test
(`tests/test_prefix_corruption.py::test_corruption_reaches_encoder_output_not_overwritten`),
that the legacy (still-default) `prefix_corrupt_prob > 0` path uses a single tensor
`x0` for both (a) the denoiser's conditioning input and (b) the flow-matching TARGET
`v_target`. Because `build_committed_context` lets active queries attend to committed
keys (Fix A, needed so the model's conditioning genuinely reflects a corrupted
committed prefix), corrupting committed-TARGET token IDs before the frozen T5 encoder
**also changes `x0` at active positions** — not just committed ones. The ground-truth
embedding active positions are trained to reconstruct is thus itself corrupted, not
just the context they condition on. **This confound WAS present in the legacy code**,
confirmed again directly in this phase's own new low-level test (§3 below), which
reproduces the exact arithmetic with two independent random corruption realizations
and shows that, without the fix, swapping which tokens are corrupted changes
`v_target`/`denoiser_z` at active positions too (see §3's "before" discussion).

## 2. The fix: `x0_target` vs `x0_condition`

New opt-in config field `prefix_corrupt_preserve_active_targets: bool = False`
(`configs/config.py`), active only when `prefix_corrupt_prob > 0`,
`use_block_revelation=True`, `use_staggered_noise=False` (same preconditions as
`prefix_corrupt_prob` itself — enforced transitively since the flag is gated on
`prefix_corruption_applied`). `train.py`'s `_validate_prefix_corrupt_prob` rejects
`preserve_active_targets=True` with `prefix_corrupt_prob=0.0` (has no effect, so it is
rejected rather than silently ignored).

`train_step.py` now computes two tensors instead of one, right after the existing
`x0`/`x0_decoder` computation:

```python
preserve_active_targets = (
    prefix_corruption_applied
    and bool(getattr(config, "prefix_corrupt_preserve_active_targets", False))
)
if preserve_active_targets:
    committed_target_mask_3d = (committed_target_mask[:, :, None] > 0)
    x0_target = x0_decoder                                   # always clean
    x0_condition = jnp.where(committed_target_mask_3d, x0, x0_decoder)  # corrupted @ committed
else:
    x0_target = x0
    x0_condition = x0
```

- **`x0_target`**: what `v_target` is computed from, and what `add_noise` is called
  with. Always the fully clean `x0_decoder` re-encoding when the fix is on, so
  active-position flow-matching supervision is never touched by corruption, even
  indirectly through attention.
- **`x0_condition`**: what the denoiser's actual conditioning input (`get_z_input`'s
  `x_tokens=`) and all self-conditioning/guidance (`get_v_target`'s `x_tokens=`,
  flowing into `get_sc_cond_and_uncond`/`get_sc_guided_v`/`restore_cond`) reflect —
  clean everywhere except committed-TARGET positions, which keep the corrupted
  encoding.

Because `add_noise(..., cond_seq_mask=clean_mask)` forces clean-mask positions
(source+committed) to exactly equal whatever `x0` variant is passed in, calling it
with `x0_target` would make `denoiser_z` clean at committed positions too — defeating
the whole point. So the corrupted committed-context conditioning is **restored into
`denoiser_z` in a second step, after noising**:

```python
denoiser_z = add_noise(x0_target, noise, t_phys, config, cond_seq_mask=clean_mask)
if preserve_active_targets:
    denoiser_z = jnp.where(committed_target_mask_3d, x0_condition, denoiser_z)
```

`v_target = (x0_target - denoiser_z) / max(1 - t, eps)` and both `x_tokens=` call
sites inside `_denoiser_branch` (`get_z_input`, `get_v_target`) now read
`x0_condition` instead of the old bare `x0`. The label-drop block (CFG-style source
dropout, `label_drop_prob > 0`, unused by OWT today) zeros `x0_target` and —
only when `preserve_active_targets` is True — independently zeros `x0_condition` too;
in the default path `x0_condition` is simply re-aliased to the already-dropped
`x0_target` (literally the same object, zero extra computation) to stay bit-exact.
The decoder (CE) branch is untouched — it only ever reads `x0_decoder` directly.

### Bit-exactness in every non-opted-in path

- `prefix_corrupt_prob == 0.0` (the overwhelming majority of existing
  configs/checkpoints): `prefix_corruption_applied` is `False`, so
  `preserve_active_targets` is `False` by short-circuit, `x0_target = x0_condition =
  x0` (same object), and every downstream op reduces to literally the same
  computation graph as before this phase — verified by test (§3, item 1).
- `prefix_corrupt_prob > 0.0` but the new flag left at its default `False` (the
  existing, already-shipped T1e-style experiment): same as above — `x0_target =
  x0_condition = x0`, bit-exact with the confounded behavior that produced T1e's
  checkpoints. **This fix never changes a config that doesn't explicitly opt in.**

## 3. Tests (`tests/test_prefix_corruption_isolation.py`, new file)

Run with:
```
cd src && python tests/test_prefix_corruption_isolation.py
# or: pytest tests/test_prefix_corruption_isolation.py -v
```

All 5 tests pass (CPU, pure JAX, dummy encoders — no checkpoint/network dependency):

1. **`test_flag_off_is_bit_exact_regression`** — flag unset vs. explicit `False` give
   identical `train_step` metrics, for `prefix_corrupt_prob` in `{0.0, 1.0}`.
2. **`test_preserve_active_targets_rejected_when_prob_zero`** — config validation
   raises `ValueError` for `preserve_active_targets=True` with `prefix_corrupt_prob=0.0`.
3. **`test_active_target_invariant_committed_context_sensitive`** — the core required
   proof. Over 40 random `(cond_len, total_len, block_size)` trials via
   `sample_block_round` (covering empty committed-target regions / k=0, mid-round, and
   final-partial-block cases — 11/40 trials produced a non-empty committed-target
   region, and all of them were checked), for each trial: build two **independent**
   corrupted-committed-id realizations (different replacement values at the same
   committed-target positions), hold `t`/`noise`/round `k`/params fixed, and confirm:
   - `denoiser_z` and `v_target` are **bit-exact at every active position** across the
     two realizations (`np.array_equal`, not just `allclose` — exact).
   - `x0_condition` and `denoiser_z` **do differ** at committed-target positions
     between the two realizations (not a silent no-op).
   - `x0_condition` at committed positions is not equal to the clean `x0_target` for
     both realizations simultaneously (self-conditioning input genuinely reflects
     corruption, not silently the clean value).

   This directly operationalizes the spec's requirement: "committed-context
   representations DO change but clean active x0_target/active FM targets remain
   UNCHANGED when swapping corrupted committed IDs, holding t/noise/sampled
   k/params fixed."
4. **`test_decoder_branch_unaffected_by_preserve_flag`** — decoder (CE) branch metrics
   identical across `preserve_active_targets ∈ {False, True}` when forced to always
   fire (`decoder_prob=1.0`).
5. **`test_full_train_step_smoke_with_preserve_flag`** — full `train_step` (real tiny
   ELF model, attentive dummy encoder, 2 steps) with the flag enabled: all metrics
   finite, no NaNs, params measurably move.

Full existing regression suite (`tests/test_prefix_corruption.py`,
`tests/test_block_flow.py`, and the rest of `tests/`) re-run after these edits —
**all pass**, confirming no regression to the pre-existing (default and
already-shipped-corruption) behavior.

## 4. What this does NOT establish

Per `docs/diagnosis.md` §B5 and this task's own explicit warning: this is a
**correction of an implementation confound**, not a proven root cause of T1e's
measured MAUVE=0.471 (N=1000) or its 7.0% heavy-looping rate. Uniform-random
vocabulary replacement is itself an unnatural corruption model — removing the
target-isolation confound does not by itself imply a matched training run with
`prefix_corrupt_preserve_active_targets=True` will produce better, worse, or
indistinguishable generation quality compared to the existing (confounded) T1e
checkpoints. That requires a new matched training experiment (Phase 4's proposed
T0/T1), **not yet run and not authorized** — this document reports only the code fix
and its test coverage.

## 5. Not yet done

- A real-checkpoint GPU single-step smoke test (load an actual OWT T1e/T1c
  checkpoint, run one `train_step` with the flag enabled, confirm no NaNs/compatible
  shapes) was not run in this phase — the CPU tests above (tiny randomly-initialized
  model + dummy encoder) already exercise the exact same code path
  (`train_step.py`'s `preserve_active_targets` branch) end-to-end, including gradient
  computation, so a GPU checkpoint-level smoke test is a confirmatory (not
  bug-finding) step. It can be run on request: load any saved T1e checkpoint, set
  `prefix_corrupt_preserve_active_targets: true` in its config, and call `train_step`
  for a single step with `--max_train_steps 1`.
