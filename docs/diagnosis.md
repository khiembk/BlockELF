# Phase 0 diagnosis: MAUVE evaluation reproducibility + prefix-corruption target isolation

Branch: `main`. Commit at time of audit: `f63a033a6bf9bda86076b0025e77e2920eb38aed`.
Working tree clean before any edits in this task.

This document distinguishes **verified findings** (read the code / ran a direct check)
from **disputed hypotheses** (plausible but not yet confirmed) per the task's own
requirement. No code is modified in this document's scope — Phase 0 is audit-only.

---

## A. MAUVE evaluation (`eval_mauve.py`, `utils/mauve_eval_utils.py`, `utils/metrics_utils.py`)

### A1. VERIFIED: a single `--seed` conflates reference-row selection and MAUVE clustering

`eval_mauve.py:121` — `sample_reference_texts(ds, tokenizer, n_ref, args.seed)` and
`eval_mauve.py:132-136` — `compute_mauve(..., seed=args.seed)` both consume the exact
same CLI value. `utils/mauve_eval_utils.py:32` —
`random.Random(seed).sample(range(len(dataset)), n)` uses that seed only for which
dataset rows get sampled; `utils/metrics_utils.py:81-85` passes the same seed straight
through to `mauve.compute_mauve(..., seed=seed)`. Confirmed directly against the
installed `mauve` package (`mauve/compute_mauve.py`): that `seed` parameter is used
**only** for `PCA(random_state=seed+1)` and k-means initialization (`seed+2`, `seed+5`)
— it has no effect on which text is selected as reference (which never happens inside
`mauve.compute_mauve`; `p_text`/`q_text` are passed in already-selected). So today,
changing `--seed` to probe clustering sensitivity **also silently reselects a different
reference subset** — these two concerns are not currently separable from the CLI.

### A2. VERIFIED: `random.Random(seed).sample(range(L), n)` does not produce nested subsets across N

For two different `n` values with the same `seed`, `random.Random(seed).sample` does
not guarantee the smaller sample is a subset of the larger one (Python's `sample`
algorithm's internal path depends on `n` relative to `L`, and is not specified to
produce prefix-stable output as `n` grows). A sample-size sensitivity study
(N=100 vs N=1000) run naively via repeated CLI invocations with the same `--seed` is
therefore not cleanly isolating "sample size" — the reference row *composition* can
differ between the two runs, not just its cardinality. Confirmed by direct inspection
of `mauve_eval_utils.sample_reference_texts`; no manifest or permutation mechanism
exists to pin a nested reference pool today.

### A3. VERIFIED: `mauve.compute_mauve` orientation is correct (not reversed)

`utils/metrics_utils.py:81-85` — `mauve.compute_mauve(p_text=reference_texts,
q_text=generated_texts, ...)`. Per the installed library's own docstring and source,
`p` is conventionally the reference/human distribution and `q` the model distribution.
This matches; not reversed. `out.mauve` (not `out.frontier_integral`) is what's
returned (`utils/metrics_utils.py:89`) — correct scalar, not rescaled.

### A4. VERIFIED: `num_buckets` is never explicitly set — library default `'auto'` is used throughout

No call site in this codebase passes `num_buckets`; the installed library's own
default (`num_buckets='auto'`, confirmed via `inspect.signature`) is what's always in
effect. `build_provenance_report` (`utils/mauve_eval_utils.py:133`) hardcodes
`"num_buckets": "auto"` in the report rather than reading it from an actual argument —
accurate today only because no caller ever overrides it; would silently go stale if
one did. Flagged as a minor provenance-accuracy gap, not a correctness bug.

### A5. VERIFIED: no silent filtering of empty/duplicate/failed generations

`eval_mauve.py:102-106` loads every line of `--generated_path` unconditionally; no
filtering before `compute_mauve` is called. Empty/duplicate rates are *reported*
(`text_length_stats`, `duplicate_fraction`) but never used to drop rows. Matches the
constraint ("never silently remove bad generations").

### A6. VERIFIED: the `max_text_length=768` truncation-window protocol is deliberate and tested

`utils/metrics_utils.py:45-66`'s docstring documents the exact mechanism (GPT-2
featurizer uses only the LAST token's hidden state; a window at/above the natural
length distribution makes that last-token position data-dependent rather than forced
consistent) and cites a regression test
(`tests/test_mauve_eval.py::test_mauve_truncation_window_bias_regression`). This is a
real, previously-diagnosed and fixed measurement bug (changed from the library default
1024 to 768), not something this task should alter. No new issue found here.

### A7. VERIFIED: feature-caching (`p_features`/`q_features`) is unused

`eval_mauve.py` always calls `compute_mauve(generated_texts=..., reference_texts=...)`
(text-in, not precomputed features) — `utils/metrics_utils.compute_mauve` always
re-featurizes from raw text via `p_text`/`q_text`; no caching path exists today. Each
independent run (e.g. a repeated-seed sensitivity sweep) pays the full GPT-2-large
featurization cost again on identical text. Confirmed the installed library accepts
`p_features`/`q_features` directly (see `inspect.signature` dump above) — a caching
layer is feasible without touching the library.

### A8. DISPUTED (resolved below, see §B): does `--max_text_length` or `--num_buckets`
get chosen per-run to maximize score?

No evidence of this in the current code — `max_text_length` is a config-level, fixed
default (768) documented as a measurement-bias fix, not tuned per comparison; `num_buckets`
is never overridden at all. The task's constraint 6 ("Do not modify the official MAUVE
estimator to inflate scores... no selecting based on which yields the largest score")
is **not currently violated** — but there is also no explicit guard preventing a future
run from doing so informally (e.g. trying several `--max_text_length` values and
reporting only the best). Phase 1 should keep 768 fixed for the primary protocol and
clearly label any sensitivity sweep as diagnostic-only (per spec) rather than add a
code-level guard (a process/documentation issue, not a code bug).

---

## B. Prefix-corruption target-isolation confound (`train_step.py`)

### B1. VERIFIED: `x0` (not a separately-clean tensor) feeds the flow-matching target AND self-conditioning when corruption is enabled

`train_step.py:77` initializes `encoder_input_ids = batch["input_ids"]`; when
`prefix_corrupt_prob > 0` (`train_step.py:103-144`), `encoder_input_ids` is overwritten
at committed-TARGET positions only (never source, never active — confirmed by the
`committed_target_mask = committed_mask_2d * (1.0 - batch["cond_seq_mask"])`
construction and covered by `tests/test_prefix_corruption.py`'s mask-subset test).

`train_step.py:181-184` — `x0 = encode_text(input_ids=encoder_input_ids, ...)` — this
`x0` (built from the corrupted ids) is the one used for:
- `denoiser_z = add_noise(x0, noise, t_phys, config, cond_seq_mask=clean_mask)` (the
  model's actual input)
- `v_target = (x0 - denoiser_z) / max(1-t, eps)` (the flow-matching target)
- `get_z_input(..., x_tokens=x0)` → `restore_cond(..., x_tokens, clean_mask)` (used
  inside self-conditioning)
- `get_sc_cond_and_uncond(..., x_tokens=x0)` → `get_sc_guided_v(...)` (self-conditioning
  guidance, feeding back into the final `v_final_target`)

A SEPARATE, genuinely clean `x0_decoder` (`train_step.py:189-205`) exists, but it is
used ONLY for `decoder_z`'s construction (the CE/decoder branch) — confirmed this
isolation already works correctly (covered by
`tests/test_prefix_corruption.py::test_decoder_branch_and_original_ids_unaffected_by_corruption`).
**No equivalent clean-target tensor exists for the denoiser branch.**

### B2. VERIFIED (direct empirical check, not just code-reading): corrupting committed-target token IDs changes `x0` at ACTIVE positions too

This was already directly demonstrated by this project's own test suite
(`tests/test_prefix_corruption.py::test_corruption_reaches_encoder_output_not_overwritten`,
written before this task), using a real attentive dummy encoder (not the
non-attending per-token lookup used elsewhere): corrupting committed-target token IDs
measurably changes the encoder's contextualized output at BOTH committed-target
positions (expected) AND at active positions (the finding relevant here) AND at
source positions. The mechanism: `build_committed_context`
(`utils/block_utils.py`) sets `is_clean = is_source | is_committed_target` and lets
ACTIVE queries attend to "everything valid" (including committed keys) —
`encoder_attention_mask = (is_clean_q & is_clean_k) | (~is_clean_q & is_valid_k)`.
Re-ran this exact check live during this audit (same test, same assertions) to confirm
it still holds on the current commit: **confirmed, still true.**

The previous implementation's own test comment characterized this as "intentional,
not a leak" — correct in the narrow sense that the denoiser's *conditioning* should see
the corrupted context (that is the exposure-bias-fixing mechanism's whole point). But
it did not distinguish **conditioning** (what the model's input encodes) from **target**
(what `v_target`/`get_v_target`'s flow-matching objective asks active positions to
converge toward). Because `x0` is reused for both roles, corrupting the committed
prefix **also corrupts the ground-truth embedding the active positions are trained to
reconstruct** — not just the context they're allowed to condition on. This is the
confound Phase 2 is asked to fix: previously, "train the model to recover a sane
continuation despite a corrupted prefix" and "train the model toward a target that is
itself computed from corrupted context" were the same mechanism; they should not be.

### B3. VERIFIED: source positions are also affected, not just committed-target and active

(Noted previously in this project's own commit message but reconfirmed here as part of
this audit, since the spec specifically asks to verify rather than assume.) Source
queries are also in the `is_clean` bucket per B2's masking rule, so source-position
embeddings legitimately change too when committed-target content is corrupted. For
OWT (`cond_len=0` in every real batch, since OWT is unconditional), this has **no
practical effect** today — there is no source region to be affected — but it is a true
general property of the current masking scheme, not an OWT-specific artifact, and
should be kept in mind if this option is ever used on a conditional task (WMT14/XSum,
where it is not currently enabled or validated — `train._validate_prefix_corrupt_prob`
does not special-case conditional tasks beyond the OWT `data_path` substring check).

### B4. VERIFIED: `prefix_corrupt_prob=0.0` (default) is unaffected by this confound

`prefix_corruption_applied` stays `False` whenever `prefix_corrupt_prob == 0.0`
(`train_step.py:78-79`, set `True` only inside the `prefix_corrupt_prob > 0.0` branch
at line 145); `encoder_input_ids` then stays literally `batch["input_ids"]`, so `x0`
is the plain clean encoding, same as history. This confound is entirely confined to
the opt-in `prefix_corrupt_prob > 0` path — no risk to any existing checkpoint,
default config, or other task.

### B5. DISPUTED (explicitly, per the task's own framing): would fixing this confound improve MAUVE / generation quality?

**Unverified, and the task explicitly warns against assuming so.** B1-B4 establish that
the *current* `prefix_corrupt_prob` experiment conflates "expose the denoiser to a
corrupted prefix" with "corrupt the training target itself" — a real implementation
confound. Whether REMOVING that confound (training with a clean target but corrupted
conditioning) produces *better* generation quality than the current confounded version
is a separate, unanswered empirical question requiring a new matched training
experiment (Phase 4, not yet run — pending explicit go-ahead per the task's own gate).
Do not read B1-B4 as evidence that T1e's measured 7.0% vs T1c's 10.7% looping
(`docs/owt_rho_finding.md` §8) is an artifact of this confound, or that fixing it will
raise MAUVE — both are open questions.

---

## C. Other files inspected (no findings requiring action)

- `eval_block_uncond.py`: single `--seed` drives model-init RNG (irrelevant, overwritten
  by checkpoint load) and the actual generation RNG (`rng, gen_rng = jax.random.split(rng)`
  per batch). This is a single coherent role (generation itself), not two conflated
  concerns like MAUVE's reference-selection-vs-clustering split — no change needed per
  the task's own scope (Phase 1 is evaluation-only).
- `utils/block_utils.py` (`sample_block_round`, masks): unchanged by this task;
  reconfirmed `committed_mask`/`active_mask` semantics referenced in §B are as
  documented in this file's own docstring.
- `configs/config.py`: `prefix_corrupt_prob`, `block_next_loss_weight`, `vocab_size`
  fields confirmed present with the defaults described above; no changes made yet
  (Phase 2 will add one new field, `prefix_corrupt_preserve_active_targets`).
- Existing tests (`tests/test_prefix_corruption.py`, `tests/test_mauve_eval.py`,
  `tests/test_block_next_loss_weight.py`) all still pass on this commit (reconfirmed as
  part of this audit, not re-run from scratch — see Phase 1/2 sections for new test
  runs against the actual edits).

---

## D. Checkpoint/saved-sample inventory (for Phase 1D / Phase 3 — verified by `ls`, not assumed)

### Saved N=1000 generation JSONLs (reusable for MAUVE sensitivity experiments without new generation)

| file | run | checkpoint step |
|---|---|---|
| `scratchpad/ckpt92000_t1c_n1000/gen.jsonl` | T1c (rho=0.4, no corruption) | 92000 (final) |
| `scratchpad/ckpt96000_n1000/gen.jsonl` | T1b (rho=0.25) | 96000 |
| `scratchpad/ckpt100000_n1000/gen.jsonl` | T1b (rho=0.25) | 100000 (final; PPL metric was never recovered after an OOM, but the generated text itself is complete and usable for MAUVE) |
| `scratchpad/t1e_ckpt84000_n1000/gen.jsonl` | T1e (rho=0.4 + prefix_corrupt_prob=0.15) | 84000 |
| `scratchpad/t1e_ckpt92000_n1000/gen.jsonl` | T1e (rho=0.4 + prefix_corrupt_prob=0.15) | 92000 (final) |

Each file confirmed to have exactly 1000 lines.

### Saved model checkpoints currently reachable on this node (`gpu-2024-a100a`)

| run | available checkpoints |
|---|---|
| T1c (`elf_b-owt-block16-t1c-92k`) | **92000 only** (intermediate checkpoints 48k-84k were deleted earlier this project to free disk before the lambda-ablation experiments; only the final checkpoint was kept, since it was the warm-start source for those runs) |
| T1e (`elf_b-owt-block16-t1e-rho040-prefixcorrupt-92k`) | 52000, 56000, 60000, 64000, 68000, 72000, 76000, 80000, 84000, 88000, 92000 |

This directly constrains Phase 3: a matched-checkpoint MAUVE/repetition sweep across
T1c's own training trajectory (48k/56k/64k/72k/80k, as the task's example suggests) is
**not possible from saved checkpoints alone** — only T1c's final (92000) checkpoint can
be re-evaluated without new generation. T1e's fuller checkpoint set allows a genuine
within-run trajectory analysis.
