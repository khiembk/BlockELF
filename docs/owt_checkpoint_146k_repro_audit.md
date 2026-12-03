# `owt_146k`/`checkpoint_146075` discrepancy audit

Task: resolve why the SAME checkpoint (`checkpoint_146075`,
`/home.na1/ad.wsu.edu/khiem.tran/pvt/checkpoints/block_flows/owt_146k/`) was reported
historically (`RESULTS.md`, written at training time) as a healthy, coherent
checkpoint (Gen. PPL 7.88–9.04, entropy 4.44) but was measured in this session's
checkpoint-sweep audit as a catastrophic collapse (MAUVE 0.080, seq_rep_4 0.635,
loop>0.5 77.9%, Gen. PPL 3.90, entropy 3.70). Per the task's own instruction, this is
resolved (or explicitly left unresolved) BEFORE using this checkpoint as evidence for
any conclusion about longer training inherently causing collapse.

## 1. What's identical between the two measurements (ruled out as causes)

- **Same literal file.** `checkpoint_146075` exists in exactly one place on disk
  (`/home.na1/ad.wsu.edu/khiem.tran/pvt/checkpoints/block_flows/owt_146k/checkpoint_146075`)
  — both the original training-time evaluation and this session's re-evaluation read
  the identical weights. There is no second copy to diverge from; a checksum
  comparison would be comparing a file to itself, so this was not the cause.
- **Same EMA/raw setting.** `eval_block_uncond.py` → `generate_block_uncond` defaults
  `use_ema=True` (reads `state.ema_params1`) unconditionally; there is no CLI flag to
  override it, and nothing in this codebase's periodic in-training eval path
  (`generation.py`'s `_run_block_generation` → `generate_block_uncond`) passes a
  different value either. Both measurements used EMA params. Ruled out.
- **Same sampling settings.** `RESULTS.md`'s first reported row (32 sampling steps)
  used `sde_gamma=1.5`, `self_cond_cfg_scales=[3]`, `cfgs=[1]`, `sampling_method=sde`
  — read directly from `owt_146k/config.yml`'s own
  `sampling_configs_path`/embedded `sampling_configs` list. This session's
  re-evaluation loaded that exact same `config.yml` (no override to any sampling
  field), confirmed via its own log line:
  `sampling_config=SamplingConfig(sampling_method='sde', num_sampling_steps=[32], cfgs=[1], sde_gamma=1.5, self_cond_cfg_scales=[3], time_schedule='logit_normal')`.
  Identical. Ruled out.
- **Same N, seed, block_size, max_length.** N=1000, seed=42, block_size=16,
  max_length=1024 in both of this session's runs (the historical RESULTS.md's own N
  is also stated as 1000). Ruled out as a sample-size artifact in the
  N=1000-vs-N=1000 comparison (the MAUVE sample-size-bias issue documented in
  `docs/mauve_audit_results.md` does not apply here, since both sides are N=1000).

## 2. The actual explanation: `role_aware_uncond_attention` didn't exist yet when `owt_146k`'s config/RESULTS.md were written

Timeline, from `git log` on this repository (dates are commit authorship dates):

| when | what |
|---|---|
| 2026-11-14 11:11 | `owt_146k/checkpoint_146075`, `config.yml`, and `RESULTS.md` all created (confirmed via filesystem mtimes). `config.yml` has **no `role_aware_uncond_attention` field at all** — read directly, confirmed by inspection. |
| 2026-11-15 17:19 | commit `76c5e2c` "Add opt-in role-aware attention to unconditional block generation" — this is the commit that **introduces** `role_aware_uncond_attention` as a concept/option for `generate_block_uncond` at all. |
| 2026-11-15 18:20 | commit `1d3f040` "Revert OWT unconditional inference to legacy attention, keep LM1B on role-aware" — sets OWT's own configs to explicitly declare `role_aware_uncond_attention: false`, after an A/B finding that role-aware inference attention *increases* repetition-loop collapse on OWT specifically (documented directly in `utils/generation_utils.py`'s `generate_block_uncond` docstring). |

`configs/config.py`'s dataclass default for this field is `role_aware_uncond_attention: bool = True`. Because `owt_146k/config.yml` predates the field's existence, loading it with
the **current** codebase silently falls back to this default (`True`, role-aware) —
there was never an explicit `false` to inherit, unlike every T1-lineage config
(T1b/T1c/T1d/T1e/T1f), which all explicitly set `role_aware_uncond_attention: false`
after the Nov 15 revert.

**Confirmed directly, not inferred:** this session's *first* re-evaluation of
`checkpoint_146075` (the one that produced the MAUVE=0.080 collapse number) was run
with `--config owt_146k/config.yml` and no attention override. Its own log line reads:
```
role_aware_attention (auto): True
```
— i.e. that measurement silently used role-aware inference attention, not the legacy
attention every other checkpoint in this project's N=1000 comparisons
(T1c/T1e/T1f) was evaluated with.

This session's own independently-run role-aware-vs-legacy inference ablation (on
T1f@40000/56000/80000 and T1e@84000, N=1000 matched) already demonstrated that
role-aware inference attention substantially *worsens* repetition on every checkpoint
tested — most starkly T1e@84000 (loop>0.5: 4.5% → 20.5%, a 4.5× increase) — while also
producing a *lower*, misleadingly-better-looking Gen. PPL (a known GPT-2-scoring
artifact of repetitive text, not genuine fluency; see
`utils/generation_utils.py`'s own docstring, written independently of this task).
`owt_146k`'s measured collapse (PPL 3.90, a dramatic *drop* from the historical 7.88–9.04;
entropy 3.70, below every other checkpoint in this project's trajectories; loop>0.5=77.9%)
is fully consistent in direction and in kind with that same artifact, now at a much
longer-trained (hence more extreme) checkpoint.

## 3. Corrected, protocol-matched re-measurement

Re-ran the identical N=1000 pipeline with the attention setting explicitly forced to
match every other checkpoint's own declared protocol:

```bash
eval_block_uncond.py --config owt_146k/config.yml \
  --config_override role_aware_uncond_attention=false \
  --checkpoint_path owt_146k/checkpoint_146075 \
  --num_samples 1000 --batch_size 200 --seed 42 ...
```

| measurement | Gen. PPL | entropy | seq_rep_4 | loop>0.3 | loop>0.5 | loop>0.7 | MAUVE |
|---|---:|---:|---:|---:|---:|---:|---:|
| Historical `RESULTS.md` (32 steps) | 9.04 | 4.44 | — | — | — | — | — |
| **This session, 1st re-eval** (`role_aware_attention (auto): True` -- mistaken) | **3.90** | **3.70** | **0.635** | **90.5%** | **77.9%** | **47.5%** | **0.080** |
| **This session, corrected re-eval** (`role_aware_attention (auto): False`) | **9.12** | **4.459** | **0.3835** | **62.0%** | **33.1%** | **8.8%** | **0.424** |

**Resolved.** The corrected re-evaluation's Gen. PPL (9.12) and entropy (4.459) match
the historical `RESULTS.md` numbers (9.04, 4.44) almost exactly — confirming the
attention-protocol mismatch identified in §2 was indeed the dominant cause of the
first re-evaluation's catastrophic-looking numbers. **The 0.080 MAUVE / 77.9%
heavy-looping result was an artifact of accidentally running this checkpoint under
role-aware inference attention; it is not evidence of a pre-existing collapse at
146k steps, and should not be used as a data point in any "training-longer-always-
collapses" argument going forward.**

That said, the corrected number is **not** a clean bill of health either: MAUVE=0.424
and loop>0.5=33.1% is still substantially *more* repetitive than every T1-lineage
checkpoint in this project's main comparison table (T1f@40000: loop>0.5=0.1%;
T1c@92000, the previous worst *legitimate* comparison point: loop>0.5=10.7%) — fully
consistent with (not contradicting) the broader "quality peaks early, degrades with
more training" pattern this project has established repeatedly; 146,075 steps is
roughly 3.6× T1f@40000's step count. The historical `RESULTS.md` assessment
("coherent... grammatical... with some repetition/looping creeping in... not
degenerate collapse") was written using only Gen. PPL and entropy, *before* this
project's seq_rep_4/looping-fraction/MAUVE tooling existed — those two metrics alone
genuinely do look healthy here (9.12, 4.459 are unremarkable, not red flags by
themselves), but they do not surface the 33.1% heavy-looping rate the newer
repetition diagnostics reveal. This is itself a useful, independent confirmation of
why this whole project moved beyond PPL/entropy as sufficient quality signals.

**Bottom line for any future use of this checkpoint**: use the corrected numbers
above (PPL=9.12, MAUVE=0.424, loop>0.5=33.1%), not the mistaken role-aware ones. It is
a real, substantially-degraded-but-not-collapsed checkpoint at 146k steps — consistent
with, not an outlier against, this project's established longer-training-degrades-
quality pattern.

## 4. What remains unresolved

- **The user's separately-reported 200k-step checkpoint** (informally assessed as
  "trash," MAUVE≈0.3) could not actually be located for this audit: `/home.na1/ad.wsu.edu/khiem.tran/pvt/checkpoints/block_flows/`
  currently contains only `owt_118k`, `owt_146k`, `lm1b_573k`, and `wmt14_deen_6k` --
  no 200k-step directory exists there. It has **not** been run through this audited
  N=1000 protocol in this task, and its config/attention-setting provenance has not
  been inspected (because its location is currently unknown to this audit). Given the
  mechanism identified above, the same risk (an old config predating
  `role_aware_uncond_attention`, silently defaulting to `True`) should be checked
  before treating that MAUVE≈0.3 number as confirmed either, once its actual path is
  provided. **Do not use the 200k checkpoint as a matched control until its own
  config/eval provenance is checked the same way.**
- This audit does not re-litigate whether `owt_146k`'s *historical* numbers
  (PPL 7.88–9.04 at steps 146075, "coherent... grammatical... with some
  repetition/looping creeping in during the back half") are themselves fully accurate
  — only that they are very likely attention-protocol-consistent with this session's
  *corrected* re-measurement (§3), not with the first (role-aware) one. The original
  `RESULTS.md` claim was written before the role-aware/legacy distinction existed as a
  concept at all, so by construction it used *some single* fixed attention behavior —
  consistent with legacy, per §3's result.
