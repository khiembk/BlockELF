# Phase 1 inference-only diagnostic: legacy vs. block_causal_denoiser vs. block_causal_both

Per the task spec's P2 Phase 1 ("inference-only diagnostic on T1f@40k: test legacy,
denoiser-only block-causal, and denoiser+decoder block-causal masks with unchanged
weights; small sample set (N=16-100)"). **No training was run.** Frozen T1f@40k weights
(`/scratch/.../elf_b-owt-block16-t1f-rho050-prefixcorrupt-fixed-80k/checkpoint_40000`),
N=100 samples/mode, seed=777, identical sampling settings (sde, 32 steps, gamma=1.5,
cfg=1, self_cond_cfg_scale=3) across all three modes — only `block_attention_mode`
(via `--config_override`) differs.

## Results

| mode | Gen. PPL | mean entropy | seq_rep_4 mean | loop>0.3 | loop>0.5 | loop>0.7 | wall-clock |
|---|---|---|---|---|---|---|---|
| legacy | 28.19 | 5.09 | 0.072 | 0.0% | 0.0% | 0.0% | 1717s |
| block_causal_denoiser | 8.90 | 3.73 | 0.525 | **80.0%** | 54.0% | 26.0% | 1767s |
| block_causal_both | 8.58 | 3.76 | 0.525 | **81.0%** | 57.0% | 26.0% | 1759s |

(`eval_block_uncond.py` for generation + `eval_repetition_diagnostics.py` for seq_rep_N
and looping fractions; full numeric detail, including per-window entropy, in
`gen_*.jsonl`/`manifest_*.json`/`repdiag_*.json` under this run's scratchpad.)

## Interpretation

**Both new masks cause severe, immediate repetition collapse at inference** — this is
not a subtle effect. `legacy` is loop-free (0% at every threshold, matching T1f@40k's
previously-established quality); both new modes jump to 80%+ of samples looping
heavily (seq_rep_4 > 0.3), with per-window entropy actively collapsing toward the end
of generation (window-256 entropy drops from ~5.0 bits to 1.0 bits for `block_causal_
both` — the theoretical floor the entropy metric reports for a fully-degenerate
window). Qualitative samples confirm this is real degeneration, not a scoring
artifact: heavy clause-level repetition, garbled multilingual fragments, and
numeric/punctuation loops (see `gen_block_causal_denoiser.jsonl` /
`gen_block_causal_both.jsonl` samples 0, 1, 2, 50).

The PPL drop (28.2 → ~8.7) is the SAME direction as every prior PPL-vs-repetition
confound already documented in this project (e.g. the owt_146k checkpoint, the most
collapsed ever measured, had the lowest PPL of anything) — low PPL here is a symptom
of collapse, not a quality signal.

**This is expected, not alarming**, and the spec says so explicitly: *"a quality drop
from unseen masks is not proof against training with that mask."* T1f@40k's denoiser
was trained entirely under Fix C's unrestricted active-active attention; suddenly
restricting what it can see at inference, with no retraining, removes information the
model has spent 40,000 steps learning to rely on. This diagnostic cannot, and does
not, speak to whether a model **trained** with `block_causal_denoiser`/
`block_causal_both` from scratch would behave differently — that is exactly what P2
Phase 2's matched-training comparison (Arms A/B/C, already authored, not launched)
exists to answer.

**What this run DOES establish**:
- The masking mechanism is wired correctly end-to-end (both new modes produce
  visibly different, mask-consistent behavior from `legacy`, and from each other to a
  much smaller degree — `block_causal_both`'s slightly higher looping rate than
  `block_causal_denoiser`'s is consistent with the decoder losing information too).
- **NFE/compute cost is unaffected**: wall-clock is ~1717-1767s across all three modes
  (within normal run-to-run variance) — restricting attention changes *which*
  positions are visible, not how many forward passes happen, exactly as predicted in
  `docs/block_causal_attention_audit.md`.
- A real, visible quality floor exists for this architecture change if deployed
  zero-shot on an existing checkpoint — useful as a concrete illustration of *why*
  the spec insists on a from-scratch matched-training comparison rather than ever
  treating an inference-only swap as a verdict on the hypothesis.

## Recommendation (unchanged from the main deliverables doc)

This diagnostic doesn't move the needle on whether to launch Phase 2 — it was never
expected to prove or disprove the hypothesis, only to be a cheap sanity/wiring check
before spending GPU time on real training. It passed that bar (no crashes, correct
qualitative mask-consistent behavior, unchanged compute cost). The three Phase-2
configs (`train_owt_ELF-B_block16_arm{A,B,C}_*_60k.yml`) remain ready to launch,
pending explicit approval, as the next step that can actually answer the open
question.
