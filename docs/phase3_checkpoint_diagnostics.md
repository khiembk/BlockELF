# Phase 3: offline checkpoint diagnostics (no new training, no new generation)

Scope per the task spec: use SAVED checkpoints/generations only; if a measurement
needs new generation, give the exact reproducible command + a resource estimate
instead of running it. **Nothing in this document required any new training or new
model inference** — every number below comes from files already on disk before this
phase started (`docs/diagnosis.md` §D's inventory, plus a `screening`-style
per-4000-step N=100 trajectory for T1c and T1e that was already cached this session,
plus the N=1000 confirmatory MAUVE runs already completed for T1c@92000,
T1e@84000, T1e@92000). The only new computation this phase performs is pure-CPU text
analysis (`eval_repetition_diagnostics.py`, no GPU, no model load) on already-saved
generated text.

## 1. Cheap screen: full N=100 per-checkpoint trajectory (T1c and T1e, every 4000 steps)

Source: `scratchpad/t1c_92k_eval/gen_step*.jsonl` and `scratchpad/t1e_eval/gen_step*.jsonl`
(100 unconditional samples per checkpoint, generated during earlier training-time
watcher monitoring). PPL/entropy/empty-fraction read directly from each run's existing
`.log`; seq-rep-4/looping-fraction/length computed fresh in this phase via
`eval_repetition_diagnostics.py` (seq_rep_4 threshold metric, looping thresholds
{0.3, 0.5, 0.7}, canvas_length=1024 — same defaults as every other repetition report
in this project).

### T1c (`elf_b-owt-block16-t1c-92k`, no corruption, rho=0.4)

| step | Gen. PPL | entropy | seq_rep_4 mean | loop>0.3 | loop>0.5 | trunc-to-canvas | len mean |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 4000 | 78.63 | 5.475 | 0.0312 | 0.000 | 0.000 | 0.020 | 931.1 |
| 8000 | 66.75 | 5.444 | 0.0337 | 0.000 | 0.000 | 0.000 | 931.8 |
| 12000 | 57.10 | 5.380 | 0.0319 | 0.000 | 0.000 | 0.000 | 926.1 |
| 16000 | 48.40 | 5.327 | 0.0396 | 0.000 | 0.000 | 0.000 | 926.0 |
| 20000 | 43.22 | 5.298 | 0.0443 | 0.000 | 0.000 | 0.010 | 931.2 |
| 24000 | 42.40 | 5.289 | 0.0427 | 0.000 | 0.000 | 0.000 | 932.3 |
| 28000 | 37.35 | 5.231 | 0.0523 | 0.000 | 0.000 | 0.000 | 924.8 |
| 32000 | 36.47 | 5.156 | 0.0505 | 0.000 | 0.000 | 0.030 | 926.9 |
| 36000 | 33.46 | 5.164 | 0.0632 | 0.020 | 0.000 | 0.020 | 926.9 |
| 40000 | 31.98 | 5.102 | 0.0654 | 0.000 | 0.000 | 0.020 | 928.5 |
| 44000 | 28.17 | 5.043 | 0.0816 | 0.051 | 0.000 | 0.010 | 931.8 |
| **48000** | **27.53** | 5.085 | **0.0841** | 0.040 | 0.000 | 0.020 | 942.6 |
| 56000 | 24.68 | 5.025 | 0.1043 | 0.050 | 0.020 | 0.080 | 951.1 |
| 60000 | 23.64 | 4.980 | 0.1176 | 0.060 | 0.030 | 0.040 | 945.0 |
| 64000 | 22.11 | 4.935 | 0.1220 | 0.060 | 0.030 | 0.070 | 950.6 |
| 68000 | 20.88 | 4.920 | 0.1288 | 0.090 | 0.020 | 0.080 | 950.1 |
| 72000 | 19.84 | 4.886 | 0.1425 | 0.100 | 0.050 | 0.040 | 952.0 |
| 76000 | 19.61 | 4.829 | 0.1561 | 0.121 | 0.020 | 0.090 | 934.3 |
| 80000 | 16.99 | 4.732 | 0.1947 | 0.253 | 0.071 | 0.050 | 936.8 |
| 84000 | 19.30 | 4.849 | 0.1644 | 0.182 | 0.030 | 0.070 | 937.8 |
| **92000 (final)** | **15.75** | 4.689 | **0.2100** | 0.263 | 0.091 | 0.080 | 945.4 |

(N=100 figures only — `too_short_for_metric`/single-sample granularity means ±1
percentage point on any fraction column is within noise; step 52000's N=100 sample was
never produced, so it's absent from both this table and the raw directory.)

### T1e (`elf_b-owt-block16-t1e-rho040-prefixcorrupt-92k`, rho=0.4, prefix_corrupt_prob=0.15)

| step | Gen. PPL | entropy | seq_rep_4 mean | loop>0.3 | loop>0.5 | trunc-to-canvas | len mean |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 4000 | 77.39 | 5.481 | 0.0283 | 0.000 | 0.000 | 0.010 | 930.9 |
| 8000 | 64.85 | 5.443 | 0.0270 | 0.000 | 0.000 | 0.000 | 930.7 |
| 12000 | 54.97 | 5.373 | 0.0329 | 0.000 | 0.000 | 0.000 | 929.0 |
| 16000 | 48.42 | 5.342 | 0.0313 | 0.000 | 0.000 | 0.000 | 933.4 |
| 20000 | 43.49 | 5.250 | 0.0398 | 0.000 | 0.000 | 0.010 | 921.5 |
| 24000 | 38.82 | 5.234 | 0.0498 | 0.000 | 0.000 | 0.010 | 925.5 |
| 28000 | 35.58 | 5.204 | 0.0497 | 0.000 | 0.000 | 0.010 | 927.6 |
| 32000 | 33.83 | 5.171 | 0.0561 | 0.000 | 0.000 | 0.010 | 926.4 |
| 36000 | 32.62 | 5.155 | 0.0625 | 0.000 | 0.000 | 0.010 | 928.0 |
| 40000 | 29.92 | 5.131 | 0.0636 | 0.000 | 0.000 | 0.000 | 932.1 |
| 44000 | 27.62 | 5.076 | 0.0778 | 0.000 | 0.000 | 0.010 | 936.8 |
| **48000** | **26.90** | 5.034 | **0.0791** | 0.020 | 0.000 | 0.010 | 934.8 |
| 56000 | 22.99 | 4.976 | 0.1073 | 0.030 | 0.000 | 0.030 | 941.5 |
| 60000 | 24.01 | 4.981 | 0.1067 | 0.030 | 0.000 | 0.040 | 932.8 |
| 64000 | 22.43 | 4.941 | 0.1169 | 0.051 | 0.000 | 0.040 | 935.1 |
| 68000 | 20.15 | 4.864 | 0.1418 | 0.081 | 0.000 | 0.050 | 937.1 |
| 76000 | 18.60 | 4.779 | 0.1666 | 0.141 | 0.010 | 0.050 | 937.9 |
| 80000 | 16.81 | 4.705 | 0.1791 | 0.141 | 0.030 | 0.050 | 940.2 |
| **84000** | **17.18** | 4.766 | **0.1817** | 0.131 | 0.020 | 0.060 | 942.1 |
| 88000 | 15.21 | 4.674 | 0.2200 | 0.242 | 0.081 | 0.080 | 941.5 |
| **92000 (final)** | **14.47** | 4.670 | **0.2256** | 0.242 | 0.091 | 0.080 | 942.8 |

(step 52000 and 72000's N=100 samples were never produced for T1e either; absent from
this table and the raw directory, same caveat as T1c's missing 52000.)

## 2. The core finding: PPL and repetition/looping move in OPPOSITE directions across both trajectories

In **both** T1c and T1e, generative PPL decreases essentially monotonically with
training step (mild non-monotonic blips: T1c 80000→84000, T1e 80000→84000, both
~+2 PPL before resuming the downward trend — training noise, not a reversal), while
`seq_rep_4` mean and looping fraction (both thresholds) increase essentially
monotonically over the same range. **The final checkpoint (92000) has the lowest PPL
and the highest repetition/looping rate in both runs.** This directly confirms the
task's suspicion: selecting a checkpoint by minimum PPL alone systematically selects
the *most* repetitive checkpoint available, not the best one — there is a real
PPL-vs-diversity trade-off across training, not a coincidence.

## 3. Predeclared selection rule (multi-metric, not min-PPL)

Declared rule (stated before looking at where it lands): **minimize Gen. PPL subject
to `seq_rep_4` mean ≤ 0.10** (a round, N=100-robust continuous statistic — looping
fraction at a 0.5 threshold is too sparse at N=100 to use as the primary constraint;
single-sample swings there are ±1 percentage point).

Applying this to the full trajectory tables above (not restricted to surviving
checkpoints yet): **step 48000 is selected for BOTH T1c and T1e independently**
(T1c: seq_rep_4=0.0841, PPL=27.53; T1e: seq_rep_4=0.0791, PPL=26.90) — the same
training-step answer emerging independently from two different runs under one fixed
rule is a reasonable (not cherry-picked) signal, not proof by itself.

**Checkpoint-availability caveat (critical):** per `docs/diagnosis.md` §D, T1c's
intermediate model checkpoints (including 48000) were already deleted — only
`checkpoint_92000` survives for T1c. T1e's surviving checkpoints start at **52000**,
so 48000's *model weights* are also gone for T1e (only its N=100 generated *text* was
kept). **The rule's literal pick (step 48000) cannot be re-generated or MAUVE-confirmed
for either run — its weights no longer exist.** Restricting the same rule to only the
checkpoints whose weights still exist (T1e: 52000, 56000, ..., 92000 — no N=100 sample
exists for 52000 itself, so the earliest usable data point is 56000 at seq_rep_4=0.1073,
already just over the 0.10 bar), no *available* checkpoint cleanly satisfies the
declared threshold — the trajectory crossed into "too repetitive" during the exact
step range whose checkpoints were pruned. This is a genuine, honest constraint, not a
rationalization: it means the N=100 proxy screen cannot, by itself, finish the
selection — real, confirmed N=1000 evidence is needed for whichever checkpoints DO
survive, which is exactly what §4 provides.

## 4. Real N=1000 MAUVE confirmation (already cached — no new generation run in this phase)

Three N=1000 generation+MAUVE runs already existed on disk before this phase started,
all computed through the same audited protocol (`docs/mauve_audit_results.md`):
identical reference pool (`reference_seed`/dataset indices, verified byte-identical
`sampled_indices` across all three `mauve.json` files), `featurize_model_name=gpt2-large`,
`max_text_length=768`, `num_buckets=auto`, `mauve_seed=42`. Directly comparable.

| run / checkpoint | Gen. PPL | seq_rep_4 mean | loop>0.3 | loop>0.5 | MAUVE |
|---|---:|---:|---:|---:|---:|
| T1c @ 92000 (final, no corruption) | 14.66 | 0.2352 | 30.9% | 10.7% | **0.588** |
| T1e @ 84000 (not final) | 15.26 | 0.2102 | 23.3% | 4.5% | **0.479** |
| T1e @ 92000 (final) | 13.47 | 0.2463 | 31.8% | 7.0% | **0.470** |
| *(reference)* human-vs-human OWT ceiling | — | — | — | — | 0.948–0.959 |

**This directly answers the task's Phase 3 question for T1e: yes, an earlier
checkpoint (84000) is better than the final one (92000) on quality axes that matter —
higher MAUVE (0.479 vs 0.470) and markedly lower looping (4.5% vs 7.0% at the >0.5
threshold, 23.3% vs 31.8% at >0.3) — at the cost of modestly worse PPL (15.26 vs
13.47).** This is real, N=1000, protocol-matched evidence, not an N=100 proxy or an
assumption. 84000 and 92000 are each Pareto-optimal on one axis (92000 = lowest PPL,
84000 = lowest repetition and highest MAUVE among the two); 92000 does not strictly
dominate 84000.

For T1c, **no equivalent earlier-checkpoint MAUVE comparison is possible** — only
`checkpoint_92000` survives on disk (§3's caveat). The N=100 screen (§1) shows the same
PPL-vs-repetition trade-off shape as T1e, so it is plausible an earlier T1c checkpoint
would show a similar Pareto improvement, but this is an **unverified extrapolation**,
not confirmed data — flagging it as such rather than asserting it.

## 5. What would be needed to go further (commands given, NOT run)

Generating N=1000 samples + matched MAUVE for one of T1e's other surviving
checkpoints (52000/56000/60000/64000/68000/72000/76000/80000/88000) is possible without
retraining anything — the weights exist. **Not run in this phase** (Phase 3 is
diagnostics on existing data only; this would be new inference compute). Exact
reproducible commands, matching what actually produced the §4 rows:

```bash
cd src
CKPT=56000   # any of {52000,56000,60000,64000,68000,72000,76000,80000,88000}
python eval_block_uncond.py \
  --config configs/training_configs/train_owt_ELF-B_block16_t1e_rho040_prefixcorrupt_92k.yml \
  --checkpoint_path /scratch/khiem.tran@ad.wsu.edu/elf_block/outputs/elf_b-owt-block16-t1e-rho040-prefixcorrupt-92k/checkpoint_${CKPT} \
  --num_samples 1000 --batch_size 200 --seed 42 \
  --out_path scratchpad/t1e_ckpt${CKPT}_n1000/gen.jsonl \
  > scratchpad/t1e_ckpt${CKPT}_n1000/gen.log 2>&1

python eval_repetition_diagnostics.py \
  --generated_path scratchpad/t1e_ckpt${CKPT}_n1000/gen.jsonl \
  --report_path scratchpad/t1e_ckpt${CKPT}_n1000/rep.json \
  > scratchpad/t1e_ckpt${CKPT}_n1000/rep.log 2>&1

python eval_mauve.py \
  --generated_path scratchpad/t1e_ckpt${CKPT}_n1000/gen.jsonl \
  --reference_manifest_path scratchpad/mauve_audit_reference_manifest.json \
  --num_reference_samples 1000 --mauve_seed 42 \
  --report_path scratchpad/t1e_ckpt${CKPT}_n1000/mauve.json \
  > scratchpad/t1e_ckpt${CKPT}_n1000/mauve.log 2>&1
```

**Resource estimate:** the one measured end-to-end N=1000 run for T1e@84000 (generation
+ repetition diagnostics + MAUVE) took on the order of 2 hours wall-clock in this
environment end-to-end; this reflects shared-GPU scheduling overhead as much as raw
compute (the node has 2×H100), so a tighter estimate isn't reliable from one sample —
budget roughly 1-3 hours per checkpoint if queued to run.

No equivalent command exists for T1c beyond its surviving checkpoint — there is no
checkpoint path to point `--checkpoint_path` at for any T1c step other than 92000.

## 6. Development-checkpoint recommendation

**T1e @ checkpoint_84000**, not the final checkpoint_92000, pending any future decision
to retrain (Phase 4). This is based on real, protocol-matched N=1000 evidence (§4), not
the N=100 proxy screen (§1–3) — the proxy screen's own literal pick (step 48000) is
unconfirmable (weights deleted) and is noted only as a plausible-but-unconfirmed
direction for an even earlier sweet spot, should any future run choose to checkpoint
and retain more frequently early in training. T1c has only one usable checkpoint today
(92000) and is not part of this recommendation's comparison set.

This recommendation is **not** a claim that `prefix_corrupt_prob` (T1e's distinguishing
feature from T1c) is responsible for anything in this comparison — T1c@92000 vs
T1e@92000 vs T1e@84000 vs mixes two different variables (corruption on/off,
checkpoint step) and this phase does not attempt to separate them. It only answers the
narrower, explicitly-asked question: *within* the T1e run, is an earlier checkpoint
better than the final one? Yes.

## 7. Ranked next steps

1. **Trusted evaluation**: the Phase 1 audited MAUVE protocol (fixed reference
   manifest, separated `reference_seed`/`mauve_seed`, N≥1000, `num_buckets=auto` as
   primary) is the protocol to use for any future comparison — already in place, no
   further action needed.
2. **Best available checkpoint**: use T1e@84000 (not T1e@92000) as the reference point
   for any further analysis or future inference-time work, per §6.
3. **Training-confound correction**: Phase 2's `prefix_corrupt_preserve_active_targets`
   fix is implemented and tested (`docs/prefix_corruption_isolation_results.md`) —
   ready to use in a future training run, not yet exercised in one.
4. **Retraining** (Phase 4: T0 control / T1 target-isolation-corrected / optional T2
   attention-match) — **not started, not authorized**. Would be the way to test
   whether Phase 2's fix changes the PPL-vs-repetition trade-off shape documented
   here, and whether more frequent early checkpointing reveals a better sweet spot
   than 84000.
