#!/usr/bin/env python
"""MAUVE evaluation for unconditional generation (OWT/LM1B): compares the distribution
of already-generated text (from eval_block_uncond.py's --out_path) against a sample of
real text from the task's own dataset. Unlike BLEU/ROUGE (used for the conditional
tasks), MAUVE needs no per-example reference -- it scores the generated SAMPLE as a
whole against a real-text SAMPLE, which is the right comparison for unconditional
generation (there's no ground-truth continuation per generated example).

Does not run any generation itself -- point --generated_path at an existing
eval_block_uncond.py --out_path JSONL (one {"generated": ...} object per line). Does
not touch train.py, train_step.py, generation.py, or eval_block_uncond.py; this is a
read-only offline scorer over already-produced artifacts.

Requires the optional `mauve-text` package (see requirements-eval-mauve.txt) -- NOT a
dependency of training/inference/other eval paths.

Every run prints and (optionally) saves a full provenance report: exact N, reference
split/row indices, measured length distributions under the MAUVE judge tokenizer,
empty/duplicate rates, judge protocol (model/window/seed), and installed package
versions -- so a later run can be checked for comparability before trusting a score
delta, and a suspicious score can be audited instead of accepted at face value.

Reproducibility (see docs/diagnosis.md section A for the issues this addresses):
  --seed alone (legacy): the ORIGINAL behavior -- one seed drives BOTH which reference
    rows get sampled AND MAUVE's own k-means/PCA clustering. Still the default when
    none of --reference_seed/--mauve_seed/--subset_seed are given, so every existing
    script/command invoking this with just --seed is completely unaffected.
  --reference_seed / --mauve_seed: independent knobs. Changing --mauve_seed alone
    must not change which reference rows are selected or which generated texts are
    scored -- only MAUVE's internal clustering. --subset_seed, if given, overrides
    which nested-pool permutation is used (for probing whether a result is sensitive
    to the specific reference ROW composition, not just its size) while
    --reference_seed still identifies "the" canonical reference pool for provenance.
  --reference_manifest_path / --write_reference_manifest_path: a reference pool,
    once built, can be saved (dataset identifier/split/tokenizer/seed/sampled
    indices/weak content fingerprint) and replayed later WITHOUT resampling --
    required for a true sample-size (N) sensitivity study, since independently
    calling the old per-N sampling is not guaranteed to produce nested subsets (see
    docs/diagnosis.md section A2).
  --num_buckets: diagnostic-only knob (library default remains 'auto' for the
    primary/headline score); exposed so a K-sensitivity sweep can vary it explicitly
    and have the choice recorded in the provenance report, never silently.
  --feature_cache_dir: optional directory to cache MAUVE's own GPT-2 featurization,
    keyed by exact corpus content + judge model + max_text_length + library version,
    so a sweep over --num_buckets/--mauve_seed on the SAME texts doesn't repeat the
    expensive GPT-2-large forward pass every time.
  --strict: treat conditions that are normally only logged as WARNINGs (reference/
    generated size mismatch, too little truncation, empty generations) as hard
    failures instead -- never silently continue past a known-bad protocol state.
"""
import argparse
import hashlib
import json
import logging
import os
import pickle
import sys

REPO_ROOT = __file__.rsplit("/", 1)[0]
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from transformers import AutoTokenizer

from utils.data_utils import load_dataset_split
from utils.mauve_eval_utils import (
    build_provenance_report, build_reference_manifest, build_reference_pool,
    dataset_fingerprint, decode_reference_rows, file_checksum, load_reference_manifest,
    nested_subset, sample_reference_texts, save_reference_manifest,
    validate_reference_manifest, validate_reference_split_args,
)
from utils.metrics_utils import compute_mauve, compute_mauve_from_features, featurize_texts_for_mauve
from utils.logging_utils import log_for_0

logging.basicConfig(
    format="%(levelname)s - %(name)s - %(message)s",
    handlers=[logging.StreamHandler(sys.stdout)],
    level=logging.INFO, force=True,
)


def parse_args():
    p = argparse.ArgumentParser(description="MAUVE score for an unconditional generation sample")
    p.add_argument("--generated_path", type=str, required=True,
                   help="JSONL from eval_block_uncond.py's --out_path (one {'generated': ...} per line).")
    p.add_argument("--reference_dataset", type=str, required=True,
                   help="HF repo id or local load_from_disk path for the real-text reference sample "
                        "(e.g. the task's own data_path/eval_data_path -- must be the SAME task as "
                        "--generated_path: never compare OWT generations to an LM1B reference or "
                        "vice versa, and never use WMT14/XSum data here).")
    p.add_argument("--reference_split_label", type=str, required=True,
                   choices=["train", "validation", "test", "other"],
                   help="What split --reference_dataset actually is. Required (not auto-detected) "
                        "so this is a documented, explicit protocol choice rather than a silent one. "
                        "If 'train', you must also pass --allow_train_split_as_reference.")
    p.add_argument("--allow_train_split_as_reference", action="store_true", default=False,
                   help="Required alongside --reference_split_label train. Some BlockELF datasets "
                        "(e.g. the cached embedded-language-flows/openwebtext-t5) have no separate "
                        "held-out split available in this environment -- using train data as the "
                        "human-reference distribution is a real limitation (soft risk of comparing "
                        "the model to data it may have trained on), not a silently-fine default.")
    p.add_argument("--tokenizer_name", type=str, default="t5-small",
                   help="Tokenizer the reference dataset's input_ids were encoded with (NOT the MAUVE "
                        "judge tokenizer, which is always GPT-2/GPT-2-large per --featurize_model_name).")
    p.add_argument("--num_reference_samples", type=int, default=None,
                   help="How many real-text examples to sample as the reference set. "
                        "Defaults to the generated sample's size (recommended: equal sizes).")
    p.add_argument("--featurize_model_name", type=str, default="gpt2-large")
    p.add_argument("--max_text_length", type=int, default=768,
                   help="MAUVE judge truncation window, measured in the featurizer's OWN "
                        "(GPT-2) tokenization -- not T5 tokens. Must match across any scores "
                        "being compared to each other. Default 768 (not mauve-text's own "
                        "default of 1024): mauve-text featurizes each text by its LAST "
                        "token's hidden state only, so a window AT OR ABOVE the natural "
                        "document-length distribution means almost nothing gets truncated and "
                        "each text's 'last token' lands at a different, data-dependent "
                        "position -- this alone was measured to collapse MAUVE from ~0.8 to "
                        "~0.2-0.3 on OWT-scale text, independent of generation quality. See "
                        "utils.metrics_utils.compute_mauve's docstring. If your text is much "
                        "shorter than 768 (e.g. LM1B), check --generated length diagnostics "
                        "(printed below) before assuming 768 is still the right choice. KEEP "
                        "THIS FIXED for the primary/headline protocol; a sensitivity sweep over "
                        "other windows must be clearly labeled diagnostic-only, not substituted "
                        "as the primary number.")
    p.add_argument("--device_id", type=int, default=0,
                   help="GPU device index for MAUVE's GPT-2 featurizer; -1 for CPU.")
    p.add_argument("--seed", type=int, default=42,
                   help="Legacy/fallback seed: used for reference-row sampling AND MAUVE's own "
                        "k-means step whenever --reference_seed/--mauve_seed are not given. "
                        "Exact original behavior, preserved for backward compatibility.")
    p.add_argument("--reference_seed", type=int, default=None,
                   help="Independent seed for reference-ROW SELECTION only. Defaults to --seed "
                        "when omitted (legacy behavior). Changing --mauve_seed without changing "
                        "this must not alter which reference rows are sampled.")
    p.add_argument("--mauve_seed", type=int, default=None,
                   help="Independent seed for MAUVE's own k-means/PCA clustering only. Defaults "
                        "to --seed when omitted (legacy behavior). Changing this without changing "
                        "--reference_seed/--subset_seed must not alter which texts are compared, "
                        "only how they're clustered.")
    p.add_argument("--subset_seed", type=int, default=None,
                   help="Optional override for which nested-reference-pool permutation to use "
                        "(see --reference_manifest_path). Lets a sample-size sensitivity study "
                        "probe a SECOND, independent reference-row composition without changing "
                        "--reference_seed (which still identifies the canonical/primary pool in "
                        "the provenance report). Defaults to --reference_seed (i.e. --seed) when "
                        "omitted -- no behavior change unless explicitly set.")
    p.add_argument("--num_buckets", default="auto",
                   help="MAUVE clustering resolution. DIAGNOSTIC ONLY -- the library's own "
                        "default ('auto') is what every historical score in this project used; "
                        "changing this is for an explicit, clearly-labeled K-sensitivity study, "
                        "never for picking whichever value yields the largest score as 'the' "
                        "reported number. Accepts an int or the literal string 'auto'.")
    p.add_argument("--reference_manifest_path", type=str, default=None,
                   help="Path to a saved reference-pool manifest (see "
                        "utils.mauve_eval_utils.build_reference_manifest). If it exists, reference "
                        "rows are REPLAYED from it (validated against --reference_dataset/"
                        "--reference_split_label/--tokenizer_name/the effective reference seed) "
                        "instead of resampled -- required for true nested-subset sample-size "
                        "studies. If it doesn't exist yet, one is built fresh at this run's "
                        "--num_reference_samples (or --reference_manifest_max_n if larger) and, "
                        "if --write_reference_manifest_path is also given, saved there.")
    p.add_argument("--write_reference_manifest_path", type=str, default=None,
                   help="Where to save a freshly-built reference manifest (see "
                        "--reference_manifest_path). If omitted, a freshly-built pool is used "
                        "for this run only and not persisted.")
    p.add_argument("--reference_manifest_max_n", type=int, default=None,
                   help="When BUILDING a new reference manifest (not loading an existing one), "
                        "how large a pool to sample -- larger than this run's own "
                        "--num_reference_samples if you intend to reuse nested smaller subsets of "
                        "the same manifest later (e.g. build once at 1000, reuse prefixes at 100/"
                        "250/500/750 without resampling). Defaults to this run's own N.")
    p.add_argument("--feature_cache_dir", type=str, default=None,
                   help="Optional directory to cache MAUVE's GPT-2 featurization of the generated/"
                        "reference corpora, keyed by exact text content + judge model + "
                        "max_text_length (+ a library-version tag) -- so a sweep over --num_buckets "
                        "or --mauve_seed on the IDENTICAL corpus doesn't repeat the expensive "
                        "GPT-2-large forward pass each time. Never reused across a DIFFERENT corpus "
                        "(the cache key includes a content hash specifically to prevent that).")
    p.add_argument("--strict", action="store_true", default=False,
                   help="Treat conditions normally only logged as WARNINGs (reference/generated "
                        "size mismatch, <50%% truncation by --max_text_length on either side, any "
                        "empty generated text) as hard failures (raise) instead of continuing. "
                        "Never silently drops/filters the offending samples either way -- strict "
                        "mode fails loudly on the SAME unfiltered data, it does not clean the data "
                        "and retry.")
    p.add_argument("--report_path", type=str, default=None,
                   help="Optional path to save the full provenance report as JSON.")
    return p.parse_args()


def _corpus_cache_key(texts, featurize_model_name, max_text_length):
    """Content-addressed cache key for a (texts, model, window) featurization: hashes
    the exact text content (not just count/path), so a cache entry can never be
    silently reused for different text with the same N or same file path."""
    h = hashlib.sha256()
    h.update(featurize_model_name.encode())
    h.update(str(max_text_length).encode())
    h.update(str(len(texts)).encode())
    for t in texts:
        h.update(t.encode("utf-8", errors="replace"))
        h.update(b"\x00")
    return h.hexdigest()


def _get_or_compute_features(texts, name, featurize_model_name, max_text_length, device_id,
                              cache_dir, verbose):
    if not cache_dir:
        return featurize_texts_for_mauve(
            texts, featurize_model_name=featurize_model_name, max_text_length=max_text_length,
            device_id=device_id, verbose=verbose,
        )
    os.makedirs(cache_dir, exist_ok=True)
    key = _corpus_cache_key(texts, featurize_model_name, max_text_length)
    cache_path = os.path.join(cache_dir, f"{name}_{key}.pkl")
    if os.path.exists(cache_path):
        log_for_0(f"Loading cached {name} features from {cache_path}")
        with open(cache_path, "rb") as f:
            return pickle.load(f)
    features = featurize_texts_for_mauve(
        texts, featurize_model_name=featurize_model_name, max_text_length=max_text_length,
        device_id=device_id, verbose=verbose,
    )
    with open(cache_path, "wb") as f:
        pickle.dump(features, f)
    log_for_0(f"Cached {name} features to {cache_path}")
    return features


def main():
    args = parse_args()

    validate_reference_split_args(args.reference_split_label, args.allow_train_split_as_reference)

    reference_seed = args.reference_seed if args.reference_seed is not None else args.seed
    mauve_seed = args.mauve_seed if args.mauve_seed is not None else args.seed
    subset_seed = args.subset_seed if args.subset_seed is not None else reference_seed

    generated_texts = []
    with open(args.generated_path, "r", encoding="utf-8") as f:
        for line in f:
            generated_texts.append(json.loads(line)["generated"])
    log_for_0(f"Loaded {len(generated_texts)} generated texts from {args.generated_path}")
    generated_checksum = file_checksum(args.generated_path)

    n_ref = args.num_reference_samples or len(generated_texts)

    tokenizer = AutoTokenizer.from_pretrained(args.tokenizer_name)
    ds = load_dataset_split(args.reference_dataset)
    log_for_0(f"Reference dataset {args.reference_dataset} "
              f"(split_label={args.reference_split_label}): {len(ds)} rows")
    if args.reference_split_label == "train":
        log_for_0(
            "WARNING: using the TRAIN split as the MAUVE human-reference distribution "
            "(--allow_train_split_as_reference was set). This is a real protocol limitation, "
            "not a clean held-out comparison -- recorded in the provenance report."
        )

    manifest_path_used = None
    if args.reference_manifest_path and os.path.isfile(args.reference_manifest_path):
        manifest = load_reference_manifest(args.reference_manifest_path)
        validate_reference_manifest(
            manifest, dataset_identifier=args.reference_dataset,
            split_label=args.reference_split_label, tokenizer_name=args.tokenizer_name,
            reference_seed=subset_seed, min_n=n_ref,
            dataset_fingerprint_value=dataset_fingerprint(ds),
        )
        indices = manifest["indices"][:n_ref]
        reference_texts = decode_reference_rows(ds, tokenizer, indices)
        reference_indices = indices
        manifest_path_used = args.reference_manifest_path
        log_for_0(f"Replayed {len(reference_texts)} reference rows from manifest "
                  f"{args.reference_manifest_path} (reference_seed={subset_seed}, no resampling)")
    else:
        max_n = max(args.reference_manifest_max_n or 0, n_ref)
        pool_texts, pool_indices = build_reference_pool(ds, tokenizer, max_n, subset_seed)
        reference_texts, reference_indices = nested_subset(pool_texts, pool_indices, n_ref)
        log_for_0(f"Sampled {len(reference_texts)} real reference texts "
                  f"(reference_seed={subset_seed}, pool built at max_n={max_n})")
        if args.write_reference_manifest_path:
            manifest = build_reference_manifest(
                dataset_identifier=args.reference_dataset, split_label=args.reference_split_label,
                tokenizer_name=args.tokenizer_name, max_n=max_n, reference_seed=subset_seed,
                indices=pool_indices, dataset_fingerprint_value=dataset_fingerprint(ds),
            )
            save_reference_manifest(args.write_reference_manifest_path, manifest)
            manifest_path_used = args.write_reference_manifest_path
            log_for_0(f"Saved reference manifest to {args.write_reference_manifest_path} "
                      f"(max_n={max_n}, reference_seed={subset_seed}) for future nested reuse")

    if len(reference_texts) != len(generated_texts):
        msg = (
            f"reference sample size ({len(reference_texts)}) != generated sample size "
            f"({len(generated_texts)}) -- the reference dataset had fewer than "
            f"{len(generated_texts)} rows available."
        )
        if args.strict:
            raise ValueError(f"STRICT MODE: {msg}")
        log_for_0(f"WARNING: {msg} Recorded in the provenance report; "
                  f"consider this before comparing scores to a matched-size run.")

    empty_generated = sum(1 for t in generated_texts if not t.strip())
    if empty_generated > 0:
        msg = f"{empty_generated}/{len(generated_texts)} generated texts are empty."
        if args.strict:
            raise ValueError(
                f"STRICT MODE: {msg} Not silently dropped -- fix the generation pipeline or "
                f"rerun without --strict to proceed with them included (mauve-text itself "
                f"drops empty strings internally before featurization; see docs/diagnosis.md)."
            )
        log_for_0(f"WARNING: {msg} Not filtered -- included as-is (the `mauve` package itself "
                  f"drops empty strings internally before featurization; see provenance report "
                  f"for the measured empty_fraction).")

    if args.feature_cache_dir:
        p_features = _get_or_compute_features(
            reference_texts, "reference", args.featurize_model_name, args.max_text_length,
            args.device_id, args.feature_cache_dir, verbose=True,
        )
        q_features = _get_or_compute_features(
            generated_texts, "generated", args.featurize_model_name, args.max_text_length,
            args.device_id, args.feature_cache_dir, verbose=True,
        )
        mauve_score = compute_mauve_from_features(
            p_features=p_features, q_features=q_features,
            num_buckets=args.num_buckets, seed=mauve_seed, verbose=True,
        )
    else:
        mauve_score = compute_mauve(
            generated_texts=generated_texts, reference_texts=reference_texts,
            featurize_model_name=args.featurize_model_name, max_text_length=args.max_text_length,
            device_id=args.device_id, verbose=True, seed=mauve_seed, num_buckets=args.num_buckets,
        )

    judge_tokenizer_name = args.featurize_model_name if "gpt2" in args.featurize_model_name else "gpt2"
    judge_tokenizer = AutoTokenizer.from_pretrained(judge_tokenizer_name)
    report = build_provenance_report(
        generated_path=args.generated_path, generated_texts=generated_texts,
        reference_dataset_path=args.reference_dataset, reference_texts=reference_texts,
        reference_indices=reference_indices, reference_split_label=args.reference_split_label,
        judge_tokenizer=judge_tokenizer, featurize_model_name=args.featurize_model_name,
        max_text_length=args.max_text_length, seed=mauve_seed, reference_seed=subset_seed,
        num_buckets=args.num_buckets, reference_manifest_path=manifest_path_used,
        generated_checksum=generated_checksum, mauve_score=mauve_score,
    )

    log_for_0("=" * 60)
    log_for_0(f"Generated sample: {args.generated_path} (n={len(generated_texts)}, "
              f"sha256={generated_checksum[:16]}...)")
    log_for_0(f"Reference sample: {args.reference_dataset} "
              f"(split_label={args.reference_split_label}, n={len(reference_texts)})")
    log_for_0(f"Seeds: reference_seed={subset_seed} mauve_seed={mauve_seed} num_buckets={args.num_buckets}")
    log_for_0(f"MAUVE: {mauve_score:.4f}")
    log_for_0(f"Generated length (judge tokens): mean={report['generated']['mean_judge_tokens']:.1f} "
              f"median={report['generated']['median_judge_tokens']} "
              f"p10={report['generated']['p10_judge_tokens']} p90={report['generated']['p90_judge_tokens']}")
    log_for_0(f"Reference length (judge tokens): mean={report['reference']['mean_judge_tokens']:.1f} "
              f"median={report['reference']['median_judge_tokens']} "
              f"p10={report['reference']['p10_judge_tokens']} p90={report['reference']['p90_judge_tokens']}")
    log_for_0(f"Generated empty/duplicate fraction: "
              f"{report['generated']['empty_fraction']:.4f} / {report['generated']['duplicate_fraction']:.4f}")
    log_for_0(f"Reference empty/duplicate fraction: "
              f"{report['reference']['empty_fraction']:.4f} / {report['reference']['duplicate_fraction']:.4f}")
    log_for_0("=" * 60)

    # Protective check for the exact bug class documented in compute_mauve's docstring:
    # mauve-text featurizes each text by its LAST token only, so if --max_text_length
    # is at/above most texts' natural length, almost nothing gets truncated and each
    # text's "last token" lands at a different, data-dependent position -- this alone
    # was measured to collapse MAUVE from ~0.8 to ~0.2-0.3 on OWT, independent of
    # quality. A LOW truncation fraction here is the warning sign (the window isn't
    # doing its job of forcing a consistent last-token position), not a high one.
    gen_trunc = report["generated"]["truncated_by_judge_window_fraction"]
    ref_trunc = report["reference"]["truncated_by_judge_window_fraction"]
    if gen_trunc < 0.5 or ref_trunc < 0.5:
        msg = (
            f"only {gen_trunc:.1%} of generated / {ref_trunc:.1%} of reference texts "
            f"were actually truncated by max_text_length={args.max_text_length} -- most texts are "
            f"shorter than this window, so their MAUVE 'last token' position is data-dependent "
            f"rather than forced consistent. This is the exact mechanism that collapsed OWT's "
            f"MAUVE from ~0.8 to ~0.2-0.3 at the wrong window size (see compute_mauve's docstring)."
        )
        if args.strict:
            raise ValueError(f"STRICT MODE: {msg}")
        log_for_0(
            f"WARNING: {msg} If this score looks suspiciously low, try a SMALLER "
            f"--max_text_length (below the bulk of both length distributions above) before "
            f"concluding it reflects real quality."
        )

    if args.report_path:
        with open(args.report_path, "w", encoding="utf-8") as f:
            json.dump(report, f, indent=2)
        log_for_0(f"Saved full provenance report to {args.report_path}")


if __name__ == "__main__":
    main()
