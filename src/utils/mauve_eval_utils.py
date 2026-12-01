"""Diagnostics and provenance helpers for MAUVE evaluation (see eval_mauve.py).

Kept separate from metrics_utils.py's `compute_mauve` (the raw score wrapper around the
`mauve` package) so these plain, CPU-only, dependency-light functions can be unit
tested without needing `mauve`/GPU/network -- only `transformers`' tokenizer and the
stdlib are required.
"""
import hashlib
import json
import random
from collections import Counter


def sample_reference_texts(dataset, tokenizer, n_samples, seed):
    """Deterministically sample `n_samples` distinct rows from `dataset` (sampling
    WITHOUT replacement via `random.Random(seed).sample`, so no index -- and therefore
    no reference text -- can repeat within one call), and decode each via its own
    recorded `sequence_length` column (falling back to the full `input_ids` length if
    the column is absent).

    This `ids[:seq_len]` slice-before-decode is what makes EOS-used-as-pad-token safe:
    `pad_token: eos` (BlockELF's LM1B/OWT configs) means any position past the real
    content is EOS, identical to a real end-of-sequence token. Slicing to the recorded
    true length *before* decoding guarantees only the real content is kept, independent
    of `skip_special_tokens` -- decoding the full, unsliced array and relying on
    `skip_special_tokens=True` to strip trailing EOS/pad would be the fragile version
    of this (it works for simple trailing-pad cases but is not what this function
    does; it is called out here because it's the anti-pattern this guards against).

    Returns (texts, indices) -- `indices` is exposed so callers can fingerprint/report
    exactly which rows were sampled (reproducibility / duplicate-across-runs checks).
    """
    n = min(n_samples, len(dataset))
    indices = random.Random(seed).sample(range(len(dataset)), n)
    texts = []
    for i in indices:
        row = dataset[i]
        seq_len = row.get("sequence_length", len(row["input_ids"]))
        ids = row["input_ids"][:seq_len]
        texts.append(tokenizer.decode(ids, skip_special_tokens=True))
    return texts, indices


def decode_reference_rows(dataset, tokenizer, indices):
    """Decode a specific, caller-supplied list of dataset row indices (not a fresh
    sample) -- the EOS-as-pad-safe slice-before-decode logic from
    `sample_reference_texts`, factored out so a previously-recorded index list (from a
    reference manifest, see `build_reference_pool`/`save_reference_manifest`) can be
    replayed exactly without resampling.
    """
    texts = []
    for i in indices:
        row = dataset[i]
        seq_len = row.get("sequence_length", len(row["input_ids"]))
        ids = row["input_ids"][:seq_len]
        texts.append(tokenizer.decode(ids, skip_special_tokens=True))
    return texts


def build_reference_pool(dataset, tokenizer, max_n, reference_seed):
    """Deterministically sample up to `max_n` DISTINCT rows from `dataset` via a
    SINGLE `random.Random(reference_seed).sample(range(len(dataset)), n)` call, then
    decode them in that fixed order.

    Use this (NOT `sample_reference_texts`) whenever a sample-size sensitivity study
    needs genuinely NESTED subsets across different N: `random.Random(seed).sample`
    is not guaranteed to be prefix-stable across different `n` values for the same
    seed (two independent calls with n=100 and n=1000 can select a different row
    COMPOSITION, not just a different count -- see docs/diagnosis.md section A2).
    Building ONE pool at the largest N needed, then slicing prefixes of its returned
    (texts, indices) via `nested_subset`, guarantees true nesting by construction:
    smaller-N text sets are always a strict subset of larger-N ones, sampled and
    ordered identically every time for a fixed (dataset, reference_seed, max_n).

    Returns (texts, indices) -- the full pool at the requested max_n (or
    len(dataset) if smaller).
    """
    n = min(max_n, len(dataset))
    indices = random.Random(reference_seed).sample(range(len(dataset)), n)
    return decode_reference_rows(dataset, tokenizer, indices), indices


def nested_subset(texts, indices, n):
    """Prefix-slice a (texts, indices) pool built by `build_reference_pool` down to a
    smaller nested `n`. Raises (rather than silently truncating to whatever's
    available) if the pool wasn't built large enough -- callers should rebuild with a
    bigger `max_n` instead of getting fewer rows than requested without noticing.
    """
    if n > len(texts):
        raise ValueError(
            f"requested nested subset n={n} exceeds pool size {len(texts)}; "
            f"rebuild the pool with max_n >= {n}"
        )
    return texts[:n], indices[:n]


def dataset_fingerprint(dataset, sample_positions=(0, 1, 2, -3, -2, -1)):
    """A cheap, weak fingerprint of a dataset's identity/content: hashes `len(dataset)`
    plus a handful of boundary rows' `input_ids`. NOT a full content hash (reading an
    entire multi-million-row HF dataset to hash it exactly is not cheap) -- intended
    only to catch "this is obviously a different/reloaded/reordered dataset" when
    validating a reference manifest against the dataset it's replayed against, not to
    guarantee byte-for-byte content equality.
    """
    h = hashlib.sha256()
    h.update(str(len(dataset)).encode())
    for pos in sample_positions:
        try:
            row = dataset[pos]
            h.update(str(row.get("input_ids", ""))[:200].encode())
        except (IndexError, KeyError, TypeError):
            pass
    return h.hexdigest()[:16]


def build_reference_manifest(
    *, dataset_identifier, split_label, tokenizer_name, max_n, reference_seed,
    indices, dataset_fingerprint_value,
):
    """Assemble a reference-pool manifest: everything needed to replay the EXACT same
    reference row selection later without resampling, and to detect (not silently
    ignore) a protocol mismatch if it's reused against a different dataset/seed/split.
    """
    return {
        "dataset_identifier": dataset_identifier,
        "split_label": split_label,
        "tokenizer_name": tokenizer_name,
        "max_n": max_n,
        "reference_seed": reference_seed,
        "indices": indices,
        "dataset_fingerprint": dataset_fingerprint_value,
    }


def save_reference_manifest(path, manifest):
    with open(path, "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)


def load_reference_manifest(path):
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def validate_reference_manifest(
    manifest, *, dataset_identifier, split_label, tokenizer_name, reference_seed,
    min_n, dataset_fingerprint_value=None,
):
    """Raises ValueError if a loaded manifest doesn't match the requested protocol
    parameters, or doesn't contain enough rows for the requested `min_n` -- a loaded
    manifest must never be silently reused under a different protocol than the one it
    was built for. `dataset_fingerprint_value` is optional (pass None to skip that
    specific check, e.g. if recomputing it is inconvenient) but recommended whenever
    available.
    """
    mismatches = []
    if manifest["dataset_identifier"] != dataset_identifier:
        mismatches.append(
            f"dataset_identifier: manifest={manifest['dataset_identifier']!r} "
            f"vs requested={dataset_identifier!r}"
        )
    if manifest["split_label"] != split_label:
        mismatches.append(
            f"split_label: manifest={manifest['split_label']!r} vs requested={split_label!r}"
        )
    if manifest["tokenizer_name"] != tokenizer_name:
        mismatches.append(
            f"tokenizer_name: manifest={manifest['tokenizer_name']!r} "
            f"vs requested={tokenizer_name!r}"
        )
    if manifest["reference_seed"] != reference_seed:
        mismatches.append(
            f"reference_seed: manifest={manifest['reference_seed']} vs requested={reference_seed}"
        )
    if len(manifest["indices"]) < min_n:
        mismatches.append(
            f"manifest only has {len(manifest['indices'])} indices, need >= {min_n}"
        )
    if dataset_fingerprint_value is not None and manifest.get("dataset_fingerprint") != dataset_fingerprint_value:
        mismatches.append(
            f"dataset_fingerprint: manifest={manifest.get('dataset_fingerprint')!r} "
            f"vs current dataset={dataset_fingerprint_value!r} -- the underlying dataset "
            f"may have changed/reloaded differently since this manifest was built"
        )
    if mismatches:
        raise ValueError(
            "Loaded reference manifest does not match the requested protocol:\n  "
            + "\n  ".join(mismatches)
        )


def text_length_stats(texts, judge_tokenizer, max_text_length):
    """Length distribution of `texts` under the MAUVE *judge* tokenizer (GPT-2 by
    default) -- deliberately NOT the T5 tokenizer BlockELF trains/decodes with, since
    that's the tokenization MAUVE's featurizer actually sees and truncates by. Also
    reports the empty-text fraction and how many texts would be truncated by
    `max_text_length` (the window actually passed to `mauve.compute_mauve`).
    """
    lengths = [len(judge_tokenizer(t)["input_ids"]) for t in texts]
    n = len(texts)
    lengths_sorted = sorted(lengths)

    def pct(p):
        if not lengths_sorted:
            return 0
        idx = min(len(lengths_sorted) - 1, int(p * len(lengths_sorted)))
        return lengths_sorted[idx]

    empty = sum(1 for t in texts if not t.strip())
    truncated = sum(1 for L in lengths if L > max_text_length)
    return {
        "n": n,
        "mean_judge_tokens": (sum(lengths) / n) if n else 0.0,
        "median_judge_tokens": pct(0.5),
        "p10_judge_tokens": pct(0.10),
        "p90_judge_tokens": pct(0.90),
        "empty_fraction": (empty / n) if n else 0.0,
        "truncated_by_judge_window_fraction": (truncated / n) if n else 0.0,
    }


def duplicate_fraction(texts):
    """Fraction of `texts` that are exact-string duplicates of an earlier entry in the
    same list (0.0 if every text is unique). A nonzero value for a freshly-sampled
    reference set (sampled without replacement, per `sample_reference_texts`) would
    mean the underlying dataset itself contains duplicate rows, not a sampling bug.
    """
    n = len(texts)
    if n == 0:
        return 0.0
    counts = Counter(texts)
    duplicates = sum(c - 1 for c in counts.values() if c > 1)
    return duplicates / n


def file_checksum(path, chunk_size=1 << 20):
    """SHA-256 of a file's raw bytes -- used to fingerprint exactly which generated
    JSONL a MAUVE score was computed from (so a later comparison can confirm it's
    really the same saved samples, not a regenerated or edited file with the same
    path)."""
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(chunk_size), b""):
            h.update(chunk)
    return h.hexdigest()


def library_versions(module_names=("mauve", "torch", "transformers", "faiss")):
    versions = {}
    for mod_name in module_names:
        try:
            mod = __import__(mod_name)
            versions[mod_name] = getattr(mod, "__version__", "unknown")
        except ImportError:
            versions[mod_name] = "not installed"
    return versions


def validate_reference_split_args(reference_split_label, allow_train_split_as_reference):
    """Raises ValueError unless using the TRAIN split as the MAUVE human-reference
    distribution was an explicit, documented opt-in -- some BlockELF datasets (e.g. the
    cached embedded-language-flows/openwebtext-t5) have no separate held-out split
    available, and silently treating train data as "real/held-out" text would hide a
    real protocol limitation (soft risk of comparing the model to data it may have
    trained on) rather than exposing it. No-op for any other split label.
    """
    if reference_split_label == "train" and not allow_train_split_as_reference:
        raise ValueError(
            "reference_split_label='train' requires allow_train_split_as_reference=True -- "
            "using training data as the human-reference distribution is a real protocol "
            "limitation that must be a documented, opt-in choice, not a silent default. If a "
            "held-out validation/test split is available for this dataset, use that instead."
        )


def build_provenance_report(
    *, generated_path, generated_texts, reference_dataset_path, reference_texts,
    reference_indices, reference_split_label, judge_tokenizer, featurize_model_name,
    max_text_length, seed, mauve_score, reference_seed=None, num_buckets="auto",
    reference_manifest_path=None, generated_checksum=None,
):
    """Assembles the full protocol/provenance record the audit requires: exact N,
    reference split label + sampled-row indices, measured length distributions, empty
    and duplicate rates, judge protocol (model/window/seed), and installed package
    versions -- everything needed to tell whether a *later* run is actually comparable
    to this one, or to catch a suspiciously high/low score before trusting it.

    `seed` is always recorded as `mauve_seed` (MAUVE's own k-means/PCA seed) -- kept as
    the required/primary param for backward compatibility with existing callers.
    `reference_seed` is optional and recorded separately when given (the seed used for
    the reference-row SELECTION, which may differ from `mauve_seed` once a caller
    opts into independent `--reference_seed`/`--mauve_seed` CLI flags, see
    eval_mauve.py); when omitted, callers relying on the legacy single-`--seed`
    behavior get `reference_seed` reported as equal to `mauve_seed` (accurate for that
    legacy path, since both were in fact the same value there).
    """
    gen_stats = text_length_stats(generated_texts, judge_tokenizer, max_text_length)
    ref_stats = text_length_stats(reference_texts, judge_tokenizer, max_text_length)
    return {
        "mauve_score": mauve_score,
        "protocol": {
            "featurize_model_name": featurize_model_name,
            "max_text_length": max_text_length,
            "mauve_seed": seed,
            "reference_seed": reference_seed if reference_seed is not None else seed,
            "num_buckets": num_buckets,
            "reference_manifest_path": reference_manifest_path,
        },
        "generated": {
            "path": generated_path,
            "checksum_sha256": generated_checksum,
            "n": len(generated_texts),
            "duplicate_fraction": duplicate_fraction(generated_texts),
            **gen_stats,
        },
        "reference": {
            "dataset": reference_dataset_path,
            "split_label": reference_split_label,
            "n": len(reference_texts),
            "sampled_indices": sorted(reference_indices),
            "duplicate_fraction": duplicate_fraction(reference_texts),
            **ref_stats,
        },
        "library_versions": library_versions(),
    }
