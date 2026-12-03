"""Tests for train.py's resume-vs-warm-start resolution (utils.checkpoint_utils.
resolve_auto_resume + find_latest_checkpoint/find_all_checkpoints): a new/unique
output_dir (every ablation config authored in this task uses one) must never
accidentally auto-resume a different run's checkpoints, and warm_start_checkpoint
must only apply when there is genuinely nothing to resume from.

Covers:
  1. find_all_checkpoints/find_latest_checkpoint: nonexistent/empty dir -> []/None;
     correctly sorts by NUMERIC step (not lexicographic -- "checkpoint_20000" must
     sort before "checkpoint_100000", which a plain string sort would get backwards).
  2. resolve_auto_resume: explicit `resume` is returned completely unchanged, auto-
     detection never overrides it (even if output_dir also happens to contain
     checkpoints). A genuinely empty/new output_dir resolves to (None, None) -- no
     auto-resume, so warm_start_checkpoint (train.py's own next conditional,
     `if config.warm_start_checkpoint and not config.resume`) correctly applies in
     that case. An output_dir that already contains checkpoints resolves to
     (output_dir, <specific checkpoint path>) -- auto-resume engages, and
     train.py's `warm_start_checkpoint and not config.resume` would then correctly
     skip warm-starting (resume takes priority, matching the existing documented
     contract in train.py).
  3. Two DIFFERENT configs pointed at two DIFFERENT (both fresh) output_dirs never
     cross-contaminate -- each resolves independently based on its own directory only.

Pure-CPU, filesystem-only (tempfile), no JAX/GPU. Run with:
    cd src && python tests/test_resume_warm_start_semantics.py
"""
import os
import sys
import tempfile

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from utils.checkpoint_utils import find_all_checkpoints, find_latest_checkpoint, resolve_auto_resume


def _touch_checkpoint_dir(base, step):
    path = os.path.join(base, f"checkpoint_{step}")
    os.makedirs(path, exist_ok=True)
    return path


def test_find_checkpoints_empty_and_nonexistent_dir():
    with tempfile.TemporaryDirectory() as tmp:
        empty_dir = os.path.join(tmp, "empty")
        os.makedirs(empty_dir)
        assert find_all_checkpoints(empty_dir) == []
        assert find_latest_checkpoint(empty_dir) is None

        nonexistent_dir = os.path.join(tmp, "does_not_exist_at_all")
        assert find_all_checkpoints(nonexistent_dir) == []
        assert find_latest_checkpoint(nonexistent_dir) is None
    print("[OK] find_all_checkpoints/find_latest_checkpoint return []/None for "
          "empty and nonexistent directories")


def test_find_checkpoints_sorts_numerically_not_lexicographically():
    with tempfile.TemporaryDirectory() as tmp:
        # Deliberately out-of-lexicographic order AND spanning a digit-count boundary
        # (20000 vs 100000) -- a plain string sort would put "checkpoint_100000"
        # before "checkpoint_20000" (since "1" < "2"), which is wrong numerically.
        for step in (20000, 4000, 100000, 8000):
            _touch_checkpoint_dir(tmp, step)
        all_ckpts = find_all_checkpoints(tmp)
        steps_in_order = [int(os.path.basename(p).split("_")[-1]) for p in all_ckpts]
        assert steps_in_order == [4000, 8000, 20000, 100000], (
            f"expected ascending numeric order, got {steps_in_order}"
        )
        assert find_latest_checkpoint(tmp).endswith("checkpoint_100000")
    print("[OK] find_all_checkpoints sorts by numeric step, not lexicographic string "
          "order (100000 correctly sorts after 20000)")


def test_resolve_auto_resume_explicit_resume_always_wins():
    with tempfile.TemporaryDirectory() as tmp:
        _touch_checkpoint_dir(tmp, 40000)  # output_dir DOES have a checkpoint
        explicit_path = "/some/other/explicit/resume/path"
        resolved, auto_ckpt = resolve_auto_resume(explicit_path, tmp)
        assert resolved == explicit_path, (
            "an explicit resume path must be returned completely unchanged, even "
            "when output_dir also happens to contain checkpoints"
        )
        assert auto_ckpt is None, "no auto-detection should occur when resume was already explicit"
    print("[OK] resolve_auto_resume: explicit resume always wins over auto-detection")


def test_resolve_auto_resume_fresh_output_dir_is_none():
    with tempfile.TemporaryDirectory() as tmp:
        fresh_dir = os.path.join(tmp, "brand_new_ablation_output_dir")
        resolved, auto_ckpt = resolve_auto_resume(None, fresh_dir)
        assert resolved is None, (
            "a genuinely new/unique output_dir (no checkpoints ever written there) "
            "must resolve to no-resume -- it must never silently 'find' a different "
            "run's checkpoints or invent one"
        )
        assert auto_ckpt is None
    print("[OK] resolve_auto_resume: a fresh/unique output_dir never auto-resumes")


def test_resolve_auto_resume_detects_existing_checkpoint():
    with tempfile.TemporaryDirectory() as tmp:
        latest = _touch_checkpoint_dir(tmp, 16000)
        _touch_checkpoint_dir(tmp, 8000)
        resolved, auto_ckpt = resolve_auto_resume(None, tmp)
        assert resolved == tmp, "resume should resolve to output_dir itself (matches train.py's contract)"
        assert auto_ckpt == latest, f"expected the LATEST checkpoint {latest}, got {auto_ckpt}"
    print("[OK] resolve_auto_resume: an output_dir with existing checkpoints correctly "
          "auto-resumes from the latest one")


def test_two_independent_fresh_output_dirs_never_cross_contaminate():
    """Simulates two DIFFERENT ablation configs (e.g. Ablation A and Ablation B),
    each with its own output_dir -- one already has checkpoints (mid-run), the other
    is brand new. Resolving one must never be influenced by the other's state."""
    with tempfile.TemporaryDirectory() as tmp:
        dir_a = os.path.join(tmp, "ablationA-matched-control-50k")
        dir_b = os.path.join(tmp, "ablationB-lowlr-cosine-50k")
        os.makedirs(dir_a)
        # dir_b intentionally never created -- a genuinely fresh run

        _touch_checkpoint_dir(dir_a, 24000)

        resolved_a, ckpt_a = resolve_auto_resume(None, dir_a)
        resolved_b, ckpt_b = resolve_auto_resume(None, dir_b)

        assert resolved_a == dir_a and ckpt_a is not None, "A (mid-run) should auto-resume"
        assert resolved_b is None and ckpt_b is None, "B (fresh) must stay fresh, unaffected by A's state"
    print("[OK] two independent output_dirs resolve independently -- no cross-contamination")


if __name__ == "__main__":
    test_find_checkpoints_empty_and_nonexistent_dir()
    test_find_checkpoints_sorts_numerically_not_lexicographically()
    test_resolve_auto_resume_explicit_resume_always_wins()
    test_resolve_auto_resume_fresh_output_dir_is_none()
    test_resolve_auto_resume_detects_existing_checkpoint()
    test_two_independent_fresh_output_dirs_never_cross_contaminate()
    print("\nAll resume/warm-start semantics tests passed.")
