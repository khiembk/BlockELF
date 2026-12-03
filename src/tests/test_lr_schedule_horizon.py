"""Tests for the opt-in LR-schedule horizon fix: config.lr_schedule_respect_max_train_steps
and utils.train_utils.compute_effective_train_microsteps.

Background: train.py historically always built the LR schedule's horizon from
steps_per_epoch * epochs, completely ignoring config.max_train_steps (which only caps
the training LOOP -- see max_train_steps's own docstring in configs/config.py). This
has zero effect under lr_schedule="constant" (every existing config), but means an
opt-in lr_schedule="cosine" pilot run with max_train_steps set would decay over the
full epoch horizon instead of the intended short pilot horizon.

Covers:
  1. compute_effective_train_microsteps: default (flag off) is bit-exact with the
     historical full-epoch horizon regardless of max_train_steps; flag-on caps at
     max_train_steps (or the full horizon if max_train_steps is larger); flag-on with
     max_train_steps unset is a no-op (matches train._validate_lr_schedule_horizon's
     separate rejection of that combination at the config layer); flag-on rejects
     non-positive max_train_steps.
  2. create_learning_rate_fn's cosine-schedule validation: rejects warmup >= horizon,
     rejects min_lr > learning_rate; "constant" schedule is unaffected by either check.
  3. End-to-end: a cosine schedule built over a short opt-in horizon reaches warmup
     peak at the warmup boundary and (closely) its configured min_lr at the horizon's
     end, verified against the exact closed-form optax.cosine_decay_schedule value,
     not just "it looks low".
  4. train._validate_lr_schedule_horizon: False is always accepted; True requires
     max_train_steps to be set and positive.

Pure-CPU, no GPU/model/dataset. Run with:  cd src && python tests/test_lr_schedule_horizon.py
"""
import math
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np

from utils.train_utils import compute_effective_train_microsteps, create_learning_rate_fn


def test_default_off_bit_exact_with_legacy_full_epoch_horizon():
    for max_train_steps in (None, 1, 100, 10_000_000):
        horizon = compute_effective_train_microsteps(
            steps_per_epoch=405716, epochs=1, max_train_steps=max_train_steps,
            respect_max_train_steps=False,
        )
        assert horizon == 405716 * 1, (
            f"respect_max_train_steps=False must reproduce the full-epoch horizon "
            f"regardless of max_train_steps={max_train_steps}; got {horizon}"
        )
    print("[OK] respect_max_train_steps=False is bit-exact with the historical "
          "full-epoch horizon for any max_train_steps value")


def test_enabled_caps_at_max_train_steps():
    horizon = compute_effective_train_microsteps(
        steps_per_epoch=405716, epochs=1, max_train_steps=40000,
        respect_max_train_steps=True,
    )
    assert horizon == 40000
    print("[OK] respect_max_train_steps=True caps the horizon at max_train_steps "
          "when max_train_steps < full-epoch horizon")


def test_enabled_not_capped_when_max_train_steps_exceeds_full_horizon():
    horizon = compute_effective_train_microsteps(
        steps_per_epoch=100, epochs=2, max_train_steps=10_000,
        respect_max_train_steps=True,
    )
    assert horizon == 200, "min(full_epoch_horizon, max_train_steps) must still apply"
    print("[OK] respect_max_train_steps=True falls back to the full-epoch horizon "
          "when max_train_steps is larger than it")


def test_enabled_with_max_train_steps_none_is_a_noop():
    horizon = compute_effective_train_microsteps(
        steps_per_epoch=100, epochs=2, max_train_steps=None,
        respect_max_train_steps=True,
    )
    assert horizon == 200, (
        "with max_train_steps unset there is nothing to cap at -- must return the "
        "full-epoch horizon (train._validate_lr_schedule_horizon separately rejects "
        "this exact combination at the config layer, see test_validate_lr_schedule_horizon)"
    )
    print("[OK] respect_max_train_steps=True with max_train_steps=None is a no-op "
          "at the pure-function layer")


def test_enabled_rejects_non_positive_max_train_steps():
    for bad in (0, -1, -100):
        try:
            compute_effective_train_microsteps(
                steps_per_epoch=100, epochs=1, max_train_steps=bad,
                respect_max_train_steps=True,
            )
            assert False, f"expected ValueError for max_train_steps={bad}"
        except ValueError as e:
            assert "max_train_steps" in str(e)
    print("[OK] respect_max_train_steps=True rejects non-positive max_train_steps")


def test_cosine_schedule_rejects_warmup_consuming_entire_horizon():
    for bad_warmup in (100, 150):  # == or > num_train_steps=100
        try:
            create_learning_rate_fn(
                num_train_steps=100, num_warmup_steps=bad_warmup,
                learning_rate=5e-5, schedule="cosine", min_lr=5e-6,
            )
            assert False, f"expected ValueError for num_warmup_steps={bad_warmup}"
        except ValueError as e:
            assert "warmup" in str(e).lower()
    print("[OK] cosine schedule rejects num_warmup_steps >= num_train_steps")


def test_cosine_schedule_rejects_min_lr_above_learning_rate():
    try:
        create_learning_rate_fn(
            num_train_steps=100, num_warmup_steps=10,
            learning_rate=5e-5, schedule="cosine", min_lr=1e-4,
        )
        assert False, "expected ValueError for min_lr > learning_rate"
    except ValueError as e:
        assert "min_lr" in str(e)
    print("[OK] cosine schedule rejects min_lr > learning_rate")


def test_constant_schedule_unaffected_by_cosine_only_validation():
    # Same (otherwise-invalid-for-cosine) warmup/min_lr combination must NOT raise
    # under schedule="constant" -- these new guards are cosine-only, by design, so no
    # existing constant-schedule config can be newly broken by them.
    fn = create_learning_rate_fn(
        num_train_steps=100, num_warmup_steps=150,  # warmup > horizon -- fine for constant
        learning_rate=5e-5, schedule="constant", min_lr=1e-4,  # min_lr > lr -- fine for constant
    )
    assert float(fn(0)) == 0.0
    assert np.isclose(float(fn(200)), 5e-5)
    print("[OK] schedule='constant' is unaffected by the new cosine-only validation")


def test_cosine_schedule_warmup_and_endpoint_values_end_to_end():
    num_train_steps = compute_effective_train_microsteps(
        steps_per_epoch=405716, epochs=1, max_train_steps=100,
        respect_max_train_steps=True,
    )
    assert num_train_steps == 100
    num_warmup_steps = 10
    learning_rate, min_lr = 5e-5, 5e-6
    fn = create_learning_rate_fn(
        num_train_steps=num_train_steps, num_warmup_steps=num_warmup_steps,
        learning_rate=learning_rate, schedule="cosine", min_lr=min_lr,
    )

    assert float(fn(0)) == 0.0, "step 0 must start warmup at exactly 0.0"
    assert np.isclose(float(fn(num_warmup_steps)), learning_rate), (
        "schedule must reach exactly the peak learning_rate at the warmup boundary"
    )

    # Exact closed-form optax.cosine_decay_schedule value (not "looks low") at the
    # final step actually reached by num_train_steps optimizer updates (updates use
    # counts 0..num_train_steps-1, so the last real update reads count=num_train_steps-1).
    decay_steps = num_train_steps - num_warmup_steps
    alpha = min_lr / learning_rate
    last_count = num_train_steps - 1 - num_warmup_steps  # offset into the decay schedule
    cosine_value = 0.5 * (1 + math.cos(math.pi * last_count / decay_steps))
    expected_last = learning_rate * ((1 - alpha) * cosine_value + alpha)
    assert np.isclose(float(fn(num_train_steps - 1)), expected_last, rtol=1e-5)

    # At count == num_train_steps exactly (one past the last real update), the
    # schedule reaches the configured min_lr exactly, per optax.cosine_decay_schedule's
    # own closed form (cosine_value(decay_steps) == 0).
    assert np.isclose(float(fn(num_train_steps)), min_lr, rtol=1e-6)
    print(f"[OK] cosine schedule over a {num_train_steps}-microstep opt-in horizon: "
          f"fn(0)=0.0, fn(warmup)={learning_rate}, "
          f"fn(last real update)={float(fn(num_train_steps - 1)):.3e} "
          f"(expected {expected_last:.3e}), fn(horizon)={float(fn(num_train_steps)):.3e}")


def test_validate_lr_schedule_horizon():
    import train

    class _Cfg:
        lr_schedule_respect_max_train_steps = False
        max_train_steps = None

    train._validate_lr_schedule_horizon(_Cfg())  # False always accepted, no raise

    class _CfgEnabledNoMaxSteps:
        lr_schedule_respect_max_train_steps = True
        max_train_steps = None

    try:
        train._validate_lr_schedule_horizon(_CfgEnabledNoMaxSteps())
        assert False, "expected ValueError: enabled flag requires max_train_steps"
    except ValueError as e:
        assert "max_train_steps" in str(e)

    class _CfgEnabledBadMaxSteps:
        lr_schedule_respect_max_train_steps = True
        max_train_steps = 0

    try:
        train._validate_lr_schedule_horizon(_CfgEnabledBadMaxSteps())
        assert False, "expected ValueError: max_train_steps must be > 0"
    except ValueError as e:
        assert "max_train_steps" in str(e)

    class _CfgEnabledOk:
        lr_schedule_respect_max_train_steps = True
        max_train_steps = 40000

    train._validate_lr_schedule_horizon(_CfgEnabledOk())  # no raise
    print("[OK] train._validate_lr_schedule_horizon accepts/rejects the expected combinations")


if __name__ == "__main__":
    test_default_off_bit_exact_with_legacy_full_epoch_horizon()
    test_enabled_caps_at_max_train_steps()
    test_enabled_not_capped_when_max_train_steps_exceeds_full_horizon()
    test_enabled_with_max_train_steps_none_is_a_noop()
    test_enabled_rejects_non_positive_max_train_steps()
    test_cosine_schedule_rejects_warmup_consuming_entire_horizon()
    test_cosine_schedule_rejects_min_lr_above_learning_rate()
    test_constant_schedule_unaffected_by_cosine_only_validation()
    test_cosine_schedule_warmup_and_endpoint_values_end_to_end()
    test_validate_lr_schedule_horizon()
    print("\nAll LR schedule horizon tests passed.")
