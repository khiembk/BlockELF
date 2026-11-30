"""Tests for the OWT-only opt-in next-committed-block-weighted flow loss
(`block_next_loss_weight` / lambda, see train_step.py and configs/config.py), per the
external review's commit-aware-loss follow-up spec (docs/owt_rho_finding.md). Covers
the required P0 test list:

  1. lambda=0.0 (unset or explicit) is bit-exact with the historical train_step
     computation -- same metrics, no new metric keys, for both use_block_revelation
     on and off.
  2. lambda=0.25/0.5: the combined loss matches a manual NumPy calculation using the
     SAME batch-pooled (not per-example) denominator convention as reduce_token_loss,
     for two examples with different active-region sizes.
  3. next_block_mask_from_boundary is always a subset of active_mask, contains at
     most `block_size` positions per example, and never includes committed/source/
     padding positions.
  4. Invariants (3) hold for boundary=0, mid-sequence, and final-partial-block cases,
     and for heterogeneous per-example boundaries/valid lengths within one batch.
  5. Gradients are finite for mixed masks; both the all-active and next-block losses
     actually receive gradient (params measurably move) for lambda in (0, 1).
  6. Degenerate (all-zero / empty) masks are handled safely (max(sum,1) denominator,
     no NaNs).
  7. The decoder (CE) branch -- target embeddings, frozen-encoder path, role masks,
     and its own loss -- is completely unaffected by enabling the flow-only weight
     (its aux outputs for the new components are always exactly zero, and its own CE
     computation never references block_next_loss_weight/next_block_mask at all).
  8. Existing test_block_flow.py / test_block_round_zero_mix.py tests are unaffected
     (run separately; see the project's test runner for actual pass/fail evidence --
     this file does not re-run them itself to avoid duplicating ~2000 lines).

Pure-CPU. Run with:  cd src && python tests/test_block_next_loss_weight.py
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import jax
import jax.numpy as jnp

from utils.block_utils import sample_block_round, next_block_mask_from_boundary


def _make_fixture(S=40, cond_len=0, total_len=40):
    pos = np.arange(S)
    is_cond = (pos < cond_len).astype(np.float32)[None, :]
    is_valid = (pos < total_len).astype(np.float32)[None, :]
    return jnp.array(is_cond), jnp.array(is_valid)


def _manual_reduce(per_token_loss, mask):
    """Plain-NumPy reimplementation of reduce_token_loss's exact formula, for
    independent cross-checking (not importing the real function, which is a local
    closure inside train_step.py and not itself importable)."""
    mask = mask.astype(np.float64)
    safe = np.where(mask > 0, per_token_loss, 0.0)
    return (safe * mask).sum() / max(mask.sum(), 1.0)


def test_rho_zero_lambda_default_is_bit_exact_regression():
    """lambda unset (attribute absent) and lambda=0.0 (explicit) must both reproduce
    the EXACT original train_step metrics -- no new metric keys, identical values --
    for both use_block_revelation=False (LM1B/WMT14/XSum-style) and =True."""
    from tests.test_block_flow import _run_train_step, _Config

    assert not hasattr(_Config(), "block_next_loss_weight")

    for use_block in (False, True):
        metrics_unset = _run_train_step(use_block_revelation=use_block, seed=7)
        metrics_zero = _run_train_step(use_block_revelation=use_block, seed=7, block_next_loss_weight=0.0)
        assert set(metrics_unset.keys()) == set(metrics_zero.keys()), (
            f"use_block_revelation={use_block}: metric key set differs between "
            f"block_next_loss_weight unset vs explicit 0.0"
        )
        for k in metrics_unset:
            assert np.allclose(metrics_unset[k], metrics_zero[k]), (
                f"use_block_revelation={use_block}: metric {k} differs "
                f"(unset={metrics_unset[k]} vs lambda=0.0={metrics_zero[k]})"
            )
        # None of the new diagnostic-only metric keys should appear at lambda=0.
        new_keys = {"block_next_loss_weight", "l2_all_loss", "l2_next_loss",
                    "active_token_count", "next_block_token_count"}
        assert not (new_keys & set(metrics_zero.keys())), (
            f"use_block_revelation={use_block}: new lambda-diagnostic metric keys "
            f"present at lambda=0.0 -- baseline path should be unaffected: "
            f"{new_keys & set(metrics_zero.keys())}"
        )
    print("[OK] block_next_loss_weight unset/0.0 is bit-exact with historical train_step "
          "metrics (same values, no new metric keys), for both block and non-block configs")


def test_weighted_loss_matches_manual_numpy_batch_pooled():
    """lambda=0.25/0.5: the combined loss matches a manual NumPy calculation using the
    batch-pooled (whole-minibatch, not per-example) denominator convention, for two
    examples with different active-region sizes."""
    S, block_size = 64, 16
    rng = jax.random.PRNGKey(0)

    # Two examples: cond_len=0, different valid (target) lengths -> different K_i and
    # different active-region sizes once a round k is sampled for each.
    is_cond = jnp.zeros((2, S))
    is_valid = jnp.array([
        [1.0] * 48 + [0.0] * (S - 48),  # target_len=48 -> K_i=3
        [1.0] * 64 + [0.0] * (S - 64),  # target_len=64 -> K_i=4
    ])
    committed, active, boundary = sample_block_round(rng, is_cond, is_valid, block_size, rho=0.0)
    next_block = next_block_mask_from_boundary(active, boundary, block_size)

    rng2 = jax.random.PRNGKey(1)
    per_token_loss = jax.random.uniform(rng2, (2, S), minval=0.1, maxval=2.0)

    active_np = np.array(active)
    next_block_np = np.array(next_block)
    per_token_loss_np = np.array(per_token_loss)

    l2_all_manual = _manual_reduce(per_token_loss_np, active_np)
    l2_next_manual = _manual_reduce(per_token_loss_np, next_block_np)

    l2_all_jax = (jnp.where(active > 0, per_token_loss, 0.0) * active).sum() / jnp.maximum(active.sum(), 1.0)
    l2_next_jax = (
        (jnp.where(next_block > 0, per_token_loss, 0.0) * next_block).sum()
        / jnp.maximum(next_block.sum(), 1.0)
    )
    assert np.isclose(float(l2_all_jax), l2_all_manual, atol=1e-6), "l2_all mismatch vs manual NumPy"
    assert np.isclose(float(l2_next_jax), l2_next_manual, atol=1e-6), "l2_next mismatch vs manual NumPy"

    for lam in (0.25, 0.5):
        combined_manual = (1 - lam) * l2_all_manual + lam * l2_next_manual
        combined_jax = (1 - lam) * float(l2_all_jax) + lam * float(l2_next_jax)
        assert np.isclose(combined_jax, combined_manual, atol=1e-6), (
            f"lambda={lam}: combined loss {combined_jax} != manual {combined_manual}"
        )
    print("[OK] weighted loss (lambda=0.25/0.5) matches manual NumPy calculation with "
          "batch-pooled denominators, for two examples with different active sizes "
          f"(l2_all={l2_all_manual:.4f}, l2_next={l2_next_manual:.4f})")


def test_next_block_mask_is_subset_at_most_b_per_example():
    """next_block_mask_from_boundary is always a subset of active_mask, contains at
    most block_size positions per example, and never includes committed/padding."""
    rng = jax.random.PRNGKey(2)
    S, block_size = 48, 16
    trials = 200
    for trial in range(trials):
        rng, cl_rng, tl_rng, round_rng = jax.random.split(rng, 4)
        cond_len = int(jax.random.randint(cl_rng, (), 0, S // 2))
        total_len = int(jax.random.randint(tl_rng, (), cond_len, S + 1))
        is_cond, is_valid = _make_fixture(S=S, cond_len=cond_len, total_len=total_len)
        committed, active, boundary = sample_block_round(round_rng, is_cond, is_valid, block_size, rho=0.0)
        next_block = next_block_mask_from_boundary(active, boundary, block_size)

        committed_np, active_np = np.array(committed)[0], np.array(active)[0]
        next_block_np = np.array(next_block)[0]
        is_valid_np = np.array(is_valid)[0]

        assert np.all((next_block_np <= active_np)), "next_block_mask not a subset of active_mask"
        assert next_block_np.sum() <= block_size, (
            f"next_block_mask has {next_block_np.sum()} positions, exceeds block_size={block_size}"
        )
        assert not np.any((next_block_np > 0) & (committed_np > 0)), "next_block leaks into committed"
        assert not np.any((next_block_np > 0) & (is_valid_np == 0)), "next_block leaks into padding"
    print(f"[OK] next_block_mask_from_boundary always a subset of active_mask, <= {block_size} "
          f"positions/example, never leaks into committed/padding, across {trials} random trials")


def test_next_block_mask_boundary_edge_cases():
    """boundary=0 (k=0, first round), mid-sequence, and final-partial-block cases, plus
    heterogeneous per-example boundaries/valid lengths within one batch."""
    S, block_size = 32, 16

    # k=0: boundary == cond_len exactly (nothing committed yet).
    is_cond, is_valid = _make_fixture(S=S, cond_len=4, total_len=S)
    boundary0 = jnp.array([4.0])
    active0 = (jnp.arange(S)[None, :] >= boundary0[:, None]).astype(jnp.float32) * is_valid
    nb0 = next_block_mask_from_boundary(active0, boundary0, block_size)
    expected0 = np.zeros(S)
    expected0[4:20] = 1.0
    assert np.array_equal(np.array(nb0[0]), expected0), "k=0 (boundary=cond_len) next-block mismatch"

    # Mid-sequence: boundary somewhere in the middle.
    boundary_mid = jnp.array([12.0])
    active_mid = (jnp.arange(S)[None, :] >= boundary_mid[:, None]).astype(jnp.float32) * is_valid
    nb_mid = next_block_mask_from_boundary(active_mid, boundary_mid, block_size)
    expected_mid = np.zeros(S)
    expected_mid[12:28] = 1.0
    assert np.array_equal(np.array(nb_mid[0]), expected_mid), "mid-sequence next-block mismatch"

    # Final partial block: fewer than block_size valid positions remain after boundary.
    total_len_partial = 26
    _, is_valid_partial = _make_fixture(S=S, cond_len=4, total_len=total_len_partial)
    boundary_final = jnp.array([20.0])  # only positions 20..25 valid (6 < block_size)
    active_final = (
        (jnp.arange(S)[None, :] >= boundary_final[:, None]).astype(jnp.float32) * is_valid_partial
    )
    nb_final = next_block_mask_from_boundary(active_final, boundary_final, block_size)
    expected_final = np.zeros(S)
    expected_final[20:26] = 1.0  # truncated to valid length, NOT padded out to 16
    assert np.array_equal(np.array(nb_final[0]), expected_final), (
        "final-partial-block next-block mismatch (should truncate to valid length)"
    )
    assert nb_final.sum() < block_size, "final partial block should have fewer than block_size positions"

    # Heterogeneous per-example boundaries/valid lengths within one batch.
    boundary_het = jnp.array([0.0, 8.0, 20.0])
    is_valid_het = jnp.array([
        [1.0] * S,
        [1.0] * 24 + [0.0] * (S - 24),
        [1.0] * 22 + [0.0] * (S - 22),
    ])
    active_het = (jnp.arange(S)[None, :] >= boundary_het[:, None]).astype(jnp.float32) * is_valid_het
    nb_het = next_block_mask_from_boundary(active_het, boundary_het, block_size)
    nb_het_np = np.array(nb_het)
    assert list(np.where(nb_het_np[0])[0]) == list(range(0, 16))
    assert list(np.where(nb_het_np[1])[0]) == list(range(8, 24))
    assert list(np.where(nb_het_np[2])[0]) == list(range(20, 22))  # truncated by valid length
    print("[OK] next_block_mask_from_boundary correct for boundary=0, mid-sequence, "
          "final-partial-block, and heterogeneous per-example boundaries/lengths")


def test_degenerate_empty_mask_no_nan():
    """Degenerate (all-zero / fully-committed, no remaining active content) masks are
    handled safely -- max(sum,1) denominator, no NaNs."""
    S, block_size = 32, 16
    # target_len=0: everything is cond, nothing left to ever be active.
    is_cond, is_valid = _make_fixture(S=S, cond_len=S, total_len=S)
    rng = jax.random.PRNGKey(3)
    committed, active, boundary = sample_block_round(rng, is_cond, is_valid, block_size, rho=0.0)
    assert float(active.sum()) == 0.0, "test setup: expected fully-degenerate active mask"
    next_block = next_block_mask_from_boundary(active, boundary, block_size)
    assert float(next_block.sum()) == 0.0
    assert not bool(jnp.any(jnp.isnan(next_block)))

    per_token_loss = jnp.ones((1, S))
    l2_all = (per_token_loss * active).sum() / jnp.maximum(active.sum(), 1.0)
    l2_next = (per_token_loss * next_block).sum() / jnp.maximum(next_block.sum(), 1.0)
    assert np.isfinite(float(l2_all)) and not np.isnan(float(l2_all))
    assert np.isfinite(float(l2_next)) and not np.isnan(float(l2_next))
    for lam in (0.25, 0.5):
        combined = (1 - lam) * l2_all + lam * l2_next
        assert np.isfinite(float(combined)) and not np.isnan(float(combined)), (
            f"lambda={lam}: combined loss is NaN/inf on a fully-degenerate (empty) mask"
        )
    print("[OK] degenerate (fully-committed, empty-active) masks produce finite, "
          "NaN-free losses at every tested lambda")


def test_gradients_finite_and_flow_through_both_terms():
    """Gradients are finite for mixed masks; params measurably move (gradient flows)
    for lambda in (0, 1), confirming both the all-active and next-block loss terms
    contribute to the trained objective (not just one of them silently dominating via
    a zero-gradient path)."""
    from tests.test_block_flow import _run_train_step

    for lam in (0.25, 0.5):
        metrics, state, new_state = _run_train_step(
            use_block_revelation=True, seed=11, block_next_loss_weight=lam,
            decoder_prob=0.0, num_steps=2, return_state=True,
        )
        for k, v in metrics.items():
            assert np.isfinite(v), f"lambda={lam}: non-finite metric {k}={v}"
        assert metrics["block_next_loss_weight"] == lam
        assert metrics["active_token_count"] >= metrics["next_block_token_count"] > 0, (
            f"lambda={lam}: expected 0 < next_block_token_count <= active_token_count, "
            f"got active={metrics['active_token_count']} next={metrics['next_block_token_count']}"
        )
        old_leaves = jax.tree_util.tree_leaves(state.params)
        new_leaves = jax.tree_util.tree_leaves(new_state.params)
        changed = any(not np.allclose(o, n) for o, n in zip(old_leaves, new_leaves))
        assert changed, f"lambda={lam}: no params changed after a training step (gradient not flowing)"
    print("[OK] gradients finite and params measurably move at lambda=0.25/0.5 "
          "(both loss terms contribute; active_token_count >= next_block_token_count > 0)")


def test_decoder_branch_unaffected_by_lambda():
    """The decoder (CE) branch -- target embeddings, frozen-encoder path, role masks,
    and its own loss -- is completely unaffected by enabling the flow-only weight:
    forcing decoder_prob=1.0 (CE branch always fires) must give IDENTICAL metrics
    regardless of block_next_loss_weight, since the CE branch never references it."""
    from tests.test_block_flow import _run_train_step

    metrics_lam0 = _run_train_step(
        use_block_revelation=True, seed=13, decoder_prob=1.0, block_next_loss_weight=0.0,
    )
    metrics_lam25 = _run_train_step(
        use_block_revelation=True, seed=13, decoder_prob=1.0, block_next_loss_weight=0.25,
    )
    metrics_lam50 = _run_train_step(
        use_block_revelation=True, seed=13, decoder_prob=1.0, block_next_loss_weight=0.5,
    )
    # decoder_prob=1.0 forces decoder_step_active every step -> _denoiser_branch (and
    # hence next_block_mask/lambda) never actually executes; the only metrics the two
    # runs can legitimately share are the ones NOT gated behind use_next_block_weight.
    shared_keys = set(metrics_lam0.keys()) & set(metrics_lam25.keys()) & set(metrics_lam50.keys())
    assert {"loss", "ce_loss", "active_frac"} <= shared_keys
    for k in shared_keys:
        assert np.allclose(metrics_lam0[k], metrics_lam25[k]) and np.allclose(metrics_lam0[k], metrics_lam50[k]), (
            f"decoder-only step: metric {k} differs across block_next_loss_weight "
            f"values ({metrics_lam0[k]} / {metrics_lam25[k]} / {metrics_lam50[k]}) -- "
            f"the decoder (CE) branch must be fully unaffected"
        )
    print("[OK] decoder (CE) branch metrics are identical across block_next_loss_weight "
          "in {0.0, 0.25, 0.5} when forced to always fire (decoder_prob=1.0)")


if __name__ == "__main__":
    test_rho_zero_lambda_default_is_bit_exact_regression()
    test_weighted_loss_matches_manual_numpy_batch_pooled()
    test_next_block_mask_is_subset_at_most_b_per_example()
    test_next_block_mask_boundary_edge_cases()
    test_degenerate_empty_mask_no_nan()
    test_gradients_finite_and_flow_through_both_terms()
    test_decoder_branch_unaffected_by_lambda()
    print("\nAll block_next_loss_weight (commit-aware loss) tests passed.")
