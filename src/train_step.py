"""Per-device pmap'd training step for the ELF diffusion language model."""

from typing import Dict, Tuple

import jax
import jax.numpy as jnp

from utils.train_utils import TrainState
from utils.encoder_utils import encode_text
from utils.sampling_utils import (
    sample_cfg_scale, add_noise, sample_timesteps,
    net_out_to_v_x, restore_cond, broadcast_t,
)
from utils.block_utils import (
    sample_block_round, compute_staggered_timesteps, build_committed_context,
    next_block_mask_from_boundary, compute_active_block_id,
)


Array = jnp.ndarray


def train_step(
    state: TrainState,
    encoder_params: Dict,
    encoder_apply_fn,
    batch: Dict[str, Array],
    config,
) -> Tuple[TrainState, Dict[str, float]]:
    """Perform a single training step."""
    t_eps = config.t_eps
    self_cond_prob = config.self_cond_prob
    latent_mean, latent_std = config.latent_mean, config.latent_std

    decoder_prob = config.decoder_prob
    decoder_noise_scale = config.decoder_noise_scale

    new_dropout_rng, current_step_rng = jax.random.split(state.dropout_rng, 2)
    current_step_rng = jax.random.fold_in(current_step_rng, jax.lax.axis_index(axis_name="batch"))
    (
        t_rng, noise_rng, self_cond_mask_rng, self_cond_cfg_rng,
        model_dropout_rng, decoder_step_rng, decoder_rng,
        decoder_lambda_rng, decoder_noise_rng, block_rng,
    ) = jax.random.split(current_step_rng, 10)

    batch_size, seq_length = batch["input_ids"].shape

    cond_seq_mask = batch["cond_seq_mask"][:, :, None]
    attention_mask = batch["attention_mask"]
    if config.pad_token == "pad":
        loss_mask = attention_mask
    else:
        loss_mask = jnp.ones_like(attention_mask)
    loss_mask = loss_mask * (1 - batch["cond_seq_mask"])

    # encoder_attention_mask: cond sees cond, x sees all (legacy default, used whenever
    # block revelation is off or staggered-noise is on — see below).
    encoder_attention_mask = batch["encoder_attention_mask"]

    # Block-to-block (fixed-commitment) revelation: teacher-force a committed target
    # prefix {1,...,k*b} this round and restrict noise/loss to the remaining ("active")
    # target positions. `clean_mask` generalizes `cond_seq_mask` (source-only) to also
    # cover the committed target prefix; everywhere else keeps using `cond_seq_mask`
    # unchanged (e.g. CFG label-drop below only ever drops the source sentence).
    #
    # Fix A: the committed/active split must be sampled BEFORE the frozen T5 encoder
    # runs, and the encoder's own self-attention mask must respect it (clean queries
    # see only clean keys; active queries see everything valid) -- otherwise the
    # "committed" embeddings `encode_text` produces are contextualized with bidirectional
    # access to the as-yet-unrevealed active target region, which inference's
    # `build_committed_context` (re-encoding only actually-generated tokens each round)
    # can never replicate. Reuses `build_committed_context` so train/infer construct the
    # committed context identically.
    clean_mask = cond_seq_mask
    t_pos = None
    role_clean_mask = None
    role_active_block_id = None
    block_attention_mode = getattr(config, "block_attention_mode", "legacy")
    encoder_input_ids = batch["input_ids"]
    prefix_corrupt_prob = float(getattr(config, "prefix_corrupt_prob", 0.0))
    prefix_corruption_applied = False
    if config.use_block_revelation:
        if config.use_staggered_noise:
            # Faithful SetDLM-style schedule (see block_utils.compute_staggered_timesteps):
            # every target position gets its own continuous, smoothly-varying effective
            # timestep in one pass — no discrete per-round committed/active split, no
            # sample_block_round call, at all. clean_mask/loss_mask therefore stay at
            # their pre-block-revelation defaults (source-only clean, all valid target
            # positions supervised); add_noise's existing cond_seq_mask override still
            # forces source positions clean regardless of what the schedule says there.
            # No committed/active split exists in this path, so neither Fix A's leak nor
            # Fix C's role-masking applies here (nothing "committed" vs. "active" to
            # distinguish) -- encoder_attention_mask stays the legacy default above,
            # role_clean_mask stays None (unrestricted bidirectional attention, as
            # every pre-Fix-C staggered-noise checkpoint already trained with).
            pass
        else:
            # OWT-only opt-in committed-prefix corruption (config.prefix_corrupt_prob,
            # see configs/config.py): derived via fold_in off `current_step_rng` with a
            # tag disjoint from the 10-way split above, NOT by splitting `block_rng` --
            # so `block_rng` passed to sample_block_round below (and hence the sampled
            # round k itself) is COMPLETELY independent of prefix_corrupt_prob, not just
            # byte-identical at 0.0. This keeps the round-sampling/frac_k0/etc.
            # diagnostics directly comparable across prefix_corrupt_prob settings.
            if prefix_corrupt_prob > 0.0:
                corrupt_rng = jax.random.fold_in(current_step_rng, 0x50AC)
                corrupt_mask_rng, corrupt_tok_rng = jax.random.split(corrupt_rng)

            committed_mask_2d, active_mask_2d, boundary = sample_block_round(
                block_rng, batch["cond_seq_mask"], batch["attention_mask"], config.block_size,
                rho=getattr(config, "block_round_zero_mix", 0.0),
            )
            clean_mask = jnp.maximum(cond_seq_mask, committed_mask_2d[:, :, None])
            loss_mask = active_mask_2d
            encoder_attention_mask, _, _ = build_committed_context(
                is_source=batch["cond_seq_mask"] > 0,
                is_committed_target=committed_mask_2d > 0,
                is_valid=attention_mask > 0,
            )
            # Fix C: the ELF denoiser's own self-attention must respect the same
            # clean/active role split as the T5 encoder above -- clean (source +
            # committed) queries should not have their representation influenced by
            # this step's randomly-sampled active-region noise, which inference's
            # fresh re-encoding of only-ever-committed context can never replicate.
            #
            # OWT-only opt-in ablation (config.block_train_legacy_attention, see
            # configs/config.py): when True, skip Fix C's role-aware restriction here
            # entirely (role_clean_mask stays None), matching the exact fully-unmasked
            # self-attention semantics the OWT INFERENCE path already defaults to
            # (role_aware_uncond_attention=false) -- i.e. train legacy -> infer legacy,
            # instead of the existing train role-aware -> infer legacy mismatch. This
            # single assignment is sufficient: denoiser_attention_mask (below) and every
            # state.apply_fn call in this file all read role_clean_mask from this one
            # variable, so the fully-unmasked behavior propagates identically to the
            # self-conditioning pre-pass, the main denoiser pass, and the self-cond-CFG
            # auxiliary passes. Does NOT touch encoder_attention_mask/
            # build_committed_context above (the frozen T5 encoder's own, separate,
            # Fix A committed-context mask) or the decoder (CE) branch (which never
            # reads role_clean_mask at all). Default False preserves the exact existing
            # role-aware training behavior, bit-for-bit.
            legacy_train_attention = bool(getattr(config, "block_train_legacy_attention", False))
            role_clean_mask = None if legacy_train_attention else clean_mask[:, :, 0]

            # OWT-only opt-in true block-causal attention ablation
            # (config.block_attention_mode, see configs/config.py and
            # docs/block_causal_attention_audit.md). Independent of
            # legacy_train_attention above (validated mutually exclusive in
            # train.py's _validate_block_attention_mode): when active, restricts
            # ACTIVE queries to active keys in their own or an earlier commit-round
            # block (on top of Fix C's existing clean/active split, which this
            # requires -- role_clean_mask must be non-None). "legacy" (default,
            # every existing config) leaves role_active_block_id at None, which
            # makes modules.model.ELF.__call__'s build_role_attention_mask call
            # reproduce the exact original Fix C formula, bit-for-bit.
            block_attention_mode = getattr(config, "block_attention_mode", "legacy")
            role_active_block_id = None
            if role_clean_mask is not None and block_attention_mode != "legacy":
                role_active_block_id = compute_active_block_id(
                    active_mask_2d, boundary, config.block_size,
                )

            if prefix_corrupt_prob > 0.0:
                # Token-ID swap BEFORE the frozen T5 encoder runs (distinct from
                # post-encoding embedding noise) -- committed TARGET positions only
                # (never source/cond, never active). Flows through encode_text -> x0
                # -> denoiser_z (committed positions are noise-free per add_noise's
                # clean_mask override, so denoiser_z==x0 there) -> self-conditioning's
                # restore_cond (reads x0, which already carries the corruption, so it
                # is never silently overwritten with the clean value). decoder_targets
                # (CE loss) and all active-position FM targets below still read the
                # ORIGINAL batch["input_ids"], never this corrupted copy.
                committed_target_mask = committed_mask_2d * (1.0 - batch["cond_seq_mask"])
                do_corrupt = jax.random.bernoulli(
                    corrupt_mask_rng, prefix_corrupt_prob, committed_target_mask.shape,
                )
                corrupt_here = (committed_target_mask > 0) & do_corrupt
                random_tokens = jax.random.randint(
                    corrupt_tok_rng, batch["input_ids"].shape, 0, config.vocab_size,
                    dtype=batch["input_ids"].dtype,
                )
                encoder_input_ids = jnp.where(corrupt_here, random_tokens, batch["input_ids"])
                prefix_corruption_applied = True

    # OWT-only opt-in next-committed-block-weighted flow loss (config.block_next_loss_
    # weight, see configs/config.py and docs/owt_rho_finding.md's commit-aware-loss
    # follow-up). `config` is baked in via functools.partial before this function is
    # pmap'd (see train.py's p_train_step) and is therefore a plain Python object at
    # trace time -- `lam`/`use_next_block_weight` are ordinary Python values, not JAX
    # tracers, so this whole block is skipped entirely at TRACE time (not merely
    # masked out at run time) whenever lambda == 0.0, the default for every existing
    # config. No new RNG draws occur anywhere in this file as a result of this option.
    lam = float(getattr(config, "block_next_loss_weight", 0.0))
    use_next_block_weight = (
        lam > 0.0 and config.use_block_revelation and not config.use_staggered_noise
    )
    if use_next_block_weight:
        next_block_mask = next_block_mask_from_boundary(active_mask_2d, boundary, config.block_size)

    # Only pass a real (padding-excluding) attention_mask to the ELF denoiser's own
    # self-attention when role_clean_mask is also active -- the model combines the two
    # into one role+validity mask (see modules/model.py). Without this, "active query
    # attends to everything" would include PADDING keys as if they were valid content
    # (a real gap found in the original version of this fix, missed because its own
    # regression test used an all-valid, no-padding batch). Every other path
    # (non-block, staggered-noise) keeps attention_mask=None, i.e. fully unmasked
    # self-attention, matching every checkpoint already trained that way.
    denoiser_attention_mask = attention_mask if role_clean_mask is not None else None

    # Label drop before encoding: prevent target tokens from attending to
    # condition tokens so x0 is truly unconditional for dropped samples.
    if config.label_drop_prob > 0:
        drop = batch["label_drop_mask"][:, None, None]  # (B, 1, 1)
        cond_mask = batch["cond_seq_mask"]  # (B, S)
        # block_mask is 1 only at (non-cond row, cond col) — leaves cond↔cond unchanged
        block_mask = (1 - cond_mask)[:, :, None] * cond_mask[:, None, :]
        encoder_attention_mask = encoder_attention_mask * (1 - drop * block_mask)

    x0 = encode_text(
        input_ids=encoder_input_ids,
        attention_mask=encoder_attention_mask,
        encoder_apply_fn=encoder_apply_fn,
        encoder_params=encoder_params,
        latent_mean=latent_mean,
        latent_std=latent_std,
    )
    if prefix_corruption_applied:
        # Decoder (CE) branch must stay a clean, uncorrupted baseline -- matching the
        # established "leave decoder branch untouched" isolation already used for
        # block_next_loss_weight, and the corruption feature's own requirement to
        # preserve decoder ground truth. Re-encode the ORIGINAL (uncorrupted) token
        # ids specifically for decoder_z below; also reused (see
        # `preserve_active_targets` below) as the clean flow-matching TARGET encoding
        # when that fix is enabled.
        x0_decoder = encode_text(
            input_ids=batch["input_ids"],
            attention_mask=encoder_attention_mask,
            encoder_apply_fn=encoder_apply_fn,
            encoder_params=encoder_params,
            latent_mean=latent_mean,
            latent_std=latent_std,
        )
    else:
        x0_decoder = x0

    # OWT-only opt-in FIX for the target-isolation confound in prefix_corrupt_prob
    # (config.prefix_corrupt_preserve_active_targets, see configs/config.py and
    # docs/diagnosis.md section B / docs/prefix_corruption_isolation_results.md):
    # without this fix, `x0` above (built from the corrupted encoder_input_ids) is
    # used for BOTH (a) the denoiser's conditioning input AND (b) the flow-matching
    # TARGET -- but because active queries attend to committed keys in the frozen T5
    # encoder, corrupting committed-target token ids ALSO changes `x0` at ACTIVE
    # positions, contaminating the very target the active region is trained to
    # reconstruct, not just the context it's allowed to condition on. This fix
    # separates them:
    #   x0_target: what v_target is computed from -- ALWAYS the fully clean
    #     `x0_decoder` re-encoding when this fix is on, so active-position FM
    #     supervision is never touched by corruption, even indirectly.
    #   x0_condition: what the denoiser's actual conditioning input (and all
    #     self-conditioning/guidance x_tokens=) reflects -- clean everywhere EXCEPT
    #     committed-TARGET positions, which keep the corrupted encoding (restored
    #     into denoiser_z below AFTER noising, since add_noise would otherwise force
    #     committed positions to x0_target's -- clean -- value there).
    # Default (preserve_active_targets=False): x0_target == x0_condition == x0,
    # bit-exact with the ORIGINAL (confounded) prefix_corrupt_prob behavior -- this
    # is a NEW, separate opt-in, never a silent change to the existing behavior.
    preserve_active_targets = (
        prefix_corruption_applied
        and bool(getattr(config, "prefix_corrupt_preserve_active_targets", False))
    )
    if preserve_active_targets:
        committed_target_mask_3d = (committed_target_mask[:, :, None] > 0)
        x0_target = x0_decoder
        x0_condition = jnp.where(committed_target_mask_3d, x0, x0_decoder)
    else:
        x0_target = x0
        x0_condition = x0

    t = sample_timesteps(
        t_rng, batch_size,
        P_mean=config.denoiser_p_mean, P_std=config.denoiser_p_std,
        time_schedule=config.time_schedule,
    )

    noise = jax.random.normal(noise_rng, x0_target.shape, dtype=x0_target.dtype)

    if config.use_block_revelation and config.use_staggered_noise:
        target_capacity = config.max_length - (config.max_input_length or 0)
        t_pos = compute_staggered_timesteps(
            t, batch["cond_seq_mask"], batch["attention_mask"], config.block_size, target_capacity,
        )

    # t_phys is the *physical* per-position noise level actually applied (scalar `t`
    # when staggering is off, so this is a no-op in that case); `t` itself is kept
    # unchanged throughout as the model's global prefix-token conditioning signal.
    t_phys = t_pos if t_pos is not None else t

    denoiser_z = add_noise(x0_target, noise, t_phys, config, cond_seq_mask=clean_mask)
    if preserve_active_targets:
        # Restore the CORRUPTED committed-context conditioning into the denoiser's
        # actual input, AFTER noising -- add_noise's clean_mask override would
        # otherwise force committed positions to x0_target's (clean) value here,
        # silently undoing the whole point of corruption. Active positions are
        # untouched (committed_target_mask is 0 there), so their noise/target stay
        # exactly the clean-x0_target-derived values computed above.
        denoiser_z = jnp.where(committed_target_mask_3d, x0_condition, denoiser_z)

    drop = batch["label_drop_mask"][:, None]
    if config.label_drop_prob > 0:
        denoiser_z = jnp.where(drop[:, :, None] & (cond_seq_mask > 0), jnp.zeros_like(denoiser_z), denoiser_z)
        x0_target = jnp.where(drop[:, :, None] & (cond_seq_mask > 0), jnp.zeros_like(x0_target), x0_target)
        if preserve_active_targets:
            x0_condition = jnp.where(
                drop[:, :, None] & (cond_seq_mask > 0), jnp.zeros_like(x0_condition), x0_condition,
            )
        else:
            # Bit-exact with history: x0_condition is the SAME object as x0_target in
            # this path (no corruption-target-isolation fix active), so reuse the
            # already-dropped value instead of computing a redundant extra `where`.
            x0_condition = x0_target
        x0_decoder = jnp.where(
            drop[:, :, None] & (cond_seq_mask > 0), jnp.zeros_like(x0_decoder), x0_decoder,
        )

    decoder_targets = batch["input_ids"]  # (B, S)
    decoder_step_active = jax.random.bernoulli(decoder_step_rng, decoder_prob)

    # Decoder-branch input: logit-normal-noised latent (decoder_z) at t=1
    decoder_lambda_rng, decoder_noise_rng = jax.random.split(decoder_rng)
    decoder_z_vals = (
        jax.random.normal(decoder_lambda_rng, (batch_size * seq_length,))
        * config.decoder_p_std + config.decoder_p_mean
    )
    decoder_lambda_t = jax.nn.sigmoid(decoder_z_vals).reshape(batch_size, seq_length, 1)
    decoder_noise = jax.random.normal(decoder_noise_rng, x0_decoder.shape, dtype=x0_decoder.dtype) * decoder_noise_scale
    decoder_z = decoder_lambda_t * x0_decoder + (1 - decoder_lambda_t) * decoder_noise

    t_expanded = broadcast_t(t_phys, ndim=3)
    v_target = (x0_target - denoiser_z) / jnp.maximum(1 - t_expanded, t_eps)

    if self_cond_prob > 0:
        use_self_cond_mask = (
            (jax.random.uniform(self_cond_mask_rng, (batch_size,)) < self_cond_prob)
            .reshape(-1, 1, 1).astype(x0_target.dtype)
        )
    else:
        use_self_cond_mask = None

    if config.num_self_cond_cfg_tokens > 0:
        self_cond_cfg_scale = sample_cfg_scale(
            self_cond_cfg_rng, batch_size,
            cfg_min=config.self_cond_cfg_min, cfg_max=config.self_cond_cfg_max,
        )
    else:
        self_cond_cfg_scale = None

    def get_z_input(params, z, t_phys_in, self_cond_cfg_input, x_tokens):
        # Self-conditioning: with probability self_cond_prob, compute initial estimate.
        # `t_phys_in` is the physical (possibly per-position) effective timestep, used
        # for the flow-matching math; the model call always gets the outer-scope global
        # scalar `t` for its prefix-token conditioning, plus `t_pos` (None unless
        # staggered-noise training is on) for the new per-token conditioning signal.
        if self_cond_prob == 0:
            return z
        z_uncond = restore_cond(jnp.zeros_like(z), x_tokens, clean_mask)
        z_with_zeros = jnp.concatenate([z, z_uncond], axis=-1)
        net_out_init = state.apply_fn(
            {"params": params}, z_with_zeros, t,
            attention_mask=denoiser_attention_mask,
            deterministic=True,
            self_cond_cfg_scale=self_cond_cfg_input,
            t_pos=t_pos,
            role_clean_mask=role_clean_mask,
            role_active_block_id=role_active_block_id,
        )
        net_out_init = jax.lax.stop_gradient(net_out_init)
        _, x_pred_init = net_out_to_v_x(net_out_init, z, t_phys_in, t_eps)
        x_pred_init = restore_cond(x_pred_init, x_tokens, clean_mask)
        x_pred_cond = x_pred_init * use_self_cond_mask.astype(z.dtype)
        x_pred_cond = restore_cond(x_pred_cond, x_tokens, clean_mask)
        return jnp.concatenate([z, x_pred_cond], axis=-1)

    def reduce_token_loss(per_token_loss, loss_mask):
        loss_mask = loss_mask.astype(per_token_loss.dtype)
        safe_loss = jnp.where(loss_mask > 0, per_token_loss, jnp.zeros_like(per_token_loss))
        return (safe_loss * loss_mask).sum() / jnp.maximum(loss_mask.sum(), 1.0)

    def get_sc_cond_and_uncond(params, z, t_phys_in, cond_mask, x_tokens):
        kwargs = {
            "attention_mask": denoiser_attention_mask,
            "self_cond_cfg_scale": self_cond_cfg_scale,
            "deterministic": True,
            "t_pos": t_pos,
            "role_clean_mask": role_clean_mask,
            "role_active_block_id": role_active_block_id,
        }
        if config.self_cond_prob == 0:
            net_out_uncod = state.apply_fn({"params": params}, z, t, **kwargs)
            v_uncond, _ = net_out_to_v_x(net_out_uncod, z, t_phys_in, t_eps)
            return v_uncond, v_uncond

        z_uncond = restore_cond(jnp.zeros_like(z), x_tokens, cond_mask)
        z_input_uncond = jnp.concatenate([z, z_uncond], axis=-1)
        net_out_uncond = state.apply_fn({"params": params}, z_input_uncond, t, **kwargs)
        v_uncond, x_uncond = net_out_to_v_x(net_out_uncond, z, t_phys_in, t_eps)
        x_uncond = restore_cond(x_uncond, x_tokens, cond_mask)

        z_input_cond = jnp.concatenate([z, x_uncond], axis=-1)
        net_out_cond = state.apply_fn({"params": params}, z_input_cond, t, **kwargs)
        v_cond, _ = net_out_to_v_x(net_out_cond, z, t_phys_in, t_eps)
        return v_cond, v_uncond

    def get_sc_guided_v(params, z, t_phys_in, base_v_target, x_tokens):
        """v target with self-conditioning guidance."""
        v_cond, v_uncond = get_sc_cond_and_uncond(
            params, z, t_phys_in, cond_mask=clean_mask, x_tokens=x_tokens
        )
        sc_w = self_cond_cfg_scale.reshape(batch_size, 1, 1)
        sc_guidance = (1 - 1 / sc_w) * (v_cond - v_uncond)
        sc_guidance = jnp.where(use_self_cond_mask, sc_guidance, jnp.zeros_like(sc_guidance))
        return jax.lax.stop_gradient(base_v_target + sc_guidance)

    def get_v_target(params, z, t_phys_in, base_v_target, x_tokens):
        """Compute final v target with self-conditioning guidance."""
        if config.num_self_cond_cfg_tokens > 0 and config.self_cond_prob > 0:
            return get_sc_guided_v(params, z, t_phys_in, base_v_target=base_v_target, x_tokens=x_tokens)
        return base_v_target

    def loss_fn(params):

        def _decoder_branch(_):
            # Decoder mode: encoder-noised latent (decoder_z) at t=1, CE loss on tokens.
            #
            # block_attention_mode="block_causal_both" (see configs/config.py,
            # docs/block_causal_attention_audit.md section 2): the ONLY mode that
            # masks this branch at all -- "legacy" and "block_causal_denoiser" both
            # leave it exactly as before (no attention_mask/role_clean_mask passed,
            # fully unmasked), since the whole point of "denoiser only" is to NOT
            # touch this decoder path, matching the committed token ids inference
            # would actually see under a denoiser-only ablation.
            decoder_mask_kwargs = {}
            if block_attention_mode == "block_causal_both" and role_clean_mask is not None:
                decoder_mask_kwargs = {
                    "attention_mask": denoiser_attention_mask,
                    "role_clean_mask": role_clean_mask,
                    "role_active_block_id": role_active_block_id,
                }
            decoder_t = jnp.ones_like(t)
            decoder_input = (
                jnp.concatenate([decoder_z, jnp.zeros_like(decoder_z)], axis=-1)
                if config.self_cond_prob > 0 else decoder_z
            )
            _, decoder_logits = state.apply_fn(
                {"params": params}, decoder_input, decoder_t,
                deterministic=False,
                rngs={"dropout": model_dropout_rng},
                self_cond_cfg_scale=self_cond_cfg_scale,
                decoder_step_active=jnp.array(True),
                **decoder_mask_kwargs,
            )
            log_probs = jax.nn.log_softmax(decoder_logits.astype(jnp.float32), axis=-1)
            ce = -jnp.take_along_axis(log_probs, decoder_targets[..., None], axis=-1).squeeze(-1)
            ce_loss = (ce * loss_mask).sum() / jnp.maximum(loss_mask.sum(), 1.0)
            return ce_loss, ce_loss, jnp.zeros(()), jnp.zeros(()), jnp.zeros(())

        def _denoiser_branch(_):
            # Denoiser mode: x0-noised latent (denoiser_z) at random t, L2 loss on velocity.
            # denoiser_t is the physical (possibly per-position, staggered) timestep used
            # for the flow-matching math; the model's prefix-token conditioning always
            # gets the outer-scope global scalar `t` (passed positionally below), plus
            # `t_pos` (None unless staggered-noise training is on) for per-token signal.
            denoiser_t = t_phys
            denoiser_input = get_z_input(
                params, denoiser_z, denoiser_t,
                self_cond_cfg_input=self_cond_cfg_scale,
                x_tokens=x0_condition,
            )
            net_out, _ = state.apply_fn(
                {"params": params}, denoiser_input, t,
                attention_mask=denoiser_attention_mask,
                deterministic=False,
                rngs={"dropout": model_dropout_rng},
                self_cond_cfg_scale=self_cond_cfg_scale,
                decoder_step_active=jnp.array(False),
                t_pos=t_pos,
                role_clean_mask=role_clean_mask,
                role_active_block_id=role_active_block_id,
            )
            v_pred, _ = net_out_to_v_x(net_out, denoiser_z, denoiser_t, t_eps)
            v_final_target = get_v_target(
                params, denoiser_z, denoiser_t, base_v_target=v_target, x_tokens=x0_condition,
            )
            per_dim_loss = (v_pred - v_final_target) ** 2
            per_token_loss = jnp.mean(per_dim_loss, axis=-1)
            # l2_all is EXACTLY the historical l2_loss computation (same call, same
            # args) -- at lambda=0.0 (use_next_block_weight False) this IS the
            # gradient-producing loss, unchanged. Only when lambda>0 do we also
            # compute l2_next and combine; that combination never runs at lambda=0.
            l2_all = reduce_token_loss(per_token_loss, loss_mask)
            if use_next_block_weight:
                l2_next = reduce_token_loss(per_token_loss, next_block_mask)
                weighted_l2 = (1.0 - lam) * l2_all + lam * l2_next
            else:
                l2_next = jnp.zeros(())
                weighted_l2 = l2_all
            return weighted_l2, jnp.zeros(()), l2_all, l2_all, l2_next

        loss, ce_loss, l2_loss, l2_all_loss, l2_next_loss = jax.lax.cond(
            decoder_step_active, _decoder_branch, _denoiser_branch, None,
        )
        return loss, (l2_loss, ce_loss, l2_all_loss, l2_next_loss)

    grad_fn = jax.value_and_grad(loss_fn, has_aux=True)
    (loss, (l2_loss_val, ce_loss_val, l2_all_loss_val, l2_next_loss_val)), grads = grad_fn(state.params)

    grads = jax.lax.pmean(grads, axis_name="batch")
    loss = jax.lax.pmean(loss, axis_name="batch")
    l2_loss_val = jax.lax.pmean(l2_loss_val, axis_name="batch")
    ce_loss_val = jax.lax.pmean(ce_loss_val, axis_name="batch")
    l2_all_loss_val = jax.lax.pmean(l2_all_loss_val, axis_name="batch")
    l2_next_loss_val = jax.lax.pmean(l2_next_loss_val, axis_name="batch")

    new_state = state.apply_gradients(grads=grads, dropout_rng=new_dropout_rng)

    # Update EMA only on actual optimizer steps, not on gradient accumulation steps.
    # With optax.MultiSteps, params only change every grad_accum_steps mini-batches; updating
    # EMA every mini-batch would make effective decay decay^grad_accum_steps instead of decay.
    def ema_update(ema_params, params, decay):
        return jax.tree_util.tree_map(lambda e, p: e * decay + p * (1 - decay), ema_params, params)

    is_optimizer_step = (new_state.step % config.grad_accum_steps) == 0
    new_ema_params1 = jax.lax.cond(
        is_optimizer_step,
        lambda: ema_update(state.ema_params1, new_state.params, config.ema_decay1),
        lambda: state.ema_params1,
    )
    new_state = new_state.replace(ema_params1=new_ema_params1, dropout_rng=new_dropout_rng)

    # Rescale per-branch losses by their sampling probability so they reflect the
    # per-branch loss rather than the expected loss conditioned on the branch firing.
    decoder_prob_arr = jnp.asarray(decoder_prob, dtype=jnp.float32)
    denoiser_prob_arr = jnp.asarray(1.0 - decoder_prob, dtype=jnp.float32)
    active_ce_loss_val = jnp.where(
        decoder_prob_arr > 0.0, ce_loss_val / decoder_prob_arr, jnp.zeros_like(ce_loss_val),
    )
    active_l2_loss_val = jnp.where(
        denoiser_prob_arr > 0.0, l2_loss_val / denoiser_prob_arr, jnp.zeros_like(l2_loss_val),
    )
    active_l2_all_loss_val = jnp.where(
        denoiser_prob_arr > 0.0, l2_all_loss_val / denoiser_prob_arr, jnp.zeros_like(l2_all_loss_val),
    )
    active_l2_next_loss_val = jnp.where(
        denoiser_prob_arr > 0.0, l2_next_loss_val / denoiser_prob_arr, jnp.zeros_like(l2_next_loss_val),
    )
    metrics = {
        "loss": loss,
        "l2_loss": active_l2_loss_val,
        "ce_loss": active_ce_loss_val,
        "active_frac": jax.lax.pmean(loss_mask.mean(), axis_name="batch"),
    }

    # Round-sampling curriculum metrics (block_round_zero_mix / T1 diagnostics, see
    # docs/owt_collapse_root_cause_findings.md): only meaningful on the fixed-block
    # (non-staggered) path, where `boundary` is actually the per-example round-k
    # commit boundary. Logged unconditionally on that path (regardless of rho) so
    # rho=0 runs get the same visibility into the historical k-distribution.
    if config.use_block_revelation and not config.use_staggered_noise:
        cond_len_for_metrics = batch["cond_seq_mask"].sum(axis=1)
        k_vals = (boundary - cond_len_for_metrics) / config.block_size
        metrics["frac_k0"] = jax.lax.pmean(jnp.mean(k_vals < 0.5), axis_name="batch")
        metrics["mean_k"] = jax.lax.pmean(jnp.mean(k_vals), axis_name="batch")
        metrics["frac_k_1_to_7"] = jax.lax.pmean(
            jnp.mean((k_vals >= 0.5) & (k_vals < 7.5)), axis_name="batch",
        )
        metrics["frac_k_8_to_31"] = jax.lax.pmean(
            jnp.mean((k_vals >= 7.5) & (k_vals < 31.5)), axis_name="batch",
        )
        metrics["frac_k_32_plus"] = jax.lax.pmean(jnp.mean(k_vals >= 31.5), axis_name="batch")

        # Next-committed-block-weighted flow loss diagnostics (only when the option is
        # actually enabled -- see block_next_loss_weight above): raw components (l2_all_
        # loss == the historical/comparable l2_loss metric, l2_next_loss == next-block-
        # only loss) distinct from the weighted training objective itself (`loss`), plus
        # token counts so the next-block subset size is independently checkable.
        if use_next_block_weight:
            metrics["block_next_loss_weight"] = jnp.asarray(lam, dtype=jnp.float32)
            metrics["l2_all_loss"] = active_l2_all_loss_val
            metrics["l2_next_loss"] = active_l2_next_loss_val
            metrics["active_token_count"] = jax.lax.pmean(loss_mask.sum(), axis_name="batch")
            metrics["next_block_token_count"] = jax.lax.pmean(next_block_mask.sum(), axis_name="batch")

    return new_state, metrics
