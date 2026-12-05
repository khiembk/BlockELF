import yaml
import os


class SamplingConfig:
    """Sampling configuration for generation."""
    def __init__(self, **kwargs):
        for k, v in kwargs.items():
            setattr(self, k, v)

    def __repr__(self):
        fields = {k: v for k, v in vars(self).items() if not k.startswith("_")}
        for k in self.__class__.__annotations__:
            if k not in fields:
                fields[k] = getattr(self, k, None)
        items = ", ".join(f"{k}={v!r}" for k, v in fields.items())
        return f"SamplingConfig({items})"

    sampling_method: str = "ode"
    num_sampling_steps: list = [50]
    cfgs: list = [1]
    self_cond_cfg_scales: list = [1.0]
    time_schedule: str = "logit_normal"  # 'logit_normal' or 'uniform'
    sde_gamma: float = 0.0  # Per-step SDE churn fraction; 0.0 -> pure ODE. Used when sampling_method == "sde".


# ============================================
# Configuration
# ============================================
class Config:
    # Dataset
    data_path: str = None
    eval_data_path: str = None
    max_length: int = 128
    max_input_length: int = None  # Max length for conditioning input (e.g., prompt or encoder input); None = no limit
    pad_token: str = "pad"  # "pad" or "eos" - which token to use for padding

    # Tokenizer
    tokenizer_name: str = None  # Defaults to encoder_model_name if not set

    # Encoder
    encoder_model_name: str = "t5-small"
    encoder_checkpoint: str = None
    latent_mean: float = 0.0
    latent_std: float = 1.0

    # Model architecture
    model: str = "ELF-B"
    bottleneck_dim: int = 128  # Bottleneck dimension for text projection
    num_time_tokens: int = 4  # Number of in-context time conditioning tokens
    num_self_cond_cfg_tokens: int = 4  # Number of in-context self-cond CFG tokens
    num_model_mode_tokens: int = 4  # If > 0, prepend learnable model-mode tokens that signal decoding mode
    attn_dropout: float = 0.0
    proj_dropout: float = 0.0

    # Denoiser objective
    denoiser_p_mean: float = 0.8
    denoiser_p_std: float = 0.8
    denoiser_noise_scale: float = 1.0
    t_eps: float = 5e-2
    time_schedule: str = "logit_normal"  # 'logit_normal' or 'uniform'

    # Block-to-block (fixed-commitment) revelation — Adaptive BlockFlow Stage 1.
    # When enabled, each training step teacher-forces a committed target prefix of
    # size k*block_size (k sampled per-example) and restricts noise/loss to the
    # remaining ("active") target positions. See utils/block_utils.py.
    use_block_revelation: bool = False
    block_size: int = 16  # Fixed commit size b

    # OWT-only opt-in round-sampling curriculum (Stage-1 repetition-collapse follow-up,
    # see docs/owt_collapse_root_cause_findings.md). Default 0.0 reproduces the exact
    # original k ~ Uniform{0,...,K_i-1} draw, bit-for-bit -- no config needs to change
    # to keep existing behavior. See utils/block_utils.sample_block_round's `rho` arg.
    block_round_zero_mix: float = 0.0

    # OWT-only opt-in next-committed-block-weighted flow-matching loss (docs/
    # owt_rho_finding.md's commit-aware-loss follow-up). L_flow = (1-lambda)*L_all +
    # lambda*L_next, where L_all is the existing full-active-region loss (unchanged
    # formula/batch-pooled denominator) and L_next restricts the SAME per-token losses
    # to the next committed block (active positions in [boundary, boundary+block_size)).
    # Default 0.0 takes the exact original train_step.py code path (no new RNG draws,
    # no extra arithmetic on the gradient-producing loss) -- see train_step.py's
    # `use_next_block_weight` gate. train.py's run_training validates this field
    # (0 <= lambda < 1, requires use_block_revelation=True, use_staggered_noise=False,
    # and an OWT data_path) before training starts; train_step.py itself does not
    # validate (consistent with block_round_zero_mix).
    block_next_loss_weight: float = 0.0

    # OWT-only opt-in committed-prefix corruption (exposure-bias mitigation, docs/
    # owt_rho_finding.md's follow-up: the lambda loss-reweighting ablation made things
    # worse, consistent with "more fine-tuning steps on an already-collapsing
    # checkpoint" dominating whatever lambda does -- this instead targets the actual
    # suspected root cause directly: training always sees the REAL committed target
    # prefix, but inference's committed prefix is self-generated and, once a
    # repetition template starts, every subsequent commit reinforces it). With
    # probability `prefix_corrupt_prob`, each COMMITTED TARGET token's id (never
    # source/cond, never active-region) is replaced with a uniformly random vocab id
    # BEFORE the frozen T5 encoder runs -- i.e. a token-ID swap, not post-encoding
    # embedding noise (these are different experiments; see train_step.py). Flows
    # through x0 -> denoiser_z (committed positions stay noise-free per add_noise's
    # clean_mask, so denoiser_z==x0 there) -> self-conditioning's restore_cond (reads
    # x0, so corruption is NOT silently overwritten) -- the model's committed
    # conditioning genuinely reflects the corrupted tokens. decoder_targets (CE loss)
    # are read from the ORIGINAL uncorrupted batch["input_ids"], never the corrupted
    # copy. CORRECTION (docs/diagnosis.md section B, found during the MAUVE-audit
    # follow-up task): the claim that "active-position FM targets are read from the
    # original uncorrupted input_ids" is NOT actually true in this default
    # (prefix_corrupt_preserve_active_targets=False) path -- active-position
    # embeddings ARE indirectly affected by committed-target corruption, because
    # active queries attend to committed keys in the frozen T5 encoder (confirmed
    # empirically, see tests/test_prefix_corruption.py's own sensitivity test). This
    # conflates "expose the denoiser's conditioning to a corrupted prefix" with "also
    # corrupt the ground-truth target the active region is trained to reconstruct" --
    # a real confound in the ORIGINAL (T1e) experiment. Default 0.0 takes the exact
    # original code path (same RNG consumption: the extra RNG split only happens
    # when this is > 0, see train_step.py). Requires `vocab_size` to be set (train.py
    # sets it automatically after loading the tokenizer).
    prefix_corrupt_prob: float = 0.0

    # OWT-only opt-in FIX for the target-isolation confound above: when True (and only
    # meaningful when prefix_corrupt_prob > 0), separates the flow-matching TARGET
    # (always computed from a fully clean re-encoding of the original token ids, so
    # active-position supervision is never contaminated by committed-prefix
    # corruption, even indirectly via attention) from the denoiser's actual
    # CONDITIONING input (which still genuinely reflects the corrupted committed
    # context, restored into the noised latent at exactly the committed-target
    # positions after noising). Default False preserves the exact ORIGINAL
    # (confounded) prefix_corrupt_prob behavior unchanged -- this is a new, separate
    # opt-in, not a silent behavior change to the existing T1e-style experiment. See
    # train_step.py and docs/prefix_corruption_isolation_results.md.
    prefix_corrupt_preserve_active_targets: bool = False

    # Vocabulary size, set automatically by train.py after loading the tokenizer (not
    # meant to be set directly in a YAML config). Only read by train_step.py when
    # prefix_corrupt_prob > 0 (to sample replacement token ids in-range).
    vocab_size: int = None

    # OWT-only opt-in TRAINING ablation (NOT an inference change): when True, the
    # denoiser's own self-attention during fixed-block training skips Fix C's
    # role-aware restriction (train_step.py's `role_clean_mask = clean_mask[:, :, 0]`)
    # and instead gets `role_clean_mask=None` -- the exact same attention_mask=None,
    # fully-unmasked self-attention semantics the OWT INFERENCE path
    # (utils.generation_utils.generate_block_uncond) already uses by default via
    # `role_aware_uncond_attention: false`. Tests whether training/inference attention
    # *mismatch* (train role-aware, infer legacy -- every existing OWT block-revelation
    # checkpoint) contributes to the measured repetition-collapse-with-more-steps
    # pattern, as a separate, controlled hypothesis -- NOT a claim that legacy training
    # attention is better. Only meaningful for unconditional (cond_len=0) OWT fixed-
    # block training: `use_block_revelation=True` and `use_staggered_noise=False`
    # (staggered-noise training has no committed/active role split to disable in the
    # first place, same precondition already used by prefix_corrupt_prob/
    # block_next_loss_weight). Does NOT touch the frozen T5 encoder's
    # `build_committed_context` committed-context mask (a completely separate
    # mechanism, Fix A, preventing active-target leakage into the clean encoder
    # embedding) -- that stays exactly as-is regardless of this flag. Does NOT touch
    # `role_aware_uncond_attention` or any inference-time code path at all. Default
    # False preserves the exact existing (role-aware) training behavior for every
    # current config/checkpoint. See train_step.py and
    # docs/owt_stage1_conservative_finetune_findings.md.
    block_train_legacy_attention: bool = False

    # OWT-only opt-in true block-causal attention ablation (see
    # utils.block_utils.compute_active_block_id/build_role_attention_mask,
    # docs/block_causal_attention_audit.md, docs/block_causal_future_influence.md).
    # Independent of, and orthogonal to, `block_train_legacy_attention` and
    # `role_aware_uncond_attention` -- this flag is the single source of truth for
    # whether the NEW active-to-active block-causal restriction is applied; the two
    # older flags keep their exact existing meaning unchanged (see their own
    # docstrings). Values:
    #   "legacy" (default): no behavior change whatsoever -- every existing
    #     config/checkpoint is bit-for-bit unaffected.
    #   "block_causal_denoiser": the ELF denoiser's own self-attention (main
    #     forward, self-conditioning pre-pass, self-cond-CFG passes) additionally
    #     restricts active queries to active keys with block index <= their own
    #     (on top of Fix C's existing clean/active split, which this requires --
    #     see below). The DECODER (CE / token-choosing) forward pass is left
    #     EXACTLY as before: unmasked, in both training and inference -- this is
    #     deliberately an ablation of the denoiser only, NOT a claim that the
    #     model's actual committed output becomes block-causal (it does not: the
    #     decoder path remains a leakage path -- see the audit doc section 2).
    #   "block_causal_both": same denoiser restriction as above, PLUS the decoder
    #     forward pass (train_step.py's CE branch, and
    #     utils.generation_utils._dlm_decode_logits_batch at inference) also
    #     receives the same block-causal mask -- this is the only mode under which
    #     the model's actual committed token choice is provably block-causal.
    # Requires `use_block_revelation=True`, `use_staggered_noise=False` (no
    # committed/active split to restrict otherwise), and
    # `block_train_legacy_attention=False` (block-causal is a refinement ON TOP of
    # Fix C's clean/active role mask; it is meaningless with that mask disabled) --
    # validated in train.py. Does NOT touch WMT14/XSum (`generate_block_cond`) or
    # any non-OWT-Stage-1 code path; those never set this field.
    block_attention_mode: str = "legacy"

    # Staggered-noise training — a faithful port of SetDLM's StaggeredNoise schedule
    # (see utils/block_utils.compute_staggered_timesteps / _staggered_bk), only
    # meaningful when use_block_revelation is also True. Replaces the discrete
    # per-round committed/active split with one smooth, closed-form, whole-target-
    # region schedule; its shape is derived deterministically from block_size and
    # max_length (matching the reference repo's own convention) — no separate
    # intensity knob to tune.
    use_staggered_noise: bool = False

    # Unconditional block-to-block inference: role-aware attention (committed queries
    # restricted to committed-only keys, matching train_step.py's training objective)
    # vs the original fully-unmasked attention. Default True (the fix) since an A/B
    # comparison against real pretrained checkpoints showed a clean win on LM1B (Gen.
    # PPL 55.89 -> 38.16 @ 64 steps, repetition rate roughly unchanged). On OWT
    # (max_length=1024, 64 commit rounds), however, role-aware attention was found to
    # *increase* repetition-loop collapse (seq-rep-4 0.37 -> 0.61, 32.5% -> 72.5% of
    # samples heavily looping) despite a lower Gen. PPL -- that metric improvement is an
    # artifact of GPT-2 scoring repeated text as highly predictable, not a real quality
    # gain. Set to False in OWT's config to keep the pre-fix (legacy) behavior there
    # until the long-canvas regression is understood. Only read by
    # generate_block_uncond; ignored when use_block_revelation=False or
    # use_staggered_noise=True (role-aware semantics don't apply either way).
    role_aware_uncond_attention: bool = True

    # Which reference-scored metric to use for conditional-task best-checkpoint
    # tracking (`_seed_best_bleu`/`_maybe_save_best` in train.py): "bleu", "rouge1",
    # "rouge2", "rougeL", or "rouge_avg" (mean of rouge1/rouge2/rougeL, a composite
    # score so a single criterion reflects all three rather than only one). Only read
    # when references are available (conditional tasks with eval_data_path set);
    # unconditional tasks always use Gen. PPL instead (see _seed_best_ppl). Default
    # "bleu" preserves WMT14's existing behavior (translation quality is conventionally
    # BLEU-scored). Summarization tasks like XSum should use "rouge_avg" or a specific
    # ROUGE variant -- ROUGE, not BLEU, is the standard metric for abstractive
    # summarization; WMT14's config does not set this field, so it keeps
    # scoring/selecting on BLEU unchanged.
    eval_primary_metric: str = "bleu"

    # Decoder objective
    decoder_prob: float = 0.5  # Probability of decoder (CE) step vs denoiser (L2) step
    decoder_noise_scale: float = 1.0  # Scale of noise in logit-normal-noised latent for CE branch
    decoder_p_mean: float = 0.8  # Mean for logit-normal noise schedule in decoder objective
    decoder_p_std: float = 0.8  # Std for logit-normal noise schedule in decoder objective

    # Conditioning / CFG
    label_drop_prob: float = 0.0
    self_cond_prob: float = 0.5
    self_cond_cfg_min: float = 0.5
    self_cond_cfg_max: float = 5.0

    # Training (optimizer + schedule)
    epochs: int = 200
    warmup_epochs: float = None
    warmup_steps: int = 5000
    batch_size: int = None
    # Opt-in absolute global_step cap for short pilot runs (e.g. T1 round-sampling-
    # curriculum pilots, docs/owt_t1_round_curriculum_implementation.md). None (default)
    # preserves historical behavior exactly -- training runs the full epochs*steps_per_
    # epoch schedule, unaffected. When set, the training loop breaks cleanly (falling
    # through to the existing unconditional final save_checkpoint call) once
    # global_step reaches this value, rather than being killed mid-write.
    max_train_steps: int = None
    # Opt-in: make the LR schedule's horizon respect max_train_steps (capped at the
    # full steps_per_epoch*epochs horizon if max_train_steps is larger or unset) rather
    # than always spanning the full epoch length regardless of max_train_steps. Default
    # False preserves the historical behavior exactly (every existing config/checkpoint
    # trained with the schedule spanning the full steps_per_epoch*epochs horizon,
    # independent of max_train_steps) -- this only matters for a non-"constant"
    # lr_schedule (e.g. "cosine") combined with an early-stopping max_train_steps pilot
    # run; "constant" schedules are unaffected by horizon length either way. See
    # utils.train_utils.compute_effective_train_microsteps.
    lr_schedule_respect_max_train_steps: bool = False
    global_batch_size: int = 512
    lr: float = None
    blr: float = 5e-5
    min_lr: float = 0.0
    lr_schedule: str = "constant"
    weight_decay: float = 0.0
    optimizer: str = "muon"  # "adamw" or "muon"
    adam_b1: float = 0.9
    adam_b2: float = 0.95
    grad_accum_steps: int = 1  # Gradient accumulation steps (optimizer updates every K mini-batches)

    # EMA
    ema_decay1: float = 0.9999

    # Sampling
    sampling_configs_path: str = None
    # Sampling configs sweep (list of SamplingConfig objects, loaded from YAML)
    sampling_configs: list = [SamplingConfig()]
    num_samples: int = 100

    # PPL Evaluation
    online_eval: bool = True  # Enable PPL evaluation for generated samples
    eval_ppl_model: str = "gpt2-large"  # Model for PPL evaluation
    eval_ppl_batch_size: int = 64  # Batch size for PPL evaluation (adjusted to be divisible by device count)
    eval_ppl_max_length: int = 1024  # Max sequence length for PPL evaluation

    # Logging & Checkpointing
    log_freq: int = 100
    eval_freq: int = 10
    save_freq: float = 100  # Can be fractional (e.g., 0.1 for saving every 0.1 epoch)
    # How many periodic checkpoints save_checkpoint() retains before pruning the
    # oldest (passed straight through to flax.training.checkpoints.
    # save_checkpoint_multiprocess's own `keep` arg). Default 10 matches the historical
    # hardcoded value (every existing config/checkpoint). Raise this for a pilot run
    # with dense early checkpointing (e.g. every 2k-4k steps over a 40k-60k horizon)
    # so early checkpoints survive to be evaluated -- otherwise only the last 10
    # periodic checkpoints would remain once training reaches its later steps,
    # regardless of how early the actual best one turns out to be (see
    # docs/owt_stage1_conservative_finetune_findings.md). Does NOT affect the
    # separate best/ tracker (train.py's _maybe_save_best), which always uses keep=1
    # by design (a single best-so-far checkpoint, not periodic history).
    checkpoint_keep: int = 10

    # Output
    output_dir: str = "./output_dir"
    hf_repo_id: str = None  # Optional HF repo id to mirror local outputs/checkpoints.
    resume: str = None
    # Path to a checkpoint (local or HF) to INITIALIZE params/ema_params1 from, for a
    # fresh run (step=0, epoch=0, fresh optimizer state) -- e.g. warm-starting
    # block-revelation training from a pretrained non-block-revelation checkpoint.
    # Distinct from `resume`, which continues the exact same run (full TrainState,
    # including opt_state/step/epoch). Ignored if `resume` (or auto-resume) finds an
    # existing checkpoint in output_dir, since that means this run already started.
    warm_start_checkpoint: str = None

    # Wandb
    use_wandb: bool = False
    wandb_project: str = "ELF"
    wandb_entity: str = None
    wandb_run_name: str = None
    wandb_tag: str = None
    wandb_resume: str = "allow"

    # Misc
    seed: int = 0
    num_workers: int = 0


def load_config_from_yaml(path: str) -> Config:
    """Load a YAML config and override defaults in Config."""
    config = Config()
    if not path or not os.path.isfile(path):
        return config

    with open(path, "r") as f:
        cfg_dict = yaml.safe_load(f) or {}

    for key, value in cfg_dict.items():
        if key == "sampling_configs":
            continue  # handled below
        if hasattr(config, key):
            setattr(config, key, value)

    if config.sampling_configs_path:
        config.sampling_configs = load_sampling_configs(config.sampling_configs_path)

    return config


def apply_config_overrides(config: Config, overrides: list) -> Config:
    """Apply command-line config overrides to a Config object.
    
    Args:
        config: Config object to modify
        overrides: List of strings in format "field_name=value"
    
    Returns:
        Modified config object
    """
    if not overrides:
        return config
    
    for override in overrides:
        if "=" not in override:
            raise ValueError(f"Invalid override format: '{override}'. Expected 'field_name=value'")
        
        field_name, value_str = override.split("=", 1)
        field_name = field_name.strip()
        value_str = value_str.strip()
        
        if not hasattr(config, field_name):
            raise ValueError(f"Config has no field named '{field_name}'")
        
        original_value = getattr(config, field_name)
        original_type = type(original_value)

        # Allow setting a field back to None
        if value_str.lower() == "none":
            setattr(config, field_name, None)
            continue

        if original_value is None:
            # Use type annotation to infer the intended type
            annotated_type = config.__annotations__.get(field_name)
            if annotated_type == int:
                converted_value = int(value_str)
            elif annotated_type == float:
                converted_value = float(value_str)
            elif annotated_type == bool:
                converted_value = value_str.lower() in ("true", "1", "yes")
            else:
                converted_value = value_str
        elif original_type == bool:
            converted_value = value_str.lower() in ("true", "1", "yes")
        elif original_type == int:
            converted_value = int(value_str)
        elif original_type == float:
            converted_value = float(value_str)
        elif original_type == str:
            converted_value = value_str
        else:
            converted_value = value_str
        
        setattr(config, field_name, converted_value)

    return config


def load_sampling_configs(sampling_configs_path: str):
    """Return sampling configs, loading from sampling_configs_path if set."""
    with open(sampling_configs_path, "r") as f:
        entries = yaml.safe_load(f)
    return [SamplingConfig(**entry) for entry in entries]
