"""Training-time utilities: train state, optimizer/schedule helpers.

Extracted from train.py for reuse and readability.
"""

import queue
import threading
from typing import Any

import jax
import optax
from flax.training import train_state

from utils.logging_utils import log_for_0

PRNGKey = jax.random.PRNGKey


# ============================================
# Train State with EMA
# ============================================
class TrainState(train_state.TrainState):
    dropout_rng: PRNGKey
    ema_params1: Any = None
    epoch: int = 0


def prefetch_to_device(iterator, size=2):
    """Prefetch batches to device asynchronously."""
    q = queue.Queue(maxsize=size)

    def enqueue():
        for item in iterator:
            q.put(item)
        q.put(None)

    threading.Thread(target=enqueue, daemon=True).start()
    while True:
        item = q.get()
        if item is None:
            break
        yield item


# ============================================
# Optimizer
# ============================================
def get_optimizer(config, lr_schedule, grad_accum_steps: int = 1):
    """Build optax chain (gradient clipping + AdamW/Muon).

    grad_accum_steps > 1 wraps the inner optimizer in optax.MultiSteps so optimizer
    state only updates every K mini-batches.
    """
    if config.optimizer == "muon":
        inner = optax.contrib.muon(learning_rate=lr_schedule)
    elif config.optimizer == "adamw":
        inner = optax.adamw(
            learning_rate=lr_schedule, weight_decay=config.weight_decay,
            b1=config.adam_b1, b2=config.adam_b2,
        )
    else:
        raise ValueError(f"Unknown optimizer: {config.optimizer}. Choose 'adamw' or 'muon'.")

    log_for_0(f"Using {'Muon' if config.optimizer == 'muon' else 'AdamW'} optimizer")
    if grad_accum_steps > 1:
        inner = optax.MultiSteps(inner, every_k_schedule=grad_accum_steps)
    return optax.chain(optax.clip_by_global_norm(1.0), inner)


# ============================================
# Schedule horizon
# ============================================
def compute_effective_train_microsteps(
    steps_per_epoch: int,
    epochs: int,
    max_train_steps=None,
    respect_max_train_steps: bool = False,
):
    """Length (in minibatch/microstep units, i.e. the same units as `global_step` and
    `config.max_train_steps`) of the horizon the LR schedule should be built over.

    Historically `train.py` always built the schedule over the full
    `steps_per_epoch * epochs` horizon, completely ignoring `max_train_steps` (which
    only caps the training LOOP, breaking out early -- see `max_train_steps`'s own
    docstring in configs/config.py). This has no effect under the default
    `lr_schedule="constant"` (every existing config), but it means an opt-in
    `lr_schedule="cosine"` pilot run with `max_train_steps` set would decay over the
    much longer full-epoch horizon instead of the intended short pilot horizon.

    `respect_max_train_steps=False` (default) reproduces the historical full-epoch
    horizon exactly, bit-for-bit, regardless of `max_train_steps` -- this function is
    never silently behavior-changing for an existing config. Only when a config
    explicitly opts in (`lr_schedule_respect_max_train_steps: true`, see
    configs/config.py) does `max_train_steps` (if also set) cap the horizon.
    """
    full_epoch_horizon = steps_per_epoch * epochs
    if not respect_max_train_steps or max_train_steps is None:
        return full_epoch_horizon
    if max_train_steps <= 0:
        raise ValueError(
            f"max_train_steps must be > 0 when lr_schedule_respect_max_train_steps=True, "
            f"got {max_train_steps}"
        )
    return min(full_epoch_horizon, max_train_steps)


# ============================================
# Learning Rate Schedule
# ============================================
def create_learning_rate_fn(
    num_train_steps: int,
    num_warmup_steps: int,
    learning_rate: float,
    schedule: str = "constant",
    min_lr: float = 0.0,
):
    """Create learning rate schedule with linear warmup."""
    warmup_fn = optax.linear_schedule(
        init_value=0.0, end_value=learning_rate, transition_steps=num_warmup_steps,
    )
    if schedule == "cosine":
        # Only validated for "cosine" -- "constant" never reads num_warmup_steps
        # relative to num_train_steps, so this can't newly break any existing
        # constant-schedule config (every one of them, historically).
        if num_warmup_steps >= num_train_steps:
            raise ValueError(
                f"cosine schedule requires num_warmup_steps ({num_warmup_steps}) < "
                f"num_train_steps ({num_train_steps}) -- got a warmup that consumes "
                f"the entire (or more than the) planned horizon, leaving no steps to "
                f"decay over."
            )
        if learning_rate > 0 and min_lr > learning_rate:
            raise ValueError(
                f"min_lr ({min_lr}) must be <= learning_rate ({learning_rate}) for a "
                f"cosine schedule (alpha = min_lr / learning_rate must be in [0, 1])."
            )
        decay_fn = optax.cosine_decay_schedule(
            init_value=learning_rate,
            decay_steps=num_train_steps - num_warmup_steps,
            alpha=min_lr / learning_rate if learning_rate > 0 else 0.0,
        )
    else:
        decay_fn = optax.constant_schedule(learning_rate)
    return optax.join_schedules(schedules=[warmup_fn, decay_fn], boundaries=[num_warmup_steps])
