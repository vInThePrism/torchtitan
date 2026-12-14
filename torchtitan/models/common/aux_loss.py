# Copyright (c) Meta Platforms, Inc. and affiliates.
# All rights reserved.
#
# This source code is licensed under the BSD-style license found in the
# LICENSE file in the root directory of this source tree.

"""Auxiliary-loss gradient injection and distributed metric collection.

Normalization: every auxiliary loss is scaled by the explicit routed-token
count supplied by its owning model block, so the contributions stay
comparable across parallelism degrees.  The per-step
metric is the mean over loss instances (layers) of that scaled value, summed
over data-parallel ranks and pipeline stages.

The metric accumulates in the model forward.  ``inject()`` wraps the
accumulation in a retained ``torch_remat`` region (``recompute=False``), so
activation checkpointing skips it during recomputation instead of re-running
the side effect, and call sites need no special handling.  An optimizer
pre-hook moves each instance's value into its ``step_acc``, and
``collect_aux_loss_metrics`` reduces those over the model parts it is given.
All metric state lives on the modules of one model; nothing is shared across
models in a process.
"""

from __future__ import annotations

import re
from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass

import spmd_types as spmd
import torch
import torch.nn.functional as F
import torch_remat as remat
from torch import nn
from torch.distributed._functional_collectives import all_reduce

from torchtitan.components.optim import OptimizersContainer
from torchtitan.distributed import ParallelismContext
from torchtitan.distributed.spmd_types import spmd_mesh_size
from torchtitan.models.base.module import Module
from torchtitan.tools.utils import device_type

__all__ = [
    "AuxLoss",
    "collect_aux_loss_metrics",
    "count_aux_loss_instances",
    "register_aux_loss_zero_hook",
]


class _AuxLossInjection(torch.autograd.Function):
    """Identity-forward autograd that injects an aux-loss gradient on backward.

    ``spmd_typecheck`` declares the in/out types (the body is opaque to the
    checker).
    """

    @staticmethod
    def forward(ctx, carrier, aux_loss):  # pyrefly: ignore[bad-override]
        ctx.save_for_backward(aux_loss)
        return carrier

    @staticmethod
    def spmd_typecheck(result, *, carrier, aux_loss):
        # The forward returns carrier unchanged; aux_loss is only saved for
        # backward.
        spmd.rules.ignore(aux_loss)
        spmd.rules.output(result, carrier)

    @staticmethod
    def backward(ctx, grad_carrier):  # pyrefly: ignore[bad-override]
        (aux_loss,) = ctx.saved_tensors
        return grad_carrier, torch.ones_like(aux_loss)


class AuxLoss(Module):
    """Base class: subclasses call ``inject()`` each microbatch.  Each
    instance accumulates its scaled value in the ``instance_acc`` buffer;
    the optimizer pre-hook (like the aux-loss-free load balancing hook)
    moves it into ``step_acc``, which ``collect_aux_loss_metrics`` reduces
    for logging.

    The owning model block passes the applicable routed-token denominator to
    ``inject`` on every forward.
    Metric accumulation happens in the forward inside ``inject()``, which
    wraps it in a retained ``torch_remat`` region (``recompute=False``) so
    ``torch_remat``-based checkpointing never re-runs the accumulation.
    """

    @dataclass(kw_only=True, slots=True)
    class Config(Module.Config):
        coeff: float
        """Aux loss coefficient.  Scales the gradient contribution."""
        reduce_mesh: str = "dp"
        """Mesh the per-step metric is summed over: ``"dp"`` for
        cp-identical losses like the microbatch-wise load-balance loss, ``"loss"``
        (dp+cp) for per-token-additive losses whose rank-local values add up
        across coordinates."""

    @property
    def metric_name(self) -> str:
        """Convert the class name from PascalCase to snake_case."""
        return re.sub(
            r"(?<=[a-z])(?=[A-Z])|(?<=[A-Z])(?=[A-Z][a-z])",
            "_",
            type(self).__name__,
        ).lower()

    def __init__(self, config: Config):
        super().__init__()
        self.coeff = config.coeff
        self.reduce_mesh = config.reduce_mesh
        # Per-instance accumulator: sum of this loss instance's scaled
        # per-microbatch values over the current training step.  Filled in
        # the forward; ``_zero_aux_losses`` moves it into ``step_acc`` and
        # zeroes it at each optimizer step pre-hook.
        self.register_buffer(
            "instance_acc", torch.zeros((), dtype=torch.float32), persistent=False
        )
        # This instance's value for the last completed step, read by
        # ``collect_aux_loss_metrics``; ``None`` until the first pre-hook.
        self.step_acc: torch.Tensor | None = None

    @property
    def metric_group(self) -> tuple[str, str]:
        """``(reduce_mesh, metric_name)``: instances that are reduced together."""
        return (self.reduce_mesh, self.metric_name)

    def _reset_accumulators(self) -> None:
        self.instance_acc.zero_()

    @staticmethod
    def _reduce_token_partials(
        partial_E: torch.Tensor, *, include_dp_axis: bool = False
    ) -> torch.Tensor:
        """Reduce per-expert statistics over axes that shard their token input."""
        # Axes that shard the router output's token dim: CP in every layout, TP
        # only under EP, which distributes tokens over TP (the gate computes and
        # emits dense_sequence_parallel_placement whenever EP is on, and
        # tokens_per_expert_E is TP-Partial for the same reason).
        axes: tuple[str, ...] = ("cp", "tp")
        if include_dp_axis:
            axes = (*axes, "dp")
        for axis in axes:
            if spmd_mesh_size(axis) == 1:
                continue
            partial_E = spmd.redistribute(
                partial_E,
                axis,
                src=spmd.Partial,
                dst=spmd.Invariant,
                backward_options={"op_dtype": partial_E.dtype},
            )
        return partial_E

    @staticmethod
    def _norm_sum_scores_over_tokens(
        scores_TE: torch.Tensor,
        padding_mask_T: torch.Tensor | None,
    ) -> torch.Tensor:
        """Return local per-expert sums of normalized router scores."""
        probs_TE = F.normalize(scores_TE, p=1, dim=-1)
        if padding_mask_T is not None:
            probs_TE = probs_TE * ~padding_mask_T.unsqueeze(-1)
        return probs_TE.sum(dim=0)

    def _init_self_buffers(self, *, buffer_device: torch.device | None = None) -> None:
        if buffer_device is None:
            buffer_device = self.instance_acc.device
        with torch.device(buffer_device):
            self.instance_acc = torch.zeros((), dtype=torch.float32)

    def inject(
        self,
        raw_sum: torch.Tensor,
        *,
        carrier: torch.Tensor,
        denominator: torch.Tensor,
    ) -> torch.Tensor:
        """Inject the aux-loss gradient on ``carrier``; accumulate the scaled metric.

        The accumulation is a forward side effect, so it runs inside a
        ``torch_remat`` region with ``recompute=False``: ``torch_remat``-based
        activation checkpointing retains the region instead of re-running it,
        and the metric is counted exactly once per microbatch.  The region
        output is marked with ``recompute_needs_tensor`` because callers
        consume it with bare ops.  Subclasses only need to call this method.

        Args:
            raw_sum: Unnormalized per-microbatch loss value (differentiable).
            carrier: The tensor whose backward path carries the gradient.
            denominator: Step-global routed-token count for the owning block.

        Returns:
            ``carrier`` unchanged (identity forward).
        """
        out = remat.region(
            self._accumulate_and_inject,
            self.remat_region_name("aux_loss"),
            recompute=False,
        )(raw_sum, carrier=carrier, denominator=denominator)
        remat.recompute_needs_tensor(out)
        return out

    def _accumulate_and_inject(
        self,
        raw_sum: torch.Tensor,
        *,
        carrier: torch.Tensor,
        denominator: torch.Tensor,
    ) -> torch.Tensor:
        """Accumulate this microbatch's metric value and inject the gradient."""
        # Scaling the loss is local arithmetic on a per-step scalar. The
        # denominator is reduced outside the model forward, so it carries
        # no mesh annotation for the ambient one. The loss's own type varies
        # with the layout (TP is Invariant with EP token sharding, Replicate
        # without), so no single restated type fits; the injection itself still
        # runs through the checker.
        with spmd.no_typecheck():
            scale = 1.0 / denominator.clamp_min(1)
            injected = raw_sum * (self.coeff * scale)
        # Accumulate the metric in the forward.  The mask is the canonical
        # no_grad side-effect pattern (as for the MoE usage counters) and
        # keeps the buffer out of the autograd graph; the spmd unwrap marks
        # writing an untyped per-rank buffer as a non-SPMD op.
        with spmd.no_typecheck(), torch.no_grad():
            self.instance_acc.add_(raw_sum * scale)
        return _AuxLossInjection.apply(carrier, injected)


def count_aux_loss_instances(model: nn.Module) -> dict[tuple[str, str], int]:
    """Count the ``AuxLoss`` instances of each metric group in ``model``."""
    return dict(
        Counter(
            module.metric_group
            for module in model.modules()
            if isinstance(module, AuxLoss)
        )
    )


# Attribute that ``register_aux_loss_zero_hook`` sets on every model part: the
# whole-model ``AuxLoss`` instance count per metric group.
_GROUP_COUNTS_ATTR = "_aux_loss_group_counts"


def _whole_model_group_counts(
    model_parts: Sequence[nn.Module],
    parallelism_context: ParallelismContext,
) -> dict[tuple[str, str], int]:
    """Instance count per metric group over all pipeline stages.

    Every layer lives on exactly one stage, so the per-stage counts add up to
    the whole-model count, and every rank gets the same groups and counts.
    """
    counts: Counter[tuple[str, str]] = Counter()
    for part in model_parts:
        counts.update(count_aux_loss_instances(part))
    pp_mesh = parallelism_context.get_optional_mesh("pp")
    if pp_mesh is None:
        return dict(counts)
    gathered: list[Counter[tuple[str, str]] | None] = [None] * pp_mesh.size()
    torch.distributed.all_gather_object(gathered, counts, group=pp_mesh.get_group())
    total: Counter[tuple[str, str]] = Counter()
    for stage_counts in gathered:
        assert stage_counts is not None
        total.update(stage_counts)
    return dict(total)


def _zero_aux_losses(model_parts) -> None:
    """Move each instance's ``instance_acc`` into its ``step_acc`` and zero it.

    Optimizer step pre-hook; mirrors ``register_moe_load_balancing_hook``.
    """
    for part in model_parts:
        for module in part.modules():
            if isinstance(module, AuxLoss):
                module.step_acc = module.instance_acc.clone()
                module._reset_accumulators()


def collect_aux_loss_metrics(
    parallelism_context: ParallelismContext,
    model_parts: Sequence[nn.Module],
) -> dict[str, torch.Tensor]:
    """Reduce the last step's ``step_acc`` values of ``model_parts`` for logging.

    Returns ``{metric_name}/mean`` per group as device scalars, ``{}`` if the
    model has no aux loss (or its optimizer hooks were not registered with
    ``register_aux_loss_zero_hook``).  All ranks call this at log time.

    TODO(#4202): migrate aux-loss metric collection to the distributed tensor
    logging framework once it lands.
    """
    group_counts: dict[tuple[str, str], int] = (
        getattr(model_parts[0], _GROUP_COUNTS_ATTR, {}) if model_parts else {}
    )
    if not group_counts:
        return {}

    pp_mesh = parallelism_context.get_optional_mesh("pp")

    local_totals: dict[tuple[str, str], torch.Tensor] = {}
    for part in model_parts:
        for module in part.modules():
            if isinstance(module, AuxLoss) and module.step_acc is not None:
                key = module.metric_group
                if key in local_totals:
                    local_totals[key] = local_totals[key] + module.step_acc
                else:
                    local_totals[key] = module.step_acc

    metrics = {}
    for key in sorted(group_counts):
        mesh_name, tag = key
        # Ranks that own no instance of this group still join the collectives
        # below with a zero contribution.
        total = local_totals.get(key)
        if total is None:
            total = torch.zeros((), dtype=torch.float32, device=device_type)
        reduce_mesh = parallelism_context.get_optional_mesh(mesh_name)
        for mesh in (reduce_mesh, pp_mesh):
            if mesh is None:
                continue
            # Sum: each coordinate contributes its own data, and every layer
            # lives on exactly one pipeline stage, so summing over the reduce
            # mesh and the stages counts every layer once.  Dividing by the
            # whole-model instance count below (identical on every rank) then
            # gives the mean over all layers.
            total = all_reduce(total, reduceOp="sum", group=mesh)
        metrics[f"{tag}/mean"] = total.double() / group_counts[key]
    return metrics


def register_aux_loss_zero_hook(
    optimizers: OptimizersContainer,
    model_parts: list[nn.Module],
    parallelism_context: ParallelismContext,
) -> None:
    """Register the step pre-hook that moves per-instance ``instance_acc``
    into ``step_acc`` and zeroes the instances, and record the whole-model
    instance count per metric group on every part for
    ``collect_aux_loss_metrics``.

    Same pattern as ``register_moe_load_balancing_hook``
    (:func:`torchtitan.models.common.moe.moe.register_moe_load_balancing_hook`).
    """
    group_counts = _whole_model_group_counts(model_parts, parallelism_context)
    for part in model_parts:
        setattr(part, _GROUP_COUNTS_ATTR, group_counts)
    optimizers.register_step_pre_hook(
        lambda *args, **kwargs: _zero_aux_losses(model_parts)
    )
