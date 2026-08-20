# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""Training-free Recirculation (Mozer et al., arXiv:2608.17981).

After destination layer ``d`` has run, leak a rescaled copy of the previous
token's source-layer residual into the residual stream, then continue. The
source residual after layer ``s`` is stored for the next token of that
sequence. First token of a sequence is warmup (no mix).
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, Mapping, Optional, Sequence, Tuple

import torch
from torch import nn

from tensorrt_llm.logger import logger

# Paper eval pairs for Gemma3 only. Do not apply these silently to other models.
GEMMA3_PAPER_LAYER_PAIRS: Mapping[str, Tuple[int, int]] = {
    "gemma3-1b": (11, 4),
    "gemma3-4b": (18, 9),
    "gemma3-12b": (35, 16),
}
GEMMA3_PAPER_EVAL_ALPHA = 0.15
RECIRCULATION_L2_EPS = 1e-6


def recirculation_layer_error_message(
        *,
        enabled_without_layers: bool = False,
        dest: Optional[int] = None,
        source: Optional[int] = None,
        num_layers: Optional[int] = None) -> str:
    """Build the user-facing error that lists Gemma3 paper pairs as examples."""
    examples = (
        "Paper (arXiv:2608.17981) Gemma3 eval pairs (examples only; "
        "do not apply silently to other models): "
        "Gemma3 1B: source_layer=11, destination_layer=4; "
        "Gemma3 4B: source_layer=18, destination_layer=9; "
        "Gemma3 12B: source_layer=35, destination_layer=16; "
        f"eval alpha={GEMMA3_PAPER_EVAL_ALPHA}. "
        "Other models need a layer sweep.")
    if enabled_without_layers:
        return ("Recirculation is enabled but source_layer and "
                "destination_layer are required. " + examples)
    if dest is not None and source is not None and num_layers is not None:
        return (f"Recirculation requires 0 <= destination_layer ({dest}) < "
                f"source_layer ({source}) < num_decoder_layers ({num_layers}). "
                + examples)
    return examples


def effective_beta(alpha: float, beta: Optional[float]) -> float:
    """Convex mix uses ``1 - alpha`` unless ``beta`` is set independently."""
    if beta is None:
        return 1.0 - alpha
    return float(beta)


def rescale_source_to_dest_l2(
    source: torch.Tensor,
    dest: torch.Tensor,
    eps: float = RECIRCULATION_L2_EPS,
) -> torch.Tensor:
    """Paper ``f(z | d) = (||z_d||_2 / ||z||_2) * z`` (eps-safe)."""
    dest_norm = dest.norm(dim=-1, keepdim=True)
    source_norm = source.norm(dim=-1, keepdim=True).clamp_min(eps)
    return source * (dest_norm / source_norm)


def mix_residual(
    dest: torch.Tensor,
    source_prev: torch.Tensor,
    valid: torch.Tensor,
    alpha: float,
    beta: float,
    rescale_source: bool = True,
    eps: float = RECIRCULATION_L2_EPS,
) -> torch.Tensor:
    """Apply ``z_d <- alpha * f(z_s_prev) + beta * z_d`` where ``valid``.

    ``valid`` is a boolean (or 0/1) mask over the token/batch dimension. First
    tokens of a sequence have ``valid=False`` and pass through unchanged.
    """
    if dest.shape != source_prev.shape:
        raise ValueError(
            f"Recirculation mix expects dest and source_prev to share shape, "
            f"got dest={tuple(dest.shape)} source_prev={tuple(source_prev.shape)}"
        )
    if valid.numel() != dest.shape[0]:
        raise ValueError(
            f"Recirculation valid mask length {valid.numel()} does not match "
            f"token dim {dest.shape[0]}")
    source_term = (rescale_source_to_dest_l2(source_prev, dest, eps)
                   if rescale_source else source_prev)
    mixed = dest.mul(beta).add(source_term, alpha=alpha)
    mask = valid.to(dtype=torch.bool).reshape(-1, *([1] * (dest.ndim - 1)))
    return torch.where(mask, mixed, dest)


def apply_recirculation_at_destination(
    dest: torch.Tensor,
    slot_ids: torch.Tensor,
    source_buf: torch.Tensor,
    valid_buf: torch.Tensor,
    alpha: float,
    beta: float,
    rescale_source: bool = True,
    eps: float = RECIRCULATION_L2_EPS,
) -> torch.Tensor:
    """Mix per-token dest residuals using the per-slot previous source residual."""
    prev = source_buf.index_select(0, slot_ids)
    valid = valid_buf.index_select(0, slot_ids)
    return mix_residual(dest,
                        prev,
                        valid,
                        alpha=alpha,
                        beta=beta,
                        rescale_source=rescale_source,
                        eps=eps)


def save_source_residual(
    source: torch.Tensor,
    slot_ids: torch.Tensor,
    source_buf: torch.Tensor,
    valid_buf: torch.Tensor,
) -> None:
    """Store this token's source residual on its request slot for the next step."""
    source_buf.index_copy_(0, slot_ids, source)
    valid_buf.index_fill_(0, slot_ids, True)


def find_decoder_layers(model: nn.Module) -> Optional[nn.ModuleList]:
    """Locate the residual decoder ``layers`` ModuleList on a causal-LM module."""
    candidates = []
    inner = getattr(model, "model", None)
    if inner is not None:
        candidates.append(inner)
        nested = getattr(inner, "model", None)
        if nested is not None:
            candidates.append(nested)
    candidates.append(model)
    for module in candidates:
        layers = getattr(module, "layers", None)
        if isinstance(layers, nn.ModuleList) and len(layers) > 0:
            return layers
    return None


def validate_recirculation_layers(
    num_layers: int,
    destination_layer: int,
    source_layer: int,
) -> None:
    if not (0 <= destination_layer < source_layer < num_layers):
        raise ValueError(
            recirculation_layer_error_message(dest=destination_layer,
                                              source=source_layer,
                                              num_layers=num_layers))


def _is_dense_residual_tensor(tensor: Any) -> bool:
    return isinstance(tensor, torch.Tensor) and not getattr(
        tensor, "is_nested", False)


def residual_stream_from_layer_output(
    output: Any,
    layer: nn.Module,
) -> Optional[torch.Tensor]:
    """Extract the residual stream after a decoder layer.

    Gemma-style layers return the residual stream tensor. Llama/Qwen-style
    layers return ``(hidden, residual)``:

    * Llama fusion (``next_layer_layernorm`` set): ``residual`` is the stream.
    * Qwen-style: the next layer does ``norm(hidden + residual)``, so the
      stream after this layer is ``hidden + residual``.
    """
    if _is_dense_residual_tensor(output):
        return output
    if not (isinstance(output, (tuple, list)) and len(output) >= 2):
        return None
    hidden, residual = output[0], output[1]
    if residual is None and _is_dense_residual_tensor(hidden):
        return hidden
    if not (_is_dense_residual_tensor(hidden)
            and _is_dense_residual_tensor(residual)):
        return None
    if getattr(layer, "next_layer_layernorm", None) is not None:
        return residual
    return hidden + residual


def replace_residual_stream(
    output: Any,
    layer: nn.Module,
    mixed: torch.Tensor,
) -> Any:
    """Write a mixed residual stream back into a decoder-layer output."""
    if _is_dense_residual_tensor(output):
        return mixed
    hidden, residual = output[0], output[1]
    rest = tuple(output[2:])
    next_norm = getattr(layer, "next_layer_layernorm", None)
    if next_norm is not None and _is_dense_residual_tensor(residual):
        new_hidden = next_norm(mixed)
        if isinstance(new_hidden, tuple):
            new_hidden = new_hidden[0]
        return (new_hidden, mixed) + rest
    if _is_dense_residual_tensor(hidden):
        return (torch.zeros_like(hidden), mixed) + rest
    return (mixed, residual) + rest


def expand_slot_ids_from_seq_lens(
    request_slots: Sequence[int],
    seq_lens: Sequence[int],
) -> torch.Tensor:
    """Expand per-request slots to a packed-token slot index tensor."""
    if len(request_slots) != len(seq_lens):
        raise ValueError(
            f"request_slots ({len(request_slots)}) and seq_lens "
            f"({len(seq_lens)}) must have the same batch length")
    if any(int(n) < 0 for n in seq_lens):
        raise ValueError("seq_lens must be non-negative")
    pieces = [
        torch.full((int(n), ), int(slot), dtype=torch.long)
        for slot, n in zip(request_slots, seq_lens)
    ]
    if not pieces:
        return torch.empty(0, dtype=torch.long)
    return torch.cat(pieces, dim=0)


class RecirculationLayerHook:
    """Forward wrapper that mixes after layer ``d`` and stores after layer ``s``."""

    def __init__(
        self,
        layer: nn.Module,
        layer_idx: int,
        manager: "RecirculationManager",
    ):
        self.layer = layer
        self.layer_idx = layer_idx
        self.manager = manager
        self._original_forward = layer.forward

    def __call__(self, *args: Any, **kwargs: Any) -> Any:
        output = self._original_forward(*args, **kwargs)
        return self.manager.after_layer(self.layer_idx, self.layer, output)


def install_recirculation_hooks(
    model: nn.Module,
    manager: "RecirculationManager",
) -> int:
    """Patch decoder-layer ``forward`` methods. Returns the number of layers."""
    layers = find_decoder_layers(model)
    if layers is None:
        raise ValueError(
            "Recirculation requires a residual decoder stack "
            "(model.layers / model.model.layers). This model has no residual "
            "decoder layers.")
    validate_recirculation_layers(len(layers), manager.destination_layer,
                                  manager.source_layer)
    for layer_idx in (manager.destination_layer, manager.source_layer):
        layer = layers[layer_idx]
        if getattr(layer, "_recirculation_hook", None) is not None:
            continue
        hook = RecirculationLayerHook(layer, layer_idx, manager)
        layer.forward = hook
        layer._recirculation_hook = hook
    logger.info(
        f"Recirculation enabled: destination_layer={manager.destination_layer}, "
        f"source_layer={manager.source_layer}, alpha={manager.alpha}, "
        f"beta={manager.beta}, rescale_source={manager.rescale_source}")
    return len(layers)


if TYPE_CHECKING:
    from tensorrt_llm._torch.pyexecutor.recirculation_manager import \
        RecirculationManager
