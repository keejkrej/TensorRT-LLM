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

Cross-time residual feedback only: token ``t``'s source-layer *output* is
mixed into token ``t+1``'s destination-layer *input*, then destination layer
``d`` runs on the mixed residual. This is not a same-token deep-to-shallow
patch inside one forward.

    dest = alpha * (source * ||dest|| / ||source||) + beta * dest

``beta`` defaults to ``1 - alpha``. First token of a sequence is warmup
(empty buffer, no mix). Source-layer output is stored after that layer runs.
"""

from __future__ import annotations

import inspect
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
_HIDDEN_ARG_NAMES = ("hidden_states", "hidden", "x")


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
    """``f(z | d) = (||z_d||_2 / ||z||_2) * z`` (eps-safe)."""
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
    """Apply ``dest = alpha * f(source_prev) + beta * dest`` where ``valid``.

    ``valid`` is a boolean (or 0/1) mask over the token/batch dimension. First
    tokens of a sequence have ``valid=False`` (empty buffer) and pass through.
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
    """Mix dest-layer *input* residuals with the per-slot previous source output."""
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
    """Store this token's source-layer output on its request slot for token t+1."""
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
    return (isinstance(tensor, torch.Tensor)
            and tensor.is_floating_point()
            and not getattr(tensor, "is_nested", False))


def _forward_param_names(original_forward: Any) -> Tuple[str, ...]:
    try:
        names = []
        for name, _param in inspect.signature(original_forward).parameters.items():
            if name == "self":
                continue
            names.append(name)
        return tuple(names)
    except (TypeError, ValueError):
        return ()


def _set_call_value(args: list, kwargs: dict, kind: str, key: Any,
                    value: Any) -> None:
    if kind == "arg":
        args[key] = value
    elif kind == "kw":
        kwargs[key] = value


def locate_layer_residual_input(
    original_forward: Any,
    args: Sequence[Any],
    kwargs: Mapping[str, Any],
) -> Optional[Tuple[Any, ...]]:
    """Find the residual-stream tensor sitting at a decoder-layer input.

    Returns ``(hidden_kind, hidden_key, hidden, residual_kind, residual_key,
    residual)`` or ``None``. ``*_kind`` is ``"arg"`` or ``"kw"``.
    """
    hidden_kind = hidden_key = hidden = None
    residual_kind = residual_key = residual = None
    params = _forward_param_names(original_forward)

    for name in _HIDDEN_ARG_NAMES:
        value = kwargs.get(name)
        if _is_dense_residual_tensor(value):
            hidden_kind, hidden_key, hidden = "kw", name, value
            break
    if "residual" in kwargs:
        residual_kind, residual_key, residual = "kw", "residual", kwargs[
            "residual"]

    for i, value in enumerate(args):
        name = params[i] if i < len(params) else None
        if name == "residual" and residual_kind is None:
            residual_kind, residual_key, residual = "arg", i, value
            continue
        if hidden is None and _is_dense_residual_tensor(value) and name not in (
                "position_ids", "attn_metadata", "residual"):
            hidden_kind, hidden_key, hidden = "arg", i, value

    if hidden is None:
        for i, value in enumerate(args):
            if _is_dense_residual_tensor(value):
                hidden_kind, hidden_key, hidden = "arg", i, value
                break
    if hidden is None:
        return None
    return (hidden_kind, hidden_key, hidden, residual_kind, residual_key,
            residual)


def residual_stream_from_layer_input(
    layer: nn.Module,
    hidden: torch.Tensor,
    residual: Any,
) -> torch.Tensor:
    """Residual stream sitting at a decoder layer *before* it runs."""
    if residual is None or not _is_dense_residual_tensor(residual):
        return hidden
    # Llama fusion: previous layer already applied this layer's input LN.
    # ``residual`` is the stream; ``hidden`` is the already-normed copy.
    if getattr(layer, "skip_input_layernorm", False):
        return residual
    return hidden + residual


def replace_residual_stream_in_layer_input(
    original_forward: Any,
    args: Sequence[Any],
    kwargs: Mapping[str, Any],
    layer: nn.Module,
    mixed: torch.Tensor,
) -> Tuple[tuple, dict]:
    """Write a mixed residual into the destination-layer call arguments."""
    located = locate_layer_residual_input(original_forward, args, kwargs)
    if located is None:
        return tuple(args), dict(kwargs)
    hidden_kind, hidden_key, hidden, residual_kind, residual_key, residual = located
    new_args = list(args)
    new_kwargs = dict(kwargs)
    if residual is None or not _is_dense_residual_tensor(residual):
        _set_call_value(new_args, new_kwargs, hidden_kind, hidden_key, mixed)
        return tuple(new_args), new_kwargs
    if getattr(layer, "skip_input_layernorm", False):
        if residual_kind is not None:
            _set_call_value(new_args, new_kwargs, residual_kind, residual_key,
                            mixed)
        input_ln = getattr(layer, "input_layernorm", None)
        if input_ln is not None:
            new_hidden = input_ln(mixed)
            if isinstance(new_hidden, tuple):
                new_hidden = new_hidden[0]
            _set_call_value(new_args, new_kwargs, hidden_kind, hidden_key,
                            new_hidden)
        return tuple(new_args), new_kwargs
    # Qwen-style: next ``input_layernorm(hidden, residual)`` is ``norm(h+r)``.
    _set_call_value(new_args, new_kwargs, hidden_kind, hidden_key,
                    torch.zeros_like(hidden))
    if residual_kind is not None:
        _set_call_value(new_args, new_kwargs, residual_kind, residual_key,
                        mixed)
    else:
        new_kwargs["residual"] = mixed
    return tuple(new_args), new_kwargs


def residual_stream_from_layer_output(
    output: Any,
    layer: nn.Module,
) -> Optional[torch.Tensor]:
    """Extract the residual stream after a decoder layer (source capture).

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
    """Mix at dest-layer *input* (token t+1); store source-layer *output* (token t)."""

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
        if self.layer_idx == self.manager.destination_layer:
            args, kwargs = self.manager.mix_destination_input(
                self.layer, self._original_forward, args, kwargs)
        output = self._original_forward(*args, **kwargs)
        if self.layer_idx == self.manager.source_layer:
            self.manager.save_source_output(self.layer, output)
        return output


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
        f"Recirculation enabled: destination_layer={manager.destination_layer} "
        f"(mix at layer input), source_layer={manager.source_layer} "
        f"(store layer output), alpha={manager.alpha}, beta={manager.beta}, "
        f"rescale_source={manager.rescale_source}")
    return len(layers)


if TYPE_CHECKING:
    from tensorrt_llm._torch.pyexecutor.recirculation_manager import \
        RecirculationManager
