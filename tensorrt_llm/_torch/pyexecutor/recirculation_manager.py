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

"""Per-request Recirculation residual state (training-free, arXiv:2608.17981)."""

from __future__ import annotations

from typing import Any, List, Optional

import torch

from tensorrt_llm._torch.modules.recirculation import (
    apply_recirculation_at_destination, expand_slot_ids_from_seq_lens,
    locate_layer_residual_input, replace_residual_stream_in_layer_input,
    residual_stream_from_layer_input, residual_stream_from_layer_output,
    save_source_residual)
from tensorrt_llm._torch.pyexecutor.llm_request import LlmRequest
from tensorrt_llm._torch.pyexecutor.resource_manager import BaseResourceManager
from tensorrt_llm._torch.pyexecutor.scheduler import ScheduledRequests
from tensorrt_llm._utils import prefer_pinned
from tensorrt_llm.logger import logger


def _request_token_count(request: LlmRequest) -> int:
    if request.is_context_init_state:
        return max(int(request.context_chunk_size), 0)
    draft = request.num_draft_tokens if request.has_draft_tokens() else 0
    return 1 + int(draft)


class RecirculationManager(BaseResourceManager):
    """Slot-indexed last-source residual, aligned with ``py_seq_slot``.

    State is per request/slot, not a global token buffer, so inflight batching
    and slot reuse stay correct. ``prepare_resources`` writes a packed
    token-to-slot index used by the decoder-layer hooks.
    """

    def __init__(
        self,
        *,
        hidden_size: int,
        max_num_sequences: int,
        max_num_tokens: int,
        destination_layer: int,
        source_layer: int,
        alpha: float,
        beta: float,
        rescale_source: bool,
        dtype: torch.dtype,
        device: Optional[torch.device] = None,
    ):
        if hidden_size <= 0:
            raise ValueError("hidden_size must be positive")
        if max_num_sequences <= 0:
            raise ValueError("max_num_sequences must be positive")
        if max_num_tokens <= 0:
            raise ValueError("max_num_tokens must be positive")
        self.hidden_size = hidden_size
        self.max_num_sequences = max_num_sequences
        self.max_num_tokens = max_num_tokens
        self.destination_layer = destination_layer
        self.source_layer = source_layer
        self.alpha = float(alpha)
        self.beta = float(beta)
        self.rescale_source = bool(rescale_source)
        self.device = device or torch.device("cuda" if torch.cuda.is_available()
                                             else "cpu")
        self.dtype = dtype
        self.source_buf = torch.zeros((max_num_sequences, hidden_size),
                                      dtype=dtype,
                                      device=self.device)
        self.valid_buf = torch.zeros((max_num_sequences, ),
                                     dtype=torch.bool,
                                     device=self.device)
        self.slot_ids = torch.zeros((max_num_tokens, ),
                                    dtype=torch.long,
                                    device=self.device)
        pin_memory = bool(prefer_pinned())
        try:
            self._slot_ids_cpu = torch.zeros((max_num_tokens, ),
                                             dtype=torch.long,
                                             pin_memory=pin_memory)
        except (RuntimeError, TypeError):
            self._slot_ids_cpu = torch.zeros((max_num_tokens, ),
                                             dtype=torch.long)
        self.num_tokens = 0
        self._known_request_ids: set[int] = set()
        self._warned_multi_token = False

    def get_max_resource_count(self) -> int:
        return self.max_num_sequences

    def get_needed_resource_to_completion(self, request: LlmRequest) -> int:
        # Slots are shared with SeqSlotManager; do not double-count capacity.
        return 0

    def add_dummy_requests(self, request_ids: List[int]):
        for request_id in request_ids:
            self._known_request_ids.add(int(request_id))

    def prepare_resources(self, scheduled_batch: ScheduledRequests):
        token_idx = 0
        for request in scheduled_batch.all_requests():
            slot = request.py_seq_slot
            if slot is None:
                continue
            slot = int(slot)
            if slot < 0 or slot >= self.max_num_sequences:
                raise RuntimeError(
                    f"Recirculation slot {slot} is outside "
                    f"[0, {self.max_num_sequences}) for request "
                    f"{request.request_id}")
            request_id = int(request.request_id)
            if request_id not in self._known_request_ids:
                self.valid_buf[slot] = False
                self.source_buf[slot].zero_()
                self._known_request_ids.add(request_id)
            n_tokens = _request_token_count(request)
            if token_idx + n_tokens > self.max_num_tokens:
                raise RuntimeError(
                    "Recirculation packed-token index exceeded max_num_tokens "
                    f"{self.max_num_tokens}")
            self._slot_ids_cpu[token_idx:token_idx + n_tokens] = slot
            token_idx += n_tokens
            if n_tokens > 1 and not self._warned_multi_token:
                logger.warning(
                    "Recirculation saw more than one token for a request in a "
                    "single forward. Serial prefill should schedule one "
                    "context token per request per iteration; extra tokens "
                    "share the previous-step source residual.")
                self._warned_multi_token = True
        self.num_tokens = token_idx
        if token_idx > 0:
            self.slot_ids[:token_idx].copy_(self._slot_ids_cpu[:token_idx],
                                            non_blocking=True)

    def free_resources(self, request: LlmRequest):
        request_id = int(request.request_id)
        self._known_request_ids.discard(request_id)
        slot = request.py_seq_slot
        if slot is None:
            return
        slot = int(slot)
        if 0 <= slot < self.max_num_sequences:
            self.valid_buf[slot] = False
            self.source_buf[slot].zero_()

    def packed_slot_ids(self, num_tokens: int) -> torch.Tensor:
        if num_tokens < 0 or num_tokens > self.max_num_tokens:
            raise ValueError(
                f"num_tokens {num_tokens} is outside [0, {self.max_num_tokens}]"
            )
        return self.slot_ids[:num_tokens]

    def _real_packed_stream(
            self, stream: torch.Tensor) -> Optional[tuple[torch.Tensor, torch.Tensor]]:
        if stream.ndim == 1:
            stream = stream.unsqueeze(0)
        # Packed decoder activations are [num_tokens, hidden] (or [T, ..., H]).
        # CUDA-graph dummy tokens may trail the real packed prefix; never mix
        # or store those extras (they would alias the last real slot).
        num_tokens = stream.shape[0]
        real_tokens = min(num_tokens, self.num_tokens)
        if real_tokens <= 0:
            return None
        slots = self.packed_slot_ids(real_tokens)
        return stream, slots

    def mix_destination_input(
        self,
        layer: Any,
        original_forward: Any,
        args: tuple,
        kwargs: dict,
    ) -> tuple[tuple, dict]:
        """Mix token-t source output into token-t+1 dest-layer *input*."""
        located = locate_layer_residual_input(original_forward, args, kwargs)
        if located is None:
            return args, kwargs
        hidden = located[2]
        residual = located[5]
        stream = residual_stream_from_layer_input(layer, hidden, residual)
        packed = self._real_packed_stream(stream)
        if packed is None:
            return args, kwargs
        stream, slots = packed
        real_tokens = slots.numel()
        work = stream[:real_tokens]
        mixed_head = apply_recirculation_at_destination(
            work.reshape(real_tokens, -1),
            slots,
            self.source_buf,
            self.valid_buf,
            alpha=self.alpha,
            beta=self.beta,
            rescale_source=self.rescale_source,
        ).reshape_as(work)
        if real_tokens == stream.shape[0]:
            mixed = mixed_head
        else:
            mixed = stream.clone()
            mixed[:real_tokens] = mixed_head
        return replace_residual_stream_in_layer_input(original_forward, args,
                                                      kwargs, layer, mixed)

    def save_source_output(self, layer: Any, output: Any) -> Any:
        """Store source-layer *output* for the next token of each sequence."""
        stream = residual_stream_from_layer_output(output, layer)
        if stream is None:
            return output
        packed = self._real_packed_stream(stream)
        if packed is None:
            return output
        stream, slots = packed
        real_tokens = slots.numel()
        save_source_residual(stream[:real_tokens].reshape(real_tokens, -1),
                             slots, self.source_buf, self.valid_buf)
        return output


def expand_slots_for_tests(request_slots: List[int],
                           seq_lens: List[int]) -> torch.Tensor:
    """Test helper kept next to the manager for packed IFB indexing."""
    return expand_slot_ids_from_seq_lens(request_slots, seq_lens)
