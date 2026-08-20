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

import pytest
import torch

from tensorrt_llm._torch.modules.recirculation import (
    apply_recirculation_at_destination, effective_beta,
    expand_slot_ids_from_seq_lens, find_decoder_layers,
    install_recirculation_hooks, mix_residual,
    recirculation_layer_error_message, replace_residual_stream,
    replace_residual_stream_in_layer_input, residual_stream_from_layer_input,
    residual_stream_from_layer_output, rescale_source_to_dest_l2,
    save_source_residual)
from tensorrt_llm._torch.pyexecutor.recirculation_manager import (
    RecirculationManager)

pytestmark = pytest.mark.cpu_only


def test_rescale_source_to_dest_l2_known_vectors():
    dest = torch.tensor([[3.0, 4.0]])  # L2 = 5
    source = torch.tensor([[1.0, 0.0]])  # L2 = 1
    scaled = rescale_source_to_dest_l2(source, dest)
    torch.testing.assert_close(scaled, torch.tensor([[5.0, 0.0]]))


def test_rescale_is_eps_safe_for_zero_source():
    dest = torch.tensor([[1.0, 2.0]])
    source = torch.zeros_like(dest)
    scaled = rescale_source_to_dest_l2(source, dest, eps=1e-6)
    assert torch.isfinite(scaled).all()
    torch.testing.assert_close(scaled, source)


def test_mix_convex_alpha_beta_and_independent_beta():
    dest = torch.tensor([[2.0, 0.0]])
    source = torch.tensor([[0.0, 4.0]])
    valid = torch.tensor([True])
    # No rescale: 0.25 * source + 0.75 * dest
    mixed = mix_residual(dest,
                         source,
                         valid,
                         alpha=0.25,
                         beta=0.75,
                         rescale_source=False)
    torch.testing.assert_close(mixed, torch.tensor([[1.5, 1.0]]))

    # Paper-style independent beta=1 (keep dest, add scaled source)
    mixed_beta1 = mix_residual(dest,
                               source,
                               valid,
                               alpha=0.5,
                               beta=1.0,
                               rescale_source=False)
    torch.testing.assert_close(mixed_beta1, torch.tensor([[2.0, 2.0]]))
    assert effective_beta(0.15, None) == pytest.approx(0.85)
    assert effective_beta(0.15, 1.0) == pytest.approx(1.0)


def test_first_token_is_noop_second_token_mixes():
    hidden = 4
    source_buf = torch.zeros(2, hidden)
    valid_buf = torch.zeros(2, dtype=torch.bool)
    dest0 = torch.arange(hidden, dtype=torch.float32).unsqueeze(0)
    slot0 = torch.tensor([0])

    out0 = apply_recirculation_at_destination(dest0,
                                              slot0,
                                              source_buf,
                                              valid_buf,
                                              alpha=0.5,
                                              beta=0.5,
                                              rescale_source=False)
    torch.testing.assert_close(out0, dest0)

    source0 = torch.ones(1, hidden)
    save_source_residual(source0, slot0, source_buf, valid_buf)
    assert bool(valid_buf[0])

    dest1 = torch.full((1, hidden), 3.0)
    out1 = apply_recirculation_at_destination(dest1,
                                              slot0,
                                              source_buf,
                                              valid_buf,
                                              alpha=0.5,
                                              beta=0.5,
                                              rescale_source=False)
    torch.testing.assert_close(out1, 0.5 * source0 + 0.5 * dest1)


def test_per_slot_isolation_in_packed_batch():
    hidden = 3
    source_buf = torch.zeros(4, hidden)
    valid_buf = torch.zeros(4, dtype=torch.bool)
    # Slot 1 already has a previous source residual; slot 2 is warmup.
    source_buf[1] = torch.tensor([10.0, 0.0, 0.0])
    valid_buf[1] = True
    dest = torch.tensor([
        [1.0, 1.0, 1.0],
        [2.0, 2.0, 2.0],
    ])
    slots = torch.tensor([1, 2])
    mixed = apply_recirculation_at_destination(dest,
                                               slots,
                                               source_buf,
                                               valid_buf,
                                               alpha=1.0,
                                               beta=0.0,
                                               rescale_source=False)
    torch.testing.assert_close(mixed[0], source_buf[1])
    torch.testing.assert_close(mixed[1], dest[1])


def test_expand_slot_ids_indexes_by_request_not_packed_position():
    slots = expand_slot_ids_from_seq_lens([7, 3], [2, 1])
    torch.testing.assert_close(slots, torch.tensor([7, 7, 3]))


def _mix_dest_input(manager, layer, dest):
    args, kwargs = manager.mix_destination_input(layer, layer.forward, (dest, ),
                                                 {})
    return args[0]


def test_manager_first_token_warmup_then_mix_and_slot_reuse():
    manager = RecirculationManager(
        hidden_size=2,
        max_num_sequences=2,
        max_num_tokens=4,
        destination_layer=0,
        source_layer=1,
        alpha=1.0,
        beta=0.0,
        rescale_source=False,
        dtype=torch.float32,
        device=torch.device("cpu"),
    )
    dest_layer = torch.nn.Identity()
    dest_layer.next_layer_layernorm = None

    manager.num_tokens = 1
    manager.slot_ids[0] = 0
    first = _mix_dest_input(manager, dest_layer, torch.tensor([[1.0, 2.0]]))
    torch.testing.assert_close(first, torch.tensor([[1.0, 2.0]]))

    manager.save_source_output(dest_layer, torch.tensor([[4.0, 0.0]]))
    second = _mix_dest_input(manager, dest_layer, torch.tensor([[9.0, 9.0]]))
    torch.testing.assert_close(second, torch.tensor([[4.0, 0.0]]))

    class _Req:
        def __init__(self, request_id, slot):
            self.request_id = request_id
            self.py_seq_slot = slot

    manager._known_request_ids.add(11)
    manager.free_resources(_Req(11, 0))
    assert not bool(manager.valid_buf[0])
    third = _mix_dest_input(manager, dest_layer, torch.tensor([[5.0, 6.0]]))
    torch.testing.assert_close(third, torch.tensor([[5.0, 6.0]]))


def test_padded_tokens_do_not_overwrite_source_slot():
    manager = RecirculationManager(
        hidden_size=2,
        max_num_sequences=2,
        max_num_tokens=4,
        destination_layer=0,
        source_layer=1,
        alpha=1.0,
        beta=0.0,
        rescale_source=False,
        dtype=torch.float32,
        device=torch.device("cpu"),
    )
    layer = torch.nn.Identity()
    manager.num_tokens = 1
    manager.slot_ids[0] = 0
    padded = torch.tensor([[1.0, 2.0], [99.0, 99.0]])
    manager.save_source_output(layer, padded)
    torch.testing.assert_close(manager.source_buf[0],
                               torch.tensor([1.0, 2.0]))
    dest = _mix_dest_input(manager, layer, torch.tensor([[3.0, 4.0]]))
    torch.testing.assert_close(dest, torch.tensor([[1.0, 2.0]]))


def test_residual_stream_tensor_and_qwen_tuple():
    layer = torch.nn.Identity()
    hidden = torch.tensor([[1.0, 2.0]])
    torch.testing.assert_close(residual_stream_from_layer_output(hidden, layer),
                               hidden)
    mixed = torch.tensor([[3.0, 4.0]])
    torch.testing.assert_close(replace_residual_stream(hidden, layer, mixed),
                               mixed)

    residual = torch.tensor([[0.5, 0.5]])
    stream = residual_stream_from_layer_output((hidden, residual), layer)
    torch.testing.assert_close(stream, hidden + residual)
    replaced = replace_residual_stream((hidden, residual), layer, mixed)
    torch.testing.assert_close(replaced[0], torch.zeros_like(hidden))
    torch.testing.assert_close(replaced[1], mixed)

    torch.testing.assert_close(
        residual_stream_from_layer_input(layer, hidden, None), hidden)
    torch.testing.assert_close(
        residual_stream_from_layer_input(layer, hidden, residual),
        hidden + residual)
    args, kwargs = replace_residual_stream_in_layer_input(
        layer.forward, (hidden, ), {}, layer, mixed)
    torch.testing.assert_close(args[0], mixed)
    assert kwargs == {}


def test_install_hooks_only_on_destination_and_source():
    class _Block(torch.nn.Module):
        def forward(self, x):
            return x

    class _Model(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.layers = torch.nn.ModuleList([_Block() for _ in range(4)])

    model = _Model()
    manager = RecirculationManager(
        hidden_size=2,
        max_num_sequences=1,
        max_num_tokens=2,
        destination_layer=1,
        source_layer=3,
        alpha=0.15,
        beta=0.85,
        rescale_source=True,
        dtype=torch.float32,
        device=torch.device("cpu"),
    )
    assert find_decoder_layers(model) is model.layers
    n = install_recirculation_hooks(model, manager)
    assert n == 4
    assert getattr(model.layers[1], "_recirculation_hook", None) is not None
    assert getattr(model.layers[3], "_recirculation_hook", None) is not None
    assert getattr(model.layers[0], "_recirculation_hook", None) is None
    assert getattr(model.layers[2], "_recirculation_hook", None) is None


def test_hook_mixes_dest_input_not_same_token_output():
    """Token t source output -> token t+1 dest input; dest layer sees the mix."""

    class _Dest(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.seen = None

        def forward(self, hidden_states):
            self.seen = hidden_states.detach().clone()
            return hidden_states + 10.0

    class _Src(torch.nn.Module):
        def forward(self, hidden_states):
            return hidden_states * 2.0

    class _Passthrough(torch.nn.Module):
        def forward(self, hidden_states):
            return hidden_states

    class _Model(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.layers = torch.nn.ModuleList(
                [_Passthrough(), _Dest(), _Passthrough(), _Src()])

    model = _Model()
    manager = RecirculationManager(
        hidden_size=2,
        max_num_sequences=1,
        max_num_tokens=2,
        destination_layer=1,
        source_layer=3,
        alpha=1.0,
        beta=0.0,
        rescale_source=False,
        dtype=torch.float32,
        device=torch.device("cpu"),
    )
    install_recirculation_hooks(model, manager)
    manager.num_tokens = 1
    manager.slot_ids[0] = 0

    token0 = torch.tensor([[1.0, 2.0]])
    dest_out0 = model.layers[1](token0)
    torch.testing.assert_close(model.layers[1].seen, token0)
    torch.testing.assert_close(dest_out0, token0 + 10.0)
    source_out0 = model.layers[3](dest_out0)
    torch.testing.assert_close(source_out0, (token0 + 10.0) * 2.0)
    torch.testing.assert_close(manager.source_buf[0], source_out0[0])

    token1 = torch.tensor([[9.0, 9.0]])
    dest_out1 = model.layers[1](token1)
    torch.testing.assert_close(model.layers[1].seen, source_out0)
    torch.testing.assert_close(dest_out1, source_out0 + 10.0)


def test_missing_layers_error_lists_gemma_examples():
    msg = recirculation_layer_error_message(enabled_without_layers=True)
    assert "source_layer" in msg
    assert "Gemma3 1B" in msg
    assert "Qwen" not in msg or "do not apply silently" in msg
