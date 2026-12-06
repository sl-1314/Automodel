# Copyright (c) 2026, NVIDIA CORPORATION. All rights reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""Distributed-parallelization registration for Qwen3.8-Flash-Next."""

from __future__ import annotations

from torch import nn
from torch.distributed.device_mesh import DeviceMesh

from nemo_automodel.components.distributed import ModelParallelizer


class Qwen3_8_FlashNextModelParallelizer(ModelParallelizer):
    """Apply dense FSDP2 for Qwen3.8-Flash-Next / Qwen4 checkpoints (including PLE owner-sharding)."""

    def _apply(self, model: nn.Module, device_mesh: DeviceMesh, **kwargs) -> nn.Module:
        """Apply dense FSDP2 when ``ep_size == 1``, delegating PLE DTensor binding to ``ModelParallelizer``."""
        return super()._apply(model, device_mesh, **kwargs)


PARALLELIZER = Qwen3_8_FlashNextModelParallelizer()

__all__ = ["PARALLELIZER"]
