"""
AWQ: Activation-aware Weight Quantization

Implementation based on: https://arxiv.org/abs/2306.00978

Key ideas:
1. Not all weights are equally important - some channels are more salient
2. Protect salient weights by scaling them up before quantization
3. Find optimal per-channel scaling factors using calibration data
"""

import torch
import torch.nn as nn
from typing import List, Optional, Dict, Tuple
import copy


class AWQQuantizer:
    """
    AWQ quantizer for transformer models.

    Finds optimal per-channel scaling factors that minimize quantization
    error for salient weight channels (determined by activation magnitude).
    """

    def __init__(
        self,
        bits: int = 4,
        group_size: int = 128,
        zero_point: bool = True,
        n_grid: int = 20,
        max_seq_len: int = 512,
    ):
        """
        Args:
            bits: Number of bits for quantization
            group_size: Size of quantization groups
            zero_point: Use asymmetric quantization with zero point
            n_grid: Grid search resolution for optimal scales
            max_seq_len: Maximum sequence length for calibration
        """
        self.bits = bits
        self.group_size = group_size
        self.zero_point = zero_point
        self.n_grid = n_grid
        self.max_seq_len = max_seq_len

        if zero_point:
            self.qmin = 0
            self.qmax = 2 ** bits - 1
        else:
            self.qmin = -(2 ** (bits - 1))
            self.qmax = 2 ** (bits - 1) - 1

    def quantize(
        self,
        model: nn.Module,
        calibration_data: List[torch.Tensor],
        layer_names: Optional[List[str]] = None,
    ) -> nn.Module:
        """
        Quantize model using AWQ algorithm.

        Args:
            model: Model to quantize
            calibration_data: List of input tensors for calibration
            layer_names: Specific layers to quantize (None = all Linear)

        Returns:
            Quantized model
        """
        model = copy.deepcopy(model)
        model.eval()

        # Collect layers to quantize
        layers_to_quantize = self._collect_layers(model, layer_names)

        # Process each layer
        for name, layer in layers_to_quantize.items():
            print(f"Quantizing layer: {name}")

            # Compute activation scales from calibration data
            act_scales = self._compute_activation_scales(model, layer, name, calibration_data)

            # Find optimal weight scales
            weight_scales = self._search_optimal_scales(layer.weight.data, act_scales)

            # Apply scaling and quantize
            q_weight, scales, zeros = self._quantize_with_scaling(
                layer.weight.data, weight_scales
            )

            # Replace layer with quantized version
            self._replace_layer(model, name, layer, q_weight, scales, zeros, weight_scales)

        return model

    def _collect_layers(
        self,
        model: nn.Module,
        layer_names: Optional[List[str]],
    ) -> Dict[str, nn.Linear]:
        """Collect Linear layers to quantize."""
        layers = {}
        for name, module in model.named_modules():
            if isinstance(module, nn.Linear):
                if layer_names is None or name in layer_names:
                    layers[name] = module
        return layers

    def _compute_activation_scales(
        self,
        model: nn.Module,
        layer: nn.Linear,
        layer_name: str,
        calibration_data: List[torch.Tensor],
    ) -> torch.Tensor:
        """
        Compute per-channel activation scales.

        Returns the average absolute activation magnitude per input channel,
        which indicates the importance/salience of each weight column.
        """
        device = layer.weight.device
        act_sum = torch.zeros(layer.in_features, device=device)
        nsamples = 0

        # Hook to capture layer inputs
        inputs = []
        def hook_fn(module, inp, out):
            inputs.append(inp[0].detach())

        handle = layer.register_forward_hook(hook_fn)

        # Run calibration data through model
        with torch.no_grad():
            for batch in calibration_data:
                batch = batch.to(device)
                if batch.shape[1] > self.max_seq_len:
                    batch = batch[:, :self.max_seq_len]
                model(batch)

        handle.remove()

        # Compute mean absolute activation per channel
        for inp in inputs:
            inp = inp.view(-1, inp.shape[-1])
            act_sum += inp.abs().sum(dim=0)
            nsamples += inp.shape[0]

        act_scales = act_sum / nsamples

        return act_scales

    def _search_optimal_scales(
        self,
        weight: torch.Tensor,
        act_scales: torch.Tensor,
    ) -> torch.Tensor:
        """
        Search for optimal per-channel scaling factors.

        The idea is to scale up salient channels before quantization
        and scale down during dequantization to preserve precision.

        We search over a grid of scaling factors and pick the one
        that minimizes quantization error.
        """
        device = weight.device
        out_features, in_features = weight.shape

        # Normalize activation scales
        act_scales = act_scales / act_scales.max()

        # Initialize best scales
        best_scales = torch.ones(in_features, device=device)
        best_error = float('inf')

        # Grid search over different scaling strengths
        for ratio in torch.linspace(0, 1, self.n_grid):
            # Compute scales: salient channels get scaled up
            # scales = act_scales ^ ratio
            scales = act_scales.pow(ratio).clamp(min=1e-4)

            # Apply scaling to weights
            w_scaled = weight * scales.unsqueeze(0)

            # Simulate quantization
            w_q = self._pseudo_quantize(w_scaled)

            # Undo scaling
            w_dq = w_q / scales.unsqueeze(0)

            # Compute error
            error = (weight - w_dq).pow(2).sum().item()

            if error < best_error:
                best_error = error
                best_scales = scales.clone()

        return best_scales

    def _pseudo_quantize(self, weight: torch.Tensor) -> torch.Tensor:
        """Simulate quantization by quantizing and immediately dequantizing."""
        out_features, in_features = weight.shape

        # Group-wise quantization
        if self.group_size == -1:
            group_size = in_features
        else:
            group_size = self.group_size

        num_groups = (in_features + group_size - 1) // group_size

        # Pad if needed
        padded_in = num_groups * group_size
        if padded_in > in_features:
            weight = torch.nn.functional.pad(weight, (0, padded_in - in_features))

        # Reshape for group quantization
        w_grouped = weight.view(out_features, num_groups, group_size)

        # Compute scale and zero per group
        w_min = w_grouped.min(dim=2, keepdim=True)[0]
        w_max = w_grouped.max(dim=2, keepdim=True)[0]

        if self.zero_point:
            scale = (w_max - w_min) / (self.qmax - self.qmin)
            scale = scale.clamp(min=1e-8)
            zero = self.qmin - w_min / scale
        else:
            max_abs = torch.max(w_max.abs(), w_min.abs())
            scale = max_abs / self.qmax
            scale = scale.clamp(min=1e-8)
            zero = torch.zeros_like(scale)

        # Quantize and dequantize
        w_q = (w_grouped / scale + zero).round().clamp(self.qmin, self.qmax)
        w_dq = (w_q - zero) * scale

        # Reshape back
        w_dq = w_dq.view(out_features, -1)[:, :in_features]

        return w_dq

    def _quantize_with_scaling(
        self,
        weight: torch.Tensor,
        weight_scales: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Quantize weights with AWQ scaling applied.
        """
        out_features, in_features = weight.shape
        device = weight.device

        # Apply scaling
        w_scaled = weight * weight_scales.unsqueeze(0)

        # Group-wise quantization
        if self.group_size == -1:
            group_size = in_features
        else:
            group_size = self.group_size

        num_groups = (in_features + group_size - 1) // group_size

        # Pad if needed
        padded_in = num_groups * group_size
        if padded_in > in_features:
            w_scaled = torch.nn.functional.pad(w_scaled, (0, padded_in - in_features))

        # Reshape for group quantization
        w_grouped = w_scaled.view(out_features, num_groups, group_size)

        # Compute scale and zero per group
        w_min = w_grouped.min(dim=2)[0]
        w_max = w_grouped.max(dim=2)[0]

        if self.zero_point:
            scales = (w_max - w_min) / (self.qmax - self.qmin)
            scales = scales.clamp(min=1e-8)
            zeros = self.qmin - w_min / scales
        else:
            max_abs = torch.max(w_max.abs(), w_min.abs())
            scales = max_abs / self.qmax
            scales = scales.clamp(min=1e-8)
            zeros = torch.zeros_like(scales)

        # Quantize
        q_weight = torch.zeros(out_features, in_features, dtype=torch.int8, device=device)
        for g in range(num_groups):
            start = g * group_size
            end = min(start + group_size, in_features)

            w_g = w_scaled[:, start:end]
            s = scales[:, g:g+1]
            z = zeros[:, g:g+1]

            q_weight[:, start:end] = (w_g / s + z).round().clamp(self.qmin, self.qmax).to(torch.int8)

        return q_weight, scales, zeros

    def _replace_layer(
        self,
        model: nn.Module,
        name: str,
        layer: nn.Linear,
        q_weight: torch.Tensor,
        scales: torch.Tensor,
        zeros: torch.Tensor,
        weight_scales: torch.Tensor,
    ):
        """Replace float layer with AWQ quantized layer."""
        parent_name = ".".join(name.split(".")[:-1])
        child_name = name.split(".")[-1]

        if parent_name:
            parent = model.get_submodule(parent_name)
        else:
            parent = model

        q_layer = AWQLinear(
            layer.in_features,
            layer.out_features,
            bias=layer.bias is not None,
            bits=self.bits,
            group_size=self.group_size,
        )

        q_layer.weight_quantized = q_weight
        q_layer.scales = scales
        q_layer.zeros = zeros
        q_layer.weight_scales = weight_scales  # AWQ-specific: per-channel scales
        if layer.bias is not None:
            q_layer.bias = layer.bias.data.clone()

        setattr(parent, child_name, q_layer)


class AWQLinear(nn.Module):
    """Linear layer quantized with AWQ."""

    def __init__(
        self,
        in_features: int,
        out_features: int,
        bias: bool = True,
        bits: int = 4,
        group_size: int = 128,
    ):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.bits = bits
        self.group_size = group_size if group_size != -1 else in_features
        self.num_groups = (in_features + self.group_size - 1) // self.group_size

        self.register_buffer("weight_quantized", torch.zeros(out_features, in_features, dtype=torch.int8))
        self.register_buffer("scales", torch.ones(out_features, self.num_groups))
        self.register_buffer("zeros", torch.zeros(out_features, self.num_groups))
        self.register_buffer("weight_scales", torch.ones(in_features))  # AWQ per-channel scales

        if bias:
            self.register_buffer("bias", torch.zeros(out_features))
        else:
            self.register_buffer("bias", None)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Dequantize weights
        weight = self._dequantize()
        return nn.functional.linear(x, weight, self.bias)

    def _dequantize(self) -> torch.Tensor:
        """Dequantize weights with AWQ scaling."""
        weight = torch.zeros(self.out_features, self.in_features, device=self.scales.device)

        for g in range(self.num_groups):
            start = g * self.group_size
            end = min(start + self.group_size, self.in_features)

            q = self.weight_quantized[:, start:end].float()
            s = self.scales[:, g:g+1]
            z = self.zeros[:, g:g+1]

            weight[:, start:end] = (q - z) * s

        # Undo AWQ scaling
        weight = weight / self.weight_scales.unsqueeze(0)

        return weight
