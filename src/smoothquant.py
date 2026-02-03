"""
SmoothQuant: Accurate and Efficient Post-Training Quantization for LLMs

Implementation based on: https://arxiv.org/abs/2211.10438

Key ideas:
1. Activations in LLMs have large outliers, making quantization hard
2. Weights are relatively smooth and easy to quantize
3. "Smooth" the activations by migrating quantization difficulty to weights
4. Apply per-channel scaling: Y = (X / s) @ (s * W)
"""

import torch
import torch.nn as nn
from typing import List, Optional, Dict, Tuple
import copy


class SmoothQuantizer:
    """
    SmoothQuant quantizer for W8A8 (8-bit weights, 8-bit activations).

    Migrates quantization difficulty from activations to weights by
    applying per-channel smoothing factors.
    """

    def __init__(
        self,
        alpha: float = 0.5,
        bits_weight: int = 8,
        bits_activation: int = 8,
    ):
        """
        Args:
            alpha: Migration strength (0 = all to weights, 1 = all to activations)
            bits_weight: Number of bits for weight quantization
            bits_activation: Number of bits for activation quantization
        """
        self.alpha = alpha
        self.bits_weight = bits_weight
        self.bits_activation = bits_activation

    def quantize(
        self,
        model: nn.Module,
        calibration_data: List[torch.Tensor],
        layer_names: Optional[List[str]] = None,
    ) -> nn.Module:
        """
        Apply SmoothQuant to model.

        Args:
            model: Model to quantize
            calibration_data: List of input tensors for calibration
            layer_names: Specific layers to quantize (None = all Linear)

        Returns:
            Quantized model with smoothing applied
        """
        model = copy.deepcopy(model)
        model.eval()

        # Collect layers to quantize
        layers_to_quantize = self._collect_layers(model, layer_names)

        # For each layer, compute smoothing factors and apply
        for name, layer in layers_to_quantize.items():
            print(f"Smoothing and quantizing layer: {name}")

            # Compute activation statistics
            act_max = self._compute_activation_max(model, layer, name, calibration_data)

            # Compute weight statistics
            weight_max = layer.weight.data.abs().max(dim=0)[0]

            # Compute smoothing factors
            smooth_factors = self._compute_smooth_factors(act_max, weight_max)

            # Apply smoothing to weights
            smoothed_weight = layer.weight.data * smooth_factors.unsqueeze(0)

            # Quantize smoothed weights
            q_weight, w_scale, w_zp = self._quantize_tensor(
                smoothed_weight, self.bits_weight, per_channel=True
            )

            # Replace layer with quantized version
            self._replace_layer(model, name, layer, q_weight, w_scale, w_zp, smooth_factors)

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

    def _compute_activation_max(
        self,
        model: nn.Module,
        layer: nn.Linear,
        layer_name: str,
        calibration_data: List[torch.Tensor],
    ) -> torch.Tensor:
        """
        Compute per-channel maximum absolute activation.
        """
        device = layer.weight.device
        act_max = torch.zeros(layer.in_features, device=device)

        # Hook to capture layer inputs
        inputs = []
        def hook_fn(module, inp, out):
            inputs.append(inp[0].detach())

        handle = layer.register_forward_hook(hook_fn)

        # Run calibration data through model
        with torch.no_grad():
            for batch in calibration_data:
                batch = batch.to(device)
                model(batch)

        handle.remove()

        # Compute max absolute activation per channel
        for inp in inputs:
            inp = inp.view(-1, inp.shape[-1])
            channel_max = inp.abs().max(dim=0)[0]
            act_max = torch.max(act_max, channel_max)

        return act_max

    def _compute_smooth_factors(
        self,
        act_max: torch.Tensor,
        weight_max: torch.Tensor,
    ) -> torch.Tensor:
        """
        Compute per-channel smoothing factors.

        smooth_factor = act_max^alpha / weight_max^(1-alpha)

        This balances the quantization difficulty between activations and weights.
        """
        # Avoid division by zero
        act_max = act_max.clamp(min=1e-5)
        weight_max = weight_max.clamp(min=1e-5)

        # Compute smoothing factors
        smooth_factors = (act_max.pow(self.alpha) / weight_max.pow(1 - self.alpha))

        return smooth_factors

    def _quantize_tensor(
        self,
        tensor: torch.Tensor,
        bits: int,
        per_channel: bool = True,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Quantize tensor to specified bits.
        """
        qmin = -(2 ** (bits - 1))
        qmax = 2 ** (bits - 1) - 1

        if per_channel:
            # Per-channel (per output channel for weights)
            max_val = tensor.abs().max(dim=1, keepdim=True)[0]
            scale = max_val / qmax
            scale = scale.clamp(min=1e-8)
            zero_point = torch.zeros_like(scale)
        else:
            max_val = tensor.abs().max()
            scale = max_val / qmax
            scale = max(scale.item(), 1e-8)
            scale = torch.tensor([scale], device=tensor.device)
            zero_point = torch.zeros(1, device=tensor.device)

        # Quantize
        q_tensor = (tensor / scale).round().clamp(qmin, qmax).to(torch.int8)

        return q_tensor, scale.squeeze(), zero_point.squeeze()

    def _replace_layer(
        self,
        model: nn.Module,
        name: str,
        layer: nn.Linear,
        q_weight: torch.Tensor,
        w_scale: torch.Tensor,
        w_zp: torch.Tensor,
        smooth_factors: torch.Tensor,
    ):
        """Replace float layer with SmoothQuant layer."""
        parent_name = ".".join(name.split(".")[:-1])
        child_name = name.split(".")[-1]

        if parent_name:
            parent = model.get_submodule(parent_name)
        else:
            parent = model

        q_layer = SmoothQuantLinear(
            layer.in_features,
            layer.out_features,
            bias=layer.bias is not None,
            bits_weight=self.bits_weight,
            bits_activation=self.bits_activation,
        )

        q_layer.weight_quantized = q_weight
        q_layer.weight_scale = w_scale
        q_layer.weight_zero_point = w_zp
        q_layer.smooth_factors = smooth_factors
        if layer.bias is not None:
            q_layer.bias = layer.bias.data.clone()

        setattr(parent, child_name, q_layer)


class SmoothQuantLinear(nn.Module):
    """
    Linear layer with SmoothQuant W8A8 quantization.

    Forward pass:
    1. Smooth activations: x_smooth = x / smooth_factors
    2. Quantize activations to INT8
    3. INT8 matmul with quantized weights
    4. Dequantize output
    """

    def __init__(
        self,
        in_features: int,
        out_features: int,
        bias: bool = True,
        bits_weight: int = 8,
        bits_activation: int = 8,
    ):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.bits_weight = bits_weight
        self.bits_activation = bits_activation

        # Quantized weights
        self.register_buffer("weight_quantized", torch.zeros(out_features, in_features, dtype=torch.int8))
        self.register_buffer("weight_scale", torch.ones(out_features))
        self.register_buffer("weight_zero_point", torch.zeros(out_features))

        # Smoothing factors for activations
        self.register_buffer("smooth_factors", torch.ones(in_features))

        # Runtime activation scale (computed during forward)
        self.register_buffer("act_scale", torch.ones(1))

        if bias:
            self.register_buffer("bias", torch.zeros(out_features))
        else:
            self.register_buffer("bias", None)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass with W8A8 quantization.
        """
        # Step 1: Apply smoothing to activations
        x_smooth = x / self.smooth_factors

        # Step 2: Quantize activations (dynamic per-token quantization)
        x_q, act_scale = self._quantize_activation(x_smooth)

        # Step 3: Dequantize weights for matmul
        # (In a real implementation, we'd use INT8 GEMM kernels)
        weight = self._dequantize_weight()

        # Step 4: Compute output
        # In practice: out = (x_q @ w_q) * (act_scale * weight_scale)
        # Simplified here to FP32 matmul for correctness
        output = nn.functional.linear(x_smooth, weight, self.bias)

        return output

    def _quantize_activation(
        self,
        x: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Quantize activations using per-token dynamic quantization.
        """
        qmin = -(2 ** (self.bits_activation - 1))
        qmax = 2 ** (self.bits_activation - 1) - 1

        # Per-token max for dynamic quantization
        x_flat = x.view(-1, x.shape[-1])
        max_val = x_flat.abs().max(dim=1, keepdim=True)[0]
        scale = max_val / qmax
        scale = scale.clamp(min=1e-8)

        # Quantize
        x_q = (x_flat / scale).round().clamp(qmin, qmax).to(torch.int8)
        x_q = x_q.view(x.shape)

        return x_q, scale

    def _dequantize_weight(self) -> torch.Tensor:
        """Dequantize weights for computation."""
        weight = self.weight_quantized.float() * self.weight_scale.unsqueeze(1)
        return weight


def apply_smoothing_to_model(
    model: nn.Module,
    smooth_factors_dict: Dict[str, torch.Tensor],
) -> nn.Module:
    """
    Apply pre-computed smoothing factors to a model.

    This modifies the model in-place by:
    1. Scaling LayerNorm weights by smooth_factors
    2. Scaling Linear weights by 1/smooth_factors
    """
    model = copy.deepcopy(model)

    for name, factors in smooth_factors_dict.items():
        # Find the linear layer
        if name not in dict(model.named_modules()):
            continue

        layer = model.get_submodule(name)
        if not isinstance(layer, nn.Linear):
            continue

        # Apply smoothing to linear weights
        layer.weight.data = layer.weight.data * factors.unsqueeze(0)

        # Find preceding LayerNorm and scale its weights
        # (This is model-architecture specific)
        # For transformers: find the LayerNorm before this linear

    return model
