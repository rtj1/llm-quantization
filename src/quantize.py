"""
Core quantization functions for INT8 and INT4 quantization.
"""

import torch
import torch.nn as nn
from typing import Tuple, Optional
import copy


def compute_scale_zeropoint(
    tensor: torch.Tensor,
    bits: int = 8,
    symmetric: bool = True,
    per_channel: bool = False,
    channel_axis: int = 0,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Compute quantization scale and zero point.

    Args:
        tensor: Input tensor to quantize
        bits: Number of bits (4 or 8)
        symmetric: Use symmetric quantization (zero_point = 0)
        per_channel: Compute separate scale per channel
        channel_axis: Axis for per-channel quantization

    Returns:
        scale, zero_point tensors
    """
    if bits == 8:
        qmin, qmax = -128, 127
    elif bits == 4:
        qmin, qmax = -8, 7
    else:
        raise ValueError(f"Unsupported bits: {bits}")

    if per_channel:
        # Move channel axis to front for easier processing
        tensor = tensor.transpose(0, channel_axis)
        original_shape = tensor.shape
        tensor = tensor.reshape(tensor.shape[0], -1)

        min_val = tensor.min(dim=1)[0]
        max_val = tensor.max(dim=1)[0]
    else:
        min_val = tensor.min()
        max_val = tensor.max()

    if symmetric:
        max_abs = torch.max(torch.abs(min_val), torch.abs(max_val))
        scale = max_abs / ((qmax - qmin) / 2)
        zero_point = torch.zeros_like(scale, dtype=torch.int8)
    else:
        scale = (max_val - min_val) / (qmax - qmin)
        zero_point = (qmin - min_val / scale).round().clamp(qmin, qmax).to(torch.int8)

    # Avoid division by zero
    scale = torch.clamp(scale, min=1e-8)

    return scale, zero_point


def quantize_tensor(
    tensor: torch.Tensor,
    scale: torch.Tensor,
    zero_point: torch.Tensor,
    bits: int = 8,
) -> torch.Tensor:
    """Quantize tensor using scale and zero point."""
    if bits == 8:
        qmin, qmax = -128, 127
        dtype = torch.int8
    elif bits == 4:
        qmin, qmax = -8, 7
        dtype = torch.int8  # Store INT4 in INT8 container
    else:
        raise ValueError(f"Unsupported bits: {bits}")

    # Handle per-channel scale
    if scale.dim() > 0:
        # Reshape scale for broadcasting
        shape = [1] * tensor.dim()
        shape[0] = -1
        scale = scale.view(shape)
        zero_point = zero_point.view(shape)

    quantized = (tensor / scale + zero_point.float()).round().clamp(qmin, qmax)
    return quantized.to(dtype)


def dequantize_tensor(
    quantized: torch.Tensor,
    scale: torch.Tensor,
    zero_point: torch.Tensor,
) -> torch.Tensor:
    """Dequantize tensor back to floating point."""
    if scale.dim() > 0:
        shape = [1] * quantized.dim()
        shape[0] = -1
        scale = scale.view(shape)
        zero_point = zero_point.view(shape)

    return (quantized.float() - zero_point.float()) * scale


class QuantizedLinear(nn.Module):
    """Linear layer with quantized weights."""

    def __init__(
        self,
        in_features: int,
        out_features: int,
        bias: bool = True,
        bits: int = 8,
    ):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.bits = bits

        # Quantized weights stored as int8
        self.register_buffer("weight_quantized", torch.zeros(out_features, in_features, dtype=torch.int8))
        self.register_buffer("weight_scale", torch.ones(out_features))
        self.register_buffer("weight_zero_point", torch.zeros(out_features, dtype=torch.int8))

        if bias:
            self.register_buffer("bias", torch.zeros(out_features))
        else:
            self.register_buffer("bias", None)

    @classmethod
    def from_float(cls, linear: nn.Linear, bits: int = 8) -> "QuantizedLinear":
        """Create quantized linear from float linear."""
        q_linear = cls(
            linear.in_features,
            linear.out_features,
            bias=linear.bias is not None,
            bits=bits,
        )

        # Quantize weights per output channel
        scale, zp = compute_scale_zeropoint(
            linear.weight.data,
            bits=bits,
            symmetric=True,
            per_channel=True,
            channel_axis=0,
        )

        q_linear.weight_scale = scale
        q_linear.weight_zero_point = zp
        q_linear.weight_quantized = quantize_tensor(linear.weight.data, scale, zp, bits)

        if linear.bias is not None:
            q_linear.bias = linear.bias.data.clone()

        return q_linear

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Dequantize weights for computation
        weight = dequantize_tensor(
            self.weight_quantized,
            self.weight_scale,
            self.weight_zero_point,
        )
        return nn.functional.linear(x, weight, self.bias)


def quantize_int8_dynamic(model: nn.Module) -> nn.Module:
    """
    Apply INT8 dynamic quantization to model.
    Weights are quantized, activations computed in FP32.

    Args:
        model: PyTorch model to quantize

    Returns:
        Quantized model
    """
    model = copy.deepcopy(model)

    for name, module in model.named_modules():
        if isinstance(module, nn.Linear):
            # Get parent module
            parent_name = ".".join(name.split(".")[:-1])
            child_name = name.split(".")[-1]

            if parent_name:
                parent = model.get_submodule(parent_name)
            else:
                parent = model

            # Replace with quantized version
            q_linear = QuantizedLinear.from_float(module, bits=8)
            setattr(parent, child_name, q_linear)

    return model


def quantize_int8_static(
    model: nn.Module,
    calibration_data: torch.Tensor,
) -> nn.Module:
    """
    Apply INT8 static quantization with calibration.
    Both weights and activations are quantized.

    Args:
        model: PyTorch model to quantize
        calibration_data: Sample input for activation calibration

    Returns:
        Quantized model
    """
    # First apply weight quantization
    model = quantize_int8_dynamic(model)

    # TODO: Add activation quantization with calibration
    # This requires inserting quantize/dequantize observers

    return model


class Int4WeightOnlyLinear(nn.Module):
    """Linear layer with INT4 weight-only quantization."""

    def __init__(
        self,
        in_features: int,
        out_features: int,
        bias: bool = True,
        group_size: int = 128,
    ):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.group_size = group_size
        self.num_groups = (in_features + group_size - 1) // group_size

        # Pack 2 INT4 values into 1 INT8
        packed_size = (in_features + 1) // 2
        self.register_buffer("weight_packed", torch.zeros(out_features, packed_size, dtype=torch.int8))

        # Per-group scales and zero points
        self.register_buffer("weight_scale", torch.ones(out_features, self.num_groups))
        self.register_buffer("weight_zero_point", torch.zeros(out_features, self.num_groups, dtype=torch.int8))

        if bias:
            self.register_buffer("bias", torch.zeros(out_features))
        else:
            self.register_buffer("bias", None)

    @classmethod
    def from_float(cls, linear: nn.Linear, group_size: int = 128) -> "Int4WeightOnlyLinear":
        """Create INT4 quantized linear from float linear."""
        q_linear = cls(
            linear.in_features,
            linear.out_features,
            bias=linear.bias is not None,
            group_size=group_size,
        )

        weight = linear.weight.data  # [out_features, in_features]
        out_features, in_features = weight.shape

        # Pad to group size
        padded_in = ((in_features + group_size - 1) // group_size) * group_size
        if padded_in > in_features:
            weight = torch.nn.functional.pad(weight, (0, padded_in - in_features))

        # Reshape for per-group quantization
        weight_grouped = weight.view(out_features, -1, group_size)  # [out, num_groups, group_size]

        # Compute per-group scale and zero point
        min_val = weight_grouped.min(dim=2)[0]
        max_val = weight_grouped.max(dim=2)[0]

        # Symmetric quantization for INT4 [-8, 7]
        max_abs = torch.max(torch.abs(min_val), torch.abs(max_val))
        scale = max_abs / 7.0
        scale = torch.clamp(scale, min=1e-8)
        zero_point = torch.zeros_like(scale, dtype=torch.int8)

        q_linear.weight_scale = scale
        q_linear.weight_zero_point = zero_point

        # Quantize
        weight_q = (weight_grouped / scale.unsqueeze(-1)).round().clamp(-8, 7).to(torch.int8)
        weight_q = weight_q.view(out_features, -1)[:, :in_features]

        # Pack 2 INT4 into 1 INT8
        packed = pack_int4(weight_q)
        q_linear.weight_packed = packed

        if linear.bias is not None:
            q_linear.bias = linear.bias.data.clone()

        return q_linear

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Unpack and dequantize weights
        weight_q = unpack_int4(self.weight_packed, self.in_features)

        # Reshape for per-group dequantization
        weight_grouped = weight_q.view(self.out_features, self.num_groups, -1)

        # Dequantize
        weight = (weight_grouped.float() - self.weight_zero_point.unsqueeze(-1).float()) * self.weight_scale.unsqueeze(-1)
        weight = weight.view(self.out_features, -1)[:, :self.in_features]

        return nn.functional.linear(x, weight, self.bias)


def pack_int4(tensor: torch.Tensor) -> torch.Tensor:
    """Pack 2 INT4 values into 1 INT8."""
    # Ensure even number of columns
    if tensor.shape[1] % 2 != 0:
        tensor = torch.nn.functional.pad(tensor, (0, 1))

    # Reshape to pairs
    tensor = tensor.view(tensor.shape[0], -1, 2)

    # Pack: low nibble = first, high nibble = second
    low = tensor[..., 0] & 0x0F
    high = (tensor[..., 1] & 0x0F) << 4
    packed = (low | high).to(torch.int8)

    return packed


def unpack_int4(packed: torch.Tensor, original_width: int) -> torch.Tensor:
    """Unpack INT8 to 2 INT4 values."""
    # Extract low and high nibbles
    low = packed & 0x0F
    high = (packed >> 4) & 0x0F

    # Sign extend from 4-bit to 8-bit
    low = torch.where(low > 7, low - 16, low)
    high = torch.where(high > 7, high - 16, high)

    # Interleave back
    unpacked = torch.stack([low, high], dim=-1).view(packed.shape[0], -1)

    return unpacked[:, :original_width]


def quantize_int4_weight_only(
    model: nn.Module,
    group_size: int = 128,
) -> nn.Module:
    """
    Apply INT4 weight-only quantization to model.

    Args:
        model: PyTorch model to quantize
        group_size: Number of weights per quantization group

    Returns:
        Quantized model
    """
    model = copy.deepcopy(model)

    for name, module in model.named_modules():
        if isinstance(module, nn.Linear):
            parent_name = ".".join(name.split(".")[:-1])
            child_name = name.split(".")[-1]

            if parent_name:
                parent = model.get_submodule(parent_name)
            else:
                parent = model

            q_linear = Int4WeightOnlyLinear.from_float(module, group_size=group_size)
            setattr(parent, child_name, q_linear)

    return model


def dequantize_int4(model: nn.Module) -> nn.Module:
    """Convert INT4 quantized model back to FP32 for accuracy testing."""
    model = copy.deepcopy(model)

    for name, module in model.named_modules():
        if isinstance(module, Int4WeightOnlyLinear):
            parent_name = ".".join(name.split(".")[:-1])
            child_name = name.split(".")[-1]

            if parent_name:
                parent = model.get_submodule(parent_name)
            else:
                parent = model

            # Create float linear
            linear = nn.Linear(module.in_features, module.out_features, bias=module.bias is not None)

            # Dequantize weights
            weight_q = unpack_int4(module.weight_packed, module.in_features)
            weight_grouped = weight_q.view(module.out_features, module.num_groups, -1)
            weight = (weight_grouped.float() - module.weight_zero_point.unsqueeze(-1).float()) * module.weight_scale.unsqueeze(-1)
            weight = weight.view(module.out_features, -1)[:, :module.in_features]

            linear.weight.data = weight
            if module.bias is not None:
                linear.bias.data = module.bias

            setattr(parent, child_name, linear)

    return model
