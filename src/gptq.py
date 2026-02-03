"""
GPTQ: Accurate Post-Training Quantization for Generative Pre-trained Transformers

Implementation based on: https://arxiv.org/abs/2210.17323

Key ideas:
1. Layer-wise quantization using Hessian information
2. Optimal Brain Quantization (OBQ) inspired approach
3. Lazy batch updates for efficiency
"""

import torch
import torch.nn as nn
from typing import List, Optional, Dict, Tuple
import copy
import math


class GPTQQuantizer:
    """
    GPTQ quantizer for transformer models.

    Uses second-order information (Hessian) to minimize quantization error
    by greedily quantizing weights in order of increasing error.
    """

    def __init__(
        self,
        bits: int = 4,
        group_size: int = 128,
        symmetric: bool = True,
        percdamp: float = 0.01,
        block_size: int = 128,
        actorder: bool = False,
    ):
        """
        Args:
            bits: Number of bits for quantization (2, 3, 4, 8)
            group_size: Size of quantization groups (-1 for per-channel)
            symmetric: Use symmetric quantization
            percdamp: Percentage of diagonal dampening
            block_size: Block size for lazy batch updates
            actorder: Quantize in order of activation magnitude
        """
        self.bits = bits
        self.group_size = group_size
        self.symmetric = symmetric
        self.percdamp = percdamp
        self.block_size = block_size
        self.actorder = actorder

        # Quantization range
        if symmetric:
            self.qmin = -(2 ** (bits - 1))
            self.qmax = 2 ** (bits - 1) - 1
        else:
            self.qmin = 0
            self.qmax = 2 ** bits - 1

    def quantize(
        self,
        model: nn.Module,
        calibration_data: List[torch.Tensor],
        layer_names: Optional[List[str]] = None,
    ) -> nn.Module:
        """
        Quantize model using GPTQ algorithm.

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

            # Collect Hessian from calibration data
            H = self._compute_hessian(model, layer, name, calibration_data)

            # Quantize layer weights using GPTQ
            q_weight, scales, zeros = self._quantize_layer(layer.weight.data, H)

            # Replace layer with quantized version
            self._replace_layer(model, name, layer, q_weight, scales, zeros)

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

    def _compute_hessian(
        self,
        model: nn.Module,
        layer: nn.Linear,
        layer_name: str,
        calibration_data: List[torch.Tensor],
    ) -> torch.Tensor:
        """
        Compute Hessian approximation H = X^T X for the layer.

        The Hessian captures the second-order information about how
        sensitive the output is to weight changes.
        """
        device = layer.weight.device
        nsamples = 0
        H = torch.zeros(layer.in_features, layer.in_features, device=device)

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

        # Compute H = X^T X
        for inp in inputs:
            inp = inp.view(-1, inp.shape[-1])  # Flatten batch dimension
            H += inp.T @ inp
            nsamples += inp.shape[0]

        H /= nsamples

        return H

    def _quantize_layer(
        self,
        weight: torch.Tensor,
        H: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Quantize layer weights using GPTQ algorithm.

        The key insight of GPTQ is to quantize weights in a specific order
        and update remaining weights to compensate for quantization error.
        """
        W = weight.clone()
        out_features, in_features = W.shape
        device = W.device

        # Add dampening to Hessian diagonal for numerical stability
        damp = self.percdamp * torch.diag(H).mean()
        diag = torch.arange(in_features, device=device)
        H[diag, diag] += damp

        # Cholesky decomposition for efficient inverse
        H = torch.linalg.cholesky(H)
        H_inv = torch.cholesky_inverse(H)

        # Determine quantization order
        if self.actorder:
            # Quantize in order of activation magnitude (columns with highest H diagonal)
            perm = torch.argsort(torch.diag(H_inv))
        else:
            perm = torch.arange(in_features, device=device)

        W = W[:, perm]
        H_inv = H_inv[perm][:, perm]

        # Initialize quantized weights and scales
        Q = torch.zeros_like(W)

        if self.group_size == -1:
            # Per-channel quantization
            num_groups = 1
            group_size = in_features
        else:
            num_groups = (in_features + self.group_size - 1) // self.group_size
            group_size = self.group_size

        scales = torch.zeros(out_features, num_groups, device=device)
        zeros = torch.zeros(out_features, num_groups, device=device)

        # Process in blocks for efficiency
        for block_start in range(0, in_features, self.block_size):
            block_end = min(block_start + self.block_size, in_features)

            # Get block of weights and Hessian inverse
            W_block = W[:, block_start:block_end].clone()
            H_inv_block = H_inv[block_start:block_end, block_start:block_end]
            Err = torch.zeros_like(W_block)

            for i in range(block_end - block_start):
                col_idx = block_start + i

                # Determine which group this column belongs to
                group_idx = col_idx // group_size

                # Compute scale for this group if first column
                if col_idx % group_size == 0:
                    group_end = min(col_idx + group_size, in_features)
                    w_group = W[:, col_idx:group_end]

                    if self.symmetric:
                        max_abs = w_group.abs().max(dim=1)[0]
                        scale = max_abs / self.qmax
                        zero = torch.zeros_like(scale)
                    else:
                        min_val = w_group.min(dim=1)[0]
                        max_val = w_group.max(dim=1)[0]
                        scale = (max_val - min_val) / (self.qmax - self.qmin)
                        zero = self.qmin - min_val / scale.clamp(min=1e-8)

                    scale = scale.clamp(min=1e-8)
                    scales[:, group_idx] = scale
                    zeros[:, group_idx] = zero

                # Get current scale and zero
                scale = scales[:, group_idx]
                zero = zeros[:, group_idx]

                # Current weight column
                w = W_block[:, i]

                # Quantize
                q = (w / scale + zero).round().clamp(self.qmin, self.qmax)
                Q[:, col_idx] = q

                # Dequantize to get quantization error
                w_q = (q - zero) * scale
                err = (w - w_q) / H_inv_block[i, i]
                Err[:, i] = err

                # Update remaining weights in block to compensate
                W_block[:, i:] -= err.unsqueeze(1) * H_inv_block[i, i:]

            # Update weights after block
            W[:, block_end:] -= Err @ H_inv[block_start:block_end, block_end:]

        # Undo permutation
        inv_perm = torch.argsort(perm)
        Q = Q[:, inv_perm]

        return Q.to(torch.int8), scales, zeros

    def _replace_layer(
        self,
        model: nn.Module,
        name: str,
        layer: nn.Linear,
        q_weight: torch.Tensor,
        scales: torch.Tensor,
        zeros: torch.Tensor,
    ):
        """Replace float layer with quantized layer."""
        parent_name = ".".join(name.split(".")[:-1])
        child_name = name.split(".")[-1]

        if parent_name:
            parent = model.get_submodule(parent_name)
        else:
            parent = model

        q_layer = GPTQLinear(
            layer.in_features,
            layer.out_features,
            bias=layer.bias is not None,
            bits=self.bits,
            group_size=self.group_size,
        )

        q_layer.weight_quantized = q_weight
        q_layer.scales = scales
        q_layer.zeros = zeros
        if layer.bias is not None:
            q_layer.bias = layer.bias.data.clone()

        setattr(parent, child_name, q_layer)


class GPTQLinear(nn.Module):
    """Linear layer quantized with GPTQ."""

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

        if bias:
            self.register_buffer("bias", torch.zeros(out_features))
        else:
            self.register_buffer("bias", None)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Dequantize weights
        weight = self._dequantize()
        return nn.functional.linear(x, weight, self.bias)

    def _dequantize(self) -> torch.Tensor:
        """Dequantize weights for computation."""
        weight = torch.zeros(self.out_features, self.in_features, device=self.scales.device)

        for g in range(self.num_groups):
            start = g * self.group_size
            end = min(start + self.group_size, self.in_features)

            q = self.weight_quantized[:, start:end].float()
            s = self.scales[:, g:g+1]
            z = self.zeros[:, g:g+1]

            weight[:, start:end] = (q - z) * s

        return weight
