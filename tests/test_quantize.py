"""Tests for quantization functions."""

import torch
import torch.nn as nn
import pytest
import sys
import os

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.quantize import (
    compute_scale_zeropoint,
    quantize_tensor,
    dequantize_tensor,
    quantize_int8_dynamic,
    quantize_int4_weight_only,
    pack_int4,
    unpack_int4,
)


class TestBasicQuantization:
    def test_scale_zeropoint_symmetric(self):
        tensor = torch.randn(64, 128)
        scale, zp = compute_scale_zeropoint(tensor, bits=8, symmetric=True)
        assert scale > 0
        assert zp == 0

    def test_scale_zeropoint_per_channel(self):
        tensor = torch.randn(64, 128)
        scale, zp = compute_scale_zeropoint(
            tensor, bits=8, symmetric=True, per_channel=True
        )
        assert scale.shape == (64,)
        assert zp.shape == (64,)

    def test_quantize_dequantize_roundtrip(self):
        tensor = torch.randn(64, 128)
        scale, zp = compute_scale_zeropoint(tensor, bits=8, symmetric=True)
        q = quantize_tensor(tensor, scale, zp, bits=8)
        dq = dequantize_tensor(q, scale, zp)

        # Check error is small
        mse = ((tensor - dq) ** 2).mean()
        assert mse < 0.01  # Should be small for 8-bit

    def test_int4_pack_unpack(self):
        # Create test tensor
        tensor = torch.randint(-8, 8, (4, 8), dtype=torch.int8)

        # Pack and unpack
        packed = pack_int4(tensor)
        unpacked = unpack_int4(packed, tensor.shape[1])

        assert torch.equal(tensor, unpacked)


class TestModelQuantization:
    def test_int8_dynamic_linear(self):
        model = nn.Linear(128, 64)
        q_model = quantize_int8_dynamic(model)

        x = torch.randn(4, 128)

        # Should produce output
        out = q_model(x)
        assert out.shape == (4, 64)

    def test_int8_dynamic_sequential(self):
        model = nn.Sequential(
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Linear(64, 32),
        )
        q_model = quantize_int8_dynamic(model)

        x = torch.randn(4, 128)
        out = q_model(x)
        assert out.shape == (4, 32)

    def test_int4_weight_only_linear(self):
        model = nn.Linear(128, 64)
        q_model = quantize_int4_weight_only(model, group_size=32)

        x = torch.randn(4, 128)
        out = q_model(x)
        assert out.shape == (4, 64)

    def test_quantization_reduces_mse(self):
        """INT8 should have lower or equal MSE than INT4."""
        model = nn.Linear(256, 128)
        x = torch.randn(8, 256)

        with torch.no_grad():
            original_out = model(x)

            q8_model = quantize_int8_dynamic(model)
            q4_model = quantize_int4_weight_only(model, group_size=64)

            q8_out = q8_model(x)
            q4_out = q4_model(x)

            mse_8 = ((original_out - q8_out) ** 2).mean().item()
            mse_4 = ((original_out - q4_out) ** 2).mean().item()

        # INT8 should have lower or equal error
        assert mse_8 <= mse_4 + 0.01  # Small tolerance


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
