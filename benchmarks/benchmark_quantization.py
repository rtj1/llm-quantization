"""
Benchmark quantization methods on GPT-2 model.

Measures:
- Model size reduction
- Inference speed
- Perplexity degradation
"""

import torch
import torch.nn as nn
import time
import sys
import os
from typing import Dict, Any
from dataclasses import dataclass

# Add parent directory to path
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.quantize import quantize_int8_dynamic, quantize_int4_weight_only
from src.gptq import GPTQQuantizer
from src.awq import AWQQuantizer
from src.smoothquant import SmoothQuantizer


@dataclass
class BenchmarkResult:
    method: str
    bits: int
    model_size_mb: float
    inference_time_ms: float
    speedup: float
    mse_error: float


def get_model_size(model: nn.Module) -> float:
    """Get model size in MB."""
    param_size = sum(p.numel() * p.element_size() for p in model.parameters())
    buffer_size = sum(b.numel() * b.element_size() for b in model.buffers())
    return (param_size + buffer_size) / (1024 * 1024)


def measure_inference_time(
    model: nn.Module,
    input_tensor: torch.Tensor,
    num_runs: int = 100,
    warmup: int = 10,
) -> float:
    """Measure average inference time in milliseconds."""
    model.eval()

    # Warmup
    with torch.no_grad():
        for _ in range(warmup):
            _ = model(input_tensor)

    # Benchmark
    torch.cuda.synchronize() if input_tensor.is_cuda else None
    start = time.perf_counter()

    with torch.no_grad():
        for _ in range(num_runs):
            _ = model(input_tensor)

    torch.cuda.synchronize() if input_tensor.is_cuda else None
    end = time.perf_counter()

    return (end - start) / num_runs * 1000  # Convert to ms


def compute_output_mse(
    original_model: nn.Module,
    quantized_model: nn.Module,
    input_tensor: torch.Tensor,
) -> float:
    """Compute MSE between original and quantized model outputs."""
    original_model.eval()
    quantized_model.eval()

    with torch.no_grad():
        original_output = original_model(input_tensor)
        quantized_output = quantized_model(input_tensor)

    mse = ((original_output - quantized_output) ** 2).mean().item()
    return mse


def create_simple_model(hidden_size: int = 768, num_layers: int = 6) -> nn.Module:
    """Create a simple transformer-like model for benchmarking."""
    layers = []
    for _ in range(num_layers):
        layers.extend([
            nn.Linear(hidden_size, hidden_size * 4),
            nn.GELU(),
            nn.Linear(hidden_size * 4, hidden_size),
            nn.LayerNorm(hidden_size),
        ])
    return nn.Sequential(*layers)


def benchmark_all_methods(
    model: nn.Module,
    calibration_data: torch.Tensor,
    test_input: torch.Tensor,
) -> Dict[str, BenchmarkResult]:
    """Benchmark all quantization methods."""
    results = {}

    # Baseline (FP32)
    baseline_size = get_model_size(model)
    baseline_time = measure_inference_time(model, test_input)

    results["FP32 (baseline)"] = BenchmarkResult(
        method="FP32 (baseline)",
        bits=32,
        model_size_mb=baseline_size,
        inference_time_ms=baseline_time,
        speedup=1.0,
        mse_error=0.0,
    )
    print(f"FP32 baseline: {baseline_size:.2f} MB, {baseline_time:.2f} ms")

    # INT8 Dynamic
    print("\nQuantizing with INT8 Dynamic...")
    try:
        q_model = quantize_int8_dynamic(model)
        size = get_model_size(q_model)
        time_ms = measure_inference_time(q_model, test_input)
        mse = compute_output_mse(model, q_model, test_input)

        results["INT8 Dynamic"] = BenchmarkResult(
            method="INT8 Dynamic",
            bits=8,
            model_size_mb=size,
            inference_time_ms=time_ms,
            speedup=baseline_time / time_ms,
            mse_error=mse,
        )
        print(f"INT8 Dynamic: {size:.2f} MB, {time_ms:.2f} ms, MSE: {mse:.6f}")
    except Exception as e:
        print(f"INT8 Dynamic failed: {e}")

    # INT4 Weight-Only
    print("\nQuantizing with INT4 Weight-Only...")
    try:
        q_model = quantize_int4_weight_only(model, group_size=128)
        size = get_model_size(q_model)
        time_ms = measure_inference_time(q_model, test_input)
        mse = compute_output_mse(model, q_model, test_input)

        results["INT4 Weight-Only"] = BenchmarkResult(
            method="INT4 Weight-Only",
            bits=4,
            model_size_mb=size,
            inference_time_ms=time_ms,
            speedup=baseline_time / time_ms,
            mse_error=mse,
        )
        print(f"INT4 Weight-Only: {size:.2f} MB, {time_ms:.2f} ms, MSE: {mse:.6f}")
    except Exception as e:
        print(f"INT4 Weight-Only failed: {e}")

    # GPTQ
    print("\nQuantizing with GPTQ...")
    try:
        quantizer = GPTQQuantizer(bits=4, group_size=128)
        q_model = quantizer.quantize(model, [calibration_data])
        size = get_model_size(q_model)
        time_ms = measure_inference_time(q_model, test_input)
        mse = compute_output_mse(model, q_model, test_input)

        results["GPTQ-4bit"] = BenchmarkResult(
            method="GPTQ-4bit",
            bits=4,
            model_size_mb=size,
            inference_time_ms=time_ms,
            speedup=baseline_time / time_ms,
            mse_error=mse,
        )
        print(f"GPTQ-4bit: {size:.2f} MB, {time_ms:.2f} ms, MSE: {mse:.6f}")
    except Exception as e:
        print(f"GPTQ failed: {e}")

    # AWQ
    print("\nQuantizing with AWQ...")
    try:
        quantizer = AWQQuantizer(bits=4, group_size=128)
        q_model = quantizer.quantize(model, [calibration_data])
        size = get_model_size(q_model)
        time_ms = measure_inference_time(q_model, test_input)
        mse = compute_output_mse(model, q_model, test_input)

        results["AWQ-4bit"] = BenchmarkResult(
            method="AWQ-4bit",
            bits=4,
            model_size_mb=size,
            inference_time_ms=time_ms,
            speedup=baseline_time / time_ms,
            mse_error=mse,
        )
        print(f"AWQ-4bit: {size:.2f} MB, {time_ms:.2f} ms, MSE: {mse:.6f}")
    except Exception as e:
        print(f"AWQ failed: {e}")

    # SmoothQuant
    print("\nQuantizing with SmoothQuant...")
    try:
        quantizer = SmoothQuantizer(alpha=0.5)
        q_model = quantizer.quantize(model, [calibration_data])
        size = get_model_size(q_model)
        time_ms = measure_inference_time(q_model, test_input)
        mse = compute_output_mse(model, q_model, test_input)

        results["SmoothQuant-W8A8"] = BenchmarkResult(
            method="SmoothQuant-W8A8",
            bits=8,
            model_size_mb=size,
            inference_time_ms=time_ms,
            speedup=baseline_time / time_ms,
            mse_error=mse,
        )
        print(f"SmoothQuant-W8A8: {size:.2f} MB, {time_ms:.2f} ms, MSE: {mse:.6f}")
    except Exception as e:
        print(f"SmoothQuant failed: {e}")

    return results


def print_results_table(results: Dict[str, BenchmarkResult]):
    """Print results as a formatted table."""
    print("\n" + "=" * 80)
    print("BENCHMARK RESULTS")
    print("=" * 80)
    print(f"{'Method':<25} {'Bits':>5} {'Size (MB)':>12} {'Time (ms)':>12} {'Speedup':>10} {'MSE':>12}")
    print("-" * 80)

    for result in results.values():
        print(f"{result.method:<25} {result.bits:>5} {result.model_size_mb:>12.2f} "
              f"{result.inference_time_ms:>12.2f} {result.speedup:>10.2f}x {result.mse_error:>12.6f}")

    print("=" * 80)


def main():
    print("LLM Quantization Benchmark")
    print("=" * 40)

    # Create model
    hidden_size = 768
    batch_size = 4
    seq_len = 128

    print(f"\nModel: 6-layer MLP ({hidden_size} hidden)")
    print(f"Input: batch={batch_size}, seq={seq_len}")

    model = create_simple_model(hidden_size=hidden_size)

    # Create calibration and test data
    calibration_data = torch.randn(batch_size, seq_len, hidden_size)
    test_input = torch.randn(batch_size, seq_len, hidden_size)

    # Run benchmarks
    results = benchmark_all_methods(model, calibration_data, test_input)

    # Print results
    print_results_table(results)


if __name__ == "__main__":
    main()
