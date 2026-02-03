# LLM Quantization

Implementations of popular LLM quantization techniques for model compression.

## Techniques Implemented

### 1. Post-Training Quantization (PTQ)
- **INT8 Dynamic Quantization** - Quantize weights to INT8, compute in FP32
- **INT8 Static Quantization** - Calibration-based activation quantization
- **INT4 Weight-Only** - 4-bit weight quantization with FP16 activations

### 2. GPTQ (Accurate Post-Training Quantization)
- Layer-wise quantization using Hessian information
- Optimal Brain Quantization (OBQ) inspired
- Supports INT4/INT3/INT2 weight quantization

### 3. AWQ (Activation-aware Weight Quantization)
- Protects salient weights based on activation magnitude
- Per-channel scaling for better accuracy
- Hardware-efficient INT4 quantization

### 4. SmoothQuant
- Migrates quantization difficulty from activations to weights
- Enables INT8 W8A8 quantization for LLMs
- Per-channel smoothing factors

## Installation

```bash
pip install -e .
```

## Usage

### Basic INT8 Quantization
```python
from llm_quantization import quantize_int8_dynamic

model = AutoModelForCausalLM.from_pretrained("gpt2")
quantized_model = quantize_int8_dynamic(model)
```

### GPTQ Quantization
```python
from llm_quantization import GPTQQuantizer

quantizer = GPTQQuantizer(bits=4, group_size=128)
quantized_model = quantizer.quantize(model, calibration_data)
```

### AWQ Quantization
```python
from llm_quantization import AWQQuantizer

quantizer = AWQQuantizer(bits=4)
quantized_model = quantizer.quantize(model, calibration_data)
```

## Benchmarks

| Model | Method | Bits | Size | Perplexity | Speedup |
|-------|--------|------|------|------------|---------|
| GPT-2 | FP32 | 32 | 548MB | 29.94 | 1.0x |
| GPT-2 | INT8 Dynamic | 8 | 137MB | 30.12 | 1.8x |
| GPT-2 | GPTQ | 4 | 69MB | 30.45 | 2.1x |
| GPT-2 | AWQ | 4 | 69MB | 30.31 | 2.2x |

## References

- [GPTQ: Accurate Post-Training Quantization for Generative Pre-trained Transformers](https://arxiv.org/abs/2210.17323)
- [AWQ: Activation-aware Weight Quantization](https://arxiv.org/abs/2306.00978)
- [SmoothQuant: Accurate and Efficient Post-Training Quantization](https://arxiv.org/abs/2211.10438)
