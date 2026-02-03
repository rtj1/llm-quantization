from setuptools import setup, find_packages

setup(
    name="llm-quantization",
    version="0.1.0",
    description="LLM quantization techniques: GPTQ, AWQ, SmoothQuant",
    author="Tharun Jagarlamudi",
    packages=find_packages(),
    package_dir={"llm_quantization": "src"},
    python_requires=">=3.8",
    install_requires=[
        "torch>=2.0.0",
        "transformers>=4.30.0",
        "numpy>=1.20.0",
        "tqdm",
    ],
    extras_require={
        "dev": [
            "pytest",
            "pytest-cov",
        ],
    },
)
