"""
Hybrid-RAG Medical Image Report Generation
"""

from setuptools import setup, find_packages

setup(
    name="med_rag",
    version="1.0.0",
    description="Hybrid-RAG Medical Image Report Generation System",
    author="Research Team",
    author_email="research@example.com",
    packages=find_packages(),
    python_requires=">=3.10",
    install_requires=[
        "torch>=2.0.0",
        "transformers>=4.36.0",
        "accelerate>=0.24.0",
        "bitsandbytes>=0.41.0",
        "faiss-cpu>=1.7.4",
        "open_clip_torch>=2.24.0",
        "omegaconf>=2.3.0",
        "pyyaml>=6.0",
        "tqdm>=4.66.0",
        "pillow>=10.0.0",
        "numpy>=1.24.0",
        "pandas>=2.0.0",
    ],
    extras_require={
        "dev": [
            "pytest>=7.4.0",
            "black>=23.0.0",
            "isort>=5.12.0",
        ],
        "eval": [
            "nltk>=3.8.0",
            "rouge_score>=0.1.2",
            "pycocoevalcap>=1.0.0",
            "radgraph>=1.0.0",
        ],
        "logging": [
            "wandb>=0.15.0",
            "tensorboard>=2.14.0",
        ],
    },
    entry_points={
        "console_scripts": [
            "med-rag-train=scripts.train:main",
            "med-rag-inference=scripts.inference:main",
            "med-rag-evaluate=scripts.evaluate:main",
        ],
    },
    classifiers=[
        "Development Status :: 3 - Alpha",
        "Intended Audience :: Science/Research",
        "Topic :: Scientific/Engineering :: Artificial Intelligence",
        "Programming Language :: Python :: 3.10",
        "Programming Language :: Python :: 3.11",
    ],
)
