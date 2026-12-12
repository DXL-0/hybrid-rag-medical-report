"""
Report Generator for Hybrid-RAG Medical Report Generation.

Provides LLM-based report generation with support for:
- Multiple model backends (Llama, Vicuna, Qwen)
- 4-bit quantization for memory efficiency
- Prompt construction and management
"""

from typing import Any, Dict, List, Optional, Tuple, Union

import torch
import torch.nn as nn
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    BitsAndBytesConfig,
    GenerationConfig,
)

from utils.logger import get_logger

logger = get_logger(__name__)


# LLM Registry with model configurations
# Local paths for offline use
LLM_REGISTRY = {
    "llama3-8b": {
        "name": "Llama-3-8B",
        "path": "/path/to/huggingface/huggingface.co/meta-llama/Meta-Llama-3-8B-Instruct",
        "max_length": 8192,
        "description": "Meta Llama 3 8B model (local)",
    },
    "llama3-8b-instruct": {
        "name": "Llama-3-8B-Instruct",
        "path": "/path/to/huggingface/huggingface.co/meta-llama/Meta-Llama-3-8B-Instruct",
        "max_length": 8192,
        "description": "Meta Llama 3 8B Instruct model (local)",
    },
    "vicuna-7b": {
        "name": "Vicuna-7B-v1.5",
        "path": "lmsys/vicuna-7b-v1.5",
        "max_length": 4096,
        "description": "Vicuna 7B v1.5 model",
    },
    "vicuna-7b-v1.5-16k": {
        "name": "Vicuna-7B-v1.5-16k",
        "path": "lmsys/vicuna-7b-v1.5-16k",
        "max_length": 16384,
        "description": "Vicuna 7B with 16K context",
    },
    "qwen2-7b": {
        "name": "Qwen2-7B",
        "path": "Qwen/Qwen2-7B",
        "max_length": 32768,
        "description": "Qwen2 7B model",
    },
    "qwen2-7b-instruct": {
        "name": "Qwen2-7B-Instruct",
        "path": "Qwen/Qwen2-7B-Instruct",
        "max_length": 32768,
        "description": "Qwen2 7B Instruct model",
    },
    "qwen2.5-7b": {
        "name": "Qwen2.5-7B",
        "path": "/path/to/huggingface/Qwen/Qwen2.5-7B-Instruct",
        "max_length": 32768,
        "description": "Qwen2.5 7B model (local)",
    },
    "qwen2.5-7b-instruct": {
        "name": "Qwen2.5-7B-Instruct",
        "path": "/path/to/huggingface/Qwen/Qwen2.5-7B-Instruct",
        "max_length": 32768,
        "description": "Qwen2.5 7B Instruct model (local)",
    },
    "qwen2.5-14b-instruct": {
        "name": "Qwen2.5-14B-Instruct",
        "path": "Qwen/Qwen2.5-14B-Instruct",
        "max_length": 32768,
        "description": "Qwen2.5 14B Instruct model",
    },
    "qwen3-8b": {
        "name": "Qwen3-8B",
        "path": "/path/to/huggingface.co/Qwen/Qwen3-8B",
        "max_length": 32768,
        "description": "Qwen3 8B model (local)",
    },
    "qwen3-8b-instruct": {
        "name": "Qwen3-8B-Instruct",
        "path": "/path/to/huggingface.co/Qwen/Qwen3-8B",
        "max_length": 32768,
        "description": "Qwen3 8B Instruct model (local)",
    },
}


class LLMFactory:
    """
    Factory class for loading LLM models.

    Provides unified interface for loading different LLM backends
    with optional quantization support.
    """

    @staticmethod
    def get_quantization_config(
        quantize: bool = True,
        bits: int = 4,
    ) -> Optional[BitsAndBytesConfig]:
        """
        Get quantization configuration.

        Args:
            quantize: Whether to use quantization
            bits: Number of bits (4 or 8)

        Returns:
            BitsAndBytesConfig or None
        """
        if not quantize:
            return None

        if bits == 4:
            return BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_compute_dtype=torch.float16,
                bnb_4bit_use_double_quant=True,
                bnb_4bit_quant_type="nf4",
            )
        elif bits == 8:
            return BitsAndBytesConfig(
                load_in_8bit=True,
                llm_int8_threshold=6.0,
            )
        else:
            raise ValueError(f"Unsupported bits: {bits}")

    @staticmethod
    def load_model(
        model_name: str,
        quantize: bool = True,
        bits: int = 4,
        device_map: str = "auto",
        torch_dtype: torch.dtype = torch.float16,
        local_files_only: bool = True,
        **kwargs,
    ) -> Tuple[AutoModelForCausalLM, AutoTokenizer]:
        """
        Load LLM model and tokenizer.

        Args:
            model_name: Model name from registry or direct path
            quantize: Whether to use quantization
            bits: Quantization bits (4 or 8)
            device_map: Device mapping strategy
            torch_dtype: Torch data type
            local_files_only: Whether to load only from local files (offline mode)

        Returns:
            Tuple of (model, tokenizer)
        """
        # Get model path from registry or use as-is
        if model_name in LLM_REGISTRY:
            model_path = LLM_REGISTRY[model_name]["path"]
            logger.info(f"Loading {LLM_REGISTRY[model_name]['name']}")
        else:
            model_path = model_name
            logger.info(f"Loading model from {model_path}")

        # Quantization config
        quantization_config = LLMFactory.get_quantization_config(
            quantize=quantize,
            bits=bits,
        )

        # Load tokenizer
        tokenizer = AutoTokenizer.from_pretrained(
            model_path,
            trust_remote_code=True,
            padding_side="left",
            local_files_only=local_files_only,
        )

        # Ensure pad token exists
        if tokenizer.pad_token is None:
            tokenizer.pad_token = tokenizer.eos_token

        # Load model
        model = AutoModelForCausalLM.from_pretrained(
            model_path,
            quantization_config=quantization_config,
            device_map=device_map,
            torch_dtype=torch_dtype,
            trust_remote_code=True,
            local_files_only=local_files_only,
            **kwargs,
        )

        return model, tokenizer

    @staticmethod
    def list_available_models() -> List[str]:
        """List available models in registry."""
        return list(LLM_REGISTRY.keys())

    @staticmethod
    def get_model_info(model_name: str) -> Dict[str, Any]:
        """Get model information."""
        if model_name in LLM_REGISTRY:
            return LLM_REGISTRY[model_name]
        return {"name": model_name, "path": model_name}


class ReportGenerator(nn.Module):
    """
    LLM-based report generator.

    Args:
        model_name: Model name from registry or path
        quantize: Whether to use quantization
        max_length: Maximum generation length
        device: Device to load model on
        temperature: Sampling temperature
        top_p: Top-p sampling parameter
        local_files_only: Whether to load only from local files (offline mode)
    """

    def __init__(
        self,
        model_name: str = "llama3-8b",
        quantize: bool = True,
        max_length: int = 512,
        device: str = "cuda",
        temperature: float = 0.7,
        top_p: float = 0.9,
        local_files_only: bool = True,
    ):
        super().__init__()
        self.model_name = model_name
        self.quantize = quantize
        self.max_length = max_length
        self.device = device
        self.temperature = temperature
        self.top_p = top_p
        self.local_files_only = local_files_only

        self.model = None
        self.tokenizer = None
        self._load_model()

    def _load_model(self):
        """Load model and tokenizer."""
        self.model, self.tokenizer = LLMFactory.load_model(
            model_name=self.model_name,
            quantize=self.quantize,
            local_files_only=self.local_files_only,
        )

        # Get max length from registry if available
        if self.model_name in LLM_REGISTRY:
            self.model_max_length = LLM_REGISTRY[self.model_name]["max_length"]
        else:
            self.model_max_length = 4096

        logger.info(f"Loaded {self.model_name} with max_length={self.model_max_length}")

    def generate(
        self,
        prompt: str,
        max_new_tokens: Optional[int] = None,
        temperature: Optional[float] = None,
        top_p: Optional[float] = None,
        do_sample: bool = True,
        num_return_sequences: int = 1,
        **kwargs,
    ) -> str:
        """
        Generate report from prompt.

        Args:
            prompt: Input prompt
            max_new_tokens: Maximum new tokens to generate
            temperature: Sampling temperature
            top_p: Top-p sampling parameter
            do_sample: Whether to use sampling
            num_return_sequences: Number of sequences to generate

        Returns:
            Generated text
        """
        max_new_tokens = max_new_tokens or self.max_length
        temperature = temperature or self.temperature
        top_p = top_p or self.top_p

        # Tokenize
        inputs = self.tokenizer(
            prompt,
            return_tensors="pt",
            truncation=True,
            max_length=self.model_max_length - max_new_tokens,
        ).to(self.device)

        # Generate
        with torch.no_grad():
            outputs = self.model.generate(
                **inputs,
                max_new_tokens=max_new_tokens,
                temperature=temperature,
                top_p=top_p,
                do_sample=do_sample,
                num_return_sequences=num_return_sequences,
                pad_token_id=self.tokenizer.pad_token_id,
                eos_token_id=self.tokenizer.eos_token_id,
                **kwargs,
            )

        # Decode
        generated_text = self.tokenizer.decode(
            outputs[0],
            skip_special_tokens=True,
        )

        # Remove prompt from output
        if generated_text.startswith(prompt):
            generated_text = generated_text[len(prompt):].strip()

        return generated_text

    def generate_batch(
        self,
        prompts: List[str],
        batch_size: int = 4,
        **kwargs,
    ) -> List[str]:
        """
        Generate reports for multiple prompts.

        Args:
            prompts: List of input prompts
            batch_size: Batch size for generation
            **kwargs: Additional generation arguments

        Returns:
            List of generated texts
        """
        results = []

        for i in range(0, len(prompts), batch_size):
            batch = prompts[i:i + batch_size]
            for prompt in batch:
                result = self.generate(prompt, **kwargs)
                results.append(result)

        return results

    def create_prompt(
        self,
        instruction: str,
        examples: Optional[List[Tuple[str, str]]] = None,
        input_text: str = "",
        template: str = "default",
    ) -> str:
        """
        Create formatted prompt for generation.

        Args:
            instruction: Task instruction
            examples: List of (input, output) example pairs
            input_text: Current input text
            template: Prompt template style

        Returns:
            Formatted prompt string
        """
        if hasattr(self, 'tokenizer') and self.tokenizer is not None and getattr(self.tokenizer, 'chat_template', None) is not None:
            # Construct a chat history with system, user, assistant messages
            messages = [{"role": "system", "content": instruction}]
            
            if examples:
                for inp, out in examples:
                    messages.append({"role": "user", "content": inp})
                    messages.append({"role": "assistant", "content": out})
            
            if input_text:
                messages.append({"role": "user", "content": input_text})
                
            # Apply standard chat template using the model's tokenizer
            try:
                prompt_str = self.tokenizer.apply_chat_template(
                    messages, 
                    tokenize=False, 
                    add_generation_prompt=True
                )
                return prompt_str
            except Exception as e:
                logger.warning(f"Failed to use apply_chat_template: {e}. Falling back to manual template.")

        # Fallback manual templates if tokenizer chat_template is missing
        if template == "llama3":
            prompt = self._create_llama3_prompt(
                instruction, examples, input_text
            )
        elif template == "vicuna":
            prompt = self._create_vicuna_prompt(
                instruction, examples, input_text
            )
        elif template == "qwen":
            prompt = self._create_qwen_prompt(
                instruction, examples, input_text
            )
        else:
            prompt = self._create_default_prompt(
                instruction, examples, input_text
            )

        return prompt

    def _create_default_prompt(
        self,
        instruction: str,
        examples: Optional[List[Tuple[str, str]]],
        input_text: str,
    ) -> str:
        """Create default prompt format."""
        prompt = f"{instruction}\n\n"

        if examples:
            prompt += "Examples:\n"
            for i, (inp, out) in enumerate(examples):
                prompt += f"\nExample {i+1}:\n"
                prompt += f"Input: {inp}\n"
                prompt += f"Output: {out}\n"

        if input_text:
            prompt += f"\nNow generate for:\n{input_text}\n"

        return prompt

    def _create_llama3_prompt(
        self,
        instruction: str,
        examples: Optional[List[Tuple[str, str]]],
        input_text: str,
    ) -> str:
        """Create Llama-3 style prompt."""
        prompt = "<|begin_of_text|><|start_header_id|>system<|end_header_id|>\n\n"
        prompt += instruction
        prompt += "<|eot_id|>"

        if examples:
            for inp, out in examples:
                prompt += "<|start_header_id|>user<|end_header_id|>\n\n"
                prompt += inp
                prompt += "<|eot_id|><|start_header_id|>assistant<|end_header_id|>\n\n"
                prompt += out
                prompt += "<|eot_id|>"

        if input_text:
            prompt += "<|start_header_id|>user<|end_header_id|>\n\n"
            prompt += input_text
            prompt += "<|eot_id|><|start_header_id|>assistant<|end_header_id|>\n\n"

        return prompt

    def _create_vicuna_prompt(
        self,
        instruction: str,
        examples: Optional[List[Tuple[str, str]]],
        input_text: str,
    ) -> str:
        """Create Vicuna style prompt."""
        prompt = f"A chat between a curious user and an artificial intelligence assistant. "
        prompt += f"The assistant gives helpful, detailed, and polite answers to the user's questions.\n\n"
        prompt += f"USER: {instruction}\n"

        if examples:
            for inp, out in examples:
                prompt += f"\nUSER: {inp}\n"
                prompt += f"ASSISTANT: {out}\n"

        if input_text:
            prompt += f"\nUSER: {input_text}\n"

        prompt += "ASSISTANT:"
        return prompt

    def _create_qwen_prompt(
        self,
        instruction: str,
        examples: Optional[List[Tuple[str, str]]],
        input_text: str,
    ) -> str:
        """Create Qwen style prompt."""
        prompt = "<|im_start|>system\n"
        prompt += instruction
        prompt += "<|im_end|>\n"

        if examples:
            for inp, out in examples:
                prompt += "<|im_start|>user\n"
                prompt += inp
                prompt += "<|im_end|>\n"
                prompt += "<|im_start|>assistant\n"
                prompt += out
                prompt += "<|im_end|>\n"

        if input_text:
            prompt += "<|im_start|>user\n"
            prompt += input_text
            prompt += "<|im_end|>\n"

        prompt += "<|im_start|>assistant\n"
        return prompt

    def get_model_info(self) -> Dict[str, Any]:
        """Get model information."""
        return LLMFactory.get_model_info(self.model_name)

    def count_parameters(self, trainable_only: bool = False) -> int:
        """Count model parameters."""
        if trainable_only:
            return sum(p.numel() for p in self.model.parameters() if p.requires_grad)
        return sum(p.numel() for p in self.model.parameters())
