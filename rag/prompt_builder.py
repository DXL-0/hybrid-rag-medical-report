"""
Prompt Builder for Hybrid-RAG Medical Report Generation.

Constructs prompts for report generation using various templates:
- Naive RAG: Simple concatenation of retrieved reports
- Reasoning RAG: Step-by-step reasoning prompts
- Difference-Aware RAG: Emphasizes differences between cases
"""

from dataclasses import dataclass
from enum import Enum
from typing import Any, Dict, List, Optional, Tuple, Union

from utils.logger import get_logger

logger = get_logger(__name__)


class PromptTemplate(Enum):
    """Available prompt templates."""
    NAIVE = "naive"
    REASONING = "reasoning"
    DIFFERENCE_AWARE = "difference_aware"
    STRUCTURED = "structured"
    CLINICAL = "clinical"


@dataclass
class PromptConfig:
    """Configuration for prompt construction."""
    max_examples: int = 5
    min_examples: int = 1
    max_report_length: int = 512
    include_findings: bool = True
    include_impression: bool = True
    instruction_style: str = "detailed"  # 'brief', 'detailed', 'clinical'


# Default prompt templates
PROMPT_TEMPLATES = {
    PromptTemplate.NAIVE: """You are an expert radiologist. Generate a radiology report for the following chest X-ray image.

{examples}

Generate a report for the current image:""",


    PromptTemplate.REASONING: """You are an expert radiologist. Analyze the chest X-ray image and generate a detailed report.

Follow this systematic approach:
1. First, identify the main anatomical structures visible
2. Then, describe any abnormalities or findings
3. Finally, provide your clinical impression

Reference cases:
{examples}

Now analyze the current image and generate a report following the above approach:""",


    PromptTemplate.DIFFERENCE_AWARE: """You are an expert radiologist. Generate a radiology report by comparing the current image with similar reference cases.

Reference cases:
{examples}

Key differences from reference cases:
{differences}

Based on the reference cases and identified differences, generate a radiology report for the current image:""",


    PromptTemplate.STRUCTURED: """You are an expert radiologist. Generate a structured radiology report.

Report Format:
- FINDINGS: Describe all observed findings in detail
- IMPRESSION: Provide a concise clinical impression

Reference cases:
{examples}

Generate a structured report for the current image:

FINDINGS:""",


    PromptTemplate.CLINICAL: """Clinical History: {clinical_history}

You are reviewing a chest X-ray. Based on similar cases:

{examples}

Provide your radiological findings and clinical impression:""",
}


class PromptBuilder:
    """
    Builder class for constructing prompts for report generation.

    Args:
        template: Prompt template type
        config: Prompt configuration
        custom_template: Custom template string
    """

    def __init__(
        self,
        template: Union[str, PromptTemplate] = PromptTemplate.DIFFERENCE_AWARE,
        config: Optional[PromptConfig] = None,
        custom_template: Optional[str] = None,
    ):
        if isinstance(template, str):
            template = PromptTemplate(template)

        self.template = template
        self.config = config or PromptConfig()
        self.custom_template = custom_template

    def build(
        self,
        examples: List[Dict[str, Any]],
        differences: Optional[str] = None,
        clinical_history: Optional[str] = None,
        max_examples: Optional[int] = None,
        template: Optional[Union[str, PromptTemplate]] = None,
    ) -> str:
        """
        Build prompt for report generation.

        Args:
            examples: List of example dictionaries with 'report' and optional metadata
            differences: Description of differences from reference cases
            clinical_history: Optional clinical history
            max_examples: Override default max_examples
            template: Optional template to use (overrides self.template)

        Returns:
            Constructed prompt string
        """
        max_examples = max_examples or self.config.max_examples

        # Format examples
        examples_text = self._format_examples(examples[:max_examples])

        # Determine which template to use
        if self.custom_template:
            template_str = self.custom_template
        elif template is not None:
            if isinstance(template, str):
                template = PromptTemplate(template)
            template_str = PROMPT_TEMPLATES[template]
        else:
            template_str = PROMPT_TEMPLATES[self.template]

        # Build prompt
        prompt = template_str.format(
            examples=examples_text,
            differences=differences or "No significant differences identified.",
            clinical_history=clinical_history or "Not provided",
        )

        return prompt

    def _format_examples(self, examples: List[Dict[str, Any]]) -> str:
        """
        Format examples for prompt.

        Args:
            examples: List of example dictionaries

        Returns:
            Formatted examples string
        """
        formatted = []

        for i, example in enumerate(examples):
            text = f"\n--- Reference Case {i + 1} ---\n"

            # Add report
            report = example.get("report", "")
            if self.config.max_report_length and len(report) > self.config.max_report_length:
                report = report[:self.config.max_report_length] + "..."

            text += f"Report: {report}\n"

            # Add findings if configured
            if self.config.include_findings and "findings" in example:
                text += f"Findings: {example['findings']}\n"

            # Add impression if configured
            if self.config.include_impression and "impression" in example:
                text += f"Impression: {example['impression']}\n"

            # Add labels if available
            if "labels" in example:
                labels = example["labels"]
                if isinstance(labels, list):
                    # Convert all items to strings (handles floats, ints, etc.)
                    labels_str = [str(l) for l in labels]
                    text += f"Labels: {', '.join(labels_str)}\n"

            formatted.append(text)

        return "".join(formatted)

    def build_with_differences(
        self,
        examples: List[Dict[str, Any]],
        differences: List[Dict[str, Any]],
        max_examples: Optional[int] = None,
    ) -> str:
        """
        Build difference-aware prompt.

        Args:
            examples: List of example dictionaries
            differences: List of difference descriptions
            max_examples: Override default max_examples

        Returns:
            Constructed prompt string
        """
        max_examples = max_examples or self.config.max_examples

        # Format examples with differences
        formatted = []

        for i, (example, diff) in enumerate(zip(examples[:max_examples], differences[:max_examples])):
            text = f"\n--- Reference Case {i + 1} ---\n"
            text += f"Report: {example.get('report', '')}\n"

            if diff:
                text += f"Key difference from current case: {diff}\n"

            formatted.append(text)

        examples_text = "".join(formatted)
        differences_text = self._format_differences(differences[:max_examples])

        # Use difference-aware template
        template = PROMPT_TEMPLATES[PromptTemplate.DIFFERENCE_AWARE]

        return template.format(
            examples=examples_text,
            differences=differences_text,
        )

    def _format_differences(self, differences: List[Dict[str, Any]]) -> str:
        """
        Format differences for prompt.

        Args:
            differences: List of difference descriptions

        Returns:
            Formatted differences string
        """
        if not differences:
            return "No differences identified."

        formatted = []
        for i, diff in enumerate(differences):
            if isinstance(diff, dict):
                text = f"{i + 1}. {diff.get('description', str(diff))}"
            else:
                text = f"{i + 1}. {diff}"
            formatted.append(text)

        return "\n".join(formatted)

    def build_naive(
        self,
        reports: List[str],
        max_reports: int = 5,
    ) -> str:
        """
        Build naive RAG prompt.

        Args:
            reports: List of similar reports
            max_reports: Maximum number of reports to include

        Returns:
            Naive RAG prompt string
        """
        examples = [{"report": r} for r in reports[:max_reports]]
        return self.build(examples, template=PromptTemplate.NAIVE)

    def build_reasoning(
        self,
        examples: List[Dict[str, Any]],
        steps: Optional[List[str]] = None,
    ) -> str:
        """
        Build reasoning RAG prompt.

        Args:
            examples: List of example dictionaries
            steps: Optional custom reasoning steps

        Returns:
            Reasoning RAG prompt string
        """
        prompt = self.build(examples, template=PromptTemplate.REASONING)

        if steps:
            steps_text = "\n".join(f"{i+1}. {s}" for i, s in enumerate(steps))
            prompt = prompt.replace(
                "Follow this systematic approach:",
                f"Follow this systematic approach:\n{steps_text}"
            )

        return prompt

    def add_instruction(
        self,
        prompt: str,
        instruction: str,
        position: str = "beginning",
    ) -> str:
        """
        Add custom instruction to prompt.

        Args:
            prompt: Existing prompt
            instruction: Instruction to add
            position: Where to add ('beginning', 'end')

        Returns:
            Modified prompt
        """
        if position == "beginning":
            return f"{instruction}\n\n{prompt}"
        else:
            return f"{prompt}\n\n{instruction}"

    def truncate_prompt(
        self,
        prompt: str,
        max_tokens: int = 4096,
        tokenizer=None,
    ) -> str:
        """
        Truncate prompt to fit within token limit.

        Args:
            prompt: Prompt to truncate
            max_tokens: Maximum number of tokens
            tokenizer: Tokenizer to use (uses word split if None)

        Returns:
            Truncated prompt
        """
        if tokenizer:
            tokens = tokenizer.encode(prompt)
            if len(tokens) <= max_tokens:
                return prompt
            return tokenizer.decode(tokens[:max_tokens])
        else:
            words = prompt.split()
            # Approximate: 1 token ≈ 0.75 words
            max_words = int(max_tokens * 0.75)
            if len(words) <= max_words:
                return prompt
            return " ".join(words[:max_words])


def create_prompt_builder(
    template: str = "difference_aware",
    max_examples: int = 5,
    **kwargs,
) -> PromptBuilder:
    """
    Factory function to create prompt builder.

    Args:
        template: Template type
        max_examples: Maximum examples to include
        **kwargs: Additional configuration

    Returns:
        PromptBuilder instance
    """
    config = PromptConfig(max_examples=max_examples, **kwargs)
    return PromptBuilder(template=template, config=config)
