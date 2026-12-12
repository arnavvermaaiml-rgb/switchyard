"""The dataset format: a TOML manifest plus one JSON example per line."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

TaskType = Literal["classification", "extraction", "generation"]
Split = Literal["dev", "test"]
# Who wrote an example's input: the dataset author by hand, an LLM draft the author
# then checked, or a public source. Reports show each origin as its own slice.
Origin = Literal["author", "llm_draft", "public"]
Scalar = str | int | float | bool | None


class Example(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    id: str = Field(min_length=1)
    input: str = Field(min_length=1)
    # A label for classification, an object of fields for extraction,
    # a reference answer for generation.
    gold: str | dict[str, Scalar]
    slices: tuple[str, ...] = ()
    # Set when the source already has official splits. Otherwise assigned by hash.
    split: Split | None = None
    written_by: Origin | None = None


class Manifest(BaseModel):
    model_config = ConfigDict(frozen=True, extra="forbid")

    name: str = Field(pattern=r"^[a-z0-9_\-]+$")
    task: TaskType
    description: str
    source: str
    license: str
    license_url: str | None = None
    citation: str | None = None
    labels: tuple[str, ...] | None = None
    system_prompt: str | None = None
    # Or read the system prompt from a file in the dataset folder (one source of truth
    # for a long policy text). The file's bytes are part of the dataset hash.
    system_prompt_file: str | None = None
    prompt_template: str
    max_tokens: int = Field(default=256, gt=0)
    test_fraction: float = Field(default=0.5, gt=0, lt=1)
    examples_file: str = "examples.jsonl"

    @model_validator(mode="after")
    def _check(self) -> Manifest:
        if self.system_prompt is not None and self.system_prompt_file is not None:
            raise ValueError("give system_prompt or system_prompt_file, not both")
        if "{input}" not in self.prompt_template:
            raise ValueError("prompt_template must contain {input}")
        if self.task == "classification":
            if not self.labels:
                raise ValueError("classification datasets need a non-empty labels list")
            if len(set(self.labels)) != len(self.labels):
                raise ValueError("labels must be unique")
        if "{labels}" in self.prompt_template and not self.labels:
            raise ValueError("prompt_template uses {labels} but no labels are given")
        return self

    def render(self, text: str) -> str:
        """Fill the template. Plain replace, so braces inside the input are safe."""
        prompt = self.prompt_template.replace("{labels}", "\n".join(self.labels or ()))
        return prompt.replace("{input}", text)
