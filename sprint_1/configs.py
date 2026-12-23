from typing import TypedDict

from pydantic import BaseModel


class CardSourceData(TypedDict):
    product_id: str
    title: str
    category: str
    attributes: list[str]
    reviews: list[str]


class ModelCard(BaseModel):
    description: str
    pros: list[str]
    cons: list[str]
    tags: list[str]


class Card(ModelCard):
    product_id: str


class PromptConfig(TypedDict):
    task_desctiption: str
    template: str
    requirements: str
    format: str


class CardConstraints(BaseModel):
    min_symbols: int = 120
    max_symbols: int = 700
    min_pros: int = 2
    max_pros: int = 5
    min_cons: int = 1
    max_cons: int = 3
    min_tags: int = 3
    max_tags: int = 8


class ModelInferenceParams(TypedDict):
    reasoning_effor: str
    extra_body: dict | None
    top_p: float
    top_k: int
    max_tokens: int
    model: str
    temperature: float
    stream_options: dict | None


class UsageStats(BaseModel):
    completion_tokens: int
    prompt_tokens: int
    total_tokens: int
    cached_tokens: int
