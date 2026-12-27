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
    min_descr_sentences: int = 2
    max_descr_sentences: int = 5
    min_pros: int = 2
    max_pros: int = 5
    min_cons: int = 1
    max_cons: int = 3
    min_tags: int = 3
    max_tags: int = 8


class Anomalies(TypedDict, total=False):
    invalid_json: bool
    had_newlines: bool
    markdown_wrapped: bool
    has_chinese: bool
    too_few_descr_sentences: bool
    too_many_descr_sentences: bool
    too_few_pros: bool
    too_many_pros: bool
    too_few_tags: bool
    too_many_tags: bool
    too_few_cons: bool
    too_many_cons: bool


class ModelInferenceParams(TypedDict, total=False):
    reasoning_effort: str
    extra_body: dict
    top_p: float
    top_k: int
    max_tokens: int
    model: str
    temperature: float
    frequency_penalty: float
    stream_options: dict


class UsageStats(BaseModel):
    completion_tokens: int
    prompt_tokens: int
    total_tokens: int
    cached_tokens: int


class Creds(BaseModel):
    url: str
    api_key: str | None = None
    model: str
