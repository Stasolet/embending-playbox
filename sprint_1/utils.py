import asyncio
import json
import re
import time
from collections.abc import AsyncIterator
from copy import deepcopy
from typing import TYPE_CHECKING

from configs import UsageStats
from openai.types import CompletionUsage
from openai.types.chat import ChatCompletionChunk

if TYPE_CHECKING:
    from .configs import CardSourceData, PromptConfig


def count_sentences(text):
    """Число предложений в тексте. Точка внутри числа концом предложения не считается."""
    return len([s for s in re.split(r"[.!?]+(?!\d)", text) if s.strip()])


async def run_concurrent(items, concurrency, generate_one):
    """Отправляет запросы параллельно, не больше `concurrency` одновременно.

    generate_one — ваша асинхронная функция, принимает один товар и возвращает
    словарь с результатом. Возвращает список результатов и общее время прогона.
    """
    sem = asyncio.Semaphore(concurrency)

    async def wrapped(item):
        async with sem:
            return await generate_one(item)

    started = time.perf_counter()
    results = await asyncio.gather(*[wrapped(it) for it in items])
    return results, time.perf_counter() - started


def build_messages(data: "CardSourceData", config: "PromptConfig") -> tuple[str, str]:
    source_data = deepcopy(data)
    product_id = source_data.pop("product_id")

    messages = []
    template = json.dumps(config["template"], ensure_ascii=False)
    requirements = json.dumps(config["requirements"], ensure_ascii=False)
    prompt = f"{config['task_desctiption']}\n constraints for result: {requirements}\n. You must follow template: {template}"
    messages.append({"role": "system", "content": prompt})

    source_data = json.dumps(source_data, ensure_ascii=False)
    source_data_content = f"summary source data: {source_data}"
    messages.append({"role": "user", "content": source_data_content})

    return messages, product_id


def unwrap_markdown_json(text: str) -> tuple[str, bool]:
    """Find JSON wrapped in markdown fences or stray prose and return it bare.

    Returns (clean_text, anomaly_found). If no JSON is detected, the text is
    returned unchanged and the flag is False.
    """
    stripped = text.strip()

    # Case 1: fenced block ```json ... ``` (or plain ```)
    fence = re.search(r"```(?:json)?\s*(.*?)\s*```", stripped, re.DOTALL)
    if fence:
        return fence.group(1).strip(), True

    # Case 2: no fences, but the answer is prose around a JSON object/array
    first = stripped.find("{")
    last = stripped.rfind("}")
    if first != -1 and last > first:
        candidate = stripped[first : last + 1]
        try:
            json.loads(candidate)
            return candidate, first > 0 or last < len(stripped) - 1
        except json.JSONDecodeError:
            pass

    return stripped, False


def strip_newlines(text: str) -> tuple[str, bool]:
    """Collapse all newline characters to single spaces.

    Returns (clean_text, anomaly_found). Sequences of whitespace around the
    removed newline are squashed, so minified JSON stays minified.
    """
    cleaned = re.sub(r"\s*\n\s*", " ", text).strip()
    return cleaned, ("\n" in text)


def sanitize_generation(text: str, expect_json: bool = True) -> tuple[str, dict]:
    """Run all anomaly checks and count them.

    Returns (clean_text, stats) where stats holds one boolean/flag per check
    plus a total, so anomaly rate can be tracked per generation batch.
    """
    stats = {"markdown_wrapped": False, "had_newlines": False, "invalid_json": False}

    if expect_json:
        text, stats["markdown_wrapped"] = unwrap_markdown_json(text)
        text, stats["had_newlines"] = strip_newlines(text)
        try:
            json.loads(text)
        except json.JSONDecodeError:
            stats["invalid_json"] = True
    else:
        text, stats["had_newlines"] = strip_newlines(text)

    stats["total"] = sum(v is True for v in stats.values())
    return text, stats


async def parse_stream(stream: AsyncIterator[ChatCompletionChunk]):
    output_content = []
    reasoning_chunks = []
    chunks = []

    think_started = False
    think_ended = False

    stats = None
    async for chunk in stream:
        chunk: ChatCompletionChunk
        chunks.append(chunk)
        if not chunk.choices:
            if chunk.usage:
                usage: CompletionUsage = chunk.usage
                stats = UsageStats(
                    completion_tokens=usage.completion_tokens,
                    prompt_tokens=usage.prompt_tokens,
                    total_tokens=usage.total_tokens,
                    cached_tokens=usage.prompt_tokens_details.cached_tokens,
                )
                print("\n=== USAGE ===")
                print(stats.model_dump_json())
            continue
        delta = chunk.choices[0].delta
        thinking = (
            delta.model_extra.get("reasoning_content") if delta.model_extra else None
        )
        content = None
        if thinking:
            if not think_started:
                print("=== THINKING ===", flush=True)
                think_started = True
            content = thinking
            reasoning_chunks.append(chunk)
        elif delta.content:
            if not think_ended and think_started:
                print("\n=== THINKING END ===", flush=True)
                think_ended = True

            content = delta.content
            output_content.append(content)
        if content:
            print(content or "", end="", flush=True)

    result = "".join(output_content)

    return result, stats
