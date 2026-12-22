import re
import asyncio, time
import json
from copy import deepcopy
from typing import TYPE_CHECKING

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
