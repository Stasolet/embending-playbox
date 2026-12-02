from collections import Counter
from pathlib import Path
from typing import TypedDict

import tqdm
from loguru import logger
from transformers import AutoTokenizer

from utils.llama import Llama

MAGIC_BATCH_RESERVE = 42


class Chunk(TypedDict):
    text: str
    source: str


llama = Llama("http://podsos:8083")

DOCS_DIR = Path(r"R:\proj\ollama\docs")

documents = []
for path in sorted(DOCS_DIR.rglob("*")):
    if path.suffix.lower() in {".md", ".mdx"}:
        text = path.read_text(encoding="utf-8")
        documents.append({"path": str(path), "text": text})

print(f"Загружено документов: {len(documents)}")

chunks: list[Chunk] = []
for doc in documents:
    for chunk in llama.chunk_markdown(doc["text"], max_chars=500):
        chunks.append(
            {
                "text": chunk,
                "source": doc["path"],
            }
        )


print(f"Всего чанков: {len(chunks)}")
print(
    f"Средняя длина чанка: {sum(len(c['text']) for c in chunks) // len(chunks)} символов"
)

cntr = Counter(c["source"] for c in chunks)
for elem in cntr.most_common(3):
    print(elem)


embeds = []
chunk_count = len(chunks)

p = tqdm.tqdm(total=chunk_count, desc="Обработка чанков")
tok = AutoTokenizer.from_pretrained("Qwen/Qwen3-Embedding-0.6B")

processed_chunks = 0
processed_tokens = 0
current_chunk_idx = 0
max_batch_size = llama.context_size - MAGIC_BATCH_RESERVE
while processed_chunks < chunk_count:
    batch = []
    batch_tokens = 0
    while current_chunk_idx < chunk_count:
        current_chunk = chunks[current_chunk_idx]["text"]
        chunk_tokens_count = len(tok.encode(current_chunk))
        if chunk_tokens_count > max_batch_size:
            logger.warning(
                f"Chunk {current_chunk_idx} is too big with size {chunk_tokens_count} it will spit"
            )
            chunks.append(chunk[chunk_tokens_count // 2 :])
            chunk_count += 1
            p.total += 1
            chunks[current_chunk_idx] = chunk[: chunk_tokens_count // 2]
        if (batch_tokens + chunk_tokens_count) > max_batch_size:
            break
        batch_tokens += chunk_tokens_count
        batch.append(current_chunk)
        current_chunk_idx += 1

    result = llama.embed(batch)
    embeds.extend(item["embedding"] for item in result["data"])
    current_batch_size = len(batch)
    processed_chunks += current_batch_size
    processed_tokens += batch_tokens
    p.set_description(
        f"Обработка чанков | обработано ток.: {processed_tokens} | батч ток. {batch_tokens}"
    )
    p.update(current_batch_size)
