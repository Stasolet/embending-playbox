from typing import TypedDict
from collections import Counter

from pathlib import Path

from utils.llama import Llama
import faiss
import tqdm

class Chunk(TypedDict):
    text: str
    source: str

llama = Llama("http://podsos:8083")

DOCS_DIR = Path("/home/esm/work/proj/ollama/docs")

documents = []
for path in sorted(DOCS_DIR.rglob("*")):
    if path.suffix.lower() in {".md", ".mdx"}:
        text = path.read_text(encoding="utf-8")
        documents.append({"path": str(path), "text": text})

print(f"Загружено документов: {len(documents)}")

chunks: list[Chunk] = []
for doc in documents:
    for chunk in llama.chunk_markdown(doc["text"], max_chars=500):
        chunks.append({
            "text": chunk,
            "source": doc["path"],
        })


print(f"Всего чанков: {len(chunks)}")
print(f"Средняя длина чанка: {sum(len(c['text']) for c in chunks) // len(chunks)} символов") 

# len(documents)

cntr = Counter((c["source"] for c in chunks))
for elem in cntr.most_common(3):
    print(elem)


embeds = []
chunk_count = len(chunks)

p = tqdm(total=chunk_count, desc="Обработка чанков")

char_to_token = 3
processed_chunks = 0
current_chunk_idx = 0
while processed_chunks < chunk_count:
    batch = []
    current_tokens = 0
    batch_ready = False
    while not batch_ready:
        current_chunk = chunks[current_chunk_idx]["text"]
        batch.append(current_chunk)
        current_tokens += len(current_chunk) * char_to_token

        istina_tokens = len(current_chunk) * char_to_token

    # оценить

    # поправить char_to_token

    processed_chunks += len(batch)
