from collections import Counter

from pathlib import Path

from utils.chunk_text import chunk_text

DOCS_DIR = Path("/home/esm/work/proj/ollama/docs")

documents = []
for path in sorted(DOCS_DIR.rglob("*")):
    if path.suffix.lower() in {".md", ".mdx"}:
        text = path.read_text(encoding="utf-8")
        documents.append({"path": str(path), "text": text})

print(f"Загружено документов: {len(documents)}")

chunks = []
for doc in documents:
    for chunk in chunk_text(doc["text"], max_chars=500):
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