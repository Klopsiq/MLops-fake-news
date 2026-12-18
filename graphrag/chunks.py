"""Нарезка статей на чанки (фрагменты) для поиска."""

from datetime import UTC, datetime

from graphrag.common import count_tokens

MAX_CHUNK_TOKENS = 256


def fmt_date(value: object) -> str:
	"""Дата публикации как ГГГГ-ММ-ДД (в jsonl она может лежать числом в мс)."""
	if isinstance(value, int | float):
		return datetime.fromtimestamp(value / 1000, tz=UTC).date().isoformat()
	return str(value)[:10]


def make_chunk(doc_id: int, header: str, paragraphs: list[str]) -> dict:
	return {"doc_id": doc_id, "text": header + "\n" + "\n".join(paragraphs)}


def build_chunks(docs: list[dict], max_tokens: int = MAX_CHUNK_TOKENS) -> list[dict]:
	"""Абзацы статьи собираются в чанки, пока не наберётся max_tokens."""
	chunks = []
	for doc in docs:
		header = f"{doc['title']} ({doc['source']}, {fmt_date(doc['published_at'])})"
		paragraphs = [p.strip() for p in doc["body"].split("\n") if p.strip()]
		current: list[str] = []
		size = 0
		for p in paragraphs:
			p_size = count_tokens(p)
			if current and size + p_size > max_tokens:
				chunks.append(make_chunk(doc["id"], header, current))
				current, size = [], 0
			current.append(p)
			size += p_size
		if current:
			chunks.append(make_chunk(doc["id"], header, current))
	return chunks
