"""Общие функции: загрузка данных и подсчёт токенов."""

import json
from functools import lru_cache
from pathlib import Path

import tiktoken

DATA_DIR = Path("graphrag/data")


def read_jsonl(path: Path) -> list[dict]:
	with path.open(encoding="utf-8") as f:
		return [json.loads(line) for line in f]


def load_corpus() -> list[dict]:
	"""Статьи корпуса; id статьи — её номер в списке."""
	docs = read_jsonl(DATA_DIR / "corpus.jsonl")
	for i, doc in enumerate(docs):
		doc["id"] = i
	return docs


def load_queries(docs: list[dict]) -> list[dict]:
	"""Вопросы с множеством id статей-доказательств (связь по url)."""
	url_to_id = {doc["url"]: doc["id"] for doc in docs}
	print(f"Статей: {len(docs)}, уникальных url: {len(url_to_id)}")
	queries = read_jsonl(DATA_DIR / "queries.jsonl")
	missing = 0
	for q in queries:
		q["relevant"] = set()
		for ev in q["evidence_list"]:
			if ev["url"] in url_to_id:
				q["relevant"].add(url_to_id[ev["url"]])
			else:
				missing += 1
	print(f"Доказательств, не найденных в корпусе: {missing}")
	return queries


@lru_cache
def _encoder() -> tiktoken.Encoding:
	return tiktoken.get_encoding("cl100k_base")


def count_tokens(text: str) -> int:
	return len(_encoder().encode(text))
