"""Загрузка MultiHopRAG и первичный осмотр данных."""

import json
from collections import Counter
from pathlib import Path

from datasets import load_dataset

DATA_DIR = Path("graphrag/data")


def main() -> None:
	DATA_DIR.mkdir(parents=True, exist_ok=True)
	corpus = load_dataset("yixuantt/MultiHopRAG", "corpus", split="train")
	queries = load_dataset("yixuantt/MultiHopRAG", "MultiHopRAG", split="train")
	corpus.to_json(DATA_DIR / "corpus.jsonl", force_ascii=False)
	queries.to_json(DATA_DIR / "queries.jsonl", force_ascii=False)

	print("Статей:", len(corpus), "| поля:", corpus.column_names)
	print("Вопросов:", len(queries), "| поля:", queries.column_names)
	print("Типы вопросов:", Counter(queries["question_type"]))
	sizes = Counter(len(q) for q in queries["evidence_list"])
	print("Доказательств на вопрос:", sorted(sizes.items()))
	print(json.dumps(queries[0], ensure_ascii=False, indent=2, default=str)[:1500])


if __name__ == "__main__":
	main()
