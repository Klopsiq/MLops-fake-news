"""Прогон бейзлайнов (BM25, векторы) при разном числе чанков в контексте."""

import json
from functools import partial
from pathlib import Path
from statistics import mean

from graphrag.baselines import BM25Retriever, VectorRetriever
from graphrag.chunks import build_chunks
from graphrag.common import count_tokens, load_corpus, load_queries
from graphrag.evaluate import evaluate, print_report

RESULTS = Path("graphrag/results/baselines.json")
TOP_N = (2, 4, 8, 16)


def main() -> None:
	docs = load_corpus()
	queries = load_queries(docs)
	chunks = build_chunks(docs)
	sizes = [count_tokens(c["text"]) for c in chunks]
	print(f"Чанков: {len(chunks)}, токенов в чанке в среднем: {mean(sizes):.0f}")
	print(f"Токенов во всём корпусе: {sum(sizes)}")

	rows = []
	for name, cls in [("bm25", BM25Retriever), ("vector", VectorRetriever)]:
		retriever = cls(chunks)
		for n in TOP_N:
			result = evaluate(partial(retriever, top_n=n), queries)
			print_report(f"{name}, top_n={n}", result)
			flat = {f"{g}.{m}": v for g, ms in result.items() for m, v in ms.items()}
			rows.append({"method": name, "top_n": n, **flat})

	RESULTS.parent.mkdir(parents=True, exist_ok=True)
	RESULTS.write_text(json.dumps(rows, indent=2, ensure_ascii=False) + "\n")
	print(f"\nРезультаты сохранены в {RESULTS}")


if __name__ == "__main__":
	main()
