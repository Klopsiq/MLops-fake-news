"""Прогон оптимизаций: чанки по одному на статью и ранний выход на null_query."""

import json
from functools import partial
from pathlib import Path

from graphrag.baselines import BM25Retriever, VectorRetriever
from graphrag.chunks import build_chunks
from graphrag.common import load_corpus, load_queries
from graphrag.evaluate import evaluate, print_report
from graphrag.graph_retrieval import HybridRetriever
from graphrag.optimize import DiverseRetriever, EarlyExitRetriever, calibrate

RESULTS = Path("graphrag/results/optimized.json")
TOP_N = (2, 4, 8, 16)


def main() -> None:
	docs = load_corpus()
	queries = load_queries(docs)
	chunks = build_chunks(docs)
	bm25 = BM25Retriever(chunks)
	vector = VectorRetriever(chunks)
	bm25_one = DiverseRetriever(bm25, max_per_doc=1)

	methods = {
		"bm25, 1 chunk/doc": bm25_one,
		"bm25, 2 chunks/doc": DiverseRetriever(bm25, max_per_doc=2),
		"hybrid bm25+vector, 1 chunk/doc": DiverseRetriever(
			HybridRetriever(chunks, [bm25, vector]), max_per_doc=1
		),
	}
	for rate in (0.02, 0.05):
		early = EarlyExitRetriever(bm25_one, vector)
		early.threshold = calibrate(early, queries, max_false_reject=rate)
		methods[f"bm25, 1 chunk/doc, early exit {rate:.0%}"] = early

	rows = []
	for name, retriever in methods.items():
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
