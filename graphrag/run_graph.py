"""Сравнение поиска по графу и гибридов при разном числе чанков в контексте."""

import json
import pickle
from functools import partial
from pathlib import Path
from statistics import mean

from graphrag.baselines import BM25Retriever, VectorRetriever
from graphrag.chunks import build_chunks
from graphrag.common import load_corpus, load_queries
from graphrag.evaluate import evaluate, print_report
from graphrag.graph_build import GRAPH_PATH
from graphrag.graph_retrieval import GraphRetriever, HybridRetriever

RESULTS = Path("graphrag/results/graph.json")
TOP_N = (2, 4, 8, 16)


def main() -> None:
	docs = load_corpus()
	queries = load_queries(docs)
	chunks = build_chunks(docs)
	with GRAPH_PATH.open("rb") as f:
		graph = pickle.load(f)

	bm25 = BM25Retriever(chunks)
	vector = VectorRetriever(chunks)
	graph_only = GraphRetriever(chunks, graph)
	graph_hop = GraphRetriever(chunks, graph, hop_weight=0.3)

	matched = [len(graph_only.match(q["query"])) for q in queries]
	print(f"Сущностей графа в вопросе в среднем: {mean(matched):.1f}")
	print(f"Вопросов без единой сущности: {sum(m == 0 for m in matched)}")

	methods = {
		"graph": graph_only,
		"graph+hop": graph_hop,
		"hybrid bm25+graph": HybridRetriever(chunks, [bm25, graph_only]),
		"hybrid bm25+vector": HybridRetriever(chunks, [bm25, vector]),
		"hybrid bm25+vector+graph": HybridRetriever(chunks, [bm25, vector, graph_only]),
	}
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
