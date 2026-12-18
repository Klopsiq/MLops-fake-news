"""Проверка метрик на оракуле и случайном ретривере."""

import random

from graphrag.common import load_corpus, load_queries
from graphrag.evaluate import evaluate, print_report


def main() -> None:
	docs = load_corpus()
	queries = load_queries(docs)
	gold = {q["query"]: sorted(q["relevant"]) for q in queries}
	rng = random.Random(42)

	def oracle(query: str) -> tuple[list[int], str]:
		return gold[query], ""

	def random_retriever(query: str) -> tuple[list[int], str]:
		return rng.sample(range(len(docs)), 10), ""

	print_report("oracle", evaluate(oracle, queries))
	print_report("random", evaluate(random_retriever, queries))


if __name__ == "__main__":
	main()
