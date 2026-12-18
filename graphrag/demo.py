"""Ответ на вопрос вживую: сущности графа, найденные статьи, ответ LLM и токены."""

import argparse
import pickle
import random

from graphrag.baselines import BM25Retriever, VectorRetriever
from graphrag.chunks import build_chunks
from graphrag.common import count_tokens, load_corpus, load_queries
from graphrag.graph_build import GRAPH_PATH
from graphrag.graph_retrieval import GraphRetriever, HybridRetriever
from graphrag.llm import chat
from graphrag.optimize import DiverseRetriever, EarlyExitRetriever

TOP_N = 16
# Порог из calibrate() при допустимых 2% ложных отказов (run_optimized)
EARLY_EXIT_THRESHOLD = 0.636
PROMPT = """Answer the question using the news fragments below.
The question may require combining facts from several fragments.
Give a short answer: Yes/No or a few words.
Reply "Insufficient information" only if the fragments are unrelated to the question.

Fragments:
{context}

Question: {question}
Answer:"""


def top_neighbors(graph: GraphRetriever, node: str, k: int = 3) -> list[str]:
	g = graph.g
	pairs = [
		(g[node][m]["weight"] * graph.idf[m], m)
		for m in g[node]
		if m.startswith("ent:")
	]
	return [m.removeprefix("ent:") for _, m in sorted(pairs, reverse=True)[:k]]


def main() -> None:
	parser = argparse.ArgumentParser()
	parser.add_argument("question", nargs="?", help="свой вопрос на английском")
	parser.add_argument("--type", default="comparison_query", help="тип вопроса")
	parser.add_argument("--seed", type=int, default=None, help="номер примера")
	args = parser.parse_args()

	docs = load_corpus()
	queries = load_queries(docs)
	chunks = build_chunks(docs)
	if args.question:
		question, gold, relevant = args.question, None, set()
	else:
		pool = [q for q in queries if q["question_type"] == args.type]
		q = random.Random(args.seed).choice(pool)
		question, gold, relevant = q["query"], q["answer"], q["relevant"]
	print(f"\nВопрос: {question}")

	with GRAPH_PATH.open("rb") as f:
		graph = GraphRetriever(chunks, pickle.load(f))
	print("\nСущности вопроса в графе (по убыванию IDF) и их главные связи:")
	for node in sorted(graph.match(question), key=lambda n: -graph.idf[n])[:6]:
		links = ", ".join(top_neighbors(graph, node))
		print(f"  {node.removeprefix('ent:')} (idf={graph.idf[node]:.2f}) -> {links}")

	bm25 = BM25Retriever(chunks)
	vector = VectorRetriever(chunks)
	retriever = EarlyExitRetriever(
		DiverseRetriever(HybridRetriever(chunks, [bm25, vector]), max_per_doc=1),
		vector,
		EARLY_EXIT_THRESHOLD,
	)
	ranked, context = retriever(question, top_n=TOP_N)
	similarity = retriever.similarity(question)

	if not ranked:
		print(
			f"\nРанний выход: сходство {similarity:.3f} < {EARLY_EXIT_THRESHOLD}. "
			"Ответа в корпусе нет, LLM не вызывается, токенов контекста: 0."
		)
		answer = "Insufficient information."
	else:
		print(f"\nСходство {similarity:.3f} >= {EARLY_EXIT_THRESHOLD}, найдено статей:")
		for doc_id in ranked:
			mark = "[верная] " if doc_id in relevant else ""
			print(f"  - {mark}{docs[doc_id]['title']} ({docs[doc_id]['source']})")
		if relevant:
			print(f"  Найдено верных: {len(set(ranked) & relevant)} из {len(relevant)}")
		prompt = PROMPT.format(context=context, question=question)
		answer, usage = chat(prompt, max_tokens=64)
		print(
			f"\nТокены: контекст {count_tokens(context)}, "
			f"запрос к LLM {usage.get('prompt_tokens')}, "
			f"ответ {usage.get('completion_tokens')}"
		)

	print(f"\nОтвет LLM: {answer.strip()}")
	if gold is not None:
		print(f"Эталон:    {gold}")


if __name__ == "__main__":
	main()
