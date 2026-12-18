"""Оценка поиска: Recall@k, Hit@k, MRR и токены на запрос."""

from collections import defaultdict
from collections.abc import Callable
from statistics import mean

from graphrag.common import count_tokens

# Ретривер: вопрос -> (id статей по убыванию релевантности, контекст для LLM)
Retriever = Callable[[str], tuple[list[int], str]]
KS = (4, 10)


def score_query(ranked: list[int], relevant: set[int]) -> dict[str, float]:
	scores = {}
	for k in KS:
		found = set(ranked[:k]) & relevant
		scores[f"recall@{k}"] = len(found) / len(relevant)
		scores[f"hit@{k}"] = float(bool(found))
	scores["mrr"] = 0.0
	for rank, doc_id in enumerate(ranked, start=1):
		if doc_id in relevant:
			scores["mrr"] = 1 / rank
			break
	return scores


def evaluate(retriever: Retriever, queries: list[dict]) -> dict[str, dict]:
	by_type = defaultdict(list)
	tokens = []
	abstained = []
	for q in queries:
		ranked, context = retriever(q["query"])
		tokens.append(count_tokens(q["query"]) + count_tokens(context))
		if q["relevant"]:
			by_type[q["question_type"]].append(score_query(ranked, q["relevant"]))
		else:
			abstained.append(float(not ranked))

	result = {}
	all_scores = [s for scores in by_type.values() for s in scores]
	for name, scores in [*sorted(by_type.items()), ("all", all_scores)]:
		result[name] = {m: mean(s[m] for s in scores) for m in scores[0]}
	result["null_query"] = {"abstain_rate": mean(abstained)}
	result["tokens"] = {"mean_per_query": mean(tokens)}
	return result


def print_report(name: str, result: dict[str, dict]) -> None:
	print(f"\n== {name}")
	for group, metrics in result.items():
		line = ", ".join(f"{m}={v:.3f}" for m, v in metrics.items())
		print(f"{group:18} {line}")
