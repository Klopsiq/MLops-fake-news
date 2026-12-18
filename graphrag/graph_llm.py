"""Извлечение сущностей и связей LLM на выборке чанков и оценка стоимости."""

import json
import random
import time
from pathlib import Path
from statistics import mean

from graphrag.chunks import build_chunks
from graphrag.common import count_tokens, load_corpus
from graphrag.graph_build import extract_entities
from graphrag.llm import chat

SAMPLE_SIZE = 100
SEED = 42
STATS_PATH = Path("graphrag/results/llm_graph_stats.json")
SAMPLE_PATH = Path("graphrag/results/llm_graph_sample.json")
PROMPT = """Extract a knowledge graph from the news fragment below.
Return only JSON of the form:
{{"entities": [{{"name": "...", "type": "PERSON|ORG|LOCATION|PRODUCT|EVENT|OTHER"}}],
 "relations": [{{"source": "...", "relation": "...", "target": "..."}}]}}
Use names exactly as written in the text. No explanations.

Fragment:
{text}"""


def parse_json(answer: str) -> dict | None:
	"""Достаёт JSON из ответа модели (даже если он обёрнут в текст или ```)."""
	start, end = answer.find("{"), answer.rfind("}")
	if start == -1 or end == -1:
		return None
	try:
		data = json.loads(answer[start : end + 1])
	except json.JSONDecodeError:
		return None
	return data if isinstance(data, dict) else None


def main() -> None:
	chunks = build_chunks(load_corpus())
	sample = random.Random(SEED).sample(chunks, SAMPLE_SIZE)
	rows, prompt_tok, completion_tok = [], [], []
	failed = usage_from_api = 0
	start = time.perf_counter()
	for i, chunk in enumerate(sample, start=1):
		prompt = PROMPT.format(text=chunk["text"])
		try:
			answer, usage = chat(prompt, max_tokens=1024)
		except OSError as exc:
			print(f"\n{i}: ошибка запроса {type(exc).__name__}")
			failed += 1
			continue
		usage_from_api += bool(usage)
		prompt_tok.append(usage.get("prompt_tokens") or count_tokens(prompt))
		completion_tok.append(usage.get("completion_tokens") or count_tokens(answer))
		graph = parse_json(answer)
		failed += graph is None
		rows.append({"doc_id": chunk["doc_id"], "text": chunk["text"], "graph": graph})
		print(f"{i}/{SAMPLE_SIZE}", end="\r")
	seconds = time.perf_counter() - start

	ok = [r["graph"] for r in rows if r["graph"]]
	if not ok:
		print("\nНи одного корректного ответа, смотрите ошибки выше")
		return
	ner_ents, _ = extract_entities(sample)
	per_chunk = mean(p + c for p, c in zip(prompt_tok, completion_tok, strict=True))
	stats = {
		"sample_chunks": SAMPLE_SIZE,
		"failed_or_unparsed": failed,
		"usage_reported_by_api": usage_from_api,
		"mean_prompt_tokens": round(mean(prompt_tok)),
		"mean_completion_tokens": round(mean(completion_tok)),
		"mean_tokens_per_chunk": round(per_chunk),
		"estimated_tokens_full_corpus": round(per_chunk * len(chunks)),
		"sample_seconds": round(seconds, 1),
		"estimated_hours_full_corpus": round(
			seconds / len(rows) * len(chunks) / 3600, 1
		),
		"llm_entities_per_chunk": round(
			mean(len(g.get("entities", [])) for g in ok), 1
		),
		"llm_relations_per_chunk": round(
			mean(len(g.get("relations", [])) for g in ok), 1
		),
		"ner_entities_per_chunk": round(mean(len(e) for e in ner_ents), 1),
	}
	STATS_PATH.write_text(json.dumps(stats, indent=2, ensure_ascii=False) + "\n")
	SAMPLE_PATH.write_text(json.dumps(rows, indent=2, ensure_ascii=False) + "\n")
	print(json.dumps(stats, indent=2, ensure_ascii=False))


if __name__ == "__main__":
	main()
