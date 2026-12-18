"""Построение графа знаний по корпусу: сущности извлекаются spaCy NER, без LLM."""

import json
import pickle
import time
from collections import Counter
from itertools import combinations
from pathlib import Path

import networkx as nx
import spacy

from graphrag.chunks import build_chunks
from graphrag.common import DATA_DIR, load_corpus

GRAPH_PATH = DATA_DIR / "ner_graph.pkl"
STATS_PATH = Path("graphrag/results/ner_graph_stats.json")
SPACY_MODEL = "en_core_web_sm"
# Типы сущностей, полезные для поиска; даты и числа не берём
TYPES = {
	"PERSON",
	"ORG",
	"GPE",
	"LOC",
	"NORP",
	"PRODUCT",
	"EVENT",
	"FAC",
	"WORK_OF_ART",
	"LAW",
}


def normalize(text: str) -> str:
	"""Простая дедупликация: регистр, артикль, притяжательное 's, пробелы."""
	text = text.lower().replace("’", "'").replace(".", "").strip()
	text = text.removeprefix("the ").removesuffix("'s")
	return " ".join(text.split())


def extract_entities(chunks: list[dict]) -> tuple[list[dict[str, str]], int]:
	"""Для каждого чанка: {нормализованное имя: тип}. Плюс число сырых имён."""
	nlp = spacy.load(SPACY_MODEL, exclude=["parser", "lemmatizer"])
	raw_names = set()
	result = []
	texts = (c["text"] for c in chunks)
	for doc in nlp.pipe(texts, batch_size=64):
		ents = {}
		for ent in doc.ents:
			name = normalize(ent.text)
			if ent.label_ in TYPES and len(name) > 1:
				raw_names.add(ent.text)
				ents.setdefault(name, ent.label_)
		result.append(ents)
	return result, len(raw_names)


def add_weight(g: nx.Graph, a: str, b: str) -> None:
	if g.has_edge(a, b):
		g[a][b]["weight"] += 1
	else:
		g.add_edge(a, b, weight=1)


def build_graph(chunks: list[dict], chunk_ents: list[dict[str, str]]) -> nx.Graph:
	g = nx.Graph()
	for cid, ents in enumerate(chunk_ents):
		doc_node = f"doc:{chunks[cid]['doc_id']}"
		g.add_node(doc_node, kind="doc")
		for name, label in ents.items():
			node = f"ent:{name}"
			if node not in g:
				g.add_node(node, kind="entity", label=label, chunks=[])
			g.nodes[node]["chunks"].append(cid)
			add_weight(g, node, doc_node)
		for a, b in combinations(sorted(ents), 2):
			add_weight(g, f"ent:{a}", f"ent:{b}")
	return g


def graph_stats(g: nx.Graph, raw_count: int, seconds: float) -> dict:
	entities = [n for n, d in g.nodes(data=True) if d["kind"] == "entity"]
	ent_doc = sum(1 for a, b in g.edges if a.startswith("doc:") or b.startswith("doc:"))
	top = sorted(
		entities,
		key=lambda n: sum(1 for m in g[n] if m.startswith("doc:")),
		reverse=True,
	)[:15]
	return {
		"llm_tokens_for_indexing": 0,
		"build_seconds": round(seconds, 1),
		"doc_nodes": g.number_of_nodes() - len(entities),
		"entity_nodes": len(entities),
		"raw_entity_names": raw_count,
		"merged_by_normalization": raw_count - len(entities),
		"edges_entity_doc": ent_doc,
		"edges_entity_entity": g.number_of_edges() - ent_doc,
		"entity_types": Counter(g.nodes[n]["label"] for n in entities).most_common(),
		"top_entities_by_docs": [
			(n.removeprefix("ent:"), sum(1 for m in g[n] if m.startswith("doc:")))
			for n in top
		],
	}


def main() -> None:
	start = time.perf_counter()
	chunks = build_chunks(load_corpus())
	chunk_ents, raw_count = extract_entities(chunks)
	g = build_graph(chunks, chunk_ents)
	stats = graph_stats(g, raw_count, time.perf_counter() - start)

	with GRAPH_PATH.open("wb") as f:
		pickle.dump(g, f)
	stats["file_mb"] = round(GRAPH_PATH.stat().st_size / 1e6, 1)
	STATS_PATH.write_text(json.dumps(stats, indent=2, ensure_ascii=False) + "\n")
	print(json.dumps(stats, indent=2, ensure_ascii=False))


if __name__ == "__main__":
	main()
