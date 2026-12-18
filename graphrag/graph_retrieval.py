"""Поиск по графу сущностей и гибридный поиск (Reciprocal Rank Fusion)."""

import math
import re

import networkx as nx
import numpy as np

from graphrag.baselines import ChunkRetriever
from graphrag.graph_build import normalize

MAX_NGRAM = 5
HOP_NEIGHBORS = 5
RRF_K = 60


class GraphRetriever(ChunkRetriever):
	"""Чанки ранжируются по IDF сущностей вопроса (и, опционально, их соседей)."""

	def __init__(
		self, chunks: list[dict], graph: nx.Graph, hop_weight: float = 0.0
	) -> None:
		super().__init__(chunks)
		self.g = graph
		self.hop_weight = hop_weight
		n_docs = sum(1 for _, d in graph.nodes(data=True) if d["kind"] == "doc")
		self.idf = {}
		for node, data in graph.nodes(data=True):
			if data["kind"] == "entity":
				df = sum(1 for m in graph[node] if m.startswith("doc:"))
				self.idf[node] = math.log(n_docs / df)

	def match(self, query: str) -> set[str]:
		"""Узлы графа, чьи имена встречаются в вопросе (n-граммы до 5 слов).

		Учитываются только фразы, начинающиеся с заглавной буквы или цифры:
		так отсекаются обычные слова, которые spaCy ошибочно пометил сущностями.
		"""
		words = re.findall(r"\w[\w.'&-]*", query)
		found = set()
		for n in range(1, MAX_NGRAM + 1):
			for i in range(len(words) - n + 1):
				if not (words[i][0].isupper() or words[i][0].isdigit()):
					continue
				node = "ent:" + normalize(" ".join(words[i : i + n]))
				if node in self.idf:
					found.add(node)
		return found

	def _add(self, s: np.ndarray, node: str, weight: float) -> None:
		for cid in self.g.nodes[node]["chunks"]:
			s[cid] += weight

	def scores(self, query: str) -> np.ndarray:
		s = np.zeros(len(self.chunks))
		for node in self.match(query):
			self._add(s, node, self.idf[node])
			if self.hop_weight:
				neighbors = sorted(
					(
						(self.g[node][m]["weight"] * self.idf[m], m)
						for m in self.g[node]
						if m.startswith("ent:")
					),
					reverse=True,
				)[:HOP_NEIGHBORS]
				for _, m in neighbors:
					self._add(s, m, self.hop_weight * self.idf[m])
		return s


class HybridRetriever(ChunkRetriever):
	"""Reciprocal Rank Fusion: счёт чанка = сумма 1 / (k + место) по рейтингам."""

	def __init__(self, chunks: list[dict], parts: list[ChunkRetriever]) -> None:
		super().__init__(chunks)
		self.parts = parts

	def scores(self, query: str) -> np.ndarray:
		s = np.zeros(len(self.chunks))
		for part in self.parts:
			for rank, cid in enumerate(part.ranking(query), start=1):
				s[cid] += 1 / (RRF_K + rank)
		return s
