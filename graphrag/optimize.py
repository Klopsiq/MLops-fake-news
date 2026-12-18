"""Оптимизация контекста: разнообразие статей и ранний выход без ответа."""

import random
from collections import Counter
from statistics import mean

from graphrag.baselines import ChunkRetriever, VectorRetriever


class DiverseRetriever(ChunkRetriever):
	"""Рейтинг базового поиска, но не больше max_per_doc чанков на статью."""

	def __init__(self, base: ChunkRetriever, max_per_doc: int) -> None:
		super().__init__(base.chunks)
		self.base = base
		self.max_per_doc = max_per_doc

	def ranking(self, query: str) -> list[int]:
		if query not in self._cache:
			counts: Counter[int] = Counter()
			kept = []
			for cid in self.base.ranking(query):
				doc_id = self.chunks[cid]["doc_id"]
				if counts[doc_id] < self.max_per_doc:
					counts[doc_id] += 1
					kept.append(cid)
			self._cache[query] = kept
		return self._cache[query]


class EarlyExitRetriever(ChunkRetriever):
	"""Пустой контекст, если лучший чанк по эмбеддингам слишком непохож на вопрос."""

	def __init__(
		self, base: ChunkRetriever, vector: VectorRetriever, threshold: float = 0.0
	) -> None:
		super().__init__(base.chunks)
		self.base = base
		self.vector = vector
		self.threshold = threshold
		self._sim: dict[str, float] = {}

	def similarity(self, query: str) -> float:
		if query not in self._sim:
			self._sim[query] = float(self.vector.scores(query).max())
		return self._sim[query]

	def ranking(self, query: str) -> list[int]:
		if self.similarity(query) < self.threshold:
			return []
		return self.base.ranking(query)


def calibrate(
	early: EarlyExitRetriever, queries: list[dict], max_false_reject: float
) -> float:
	"""Порог по dev-половине; проверка на test-половине печатается отдельно."""
	shuffled = random.Random(42).sample(queries, len(queries))
	half = len(queries) // 2
	dev, test = shuffled[:half], shuffled[half:]
	sims = sorted(early.similarity(q["query"]) for q in dev if q["relevant"])
	threshold = sims[int(len(sims) * max_false_reject)]
	for name, part in (("dev", dev), ("test", test)):
		null = [
			early.similarity(q["query"]) < threshold for q in part if not q["relevant"]
		]
		lost = [early.similarity(q["query"]) < threshold for q in part if q["relevant"]]
		print(
			f"{name}: порог {threshold:.3f}, отсечено null_query {mean(null):.1%}, "
			f"ошибочно отсечено вопросов с ответом {mean(lost):.1%}"
		)
	return threshold
