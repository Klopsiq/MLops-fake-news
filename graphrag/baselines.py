"""Бейзлайны обычного RAG: BM25 и векторный поиск по чанкам."""

import re
from pathlib import Path

import numpy as np
from rank_bm25 import BM25Okapi
from sentence_transformers import SentenceTransformer

MAX_N = 16
EMB_MODEL = "BAAI/bge-small-en-v1.5"
QUERY_PREFIX = "Represent this sentence for searching relevant passages: "
EMB_CACHE = Path("graphrag/data/chunk_embeddings.npy")


def tokenize(text: str) -> list[str]:
	return re.findall(r"\w+", text.lower())


def to_result(chunk_ids: list[int], chunks: list[dict]) -> tuple[list[int], str]:
	"""id чанков -> (id статей без повторов в порядке ранга, контекст для LLM)."""
	ranked: list[int] = []
	for cid in chunk_ids:
		if chunks[cid]["doc_id"] not in ranked:
			ranked.append(chunks[cid]["doc_id"])
	context = "\n\n".join(chunks[cid]["text"] for cid in chunk_ids)
	return ranked, context


class ChunkRetriever:
	"""Общая часть: считает поиск один раз на вопрос и отдаёт top_n чанков."""

	def __init__(self, chunks: list[dict]) -> None:
		self.chunks = chunks
		self._cache: dict[str, list[int]] = {}

	def scores(self, query: str) -> np.ndarray:
		raise NotImplementedError

	def __call__(self, query: str, top_n: int) -> tuple[list[int], str]:
		if query not in self._cache:
			order = np.argsort(-self.scores(query))[:MAX_N]
			self._cache[query] = order.tolist()
		return to_result(self._cache[query][:top_n], self.chunks)


class BM25Retriever(ChunkRetriever):
	def __init__(self, chunks: list[dict]) -> None:
		super().__init__(chunks)
		self.bm25 = BM25Okapi([tokenize(c["text"]) for c in chunks])

	def scores(self, query: str) -> np.ndarray:
		return self.bm25.get_scores(tokenize(query))


class VectorRetriever(ChunkRetriever):
	def __init__(self, chunks: list[dict]) -> None:
		super().__init__(chunks)
		self.model = SentenceTransformer(EMB_MODEL)
		if EMB_CACHE.exists() and len(np.load(EMB_CACHE)) == len(chunks):
			self.emb = np.load(EMB_CACHE)
		else:
			texts = [c["text"] for c in chunks]
			self.emb = self.model.encode(
				texts, normalize_embeddings=True, show_progress_bar=True
			)
			np.save(EMB_CACHE, self.emb)

	def scores(self, query: str) -> np.ndarray:
		q = self.model.encode(QUERY_PREFIX + query, normalize_embeddings=True)
		return self.emb @ q
