"""График Парето: средний расход токенов на запрос против Recall@10."""

import json
from pathlib import Path

import matplotlib.pyplot as plt

RESULTS_DIR = Path("graphrag/results")
FILES = ("baselines.json", "graph.json", "optimized.json")
X, Y = "tokens.mean_per_query", "all.recall@10"


def load_rows() -> list[dict]:
	rows = []
	for name in FILES:
		rows += json.loads((RESULTS_DIR / name).read_text())
	return rows


def pareto_front(rows: list[dict]) -> list[dict]:
	"""Точки, которые не хуже остальных одновременно по токенам и качеству."""
	front, best = [], -1.0
	for row in sorted(rows, key=lambda r: (r[X], -r[Y])):
		if row[Y] > best:
			front.append(row)
			best = row[Y]
	return front


def main() -> None:
	rows = load_rows()
	front = pareto_front(rows)
	fig, ax = plt.subplots(figsize=(11, 7))
	cmap = plt.get_cmap("tab20")
	for i, method in enumerate(sorted({r["method"] for r in rows})):
		points = sorted([r for r in rows if r["method"] == method], key=lambda r: r[X])
		ax.plot(
			[r[X] for r in points],
			[r[Y] for r in points],
			marker="o",
			markersize=4,
			linewidth=1,
			color=cmap(i),
			label=method,
		)
	ax.plot(
		[r[X] for r in front],
		[r[Y] for r in front],
		color="black",
		linewidth=2.5,
		linestyle="--",
		label="Парето-фронт",
		zorder=0,
	)
	ax.set_xlabel("Средний расход токенов на запрос (вопрос + контекст)")
	ax.set_ylabel("Recall@10 (все вопросы, кроме null_query)")
	ax.set_title("MultiHopRAG: качество поиска против расхода токенов")
	ax.grid(alpha=0.3)
	ax.legend(fontsize=8, loc="lower right")
	fig.tight_layout()
	fig.savefig(RESULTS_DIR / "pareto.png", dpi=150)
	print(f"График сохранён в {RESULTS_DIR / 'pareto.png'}\n")

	print("| Метод | top_n | Токенов | Recall@10 | MRR | Отказ на null_query |")
	print("| --- | --- | --- | --- | --- | --- |")
	for r in front:
		print(
			f"| {r['method']} | {r['top_n']} | {r[X]:.0f} | {r[Y]:.3f} "
			f"| {r['all.mrr']:.3f} | {r['null_query.abstain_rate']:.0%} |"
		)


if __name__ == "__main__":
	main()
