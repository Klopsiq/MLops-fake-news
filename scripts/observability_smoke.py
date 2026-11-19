"""Check the running HW5 stack, or prepare a repeatable JSONL load."""

import argparse
import asyncio
import csv
import json
import logging
import os
from pathlib import Path
from time import time_ns
from uuid import uuid4

import httpx
from opentelemetry.propagate import inject

from app.config import get_settings
from app.task_service import TaskPublisher
from app.telemetry import configure, tracer


async def eventually(probe, description):
	for _ in range(60):
		result = await probe()
		if result:
			return result
		await asyncio.sleep(1)
	raise RuntimeError(f"Timed out waiting for {description}")


def prepare(input_csv, output, count):
	with (
		input_csv.open(encoding="utf-8") as source,
		output.open("w", encoding="utf-8") as target,
	):
		sent = 0
		for row in csv.DictReader(source):
			if 0 < len(row["text"].strip()) <= 50000:
				target.write(
					json.dumps({"text": row["text"]}, ensure_ascii=False) + "\n"
				)
				sent += 1
				if sent == count:
					break
	if sent != count:
		raise RuntimeError(f"Requested {count} tasks, found {sent}")
	print(f"Prepared {sent} tasks in {output}")


async def smoke(api_url, grafana_url, check_dlq):
	start_ns = time_ns()
	task_id = str(uuid4())
	async with (
		httpx.AsyncClient(base_url=api_url) as api,
		httpx.AsyncClient(
			base_url=grafana_url,
			auth=("admin", os.getenv("GRAFANA_ADMIN_PASSWORD", "admin")),
		) as grafana,
	):
		response = await api.post(
			"/api/v1/tasks",
			json={
				"task_id": task_id,
				"text": "The city council published its minutes.",
			},
		)
		response.raise_for_status()
		assert response.status_code == 202

		async def completed():
			result = await api.get(f"/api/v1/tasks/{task_id}")
			return result.is_success and result.json()["status"] == "COMPLETED"

		async def query(uid, path, **params):
			response = await grafana.get(
				f"/api/datasources/proxy/uid/{uid}/{path}", params=params
			)
			response.raise_for_status()
			return response.json()

		async def logs_for(task, service):
			payload = await query(
				"loki",
				"loki/api/v1/query_range",
				start=str(start_ns),
				query=f'{{service="{service}"}} | json | task_id = "{task}"',
			)
			return [
				json.loads(line)
				for stream in payload["data"]["result"]
				for _, line in stream["values"]
			]

		async def metric(expr):
			return (await query("prometheus", "api/v1/query", query=expr))["data"][
				"result"
			]

		await eventually(completed, "result in PostgreSQL")
		api_logs = await eventually(lambda: logs_for(task_id, "api"), "API logs")
		worker_logs = await eventually(
			lambda: logs_for(task_id, "worker"), "worker logs"
		)
		trace_id = next(item["trace_id"] for item in api_logs if item.get("trace_id"))
		assert all(item.get("trace_id") == trace_id for item in worker_logs)

		async def read_spans(trace):
			response = await grafana.get(
				f"/api/datasources/proxy/uid/tempo/api/traces/{trace}",
				headers={"Accept": "application/json"},
			)
			if response.status_code == 404:
				return []
			response.raise_for_status()
			return [
				span
				for batch in response.json()["batches"]
				for group in batch["scopeSpans"]
				for span in group["spans"]
			]

		async def trace_with_result():
			spans = {span["name"]: span for span in await read_spans(trace_id)}
			required = {
				"POST /api/v1/tasks",
				"rabbitmq publish",
				"rabbitmq process",
				"inference",
				"postgresql write result",
			}
			return spans if required <= spans.keys() else None

		spans = await eventually(trace_with_result, "complete trace in Tempo")
		for child, parent in (
			("rabbitmq publish", "POST /api/v1/tasks"),
			("rabbitmq process", "rabbitmq publish"),
			("inference", "rabbitmq process"),
			("postgresql write result", "rabbitmq process"),
		):
			assert spans[child]["parentSpanId"] == spans[parent]["spanId"], child

		for expr in (
			"fake_news_api_requests_total",
			"fake_news_inference_duration_seconds_bucket",
			"rabbitmq_queue_messages_ready",
			"fake_news_process_rss_bytes",
		):
			await eventually(lambda expr=expr: metric(expr), expr)

		report = {"task_id": task_id, "trace_id": trace_id, "spans": sorted(spans)}
		if check_dlq:
			poison_id = str(uuid4())
			configure("source")
			logging.getLogger("httpx").setLevel(logging.WARNING)
			publisher = TaskPublisher(get_settings())
			try:
				await publisher.start()
				with tracer.start_as_current_span("smoke malformed message"):
					headers = {}
					inject(headers)
					await publisher.broker.publish(
						{"task_id": poison_id, "text": None},
						queue=publisher.settings.queue_name,
						correlation_id=poison_id,
						headers=headers,
					)
			finally:
				await publisher.close()

			async def rejected():
				return [
					item
					for item in await logs_for(poison_id, "worker")
					if item["message"] == "task rejected for DLQ"
				]

			entries = await eventually(rejected, "DLQ log in Loki")
			report["dlq_task_id"] = poison_id
			report["dlq_trace_id"] = entries[0]["trace_id"]

			async def rejected_span():
				return next(
					(
						span
						for span in await read_spans(report["dlq_trace_id"])
						if span["name"] == "rabbitmq process"
						and span.get("status", {}).get("code") == "STATUS_CODE_ERROR"
						and any(
							event["name"] == "message rejected for dead-letter routing"
							for event in span.get("events", [])
						)
					),
					None,
				)

			await eventually(rejected_span, "DLQ span in Tempo")
			await eventually(
				lambda: metric(
					'rabbitmq_queue_messages{queue="fake-news.tasks.dlq"} > 0'
				),
				"DLQ depth from RabbitMQ",
			)
		print(json.dumps(report, indent=2))


def main():
	parser = argparse.ArgumentParser(description=__doc__)
	commands = parser.add_subparsers(dest="command", required=True)
	check = commands.add_parser("check")
	check.add_argument("--api", default="http://127.0.0.1:8001")
	check.add_argument("--grafana", default="http://127.0.0.1:3000")
	check.add_argument(
		"--dlq",
		action="store_true",
		help="Publishes one malformed task into the active queue",
	)
	load = commands.add_parser("prepare")
	load.add_argument(
		"--input", type=Path, default=Path("data/processed/validation.csv")
	)
	load.add_argument(
		"--output", type=Path, default=Path("data/processed/hw5-input.jsonl")
	)
	load.add_argument("--count", type=int, default=600)
	args = parser.parse_args()
	if args.command == "check":
		asyncio.run(smoke(args.api, args.grafana, args.dlq))
	else:
		if args.count <= 0:
			parser.error("--count must be positive")
		prepare(args.input, args.output, args.count)


if __name__ == "__main__":
	main()
