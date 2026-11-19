import argparse
import asyncio
import json
import logging
from pathlib import Path
from time import perf_counter
from uuid import UUID, uuid5

from aio_pika.exceptions import AMQPException, DeliveryError
from pamqp.commands import Basic

from app.config import get_settings
from app.metrics import (
	source_nacks,
	source_publish_errors,
	source_published,
	source_wait,
)
from app.schemas import TaskMessage
from app.task_service import TaskPublisher
from app.telemetry import configure, flush_metrics, task_context, tracer

logger = logging.getLogger(__name__)


async def send_file(publisher, path, run_id, progress=None):
	accepted = rejected = 0
	with Path(path).open(encoding="utf-8") as stream:
		for index, line in enumerate(stream):
			task = TaskMessage(
				task_id=uuid5(run_id, str(index)), text=json.loads(line)["text"]
			)
			delay = 0.02
			with (
				task_context(task.task_id),
				tracer.start_as_current_span("source task", record_exception=False),
			):
				while True:
					try:
						await publisher.publish(task)
					except (AMQPException, OSError, TimeoutError) as exc:
						rejected += 1
						if progress is not None:
							progress["rejected"] = rejected
						nack = isinstance(exc, DeliveryError) and isinstance(
							exc.frame, Basic.Nack
						)
						(source_nacks if nack else source_publish_errors).add(1)
						logger.warning(
							"broker rejected publication; source backing off"
							if nack
							else "publication failed; source backing off",
							extra={
								"fields": {
									"error_type": type(exc).__name__,
									"retry_delay_seconds": delay,
								}
							},
						)
						with tracer.start_as_current_span("source backoff") as span:
							span.set_attributes(
								{"retry.delay_seconds": delay, "messaging.nack": nack}
							)
							started = perf_counter()
							try:
								await asyncio.sleep(delay)
							finally:
								source_wait.add(perf_counter() - started)
						delay = min(delay * 2, 0.2)
					else:
						accepted += 1
						source_published.add(1)
						if progress is not None:
							progress["accepted"] = accepted
						break
	return accepted, rejected


async def main():
	configure("source")
	parser = argparse.ArgumentParser()
	parser.add_argument("input", help="JSONL file: one {text: ...} object per line")
	parser.add_argument(
		"--run-id",
		type=UUID,
		required=True,
		help="Reuse on restart for stable task IDs",
	)
	args = parser.parse_args()
	publisher = TaskPublisher(get_settings())
	try:
		await publisher.start()
		for counter in (
			source_published,
			source_nacks,
			source_publish_errors,
			source_wait,
		):
			counter.add(0)
		await asyncio.to_thread(flush_metrics)
		accepted, rejected = await send_file(publisher, args.input, args.run_id)
		logger.info(
			"source finished",
			extra={"fields": {"accepted": accepted, "rejected": rejected}},
		)
	finally:
		await publisher.close()
		await asyncio.to_thread(flush_metrics)


if __name__ == "__main__":
	try:
		asyncio.run(main())
	except Exception:
		logger.exception("source failed")
		raise SystemExit(1) from None
