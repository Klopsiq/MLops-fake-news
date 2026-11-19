import asyncio
import logging
import time
from concurrent.futures import ThreadPoolExecutor
from contextvars import copy_context
from datetime import UTC, datetime
from typing import Any
from uuid import UUID

from faststream import AckPolicy
from faststream.exceptions import RejectMessage
from faststream.rabbit.annotations import RabbitMessage
from opentelemetry.propagate import extract
from opentelemetry.trace import SpanKind, get_current_span
from pydantic import ValidationError
from sqlalchemy import select
from sqlalchemy.dialects.postgresql import insert
from sqlalchemy.ext.asyncio import async_sessionmaker

from app.metrics import (
	inference_duration,
	task_duration,
	worker_inflight,
	worker_redeliveries,
	worker_tasks,
)
from app.models import InferenceTask, TaskAttempt, TaskStatus
from app.schemas import TaskMessage
from app.telemetry import mark_error, task_context, tracer

logger = logging.getLogger(__name__)


class TaskProcessor:
	def __init__(self, engine, model, settings, name, version):
		self.sessions = async_sessionmaker(engine, expire_on_commit=False)
		self.model = model
		self.settings = settings
		self.name, self.version = name, version
		self.pool = ThreadPoolExecutor(max_workers=settings.worker_concurrency)

	def infer(self, text):
		started = time.perf_counter()
		with tracer.start_as_current_span(
			"inference",
			record_exception=False,
			set_status_on_exception=False,
			attributes={
				"model.alias": self.settings.mlflow_model_alias,
				"model.version": self.version,
			},
		) as span:
			try:
				return self._predict(text)
			except Exception as exc:
				mark_error(span, exc)
				raise
			finally:
				inference_duration.record(time.perf_counter() - started)

	def _predict(self, text):
		time.sleep(self.settings.inference_delay_seconds)
		label = int(self.model.predict([text])[0])
		return {
			"label": "fake" if label == 1 else "real",
			"model_name": self.name,
			"model_version": self.version,
		}

	async def process(self, task):
		terminal = False
		async with self.sessions() as session, session.begin():
			attempt = await session.scalar(
				insert(TaskAttempt)
				.values(id=task.task_id, count=1)
				.on_conflict_do_update(
					index_elements=[TaskAttempt.id],
					set_={"count": TaskAttempt.count + 1},
				)
				.returning(TaskAttempt.count)
			)
		get_current_span().set_attribute("messaging.delivery_attempt", attempt)
		async with self.sessions() as session:
			await session.execute(
				insert(InferenceTask)
				.values(
					id=task.task_id,
					text=task.text,
					status=TaskStatus.PENDING,
					created_at=task.submitted_at,
				)
				.on_conflict_do_nothing(index_elements=[InferenceTask.id])
			)
			row = await session.scalar(
				select(InferenceTask)
				.where(InferenceTask.id == task.task_id)
				.with_for_update()
			)
			if row.text != task.text:
				raise RejectMessage()
			if row.status == TaskStatus.COMPLETED:
				return
			if row.status == TaskStatus.FAILED:
				raise RejectMessage()
			try:
				if attempt > 4:
					raise RuntimeError("Retry budget exhausted")
				result = await asyncio.get_running_loop().run_in_executor(
					self.pool, copy_context().run, self.infer, task.text
				)
			except Exception as exc:
				mark_error(get_current_span(), exc)
				logger.error(
					"inference failed",
					exc_info=True,
					extra={"fields": {"attempt": attempt}},
				)
				if attempt < 4:
					await asyncio.sleep(0.2)
					raise
				row.status = TaskStatus.FAILED
				row.error = type(exc).__name__
				terminal = True
			else:
				result["task_seconds"] = (
					datetime.now(UTC) - task.submitted_at
				).total_seconds()
				row.result = result
				row.status = TaskStatus.COMPLETED
				row.error = None
			with tracer.start_as_current_span(
				"postgresql write result",
				kind=SpanKind.CLIENT,
				record_exception=False,
				set_status_on_exception=False,
				attributes={"db.system.name": "postgresql"},
			) as span:
				try:
					await session.commit()
				except Exception as exc:
					mark_error(span, exc)
					raise
			if not terminal:
				task_duration.record(result["task_seconds"])
				logger.info("task completed", extra={"fields": {"attempt": attempt}})
		if terminal:
			raise RejectMessage()


def register_handler(broker, queue, get_processor):
	@broker.subscriber(queue, ack_policy=AckPolicy.NACK_ON_ERROR)
	async def handle(body: Any, message: RabbitMessage):
		headers = message.headers
		correlation_id = message.correlation_id
		try:
			task_key = (
				str(UUID(str(body.get("task_id")))) if isinstance(body, dict) else None
			)
		except ValueError:
			task_key = None
		with (
			task_context(task_key),
			tracer.start_as_current_span(
				"rabbitmq process",
				context=extract(headers),
				kind=SpanKind.CONSUMER,
				record_exception=False,
				set_status_on_exception=False,
				attributes={
					"messaging.system": "rabbitmq",
					"messaging.destination.name": queue.name,
				},
			) as span,
		):
			if task_key and correlation_id == task_key:
				span.set_attribute("messaging.message.conversation_id", task_key)
			redelivered = bool(getattr(message.raw_message, "redelivered", False))
			span.set_attributes(
				{"messaging.redelivered": redelivered, "messaging.delivery_attempt": 1}
			)
			if redelivered:
				worker_redeliveries.add(1)
			try:
				queue_seconds = max(0.0, time.time() - float(headers["published_at"]))
			except (KeyError, ValueError, TypeError):
				queue_seconds = None
			if queue_seconds is not None:
				span.set_attribute("messaging.seconds_since_publish", queue_seconds)
			logger.info("task delivery received")
			worker_inflight.add(1)
			try:
				try:
					task = TaskMessage.model_validate(body)
				except ValidationError as exc:
					raise RejectMessage() from exc
				await get_processor().process(task)
			except RejectMessage as exc:
				mark_error(span, exc.__cause__ or exc)
				span.add_event("message rejected for dead-letter routing")
				logger.error("task rejected for DLQ", exc_info=True)
				worker_tasks.add(1, {"result": "dlq"})
				raise
			except Exception as exc:
				mark_error(span, exc)
				worker_tasks.add(1, {"result": "error"})
				raise
			else:
				worker_tasks.add(1, {"result": "ok"})
			finally:
				worker_inflight.add(-1)

	return handle
