"""Process-wide telemetry shared by the API, source and worker."""

import atexit
import json
import logging
import os
import re
import socket
import sys
import traceback
from contextlib import contextmanager
from contextvars import ContextVar
from datetime import UTC, datetime

import psutil
from opentelemetry import metrics, trace
from opentelemetry.exporter.otlp.proto.http.metric_exporter import OTLPMetricExporter
from opentelemetry.exporter.otlp.proto.http.trace_exporter import OTLPSpanExporter
from opentelemetry.sdk.metrics import MeterProvider
from opentelemetry.sdk.metrics.export import PeriodicExportingMetricReader
from opentelemetry.sdk.resources import OTELResourceDetector, Resource
from opentelemetry.sdk.trace import TracerProvider
from opentelemetry.sdk.trace.export import BatchSpanProcessor
from opentelemetry.trace import StatusCode

tracer = trace.get_tracer("fake-news")
meter = metrics.get_meter("fake-news")
task_id = ContextVar("task_id", default=None)
_dsn = re.compile(r"(://)[^/\s@]+@", re.IGNORECASE)
_configured = False
_metric_provider = None


def format_stack(frames):
	return "\n".join(
		f"{frame.filename}:{frame.lineno} in {frame.name}"
		for frame in traceback.extract_tb(frames)
	)


class JsonFormatter(logging.Formatter):
	def __init__(self, service):
		super().__init__()
		self.service = service

	def format(self, record):
		context = trace.get_current_span().get_span_context()
		entry = {
			"timestamp": datetime.fromtimestamp(record.created, UTC).isoformat(),
			"level": record.levelname.lower(),
			"service": self.service,
			"env": os.getenv("DEPLOYMENT_ENV", "dev"),
			"instance": socket.gethostname(),
			"logger": record.name,
			"message": _dsn.sub(r"\1[redacted]@", record.getMessage()),
		}
		entry.update(getattr(record, "fields", {}))
		if task_id.get() is not None:
			entry["task_id"] = task_id.get()
		if context.is_valid:
			entry["trace_id"] = f"{context.trace_id:032x}"
			entry["span_id"] = f"{context.span_id:016x}"
		if record.exc_info and record.exc_info[0]:
			kind, _, frames = record.exc_info
			entry["exception"] = f"{format_stack(frames)}\n{kind.__name__}"
		return json.dumps(entry, ensure_ascii=False)


@contextmanager
def task_context(value):
	token = task_id.set(str(value) if value else None)
	try:
		yield
	finally:
		task_id.reset(token)


def mark_error(span, error):
	# Exception messages can contain validation input, SQL parameters or credentials.
	kind = type(error).__name__
	span.record_exception(
		RuntimeError(kind),
		attributes={
			"error.type": kind,
			"exception.type": type(error).__qualname__,
			"exception.stacktrace": format_stack(error.__traceback__),
		},
	)
	span.set_status(StatusCode.ERROR, type(error).__name__)


def configure(service):
	global _configured, _metric_provider
	if _configured:
		return
	_configured = True

	handler = logging.StreamHandler(sys.stdout)
	handler.setFormatter(JsonFormatter(service))
	logging.basicConfig(
		level=os.getenv("LOG_LEVEL", "INFO").upper(), handlers=[handler], force=True
	)
	for name in ("uvicorn", "uvicorn.error", "uvicorn.access"):
		log = logging.getLogger(name)
		log.handlers.clear()
		log.propagate = True
	logging.getLogger("uvicorn.access").disabled = True
	for name in ("aio_pika", "aiormq", "faststream", "urllib3", "sqlalchemy.engine"):
		logging.getLogger(name).setLevel(logging.WARNING)
	if os.getenv("OTEL_SDK_DISABLED", "false").lower() == "true":
		return
	if not os.getenv("OTEL_EXPORTER_OTLP_ENDPOINT"):
		return

	resource = Resource.create(
		{
			"service.name": service,
			"service.instance.id": socket.gethostname(),
			"service.version": os.getenv("APP_VERSION", "0.1.2"),
			"deployment.environment.name": os.getenv("DEPLOYMENT_ENV", "dev"),
			**OTELResourceDetector().detect().attributes,
		}
	)
	if os.getenv("OTEL_TRACES_EXPORTER", "otlp") == "otlp":
		provider = TracerProvider(resource=resource, shutdown_on_exit=False)
		provider.add_span_processor(BatchSpanProcessor(OTLPSpanExporter()))
		trace.set_tracer_provider(provider)
		atexit.register(provider.shutdown)
	if os.getenv("OTEL_METRICS_EXPORTER", "otlp") == "otlp":
		reader = PeriodicExportingMetricReader(OTLPMetricExporter())
		_metric_provider = MeterProvider(resource=resource, metric_readers=[reader])
		metrics.set_meter_provider(_metric_provider)
		process = psutil.Process()
		meter.create_observable_gauge(
			"fake_news_process_rss",
			unit="By",
			callbacks=[lambda _: [metrics.Observation(process.memory_info().rss)]],
		)

		queue_limit = int(os.getenv("QUEUE_MAX_LENGTH", "100"))
		if service == "api" and queue_limit > 0:
			queue = os.getenv("TASK_QUEUE", "fake-news.tasks.v2")
			meter.create_observable_gauge(
				"fake_news_queue_limit",
				callbacks=[
					lambda _: [metrics.Observation(queue_limit, {"queue": queue})]
				],
			)


def flush_metrics():
	if _metric_provider is not None:
		_metric_provider.force_flush(timeout_millis=3000)
