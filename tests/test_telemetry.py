import json
import logging
import sys

from opentelemetry.sdk.trace import TracerProvider

from app.telemetry import JsonFormatter, mark_error, task_context


def test_correlated_log_and_span_hide_input_from_exception():
	provider = TracerProvider(shutdown_on_exit=False)
	record = logging.LogRecord(
		"app.test",
		logging.ERROR,
		__file__,
		0,
		"connect to postgresql://user:password@db",
		(),
		None,
	)
	with (
		task_context("task-1"),
		provider.get_tracer(__name__).start_as_current_span("test") as span,
	):
		try:
			raise ValueError("private news text")
		except ValueError as exc:
			record.exc_info = sys.exc_info()
			mark_error(span, exc)
		log = JsonFormatter("worker").format(record)
		fields = json.loads(log)
		assert fields["task_id"] == "task-1"
		assert fields["trace_id"] == f"{span.context.trace_id:032x}"
		assert fields["span_id"] == f"{span.context.span_id:016x}"
		assert "password" not in log
		assert "private news text" not in log
		assert "ValueError" in fields["exception"]
		assert "private news text" not in repr(span.events[0].attributes)
	provider.shutdown()
