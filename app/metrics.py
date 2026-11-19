import os
from time import perf_counter

from opentelemetry.trace import SpanKind, StatusCode

from app.telemetry import mark_error, meter, tracer


def histogram(name, env, default):
	buckets = tuple(float(value) for value in os.getenv(env, default).split(","))
	return meter.create_histogram(
		name, unit="s", explicit_bucket_boundaries_advisory=buckets
	)


api_requests = meter.create_counter("fake_news_api_requests")
api_duration = histogram(
	"fake_news_api_duration",
	"API_BUCKETS_SECONDS",
	"0.005,0.01,0.025,0.05,0.1,0.25,0.5,1,2,4",
)
source_published = meter.create_counter("fake_news_source_published")
source_nacks = meter.create_counter("fake_news_source_nacks")
source_publish_errors = meter.create_counter("fake_news_source_publish_errors")
source_wait = meter.create_counter("fake_news_source_wait", unit="s")
worker_tasks = meter.create_counter("fake_news_worker_tasks")
worker_redeliveries = meter.create_counter("fake_news_worker_redeliveries")
worker_inflight = meter.create_up_down_counter("fake_news_worker_inflight")
inference_duration = histogram(
	"fake_news_inference_duration",
	"INFERENCE_BUCKETS_SECONDS",
	"0.05,0.1,0.2,0.3,0.5,0.75,1,1.1,1.25,1.5,2,4,8",
)
task_duration = histogram(
	"fake_news_task_duration", "TASK_BUCKETS_SECONDS", "0.2,0.5,1,2,5,10,20,30,60,120"
)


class ApiTelemetry:
	def __init__(self, app):
		self.app = app

	async def __call__(self, scope, receive, send):
		if scope["type"] != "http" or scope["path"] == "/healthz":
			await self.app(scope, receive, send)
			return

		started = perf_counter()
		status = 500

		async def track_response(message):
			nonlocal status
			if message["type"] == "http.response.start":
				status = message["status"]
			await send(message)

		with tracer.start_as_current_span(
			scope["method"],
			kind=SpanKind.SERVER,
			record_exception=False,
			set_status_on_exception=False,
		) as span:
			try:
				await self.app(scope, receive, track_response)
			except Exception as exc:
				mark_error(span, exc)
				raise
			finally:
				route = getattr(scope.get("route"), "path", "unmatched")
				method = scope["method"]
				if method not in {
					"GET",
					"POST",
					"PUT",
					"DELETE",
					"PATCH",
					"HEAD",
					"OPTIONS",
				}:
					method = "OTHER"
				span.update_name(f"{method} {route}")
				span.set_attributes(
					{
						"http.route": route,
						"http.request.method": method,
						"http.response.status_code": status,
					}
				)
				if status >= 500:
					span.set_status(StatusCode.ERROR)
				labels = {"route": route, "method": method, "status": str(status)}
				api_requests.add(1, labels)
				api_duration.record(perf_counter() - started, labels)
