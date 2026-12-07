import json
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock
from uuid import uuid4

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from app import agent
from app.schemas import TaskAccepted


def call(name, arguments, identifier="call-1"):
	return {
		"role": "assistant",
		"content": None,
		"tool_calls": [
			{
				"id": identifier,
				"type": "function",
				"function": {"name": name, "arguments": json.dumps(arguments)},
			}
		],
	}


@pytest.mark.asyncio
async def test_real_tool_dispatch_creates_task_and_sends_result_to_model(monkeypatch):
	request = SimpleNamespace(
		app=SimpleNamespace(
			state=SimpleNamespace(engine=object(), task_publisher=object())
		)
	)
	publish = AsyncMock()
	monkeypatch.setattr("app.routes.create_and_publish_task", publish)
	completion = Mock(
		side_effect=[
			call("create_task", {"text": "The council approved the budget."}),
			{"content": "Задача создана"},
		]
	)
	monkeypatch.setattr(agent, "completion", completion)
	result = await agent.run_agent("Классифицируй новость", request, "test")
	assert result.status == "completed"
	publish.assert_awaited_once()
	assert result.tools[0].result["status"] == "PENDING"
	assert result.tools[0].result["task_id"]
	assert completion.call_args.args[0][-1]["role"] == "tool"


@pytest.mark.asyncio
async def test_duplicate_action_is_executed_once(monkeypatch):
	create = AsyncMock(return_value=TaskAccepted(task_id=uuid4(), status="PENDING"))
	monkeypatch.setattr(agent, "create_task", create)
	monkeypatch.setattr(
		agent,
		"completion",
		Mock(
			side_effect=[
				call("create_task", {"text": "news"}),
				call("create_task", {"text": "news"}, "call-2"),
				{"content": "Готово"},
			]
		),
	)
	result = await agent.run_agent("Классифицируй", None, "test")
	create.assert_awaited_once()
	assert result.tools[0].result == result.tools[1].result


@pytest.mark.asyncio
@pytest.mark.parametrize(
	"name,arguments",
	[
		("shell", "{}"),
		("get_task", '{"task_id":"bad"}'),
		("create_task", '{"text":"news","command":"rm"}'),
		("create_task", "invalid"),
	],
)
async def test_invalid_tools_cannot_execute(monkeypatch, name, arguments):
	create = AsyncMock()
	monkeypatch.setattr(agent, "create_task", create)
	assert "error" in await agent.execute_tool(name, arguments, None)
	create.assert_not_awaited()


@pytest.mark.asyncio
async def test_provider_failure_preserves_completed_action(monkeypatch):
	monkeypatch.setattr(
		agent,
		"create_task",
		AsyncMock(return_value=TaskAccepted(task_id=uuid4(), status="PENDING")),
	)
	monkeypatch.setattr(
		agent,
		"completion",
		Mock(
			side_effect=[call("create_task", {"text": "news"}), agent.ProviderError()]
		),
	)
	result = await agent.run_agent("Классифицируй", None, "test")
	assert result.status == "provider_error"
	assert result.tools[0].result["task_id"]


@pytest.mark.asyncio
async def test_tool_limit_stops_loop(monkeypatch):
	tool = AsyncMock(return_value={"status": "ok"})
	monkeypatch.setattr(agent, "execute_tool", tool)
	monkeypatch.setattr(
		agent, "completion", Mock(return_value=call("service_health", {}))
	)
	result = await agent.run_agent("Состояние", None, "test")
	assert result.status == "limit_reached"
	assert len(result.tools) == agent.MAX_CALLS
	tool.assert_awaited_once()


def test_missing_key_and_input_validation(monkeypatch):
	app = FastAPI()
	app.include_router(agent.router)
	monkeypatch.delenv("LLM_API_KEY", raising=False)
	with TestClient(app) as client:
		assert (
			client.post("/api/v1/agent/chat", json={"message": "Привет"}).status_code
			== 503
		)
		assert (
			client.post("/api/v1/agent/chat", json={"message": ""}).status_code == 422
		)


def test_provider_transport(monkeypatch):
	monkeypatch.setenv("LLM_BASE_URL", "https://example.test/v1/")
	monkeypatch.setenv("LLM_MODEL", "bonsai2-27b")
	response = Mock()
	response.__enter__ = Mock(return_value=response)
	response.__exit__ = Mock(return_value=False)
	response.read.return_value = b'{"choices":[{"message":{"content":"ok"}}]}'
	transport = Mock(return_value=response)
	monkeypatch.setattr(agent, "urlopen", transport)
	assert (
		agent.completion([{"role": "user", "content": "hello"}], "test-key")["content"]
		== "ok"
	)
	request = transport.call_args.args[0]
	assert request.full_url == "https://example.test/v1/chat/completions"
	assert json.loads(request.data)["model"] == "bonsai2-27b"
	assert len(json.loads(request.data)["tools"]) == 3


@pytest.mark.asyncio
async def test_malformed_batch_executes_no_actions(monkeypatch):
	reply = call("create_task", {"text": "news"})
	reply["tool_calls"].append({"type": "function"})
	tool = AsyncMock()
	monkeypatch.setattr(agent, "execute_tool", tool)
	monkeypatch.setattr(agent, "completion", Mock(return_value=reply))
	result = await agent.run_agent("Классифицируй", None, "test")
	assert result.status == "provider_error"
	tool.assert_not_awaited()


@pytest.mark.asyncio
async def test_health_returns_database_and_model(monkeypatch):
	from fastapi.responses import JSONResponse

	monkeypatch.setattr(
		agent,
		"health",
		AsyncMock(
			return_value=JSONResponse(
				status_code=503,
				content={"status": "error", "postgres": {"status": "unavailable"}},
			)
		),
	)
	request = SimpleNamespace(
		app=SimpleNamespace(
			state=SimpleNamespace(model_name="fake-news-classifier", model_version="7")
		)
	)
	result = await agent.execute_tool("service_health", "{}", request)
	assert result["http_status"] == 503
	assert result["model"]["version"] == "7"
	assert result["postgres"]["status"] == "unavailable"


@pytest.mark.asyncio
async def test_unknown_task_is_not_reported_as_failed(monkeypatch):
	from fastapi.responses import JSONResponse

	monkeypatch.setattr(
		agent,
		"read_task",
		AsyncMock(
			return_value=JSONResponse(
				status_code=404,
				content={
					"detail": "No persisted result yet (queued, processing, or unknown task ID)"
				},
			)
		),
	)
	result = await agent.execute_tool(
		"get_task", json.dumps({"task_id": str(uuid4())}), None
	)
	assert result["http_status"] == 404
	assert "status" not in result
