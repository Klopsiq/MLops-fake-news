"""Exercise the live agent, RabbitMQ worker and persisted result (one new task)."""

import json
import sys
import time
from pathlib import Path
from urllib.request import Request, urlopen

BASE = "http://127.0.0.1:8001"


def chat(message):
	request = Request(
		BASE + "/api/v1/agent/chat",
		data=json.dumps({"message": message}).encode(),
		headers={"Content-Type": "application/json"},
	)
	with urlopen(request, timeout=240) as response:
		result = json.load(response)
	print(json.dumps(result, ensure_ascii=False, indent=2), flush=True)
	assert result["status"] == "completed", result
	return result


def main():
	sys.stdout.reconfigure(encoding="utf-8")
	for attempt in range(60):
		try:
			with urlopen(BASE + "/healthz", timeout=2):
				break
		except OSError:
			if attempt == 59:
				raise
			time.sleep(2)
	question = chat("Проверь PostgreSQL и скажи, какая модель загружена.")
	health = next(
		t["result"] for t in question["tools"] if t["name"] == "service_health"
	)
	assert health["http_status"] == 200
	action = chat(
		"Отправь на классификацию эту новость: The council approved the budget on Monday."
	)
	created = next(t["result"] for t in action["tools"] if t["name"] == "create_task")
	task_id = created["task_id"]
	for _ in range(30):
		try:
			with urlopen(BASE + "/api/v1/tasks/" + task_id, timeout=5) as response:
				persisted = json.load(response)
			if persisted["status"] == "COMPLETED":
				break
		except OSError:
			pass
		time.sleep(1)
	else:
		raise RuntimeError("Worker did not complete task " + task_id)
	result = chat("Получи результат задачи " + task_id)
	read = next(t["result"] for t in result["tools"] if t["name"] == "get_task")
	assert read["task_id"] == task_id
	assert read["status"] == "COMPLETED"
	assert read["result"] == persisted["result"]
	output = Path("docs/experiments/agent-smoke.json")
	output.parent.mkdir(parents=True, exist_ok=True)
	output.write_text(
		json.dumps(
			{
				"question": question,
				"action": action,
				"result": result,
				"persisted": persisted,
			},
			ensure_ascii=False,
			indent=2,
		)
		+ "\n",
		encoding="utf-8",
	)
	print(
		"PASS: live question, task publication, worker completion and result retrieval",
		flush=True,
	)


if __name__ == "__main__":
	main()
