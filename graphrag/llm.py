"""Клиент OpenAI-совместимого API курсовой LLM."""

import json
import os
from urllib.request import Request, urlopen


def chat(prompt: str, max_tokens: int = 512) -> tuple[str, dict]:
	"""Отправить промпт, вернуть (ответ, usage со счётчиком токенов)."""
	base = os.getenv("LLM_BASE_URL", "https://ftii.llm.actcognitive.org/v1")
	body = {
		"model": os.getenv("LLM_MODEL", "bonsai2-27b"),
		"messages": [{"role": "user", "content": prompt}],
		"max_tokens": max_tokens,
		"temperature": 0,
	}
	request = Request(
		base.rstrip("/") + "/chat/completions",
		data=json.dumps(body).encode(),
		headers={
			"Authorization": f"Bearer {os.environ['LLM_API_KEY']}",
			"Content-Type": "application/json",
		},
		method="POST",
	)
	with urlopen(request, timeout=120) as response:
		data = json.loads(response.read())
	return data["choices"][0]["message"]["content"], data.get("usage", {})
