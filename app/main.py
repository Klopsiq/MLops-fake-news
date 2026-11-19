import tomllib
from pathlib import Path

from fastapi import FastAPI

from app.db import lifespan
from app.metrics import ApiTelemetry
from app.routes import api_router, router
from app.telemetry import configure

configure("api")

# щас мув по копированию pyproject.toml чтобы попасть в docker
project_file = Path(__file__).resolve().parents[1] / "pyproject.toml"
# resolve - преобраз. в абсолютный путь и убирает ../

with project_file.open("rb") as file:
	project = tomllib.load(file)


app = FastAPI(
	title="Fake News API",
	version=project["project"]["version"],
	lifespan=lifespan,
	telemetry={"tracing": False, "metrics": False, "logs": False},
)

# поюлкючение ручек через роутеры
app.include_router(router)
app.include_router(api_router)

app.add_middleware(ApiTelemetry)
