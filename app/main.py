import logging
import sys
import tomllib
from pathlib import Path

from fastapi import FastAPI

from app.agent import router as agent_router
from app.db import lifespan
from app.routes import api_router, router

logging.basicConfig(
	level=logging.INFO,
	format="%(asctime)s %(levelname)s %(name)s %(message)s",
	stream=sys.stdout,
)

project_file = Path(__file__).resolve().parents[1] / "pyproject.toml"

with project_file.open("rb") as file:
	project = tomllib.load(file)


app = FastAPI(
	title="Fake News API",
	version=project["project"]["version"],
	lifespan=lifespan,
)

app.include_router(router)
app.include_router(api_router)
app.include_router(agent_router)
