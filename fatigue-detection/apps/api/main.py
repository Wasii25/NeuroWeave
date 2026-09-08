import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).parent.parent.parent / "packages"))
"""FastAPI application entry point."""
import yaml
from fastapi import FastAPI
from dotenv import load_dotenv

from apps.api.inference import init_engine
from apps.api.routers import predict, stream, health, demo, exg
from exg1ch.infer import init_exg_engine, load_exg_cfg

load_dotenv()

with open("config/config.yaml") as f:
    cfg = yaml.safe_load(f)

app = FastAPI(title="EEG Fatigue Detection API", version="0.1.0")

@app.on_event("startup")
async def startup():
    try:
        init_engine(cfg)
    except Exception as exc:
        print(f"SADT engine init skipped/deferred: {exc}")
    try:
        init_exg_engine(load_exg_cfg("config/exg1ch.yaml"))
    except Exception as exc:
        print(f"EXG1ch init skipped: {exc}")

app.include_router(predict.router, prefix="/api/v1")
app.include_router(stream.router,  prefix="/api/v1")
app.include_router(health.router,  prefix="/api/v1")
app.include_router(demo.router,    prefix="/api/v1")
app.include_router(exg.router,     prefix="/api/v1")
