import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).parent.parent.parent / "packages"))
"""FastAPI application entry point."""
import yaml
from fastapi import FastAPI
from dotenv import load_dotenv

from apps.api.inference import init_engine
from apps.api.routers import predict, stream, health

load_dotenv()

with open("config/config.yaml") as f:
    cfg = yaml.safe_load(f)

app = FastAPI(title="EEG Fatigue Detection API", version="0.1.0")

@app.on_event("startup")
async def startup():
    init_engine(cfg)

app.include_router(predict.router, prefix="/api/v1")
app.include_router(stream.router,  prefix="/api/v1")
app.include_router(health.router,  prefix="/api/v1")
