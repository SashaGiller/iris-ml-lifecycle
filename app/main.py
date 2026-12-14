"""FastAPI endpoints for Iris predictions and model metadata."""

import json
import logging
import os
import time
import uuid
from contextlib import asynccontextmanager

import pandas as pd
from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from pydantic import BaseModel, ConfigDict, Field

from app.model import load_active_model

logging.basicConfig(level=os.getenv("IRIS_LOG_LEVEL", "INFO").upper(), format="%(message)s")
logger = logging.getLogger("iris_api")


class IrisInput(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)
    sepal_length_cm: float = Field(gt=0, le=20)
    sepal_width_cm: float = Field(gt=0, le=20)
    petal_length_cm: float = Field(gt=0, le=20)
    petal_width_cm: float = Field(gt=0, le=20)


@asynccontextmanager
async def lifespan(app: FastAPI):
    # Do not start the API if the model or release metadata fails validation.
    app.state.candidate = load_active_model()
    app.state.release_status = ("production" if os.getenv("IRIS_RELEASE_MODE", "candidate") == "production"
                                else "candidate_api_check")
    yield


app = FastAPI(title="Iris ML Lifecycle", version="stage6", lifespan=lifespan)


@app.middleware("http")
async def record_request(request: Request, call_next):
    request_id = str(uuid.uuid4())
    request.state.request_id = request_id
    start = time.perf_counter()
    status_code = 500
    try:
        response = await call_next(request)
        status_code = response.status_code
        response.headers["X-Request-ID"] = request_id
        return response
    finally:
        candidate = getattr(request.app.state, "candidate", None)
        logger.info(json.dumps({
            "request_id": request_id,
            "path": request.url.path,
            "method": request.method,
            "status": status_code,
            "model_version": candidate.registry_version if candidate else "unavailable",
            "latency_ms": round((time.perf_counter() - start) * 1000, 3),
        }, ensure_ascii=False))  # No input values or personal data in logs.


@app.exception_handler(RequestValidationError)
async def validation_error(request: Request, exc: RequestValidationError):
    # Return the field and error type without echoing input values.
    issues = [{"field": ".".join(map(str, e["loc"])), "type": e["type"]}
              for e in exc.errors()]
    return JSONResponse(status_code=422, content={
        "detail": "Invalid iris measurements",
        "errors": issues,
        "request_id": request.state.request_id,
    })


@app.get("/health")
def health(request: Request):
    candidate = request.app.state.candidate
    return {"status": "ok", "model_version": candidate.registry_version,
            "release_status": request.app.state.release_status}


@app.get("/version")
def version(request: Request):
    candidate = request.app.state.candidate
    return {
        "model_name": candidate.registry_name,
        "model_version": candidate.registry_version,
        "mlflow_run_id": candidate.mlflow_run_id,
        "model_sha256": candidate.model_sha256,
        "release_status": request.app.state.release_status,
    }


@app.post("/predict")
def predict(payload: IrisInput, request: Request):
    candidate = request.app.state.candidate
    row = pd.DataFrame([[getattr(payload, name) for name in candidate.features]],
                       columns=list(candidate.features))
    class_id = int(candidate.estimator.predict(row)[0])
    return {
        "species": candidate.class_names[class_id],
        "class_id": class_id,
        "model_name": candidate.registry_name,
        "model_version": candidate.registry_version,
        "request_id": request.state.request_id,
    }
