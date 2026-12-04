"""
Local FastAPI service (FR-15): the same predict() as the cloud, at no cloud cost.

    POST /predict   {"subject": "...", "body": "..."}  ->  the response of SRS section 4.2
    GET  /health    ->  {"status": "ok", "model_version": "..."}

Status codes (SRS 4.3): 200 prediction, 400 invalid input (FR-14), 500 internal error.
Every request is logged as one JSON line in logs/requests.log: time, latency, status,
department, confidence, review flag and model version. The ticket text is never logged
(FR-17, NFR-6).

Run from the project root:
    python src/api.py
then open http://127.0.0.1:8000/docs to try it.
"""

import json
import logging
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from pydantic import BaseModel

sys.path.insert(0, str(Path(__file__).resolve().parent))
import predict as predict_module          # noqa: E402
import preprocess                          # noqa: E402

logger = logging.getLogger("api")


class TicketRequest(BaseModel):
    """SRS 4.1. Types are checked by predict(), so a wrong type gives our clear 400 message."""
    subject: Optional[Any] = None
    body: Optional[Any] = None


# ====================================================================== request log
def make_request_logger(log_path):
    """A logger that writes one JSON line per request to log_path (and nothing else)."""
    log_path = Path(log_path)
    log_path.parent.mkdir(parents=True, exist_ok=True)
    request_logger = logging.getLogger(f"requests.{log_path}")
    request_logger.setLevel(logging.INFO)
    request_logger.propagate = False
    if not request_logger.handlers:
        handler = logging.FileHandler(log_path, encoding="utf-8")
        handler.setFormatter(logging.Formatter("%(message)s"))
        request_logger.addHandler(handler)
    return request_logger


def log_request(request_logger, status, latency_ms, model_version, result=None, error_kind=None):
    """FR-17: the fields below only. NEVER the subject or the body (NFR-6)."""
    record = {
        "time": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "status": status,
        "latency_ms": round(latency_ms, 1),
        "model_version": model_version,
    }
    if result is not None:
        record["type"] = result["type"]["label"]
        record["department"] = result["departments"][0]["name"]
        record["confidence"] = result["departments"][0]["confidence"]
        record["needs_review"] = result["needs_review"]
    if error_kind is not None:
        record["error"] = error_kind
    request_logger.info(json.dumps(record))


# ====================================================================== app
def create_app(predictor=None, config=None, log_path=None):
    """
    Build the app. Tests pass a fake predictor and a temporary log file;
    by default the model and config.yaml are loaded once, here, not on every request.
    """
    project_root = preprocess.find_project_root()
    if config is None:
        config = preprocess.load_config(project_root / "config.yaml")
    if predictor is None:
        predictor = predict_module.load_predictor(config, project_root)
    if log_path is None:
        log_path = project_root / config["logging"]["file"]
    request_logger = make_request_logger(log_path)

    app = FastAPI(title="AI Document Classification & Routing", version=predictor.version)

    @app.exception_handler(RequestValidationError)
    async def invalid_json(request: Request, error: RequestValidationError):
        """Not JSON, or not an object: 400 with a clear message (FR-14), not FastAPI's 422."""
        log_request(request_logger, 400, 0.0, predictor.version, error_kind="invalid_json")
        return JSONResponse(status_code=400,
                            content={"error": "send a JSON object with a text field body (and optional subject)."})

    @app.get("/health")
    def health():
        return {"status": "ok", "model_version": predictor.version}

    @app.post("/predict")
    def predict_route(ticket: TicketRequest):
        started = time.perf_counter()
        try:
            result = predict_module.predict(ticket.subject, ticket.body, predictor, config)
        except ValueError as error:
            latency_ms = (time.perf_counter() - started) * 1000
            log_request(request_logger, 400, latency_ms, predictor.version, error_kind="invalid_input")
            return JSONResponse(status_code=400, content={"error": str(error)})
        except Exception:
            latency_ms = (time.perf_counter() - started) * 1000
            logger.exception("prediction failed")
            log_request(request_logger, 500, latency_ms, predictor.version, error_kind="internal")
            return JSONResponse(status_code=500, content={"error": "internal error while running the model."})

        latency_ms = (time.perf_counter() - started) * 1000
        log_request(request_logger, 200, latency_ms, predictor.version, result=result)
        return result

    return app


if __name__ == "__main__":
    import uvicorn

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    root = preprocess.find_project_root()
    settings = preprocess.load_config(root / "config.yaml")
    uvicorn.run(create_app(config=settings), host=settings["api"]["host"], port=int(settings["api"]["port"]))
