"""App factory for the sizing calculator API.

Run from the backend folder:
    uvicorn src.api.main:app --reload
"""
from __future__ import annotations

import logging
import traceback

from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

from src.api.routes import catalog
from src.api.routes import estimate as estimate_route


def create_app() -> FastAPI:
    app = FastAPI(title="GPU estimator for LLM workloads", version="0.1.0")

    app.add_middleware(
        CORSMiddleware,
        allow_origins=["http://localhost:8501", "http://localhost:3000"],
        allow_methods=["*"],
        allow_headers=["*"],
    )

    @app.get("/health")
    def health() -> dict:
        return {"status": "ok"}

    app.include_router(catalog.router)
    app.include_router(estimate_route.router)

    @app.exception_handler(Exception)
    async def unhandled_exception(request: Request, exc: Exception) -> JSONResponse:
        logging.error(
            "unhandled error on %s %s\n%s",
            request.method, request.url.path,
            "".join(traceback.format_exception(exc)),
        )
        return JSONResponse(status_code=500,
                            content={"detail": "internal server error"})

    return app


app = create_app()
