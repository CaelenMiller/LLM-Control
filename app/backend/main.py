from fastapi import FastAPI, Request
from fastapi.responses import HTMLResponse, JSONResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates

from app.backend.routes import api
from app.backend.analysis import compute_svd_analysis, get_analysis_capture_options
from app.backend.model_registry import get_model_registry
from app.backend.sandbox import (
    get_capture_run,
    get_sandbox_model_options,
    list_tags,
    list_capture_runs,
    stop_generation,
    stream_response_events,
    update_capture_tags,
)
from app.backend.sample_data import DASHBOARD_SUMMARY, DATASET_REGISTRY

app = FastAPI(title="Gemma Control Lab", version="0.1.0")

app.mount("/static", StaticFiles(directory="app/frontend/static"), name="static")
templates = Jinja2Templates(directory="app/frontend/templates")

app.include_router(api.router, prefix="/api")


@app.get("/", response_class=HTMLResponse)
def dashboard(request: Request):
    models = get_model_registry()
    return templates.TemplateResponse(
        "dashboard.html",
        {
            "request": request,
            "active_page": "dashboard",
            "summary": DASHBOARD_SUMMARY,
            "models": models,
            "datasets": DATASET_REGISTRY,
        },
    )


@app.get("/models", response_class=HTMLResponse)
def model_page(request: Request):
    models = get_model_registry()
    return templates.TemplateResponse(
        "models.html",
        {
            "request": request,
            "active_page": "models",
            "models": models,
        },
    )


@app.get("/datasets", response_class=HTMLResponse)
def dataset_page(request: Request):
    return templates.TemplateResponse(
        "datasets.html",
        {
            "request": request,
            "active_page": "datasets",
            "datasets": DATASET_REGISTRY,
        },
    )


@app.get("/sandbox", response_class=HTMLResponse)
def sandbox_page(request: Request):
    models = get_sandbox_model_options()
    selected_model_id = models[0]["id"] if models else ""
    return templates.TemplateResponse(
        "sandbox.html",
        {
            "request": request,
            "active_page": "sandbox",
            "models": models,
            "selected_model_id": selected_model_id,
            "prompt": "",
            "max_new_tokens": 64,
            "temperature": 0.7,
            "top_k": 10,
        },
    )


@app.get("/captures", response_class=HTMLResponse)
def captures_page(request: Request):
    captures = list_capture_runs()
    selected_capture = get_capture_run(captures[0]["capture_id"]) if captures else None
    return templates.TemplateResponse(
        "captures.html",
        {
            "request": request,
            "active_page": "captures",
            "captures": captures,
            "capture": selected_capture,
        },
    )


@app.get("/captures/{capture_id}", response_class=HTMLResponse)
def capture_detail_page(request: Request, capture_id: str):
    captures = list_capture_runs()
    selected_capture = get_capture_run(capture_id)
    return templates.TemplateResponse(
        "captures.html",
        {
            "request": request,
            "active_page": "captures",
            "captures": captures,
            "capture": selected_capture,
        },
    )


@app.get("/analysis", response_class=HTMLResponse)
def analysis_page(request: Request):
    captures = get_analysis_capture_options()
    return templates.TemplateResponse(
        "analysis.html",
        {
            "request": request,
            "active_page": "analysis",
            "captures": captures,
        },
    )


@app.post("/api/sandbox/stream")
async def sandbox_stream(request: Request):
    payload = await request.json()
    return StreamingResponse(
        stream_response_events(
            model_id=payload.get("model_id", ""),
            prompt=payload.get("prompt", ""),
            continuation=payload.get("continuation", ""),
            max_new_tokens=int(payload.get("max_new_tokens", 64)),
            temperature=float(payload.get("temperature", 0.7)),
            capture_residuals=bool(payload.get("capture_residuals", False)),
            capture_blocks=[int(block) for block in payload.get("capture_blocks", [])],
            top_k=int(payload.get("top_k", 10)),
        ),
        media_type="application/x-ndjson",
    )


@app.post("/api/sandbox/stop/{run_id}")
def sandbox_stop(run_id: str):
    return JSONResponse({"stopped": stop_generation(run_id)})


@app.get("/api/captures")
def api_capture_runs():
    return {"captures": list_capture_runs()}


@app.get("/api/captures/{capture_id}")
def api_capture_run(capture_id: str):
    capture = get_capture_run(capture_id)
    if capture is None:
        return JSONResponse({"error": f"Unknown capture id: {capture_id}"}, status_code=404)
    return capture


@app.get("/api/tags")
def api_tags():
    return {"tags": list_tags()}


@app.post("/api/captures/{capture_id}/tags")
async def api_update_capture_tags(capture_id: str, request: Request):
    payload = await request.json()
    capture = update_capture_tags(
        capture_id,
        [str(tag) for tag in payload.get("tags", [])],
    )
    if capture is None:
        return JSONResponse({"error": f"Unknown capture id: {capture_id}"}, status_code=404)
    return {
        "capture_id": capture_id,
        "tags": sorted(capture.get("tags", [])),
    }


@app.post("/api/analysis/svd")
async def api_svd_analysis(request: Request):
    payload = await request.json()
    return compute_svd_analysis(
        capture_ids=[str(capture_id) for capture_id in payload.get("capture_ids", [])],
        normalize_tokens=bool(payload.get("normalize_tokens", True)),
        block_indices=[int(block) for block in payload.get("block_indices", [])],
        singular_x=int(payload.get("singular_x", 1)),
        singular_y=int(payload.get("singular_y", 2)),
    )
