"""FastAPI app for the web dashboard (``ui/web``). A thin HTTP layer over ``dsagent.service`` and
``dsagent.api.views``: no statistics here, and nothing imports the UI.

Start it with::

    uv run uvicorn dsagent.api.app:app --port 8000

Then open http://127.0.0.1:8000/. Everything is under ``/api``; the static frontend is served from ``ui/web``
(override with ``$DSAGENT_WEB_DIR``). Run ids may contain ``/`` (an eval run is ``eval:<eval_id>/<run_id>``), so
the API writes that slash as ``~`` in URLs.
"""

from __future__ import annotations

import io
import logging
import math
import os
import zipfile
from collections.abc import Callable
from pathlib import Path
from typing import Any

from fastapi import FastAPI, File, Form, HTTPException, Query, Request, UploadFile
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse, PlainTextResponse, Response
from fastapi.staticfiles import StaticFiles

from dsagent import service
from dsagent.api import views
from dsagent.core.config import load_limits, load_orchestrator
from dsagent.core.playbooks import validate_playbooks
from dsagent.llm import load_llm_config
from dsagent.service import ServiceError

logger = logging.getLogger("dsagent.api")

DEFAULT_WEB_DIR = Path(__file__).resolve().parents[3] / "ui" / "web"


def _clean(obj: Any) -> Any:
    """Make a payload strict-JSON safe: NaN / inf become null."""
    if isinstance(obj, float):
        return obj if math.isfinite(obj) else None
    if isinstance(obj, dict):
        return {k: _clean(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_clean(v) for v in obj]
    return obj


def _ok(payload: Any, status: int = 200) -> JSONResponse:
    return JSONResponse(_clean(payload), status_code=status, headers={"Cache-Control": "no-store"})


def _key(run_id: str) -> str:
    """URL form -> run key (``~`` stands for ``/``)."""
    return run_id.replace("~", "/")


def _api_id(run_key: str) -> str:
    return run_key.replace("/", "~")


def _fail(exc: ServiceError) -> HTTPException:
    msg = str(exc)
    low = msg.lower()
    if "unknown run" in low or "no scorecard" in low or "has no readable state" in low:
        return HTTPException(404, msg)
    if "unknown chat session" in low:
        return HTTPException(404, msg)
    if "in progress" in low:
        return HTTPException(409, msg)
    return HTTPException(400, msg)


class _NoCacheStatic(StaticFiles):
    """Static files that are never cached, so an edited page is picked up on reload."""

    async def get_response(self, path: str, scope):  # type: ignore[override]
        resp = await super().get_response(path, scope)
        resp.headers["Cache-Control"] = "no-cache"
        return resp


def create_app(
    *,
    start_kwargs: Callable[[], dict[str, Any]] | None = None,
    web_dir: str | Path | None = None,
    review_kwargs: Callable[[], dict[str, Any]] | None = None,
    chat_kwargs: Callable[[], dict[str, Any]] | None = None,
) -> FastAPI:
    """Build the app. ``start_kwargs`` (tests) returns extra keyword arguments for ``service.start_run`` such as a
    fake ``llm`` and small ``limits``; ``review_kwargs`` the same for ``service.submit_review`` (a fake ``llm``)
    and ``chat_kwargs`` for ``service.send_chat``."""
    validate_playbooks()  # a bad playbook or policy file stops the server with a clear message
    load_orchestrator()
    app = FastAPI(title="DS Agent Workbench API", version="0.1.0")
    max_mb = load_limits().data.max_upload_mb

    @app.exception_handler(ServiceError)
    async def _service_error(_: Request, exc: ServiceError) -> JSONResponse:
        e = _fail(exc)
        return JSONResponse({"detail": e.detail}, status_code=e.status_code)

    # ---- helpers ----
    async def _resolve_data(
        file: UploadFile | None, benchmark: str | None, upload_id: str | None
    ) -> tuple[Path, Any]:
        """The data file for a request: an upload, a built-in benchmark, or an earlier upload by id."""
        given = [x for x in (file is not None and bool(file.filename), bool(benchmark), bool(upload_id)) if x]
        if len(given) != 1:
            raise HTTPException(400, "give exactly one of: a file, a benchmark name, an upload_id")
        if benchmark:
            b = next((b for b in service.list_benchmarks() if b.name == benchmark), None)
            if b is None:
                raise HTTPException(404, f"unknown benchmark {benchmark!r}")
            return Path(b.path), b
        if upload_id:
            if upload_id != Path(upload_id).name:
                raise HTTPException(400, "bad upload_id")
            p = service.runs_root() / service.UPLOADS_DIR / upload_id
            if not p.is_file():
                raise HTTPException(404, "unknown upload")
            return p, None
        assert file is not None
        data = await file.read()
        if len(data) > max_mb * 1024 * 1024:
            raise HTTPException(413, f"file is larger than {max_mb} MB")
        return service.save_upload(file.filename or "data.csv", data), None

    # ---- datasets and options ----
    @app.get("/api/health")
    def health() -> dict[str, Any]:
        return {"ok": True, "active_run": service.active_run()}

    @app.get("/api/datasets")
    def datasets() -> Response:
        return _ok([b.model_dump() for b in service.list_benchmarks()])

    @app.get("/api/profiles")
    def profiles() -> Response:
        return _ok([p.model_dump() for p in service.list_profiles()])

    @app.post("/api/datasets/inspect")
    async def inspect(
        file: UploadFile | None = File(None),
        benchmark: str | None = Form(None),
        upload_id: str | None = Form(None),
        goal: str | None = Form(None),
    ) -> Response:
        path, bench = await _resolve_data(file, benchmark, upload_id)
        info = views.inspect_dataset(path, goal)
        info["upload_id"] = None if bench else path.name
        if bench:
            info["benchmark"] = bench.name
            info["task"] = bench.task_type
            info["suggested_target"] = bench.target
            info["suggested_goal"] = bench.suggested_goal
            info["time_column"] = bench.time_column
        return _ok(info)

    # ---- runs ----
    @app.post("/api/runs", status_code=201)
    async def create_run(
        goal: str = Form(...),
        target: str | None = Form(None),
        task: str | None = Form(None),  # "clustering": no target, group the rows
        profile: str = Form("claude_dev"),
        metric: str | None = Form(None),
        time_column: str | None = Form(None),
        benchmark: str | None = Form(None),
        upload_id: str | None = Form(None),
        file: UploadFile | None = File(None),
        review_decisions: bool = Form(False),  # the dashboard's checkbox sends it (checked by default there)
    ) -> Response:
        known = sorted(load_llm_config().profiles)
        if profile not in known:
            raise HTTPException(400, f"unknown profile {profile!r}; known: {known}")
        path, bench = await _resolve_data(file, benchmark, upload_id)
        # runs started from the dashboard are FRESH: no LLM response cache, so agent timings and costs are real
        # (tests and evals pass their own settings)
        extra = {"enable_cache": False, **(start_kwargs() if start_kwargs else {})}
        clustering = task == "clustering" or bool(bench and bench.task_type == "clustering" and not target)
        run_id = service.start_run(
            path,
            goal,
            target=None if clustering else (target or None) or (bench.target if bench else None),
            task="clustering" if clustering else None,
            profile=profile,
            time_column=(time_column or None) or (bench.time_column if bench else None),
            metric=metric or None,
            review_decisions=review_decisions,
            **extra,
        )
        return _ok({"run_id": _api_id(run_id), "run_key": run_id}, 201)

    # ---- chat (Phase 9) ----
    @app.get("/api/chat")
    def chat_get(
        run_id: str | None = None, session: str | None = None, profile: str | None = None
    ) -> Response:
        view = service.chat_view(run_id=_key(run_id) if run_id else None, session=session, profile=profile)
        view["run_id"] = run_id
        return _ok(view)

    @app.post("/api/chat")
    async def chat_post(
        message: str = Form(...),
        profile: str | None = Form(None),
        run_id: str | None = Form(None),
        session: str | None = Form(None),
        benchmark: str | None = Form(None),
        upload_id: str | None = Form(None),
        file: UploadFile | None = File(None),
        review_decisions: bool = Form(False),
    ) -> Response:
        path = bench = None
        if not run_id and (benchmark or upload_id or (file is not None and file.filename)):
            path, bench = await _resolve_data(file, benchmark, upload_id)
        kwargs = chat_kwargs() if chat_kwargs else {}
        # a reply waits on the language model: keep the event loop (status polling) free meanwhile
        res = await run_in_threadpool(
            lambda: service.send_chat(
                message,
                profile=profile or None,
                run_id=_key(run_id) if run_id else None,
                session=session or None,
                data_path=path,
                time_column=bench.time_column if bench else None,
                review_decisions=review_decisions,
                **kwargs,
            )
        )
        res["run_id"] = run_id
        res["upload_id"] = path.name if path is not None and bench is None else None
        if res["started_run"]:
            res["started_run"] = _api_id(res["started_run"])
        for a in res["message"]["actions"]:
            a["api_id"] = _api_id(a["run_id"])
        return _ok(res)

    # ---- human review of the decisions (Phase 6) ----
    @app.get("/api/runs/{run_id}/review")
    def review(run_id: str) -> Response:
        return _ok(service.get_review(_key(run_id)))

    @app.post("/api/runs/{run_id}/review", status_code=202)
    async def submit_review(run_id: str, request: Request) -> Response:
        from dsagent.core.review import ReviewError

        try:
            body = await request.json()
        except ValueError:
            raise HTTPException(
                400, 'send JSON: {"actions": [{"decision_id", "action", "reason"}]}'
            ) from None
        actions = body.get("actions") if isinstance(body, dict) else None
        if not isinstance(actions, list):
            raise HTTPException(400, "'actions' must be a list")
        try:
            service.submit_review(_key(run_id), actions, **(review_kwargs() if review_kwargs else {}))
        except ReviewError as exc:
            return _ok({"detail": {"message": "The review was not accepted.", "problems": exc.problems}}, 422)
        return _ok({"resumed": True, "run_id": run_id}, 202)

    @app.get("/api/runs")
    def runs(include_evals: bool = True) -> Response:
        rows = [
            {**r.model_dump(), "api_id": _api_id(r.run_key)}
            for r in service.list_runs(include_evals=include_evals)
        ]
        return _ok({"active_run": service.active_run(), "runs": rows})

    @app.get("/api/runs/{run_id}/status")
    def status(run_id: str, cursor: str | None = Query(None)) -> Response:
        return _ok({**views.status_view(_key(run_id), cursor), "run_id": run_id})

    @app.get("/api/runs/{run_id}/results")
    def results(run_id: str) -> Response:
        return _ok(views.build_dashboard(_key(run_id)))

    @app.get("/api/runs/{run_id}/artifacts")
    def artifacts(run_id: str) -> Response:
        return _ok(views.list_artifacts(_key(run_id)))

    @app.get("/api/runs/{run_id}/artifacts/{name}")
    def artifact(run_id: str, name: str) -> Response:
        key = _key(run_id)
        path = views.artifact_path(key, name)
        if path is not None:
            return FileResponse(path)
        if name in ("pipeline.py", "requirements.txt"):  # runs from before the export tool: generated now
            pipe = views.pipeline_files(key)
            if pipe:
                return PlainTextResponse(pipe[name])
        service._paths(key)  # a 404 for an unknown run, before the file 404
        raise HTTPException(404, f"no artifact {name!r} in this run")

    @app.get("/api/runs/{run_id}/report")
    def report(run_id: str, format: str = "html") -> Response:  # noqa: A002
        key = _key(run_id)
        if format == "md":
            md = service.read_run_file(key, "report.md")
            if md is None:
                raise HTTPException(404, "this run has no report yet")
            return Response(md, media_type="text/markdown; charset=utf-8")
        html = service.read_run_file(key, "report.html")
        if html is None:
            raise HTTPException(404, "this run has no report yet")
        return HTMLResponse(html.decode("utf-8"))

    @app.get("/api/runs/{run_id}/validation")
    def validation(run_id: str, format: str = "html") -> Response:  # noqa: A002
        name = "model_validation.md" if format == "md" else "model_validation.html"
        data = service.read_run_file(_key(run_id), name)
        if data is None:
            raise HTTPException(404, "this run has no model validation document")
        if format == "md":
            return Response(data, media_type="text/markdown; charset=utf-8")
        return HTMLResponse(data.decode("utf-8"))

    @app.get("/api/playbooks")
    def playbooks(run_id: str | None = None) -> Response:
        return _ok(views.playbooks_view(_key(run_id) if run_id else None))

    @app.get("/api/runs/{run_id}/bundle.zip")
    def bundle(run_id: str) -> Response:
        key = _key(run_id)
        files = views.bundle_files(key)
        if not files:
            raise HTTPException(404, "nothing to export yet")
        buf = io.BytesIO()
        with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as z:
            for name, data in files.items():
                z.writestr(name, data)
        short = run_id.split("~")[-1]
        return Response(
            buf.getvalue(),
            media_type="application/zip",
            headers={"Content-Disposition": f'attachment; filename="dsagent-{short}.zip"'},
        )

    # ---- the saved model: card, scoring new data (Phase 6) ----
    @app.get("/api/runs/{run_id}/model")
    def model(run_id: str) -> Response:
        card = service.model_card(_key(run_id))
        if card is None:
            raise HTTPException(404, "this run has no saved model (its final evaluation did not run)")
        return _ok(card)

    @app.post("/api/runs/{run_id}/predict")
    async def predict(run_id: str, file: UploadFile = File(...)) -> Response:
        from dsagent.tools.scoring import ScoringError

        data = await file.read()
        if len(data) > max_mb * 1024 * 1024:
            raise HTTPException(413, f"file is larger than {max_mb} MB")
        try:
            doc = service.score_file(_key(run_id), file.filename or "data.csv", data)
        except ScoringError as exc:
            return _ok({"detail": {"message": str(exc), "problems": exc.problems}}, 422)
        doc["download_url"] = f"/api/runs/{run_id}/predictions/{doc['download']}"
        return _ok(doc)

    @app.get("/api/runs/{run_id}/predictions/{name}")
    def predictions(run_id: str, name: str) -> Response:
        path = service.scored_file(_key(run_id), name)
        if path is None:
            raise HTTPException(404, "no such scored file")
        return FileResponse(path, media_type="text/csv", filename=name)

    # ---- evals ----
    @app.get("/api/evals")
    def evals() -> Response:
        return _ok([e.model_dump() for e in service.list_evals()])

    @app.get("/api/evals/autopilot-vs-agents")
    def evals_autopilot() -> Response:
        return _ok(views.autopilot_comparison())

    @app.get("/api/evals/compare")
    def evals_compare(a: str, b: str, profile: str | None = None) -> Response:
        return _ok(views.eval_compare(a, b, profile))

    @app.get("/api/evals/{eval_id}")
    def eval_one(eval_id: str) -> Response:
        return _ok(views.eval_detail(eval_id))

    # ---- the frontend ----
    root = Path(web_dir or os.environ.get("DSAGENT_WEB_DIR") or DEFAULT_WEB_DIR)
    if root.is_dir():
        app.mount("/", _NoCacheStatic(directory=root, html=True), name="web")
    else:
        logger.warning("web directory %s not found; only /api is served", root)
    return app


app = create_app()
