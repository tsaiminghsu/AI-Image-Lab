"""FastAPI app for the caption editor. Listens on 127.0.0.1 only (see run.py).

Every request names the folder (`root`) it was made for. The server keeps one Dataset per opened
folder, so a second browser tab on another folder can never make the first tab's `rel` resolve
against the wrong directory.
"""

from __future__ import annotations

import os
import string
from pathlib import Path
from typing import Literal

from fastapi import FastAPI, HTTPException, Query, Request
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field
from starlette.middleware.trustedhost import TrustedHostMiddleware

from . import caption_ops, thumbs
from .dataset import IMAGE_EXTS, Blocked, Conflict, Dataset, DatasetError
from .store import Store

BACKEND_DIR = Path(__file__).resolve().parent.parent
FRONTEND_OUT = BACKEND_DIR.parent / "frontend" / "out"
GUARD_HEADER = "x-caption-editor"


# ---- request models (module level so FastAPI can resolve the string annotations) ----------


class OpIn(BaseModel):
    kind: Literal["add", "remove", "replace"]
    text: str = Field(max_length=10_000)
    replacement: str = Field(default="", max_length=10_000)
    position: Literal["start", "end"] = "end"
    case_sensitive: bool = False

    def to_op(self) -> caption_ops.Op:
        return caption_ops.Op(**self.model_dump())


class OpenIn(BaseModel):
    root: str


class LastIn(BaseModel):
    root: str
    rel: str


class SaveIn(BaseModel):
    root: str
    rel: str
    text: str = Field(max_length=100_000)
    etag: str
    force: bool = False


class TransformIn(BaseModel):
    text: str = Field(max_length=100_000)
    op: OpIn


class PreviewIn(BaseModel):
    root: str
    rels: list[str]
    op: OpIn


class ApplyItem(BaseModel):
    rel: str
    etag: str


class ApplyIn(BaseModel):
    root: str
    op: OpIn
    items: list[ApplyItem]


class ExportIn(BaseModel):
    root: str
    target: str
    only_captioned: bool = True


def create_app(data_dir: Path | None = None, serve_frontend: bool = True) -> FastAPI:
    data_dir = data_dir or BACKEND_DIR / "data"
    store = Store(data_dir / "settings.db")
    datasets: dict[str, Dataset] = {}

    app = FastAPI(title="Caption Editor Lite", docs_url=None, redoc_url=None, openapi_url=None)
    # A page on some other site resolving its own hostname to 127.0.0.1 (DNS rebinding) is refused.
    app.add_middleware(TrustedHostMiddleware, allowed_hosts=["127.0.0.1", "localhost"])

    @app.middleware("http")
    async def require_guard_header(request: Request, call_next):
        # No CORS is configured, so a custom header forces a preflight that other origins fail:
        # a web page elsewhere cannot make this server write files.
        if request.method not in ("GET", "HEAD") and request.headers.get(GUARD_HEADER) != "1":
            return JSONResponse({"detail": {"code": "forbidden", "message": "缺少必要的請求標頭"}}, status_code=403)
        return await call_next(request)

    @app.exception_handler(DatasetError)
    async def dataset_error(_request: Request, exc: DatasetError):
        status = {"not_found": 404, "blocked": 400, "conflict": 409}.get(exc.code, 400)
        detail: dict = {"code": exc.code, "message": exc.message}
        if isinstance(exc, Conflict):
            detail.update(current_text=exc.current_text or "", current_etag=exc.current_etag)
        return JSONResponse({"detail": detail}, status_code=status)

    @app.exception_handler(caption_ops.OpError)
    async def op_error(_request: Request, exc: caption_ops.OpError):
        return JSONResponse({"detail": {"code": "bad_op", "message": str(exc)}}, status_code=400)

    @app.exception_handler(OSError)
    async def os_error(_request: Request, exc: OSError):
        return JSONResponse({"detail": {"code": "os_error", "message": f"檔案系統錯誤：{exc}"}}, status_code=500)

    def dataset(root: str, rescan: bool = False) -> Dataset:
        if not root:
            raise HTTPException(400, {"code": "no_folder", "message": "尚未選擇資料夾"})
        path = Path(root).expanduser()
        if not path.is_absolute():
            raise HTTPException(
                400, {"code": "bad_path", "message": "請輸入完整的資料夾路徑（例如 D:\\datasets\\ruoxi）"}
            )
        path = path.resolve()
        key = str(path).casefold()
        ds = datasets.get(key)
        if ds is None:
            ds = Dataset(path, data_dir / "backups")
            ds.scan()
            datasets[key] = ds
        elif rescan:
            ds.scan()
        return ds

    # ---- folders -----------------------------------------------------------------------------

    @app.get("/api/health")
    def health():
        return {"ok": True}

    @app.get("/api/fs/list")
    def fs_list(path: str = ""):
        if not path:
            drives = [f"{d}:\\" for d in string.ascii_uppercase if os.path.exists(f"{d}:\\")]
            roots = drives or ["/"]
            return {"path": "", "parent": None, "dirs": [{"name": r, "path": r, "images": None} for r in roots]}
        p = Path(path)
        if not p.is_absolute() or not p.is_dir():
            raise HTTPException(404, {"code": "not_found", "message": f"資料夾不存在：{path}"})
        p = p.resolve()
        dirs = []
        try:
            children = sorted(os.scandir(p), key=lambda d: d.name.casefold())
        except OSError as exc:
            raise HTTPException(403, {"code": "denied", "message": f"無法開啟資料夾：{exc}"}) from exc
        images_here = 0
        for d in children:
            try:
                if d.is_dir() and not d.name.startswith((".", "$")):
                    dirs.append({"name": d.name, "path": str(p / d.name)})
                elif d.is_file() and Path(d.name).suffix.lower() in IMAGE_EXTS:
                    images_here += 1
            except OSError:
                continue
        parent = str(p.parent) if p.parent != p else ""
        return {"path": str(p), "parent": parent, "dirs": dirs, "images_here": images_here}

    @app.get("/api/recent")
    def recent():
        return {"folders": [f for f in store.recent() if Path(f).is_dir()]}

    @app.post("/api/folder/open")
    def open_folder(body: OpenIn):
        ds = dataset(body.root, rescan=True)
        store.touch(str(ds.root))
        last = store.last(str(ds.root))
        return {
            "root": str(ds.root),
            "items": [e.to_dict() for e in ds.entries.values()],
            "counts": ds.counts(),
            "last_rel": last if last in ds.entries else None,
        }

    @app.post("/api/folder/last")
    def set_last(body: LastIn):
        ds = dataset(body.root)
        ds.get(body.rel)
        store.set_last(str(ds.root), body.rel)
        return {"ok": True}

    # ---- images ------------------------------------------------------------------------------

    @app.get("/api/thumb")
    def thumb(root: str = Query(...), rel: str = Query(...)):
        entry = dataset(root).get(rel)
        try:
            path = thumbs.thumbnail(entry.image, data_dir / "thumbs")
        except (OSError, ValueError) as exc:
            raise HTTPException(422, {"code": "bad_image", "message": f"無法讀取圖片：{exc}"}) from exc
        return FileResponse(path, media_type="image/jpeg", headers={"Cache-Control": "max-age=3600"})

    @app.get("/api/image")
    def image(root: str = Query(...), rel: str = Query(...)):
        entry = dataset(root).get(rel)
        return FileResponse(entry.image, headers={"Cache-Control": "no-cache"})

    @app.get("/api/meta")
    def meta(root: str = Query(...), rel: str = Query(...)):
        entry = dataset(root).get(rel)
        try:
            info = thumbs.metadata(entry.image)
        except (OSError, ValueError) as exc:
            raise HTTPException(422, {"code": "bad_image", "message": f"無法讀取圖片：{exc}"}) from exc
        return {**info, "size": entry.size}

    # ---- captions ----------------------------------------------------------------------------

    @app.get("/api/caption")
    def get_caption(root: str = Query(...), rel: str = Query(...)):
        ds = dataset(root)
        return {"item": ds.reload(rel).to_dict(), "counts": ds.counts()}

    @app.put("/api/caption")
    def save_caption(body: SaveIn):
        ds = dataset(body.root)
        entry = ds.save_caption(body.rel, body.text, body.etag, force=body.force)
        return {"item": entry.to_dict(), "counts": ds.counts()}

    @app.post("/api/caption/transform")
    def transform(body: TransformIn):
        op = body.op.to_op()
        after = caption_ops.apply_op(body.text, op)
        matches = caption_ops.count_matches(body.text, op.text, op.case_sensitive) if op.kind == "replace" else None
        return {"text": after, "changed": after != body.text, "matches": matches}

    @app.post("/api/batch/preview")
    def batch_preview(body: PreviewIn):
        ds = dataset(body.root)
        op = body.op.to_op()
        caption_ops.validate(op)
        rows = []
        for rel in body.rels:
            e = ds.reload(rel)
            row = {"rel": rel, "etag": e.etag, "before": e.caption or "", "after": e.caption or "", "blocked": None}
            if e.status in ("conflict", "read_error"):
                row["blocked"] = e.error
            else:
                row["after"] = caption_ops.apply_op(e.caption or "", op)
            row["changed"] = row["blocked"] is None and row["after"] != row["before"]
            rows.append(row)
        return {"items": rows}

    @app.post("/api/batch/apply")
    def batch_apply(body: ApplyIn):
        ds = dataset(body.root)
        op = body.op.to_op()
        caption_ops.validate(op)
        applied, skipped, updated = [], [], []
        with ds.lock:
            for item in body.items:
                try:
                    e = ds.reload(item.rel)
                    if e.status in ("conflict", "read_error"):
                        raise Blocked(e.error or "這張不能修改")
                    if e.etag != item.etag:
                        raise Conflict("預覽之後 TXT 被修改過，已略過", e.caption, e.etag)
                    after = caption_ops.apply_op(e.caption or "", op)
                    if after == (e.caption or ""):
                        skipped.append({"rel": item.rel, "reason": "沒有變更"})
                        continue
                    ds.save_caption(item.rel, after, item.etag)
                    applied.append(item.rel)
                except (DatasetError, OSError) as exc:
                    skipped.append({"rel": item.rel, "reason": getattr(exc, "message", str(exc))})
                finally:
                    if item.rel in ds.entries:
                        updated.append(ds.entries[item.rel].to_dict())
        return {"applied": applied, "skipped": skipped, "items": updated, "counts": ds.counts()}

    # ---- export ------------------------------------------------------------------------------

    @app.post("/api/export")
    def export(body: ExportIn):
        ds = dataset(body.root)
        target = Path(body.target).expanduser()
        if not target.is_absolute():
            raise Blocked("請輸入完整的匯出資料夾路徑")
        return ds.export(target, only_captioned=body.only_captioned)

    if serve_frontend and FRONTEND_OUT.is_dir():
        app.mount("/", StaticFiles(directory=FRONTEND_OUT, html=True), name="frontend")

    return app
