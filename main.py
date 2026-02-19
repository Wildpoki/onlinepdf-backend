"""
FastAPI backend for the PDF Editor.

Session model: each session stores the current fitz.Document plus a history stack
of PDF byte snapshots for undo. Before every destructive edit, a snapshot is pushed.
UNDO_LIMIT caps how many undo steps are kept per session.
"""

import os
import uuid
import base64
from typing import Optional

from fastapi import FastAPI, File, UploadFile, HTTPException, Query
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import Response
from pydantic import BaseModel

import fitz
import pdf_engine as engine

app = FastAPI(title="PDF Editor API", version="1.0.0")

allowed_origins = [
    "https://wildpoki.com",
    "https://www.wildpoki.com",
    "http://localhost:5173",
    "http://localhost:8000",
]

extra_origin = os.environ.get("EXTRA_CORS_ORIGIN")
if extra_origin:
    allowed_origins.append(extra_origin)

app.add_middleware(
    CORSMiddleware,
    allow_origins=allowed_origins,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

UNDO_LIMIT = 30

# Session store: { session_id: { "doc": fitz.Document, "history": [bytes, ...] } }
SESSIONS: dict = {}


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------

def _get_session(session_id: str) -> dict:
    s = SESSIONS.get(session_id)
    if s is None:
        raise HTTPException(status_code=404, detail=f"Session '{session_id}' not found")
    return s


def _snapshot(session: dict) -> None:
    """Push a snapshot of the current document onto the undo history stack."""
    doc = session["doc"]
    snapshot_bytes = doc.tobytes(garbage=0, deflate=False)
    session["history"].append(snapshot_bytes)
    if len(session["history"]) > UNDO_LIMIT:
        session["history"].pop(0)


def _pages_response(doc: fitz.Document, history_length: int) -> dict:
    """Build the standard pages response used by upload, undo, etc."""
    pages = []
    for i in range(doc.page_count):
        size = engine.get_page_size(doc, i)
        blocks = engine.get_text_blocks(doc, i)
        pages.append({
            "page": i,
            "width": size["width"],
            "height": size["height"],
            "blocks": blocks,
        })
    return {
        "page_count": doc.page_count,
        "pages": pages,
        "history_length": history_length,
    }


# ---------------------------------------------------------------------------
# Health
# ---------------------------------------------------------------------------

@app.get("/api/health")
def health():
    return {"status": "ok"}


# ---------------------------------------------------------------------------
# Debug — diagnose what content a PDF has
# ---------------------------------------------------------------------------

@app.post("/api/debug/inspect")
async def debug_inspect(file: UploadFile = File(...)):
    """
    Accept a PDF and return content-type breakdown for each page.
    Useful to diagnose whether a PDF has extractable text or just vector paths.
    """
    pdf_bytes = await file.read()
    doc = fitz.open(stream=pdf_bytes, filetype="pdf")
    result = []
    for i in range(min(doc.page_count, 5)):
        page = doc[i]
        raw = page.get_text("dict")
        text_blocks = [b for b in raw.get("blocks", []) if b.get("type") == 0]
        non_empty_spans = sum(
            1
            for b in text_blocks
            for line in b.get("lines", [])
            for span in line.get("spans", [])
            if span.get("text", "").strip()
        )
        paths = page.get_drawings()
        result.append({
            "page": i,
            "non_empty_spans": non_empty_spans,
            "drawing_paths": len(paths),
            "diagnosis": (
                "text-as-outlines (no extractable text)" if non_empty_spans == 0 and len(paths) > 50
                else "has extractable text" if non_empty_spans > 0
                else "empty or image-only page"
            ),
        })
    doc.close()
    return {"pages": result}


# ---------------------------------------------------------------------------
# Upload / Open
# ---------------------------------------------------------------------------

@app.post("/api/upload")
async def upload_pdf(file: UploadFile = File(...)):
    """
    Accept a PDF file upload.
    Returns session_id, page_count, page sizes, text blocks, and history_length.
    """
    pdf_bytes = await file.read()
    if not pdf_bytes:
        raise HTTPException(status_code=400, detail="Empty file")

    doc = engine.open_pdf(pdf_bytes)
    session_id = str(uuid.uuid4())
    SESSIONS[session_id] = {"doc": doc, "history": []}

    resp = _pages_response(doc, history_length=0)
    resp["session_id"] = session_id
    return resp


@app.post("/api/create")
def create_blank():
    """Create a new blank A4 PDF session."""
    doc = engine.create_blank_pdf()
    session_id = str(uuid.uuid4())
    SESSIONS[session_id] = {"doc": doc, "history": []}

    resp = _pages_response(doc, history_length=0)
    resp["session_id"] = session_id
    return resp


# ---------------------------------------------------------------------------
# Undo
# ---------------------------------------------------------------------------

@app.post("/api/session/{session_id}/undo")
def undo(session_id: str):
    """Restore the previous document state from the undo history."""
    session = _get_session(session_id)
    if not session["history"]:
        raise HTTPException(status_code=400, detail="Nothing to undo")

    prev_bytes = session["history"].pop()
    session["doc"].close()
    session["doc"] = fitz.open(stream=prev_bytes, filetype="pdf")

    return _pages_response(session["doc"], len(session["history"]))


# ---------------------------------------------------------------------------
# Page rendering (PNG)
# ---------------------------------------------------------------------------

@app.get("/api/session/{session_id}/page/{page_number}/png")
def get_page_png(session_id: str, page_number: int, dpi: int = Query(default=150, ge=72, le=300)):
    """Render a page to PNG and return as image/png."""
    session = _get_session(session_id)
    doc = session["doc"]
    if page_number < 0 or page_number >= doc.page_count:
        raise HTTPException(status_code=404, detail="Page not found")
    png_bytes = engine.render_page_png(doc, page_number, dpi=dpi)
    return Response(content=png_bytes, media_type="image/png")


# ---------------------------------------------------------------------------
# Text block refresh
# ---------------------------------------------------------------------------

@app.get("/api/session/{session_id}/page/{page_number}/blocks")
def get_page_blocks(session_id: str, page_number: int):
    """Return current text blocks for a page (call after any edit)."""
    session = _get_session(session_id)
    doc = session["doc"]
    if page_number < 0 or page_number >= doc.page_count:
        raise HTTPException(status_code=404, detail="Page not found")
    size = engine.get_page_size(doc, page_number)
    blocks = engine.get_text_blocks(doc, page_number)
    return {"page": page_number, "width": size["width"], "height": size["height"], "blocks": blocks}


# ---------------------------------------------------------------------------
# Editing
# ---------------------------------------------------------------------------

class EditTextRequest(BaseModel):
    page: int
    bbox: list[float]
    new_text: str
    font: str
    size: float
    color: int


@app.post("/api/session/{session_id}/edit/text")
def edit_text(session_id: str, req: EditTextRequest):
    """Redact text at bbox and replace with new_text using same style."""
    session = _get_session(session_id)
    doc = session["doc"]
    if req.page < 0 or req.page >= doc.page_count:
        raise HTTPException(status_code=404, detail="Page not found")
    _snapshot(session)
    engine.redact_and_replace(doc, req.page, req.bbox, req.new_text, req.font, req.size, req.color)
    blocks = engine.get_text_blocks(doc, req.page)
    return {"page": req.page, "blocks": blocks, "history_length": len(session["history"])}


class AddTextRequest(BaseModel):
    page: int
    bbox: list[float]
    text: str
    font: str = "helv"
    size: float = 12
    color: int = 0x000000
    bold: bool = False
    italic: bool = False
    align: int = 0  # 0=left, 1=center, 2=right


@app.post("/api/session/{session_id}/edit/add-text")
def add_text(session_id: str, req: AddTextRequest):
    """Add a new free text box at the given bbox."""
    session = _get_session(session_id)
    doc = session["doc"]
    if req.page < 0 or req.page >= doc.page_count:
        raise HTTPException(status_code=404, detail="Page not found")
    _snapshot(session)
    engine.add_text_box(
        doc, req.page, req.bbox, req.text,
        req.font, req.size, req.color, req.bold, req.italic, req.align
    )
    blocks = engine.get_text_blocks(doc, req.page)
    return {"page": req.page, "blocks": blocks, "history_length": len(session["history"])}


class AddImageRequest(BaseModel):
    page: int
    bbox: list[float]
    image_b64: str


@app.post("/api/session/{session_id}/edit/add-image")
def add_image(session_id: str, req: AddImageRequest):
    """Insert an image (base64-encoded) at the given bbox."""
    session = _get_session(session_id)
    doc = session["doc"]
    if req.page < 0 or req.page >= doc.page_count:
        raise HTTPException(status_code=404, detail="Page not found")
    try:
        image_bytes = base64.b64decode(req.image_b64)
    except Exception:
        raise HTTPException(status_code=400, detail="Invalid base64 image data")
    _snapshot(session)
    engine.add_image(doc, req.page, image_bytes, req.bbox)
    return {"page": req.page, "status": "ok", "history_length": len(session["history"])}


# ---------------------------------------------------------------------------
# Page management
# ---------------------------------------------------------------------------

@app.post("/api/session/{session_id}/pages/add")
def add_page(session_id: str, after: Optional[int] = Query(default=None)):
    """Add a blank page after the given page index (default: end)."""
    session = _get_session(session_id)
    doc = session["doc"]
    _snapshot(session)
    new_idx = engine.add_blank_page(doc, after=after)
    size = engine.get_page_size(doc, new_idx)
    return {
        "page_count": doc.page_count,
        "new_page": new_idx,
        "width": size["width"],
        "height": size["height"],
        "history_length": len(session["history"]),
    }


@app.delete("/api/session/{session_id}/pages/{page_number}")
def delete_page(session_id: str, page_number: int):
    """Delete a page."""
    session = _get_session(session_id)
    doc = session["doc"]
    if doc.page_count <= 1:
        raise HTTPException(status_code=400, detail="Cannot delete the only page")
    if page_number < 0 or page_number >= doc.page_count:
        raise HTTPException(status_code=404, detail="Page not found")
    _snapshot(session)
    engine.delete_page(doc, page_number)
    return {"page_count": doc.page_count, "history_length": len(session["history"])}


class MovePageRequest(BaseModel):
    from_idx: int
    to_idx: int


@app.post("/api/session/{session_id}/pages/move")
def move_page(session_id: str, req: MovePageRequest):
    """Reorder a page."""
    session = _get_session(session_id)
    doc = session["doc"]
    _snapshot(session)
    engine.move_page(doc, req.from_idx, req.to_idx)
    return {"page_count": doc.page_count, "history_length": len(session["history"])}


# ---------------------------------------------------------------------------
# Export
# ---------------------------------------------------------------------------

@app.get("/api/session/{session_id}/export")
def export_pdf(session_id: str):
    """Serialise the modified document and return it as a PDF download."""
    session = _get_session(session_id)
    doc = session["doc"]
    pdf_bytes = engine.export_pdf(doc)
    return Response(
        content=pdf_bytes,
        media_type="application/pdf",
        headers={"Content-Disposition": "attachment; filename=edited.pdf"},
    )


# ---------------------------------------------------------------------------
# Session cleanup
# ---------------------------------------------------------------------------

@app.delete("/api/session/{session_id}")
def close_session(session_id: str):
    """Free the in-memory document for a session."""
    if session_id in SESSIONS:
        SESSIONS[session_id]["doc"].close()
        del SESSIONS[session_id]
    return {"status": "closed"}
