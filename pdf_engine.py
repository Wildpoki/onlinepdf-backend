"""
PyMuPDF wrapper — all PDF operations happen here.

Session model: one MuPDF Document per session_id, stored in memory.
The session dict is managed by main.py and passed into these functions.
"""

import fitz  # PyMuPDF
import uuid
from typing import Optional


# ---------------------------------------------------------------------------
# Document lifecycle
# ---------------------------------------------------------------------------

def open_pdf(pdf_bytes: bytes) -> fitz.Document:
    """Open PDF bytes and return a fitz Document."""
    return fitz.open(stream=pdf_bytes, filetype="pdf")


def create_blank_pdf(width: float = 595, height: float = 842) -> fitz.Document:
    """Create a new blank PDF (A4 by default)."""
    doc = fitz.open()
    doc.new_page(width=width, height=height)
    return doc


def export_pdf(doc: fitz.Document) -> bytes:
    """Serialise document to bytes for download."""
    return doc.tobytes(garbage=4, deflate=True)


# ---------------------------------------------------------------------------
# Text extraction
# ---------------------------------------------------------------------------

def get_text_blocks(doc: fitz.Document, page_number: int) -> list[dict]:
    """
    Return all text spans on a page with their bounding boxes and style info.

    Each block has:
      - text: str
      - bbox: [x0, y0, x1, y1]  (PDF points, origin top-left)
      - font: str
      - size: float
      - color: int  (RGB packed as 0xRRGGBB)
      - flags: int  (bold=16, italic=1, etc.)
      - block_no: int
      - line_no: int
      - span_no: int
    """
    page = doc[page_number]
    blocks = []
    # "dict" gives spans with a "text" field; "rawdict" uses "chars" instead.
    raw = page.get_text("dict", flags=fitz.TEXT_PRESERVE_WHITESPACE)
    for b_idx, block in enumerate(raw.get("blocks", [])):
        if block.get("type") != 0:  # 0 = text block
            continue
        for l_idx, line in enumerate(block.get("lines", [])):
            for s_idx, span in enumerate(line.get("spans", [])):
                text = span.get("text", "").strip()
                if not text:
                    continue
                blocks.append({
                    "text": text,
                    "bbox": list(span["bbox"]),
                    "font": span.get("font", ""),
                    "size": round(span.get("size", 12), 2),
                    "color": span.get("color", 0),
                    "flags": span.get("flags", 0),
                    "block_no": b_idx,
                    "line_no": l_idx,
                    "span_no": s_idx,
                })
    return blocks


def get_page_size(doc: fitz.Document, page_number: int) -> dict:
    """Return width and height of a page in PDF points."""
    page = doc[page_number]
    rect = page.rect
    return {"width": rect.width, "height": rect.height}


# ---------------------------------------------------------------------------
# Text editing
# ---------------------------------------------------------------------------

def redact_and_replace(
    doc: fitz.Document,
    page_number: int,
    bbox: list[float],
    new_text: str,
    font_name: str,
    font_size: float,
    color: int,
) -> None:
    """
    Replace the text at bbox with new_text using the same style.

    Strategy: draw an opaque white rectangle over the original text span,
    then insert the new text on top. This avoids apply_redactions() which
    rewrites the page content stream and can corrupt page transforms.

    Color is stored as a packed int (0xRRGGBB). We convert to (r, g, b) floats.
    """
    page = doc[page_number]
    rect = fitz.Rect(bbox)

    # Cover original text with an opaque white filled rectangle
    page.draw_rect(rect, color=(1, 1, 1), fill=(1, 1, 1), overlay=True)

    # Insert replacement text
    r = ((color >> 16) & 0xFF) / 255.0
    g = ((color >> 8) & 0xFF) / 255.0
    b = (color & 0xFF) / 255.0

    # insert_text origin is bottom-left of the text baseline
    origin = fitz.Point(rect.x0, rect.y1 - 1)

    # Attempt to use the original font name; fall back to Helvetica if not available
    try:
        page.insert_text(
            origin,
            new_text,
            fontname=font_name,
            fontsize=font_size,
            color=(r, g, b),
            overlay=True,
        )
    except Exception:
        page.insert_text(
            origin,
            new_text,
            fontname="helv",
            fontsize=font_size,
            color=(r, g, b),
            overlay=True,
        )


# ---------------------------------------------------------------------------
# Adding new content
# ---------------------------------------------------------------------------

def add_text_box(
    doc: fitz.Document,
    page_number: int,
    bbox: list[float],
    text: str,
    font_name: str = "helv",
    font_size: float = 12,
    color: int = 0x000000,
    bold: bool = False,
    italic: bool = False,
    align: int = 0,
) -> None:
    """
    Insert a new text box at bbox.

    font_name base values: helv (Helvetica), tiro (Times), cour (Courier)
    Bold/italic variants are derived automatically.
    align: 0=left, 1=center, 2=right, 3=justify
    """
    page = doc[page_number]
    rect = fitz.Rect(bbox)
    r = ((color >> 16) & 0xFF) / 255.0
    g = ((color >> 8) & 0xFF) / 255.0
    b = (color & 0xFF) / 255.0

    # Map base font + bold/italic to PyMuPDF built-in font names
    font_map = {
        # (base, bold, italic)
        ("helv", False, False): "helv",
        ("helv", True,  False): "hebo",
        ("helv", False, True ): "heit",
        ("helv", True,  True ): "hebi",
        ("tiro", False, False): "tiro",
        ("tiro", True,  False): "tibo",
        ("tiro", False, True ): "tiit",
        ("tiro", True,  True ): "tibi",
        ("cour", False, False): "cour",
        ("cour", True,  False): "cobo",
        ("cour", False, True ): "coit",
        ("cour", True,  True ): "cobi",
    }
    resolved_font = font_map.get((font_name, bold, italic), font_name)

    rc = page.insert_textbox(
        rect,
        text,
        fontname=resolved_font,
        fontsize=font_size,
        color=(r, g, b),
        align=align,
        overlay=True,
    )
    # rc < 0 means text didn't fit; log but don't fail
    if rc < 0:
        print(f"add_text_box: {-rc:.0f} chars didn't fit in rect {rect}")


def add_image(
    doc: fitz.Document,
    page_number: int,
    image_bytes: bytes,
    bbox: list[float],
) -> None:
    """Insert an image into a page at the given bounding box."""
    page = doc[page_number]
    rect = fitz.Rect(bbox)
    page.insert_image(rect, stream=image_bytes)


# ---------------------------------------------------------------------------
# Page management
# ---------------------------------------------------------------------------

def add_blank_page(
    doc: fitz.Document,
    after: Optional[int] = None,
    width: float = 595,
    height: float = 842,
) -> int:
    """
    Add a blank page. If after is given, inserts after that page index.
    Returns the new page index.
    """
    if after is None:
        after = doc.page_count - 1
    doc.new_page(pno=after + 1, width=width, height=height)
    return after + 1


def delete_page(doc: fitz.Document, page_number: int) -> None:
    """Delete a page by index."""
    doc.delete_page(page_number)


def move_page(doc: fitz.Document, from_idx: int, to_idx: int) -> None:
    """Move a page from from_idx to to_idx."""
    doc.move_page(from_idx, to_idx)


# ---------------------------------------------------------------------------
# Page rendering (PNG fallback for frontend)
# ---------------------------------------------------------------------------

def render_page_png(doc: fitz.Document, page_number: int, dpi: int = 150) -> bytes:
    """Render a page to PNG bytes at given DPI."""
    page = doc[page_number]
    mat = fitz.Matrix(dpi / 72, dpi / 72)
    pix = page.get_pixmap(matrix=mat, alpha=False)
    return pix.tobytes("png")
