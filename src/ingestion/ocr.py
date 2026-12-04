"""Local OCR interfaces for image-based PDF pages."""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Protocol


@dataclass(frozen=True)
class OCRResult:
    """Result of one local OCR attempt."""

    text: str
    succeeded: bool
    extraction_method: str
    warning: str | None = None


class OCREngine(Protocol):
    def ocr_page(self, pdf_path: Path, page_number: int) -> OCRResult:
        """Extract text from one page and return its result."""


class TesseractOCREngine:
    """Render and OCR one PDF page at a time using Poppler and Tesseract."""

    def __init__(self, dpi: int = 200, timeout_seconds: int = 60) -> None:
        self.dpi = dpi
        self.timeout_seconds = timeout_seconds

    def ocr_page(self, pdf_path: Path, page_number: int) -> OCRResult:
        try:
            import pdf2image
            import pytesseract
        except ImportError as exc:
            return OCRResult(
                text="",
                succeeded=False,
                extraction_method="tesseract",
                warning=(
                    "OCR dependencies are missing. Install pytesseract and "
                    "pdf2image, and ensure Tesseract is installed."
                ),
            )

        try:
            pytesseract.get_tesseract_version()
        except pytesseract.TesseractNotFoundError:
            return OCRResult(
                text="",
                succeeded=False,
                extraction_method="tesseract",
                warning=(
                    "Tesseract executable was not found. Install Tesseract OCR "
                    "and add it to PATH."
                ),
            )
        except Exception as exc:
            return OCRResult(
                text="",
                succeeded=False,
                extraction_method="tesseract",
                warning=f"Tesseract availability check failed: {exc}",
            )

        try:
            images = pdf2image.convert_from_path(
                str(pdf_path),
                dpi=self.dpi,
                first_page=page_number,
                last_page=page_number,
                fmt="ppm",
            )
        except Exception as exc:
            return OCRResult(
                text="",
                succeeded=False,
                extraction_method="tesseract",
                warning=(
                    f"Could not render PDF page {page_number}. "
                    "Ensure Poppler is installed and accessible; "
                    f"rendering error: {exc}"
                ),
            )

        if not images:
            return OCRResult(
                text="",
                succeeded=False,
                extraction_method="tesseract",
                warning=f"No rendered image was produced for PDF page {page_number}.",
            )

        try:
            image = images[0]
            text = pytesseract.image_to_string(
                image,
                timeout=self.timeout_seconds,
            )
            return OCRResult(
                text=text or "",
                succeeded=bool(text and text.strip()),
                extraction_method="tesseract",
                warning=(
                    None
                    if text and text.strip()
                    else f"OCR returned no usable text for PDF page {page_number}."
                ),
            )
        except Exception as exc:
            return OCRResult(
                text="",
                succeeded=False,
                extraction_method="tesseract",
                warning=f"OCR failed on PDF page {page_number}: {exc}",
            )
        finally:
            for image in images:
                try:
                    image.close()
                except Exception:
                    pass
