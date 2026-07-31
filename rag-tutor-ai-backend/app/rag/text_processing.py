import logging
import re

logger = logging.getLogger(__name__)

HYPHEN_LINE_BREAK = re.compile(r"(\w)-\s+(\w)")
PAGE_NUMBER_FOOTER = re.compile(
    r"\b(?:page\s*)?\d+\s*(?:of|/)\s*\d+\b",
    re.IGNORECASE,
)
REPEATED_HEADER = re.compile(r"^(.{4,40})\s+\1\s+", re.MULTILINE)


def fix_hyphenation(text: str) -> str:
    return HYPHEN_LINE_BREAK.sub(r"\1\2", text)


def strip_noise(text: str) -> str:
    text = re.sub(r"\n{3,}", "\n\n", text)
    text = PAGE_NUMBER_FOOTER.sub("", text)
    text = re.sub(r"Page \d+ of \d+", "", text, flags=re.IGNORECASE)
    text = REPEATED_HEADER.sub(r"\1 ", text)
    text = re.sub(r"[ \t]+", " ", text)
    return text.strip()


def clean_pdf_text(text: str) -> str:
    if not text:
        return ""

    text = fix_hyphenation(text)
    text = strip_noise(text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


def extract_page_text(page, ocr_enabled: bool = True) -> tuple[str, dict]:
    """Extract text from a PDF page, with optional OCR for scanned pages."""
    metadata: dict = {"ocr_applied": False}
    text = page.get_text("text") or page.get_text()
    cleaned = clean_pdf_text(text)

    if len(cleaned) >= 40 or not ocr_enabled:
        return cleaned, metadata

    try:
        import fitz
        from PIL import Image

        pixmap = page.get_pixmap(matrix=fitz.Matrix(2, 2), alpha=False)
        image = Image.frombytes("RGB", [pixmap.width, pixmap.height], pixmap.samples)

        try:
            import pytesseract

            ocr_text = pytesseract.image_to_string(image)
        except ImportError:
            logger.warning(
                "OCR skipped: install pytesseract and Tesseract for scanned PDFs."
            )
            return cleaned, metadata

        cleaned_ocr = clean_pdf_text(ocr_text)
        if len(cleaned_ocr) > len(cleaned):
            metadata["ocr_applied"] = True
            return cleaned_ocr, metadata
    except Exception as exc:
        logger.warning("OCR failed for page %s: %s", page.number, exc)

    return cleaned, metadata
