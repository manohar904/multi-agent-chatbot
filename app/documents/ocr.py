"""Reads the text of scanned PDF pages, which have pictures of text instead of text.

RapidOCR runs on this computer, with models that come with the package, so pages are never
sent anywhere to be read.
"""

from collections.abc import Sequence
from functools import lru_cache

RENDER_SCALE = 2  # 144 dots per inch: small print stays readable


class OcrError(Exception):
    """The pages could not be read."""


def read_scanned_pages(data: bytes, page_numbers: Sequence[int]) -> dict[int, str]:
    """Return the recognised text of these pages of a PDF, by page number (counted from 1)."""
    import pypdfium2 as pdfium  # slow to import, so only when a scanned page is found

    try:
        pdf = pdfium.PdfDocument(data)
        try:
            found = {}
            for number in page_numbers:
                image = pdf[number - 1].render(scale=RENDER_SCALE).to_numpy()
                found[number] = _recognise(image)
            return found
        finally:
            pdf.close()
    except Exception as exc:  # pdfium and onnxruntime raise many types of error
        raise OcrError(str(exc) or type(exc).__name__) from exc


def _recognise(image) -> str:
    result = _engine()(image)
    return "\n".join(result.txts or ())  # lines, in reading order


@lru_cache(maxsize=1)
def _engine():
    from rapidocr import RapidOCR

    return RapidOCR(params={"Global.log_level": "warning"})
