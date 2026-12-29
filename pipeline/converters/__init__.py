"""One converter per (folder, format).

Importing this package registers every converter, so `route()` works without
the caller knowing which modules exist.
"""

from .base import Converter, Part, get, register, registered, route  # noqa: F401

# Importing a converter module is what registers it.
from . import slides_pptx  # noqa: F401,E402  (lecture slides)
from . import imm_jsonl, imm_pdf, imm_xml  # noqa: F401,E402  (publications)
from . import sds_docx, sds_pdf, sds_xlsx  # noqa: F401,E402  (safety data sheets)

__all__ = ["Converter", "Part", "get", "register", "registered", "route",
           "slides_pptx", "imm_xml", "imm_pdf", "imm_jsonl",
           "sds_pdf", "sds_docx", "sds_xlsx"]
