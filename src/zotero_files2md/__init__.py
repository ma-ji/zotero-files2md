"""Tools for exporting Zotero-managed attachments to Markdown."""

from importlib import metadata

from .exporter import (
    BatchExportRun,
    BatchExportSummary,
    ExportSummary,
    export_collections,
    export_library,
)
from .output import FailedConversion

try:
    __version__ = metadata.version("zotero-files2md")
except metadata.PackageNotFoundError:  # pragma: no cover - fallback during development
    __version__ = "0.0.0"

__all__ = [
    "BatchExportRun",
    "BatchExportSummary",
    "ExportSummary",
    "FailedConversion",
    "export_collections",
    "export_library",
    "__version__",
]
