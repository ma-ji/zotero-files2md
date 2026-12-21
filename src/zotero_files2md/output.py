"""Terminal formatting, progress rendering, and noise control for ``zotero_files2md``."""

from __future__ import annotations

import logging
import os
import re
import sys
import warnings
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Sequence, TextIO

if TYPE_CHECKING:
    from .converter import ConversionResult
    from .exporter import BatchExportSummary, ExportSummary
    from .settings import ExportSettings

_ANSI_CODES: dict[str, str] = {
    "reset": "\033[0m",
    "bold": "\033[1m",
    "dim": "\033[2m",
    "red": "\033[31m",
    "green": "\033[32m",
    "yellow": "\033[33m",
    "cyan": "\033[36m",
}

NOISY_WARNING_PATTERNS: tuple[tuple[str, type[Warning]], ...] = (
    (
        r"Using padding='same' with even kernel lengths and odd dilation.*",
        UserWarning,
    ),
    (
        r"TRITON_DEFAULT_FP_FUSION is unset.*",
        UserWarning,
    ),
)

NOISY_THIRD_PARTY_LOGGERS: tuple[str, ...] = (
    "docling",
    "docling_core",
    "docling_ibm_models",
    "MatchingPostProcessor",
    "rapidocr",
    "RapidOCR",
    "pypdfium2",
    "httpx",
    "httpcore",
    "urllib3",
)

_WRAPPER_EXCEPTION_NAMES = frozenset(
    {
        "RuntimeError",
        "ConversionError",
        "DocumentLoadError",
    }
)

_DOCLING_HASH_BOILERPLATE_RE = re.compile(
    r"(?:Conversion failed for:\s*\S+\s+with status:\s*\w+\.\s*Errors:\s*"
    r"|docling-parse could not load document\s+[0-9a-f]{16,}:\s*"
    r"|Failed to load document with key\s+key=[0-9a-f]{16,}:\s*"
    r"|parsing of key=[0-9a-f]{16,}\s+from\s+\w+:\s*)",
    re.IGNORECASE,
)

_PYDANTIC_META_RE = re.compile(r"\s*\[type=[^\]]+\].*$", re.DOTALL)
_PYDANTIC_URL_RE = re.compile(r"\s*For further information visit https?://\S+", re.IGNORECASE)
_WHITESPACE_RE = re.compile(r"\s+")


@dataclass(slots=True, frozen=True)
class FailedConversion:
    """Summary of a single attachment that failed to download, convert, or write."""

    attachment_key: str
    item_label: str
    source: Path
    output: Path
    error: str


def should_use_color(stream: TextIO | None = None) -> bool:
    """Return True if ANSI styling is appropriate for ``stream``."""
    if os.environ.get("NO_COLOR"):
        return False
    force = os.environ.get("FORCE_COLOR") or os.environ.get("CLICOLOR_FORCE")
    if force and force != "0":
        return True
    if os.environ.get("TERM", "").lower() == "dumb":
        return False
    target = sys.stderr if stream is None else stream
    return bool(hasattr(target, "isatty") and target.isatty())


def style(text: str, *styles: str, use_color: bool = False) -> str:
    """Wrap ``text`` in ANSI escape sequences when ``use_color`` is enabled."""
    if not use_color or not styles:
        return text
    prefix = "".join(_ANSI_CODES[name] for name in styles if name in _ANSI_CODES)
    if not prefix:
        return text
    return f"{prefix}{text}{_ANSI_CODES['reset']}"


def format_duration(seconds: float) -> str:
    """Format an elapsed duration in seconds into a compact human-readable string."""
    if seconds < 0:
        seconds = 0.0
    if seconds < 10.0:
        return f"{seconds:.1f}s"
    total_seconds = int(round(seconds))
    if total_seconds < 60:
        return f"{total_seconds}s"
    minutes, rem_seconds = divmod(total_seconds, 60)
    if minutes < 60:
        return f"{minutes}m {rem_seconds:02d}s"
    hours, rem_minutes = divmod(minutes, 60)
    return f"{hours}h {rem_minutes:02d}m {rem_seconds:02d}s"


def relative_display_path(path: Path, base_dir: Path | None = None) -> str:
    """Format ``path`` compactly relative to ``base_dir`` when possible."""
    if base_dir is not None:
        try:
            return path.resolve().relative_to(base_dir.resolve()).as_posix()
        except ValueError:
            try:
                return path.relative_to(base_dir).as_posix()
            except ValueError:
                pass
    if path.parent.name:
        return f"{path.parent.name}/{path.name}"
    return path.name or str(path)


def format_failure_target(
    attachment_key: str,
    filename: str | None,
    output_path: Path,
    base_dir: Path | None = None,
) -> str:
    """Build a concise label identifying the paper folder, source file, and Zotero key."""
    folder = output_path.parent.name
    if base_dir is not None:
        try:
            rel_parent = output_path.parent.resolve().relative_to(base_dir.resolve())
            if str(rel_parent) not in ("", "."):
                folder = rel_parent.as_posix()
        except ValueError:
            pass

    file_part = filename or attachment_key
    target = f"{folder}/{file_part}" if folder else file_part
    if attachment_key and attachment_key not in file_part:
        return f"{target} [{attachment_key}]"
    return target


def summarize_exception(exc: BaseException, *, max_length: int = 180) -> str:
    """Return a clean single-line root-cause summary for an exception chain."""
    chain: list[BaseException] = []
    seen: set[int] = set()
    current: BaseException | None = exc
    while current is not None and id(current) not in seen:
        seen.add(id(current))
        chain.append(current)
        if current.__cause__ is not None:
            current = current.__cause__
        elif current.__context__ is not None and not current.__suppress_context__:
            current = current.__context__
        else:
            current = None

    root = chain[-1]
    # If the deepest exception has an empty message, walk upward to find one with detail.
    chosen = root
    for candidate in reversed(chain):
        if str(candidate).strip():
            chosen = candidate
            break

    # If chosen is a generic wrapper with a non-empty deeper error, prefer the deeper one.
    if (
        type(chosen).__name__ in _WRAPPER_EXCEPTION_NAMES
        and chosen is not root
        and str(root).strip()
    ):
        chosen = root

    exc_type = type(chosen).__name__
    raw = str(chosen).strip()
    cleaned = _clean_error_message(raw, exc_type=exc_type)

    if cleaned:
        if cleaned.lower().startswith(f"{exc_type.lower()}:"):
            summary = cleaned
        else:
            summary = f"{exc_type}: {cleaned}"
    else:
        summary = exc_type

    if len(summary) > max_length:
        summary = summary[: max_length - 1].rstrip() + "…"
    return summary


def _clean_error_message(raw: str, *, exc_type: str) -> str:
    if not raw:
        return ""

    # Condense Pydantic ValidationError multi-line output to its core message.
    if exc_type == "ValidationError" or "validation error for " in raw:
        lines = [line.strip() for line in raw.splitlines() if line.strip()]
        pending_field: str | None = None
        for line in lines:
            if line.lower().startswith("for further information visit"):
                continue
            if "validation error for " in line or "validation errors for " in line:
                continue
            if "[type=" in line:
                trimmed = _PYDANTIC_META_RE.sub("", line).strip()
                trimmed = re.sub(r"^Value error,\s*", "", trimmed, flags=re.IGNORECASE)
                if trimmed:
                    detail = f"{pending_field}: {trimmed}" if pending_field else trimmed
                    return _WHITESPACE_RE.sub(" ", detail).strip()
            else:
                pending_field = line
        if pending_field:
            return _WHITESPACE_RE.sub(" ", pending_field).strip()

    text = _PYDANTIC_URL_RE.sub("", raw)
    text = _PYDANTIC_META_RE.sub("", text)
    text = _DOCLING_HASH_BOILERPLATE_RE.sub("", text)
    text = _WHITESPACE_RE.sub(" ", text).strip()
    return text


class ConsoleFormatter(logging.Formatter):
    """Clean human-friendly log formatter for TTYs and batch log files."""

    def __init__(self, stream: TextIO | None = None) -> None:
        super().__init__()
        self._stream = stream

    def format(self, record: logging.LogRecord) -> str:
        use_color = should_use_color(self._stream)
        message = record.getMessage()

        if record.exc_info:
            exc_text = self.formatException(record.exc_info)
            message = f"{message}\n{exc_text}" if message else exc_text

        if record.levelno >= logging.ERROR:
            # Progress failure lines already carry their own [i/N] ✗ prefix.
            if message.startswith("[") or message.startswith("\033["):
                return message
            tag = style("[ERROR]", "red", "bold", use_color=use_color)
            return f"{tag} {message}"
        if record.levelno >= logging.WARNING:
            tag = style("[WARN]", "yellow", "bold", use_color=use_color)
            return f"{tag} {message}"
        if record.levelno <= logging.DEBUG:
            tag = style("[DEBUG]", "dim", use_color=use_color)
            return f"{tag} {message}"
        return message


def configure_third_party_noise(*, debug: bool = False) -> None:
    """Suppress repetitive third-party warnings/logs unless debug logging is active."""
    action = "default" if debug else "ignore"
    for pattern, category in NOISY_WARNING_PATTERNS:
        warnings.filterwarnings(action, message=pattern, category=category)

    target_level = logging.NOTSET if debug else logging.ERROR
    for name in NOISY_THIRD_PARTY_LOGGERS:
        logging.getLogger(name).setLevel(target_level)


def format_export_header(
    settings: "ExportSettings", *, use_color: bool = False
) -> list[str]:
    """Build a compact multi-line startup banner for an export run."""
    title = style("zotero-files2md", "bold", "cyan", use_color=use_color)
    target = f"{settings.library_type}:{settings.library_id} -> {settings.output_dir}"
    ocr_mode = "full-page" if settings.force_full_page_ocr else "auto"
    max_workers = str(settings.max_workers) if settings.max_workers else "auto"

    docling_parts = [
        f"ocr={ocr_mode}",
        f"scale={settings.image_resolution_scale}",
        f"images={settings.image_processing}",
        f"table={settings.table_mode}",
        f"page_sections={settings.page_sections}",
        f"picture_desc={settings.do_picture_description}",
    ]
    if not settings.do_formula_enrichment:
        docling_parts.append("formula=False")
    if not settings.do_code_enrichment:
        docling_parts.append("code=False")

    return [
        f"{title} | {target}",
        (
            f"  Filters : {settings.describe_filters()} | "
            f"overwrite={settings.overwrite} | dry_run={settings.dry_run}"
        ),
        f"  Docling : {' | '.join(docling_parts)}",
        (
            f"  Workers : multi_gpu={settings.use_multi_gpu} | "
            f"workers_per_gpu={settings.workers_per_gpu} | max_workers={max_workers}"
        ),
    ]


def format_progress_line(
    index: int,
    total: int,
    result: "ConversionResult",
    *,
    output_dir: Path | None = None,
    use_color: bool = False,
) -> str:
    """Format a single ``[i/N]`` status line for a processed attachment."""
    width = len(str(max(total, 1)))
    counter = style(f"[{index:>{width}}/{total}]", "dim", use_color=use_color)
    duration_part = (
        " " + style(f"({format_duration(result.elapsed_seconds)})", "dim", use_color=use_color)
        if result.elapsed_seconds > 0
        else ""
    )

    if result.status == "converted":
        icon = style("✓", "green", "bold", use_color=use_color)
        target = relative_display_path(result.output, output_dir)
        retry_note = (
            " " + style("[CPU retry]", "yellow", use_color=use_color)
            if result.retried_on_cpu
            else ""
        )
        return f"{counter} {icon} {target}{duration_part}{retry_note}"

    if result.status == "failed":
        icon = style("✗", "red", "bold", use_color=use_color)
        target = result.item_label or relative_display_path(result.source, output_dir)
        reason = result.error or "conversion failed"
        err_text = style(reason, "red", use_color=use_color)
        return f"{counter} {icon} {target} — {err_text}{duration_part}"

    if result.status == "skipped":
        icon = style("↷", "yellow", "bold", use_color=use_color)
        target = relative_display_path(result.output, output_dir)
        reason = result.error or "already exists"
        return f"{counter} {icon} {target} — skipped ({reason})"

    # dry-run
    icon = style("•", "cyan", "bold", use_color=use_color)
    target = relative_display_path(result.output, output_dir)
    return f"{counter} {icon} {target} (dry-run)"


def format_export_summary(
    summary: "ExportSummary", *, use_color: bool = False
) -> str:
    """Render an aligned summary table and optional failure recap."""
    elapsed = (
        f" ({format_duration(summary.elapsed_seconds)})"
        if summary.elapsed_seconds > 0
        else ""
    )
    header = style(f"Export Summary{elapsed}", "bold", use_color=use_color)
    rule = style("─" * 34, "dim", use_color=use_color)

    rows: list[tuple[str, str, int, tuple[str, ...]]] = []
    if summary.dry_run > 0 and summary.converted == 0 and summary.failed == 0:
        rows.append(("•", "Dry-run", summary.dry_run, ("cyan",)))
        if summary.skipped:
            rows.append(("↷", "Skipped", summary.skipped, ("yellow",)))
    else:
        rows.append(("✓", "Converted", summary.converted, ("green",)))
        rows.append(("↷", "Skipped", summary.skipped, ("yellow",)))
        rows.append(("✗", "Failed", summary.failed, ("red",) if summary.failed else ("dim",)))
        if summary.dry_run:
            rows.append(("•", "Dry-run", summary.dry_run, ("cyan",)))

    count_width = max(len(str(summary.processed)), 4)
    lines = [header, rule]
    for icon, label, count, colors in rows:
        styled_icon = style(icon, *colors, "bold", use_color=use_color)
        lines.append(f"  {styled_icon} {label:<14} {count:>{count_width}}")
    lines.append(rule)
    total_label = style(f"{'Total':<14}", "bold", use_color=use_color)
    lines.append(f"    {total_label} {summary.processed:>{count_width}}")

    failure_lines = _format_failure_recap(summary.failures, use_color=use_color)
    if failure_lines:
        lines.append("")
        lines.extend(failure_lines)

    return "\n".join(lines)


def format_batch_summary(
    summary: "BatchExportSummary", *, use_color: bool = False
) -> str:
    """Render an aligned multi-collection summary table and failure recap."""
    n_runs = len(summary.runs)
    elapsed = (
        f", {format_duration(summary.elapsed_seconds)}"
        if summary.elapsed_seconds > 0
        else ""
    )
    noun = "collection" if n_runs == 1 else "collections"
    header = style(
        f"Batch Export Summary ({n_runs} {noun}{elapsed})",
        "bold",
        use_color=use_color,
    )

    col_w = max(
        len("Collection"),
        max((len(run.collection_key) for run in summary.runs), default=0),
    )
    num_w = max(
        5,
        len(str(summary.processed)),
    )

    table_header = (
        f"  {'Collection':<{col_w}}  {'Conv':>{num_w}}  {'Skip':>{num_w}}  "
        f"{'Fail':>{num_w}}  {'Total':>{num_w}}  Output"
    )
    rule_len = max(len(table_header) + 8, 52)
    rule = style("─" * rule_len, "dim", use_color=use_color)

    lines = [header, rule, style(table_header, "bold", use_color=use_color)]
    for run in summary.runs:
        rs = run.summary
        lines.append(
            f"  {run.collection_key:<{col_w}}  {rs.converted:>{num_w}}  "
            f"{rs.skipped:>{num_w}}  {rs.failed:>{num_w}}  "
            f"{rs.processed:>{num_w}}  {run.output_dir}"
        )
    lines.append(rule)
    lines.append(
        f"  {'Total':<{col_w}}  {summary.converted:>{num_w}}  "
        f"{summary.skipped:>{num_w}}  {summary.failed:>{num_w}}  "
        f"{summary.processed:>{num_w}}"
    )

    failure_lines = _format_failure_recap(summary.failures, use_color=use_color)
    if failure_lines:
        lines.append("")
        lines.extend(failure_lines)

    return "\n".join(lines)


def _format_failure_recap(
    failures: Sequence[FailedConversion], *, use_color: bool = False
) -> list[str]:
    if not failures:
        return []
    title = style(
        f"Failed attachments ({len(failures)}):",
        "red",
        "bold",
        use_color=use_color,
    )
    lines = [title]
    for item in failures:
        icon = style("✗", "red", "bold", use_color=use_color)
        target = item.item_label or str(item.source.name)
        lines.append(f"  {icon} {target}")
        lines.append(f"    {item.error}")
    return lines
