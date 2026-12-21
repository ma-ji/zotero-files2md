"""High-level orchestration for exporting Zotero-managed attachments to Markdown."""

from __future__ import annotations

import gc
import logging
import os
import time
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor, as_completed
from contextlib import ExitStack
from dataclasses import dataclass, replace
from multiprocessing import get_context
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import local
from typing import Mapping, Sequence

from .converter import (
    ConversionResult,
    convert_attachment_to_markdown,
)
from .models import AttachmentMetadata
from .output import (
    FailedConversion,
    format_batch_summary,
    format_duration,
    format_export_header,
    format_export_summary,
    format_failure_target,
    format_progress_line,
    summarize_exception,
)
from .settings import ExportSettings
from .utils import (
    compute_output_path,
    configure_worker_logging,
    get_logger,
    logger_uses_color,
    sync_logging_for_export,
)
from .zotero import ZoteroClient

logger = get_logger()


@dataclass(slots=True, frozen=True)
class ExportSummary:
    """Summary of a full export run."""

    processed: int
    converted: int
    skipped: int
    dry_run: int
    output_paths: tuple[Path, ...]
    failed: int = 0
    failures: tuple[FailedConversion, ...] = ()
    elapsed_seconds: float = 0.0

    def format_summary(self, *, use_color: bool = False) -> str:
        """Render a human-friendly summary table and failure recap."""
        return format_export_summary(self, use_color=use_color)

    def __str__(self) -> str:
        return self.format_summary(use_color=False)


@dataclass(slots=True, frozen=True)
class BatchExportRun:
    """Summary of a single batch entry."""

    collection_key: str
    output_dir: Path
    summary: ExportSummary


@dataclass(slots=True, frozen=True)
class BatchExportSummary:
    """Summary of a batch export run."""

    processed: int
    converted: int
    skipped: int
    dry_run: int
    output_paths: tuple[Path, ...]
    runs: tuple[BatchExportRun, ...]
    failed: int = 0
    failures: tuple[FailedConversion, ...] = ()
    elapsed_seconds: float = 0.0

    def format_summary(self, *, use_color: bool = False) -> str:
        """Render a human-friendly batch summary table and failure recap."""
        return format_batch_summary(self, use_color=use_color)

    def __str__(self) -> str:
        return self.format_summary(use_color=False)


def export_collections(
    base_settings: ExportSettings,
    collection_output_dirs: Mapping[str, Path],
) -> BatchExportSummary:
    """Export multiple collections, each to its own output directory.

    Args:
        base_settings: Shared settings used for each export run. The output
            directory and collection filter are overridden per collection.
        collection_output_dirs: Mapping of collection key -> output directory.

    Returns:
        BatchExportSummary with totals and per-collection results.
    """
    if not collection_output_dirs:
        msg = "At least one collection output mapping must be provided."
        raise ValueError(msg)

    started = time.perf_counter()
    runs: list[BatchExportRun] = []
    output_paths: list[Path] = []
    failures: list[FailedConversion] = []

    processed = converted = skipped = failed = dry_run = 0

    for collection_key, output_dir in collection_output_dirs.items():
        run_settings = replace(
            base_settings,
            output_dir=Path(output_dir),
            collections={collection_key},
        )
        run_summary = export_library(run_settings)
        runs.append(
            BatchExportRun(
                collection_key=collection_key,
                output_dir=run_settings.output_dir,
                summary=run_summary,
            )
        )

        processed += run_summary.processed
        converted += run_summary.converted
        skipped += run_summary.skipped
        failed += run_summary.failed
        dry_run += run_summary.dry_run
        output_paths.extend(run_summary.output_paths)
        failures.extend(run_summary.failures)

    return BatchExportSummary(
        processed=processed,
        converted=converted,
        skipped=skipped,
        dry_run=dry_run,
        output_paths=tuple(output_paths),
        runs=tuple(runs),
        failed=failed,
        failures=tuple(failures),
        elapsed_seconds=time.perf_counter() - started,
    )


def export_library(settings: ExportSettings) -> ExportSummary:
    """Export all matching Zotero attachments to Markdown via the Web API.

    All imported file attachments are considered; conversion is delegated to
    Docling, which may skip unsupported formats.
    """
    started = time.perf_counter()
    log_level, _ = sync_logging_for_export(logger)
    use_color = logger_uses_color(logger)

    for line in format_export_header(settings, use_color=use_color):
        logger.info("%s", line)
    if logger.isEnabledFor(logging.DEBUG):
        for line in settings.to_cli_summary():
            logger.debug("%s", line)

    results: list[ConversionResult] = []

    with TemporaryDirectory(prefix="zotero-files2md-") as tmp_dir:
        temp_dir = Path(tmp_dir)

        with ZoteroClient(settings) as client:
            # Fetch all imported attachments regardless of MIME type
            attachments = list(client.iter_attachments())

        total_attachments = len(attachments)
        if total_attachments == 0:
            logger.info("No attachments matched the requested filters.")
            return summarize_results([], elapsed_seconds=time.perf_counter() - started)

        if settings.dry_run:
            logger.info(
                "Dry run: %d attachment(s) matched (no files downloaded or written).",
                total_attachments,
            )
            for idx, attachment in enumerate(attachments, start=1):
                output_path = compute_output_path(
                    attachment,
                    settings.output_dir,
                    settings.reference_folder_name,
                )
                result = ConversionResult(
                    source=Path(attachment.filename or attachment.attachment_key),
                    output=output_path,
                    status="dry-run",
                    attachment_key=attachment.attachment_key,
                    item_label=format_failure_target(
                        attachment.attachment_key,
                        attachment.filename,
                        output_path,
                        settings.output_dir,
                    ),
                )
                results.append(result)
                logger.info(
                    "%s",
                    format_progress_line(
                        idx,
                        total_attachments,
                        result,
                        output_dir=settings.output_dir,
                        use_color=use_color,
                    ),
                )
            return summarize_results(
                results, elapsed_seconds=time.perf_counter() - started
            )

        attachments_to_process: list[AttachmentMetadata] = []
        seen_output_paths: set[Path] = set()
        skipped_existing = 0
        skipped_duplicate = 0

        for attachment in attachments:
            output_path = compute_output_path(
                attachment,
                settings.output_dir,
                settings.reference_folder_name,
            )

            if output_path in seen_output_paths:
                skipped_duplicate += 1
                logger.debug(
                    "Skipping duplicate output path for attachment %s: %s",
                    attachment.attachment_key,
                    output_path,
                )
                results.append(
                    ConversionResult(
                        source=Path(attachment.filename or attachment.attachment_key),
                        output=output_path,
                        status="skipped",
                        attachment_key=attachment.attachment_key,
                        error="duplicate output path",
                    )
                )
                continue

            if output_path.exists() and not settings.overwrite:
                skipped_existing += 1
                logger.debug("Skipping existing file: %s", output_path)
                results.append(
                    ConversionResult(
                        source=Path(attachment.filename or attachment.attachment_key),
                        output=output_path,
                        status="skipped",
                        attachment_key=attachment.attachment_key,
                        error="already exists",
                    )
                )
                continue

            seen_output_paths.add(output_path)
            attachments_to_process.append(attachment)

        plan_parts = [f"{len(attachments_to_process)} to convert"]
        if skipped_existing:
            plan_parts.append(f"{skipped_existing} already exist")
        if skipped_duplicate:
            plan_parts.append(f"{skipped_duplicate} duplicate")
        logger.info(
            "Found %d attachment(s): %s.",
            total_attachments,
            ", ".join(plan_parts),
        )

        if not attachments_to_process:
            return summarize_results(
                results, elapsed_seconds=time.perf_counter() - started
            )

        total_to_convert = len(attachments_to_process)

        if settings.use_multi_gpu:
            gpu_count = _detect_gpu_count()
        else:
            gpu_count = 0

        if settings.use_multi_gpu and gpu_count > 0:
            max_workers_total = settings.max_workers or total_to_convert
            max_workers_by_gpu = gpu_count * settings.workers_per_gpu
            total_workers = max(
                1,
                min(
                    total_to_convert,
                    max_workers_total,
                    max_workers_by_gpu,
                ),
            )
            gpus_used = min(gpu_count, total_workers)
            gpu_ids = list(range(gpu_count))[:gpus_used]

            base_workers = total_workers // gpus_used
            remainder = total_workers % gpus_used
            processes_per_gpu = {
                gpu_id: base_workers + (1 if idx < remainder else 0)
                for idx, gpu_id in enumerate(gpu_ids)
            }
            logger.info(
                "Converting %d attachment(s) with %d GPU worker(s) across %d GPU(s) (<= %d/GPU).",
                total_to_convert,
                total_workers,
                gpus_used,
                settings.workers_per_gpu,
            )
            if total_workers > gpus_used:
                logger.warning(
                    "Multiple worker processes per GPU can trigger CUDA out-of-memory errors. "
                    "Consider lowering --workers-per-gpu or disabling picture description."
                )

            processed: list[ConversionResult | None] = [None] * total_to_convert
            with ExitStack() as stack:
                executors_by_gpu = {
                    gpu_id: stack.enter_context(
                        ProcessPoolExecutor(
                            max_workers=processes_per_gpu[gpu_id],
                            initializer=_init_worker,
                            initargs=(gpu_id, log_level),
                            mp_context=get_context("spawn"),
                        )
                    )
                    for gpu_id in gpu_ids
                }
                executor_slots = [
                    executors_by_gpu[gpu_id]
                    for gpu_id in gpu_ids
                    for _ in range(processes_per_gpu[gpu_id])
                ]
                future_to_index = {}
                for idx, attachment in enumerate(attachments_to_process):
                    executor = executor_slots[idx % total_workers]
                    future = executor.submit(
                        _process_attachment, attachment, settings, temp_dir
                    )
                    future_to_index[future] = idx

                for completed_idx, future in enumerate(
                    as_completed(future_to_index), start=1
                ):
                    result = future.result()
                    processed[future_to_index[future]] = result
                    _log_progress_result(
                        completed_idx,
                        total_to_convert,
                        result,
                        output_dir=settings.output_dir,
                        use_color=use_color,
                    )

            results.extend([result for result in processed if result is not None])
        else:
            max_workers = settings.max_workers or min(12, os.cpu_count() or 4)
            max_workers = max(1, min(max_workers, total_to_convert))
            logger.info(
                "Converting %d attachment(s) with %d CPU worker thread(s).",
                total_to_convert,
                max_workers,
            )

            processed: list[ConversionResult | None] = [None] * total_to_convert
            with ThreadPoolExecutor(max_workers=max_workers) as executor:
                future_to_index = {
                    executor.submit(_process_attachment, attachment, settings, temp_dir): idx
                    for idx, attachment in enumerate(attachments_to_process)
                }

                for completed_idx, future in enumerate(
                    as_completed(future_to_index), start=1
                ):
                    result = future.result()
                    processed[future_to_index[future]] = result
                    _log_progress_result(
                        completed_idx,
                        total_to_convert,
                        result,
                        output_dir=settings.output_dir,
                        use_color=use_color,
                    )

            results.extend([result for result in processed if result is not None])

    return summarize_results(results, elapsed_seconds=time.perf_counter() - started)


_worker_local = local()


def _detect_gpu_count() -> int:
    try:
        import torch
    except Exception:
        return 0
    try:
        return torch.cuda.device_count() if torch.cuda.is_available() else 0
    except Exception:
        return 0


def _log_progress_result(
    index: int,
    total: int,
    result: ConversionResult,
    *,
    output_dir: Path,
    use_color: bool,
) -> None:
    line = format_progress_line(
        index,
        total,
        result,
        output_dir=output_dir,
        use_color=use_color,
    )
    if result.status == "failed":
        logger.error("%s", line)
    else:
        logger.info("%s", line)


def _init_worker(gpu_id: int | None = None, log_level: int = logging.INFO) -> None:
    if gpu_id is not None:
        os.environ["CUDA_VISIBLE_DEVICES"] = str(gpu_id)
    configure_worker_logging(log_level)


def _get_download_client(settings: ExportSettings):
    key = (settings.library_id, settings.library_type, settings.api_key)
    cached_key = getattr(_worker_local, "zotero_key", None)
    cached_client = getattr(_worker_local, "zotero_client", None)

    if cached_client is None or cached_key != key:
        from pyzotero.zotero import Zotero as ZoteroAPI

        cached_client = ZoteroAPI(
            library_id=settings.library_id,
            library_type=settings.library_type,
            api_key=settings.api_key,
        )
        _worker_local.zotero_key = key
        _worker_local.zotero_client = cached_client

    return cached_client


def _download_attachment(settings: ExportSettings, attachment_key: str, destination: Path) -> None:
    client = _get_download_client(settings)
    binary = client.file(attachment_key)
    destination.write_bytes(binary)


def _maybe_free_worker_memory() -> None:
    try:
        import torch
    except Exception:
        return
    if not torch.cuda.is_available():
        return

    count = getattr(_worker_local, "cuda_cleanup_count", 0) + 1
    _worker_local.cuda_cleanup_count = count
    if count % 5 != 0:
        return

    torch.cuda.empty_cache()
    gc.collect()


def _process_attachment(
    attachment: AttachmentMetadata,
    settings: ExportSettings,
    temp_dir: Path,
) -> ConversionResult:
    started = time.perf_counter()
    output_path = compute_output_path(
        attachment,
        settings.output_dir,
        settings.reference_folder_name,
    )
    item_label = format_failure_target(
        attachment.attachment_key,
        attachment.filename,
        output_path,
        settings.output_dir,
    )
    if output_path.exists() and not settings.overwrite:
        return ConversionResult(
            source=Path(attachment.filename or attachment.attachment_key),
            output=output_path,
            status="skipped",
            attachment_key=attachment.attachment_key,
            item_label=item_label,
            error="already exists",
        )

    file_path = _temp_path_for_attachment(temp_dir, attachment)

    try:
        _download_attachment(settings, attachment.attachment_key, file_path)
    except Exception as exc:
        if logger.isEnabledFor(logging.DEBUG):
            logger.debug(
                "Full download traceback for %s:", item_label, exc_info=True
            )
        return ConversionResult(
            source=file_path,
            output=output_path,
            status="failed",
            attachment_key=attachment.attachment_key,
            item_label=item_label,
            error=f"download failed: {summarize_exception(exc)}",
            elapsed_seconds=time.perf_counter() - started,
        )

    try:
        result = convert_attachment_to_markdown(
            attachment, file_path, settings, emit_logs=False
        )
    except Exception as exc:
        if logger.isEnabledFor(logging.DEBUG):
            logger.debug(
                "Full conversion traceback for %s:", item_label, exc_info=True
            )
        result = ConversionResult(
            source=file_path,
            output=output_path,
            status="failed",
            attachment_key=attachment.attachment_key,
            item_label=item_label,
            error=summarize_exception(exc),
            elapsed_seconds=time.perf_counter() - started,
        )

    _maybe_free_worker_memory()

    return result


def _temp_path_for_attachment(base_dir: Path, attachment: AttachmentMetadata) -> Path:
    """Return a temporary path for a downloaded attachment.

    The path incorporates the Zotero attachment key and, when available, the
    original file extension to help Docling with format detection.
    """
    filename = attachment.filename or attachment.attachment_key
    suffix = Path(filename).suffix
    name = f"{attachment.attachment_key}{suffix}"
    return base_dir / name


def summarize_results(
    results: Sequence[ConversionResult],
    *,
    elapsed_seconds: float = 0.0,
) -> ExportSummary:
    """Aggregate individual conversion results into a summary."""
    converted = sum(result.status == "converted" for result in results)
    skipped = sum(result.status == "skipped" for result in results)
    failed = sum(result.status == "failed" for result in results)
    dry_run = sum(result.status == "dry-run" for result in results)
    failures = tuple(
        FailedConversion(
            attachment_key=result.attachment_key,
            item_label=result.item_label or result.source.name,
            source=result.source,
            output=result.output,
            error=result.error or "conversion failed",
        )
        for result in results
        if result.status == "failed"
    )
    summary = ExportSummary(
        processed=len(results),
        converted=converted,
        skipped=skipped,
        dry_run=dry_run,
        output_paths=tuple(result.output for result in results),
        failed=failed,
        failures=failures,
        elapsed_seconds=elapsed_seconds,
    )

    parts = [f"{summary.converted} converted", f"{summary.skipped} skipped"]
    if summary.failed:
        parts.append(f"{summary.failed} failed")
    if summary.dry_run:
        parts.append(f"{summary.dry_run} dry-run")
    duration_part = (
        f" in {format_duration(elapsed_seconds)}" if elapsed_seconds > 0 else ""
    )
    logger.info(
        "Export complete%s: %s (%d total).",
        duration_part,
        ", ".join(parts),
        summary.processed,
    )
    return summary
