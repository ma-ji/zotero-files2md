"""High-level orchestration for exporting Zotero-managed attachments to Markdown."""

from __future__ import annotations

import gc
import inspect
import logging
import os
import time
from collections import deque
from concurrent.futures import (
    FIRST_COMPLETED,
    Future,
    ProcessPoolExecutor,
    ThreadPoolExecutor,
    as_completed,
    wait,
)
from concurrent.futures.process import BrokenProcessPool
from contextlib import ExitStack
from dataclasses import dataclass, field, replace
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
from .state import (
    ExportStateStore,
    ScopeState,
    StateItem,
    compute_scope_key,
    default_state_path,
    find_missing_local_keys,
    has_remote_content_changed,
)
from .utils import (
    compute_output_path,
    configure_worker_logging,
    get_logger,
    logger_uses_color,
    sync_logging_for_export,
)
from .zotero import ZoteroClient, call_with_retry

logger = get_logger()
MAX_POOL_RESPAWNS = 3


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


@dataclass(slots=True, frozen=True)
class _WorkItem:
    plan_index: int
    work_index: int
    attachment: AttachmentMetadata
    settings: ExportSettings
    output_path: Path
    item_label: str
    force_overwrite: bool = False


@dataclass(slots=True)
class _CollectionPlan:
    plan_index: int
    collection_key: str
    settings: ExportSettings
    scope_key: str
    scope: ScopeState
    preflight_results: list[ConversionResult] = field(default_factory=list)
    work_items: list[_WorkItem] = field(default_factory=list)
    last_modified_version: int | None = None
    hit_limit: bool = False
    started_at: float = 0.0


def export_collections(
    base_settings: ExportSettings,
    collection_output_dirs: Mapping[str, Path],
) -> BatchExportSummary:
    """Export multiple collections using a shared parent cache and worker pool."""
    if not collection_output_dirs:
        msg = "At least one collection output mapping must be provided."
        raise ValueError(msg)

    started = time.perf_counter()
    log_level, _ = sync_logging_for_export(logger)
    use_color = logger_uses_color(logger)

    shared_parent_cache: dict[str, dict] = {}
    state_path = (
        base_settings.state_file or default_state_path()
        if base_settings.use_state and not base_settings.dry_run
        else None
    )
    state_store = (
        ExportStateStore.load(state_path) if state_path is not None else ExportStateStore()
    )

    plans: list[_CollectionPlan] = []
    all_work_items: list[_WorkItem] = []

    for plan_idx, (collection_key, output_dir) in enumerate(
        collection_output_dirs.items()
    ):
        run_settings = replace(
            base_settings,
            output_dir=Path(output_dir),
            collections={collection_key},
        )
        run_settings.output_dir = run_settings.output_dir.expanduser().resolve()
        plan = _prepare_collection_plan(
            plan_index=plan_idx,
            collection_key=collection_key,
            settings=run_settings,
            state_store=state_store,
            parent_cache=shared_parent_cache,
            use_color=use_color,
            next_work_index=len(all_work_items),
        )
        plans.append(plan)
        all_work_items.extend(plan.work_items)

    with TemporaryDirectory(prefix="zotero-files2md-") as tmp_dir:
        temp_dir = Path(tmp_dir)
        executed = (
            _execute_work_items(
                all_work_items,
                base_settings=base_settings,
                temp_dir=temp_dir,
                log_level=log_level,
                use_color=use_color,
            )
            if all_work_items
            else []
        )

    executed_by_work_idx = {idx: res for idx, res in enumerate(executed)}
    state_dirty = False
    runs: list[BatchExportRun] = []
    output_paths: list[Path] = []
    failures: list[FailedConversion] = []
    processed = converted = skipped = failed = dry_run = 0

    for plan in plans:
        plan_results = list(plan.preflight_results)
        plan_converted_results: list[tuple[_WorkItem, ConversionResult]] = []
        for item in plan.work_items:
            res = executed_by_work_idx[item.work_index]
            plan_results.append(res)
            plan_converted_results.append((item, res))

        if state_path is not None and not plan.settings.dry_run:
            _update_scope_state(plan, plan_converted_results)
            state_store.set_scope(plan.scope_key, plan.scope)
            state_dirty = True

        run_summary = summarize_results(
            plan_results,
            elapsed_seconds=max(0.0, time.perf_counter() - plan.started_at),
        )
        runs.append(
            BatchExportRun(
                collection_key=plan.collection_key,
                output_dir=plan.settings.output_dir,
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

    if state_dirty and state_path is not None:
        state_store.save(state_path)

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
    """Export all matching Zotero attachments to Markdown via the Web API."""
    started = time.perf_counter()
    log_level, _ = sync_logging_for_export(logger)
    use_color = logger_uses_color(logger)

    state_path = (
        settings.state_file or default_state_path()
        if settings.use_state and not settings.dry_run
        else None
    )
    state_store = (
        ExportStateStore.load(state_path) if state_path is not None else ExportStateStore()
    )

    plan = _prepare_collection_plan(
        plan_index=0,
        collection_key="",
        settings=settings,
        state_store=state_store,
        parent_cache=None,
        use_color=use_color,
        next_work_index=0,
    )

    all_results = list(plan.preflight_results)
    if plan.work_items:
        with TemporaryDirectory(prefix="zotero-files2md-") as tmp_dir:
            executed = _execute_work_items(
                plan.work_items,
                base_settings=settings,
                temp_dir=Path(tmp_dir),
                log_level=log_level,
                use_color=use_color,
            )
        all_results.extend(executed)
        converted_pairs = list(zip(plan.work_items, executed))
    else:
        converted_pairs = []

    if state_path is not None and not settings.dry_run:
        _update_scope_state(plan, converted_pairs)
        state_store.set_scope(plan.scope_key, plan.scope)
        state_store.save(state_path)

    return summarize_results(all_results, elapsed_seconds=time.perf_counter() - started)


def _client_accepts_kwarg(method, name: str) -> bool:
    try:
        sig = inspect.signature(method)
    except (TypeError, ValueError):
        return False
    if name in sig.parameters:
        return True
    return any(
        param.kind == inspect.Parameter.VAR_KEYWORD
        for param in sig.parameters.values()
    )


def _make_zotero_client(
    settings: ExportSettings, parent_cache: dict[str, dict] | None
) -> ZoteroClient:
    if parent_cache is not None and _client_accepts_kwarg(ZoteroClient, "parent_cache"):
        return ZoteroClient(settings, parent_cache=parent_cache)
    return ZoteroClient(settings)


def _call_iter_attachments(
    client,
    *,
    since: int | None = None,
    apply_limit: bool = False,
):
    kwargs: dict[str, object] = {}
    if since is not None and _client_accepts_kwarg(client.iter_attachments, "since"):
        kwargs["since"] = since
    if _client_accepts_kwarg(client.iter_attachments, "apply_limit"):
        kwargs["apply_limit"] = apply_limit
    return client.iter_attachments(**kwargs)


def _prepare_collection_plan(
    *,
    plan_index: int,
    collection_key: str,
    settings: ExportSettings,
    state_store: ExportStateStore,
    parent_cache: dict[str, dict] | None,
    use_color: bool,
    next_work_index: int,
) -> _CollectionPlan:
    started = time.perf_counter()
    for line in format_export_header(settings, use_color=use_color):
        logger.info("%s", line)
    if logger.isEnabledFor(logging.DEBUG):
        for line in settings.to_cli_summary():
            logger.debug("%s", line)

    scope_key = compute_scope_key(settings)
    scope = state_store.get_scope(scope_key)
    plan = _CollectionPlan(
        plan_index=plan_index,
        collection_key=collection_key,
        settings=settings,
        scope_key=scope_key,
        scope=scope,
        started_at=started,
    )

    with _make_zotero_client(settings, parent_cache) as client:
        supports_since = _client_accepts_kwarg(client.iter_attachments, "since")
        supports_by_keys = hasattr(client, "fetch_attachments_by_keys")
        use_incremental = (
            settings.use_state
            and not settings.overwrite
            and not settings.dry_run
            and scope.last_version is not None
            and supports_since
            and supports_by_keys
        )

        if use_incremental:
            _plan_incremental(plan, client, next_work_index=next_work_index)
        else:
            _plan_full_scan(
                plan,
                client,
                use_color=use_color,
                next_work_index=next_work_index,
            )

        plan.last_modified_version = getattr(client, "last_modified_version", None)

    return plan


def _plan_incremental(
    plan: _CollectionPlan,
    client,
    *,
    next_work_index: int,
) -> None:
    settings = plan.settings
    scope = plan.scope
    assert scope.last_version is not None

    missing_local_keys = find_missing_local_keys(scope, settings.output_dir)
    missing_local_set = set(missing_local_keys)

    delta_attachments = list(
        _call_iter_attachments(client, since=scope.last_version, apply_limit=False)
    )
    delta_keys = {att.attachment_key for att in delta_attachments}

    # Fetch locally deleted attachments not already present in the cloud delta.
    keys_to_refetch = [k for k in missing_local_keys if k not in delta_keys]
    refetched_attachments = (
        list(client.fetch_attachments_by_keys(keys_to_refetch))
        if keys_to_refetch
        else []
    )
    candidates = [*delta_attachments, *refetched_attachments]

    seen_output_paths: set[Path] = set()
    scheduled_keys: set[str] = set()
    up_to_date_count = 0
    prev_failed_count = 0
    skipped_duplicate = 0
    filtered_out = int(getattr(client, "filtered_out_count", 0) or 0)

    # Pre-account for unchanged items tracked in state.
    candidate_keys = {att.attachment_key for att in candidates}
    for key, item_state in scope.items.items():
        if key in candidate_keys or key in missing_local_set:
            continue
        output_path = settings.output_dir / item_state.output
        if item_state.status == "converted":
            up_to_date_count += 1
            seen_output_paths.add(output_path)
            plan.preflight_results.append(
                ConversionResult(
                    source=Path(item_state.output),
                    output=output_path,
                    status="skipped",
                    attachment_key=key,
                    error="up to date (cached)",
                )
            )
        elif item_state.status == "failed":
            prev_failed_count += 1
            plan.preflight_results.append(
                ConversionResult(
                    source=Path(item_state.output),
                    output=output_path,
                    status="skipped",
                    attachment_key=key,
                    error="previously failed (unchanged)",
                )
            )

    work_idx = next_work_index
    for attachment in candidates:
        if attachment.attachment_key in scheduled_keys:
            continue
        output_path = compute_output_path(
            attachment,
            settings.output_dir,
            settings.reference_folder_name,
        )
        prev = scope.items.get(attachment.attachment_key)
        remote_changed = has_remote_content_changed(attachment, prev)

        if output_path in seen_output_paths and not remote_changed:
            skipped_duplicate += 1
            plan.preflight_results.append(
                ConversionResult(
                    source=Path(attachment.filename or attachment.attachment_key),
                    output=output_path,
                    status="skipped",
                    attachment_key=attachment.attachment_key,
                    error="duplicate output path",
                )
            )
            continue

        if output_path.exists() and not remote_changed:
            if prev is not None and prev.status == "failed":
                prev_failed_count += 1
                reason = "previously failed (unchanged)"
            else:
                up_to_date_count += 1
                reason = "up to date (cached)"
            seen_output_paths.add(output_path)
            plan.preflight_results.append(
                ConversionResult(
                    source=Path(attachment.filename or attachment.attachment_key),
                    output=output_path,
                    status="skipped",
                    attachment_key=attachment.attachment_key,
                    error=reason,
                )
            )
            continue

        if (
            prev is not None
            and prev.status == "failed"
            and not remote_changed
            and attachment.attachment_key not in missing_local_set
        ):
            prev_failed_count += 1
            plan.preflight_results.append(
                ConversionResult(
                    source=Path(attachment.filename or attachment.attachment_key),
                    output=output_path,
                    status="skipped",
                    attachment_key=attachment.attachment_key,
                    error="previously failed (unchanged)",
                )
            )
            continue

        if settings.limit and len(plan.work_items) >= settings.limit:
            plan.hit_limit = True
            break

        seen_output_paths.add(output_path)
        scheduled_keys.add(attachment.attachment_key)
        plan.work_items.append(
            _WorkItem(
                plan_index=plan.plan_index,
                work_index=work_idx,
                attachment=attachment,
                settings=settings,
                output_path=output_path,
                item_label=format_failure_target(
                    attachment.attachment_key,
                    attachment.filename,
                    output_path,
                    settings.output_dir,
                ),
                force_overwrite=remote_changed,
            )
        )
        work_idx += 1

    parts = [f"{len(plan.work_items)} to convert"]
    if up_to_date_count:
        parts.append(f"{up_to_date_count} up-to-date")
    if prev_failed_count:
        parts.append(f"{prev_failed_count} previously failed (unchanged)")
    if skipped_duplicate:
        parts.append(f"{skipped_duplicate} duplicate")
    if filtered_out:
        parts.append(f"{filtered_out} unsupported/filtered")
    logger.info(
        "Incremental sync (since v%d): %s.",
        scope.last_version,
        ", ".join(parts),
    )


def _plan_full_scan(
    plan: _CollectionPlan,
    client,
    *,
    use_color: bool,
    next_work_index: int,
) -> None:
    settings = plan.settings
    seen_output_paths: set[Path] = set()
    skipped_existing = 0
    skipped_duplicate = 0
    total_seen = 0
    work_idx = next_work_index

    if settings.dry_run:
        dry_run_attachments = list(_call_iter_attachments(client, apply_limit=True))
        if not dry_run_attachments:
            logger.info("No attachments matched the requested filters.")
            return
        total_dry = len(dry_run_attachments)
        logger.info(
            "Dry run: %d attachment(s) matched (no files downloaded or written).",
            total_dry,
        )
        for idx, attachment in enumerate(dry_run_attachments, start=1):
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
            plan.preflight_results.append(result)
            logger.info(
                "%s",
                format_progress_line(
                    idx,
                    total_dry,
                    result,
                    output_dir=settings.output_dir,
                    use_color=use_color,
                ),
            )
        return

    for attachment in _call_iter_attachments(client, apply_limit=False):
        total_seen += 1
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
            plan.preflight_results.append(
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
            plan.preflight_results.append(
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
        plan.work_items.append(
            _WorkItem(
                plan_index=plan.plan_index,
                work_index=work_idx,
                attachment=attachment,
                settings=settings,
                output_path=output_path,
                item_label=format_failure_target(
                    attachment.attachment_key,
                    attachment.filename,
                    output_path,
                    settings.output_dir,
                ),
            )
        )
        work_idx += 1
        if settings.limit and len(plan.work_items) >= settings.limit:
            plan.hit_limit = True
            break

    filtered_out = int(getattr(client, "filtered_out_count", 0) or 0)
    if total_seen == 0:
        if filtered_out:
            logger.info(
                "No attachments matched the requested filters (%d unsupported/filtered).",
                filtered_out,
            )
        else:
            logger.info("No attachments matched the requested filters.")
        return

    plan_parts = [f"{len(plan.work_items)} to convert"]
    if skipped_existing:
        plan_parts.append(f"{skipped_existing} already exist")
    if skipped_duplicate:
        plan_parts.append(f"{skipped_duplicate} duplicate")
    if filtered_out:
        plan_parts.append(f"{filtered_out} unsupported/filtered")
    if plan.hit_limit:
        plan_parts.append(f"limit={settings.limit} reached")
    logger.info(
        "Found %d attachment(s): %s.",
        total_seen,
        ", ".join(plan_parts),
    )


def _update_scope_state(
    plan: _CollectionPlan,
    converted_pairs: Sequence[tuple[_WorkItem, ConversionResult]],
) -> None:
    output_dir = plan.settings.output_dir.resolve()
    for item, result in converted_pairs:
        if result.status not in ("converted", "failed"):
            continue
        try:
            rel_output = result.output.resolve().relative_to(output_dir).as_posix()
        except ValueError:
            rel_output = str(result.output)
        plan.scope.items[item.attachment.attachment_key] = StateItem(
            output=rel_output,
            status=result.status,
            version=item.attachment.version,
            md5=item.attachment.md5,
            error=result.error if result.status == "failed" else None,
        )

    # Also record preflight-skipped existing files only when we already have metadata?
    # Full scans don't know if an un-tracked on-disk file matches remote md5, so we only
    # record items processed in this run or already tracked in scope.items.
    if not plan.hit_limit and plan.last_modified_version is not None:
        if (
            plan.scope.last_version is None
            or plan.last_modified_version > plan.scope.last_version
        ):
            plan.scope.last_version = plan.last_modified_version


def _execute_work_items(
    work_items: Sequence[_WorkItem],
    *,
    base_settings: ExportSettings,
    temp_dir: Path,
    log_level: int,
    use_color: bool,
) -> list[ConversionResult]:
    total_to_convert = len(work_items)
    gpu_count = _detect_gpu_count() if base_settings.use_multi_gpu else 0

    if base_settings.use_multi_gpu and gpu_count > 0:
        return _execute_on_gpus(
            work_items,
            base_settings=base_settings,
            gpu_count=gpu_count,
            temp_dir=temp_dir,
            log_level=log_level,
            use_color=use_color,
        )

    max_workers = base_settings.max_workers or min(12, os.cpu_count() or 4)
    max_workers = max(1, min(max_workers, total_to_convert))
    resolved_threads = _resolve_docling_threads(base_settings, max_workers)
    logger.info(
        "Converting %d attachment(s) with %d CPU worker thread(s).",
        total_to_convert,
        max_workers,
    )

    results: list[ConversionResult | None] = [None] * total_to_convert
    with ThreadPoolExecutor(max_workers=max_workers) as executor:
        future_to_item = {}
        for item in work_items:
            plan_tmp = temp_dir / f"c{item.plan_index}"
            plan_tmp.mkdir(parents=True, exist_ok=True)
            item_settings = replace(item.settings, docling_num_threads=resolved_threads)
            fut = executor.submit(
                _process_attachment,
                item.attachment,
                item_settings,
                plan_tmp,
                force_overwrite=item.force_overwrite,
            )
            future_to_item[fut] = item

        for completed_idx, future in enumerate(as_completed(future_to_item), start=1):
            item = future_to_item[future]
            result = future.result()
            results[item.work_index] = result
            _log_progress_result(
                completed_idx,
                total_to_convert,
                result,
                output_dir=item.settings.output_dir,
                use_color=use_color,
            )

    return [res for res in results if res is not None]


def _make_gpu_pool(
    gpu_token: str,
    max_workers: int,
    log_level: int,
) -> ProcessPoolExecutor:
    return ProcessPoolExecutor(
        max_workers=max_workers,
        initializer=_init_worker,
        initargs=(gpu_token, log_level),
        mp_context=get_context("spawn"),
    )


def _execute_on_gpus(
    work_items: Sequence[_WorkItem],
    *,
    base_settings: ExportSettings,
    gpu_count: int,
    temp_dir: Path,
    log_level: int,
    use_color: bool,
) -> list[ConversionResult]:
    total_to_convert = len(work_items)
    max_workers_total = base_settings.max_workers or total_to_convert
    max_workers_by_gpu = gpu_count * base_settings.workers_per_gpu
    total_workers = max(
        1,
        min(total_to_convert, max_workers_total, max_workers_by_gpu),
    )
    gpus_used = min(gpu_count, total_workers)
    gpu_tokens = _resolve_visible_gpu_tokens(gpu_count)[:gpus_used]

    base_workers = total_workers // gpus_used
    remainder = total_workers % gpus_used
    processes_per_gpu = {
        tok: base_workers + (1 if idx < remainder else 0)
        for idx, tok in enumerate(gpu_tokens)
    }
    resolved_threads = _resolve_docling_threads(base_settings, total_workers)
    prefetch_workers = base_settings.prefetch_workers or min(4, max(2, total_workers))
    max_buffered = max(total_workers * 2, total_workers + 2)

    logger.info(
        "Converting %d attachment(s) with %d GPU worker(s) across %d GPU(s) (<= %d/GPU).",
        total_to_convert,
        total_workers,
        gpus_used,
        base_settings.workers_per_gpu,
    )
    if total_workers > gpus_used:
        logger.warning(
            "Multiple worker processes per GPU can trigger CUDA out-of-memory errors. "
            "Consider lowering --workers-per-gpu or disabling picture description."
        )

    adjusted_items = [
        replace(item, settings=replace(item.settings, docling_num_threads=resolved_threads))
        for item in work_items
    ]
    results: list[ConversionResult | None] = [None] * total_to_convert
    pending_downloads: deque[_WorkItem] = deque(adjusted_items)
    ready_queue: deque[tuple[_WorkItem, Path]] = deque()
    download_futures: dict[Future, _WorkItem] = {}
    convert_futures: dict[Future, tuple[str, _WorkItem, Path]] = {}

    pools: dict[str, ProcessPoolExecutor] = {}
    free_slots: dict[str, int] = dict(processes_per_gpu)
    respawn_counts: dict[str, int] = {tok: 0 for tok in gpu_tokens}
    completed_count = 0

    def _record_result(item: _WorkItem, result: ConversionResult) -> None:
        nonlocal completed_count
        results[item.work_index] = result
        completed_count += 1
        _log_progress_result(
            completed_count,
            total_to_convert,
            result,
            output_dir=item.settings.output_dir,
            use_color=use_color,
        )

    def _fail_pool_and_maybe_respawn(tok: str, trigger_label: str) -> None:
        # Rescue sibling in-flight futures on the broken pool before shutting it down.
        siblings = [
            fut
            for fut, (fut_tok, _, _) in convert_futures.items()
            if fut_tok == tok
        ]
        for sib_fut in siblings:
            _, sib_item, sib_path = convert_futures.pop(sib_fut)
            free_slots[tok] += 1
            if sib_path.exists():
                ready_queue.appendleft((sib_item, sib_path))
            else:
                pending_downloads.appendleft(sib_item)

        broken_pool = pools.pop(tok, None)
        if broken_pool is not None:
            broken_pool.shutdown(wait=False, cancel_futures=True)

        if respawn_counts[tok] < MAX_POOL_RESPAWNS:
            respawn_counts[tok] += 1
            logger.warning(
                "GPU %s worker pool terminated abruptly on %s; respawning (%d/%d).",
                tok,
                trigger_label,
                respawn_counts[tok],
                MAX_POOL_RESPAWNS,
            )
            pools[tok] = _make_gpu_pool(tok, processes_per_gpu[tok], log_level)
            free_slots[tok] = processes_per_gpu[tok]
        else:
            free_slots[tok] = 0
            logger.warning(
                "GPU %s worker pool exceeded respawn limit (%d); continuing on remaining workers.",
                tok,
                MAX_POOL_RESPAWNS,
            )

    download_pool = ThreadPoolExecutor(max_workers=prefetch_workers)
    try:
        for tok in gpu_tokens:
            pools[tok] = _make_gpu_pool(tok, processes_per_gpu[tok], log_level)

        while pending_downloads or download_futures or ready_queue or convert_futures:
            if not pools:
                # No healthy GPU pools left; fail all remaining items cleanly.
                for fut, dl_item in list(download_futures.items()):
                    download_futures.pop(fut, None)
                    try:
                        dl_path, _ = fut.result(timeout=0)
                        _safe_unlink(dl_path)
                    except Exception:
                        pass
                    _record_result(
                        dl_item,
                        ConversionResult(
                            source=Path(dl_item.attachment.filename or dl_item.attachment.attachment_key),
                            output=dl_item.output_path,
                            status="failed",
                            attachment_key=dl_item.attachment.attachment_key,
                            item_label=dl_item.item_label,
                            error="no healthy GPU worker pools remaining",
                        ),
                    )
                while ready_queue:
                    r_item, r_path = ready_queue.popleft()
                    _safe_unlink(r_path)
                    _record_result(
                        r_item,
                        ConversionResult(
                            source=r_path,
                            output=r_item.output_path,
                            status="failed",
                            attachment_key=r_item.attachment.attachment_key,
                            item_label=r_item.item_label,
                            error="no healthy GPU worker pools remaining",
                        ),
                    )
                while pending_downloads:
                    p_item = pending_downloads.popleft()
                    _record_result(
                        p_item,
                        ConversionResult(
                            source=Path(p_item.attachment.filename or p_item.attachment.attachment_key),
                            output=p_item.output_path,
                            status="failed",
                            attachment_key=p_item.attachment.attachment_key,
                            item_label=p_item.item_label,
                            error="no healthy GPU worker pools remaining",
                        ),
                    )
                break

            while (
                pending_downloads
                and len(download_futures) < prefetch_workers
                and (len(download_futures) + len(ready_queue)) < max_buffered
            ):
                dl_item = pending_downloads.popleft()
                plan_tmp = temp_dir / f"c{dl_item.plan_index}"
                plan_tmp.mkdir(parents=True, exist_ok=True)
                dl_fut = download_pool.submit(
                    _download_attachment_to_temp, dl_item, plan_tmp
                )
                download_futures[dl_fut] = dl_item

            while ready_queue and pools:
                available_gpus = [tok for tok in pools if free_slots.get(tok, 0) > 0]
                if not available_gpus:
                    break
                chosen_tok = max(available_gpus, key=lambda tok: free_slots[tok])
                conv_item, file_path = ready_queue.popleft()
                try:
                    conv_fut = pools[chosen_tok].submit(
                        _convert_downloaded_attachment,
                        conv_item.attachment,
                        file_path,
                        conv_item.settings,
                        force_overwrite=conv_item.force_overwrite,
                    )
                except BrokenProcessPool:
                    ready_queue.appendleft((conv_item, file_path))
                    _fail_pool_and_maybe_respawn(chosen_tok, conv_item.item_label)
                    continue
                convert_futures[conv_fut] = (chosen_tok, conv_item, file_path)
                free_slots[chosen_tok] -= 1

            active_futures = set(download_futures) | set(convert_futures)
            if not active_futures:
                break

            done, _ = wait(active_futures, return_when=FIRST_COMPLETED)

            for fut in done:
                if fut in download_futures:
                    dl_item = download_futures.pop(fut)
                    try:
                        dl_path, err_result = fut.result()
                    except Exception as exc:
                        err_result = ConversionResult(
                            source=Path(dl_item.attachment.filename or dl_item.attachment.attachment_key),
                            output=dl_item.output_path,
                            status="failed",
                            attachment_key=dl_item.attachment.attachment_key,
                            item_label=dl_item.item_label,
                            error=f"download failed: {summarize_exception(exc)}",
                        )
                        dl_path = None
                    if err_result is not None or dl_path is None:
                        _record_result(
                            dl_item,
                            err_result
                            or ConversionResult(
                                source=Path(dl_item.attachment.filename or dl_item.attachment.attachment_key),
                                output=dl_item.output_path,
                                status="failed",
                                attachment_key=dl_item.attachment.attachment_key,
                                item_label=dl_item.item_label,
                                error="download failed",
                            ),
                        )
                    else:
                        ready_queue.append((dl_item, dl_path))

            for fut in done:
                if fut not in convert_futures:
                    continue
                tok, conv_item, file_path = convert_futures.pop(fut)
                free_slots[tok] += 1
                try:
                    result = fut.result()
                    _safe_unlink(file_path)
                    _record_result(conv_item, result)
                except BrokenProcessPool:
                    _safe_unlink(file_path)
                    _record_result(
                        conv_item,
                        ConversionResult(
                            source=file_path,
                            output=conv_item.output_path,
                            status="failed",
                            attachment_key=conv_item.attachment.attachment_key,
                            item_label=conv_item.item_label,
                            error="worker process terminated abruptly (possible OOM or native parser crash)",
                        ),
                    )
                    _fail_pool_and_maybe_respawn(tok, conv_item.item_label)
                except Exception as exc:
                    _safe_unlink(file_path)
                    _record_result(
                        conv_item,
                        ConversionResult(
                            source=file_path,
                            output=conv_item.output_path,
                            status="failed",
                            attachment_key=conv_item.attachment.attachment_key,
                            item_label=conv_item.item_label,
                            error=summarize_exception(exc),
                        ),
                    )
    finally:
        for _, r_path in ready_queue:
            _safe_unlink(r_path)
        for pool in list(pools.values()):
            pool.shutdown(wait=True, cancel_futures=False)
        download_pool.shutdown(wait=True, cancel_futures=False)

    return [res for res in results if res is not None]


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


def _resolve_visible_gpu_tokens(gpu_count: int) -> list[str]:
    """Preserve inherited ``CUDA_VISIBLE_DEVICES`` device tokens when present."""
    raw = os.environ.get("CUDA_VISIBLE_DEVICES", "").strip()
    if raw:
        tokens = [tok.strip() for tok in raw.split(",") if tok.strip()]
        if len(tokens) >= gpu_count:
            return tokens[:gpu_count]
    return [str(i) for i in range(gpu_count)]


def _resolve_docling_threads(settings: ExportSettings, total_workers: int) -> int:
    if settings.docling_num_threads is not None:
        return settings.docling_num_threads
    return max(1, min(4, (os.cpu_count() or 4) // max(1, total_workers)))


def _safe_unlink(path: Path | None) -> None:
    if path is None:
        return
    try:
        path.unlink(missing_ok=True)
    except OSError:
        pass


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


def _init_worker(gpu_token: str | int | None = None, log_level: int = logging.INFO) -> None:
    if gpu_token is not None:
        os.environ["CUDA_VISIBLE_DEVICES"] = str(gpu_token)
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
    binary = call_with_retry(
        lambda: client.file(attachment_key),
        retries=settings.api_retries,
    )
    destination.write_bytes(binary)


def _download_attachment_to_temp(
    item: _WorkItem,
    temp_dir: Path,
) -> tuple[Path | None, ConversionResult | None]:
    started = time.perf_counter()
    file_path = _temp_path_for_attachment(temp_dir, item.attachment)
    try:
        _download_attachment(item.settings, item.attachment.attachment_key, file_path)
        return file_path, None
    except Exception as exc:
        _safe_unlink(file_path)
        if logger.isEnabledFor(logging.DEBUG):
            logger.debug(
                "Full download traceback for %s:", item.item_label, exc_info=True
            )
        return None, ConversionResult(
            source=file_path,
            output=item.output_path,
            status="failed",
            attachment_key=item.attachment.attachment_key,
            item_label=item.item_label,
            error=f"download failed: {summarize_exception(exc)}",
            elapsed_seconds=time.perf_counter() - started,
        )


def _convert_downloaded_attachment(
    attachment: AttachmentMetadata,
    file_path: Path,
    settings: ExportSettings,
    *,
    force_overwrite: bool = False,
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
    try:
        return convert_attachment_to_markdown(
            attachment,
            file_path,
            settings,
            emit_logs=False,
            force_overwrite=force_overwrite,
        )
    except Exception as exc:
        if logger.isEnabledFor(logging.DEBUG):
            logger.debug(
                "Full conversion traceback for %s:", item_label, exc_info=True
            )
        return ConversionResult(
            source=file_path,
            output=output_path,
            status="failed",
            attachment_key=attachment.attachment_key,
            item_label=item_label,
            error=summarize_exception(exc),
            elapsed_seconds=time.perf_counter() - started,
        )
    finally:
        _safe_unlink(file_path)
        _maybe_free_worker_memory()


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
    *,
    force_overwrite: bool = False,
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
    if output_path.exists() and not settings.overwrite and not force_overwrite:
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
                attachment,
                file_path,
                settings,
                emit_logs=False,
                force_overwrite=force_overwrite,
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
        return result
    finally:
        _safe_unlink(file_path)
        _maybe_free_worker_memory()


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
