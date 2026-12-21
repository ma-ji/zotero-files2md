"""Command-line interface for the ``zotero-files2md`` package."""

from __future__ import annotations

import logging
import sys
from typing import List, Optional

import typer

from .output import should_use_color
from .settings import (
    DEFAULT_EXCLUDED_EXTENSIONS,
    ExportSettings,
    LibraryType,
    ReferenceFolderName,
    TableMode,
    parse_collection_output_pairs,
)
from .utils import configure_logging

app = typer.Typer(
    add_completion=False,
    help=(
        "Export file attachments from a Zotero library to Markdown files "
        "using Docling and the Zotero Web API."
    ),
)

LOG_LEVELS = {
    "critical": logging.CRITICAL,
    "error": logging.ERROR,
    "warning": logging.WARNING,
    "info": logging.INFO,
    "debug": logging.DEBUG,
}


def _configure_logging(level: str) -> None:
    configure_logging(LOG_LEVELS[level])


@app.command("export")
def export_command(
    output_dir: str = typer.Argument(
        ...,
        help="Directory where Markdown files will be written.",
    ),
    api_key: str = typer.Option(
        ...,
        "--api-key",
        envvar="ZOTERO_API_KEY",
        prompt=True,
        hide_input=True,
        help="Zotero API key with read access to the target library.",
    ),
    library_id: str = typer.Option(
        ...,
        "--library-id",
        envvar="ZOTERO_LIBRARY_ID",
        prompt=True,
        help="Target Zotero library ID (numeric for user/group libraries).",
    ),
    library_type: LibraryType = typer.Option(
        "user",
        "--library-type",
        case_sensitive=False,
        help="Zotero library type: 'user' or 'group'.",
    ),
    collection: List[str] = typer.Option(
        None,
        "--collection",
        "-c",
        help="Filter by collection key (multiple allowed).",
    ),
    tag: List[str] = typer.Option(
        None,
        "--tag",
        "-t",
        help="Filter by tag name (multiple allowed).",
    ),
    content_type: List[str] = typer.Option(
        None,
        "--content-type",
        help="Only include attachments matching MIME type (repeatable).",
    ),
    extension: List[str] = typer.Option(
        None,
        "--extension",
        "-e",
        help="Only include attachments with these file extensions (repeatable, e.g. pdf).",
    ),
    exclude_extension: List[str] = typer.Option(
        None,
        "--exclude-extension",
        help="Additional file extensions to exclude before downloading (repeatable).",
    ),
    no_default_excludes: bool = typer.Option(
        False,
        "--no-default-excludes",
        help="Disable the built-in archive/binary extension exclusion list.",
    ),
    limit: Optional[int] = typer.Option(
        None,
        help="Limit the number of new attachments to export.",
    ),
    chunk_size: int = typer.Option(
        100,
        "--chunk-size",
        help="Number of attachments to fetch per API request (default 100).",
    ),
    max_workers: Optional[int] = typer.Option(
        None,
        "--max-workers",
        help=(
            "Upper bound on parallel download/conversion workers (default auto). "
            "In multi-GPU mode, total workers are additionally capped by "
            "GPU_count * --workers-per-gpu."
        ),
    ),
    workers_per_gpu: int = typer.Option(
        1,
        "--workers-per-gpu",
        help="Maximum worker processes per GPU in multi-GPU mode (lower to reduce OOM risk).",
    ),
    overwrite: bool = typer.Option(
        False,
        "--overwrite",
        help="Overwrite existing Markdown files instead of skipping.",
    ),
    dry_run: bool = typer.Option(
        False,
        "--dry-run",
        help=(
            "List target files without downloading attachments or "
            "writing Markdown output."
        ),
    ),
    force_full_page_ocr: bool = typer.Option(
        False,
        "--force-full-page-ocr",
        help="Force full-page OCR for better quality (slower).",
    ),
    do_picture_description: bool = typer.Option(
        False,
        "--do-picture-description",
        help="Enable GenAI picture description (slower).",
    ),
    formula_enrichment: bool = typer.Option(
        True,
        "--formula-enrichment/--no-formula-enrichment",
        help="Enable Docling formula/LaTeX enrichment (enabled by default).",
    ),
    code_enrichment: bool = typer.Option(
        True,
        "--code-enrichment/--no-code-enrichment",
        help="Enable Docling code block enrichment (enabled by default).",
    ),
    table_mode: TableMode = typer.Option(
        "accurate",
        "--table-mode",
        case_sensitive=False,
        help="Docling TableFormer mode: 'accurate' or 'fast'.",
    ),
    docling_threads: Optional[int] = typer.Option(
        None,
        "--docling-threads",
        help="CPU threads per Docling worker (default auto-scaled to avoid oversubscription).",
    ),
    image_resolution_scale: float = typer.Option(
        4.0,
        "--image-resolution-scale",
        help="Image resolution scale for Docling.",
    ),
    image_processing: str = typer.Option(
        "embed",
        "--image-processing",
        case_sensitive=False,
        help="How to handle images in Markdown output (embed, placeholder, drop).",
    ),
    page_sections: bool = typer.Option(
        True,
        "--page-sections/--no-page-sections",
        help=(
            "Emit machine-safe per-page header/body/footer section markers in Markdown "
            "(enabled by default)."
        ),
    ),
    reference_folder_name: ReferenceFolderName = typer.Option(
        "citation-key",
        "--reference-folder-name",
        case_sensitive=False,
        help=(
            "How to name each reference folder "
            "('citation-key' or 'item-title')."
        ),
    ),
    use_multi_gpu: bool = typer.Option(
        True,
        "--use-multi-gpu/--no-use-multi-gpu",
        help="Distribute processing across available GPUs.",
    ),
    state: bool = typer.Option(
        True,
        "--state/--no-state",
        help="Use incremental Zotero sync manifest (since=<version>) in user cache.",
    ),
    state_file: Optional[str] = typer.Option(
        None,
        "--state-file",
        help="Override path to the incremental sync state manifest JSON.",
    ),
    log_level: str = typer.Option(
        "info",
        "--log-level",
        case_sensitive=False,
        help="Logging verbosity (critical, error, warning, info, debug).",
    ),
) -> None:
    """Export file attachments managed by a Zotero library via the Web API."""
    level = log_level.lower()
    if level not in LOG_LEVELS:
        raise typer.BadParameter(f"Invalid log level: {log_level}")
    _configure_logging(level)

    resolved_excludes = (
        set(exclude_extension or ())
        if no_default_excludes
        else set(DEFAULT_EXCLUDED_EXTENSIONS) | set(exclude_extension or ())
    )

    try:
        settings = ExportSettings.from_cli_args(
            api_key=api_key,
            library_id=library_id,
            library_type=library_type.lower(),  # type: ignore[arg-type]
            output_dir=output_dir,
            collections=collection,
            tags=tag,
            content_types=content_type,
            allowed_extensions=extension,
            excluded_extensions=resolved_excludes,
            overwrite=overwrite,
            dry_run=dry_run,
            limit=limit,
            chunk_size=chunk_size,
            max_workers=max_workers,
            workers_per_gpu=workers_per_gpu,
            use_state=state,
            state_file=state_file,
            force_full_page_ocr=force_full_page_ocr,
            do_picture_description=do_picture_description,
            do_formula_enrichment=formula_enrichment,
            do_code_enrichment=code_enrichment,
            table_mode=table_mode.lower(),  # type: ignore[arg-type]
            docling_num_threads=docling_threads,
            image_resolution_scale=image_resolution_scale,
            image_processing=image_processing,
            page_sections=page_sections,
            use_multi_gpu=use_multi_gpu,
            reference_folder_name=reference_folder_name,
        )
    except (FileNotFoundError, ValueError) as exc:
        raise typer.BadParameter(str(exc)) from exc

    from .exporter import export_library

    summary = export_library(settings)

    typer.echo("")
    typer.echo(summary.format_summary(use_color=should_use_color(sys.stdout)))


@app.command("export-batch")
def export_batch_command(
    collection_output: List[str] = typer.Option(
        ...,
        "--collection-output",
        "-C",
        help="Export a collection to a specific output directory (repeatable): COLLECTION_KEY=OUTPUT_DIR.",
    ),
    api_key: str = typer.Option(
        ...,
        "--api-key",
        envvar="ZOTERO_API_KEY",
        prompt=True,
        hide_input=True,
        help="Zotero API key with read access to the target library.",
    ),
    library_id: str = typer.Option(
        ...,
        "--library-id",
        envvar="ZOTERO_LIBRARY_ID",
        prompt=True,
        help="Target Zotero library ID (numeric for user/group libraries).",
    ),
    library_type: LibraryType = typer.Option(
        "user",
        "--library-type",
        case_sensitive=False,
        help="Zotero library type: 'user' or 'group'.",
    ),
    tag: List[str] = typer.Option(
        None,
        "--tag",
        "-t",
        help="Filter by tag name (multiple allowed).",
    ),
    content_type: List[str] = typer.Option(
        None,
        "--content-type",
        help="Only include attachments matching MIME type (repeatable).",
    ),
    extension: List[str] = typer.Option(
        None,
        "--extension",
        "-e",
        help="Only include attachments with these file extensions (repeatable, e.g. pdf).",
    ),
    exclude_extension: List[str] = typer.Option(
        None,
        "--exclude-extension",
        help="Additional file extensions to exclude before downloading (repeatable).",
    ),
    no_default_excludes: bool = typer.Option(
        False,
        "--no-default-excludes",
        help="Disable the built-in archive/binary extension exclusion list.",
    ),
    limit: Optional[int] = typer.Option(
        None,
        help="Limit the number of new attachments to export (applies per collection).",
    ),
    chunk_size: int = typer.Option(
        100,
        "--chunk-size",
        help="Number of attachments to fetch per API request (default 100).",
    ),
    max_workers: Optional[int] = typer.Option(
        None,
        "--max-workers",
        help=(
            "Upper bound on parallel download/conversion workers (default auto). "
            "In multi-GPU mode, total workers are additionally capped by "
            "GPU_count * --workers-per-gpu."
        ),
    ),
    workers_per_gpu: int = typer.Option(
        1,
        "--workers-per-gpu",
        help="Maximum worker processes per GPU in multi-GPU mode (lower to reduce OOM risk).",
    ),
    overwrite: bool = typer.Option(
        False,
        "--overwrite",
        help="Overwrite existing Markdown files instead of skipping.",
    ),
    dry_run: bool = typer.Option(
        False,
        "--dry-run",
        help=(
            "List target files without downloading attachments or "
            "writing Markdown output."
        ),
    ),
    force_full_page_ocr: bool = typer.Option(
        False,
        "--force-full-page-ocr",
        help="Force full-page OCR for better quality (slower).",
    ),
    do_picture_description: bool = typer.Option(
        False,
        "--do-picture-description",
        help="Enable GenAI picture description (slower).",
    ),
    formula_enrichment: bool = typer.Option(
        True,
        "--formula-enrichment/--no-formula-enrichment",
        help="Enable Docling formula/LaTeX enrichment (enabled by default).",
    ),
    code_enrichment: bool = typer.Option(
        True,
        "--code-enrichment/--no-code-enrichment",
        help="Enable Docling code block enrichment (enabled by default).",
    ),
    table_mode: TableMode = typer.Option(
        "accurate",
        "--table-mode",
        case_sensitive=False,
        help="Docling TableFormer mode: 'accurate' or 'fast'.",
    ),
    docling_threads: Optional[int] = typer.Option(
        None,
        "--docling-threads",
        help="CPU threads per Docling worker (default auto-scaled to avoid oversubscription).",
    ),
    image_resolution_scale: float = typer.Option(
        4.0,
        "--image-resolution-scale",
        help="Image resolution scale for Docling.",
    ),
    image_processing: str = typer.Option(
        "embed",
        "--image-processing",
        case_sensitive=False,
        help="How to handle images in Markdown output (embed, placeholder, drop).",
    ),
    page_sections: bool = typer.Option(
        True,
        "--page-sections/--no-page-sections",
        help=(
            "Emit machine-safe per-page header/body/footer section markers in Markdown "
            "(enabled by default)."
        ),
    ),
    reference_folder_name: ReferenceFolderName = typer.Option(
        "citation-key",
        "--reference-folder-name",
        case_sensitive=False,
        help=(
            "How to name each reference folder "
            "('citation-key' or 'item-title')."
        ),
    ),
    use_multi_gpu: bool = typer.Option(
        True,
        "--use-multi-gpu/--no-use-multi-gpu",
        help="Distribute processing across available GPUs.",
    ),
    state: bool = typer.Option(
        True,
        "--state/--no-state",
        help="Use incremental Zotero sync manifest (since=<version>) in user cache.",
    ),
    state_file: Optional[str] = typer.Option(
        None,
        "--state-file",
        help="Override path to the incremental sync state manifest JSON.",
    ),
    log_level: str = typer.Option(
        "info",
        "--log-level",
        case_sensitive=False,
        help="Logging verbosity (critical, error, warning, info, debug).",
    ),
) -> None:
    """Export multiple collections to different output directories in one run."""
    level = log_level.lower()
    if level not in LOG_LEVELS:
        raise typer.BadParameter(f"Invalid log level: {log_level}")
    _configure_logging(level)

    resolved_excludes = (
        set(exclude_extension or ())
        if no_default_excludes
        else set(DEFAULT_EXCLUDED_EXTENSIONS) | set(exclude_extension or ())
    )

    try:
        collection_output_dirs = parse_collection_output_pairs(collection_output)
        if not collection_output_dirs:
            raise ValueError("At least one --collection-output must be provided.")

        first_output_dir = next(iter(collection_output_dirs.values()))
        base_settings = ExportSettings.from_cli_args(
            api_key=api_key,
            library_id=library_id,
            library_type=library_type.lower(),  # type: ignore[arg-type]
            output_dir=first_output_dir,
            collections=[],
            tags=tag,
            content_types=content_type,
            allowed_extensions=extension,
            excluded_extensions=resolved_excludes,
            overwrite=overwrite,
            dry_run=dry_run,
            limit=limit,
            chunk_size=chunk_size,
            max_workers=max_workers,
            workers_per_gpu=workers_per_gpu,
            use_state=state,
            state_file=state_file,
            force_full_page_ocr=force_full_page_ocr,
            do_picture_description=do_picture_description,
            do_formula_enrichment=formula_enrichment,
            do_code_enrichment=code_enrichment,
            table_mode=table_mode.lower(),  # type: ignore[arg-type]
            docling_num_threads=docling_threads,
            image_resolution_scale=image_resolution_scale,
            image_processing=image_processing,
            page_sections=page_sections,
            use_multi_gpu=use_multi_gpu,
            reference_folder_name=reference_folder_name,
        )
    except (FileNotFoundError, ValueError) as exc:
        raise typer.BadParameter(str(exc)) from exc

    from .exporter import export_collections

    batch_summary = export_collections(base_settings, collection_output_dirs)

    typer.echo("")
    typer.echo(batch_summary.format_summary(use_color=should_use_color(sys.stdout)))


def main() -> None:
    """Entry point for console scripts."""
    app()


if __name__ == "__main__":
    main()
