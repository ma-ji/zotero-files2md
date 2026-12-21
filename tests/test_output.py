from __future__ import annotations

import io
import logging
import warnings
from pathlib import Path

from typer.testing import CliRunner

from zotero_files2md import cli
from zotero_files2md.converter import ConversionResult, convert_attachment_to_markdown
from zotero_files2md.exporter import (
    BatchExportRun,
    BatchExportSummary,
    ExportSummary,
    export_library,
    summarize_results,
)
from zotero_files2md.models import AttachmentMetadata
from zotero_files2md.output import (
    ConsoleFormatter,
    FailedConversion,
    configure_third_party_noise,
    format_duration,
    format_export_header,
    format_failure_target,
    format_progress_line,
    relative_display_path,
    should_use_color,
    summarize_exception,
)
from zotero_files2md.settings import ExportSettings
from zotero_files2md.utils import configure_logging, configure_worker_logging, get_logger


def _make_settings(tmp_path: Path, **overrides) -> ExportSettings:
    params = {
        "api_key": "secret-key",
        "library_id": "12345",
        "library_type": "user",
        "output_dir": tmp_path / "out",
        "use_multi_gpu": False,
        "max_workers": 1,
        "use_state": False,
    }
    params.update(overrides)
    return ExportSettings(**params)


def _make_attachment(
    key: str,
    *,
    citekey: str = "Smith2024",
    title: str = "Full Text",
    filename: str = "paper.pdf",
) -> AttachmentMetadata:
    return AttachmentMetadata(
        attachment_key=key,
        parent_item_key="PARENT1",
        title=title,
        parent_title="Smith Study",
        parent_citation_key=citekey,
        filename=filename,
    )


def test_summarize_exception_distills_docling_pdf_load_chain() -> None:
    class PdfLoadError(Exception):
        pass

    class DocumentLoadError(Exception):
        pass

    class ConversionError(Exception):
        pass

    hash_hex = "58f45b86f5afee4dc12ca8c5f6a750d0fae2b46bd702b43aadedaeb3efac5f84"
    try:
        try:
            try:
                raise PdfLoadError(
                    f"Failed to load document with key key={hash_hex}: "
                    f"parsing of key={hash_hex} from bytesio: "
                    "unable to find trailer dictionary while recovering damaged file"
                )
            except PdfLoadError as root_exc:
                raise DocumentLoadError(
                    f"docling-parse could not load document {hash_hex}: {root_exc}"
                ) from root_exc
        except DocumentLoadError as mid_exc:
            raise ConversionError(
                f"Conversion failed for: VVTGWR5U.pdf with status: failure. Errors: {mid_exc}"
            ) from mid_exc
    except ConversionError as top_exc:
        summary = summarize_exception(top_exc)

    assert summary == (
        "PdfLoadError: unable to find trailer dictionary while recovering damaged file"
    )
    assert hash_hex not in summary


def test_summarize_exception_distills_pydantic_validation_errors() -> None:
    class ValidationError(Exception):
        pass

    table_err = ValidationError(
        "1 validation error for TableData\n"
        "  Value error, Table of 162255x11 cells exceeds the limit of 1000000 cells "
        "[type=value_error, input_value={'num_rows': 162255}, input_type=dict]\n"
        "    For further information visit https://errors.pydantic.dev/2.13/v/value_error"
    )
    try:
        raise RuntimeError("Pipeline SimplePipeline failed") from table_err
    except RuntimeError as wrapper:
        table_summary = summarize_exception(wrapper)

    assert table_summary == (
        "ValidationError: Table of 162255x11 cells exceeds the limit of 1000000 cells"
    )

    field_err = ValidationError(
        "1 validation error for RapidOcrOptions\n"
        "bitmap_area_threshold\n"
        "  Extra inputs are not permitted [type=extra_forbidden, input_value=0.05]\n"
        "    For further information visit https://errors.pydantic.dev/2.13/v/extra_forbidden"
    )
    assert summarize_exception(field_err) == (
        "ValidationError: bitmap_area_threshold: Extra inputs are not permitted"
    )


def test_summarize_exception_truncates_long_messages() -> None:
    exc = ValueError("x" * 300)
    summary = summarize_exception(exc, max_length=60)
    assert len(summary) == 60
    assert summary.endswith("…")


def test_format_duration_and_paths(tmp_path: Path) -> None:
    assert format_duration(0.34) == "0.3s"
    assert format_duration(4.24) == "4.2s"
    assert format_duration(42.2) == "42s"
    assert format_duration(74.0) == "1m 14s"
    assert format_duration(3725.0) == "1h 02m 05s"

    out_dir = tmp_path / "all_lit"
    out_file = out_dir / "Smith2024" / "Full-Text.md"
    assert relative_display_path(out_file, out_dir) == "Smith2024/Full-Text.md"
    assert (
        format_failure_target("VVTGWR5U", "paper.pdf", out_file, out_dir)
        == "Smith2024/paper.pdf [VVTGWR5U]"
    )
    assert (
        format_failure_target("VVTGWR5U", "VVTGWR5U.pdf", out_file, out_dir)
        == "Smith2024/VVTGWR5U.pdf"
    )


def test_format_progress_line_variants(tmp_path: Path) -> None:
    out_dir = tmp_path / "out"
    converted = ConversionResult(
        source=tmp_path / "a.pdf",
        output=out_dir / "Smith2024" / "Full-Text.md",
        status="converted",
        attachment_key="A1",
        elapsed_seconds=4.2,
        retried_on_cpu=True,
    )
    line_ok = format_progress_line(
        3, 12, converted, output_dir=out_dir, use_color=False
    )
    assert line_ok == "[ 3/12] ✓ Smith2024/Full-Text.md (4.2s) [CPU retry]"
    assert "\033[" not in line_ok

    failed = ConversionResult(
        source=tmp_path / "VVTGWR5U.pdf",
        output=out_dir / "Smith2024" / "Full-Text.md",
        status="failed",
        attachment_key="VVTGWR5U",
        item_label="Smith2024/VVTGWR5U.pdf",
        error="PdfLoadError: damaged file",
        elapsed_seconds=0.3,
    )
    line_fail = format_progress_line(
        4, 12, failed, output_dir=out_dir, use_color=False
    )
    assert (
        line_fail
        == "[ 4/12] ✗ Smith2024/VVTGWR5U.pdf — PdfLoadError: damaged file (0.3s)"
    )

    skipped = ConversionResult(
        source=tmp_path / "b.pdf",
        output=out_dir / "Jones2023" / "Paper.md",
        status="skipped",
        error="already exists",
    )
    assert (
        format_progress_line(5, 12, skipped, output_dir=out_dir, use_color=False)
        == "[ 5/12] ↷ Jones2023/Paper.md — skipped (already exists)"
    )


def test_console_formatter_and_color_detection(monkeypatch) -> None:
    buf = io.StringIO()
    monkeypatch.delenv("FORCE_COLOR", raising=False)
    monkeypatch.delenv("CLICOLOR_FORCE", raising=False)
    monkeypatch.delenv("NO_COLOR", raising=False)
    monkeypatch.setenv("TERM", "xterm-256color")
    assert should_use_color(buf) is False

    class FakeTty(io.StringIO):
        def isatty(self) -> bool:
            return True

    tty_buf = FakeTty()
    assert should_use_color(tty_buf) is True

    monkeypatch.setenv("TERM", "dumb")
    assert should_use_color(tty_buf) is False

    monkeypatch.setenv("FORCE_COLOR", "1")
    assert should_use_color(buf) is True

    monkeypatch.setenv("NO_COLOR", "1")
    assert should_use_color(buf) is False
    assert should_use_color(tty_buf) is False

    formatter = ConsoleFormatter(stream=buf)
    info_rec = logging.LogRecord("zotero_files2md", logging.INFO, "", 0, "hello", (), None)
    warn_rec = logging.LogRecord("zotero_files2md", logging.WARNING, "", 0, "careful", (), None)
    err_rec = logging.LogRecord("zotero_files2md", logging.ERROR, "", 0, "boom", (), None)
    prog_err_rec = logging.LogRecord(
        "zotero_files2md", logging.ERROR, "", 0, "[1/2] ✗ bad.pdf — failed", (), None
    )
    dbg_rec = logging.LogRecord("zotero_files2md", logging.DEBUG, "", 0, "trace", (), None)

    assert formatter.format(info_rec) == "hello"
    assert formatter.format(warn_rec) == "[WARN] careful"
    assert formatter.format(err_rec) == "[ERROR] boom"
    assert formatter.format(prog_err_rec) == "[1/2] ✗ bad.pdf — failed"
    assert formatter.format(dbg_rec) == "[DEBUG] trace"


def test_third_party_noise_suppression_toggles_with_debug() -> None:
    try:
        configure_third_party_noise(debug=False)
        assert logging.getLogger("MatchingPostProcessor").level == logging.ERROR
        assert logging.getLogger("docling").level == logging.ERROR

        with warnings.catch_warnings(record=True) as caught_quiet:
            warnings.simplefilter("always")
            configure_third_party_noise(debug=False)
            warnings.warn(
                "Using padding='same' with even kernel lengths and odd dilation may require a zero-padded copy",
                UserWarning,
            )
            warnings.warn(
                "TRITON_DEFAULT_FP_FUSION is unset: defaulting to FP fusion ENABLED",
                UserWarning,
            )
        assert caught_quiet == []

        with warnings.catch_warnings(record=True) as caught_debug:
            warnings.simplefilter("always")
            configure_third_party_noise(debug=True)
            warnings.warn(
                "TRITON_DEFAULT_FP_FUSION is unset: defaulting to FP fusion ENABLED",
                UserWarning,
            )
        assert len(caught_debug) == 1
        assert logging.getLogger("MatchingPostProcessor").level == logging.NOTSET
    finally:
        configure_third_party_noise(debug=False)


def test_configure_worker_logging_sets_level_and_noise() -> None:
    try:
        configure_worker_logging(logging.INFO)
        assert get_logger().level == logging.INFO
        assert logging.getLogger("MatchingPostProcessor").level == logging.ERROR

        configure_worker_logging(logging.DEBUG)
        assert get_logger().level == logging.DEBUG
        assert logging.getLogger("MatchingPostProcessor").level == logging.NOTSET
    finally:
        configure_logging(logging.INFO)


def test_convert_attachment_separates_failed_from_skipped(
    tmp_path: Path, monkeypatch
) -> None:
    settings = _make_settings(tmp_path)
    attachment = _make_attachment("VVTGWR5U", filename="VVTGWR5U.pdf")
    src = tmp_path / "VVTGWR5U.pdf"
    src.write_bytes(b"not a pdf")

    def boom(_file_path, _settings, device=None):
        raise RuntimeError("unable to find trailer dictionary while recovering damaged file")

    monkeypatch.setattr("zotero_files2md.converter._render_markdown", boom)

    configure_logging(logging.INFO)
    result = convert_attachment_to_markdown(attachment, src, settings, emit_logs=False)
    assert result.status == "failed"
    assert result.attachment_key == "VVTGWR5U"
    assert result.item_label == "Smith2024/VVTGWR5U.pdf"
    assert result.error == (
        "RuntimeError: unable to find trailer dictionary while recovering damaged file"
    )

    # Pre-existing output file returns skipped (not failed)
    existing_out = settings.output_dir / "Smith2024" / "Full-Text.md"
    existing_out.parent.mkdir(parents=True, exist_ok=True)
    existing_out.write_text("already converted", encoding="utf-8")
    skipped = convert_attachment_to_markdown(attachment, src, settings, emit_logs=False)
    assert skipped.status == "skipped"


def test_export_summary_and_batch_summary_formatting(tmp_path: Path) -> None:
    results = [
        ConversionResult(
            source=tmp_path / "ok.pdf",
            output=tmp_path / "out" / "PaperA" / "Full-Text.md",
            status="converted",
            attachment_key="OK1",
        ),
        ConversionResult(
            source=tmp_path / "dup.pdf",
            output=tmp_path / "out" / "PaperB" / "Full-Text.md",
            status="skipped",
            attachment_key="SK1",
        ),
        ConversionResult(
            source=tmp_path / "VVTGWR5U.pdf",
            output=tmp_path / "out" / "Smith2024" / "Full-Text.md",
            status="failed",
            attachment_key="VVTGWR5U",
            item_label="Smith2024/VVTGWR5U.pdf",
            error="PdfLoadError: unable to find trailer dictionary",
        ),
    ]
    summary = summarize_results(results, elapsed_seconds=74.0)
    assert summary.processed == 3
    assert summary.converted == 1
    assert summary.skipped == 1
    assert summary.failed == 1
    assert len(summary.failures) == 1
    assert isinstance(summary.failures[0], FailedConversion)

    rendered = str(summary)
    assert "Export Summary (1m 14s)" in rendered
    assert "Converted" in rendered
    assert "Skipped" in rendered
    assert "Failed" in rendered
    assert "Failed attachments (1):" in rendered
    assert "Smith2024/VVTGWR5U.pdf" in rendered
    assert "PdfLoadError: unable to find trailer dictionary" in rendered
    assert "PosixPath(" not in rendered

    batch = BatchExportSummary(
        processed=3,
        converted=1,
        skipped=1,
        dry_run=0,
        output_paths=summary.output_paths,
        runs=(
            BatchExportRun(
                collection_key="ABCD1234",
                output_dir=tmp_path / "out",
                summary=summary,
            ),
        ),
        failed=1,
        failures=summary.failures,
        elapsed_seconds=74.0,
    )
    batch_rendered = str(batch)
    assert "Batch Export Summary (1 collection, 1m 14s)" in batch_rendered
    assert "ABCD1234" in batch_rendered
    assert "Failed attachments (1):" in batch_rendered


def test_export_library_logs_progress_and_concise_errors(
    tmp_path: Path, monkeypatch
) -> None:
    settings = _make_settings(tmp_path)
    att_existing = _make_attachment("EX1", citekey="Existing2020", filename="old.pdf")
    att_ok = _make_attachment("OK1", citekey="Good2024", filename="good.pdf")
    att_bad = _make_attachment("BAD1", citekey="Broken2024", filename="BAD1.pdf")

    # Pre-create existing output so it gets skipped during preflight
    existing_md = settings.output_dir / "Existing2020" / "Full-Text.md"
    existing_md.parent.mkdir(parents=True, exist_ok=True)
    existing_md.write_text("existing", encoding="utf-8")

    class FakeZoteroClient:
        def __init__(self, _settings) -> None:
            pass

        def __enter__(self):
            return self

        def __exit__(self, *_args) -> None:
            return None

        def iter_attachments(self):
            return iter([att_existing, att_ok, att_bad])

    def fake_download(_settings, key: str, dest: Path) -> None:
        dest.write_bytes(f"bytes-{key}".encode("utf-8"))

    def fake_render(file_path: Path, _settings, device=None) -> str:
        if file_path.stem == "BAD1":
            raise ValueError("unable to find trailer dictionary")
        return "# Converted markdown\n"

    monkeypatch.setattr("zotero_files2md.exporter.ZoteroClient", FakeZoteroClient)
    monkeypatch.setattr("zotero_files2md.exporter._download_attachment", fake_download)
    monkeypatch.setattr("zotero_files2md.converter._render_markdown", fake_render)

    stream = io.StringIO()
    pkg_logger = configure_logging(logging.INFO)
    handler = logging.StreamHandler(stream)
    handler.setFormatter(ConsoleFormatter(stream=stream))
    pkg_logger.addHandler(handler)
    try:
        summary = export_library(settings)
    finally:
        pkg_logger.removeHandler(handler)

    output = stream.getvalue()
    assert summary.processed == 3
    assert summary.converted == 1
    assert summary.skipped == 1
    assert summary.failed == 1
    assert len(summary.failures) == 1
    assert summary.failures[0].attachment_key == "BAD1"

    assert "zotero-files2md | user:12345" in output
    assert "Found 3 attachment(s): 2 to convert, 1 already exist." in output
    assert "[1/2]" in output
    assert "[2/2]" in output
    assert "✓ Good2024/Full-Text.md" in output
    assert "✗ Broken2024/BAD1.pdf — ValueError: unable to find trailer dictionary" in output
    assert "Traceback (most recent call last)" not in output


def test_cli_export_renders_formatted_summary_table(tmp_path: Path, monkeypatch) -> None:
    fake_summary = ExportSummary(
        processed=2,
        converted=1,
        skipped=0,
        dry_run=0,
        output_paths=(tmp_path / "PaperA" / "Full-Text.md",),
        failed=1,
        failures=(
            FailedConversion(
                attachment_key="BAD1",
                item_label="Broken2024/BAD1.pdf",
                source=tmp_path / "BAD1.pdf",
                output=tmp_path / "Broken2024" / "Full-Text.md",
                error="PdfLoadError: damaged file",
            ),
        ),
        elapsed_seconds=3.4,
    )
    monkeypatch.setattr("zotero_files2md.exporter.export_library", lambda _s: fake_summary)

    runner = CliRunner()
    result = runner.invoke(
        cli.app,
        [
            "export",
            str(tmp_path),
            "--api-key",
            "key",
            "--library-id",
            "123",
            "--no-use-multi-gpu",
        ],
    )
    assert result.exit_code == 0
    assert "Export Summary (3.4s)" in result.stdout
    assert "Failed attachments (1):" in result.stdout
    assert "Broken2024/BAD1.pdf" in result.stdout


def test_format_export_header_is_compact(tmp_path: Path) -> None:
    settings = _make_settings(tmp_path, force_full_page_ocr=True, collections={"ABC"})
    lines = format_export_header(settings, use_color=False)
    assert len(lines) == 4
    assert "user:12345" in lines[0]
    assert "collections=['ABC']" in lines[1]
    assert "ocr=full-page" in lines[2]
    assert "multi_gpu=False" in lines[3]
