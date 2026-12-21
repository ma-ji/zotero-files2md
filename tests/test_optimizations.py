from __future__ import annotations

import logging
import threading
import time
from concurrent.futures import Future
from concurrent.futures.process import BrokenProcessPool
from pathlib import Path
from types import SimpleNamespace

import pytest

from zotero_files2md.converter import (
    ConversionResult,
    _atomic_write_bytes,
    _render_markdown,
    convert_attachment_to_markdown,
)
from zotero_files2md.exporter import (
    _WorkItem,
    _execute_on_gpus,
    _process_attachment,
    _resolve_docling_threads,
    _resolve_visible_gpu_tokens,
    export_collections,
    export_library,
)
from zotero_files2md.models import AttachmentMetadata
from zotero_files2md.settings import DEFAULT_EXCLUDED_EXTENSIONS, ExportSettings
from zotero_files2md.state import ExportStateStore, compute_scope_key
from zotero_files2md.zotero import PARENT_BATCH_SIZE, ZoteroClient, call_with_retry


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


def _make_attachment_dict(
    key: str,
    *,
    parent_key: str | None = None,
    filename: str = "paper.pdf",
    content_type: str = "application/pdf",
    collections: list[str] | None = None,
    title: str = "Full Text",
    md5: str | None = None,
    version: int | None = None,
) -> dict:
    data: dict = {
        "key": key,
        "itemType": "attachment",
        "linkMode": "imported_file",
        "title": title,
        "filename": filename,
        "contentType": content_type,
        "collections": collections or [],
        "tags": [],
    }
    if parent_key is not None:
        data["parentItem"] = parent_key
    if md5 is not None:
        data["md5"] = md5
    if version is not None:
        data["version"] = version
    return {"key": key, "version": version, "data": data}


def _make_parent_dict(
    key: str,
    *,
    citekey: str,
    title: str = "Sample Paper",
    collections: list[str] | None = None,
) -> dict:
    return {
        "key": key,
        "data": {
            "key": key,
            "itemType": "journalArticle",
            "title": title,
            "citationKey": citekey,
            "collections": collections or [],
            "tags": [],
        },
    }


def _make_att(
    key: str,
    *,
    citekey: str = "Smith2024",
    filename: str | None = None,
    title: str = "Full Text",
    md5: str | None = "md5-v1",
    version: int | None = 1,
) -> AttachmentMetadata:
    return AttachmentMetadata(
        attachment_key=key,
        parent_item_key=f"P-{key}",
        title=title,
        parent_title=citekey,
        parent_citation_key=citekey,
        filename=filename or f"{key}.pdf",
        md5=md5,
        version=version,
    )


# --- #1: Batch parent fetching (no N+1 calls) ---------------------------------------


def test_collection_scan_indexes_parents_without_per_item_calls(
    tmp_path: Path, monkeypatch
) -> None:
    parents = [
        _make_parent_dict(f"P{i}", citekey=f"Key{i}", collections=["COL1"])
        for i in range(5)
    ]
    atts = [
        _make_attachment_dict(
            f"A{i}", parent_key=f"P{i}", filename=f"p{i}.pdf", collections=["COL1"]
        )
        for i in range(5)
    ]
    ext_parent = _make_parent_dict("PEXT", citekey="ExtKey", collections=["COL1"])
    ext_att = _make_attachment_dict(
        "AEXT", parent_key="PEXT", filename="ext.pdf", collections=["COL1"]
    )

    class FakeApi:
        def __init__(self, **_kwargs) -> None:
            self.item_calls = 0
            self.collection_calls = 0
            self.batch_item_calls: list[str] = []
            self.request = SimpleNamespace(
                headers={"last-modified-version": "42", "total-results": str(len(parents) + len(atts) + 1)}
            )

        def collection_items(self, _col_key, **kwargs):
            self.collection_calls += 1
            assert "itemType" not in kwargs
            return [*parents, *atts, ext_att]

        def items(self, **kwargs):
            assert "itemKey" in kwargs
            self.batch_item_calls.append(kwargs["itemKey"])
            return [ext_parent]

        def item(self, *_args, **_kwargs):
            self.item_calls += 1
            raise AssertionError("Should not fall back to single-item fetch")

    monkeypatch.setattr("zotero_files2md.zotero.ZoteroAPI", FakeApi)
    settings = _make_settings(tmp_path, collections={"COL1"})
    client = ZoteroClient(settings)
    results = list(client.iter_attachments())

    assert len(results) == 6
    assert client._client.collection_calls == 1
    assert client._client.item_calls == 0
    assert client._client.batch_item_calls == ["PEXT"]
    assert client.last_modified_version == 42
    by_key = {a.attachment_key: a for a in results}
    assert by_key["A0"].parent_citation_key == "Key0"
    assert by_key["AEXT"].parent_citation_key == "ExtKey"


def test_library_scan_batches_parent_lookups_in_chunks_of_50(
    tmp_path: Path, monkeypatch
) -> None:
    total = PARENT_BATCH_SIZE + 5
    parents = {
        f"P{i}": _make_parent_dict(f"P{i}", citekey=f"Cite{i}") for i in range(total)
    }
    atts = [
        _make_attachment_dict(f"A{i}", parent_key=f"P{i}", filename=f"f{i}.pdf")
        for i in range(total)
    ]

    class FakeApi:
        def __init__(self, **_kwargs) -> None:
            self.batch_sizes: list[int] = []
            self.single_item_calls = 0
            self.request = SimpleNamespace(
                headers={"last-modified-version": "99", "total-results": str(total)}
            )

        def items(self, **kwargs):
            if "itemKey" in kwargs:
                keys = kwargs["itemKey"].split(",")
                self.batch_sizes.append(len(keys))
                return [parents[k] for k in keys if k in parents]
            return atts

        def item(self, *_args, **_kwargs):
            self.single_item_calls += 1
            raise AssertionError("Should batch parent fetches")

    monkeypatch.setattr("zotero_files2md.zotero.ZoteroAPI", FakeApi)
    settings = _make_settings(tmp_path)
    client = ZoteroClient(settings)
    results = list(client.iter_attachments())

    assert len(results) == total
    assert client._client.single_item_calls == 0
    assert client._client.batch_sizes == [PARENT_BATCH_SIZE, 5]


# --- #2: Immediate temp file cleanup ------------------------------------------------


def test_process_attachment_deletes_temp_file_on_success_and_failure(
    tmp_path: Path, monkeypatch
) -> None:
    settings = _make_settings(tmp_path)
    temp_dir = tmp_path / "dl"
    temp_dir.mkdir()

    def fake_download(_settings, key: str, dest: Path) -> None:
        dest.write_bytes(f"pdf-{key}".encode("utf-8"))

    monkeypatch.setattr("zotero_files2md.exporter._download_attachment", fake_download)
    monkeypatch.setattr(
        "zotero_files2md.converter._render_markdown",
        lambda fp, _s, device=None: (_ for _ in ()).throw(RuntimeError("bad pdf"))
        if fp.stem == "BAD"
        else "# ok\n",
    )

    ok_res = _process_attachment(_make_att("OK", citekey="OkPaper"), settings, temp_dir)
    assert ok_res.status == "converted"
    assert list(temp_dir.iterdir()) == []

    bad_res = _process_attachment(_make_att("BAD", citekey="BadPaper"), settings, temp_dir)
    assert bad_res.status == "failed"
    assert list(temp_dir.iterdir()) == []


# --- #3 & #10: Picture image gating + configurable enrichments/table mode/threads ---


def test_render_markdown_gates_picture_images_and_passes_enrichments(
    tmp_path: Path, monkeypatch
) -> None:
    captured: list[dict] = []

    class FakeDoc:
        def export_to_markdown(self, **_kwargs) -> str:
            return "# md\n"

    class FakeConverter:
        def __init__(self, **_kwargs) -> None:
            pass

        def convert(self, _path: str):
            return SimpleNamespace(document=FakeDoc(), status="success")

    def fake_get_pipeline_options(**kwargs):
        captured.append(kwargs)
        return SimpleNamespace()

    monkeypatch.setattr(
        "zotero_files2md.converter.get_pipeline_options", fake_get_pipeline_options
    )
    monkeypatch.setattr(
        "docling.document_converter.DocumentConverter", FakeConverter
    )
    monkeypatch.setattr(
        "docling.document_converter.PdfFormatOption",
        lambda pipeline_options: SimpleNamespace(pipeline_options=pipeline_options),
    )
    monkeypatch.setattr(
        "zotero_files2md.converter._reset_converter_cache", lambda: None
    )

    pdf = tmp_path / "doc.pdf"
    pdf.write_bytes(b"%PDF-1.4")

    # placeholder + no picture desc -> generate_picture_images=False
    s_placeholder = _make_settings(
        tmp_path,
        image_processing="placeholder",
        do_picture_description=False,
        do_formula_enrichment=False,
        do_code_enrichment=False,
        table_mode="fast",
        docling_num_threads=2,
        page_sections=False,
    )
    _render_markdown(pdf, s_placeholder)
    assert captured[-1]["generate_picture_images"] is False
    assert captured[-1]["do_formula_enrichment"] is False
    assert captured[-1]["do_code_enrichment"] is False
    assert captured[-1]["table_mode"] == "fast"
    assert captured[-1]["num_threads"] == 2

    # embed -> generate_picture_images=True
    s_embed = _make_settings(
        tmp_path, image_processing="embed", do_picture_description=False, page_sections=False
    )
    _render_markdown(pdf, s_embed)
    assert captured[-1]["generate_picture_images"] is True

    # drop + picture description -> generate_picture_images=True
    s_desc = _make_settings(
        tmp_path, image_processing="drop", do_picture_description=True, page_sections=False
    )
    _render_markdown(pdf, s_desc)
    assert captured[-1]["generate_picture_images"] is True


def test_resolve_docling_threads_scales_with_workers(tmp_path: Path, monkeypatch) -> None:
    monkeypatch.setattr("zotero_files2md.exporter.os.cpu_count", lambda: 16)
    auto_settings = _make_settings(tmp_path, docling_num_threads=None)
    assert _resolve_docling_threads(auto_settings, 1) == 4
    assert _resolve_docling_threads(auto_settings, 8) == 2
    assert _resolve_docling_threads(auto_settings, 32) == 1

    explicit = _make_settings(tmp_path, docling_num_threads=6)
    assert _resolve_docling_threads(explicit, 8) == 6


# --- #4: Pre-download attachment filtering ------------------------------------------


def test_attachment_filters_exclude_archives_before_parent_fetch(
    tmp_path: Path, monkeypatch
) -> None:
    assert ".zip" in DEFAULT_EXCLUDED_EXTENSIONS
    assert ".dta" in DEFAULT_EXCLUDED_EXTENSIONS

    atts = [
        _make_attachment_dict("PDF1", parent_key="P1", filename="paper.pdf"),
        _make_attachment_dict(
            "ZIP1", parent_key="PZIP", filename="data.zip", content_type="application/zip"
        ),
        _make_attachment_dict(
            "DTA1", parent_key="PDTA", filename="survey.dta", content_type="application/octet-stream"
        ),
        _make_attachment_dict(
            "DOC1", parent_key="PDOC", filename="notes.docx", content_type="application/vnd.openxmlformats-officedocument.wordprocessingml.document"
        ),
    ]

    class FakeApi:
        def __init__(self, **_kwargs) -> None:
            self.fetched_parent_keys: list[str] = []
            self.request = SimpleNamespace(headers={"total-results": str(len(atts))})

        def items(self, **kwargs):
            if "itemKey" in kwargs:
                keys = kwargs["itemKey"].split(",")
                self.fetched_parent_keys.extend(keys)
                return [_make_parent_dict(k, citekey=f"C-{k}") for k in keys]
            return atts

    monkeypatch.setattr("zotero_files2md.zotero.ZoteroAPI", FakeApi)

    # Default excludes drop .zip and .dta BEFORE fetching their parents
    c_default = ZoteroClient(_make_settings(tmp_path))
    keys_default = [a.attachment_key for a in c_default.iter_attachments()]
    assert keys_default == ["PDF1", "DOC1"]
    assert c_default.filtered_out_count == 2
    assert c_default._client.fetched_parent_keys == ["P1", "PDOC"]

    # Clearing default excludes keeps all 4
    c_all = ZoteroClient(_make_settings(tmp_path, excluded_extensions=set()))
    assert [a.attachment_key for a in c_all.iter_attachments()] == [
        "PDF1", "ZIP1", "DTA1", "DOC1"
    ]

    # Extension allowlist keeps only .pdf
    c_pdf = ZoteroClient(_make_settings(tmp_path, allowed_extensions={"pdf"}))
    assert [a.attachment_key for a in c_pdf.iter_attachments()] == ["PDF1"]

    # Content-type allowlist keeps only PDF MIME
    c_mime = ZoteroClient(_make_settings(tmp_path, content_types={"application/pdf"}))
    assert [a.attachment_key for a in c_mime.iter_attachments()] == ["PDF1"]


# --- #5: --limit applies to new items (stops early) ---------------------------------


def test_limit_applies_to_items_to_convert_and_stops_early(
    tmp_path: Path, monkeypatch
) -> None:
    settings = _make_settings(tmp_path, limit=2)
    existing = [_make_att(f"EX{i}", citekey=f"Old{i}") for i in range(3)]
    fresh = [_make_att(f"NEW{i}", citekey=f"New{i}") for i in range(4)]

    for att in existing:
        out = settings.output_dir / att.parent_citation_key / "Full-Text.md"
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text("existing", encoding="utf-8")

    yielded_keys: list[str] = []

    class FakeClient:
        def __init__(self, _settings, parent_cache=None) -> None:
            self.last_modified_version = 10
            self.filtered_out_count = 0

        def __enter__(self):
            return self

        def __exit__(self, *_args):
            return None

        def iter_attachments(self, **_kwargs):
            for att in [*existing, *fresh]:
                yielded_keys.append(att.attachment_key)
                yield att

    monkeypatch.setattr("zotero_files2md.exporter.ZoteroClient", FakeClient)
    monkeypatch.setattr(
        "zotero_files2md.exporter._download_attachment",
        lambda _s, k, dest: dest.write_bytes(k.encode()),
    )
    monkeypatch.setattr(
        "zotero_files2md.converter._render_markdown", lambda *_a, **_k: "# md\n"
    )

    summary = export_library(settings)
    assert summary.converted == 2
    assert summary.skipped == 3
    assert summary.failed == 0
    # Generator stopped right after NEW1 without pulling NEW2 or NEW3.
    assert yielded_keys == ["EX0", "EX1", "EX2", "NEW0", "NEW1"]


# --- #6: Atomic .md writes ----------------------------------------------------------


def test_atomic_write_leaves_no_partial_file_on_failure(
    tmp_path: Path, monkeypatch
) -> None:
    target = tmp_path / "Paper.md"
    target.write_bytes(b"original")

    def fail_replace(_src, _dst):
        raise OSError("disk full")

    monkeypatch.setattr("zotero_files2md.converter.os.replace", fail_replace)
    with pytest.raises(OSError, match="disk full"):
        _atomic_write_bytes(target, b"partial-new-content")

    assert target.read_bytes() == b"original"
    assert list(tmp_path.glob("*.tmp")) == []

    monkeypatch.undo()
    _atomic_write_bytes(target, b"updated-content")
    assert target.read_bytes() == b"updated-content"


# --- #7: Incremental cloud sync (since) + state manifest ----------------------------


def test_incremental_sync_since_missing_local_and_remote_replacement(
    tmp_path: Path, monkeypatch
) -> None:
    state_file = tmp_path / "state" / "manifest.json"
    settings = _make_settings(tmp_path, use_state=True, state_file=state_file)

    att1_v1 = _make_att("K1", citekey="One", md5="aaa", version=10)
    att2_v1 = _make_att("K2", citekey="Two", md5="bbb", version=11)
    att1_v2 = _make_att("K1", citekey="One", md5="aaa-vor", version=25)

    run_state = {
        "since_calls": [],
        "by_key_calls": [],
        "downloads": [],
        "all_items": [att1_v1, att2_v1],
        "delta_items": [],
        "version": 11,
    }

    class FakeClient:
        def __init__(self, _settings, parent_cache=None) -> None:
            self.last_modified_version = run_state["version"]
            self.filtered_out_count = 0

        def __enter__(self):
            return self

        def __exit__(self, *_args):
            return None

        def iter_attachments(self, *, since=None, apply_limit=True, **_kwargs):
            run_state["since_calls"].append(since)
            if since is not None:
                return iter(run_state["delta_items"])
            return iter(run_state["all_items"])

        def fetch_attachments_by_keys(self, keys):
            run_state["by_key_calls"].append(list(keys))
            lookup = {a.attachment_key: a for a in run_state["all_items"]}
            return [lookup[k] for k in keys if k in lookup]

    def fake_download(_s, key: str, dest: Path) -> None:
        run_state["downloads"].append(key)
        dest.write_bytes(f"pdf-{key}".encode())

    monkeypatch.setattr("zotero_files2md.exporter.ZoteroClient", FakeClient)
    monkeypatch.setattr("zotero_files2md.exporter._download_attachment", fake_download)
    monkeypatch.setattr(
        "zotero_files2md.converter._render_markdown",
        lambda fp, _s, device=None: f"# {fp.stem} v{run_state['version']}\n",
    )

    # Run 1: full scan, converts both, persists manifest at v11
    s1 = export_library(settings)
    assert s1.converted == 2
    assert run_state["since_calls"] == [None]
    assert run_state["downloads"] == ["K1", "K2"]
    assert state_file.is_file()

    # Run 2: unchanged cloud -> passes since=11, 0 downloads
    run_state["downloads"].clear()
    run_state["delta_items"] = []
    s2 = export_library(settings)
    assert s2.converted == 0
    assert s2.skipped == 2
    assert run_state["since_calls"][-1] == 11
    assert run_state["downloads"] == []

    # Run 3: local K2 deleted (simulates targeted VoR refresh) -> refetches ONLY K2
    (settings.output_dir / "Two" / "Full-Text.md").unlink()
    run_state["downloads"].clear()
    s3 = export_library(settings)
    assert s3.converted == 1
    assert s3.skipped == 1
    assert run_state["by_key_calls"] == [["K2"]]
    assert run_state["downloads"] == ["K2"]

    # Run 4: remote K1 replaced with VoR (new md5/version) -> auto-overwrites even with overwrite=False
    run_state["downloads"].clear()
    run_state["version"] = 25
    run_state["delta_items"] = [att1_v2]
    s4 = export_library(settings)
    assert s4.converted == 1
    assert s4.skipped == 1
    assert run_state["downloads"] == ["K1"]
    assert "v25" in (settings.output_dir / "One" / "Full-Text.md").read_text(encoding="utf-8")

    # Corrupted state manifest falls back gracefully
    state_file.write_text("{corrupt json", encoding="utf-8")
    loaded = ExportStateStore.load(state_file)
    assert loaded.get_scope(compute_scope_key(settings)).last_version is None


# --- #8 & #11: Dynamic GPU scheduling + BrokenProcessPool recovery ------------------


def test_dynamic_gpu_scheduling_and_broken_pool_recovery(
    tmp_path: Path, monkeypatch
) -> None:
    settings = _make_settings(
        tmp_path, use_multi_gpu=True, workers_per_gpu=1, max_workers=2
    )
    items = [
        _WorkItem(
            plan_index=0,
            work_index=i,
            attachment=_make_att(f"K{i}", citekey=f"Paper{i}"),
            settings=settings,
            output_path=settings.output_dir / f"Paper{i}" / "Full-Text.md",
            item_label=f"Paper{i}/K{i}.pdf",
        )
        for i in range(10)
    ]

    pool_submissions: dict[str, int] = {"2": 0, "3": 0}
    respawn_calls: list[str] = []
    crash_state: dict[str, str | None] = {"gpu": None}
    lock = threading.Lock()

    class FakePool:
        def __init__(self, gpu_token: str) -> None:
            self.gpu_token = gpu_token

        def submit(self, _fn, attachment, file_path, _settings, force_overwrite=False):
            fut: Future = Future()
            with lock:
                pool_submissions[self.gpu_token] += 1
                should_crash = (
                    attachment.attachment_key == "K1"
                    and crash_state["gpu"] is None
                )
                if should_crash:
                    crash_state["gpu"] = self.gpu_token

            def finish() -> None:
                # GPU 2 is slow; GPU 3 is fast -> GPU 3 should pick up more work dynamically.
                time.sleep(0.08 if self.gpu_token == "2" else 0.005)
                if should_crash:
                    fut.set_exception(BrokenProcessPool("worker killed"))
                else:
                    fut.set_result(
                        ConversionResult(
                            source=file_path,
                            output=settings.output_dir / attachment.parent_citation_key / "Full-Text.md",
                            status="converted",
                            attachment_key=attachment.attachment_key,
                        )
                    )

            threading.Thread(target=finish, daemon=True).start()
            return fut

        def shutdown(self, wait=True, cancel_futures=False) -> None:
            return None

    created: dict[str, int] = {"2": 0, "3": 0}

    def fake_make_gpu_pool(gpu_token: str, _max_workers: int, _log_level: int):
        created[gpu_token] += 1
        if created[gpu_token] > 1:
            respawn_calls.append(gpu_token)
        return FakePool(gpu_token)

    def fake_dl(item: _WorkItem, plan_tmp: Path):
        p = plan_tmp / f"{item.attachment.attachment_key}.pdf"
        p.write_bytes(b"pdf")
        return p, None

    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "2,3")
    monkeypatch.setattr("zotero_files2md.exporter._make_gpu_pool", fake_make_gpu_pool)
    monkeypatch.setattr("zotero_files2md.exporter._download_attachment_to_temp", fake_dl)

    results = _execute_on_gpus(
        items,
        base_settings=settings,
        gpu_count=2,
        temp_dir=tmp_path / "tmp",
        log_level=logging.INFO,
        use_color=False,
    )

    assert len(results) == 10
    by_key = {r.attachment_key: r for r in results}
    assert by_key["K1"].status == "failed"
    assert "terminated abruptly" in (by_key["K1"].error or "")
    for idx in range(10):
        if idx != 1:
            assert by_key[f"K{idx}"].status == "converted"
    assert crash_state["gpu"] in ("2", "3")
    assert respawn_calls == [crash_state["gpu"]]
    assert pool_submissions["3"] > pool_submissions["2"]


# --- #9: Shared worker pool & parent cache in export_collections --------------------


def test_export_collections_shares_pool_and_parent_cache(
    tmp_path: Path, monkeypatch
) -> None:
    seen_caches: list[dict] = []
    execute_calls = 0

    class FakeClient:
        def __init__(self, settings, parent_cache=None) -> None:
            self.settings = settings
            if parent_cache is not None:
                seen_caches.append(parent_cache)
            self.last_modified_version = 5
            self.filtered_out_count = 0

        def __enter__(self):
            return self

        def __exit__(self, *_args):
            return None

        def iter_attachments(self, **_kwargs):
            col = next(iter(self.settings.collections))
            return iter([_make_att(f"A-{col}", citekey=f"Paper-{col}")])

    def fake_execute(work_items, **_kwargs):
        nonlocal execute_calls
        execute_calls += 1
        return [
            ConversionResult(
                source=Path(f"{it.attachment.attachment_key}.pdf"),
                output=it.output_path,
                status="converted",
                attachment_key=it.attachment.attachment_key,
            )
            for it in work_items
        ]

    monkeypatch.setattr("zotero_files2md.exporter.ZoteroClient", FakeClient)
    monkeypatch.setattr("zotero_files2md.exporter._execute_work_items", fake_execute)

    base = _make_settings(tmp_path)
    batch = export_collections(
        base,
        {
            "COL1": tmp_path / "out1",
            "COL2": tmp_path / "out2",
        },
    )

    assert batch.converted == 2
    assert len(batch.runs) == 2
    assert execute_calls == 1
    assert len(seen_caches) == 2
    assert seen_caches[0] is seen_caches[1]


# --- #12: CUDA_VISIBLE_DEVICES mask preservation ------------------------------------


def test_resolve_visible_gpu_tokens_preserves_mask(monkeypatch) -> None:
    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "2,3")
    assert _resolve_visible_gpu_tokens(2) == ["2", "3"]
    assert _resolve_visible_gpu_tokens(1) == ["2"]

    monkeypatch.setenv("CUDA_VISIBLE_DEVICES", "GPU-aaa, GPU-bbb")
    assert _resolve_visible_gpu_tokens(2) == ["GPU-aaa", "GPU-bbb"]

    monkeypatch.delenv("CUDA_VISIBLE_DEVICES", raising=False)
    assert _resolve_visible_gpu_tokens(2) == ["0", "1"]


# --- #13: Transient Zotero API retries ----------------------------------------------


def test_call_with_retry_retries_transient_only() -> None:
    from pyzotero import errors as pz_errors

    sleeps: list[float] = []
    attempts = {"count": 0}

    def flaky():
        attempts["count"] += 1
        if attempts["count"] < 3:
            raise pz_errors.TooManyRequestsError("429")
        return "ok"

    assert call_with_retry(flaky, retries=3, base_delay=0.1, sleep_fn=sleeps.append) == "ok"
    assert attempts["count"] == 3
    assert sleeps == [0.1, 0.2]

    non_retry_attempts = {"count": 0}

    def missing():
        non_retry_attempts["count"] += 1
        raise pz_errors.ResourceNotFoundError("404")

    with pytest.raises(pz_errors.ResourceNotFoundError):
        call_with_retry(missing, retries=3, base_delay=0.1, sleep_fn=sleeps.append)
    assert non_retry_attempts["count"] == 1
