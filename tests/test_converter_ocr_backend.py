from __future__ import annotations

import sys
from enum import Enum
from types import ModuleType, SimpleNamespace

import pytest

from zotero_files2md.converter import (
    _apply_full_page_ocr_option,
    _configure_ocr_backend_for_device,
    _pick_gpu_ocr_backend,
    get_pipeline_options,
)


def _install_fake_docling_pipeline_options(monkeypatch, **attrs) -> None:
    docling_mod = ModuleType("docling")
    datamodel_mod = ModuleType("docling.datamodel")
    pipeline_options_mod = ModuleType("docling.datamodel.pipeline_options")
    for name, value in attrs.items():
        setattr(pipeline_options_mod, name, value)
    docling_mod.datamodel = datamodel_mod
    datamodel_mod.pipeline_options = pipeline_options_mod
    monkeypatch.setitem(sys.modules, "docling", docling_mod)
    monkeypatch.setitem(sys.modules, "docling.datamodel", datamodel_mod)
    monkeypatch.setitem(
        sys.modules, "docling.datamodel.pipeline_options", pipeline_options_mod
    )


def test_pick_gpu_ocr_backend_prefers_onnxruntime_cuda(monkeypatch) -> None:
    fake_ort = SimpleNamespace(
        get_available_providers=lambda: ["CUDAExecutionProvider", "CPUExecutionProvider"]
    )
    fake_torch = SimpleNamespace(
        cuda=SimpleNamespace(is_available=lambda: True)
    )
    monkeypatch.setitem(sys.modules, "onnxruntime", fake_ort)
    monkeypatch.setitem(sys.modules, "torch", fake_torch)

    backend = _pick_gpu_ocr_backend()
    assert backend is not None
    name, params = backend
    assert name == "onnxruntime"
    assert params["EngineConfig.onnxruntime.use_cuda"] is True


def test_pick_gpu_ocr_backend_falls_back_to_torch(monkeypatch) -> None:
    fake_ort = SimpleNamespace(
        get_available_providers=lambda: ["CPUExecutionProvider"]
    )
    fake_torch = SimpleNamespace(
        cuda=SimpleNamespace(is_available=lambda: True)
    )
    monkeypatch.setitem(sys.modules, "onnxruntime", fake_ort)
    monkeypatch.setitem(sys.modules, "torch", fake_torch)

    backend = _pick_gpu_ocr_backend()
    assert backend is not None
    name, params = backend
    assert name == "torch"
    assert params["EngineConfig.torch.use_cuda"] is True


def test_pick_gpu_ocr_backend_returns_none_without_gpu(monkeypatch) -> None:
    fake_ort = SimpleNamespace(
        get_available_providers=lambda: ["CPUExecutionProvider"]
    )
    fake_torch = SimpleNamespace(
        cuda=SimpleNamespace(is_available=lambda: False)
    )
    monkeypatch.setitem(sys.modules, "onnxruntime", fake_ort)
    monkeypatch.setitem(sys.modules, "torch", fake_torch)

    assert _pick_gpu_ocr_backend() is None


def test_configure_ocr_backend_modern_docling_without_bitmap_threshold(
    monkeypatch,
) -> None:
    class FakeDevice(str, Enum):
        AUTO = "auto"
        CUDA = "cuda"
        CPU = "cpu"

    class FakeOcrMode(str, Enum):
        DEFAULT = "default"
        FULL_PAGE = "full_page"

    class StrictModernRapidOcrOptions:
        model_fields = {
            "mode": object(),
            "backend": object(),
            "rapidocr_params": object(),
        }

        def __init__(self, **kwargs) -> None:
            extra = set(kwargs) - set(self.model_fields)
            if extra:
                raise ValueError(f"Extra inputs are not permitted: {sorted(extra)}")
            self.kwargs = kwargs
            for key, value in kwargs.items():
                setattr(self, key, value)

    _install_fake_docling_pipeline_options(
        monkeypatch,
        RapidOcrOptions=StrictModernRapidOcrOptions,
    )
    monkeypatch.setattr(
        "zotero_files2md.converter._pick_gpu_ocr_backend",
        lambda: ("torch", {"EngineConfig.torch.use_cuda": True}),
    )

    # Modern OcrAutoOptions has `mode`, no `bitmap_area_threshold`.
    pipeline_options = SimpleNamespace(
        ocr_options=SimpleNamespace(mode=FakeOcrMode.FULL_PAGE)
    )
    _configure_ocr_backend_for_device(pipeline_options, FakeDevice.CUDA, FakeDevice)

    assert isinstance(pipeline_options.ocr_options, StrictModernRapidOcrOptions)
    assert pipeline_options.ocr_options.mode is FakeOcrMode.FULL_PAGE
    assert pipeline_options.ocr_options.backend == "torch"
    assert pipeline_options.ocr_options.rapidocr_params == {
        "EngineConfig.torch.use_cuda": True
    }
    assert "bitmap_area_threshold" not in pipeline_options.ocr_options.kwargs
    assert "force_full_page_ocr" not in pipeline_options.ocr_options.kwargs


def test_configure_ocr_backend_legacy_docling_preserves_bitmap_threshold(
    monkeypatch,
) -> None:
    class FakeDevice(str, Enum):
        AUTO = "auto"
        CUDA = "cuda"
        CPU = "cpu"

    class LegacyRapidOcrOptions:
        model_fields = {
            "force_full_page_ocr": object(),
            "bitmap_area_threshold": object(),
            "backend": object(),
            "rapidocr_params": object(),
        }

        def __init__(self, **kwargs) -> None:
            extra = set(kwargs) - set(self.model_fields)
            if extra:
                raise ValueError(f"Extra inputs are not permitted: {sorted(extra)}")
            self.kwargs = kwargs
            for key, value in kwargs.items():
                setattr(self, key, value)

    _install_fake_docling_pipeline_options(
        monkeypatch,
        RapidOcrOptions=LegacyRapidOcrOptions,
    )
    monkeypatch.setattr(
        "zotero_files2md.converter._pick_gpu_ocr_backend",
        lambda: ("onnxruntime", {"EngineConfig.onnxruntime.use_cuda": True}),
    )

    pipeline_options = SimpleNamespace(
        ocr_options=SimpleNamespace(
            force_full_page_ocr=True,
            bitmap_area_threshold=0.05,
        )
    )
    _configure_ocr_backend_for_device(pipeline_options, FakeDevice.CUDA, FakeDevice)

    assert isinstance(pipeline_options.ocr_options, LegacyRapidOcrOptions)
    assert pipeline_options.ocr_options.force_full_page_ocr is True
    assert pipeline_options.ocr_options.bitmap_area_threshold == 0.05
    assert pipeline_options.ocr_options.backend == "onnxruntime"


def test_configure_ocr_backend_omits_unsupported_bitmap_threshold(
    monkeypatch,
) -> None:
    class FakeDevice(str, Enum):
        AUTO = "auto"
        CUDA = "cuda"
        CPU = "cpu"

    class StrictRapidOcrOptionsWithoutThreshold:
        model_fields = {
            "mode": object(),
            "backend": object(),
            "rapidocr_params": object(),
        }

        def __init__(self, **kwargs) -> None:
            extra = set(kwargs) - set(self.model_fields)
            if extra:
                raise ValueError(f"Extra inputs are not permitted: {sorted(extra)}")
            self.kwargs = kwargs

    _install_fake_docling_pipeline_options(
        monkeypatch,
        RapidOcrOptions=StrictRapidOcrOptionsWithoutThreshold,
    )
    monkeypatch.setattr(
        "zotero_files2md.converter._pick_gpu_ocr_backend",
        lambda: ("torch", {"EngineConfig.torch.use_cuda": True}),
    )

    pipeline_options = SimpleNamespace(
        ocr_options=SimpleNamespace(mode="default", bitmap_area_threshold=0.05)
    )
    _configure_ocr_backend_for_device(pipeline_options, FakeDevice.CUDA, FakeDevice)

    assert isinstance(
        pipeline_options.ocr_options, StrictRapidOcrOptionsWithoutThreshold
    )
    assert "bitmap_area_threshold" not in pipeline_options.ocr_options.kwargs
    assert pipeline_options.ocr_options.kwargs["mode"] == "default"


def test_apply_full_page_ocr_option_modern_and_legacy(monkeypatch) -> None:
    class FakeOcrMode(str, Enum):
        DEFAULT = "default"
        FULL_PAGE = "full_page"

    _install_fake_docling_pipeline_options(monkeypatch, OcrMode=FakeOcrMode)

    modern_opts = SimpleNamespace(mode=FakeOcrMode.DEFAULT)
    _apply_full_page_ocr_option(modern_opts, True)
    assert modern_opts.mode is FakeOcrMode.FULL_PAGE
    _apply_full_page_ocr_option(modern_opts, False)
    assert modern_opts.mode is FakeOcrMode.DEFAULT

    legacy_opts = SimpleNamespace(force_full_page_ocr=False)
    _apply_full_page_ocr_option(legacy_opts, True)
    assert legacy_opts.force_full_page_ocr is True
    _apply_full_page_ocr_option(legacy_opts, False)
    assert legacy_opts.force_full_page_ocr is False


def test_get_pipeline_options_with_installed_docling_on_cuda(monkeypatch) -> None:
    pipeline_options_mod = pytest.importorskip(
        "docling.datamodel.pipeline_options",
        reason="docling is required for real pipeline options integration test",
    )
    AcceleratorDevice = pipeline_options_mod.AcceleratorDevice
    RapidOcrOptions = pipeline_options_mod.RapidOcrOptions
    OcrMode = getattr(pipeline_options_mod, "OcrMode", None)

    monkeypatch.setattr(
        "zotero_files2md.converter._pick_gpu_ocr_backend",
        lambda: (
            "torch",
            {
                "EngineConfig.torch.use_cuda": True,
                "EngineConfig.torch.cuda_ep_cfg.device_id": 0,
            },
        ),
    )

    opts_default = get_pipeline_options(
        force_full_page_ocr=False,
        do_picture_description=False,
        image_resolution_scale=2.0,
        device=AcceleratorDevice.CUDA,
    )
    assert isinstance(opts_default.ocr_options, RapidOcrOptions)
    assert opts_default.ocr_options.backend == "torch"
    if OcrMode is not None:
        assert opts_default.ocr_options.mode == OcrMode.DEFAULT
    else:
        assert opts_default.ocr_options.force_full_page_ocr is False

    opts_full = get_pipeline_options(
        force_full_page_ocr=True,
        do_picture_description=False,
        image_resolution_scale=2.0,
        device=AcceleratorDevice.CUDA,
    )
    assert isinstance(opts_full.ocr_options, RapidOcrOptions)
    assert opts_full.ocr_options.backend == "torch"
    if OcrMode is not None:
        assert opts_full.ocr_options.mode == OcrMode.FULL_PAGE
    else:
        assert opts_full.ocr_options.force_full_page_ocr is True
