"""Tests for disabling local PaddleOCR in low-memory cloud environments and CORS safety."""

from fastapi.testclient import TestClient

from app.api.app import create_app
from app.recognition.config import RecognitionConfig
from app.recognition.model_manager import ModelManager


def test_disable_local_paddle_skips_loading(monkeypatch):
    ModelManager.reset_instance()
    cfg = RecognitionConfig(backend="ocrspace", enable_local_paddle=False, vision_enabled=False, ocr_space_api_key="")
    mgr = ModelManager.get_instance(cfg)
    called = False

    def _fail_if_called():
        nonlocal called
        called = True

    monkeypatch.setattr(mgr, "_load_paddle_model", _fail_if_called)
    mgr.initialize_models()
    assert not called
    assert mgr.printed_engine_status == "disabled"
    ModelManager.reset_instance()


def test_ocr_cors_does_not_allow_credentials_with_wildcard():
    client = TestClient(create_app())
    resp = client.options(
        "/health",
        headers={"Origin": "https://example.com", "Access-Control-Request-Method": "GET"},
    )
    assert resp.headers.get("access-control-allow-credentials") != "true"
