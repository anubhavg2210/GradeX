"""Tests for production CORS configuration, preflight behavior, and backend service URL config."""

from fastapi.testclient import TestClient

from app.core.config import Settings, _parse_origins
from app.main import app


def test_parse_origins_strips_whitespace_slashes_and_wildcard():
    parsed = _parse_origins(
        " https://gradex-ebon.vercel.app/ , *, http://localhost:5173 , https://gradex-ebon.vercel.app "
    )
    assert parsed == ["https://gradex-ebon.vercel.app", "http://localhost:5173"]


def test_cors_preflight_allows_vercel_frontend():
    client = TestClient(app)
    resp = client.options(
        "/api/v1/auth/me",
        headers={
            "Origin": "https://gradex-ebon.vercel.app",
            "Access-Control-Request-Method": "GET",
            "Access-Control-Request-Headers": "Authorization, Content-Type",
        },
    )
    assert resp.status_code == 200
    assert resp.headers.get("access-control-allow-origin") == "https://gradex-ebon.vercel.app"
    assert "GET" in resp.headers.get("access-control-allow-methods", "")
    assert "authorization" in resp.headers.get("access-control-allow-headers", "").lower()
    assert resp.headers.get("access-control-allow-credentials") != "true"


def test_cors_preflight_blocks_unknown_origin():
    client = TestClient(app)
    resp = client.options(
        "/api/v1/auth/me",
        headers={
            "Origin": "https://evil.example.com",
            "Access-Control-Request-Method": "GET",
        },
    )
    assert resp.headers.get("access-control-allow-origin") is None


def test_settings_accepts_production_service_urls(monkeypatch):
    monkeypatch.setenv("OCR_SERVICE_URL", "https://gradex-ocr-zdl5.onrender.com")
    monkeypatch.setenv("AI_SERVICE_URL", "https://gradex-ai-engine.onrender.com")
    s = Settings(_env_file=None)
    assert s.OCR_SERVICE_URL == "https://gradex-ocr-zdl5.onrender.com"
    assert s.AI_SERVICE_URL == "https://gradex-ai-engine.onrender.com"
