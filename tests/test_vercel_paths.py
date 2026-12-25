"""Vercel writable-FS redirects must not change local uvicorn defaults."""

from __future__ import annotations

from pathlib import Path

from web.app import CASES_DIR, ROOT, create_app, default_upload_dir, find_cases_dir, resolve_data_dir


def test_default_upload_dir_local(monkeypatch):
    monkeypatch.delenv("VERCEL", raising=False)
    monkeypatch.delenv("EPIDEBUG_UPLOAD_DIR", raising=False)
    assert default_upload_dir() == ROOT / "uploads"


def test_default_upload_dir_vercel_tmp(monkeypatch):
    monkeypatch.setenv("VERCEL", "1")
    monkeypatch.delenv("EPIDEBUG_UPLOAD_DIR", raising=False)
    assert default_upload_dir() == Path("/tmp/epidebug-uploads")


def test_default_upload_dir_explicit_override(monkeypatch, tmp_path):
    monkeypatch.setenv("VERCEL", "1")
    monkeypatch.setenv("EPIDEBUG_UPLOAD_DIR", str(tmp_path / "custom"))
    assert default_upload_dir() == tmp_path / "custom"


def test_find_cases_dir_loads_the_benchmark():
    from epidebug.schema import TestCase

    found = find_cases_dir()
    assert found.is_dir()
    assert len(TestCase.load_all(found)) >= 70
    assert CASES_DIR == found
    assert resolve_data_dir("test_cases").is_dir()
    assert resolve_data_dir("mock_data").is_dir()


def test_vercel_config_bundles_the_case_catalog():
    text = (ROOT / "vercel.json").read_text(encoding="utf-8")
    assert "test_cases/**" in text
    assert "mock_data/**" in text
    assert "web/static/**" in text


def test_create_app_honors_vercel_tmp(monkeypatch):
    monkeypatch.setenv("VERCEL", "1")
    monkeypatch.delenv("EPIDEBUG_UPLOAD_DIR", raising=False)
    app = create_app(prefer_llm=False, cases=[])
    assert app.state.upload_dir == Path("/tmp/epidebug-uploads")
    assert (Path("/tmp/epidebug-uploads") / "sessions").is_dir()
