"""Tests for dynamic hardware and software diagnostics."""

from opendrivelab.core.diagnostics import collect_diagnostics


def test_collect_diagnostics_returns_valid_snapshot() -> None:
    diag = collect_diagnostics()
    assert diag.os_name
    assert diag.python_version
    assert diag.cpu_count >= 1
    assert diag.disk_free_gb >= 0.0
    assert diag.recommended_device in {"cpu", "cuda"}
    if not diag.cuda_available:
        assert diag.recommended_device == "cpu"
