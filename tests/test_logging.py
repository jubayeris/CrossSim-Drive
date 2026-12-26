"""Tests for centralized logging configuration."""

from pathlib import Path

from opendrivelab.core.logging import configure_logging, get_logger


def test_configure_logging_writes_file(tmp_path: Path) -> None:
    log_file = tmp_path / "opendrivelab.log"
    configure_logging(level="DEBUG", log_file=log_file)
    logger = get_logger("test_module")
    logger.info("hello opendrivelab")

    # Flush and close handlers cleanly before reading.
    configure_logging(level="INFO")
    content = log_file.read_text(encoding="utf-8")
    assert "hello opendrivelab" in content
    assert "opendrivelab.test_module" in content
