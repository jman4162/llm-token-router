"""CLI entry point."""

from __future__ import annotations

from pathlib import Path

import pytest

from llm_token_router.cli import main


def test_validate_config_ok(models_config: Path, capsys: pytest.CaptureFixture[str]) -> None:
    rc = main(["validate-config", str(models_config)])
    assert rc == 0
    assert "5 model(s) loaded" in capsys.readouterr().out


def test_no_command_prints_help(capsys: pytest.CaptureFixture[str]) -> None:
    rc = main([])
    assert rc == 0
    assert "tokenrouter" in capsys.readouterr().out


def test_validate_config_rejects_bad_file(tmp_path: Path) -> None:
    bad = tmp_path / "bad.yaml"
    bad.write_text("not_a_models_doc: true\n", encoding="utf-8")
    with pytest.raises(ValueError):
        main(["validate-config", str(bad)])
