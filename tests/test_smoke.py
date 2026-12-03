import pytest

from ml_release_gate_agent import main


def test_main_prints_greeting(
    capsys: pytest.CaptureFixture[str],
) -> None:
    main()

    captured = capsys.readouterr()

    assert "ml-release-gate-agent" in captured.out
