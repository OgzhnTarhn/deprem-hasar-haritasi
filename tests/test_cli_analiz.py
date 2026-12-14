from pathlib import Path
from unittest.mock import Mock

import pytest

from hasar import cli
from hasar.analysis import runner, transductive_run
from hasar.eval import bootstrap
from hasar.guard import TurkeyAccess, TurkeyLockError


@pytest.mark.parametrize("argv", [["analiz", "--cache", "cache"], ["analiz-y3"]])
def test_lock_precedes_data_access(argv, monkeypatch):
    guard = Mock(side_effect=TurkeyLockError("locked"))
    monkeypatch.setattr(cli, "require_final_access", guard)
    with pytest.raises(TurkeyLockError):
        cli.main(argv)
    guard.assert_called_once_with(Path.cwd())


def test_groups_and_flags(monkeypatch, tmp_path):
    token = TurkeyAccess("varyant-kilidi", "abc")
    monkeypatch.setattr(cli, "require_final_access", lambda _: token)
    monkeypatch.setattr(bootstrap, "turkey_blocks", lambda path: {"tile": ("city", "block")})
    run = Mock()
    monkeypatch.setattr(runner, "run_cache_analyses", run)
    argv = ["analiz", "--cache", "cache", "--instances", "labels", "--gallery-k", "5", "--out", "out"]
    assert cli.main(argv) == 0
    run.assert_called_once_with(
        Path("cache"),
        Path("data/bright"),
        Path("labels"),
        Path("out"),
        final_dir=Path("results/ana"),
        access=token,
        gallery_k=5,
        groups={"tile": "city"},
    )
    mapping = tmp_path / "groups.json"
    mapping.write_text('{"tile":"sensor"}')
    assert cli.main([*argv, "--groups", str(mapping)]) == 0
    assert run.call_args.kwargs["groups"] == {"tile": "sensor"}


def test_y3_flags(monkeypatch):
    token = TurkeyAccess("varyant-kilidi", "abc")
    monkeypatch.setattr(cli, "require_final_access", lambda _: token)
    run = Mock()
    monkeypatch.setattr(transductive_run, "run_transductive_y3", run)
    assert (
        cli.main(
            [
                "analiz-y3",
                "--config",
                "cfg",
                "--data",
                "tiles",
                "--runs",
                "runs",
                "--final-dir",
                "ref",
                "--out",
                "out",
                "--blocks",
                "blocks",
                "--device",
                "cpu",
                "--previous",
                "prev",
            ]
        )
        == 0
    )
    run.assert_called_once_with(
        Path("cfg"),
        Path("tiles"),
        Path("runs"),
        Path("ref"),
        Path("out"),
        Path("blocks"),
        access=token,
        device="cpu",
        previous=Path("prev"),
    )
