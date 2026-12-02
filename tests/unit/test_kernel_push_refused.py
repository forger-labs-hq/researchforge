"""A push Kaggle refuses fails the round at once, with Kaggle's reason.

The kaggle CLI (2.2.4) exits 0 when Kaggle refuses a push and only prints
"Kernel push error: <reason>". ResearchForge checked the exit code alone, so a refused
push looked like a success: the round polled for its whole budget, then the monitor
found no such notebook and recorded a 404. By 2 Dec 2026 that was 155 rounds across
Enveda, Name That LLM, Gemma and one more project: every push whose reply named no
version, and none of the 229 whose reply did.

These tests run the real push code against a stand-in `kaggle` on PATH that prints
exactly what the CLI prints (kaggle/api/kaggle_api_extended.py, kernels_push_cli).
"""

from __future__ import annotations

import json
import os
import stat
from pathlib import Path
from types import SimpleNamespace

import pytest

from researchforge.kaggle import api


def _fake_kaggle(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, stdout: str) -> None:
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    exe = bin_dir / "kaggle"
    exe.write_text(f"#!/bin/sh\ncat <<'EOF'\n{stdout}\nEOF\nexit 0\n")
    exe.chmod(exe.stat().st_mode | stat.S_IEXEC)
    monkeypatch.setenv("PATH", f"{bin_dir}{os.pathsep}{os.environ['PATH']}")


def _kernel_dir(tmp_path: Path) -> Path:
    k = tmp_path / "k"
    k.mkdir()
    (k / "kernel-metadata.json").write_text(json.dumps({"id": "me/rf-round-1"}))
    return k


def test_a_refused_push_raises_with_kaggles_reason(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _fake_kaggle(tmp_path, monkeypatch, "Kernel push error: the reason Kaggle gave")
    with pytest.raises(api.KaggleAPIError) as caught:
        api.push_kernel_versioned(_kernel_dir(tmp_path))
    assert "Kaggle refused the push of me/rf-round-1" in str(caught.value)
    assert "the reason Kaggle gave" in str(caught.value)


def test_a_push_with_no_reply_at_all_is_refused_too(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _fake_kaggle(tmp_path, monkeypatch, "Kernel push error: see previous output")
    with pytest.raises(api.KaggleAPIError, match="see previous output"):
        api.push_kernel_versioned(_kernel_dir(tmp_path))


def test_an_accepted_push_still_returns_its_version(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    _fake_kaggle(
        tmp_path,
        monkeypatch,
        "Kernel version 3 successfully pushed.  Please check progress at "
        "https://www.kaggle.com/code/me/rf-round-1",
    )
    assert api.push_kernel_versioned(_kernel_dir(tmp_path)) == ("me/rf-round-1", 3)


def test_a_round_whose_push_is_refused_ends_at_once(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from researchforge.kaggle.benchmark_runner import BenchmarkRunner
    from researchforge.kaggle.gpu_detector import GPUBackend

    _fake_kaggle(tmp_path, monkeypatch, "Kernel push error: the reason Kaggle gave")
    monkeypatch.setattr(api, "get_kaggle_username", lambda: "me")

    def no_poll(*args: object, **kwargs: object) -> str:
        raise AssertionError("polled a notebook that was never created")

    monkeypatch.setattr(api, "poll_kernel_until_complete", no_poll)
    setup = SimpleNamespace(
        selected_gpu=GPUBackend.KAGGLE_GPU,
        artifacts_dir=tmp_path,
        competition_slug="name-that-llm",
        baseline_result=None,
    )
    result = BenchmarkRunner(setup)._run_kaggle_gpu("print('round')", 1800)  # type: ignore[arg-type]
    assert not result.passed
    assert (result.error_message or "").startswith("Push failed: Kaggle refused the push")
    assert "the reason Kaggle gave" in (result.error_message or "")
    assert not (result.outputs or {}).get("pending")  # nothing for the monitor to wait on
