"""arXiv ideas for Kaggle setup come from the real arXiv client.

The network is stubbed at the client boundary: `ArxivClient` is swapped for one
whose httpx transport serves the Atom fixtures, so parsing runs for real.
"""

from __future__ import annotations

from collections.abc import Callable
from pathlib import Path

import httpx
import pytest

import researchforge.kaggle.idea_sources as idea_sources
from researchforge.kaggle.competition_reader import CompetitionMetadata
from researchforge.kaggle.idea_sources import IdeaSourceType, fetch_sources
from researchforge.research.arxiv_client import ArxivClient

ARXIV_FIXTURES = Path(__file__).parents[1] / "fixtures" / "arxiv"
META = CompetitionMetadata(slug="titanic", task_type="binary classification", metric_name="AUC")


class _StubProvider:
    """Answers the query prompt with a query and the extraction prompt with ideas."""

    def __init__(self, query: str, ideas_json: str) -> None:
        self._replies = {"librarian": query, "researcher": ideas_json}

    @property
    def name(self) -> str:
        return "stub"

    def generate(self, system: str, user: str, *, max_tokens: int = 8192) -> str:
        return next(reply for key, reply in self._replies.items() if key in system)


def _install_client(
    monkeypatch: pytest.MonkeyPatch, handler: Callable[[httpx.Request], httpx.Response]
) -> list[httpx.Request]:
    seen: list[httpx.Request] = []

    def recording(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        return handler(request)

    def factory() -> ArxivClient:
        return ArxivClient(
            client=httpx.Client(transport=httpx.MockTransport(recording)),
            sleep=lambda _: None,
        )

    monkeypatch.setattr(idea_sources, "ArxivClient", factory)
    return seen


def _feed(name: str) -> Callable[[httpx.Request], httpx.Response]:
    text = (ARXIV_FIXTURES / name).read_text(encoding="utf-8")
    return lambda request: httpx.Response(200, text=text)


def test_ai_query_is_searched_and_ideas_extracted(monkeypatch: pytest.MonkeyPatch) -> None:
    seen = _install_client(monkeypatch, _feed("search_page1.xml"))
    provider = _StubProvider('"gradient boosting tabular"', '["Blend GBDTs", "Calibrate"]')

    sources = idea_sources._fetch_arxiv_ideas(META, provider)

    assert len(seen) == 1
    assert seen[0].url.params["search_query"] == "gradient boosting tabular"
    [source] = sources
    assert source.source_type is IdeaSourceType.ARXIV
    assert source.title == "arXiv: gradient boosting tabular"
    assert source.url == "https://arxiv.org/abs/2401.12345"
    assert source.ideas == ["Blend GBDTs", "Calibrate"]
    assert "Selective Prediction Meets Model Cascades" in source.raw_text


def test_without_ai_the_metadata_query_runs_and_titles_become_ideas(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    seen = _install_client(monkeypatch, _feed("search_page1.xml"))

    [source] = idea_sources._fetch_arxiv_ideas(META, None)

    assert seen[0].url.params["search_query"] == "binary classification AUC machine learning"
    assert "Selective Prediction Meets Model Cascades" in source.ideas


def test_no_results_yields_no_source(monkeypatch: pytest.MonkeyPatch) -> None:
    _install_client(monkeypatch, _feed("search_empty.xml"))
    assert idea_sources._fetch_arxiv_ideas(META, None) == []


@pytest.mark.parametrize(
    "handler",
    [
        lambda request: httpx.Response(503),
        lambda request: httpx.Response(429),
        lambda request: (_ for _ in ()).throw(httpx.ConnectError("offline", request=request)),
    ],
    ids=["server-error", "rate-limited", "offline"],
)
def test_arxiv_failure_yields_no_source(
    monkeypatch: pytest.MonkeyPatch, handler: Callable[[httpx.Request], httpx.Response]
) -> None:
    _install_client(monkeypatch, handler)
    assert idea_sources._fetch_arxiv_ideas(META, None) == []


def test_fetch_sources_includes_and_caches_arxiv_ideas(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    _install_client(monkeypatch, _feed("search_page1.xml"))
    monkeypatch.setattr(idea_sources, "_fetch_kernel_ideas", lambda slug, provider: [])

    collection = fetch_sources(META, tmp_path)

    assert [s.source_type for s in collection.sources] == [IdeaSourceType.ARXIV]
    assert (tmp_path / "idea_sources.json").exists()
