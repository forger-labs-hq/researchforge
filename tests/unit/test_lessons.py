"""The lessons ledger (roadmap 5.1) and matching lessons to a project (5.2).

The acceptance ran on the hand-written seed (docs_plans/lessons-seed.md, 9 lessons) in
a scratch RESEARCHFORGE_HOME, see the PR. Here a small seed in the same format.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from typer.testing import CliRunner

from researchforge.cli import app
from researchforge.lessons import facts, ledger, match

SEED = """# seed

## Schema

```yaml
id: L-NNN
claim: one sentence, written as advice
```

### L-001: Split by the group key, or the local score is a leak

```yaml
id: L-001
claim: When one entity has several rows, hold out whole groups.
kind: validation
delivery: prompt
code_status: null
status: proposed
confidence: 1
tags:
  platform: [kaggle, repo]
  task_type: [retrieval, ranking, any_supervised]
  metric: [any]
  data_shape: [grouped_rows]
  compute: [any]
evidence:
  - project: a-retrieval-comp
    rounds: R62-R87
    numbers: local 0.92 -> 0.936, public 0.20
    date: 2026-12-10
    source: briefing
credit: null
applied: []
```

### L-003: Count a gain only beyond the measured noise

```yaml
id: L-003
claim: Measure the noise and count a gain only beyond it.
kind: validation
delivery: prompt
code_status: null
status: confirmed
confidence: 2
tags: {platform: [kaggle, repo], task_type: [any], metric: [any], data_shape: [any], compute: [any]}
evidence: [{project: arc, numbers: sd 4.27, date: 2026-12-12}]
credit: null
applied: []
```

### L-005: Re-running the best public notebook gives the best LB early

```yaml
id: L-005
claim: Re-running the best public notebook gives the best LB early.
kind: idea_failed
delivery: prompt
code_status: null
status: confirmed
confidence: 2
tags: {platform: [kaggle], task_type: [any], metric: [any], data_shape: [any], compute: [any]}
evidence: []
credit: null
applied: []
```

### L-006: A sleeping launcher drops the remote run

```yaml
id: L-006
claim: Keep the launching machine awake while a remote run goes.
kind: infra
delivery: code
code_status: shipped 0.4.16
status: confirmed
confidence: 1
tags:
  platform: [kaggle, repo]
  task_type: [any]
  metric: [any]
  data_shape: [any]
  compute: [colab, remote_ssh]
evidence: []
credit: null
applied: []
```

### L-007: Say loudly when a rerun resumes

```yaml
id: L-007
claim: A rerun must start fresh or say that it resumes.
kind: infra
delivery: code
code_status: shipped 0.4.15
status: proposed
confidence: 1
tags: {platform: [kaggle, repo], task_type: [any], metric: [any], data_shape: [any], compute: [any]}
evidence: []
credit: null
applied: []
```
"""


@pytest.fixture
def seed(tmp_path: Path) -> Path:
    path = tmp_path / "lessons-seed.md"
    path.write_text(SEED, encoding="utf-8")
    return path


def test_import_lists_every_lesson_with_its_evidence(seed: Path) -> None:
    assert ledger.import_file(seed) == {"added": 5, "updated": 0, "unchanged": 0}
    assert [x["id"] for x in ledger.all_lessons()] == ["L-001", "L-003", "L-005", "L-006", "L-007"]
    first = ledger.get("L-001")
    assert first is not None and first["title"].startswith("Split by the group key")
    assert first["evidence"][0]["numbers"] == "local 0.92 -> 0.936, public 0.20"
    assert ledger.import_file(seed)["unchanged"] == 5  # importing again changes nothing
    out = CliRunner().invoke(app, ["lessons", "list"])
    assert out.exit_code == 0, out.output
    assert "L-001 [proposed, confidence 1, validation]" in out.output
    assert "evidence: a-retrieval-comp · R62-R87" in out.output


def test_edits_in_lessons_md_win_on_the_next_sync(seed: Path) -> None:
    ledger.import_file(seed)
    md = ledger.md_file()
    text = md.read_text(encoding="utf-8")
    text = text.replace(
        "claim: Measure the noise and count a gain only beyond it.",
        "claim: Measure the noise first; count a gain only beyond two sd of it.",
    )
    head, _, tail = text.partition("id: L-005")
    md.write_text(head + "id: L-005" + tail.replace("status: confirmed", "status: retired", 1))
    assert ledger.sync()["updated"] == 2
    assert ledger.get("L-003")["claim"].startswith("Measure the noise first")  # type: ignore[index]
    assert ledger.get("L-005")["status"] == "retired"  # type: ignore[index]
    assert ledger.sync() == {"added": 0, "updated": 0, "unchanged": 0}  # nothing new
    # A broken edit is refused with the reason, and the ledger keeps what it had.
    md.write_text(md.read_text().replace("kind: validation", "kind: hunch", 1))
    with pytest.raises(ledger.LessonError, match="kind 'hunch'"):
        ledger.sync()
    assert ledger.get("L-001")["kind"] == "validation"  # type: ignore[index]


def _project(tmp_path: Path, name: str, **files: object) -> Path:
    art = tmp_path / name / f".overnight_{name}"
    art.mkdir(parents=True)
    for file, data in files.items():
        (art / f"{file}.json").write_text(json.dumps(data), encoding="utf-8")
    return art


def test_a_grouped_project_gets_split_by_group_and_a_text_one_doesnt(
    seed: Path, tmp_path: Path
) -> None:
    ledger.import_file(seed)
    lessons = ledger.all_lessons()
    grouped = _project(
        tmp_path,
        "enveda",
        facts={"task_type": "classification", "metric": "score"},
        overnight_setup={"selected_gpu": "kaggle_gpu"},
        round_outputs={  # what the in-kernel leak scan (1.2b) records
            "1": {"leak_scan": {"groups": [{"column": "inchikey14", "held_out_groups": 9}]}}
        },
    )
    text = _project(tmp_path, "spooky", facts={"task_type": "classification"})
    f = facts.kaggle_facts(grouped)
    assert f == {
        "platform": ["kaggle"],
        "task_type": ["classification", "any_supervised"],
        "metric": ["score"],
        "data_shape": ["grouped_rows"],
        "compute": ["kaggle_gpu"],
    }
    assert "L-001" in [x["id"] for x in match.for_prompt(lessons, f)]
    assert "L-001" not in [x["id"] for x in match.matching(lessons, facts.kaggle_facts(text))]
    # Confirmed first; infra lessons match but never reach a prompt.
    assert [x["id"] for x in match.for_prompt(lessons, f)] == ["L-003", "L-005", "L-001"]
    assert "L-007" in [x["id"] for x in match.matching(lessons, f)]


def test_a_repo_gets_the_infra_lessons_and_no_kaggle_only_ones(seed: Path) -> None:
    ledger.import_file(seed)

    class _Exec:
        full_command = "python bench.py"
        screening_command = setup_command = None

    class _Spec:
        execution = _Exec()

    found = [x["id"] for x in match.matching(ledger.all_lessons(), facts.repo_facts(_Spec()))]
    assert "L-006" in found and "L-007" in found and "L-005" not in found
    assert "L-001" not in found  # no group column known


def test_the_proposer_sees_them_and_the_round_records_it(seed: Path, tmp_path: Path) -> None:
    from types import SimpleNamespace

    from researchforge.kaggle.patch_proposer import PatchProposer

    ledger.import_file(seed)
    art = _project(tmp_path, "comp", facts={"task_type": "regression"})
    proposer = PatchProposer.__new__(PatchProposer)
    proposer.setup = SimpleNamespace(artifacts_dir=art, competition_slug="comp")  # type: ignore[assignment]
    section = proposer._lessons_section(3)
    assert "[L-003] (confirmed across projects)" in section and "from L-001" in section
    assert "[L-001]" not in section and "[L-006]" not in section
    assert ledger.shown("comp") == [(3, "L-003"), (3, "L-005")]


def test_only_rounds_that_acted_on_a_lesson_move_its_confidence(
    seed: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """5.5–5.6: "from L-001" labels a round; the reviewer's verdict is its outcome."""
    import sqlite3

    from researchforge.kaggle import reviewer
    from researchforge.lessons import outcomes

    ledger.import_file(seed)
    art = _project(tmp_path, "comp")
    conn = sqlite3.connect(art / "experiment_log.db")
    conn.execute(
        "create table experiments (round_num integer, patch_description text, full_metric real)"
    )
    conn.executemany(
        "insert into experiments values (?, ?, ?)",
        [
            (1, "baseline", 0.5),
            (2, "from L-001: hold out whole groups", 0.6),
            (3, "a new feature (shown L-001, didn't act on it)", 0.7),
            (4, "from L-001 again: grouped folds", 0.8),
            (5, "From L-001: grouped target encoding", 0.9),
        ],
    )
    conn.commit()
    conn.close()
    verdicts = {
        2: reviewer.Review(True, "no alternative explanation found", ""),
        4: reviewer.Review(False, "leak", ""),
        5: reviewer.Review(False, "lucky seed", ""),
    }
    monkeypatch.setattr(reviewer, "review_round", lambda a, n: verdicts.get(n))
    sent: list[str] = []
    monkeypatch.setattr(outcomes, "_notify", lambda lid, lesson: sent.append(lid))
    changes = outcomes.record_project(art, "comp")
    assert changes[:3] == ["L-001: R2 held", "L-001: R4 contradicted", "L-001: R5 contradicted"]
    lesson = ledger.get("L-001")
    assert lesson is not None and [a["round"] for a in lesson["applied"]] == [2, 4, 5]
    assert lesson["confidence"] == 1 + 1 - 2 and lesson["status"] == "retired"
    assert sent == ["L-001"] and "L-001: retired after two contradicted rounds" in changes
    assert outcomes.record_project(art, "comp") == []  # each round counts once
    assert outcomes.acted_on("a new feature (shown L-001)") == []


def test_a_proposed_lesson_fades_after_sixty_quiet_days(seed: Path) -> None:
    from datetime import UTC, datetime

    from researchforge.lessons import outcomes

    ledger.import_file(seed)
    later = datetime(2027, 3, 1, tzinfo=UTC)  # 81 days after L-001's evidence
    changes = outcomes.refresh_all(later)
    assert any(c.startswith("L-001: proposed → stale") for c in changes)
    assert ledger.get("L-001")["status"] == "stale"  # type: ignore[index]
    assert ledger.get("L-003")["status"] == "confirmed"  # confirmed lessons don't fade  # type: ignore[index]
    facts_ = {"platform": ["kaggle"], "data_shape": ["grouped_rows"]}
    assert "L-001" not in [x["id"] for x in match.for_prompt(ledger.all_lessons(), facts_)]


def test_the_without_arm_switches_lessons_off(
    seed: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from types import SimpleNamespace

    from researchforge.kaggle.patch_proposer import PatchProposer

    ledger.import_file(seed)
    monkeypatch.setenv("RESEARCHFORGE_NO_LESSONS", "1")
    proposer = PatchProposer.__new__(PatchProposer)
    art = _project(tmp_path, "comp", facts={"task_type": "regression"})
    proposer.setup = SimpleNamespace(artifacts_dir=art, competition_slug="comp")  # type: ignore[assignment]
    assert "RESEARCHFORGE_NO_LESSONS is set" in proposer._lessons_section(1)
    assert ledger.shown("comp") == []
