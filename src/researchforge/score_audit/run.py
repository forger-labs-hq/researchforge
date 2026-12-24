"""Run every check on a folder and decide what the local score is worth."""

from __future__ import annotations

from pathlib import Path

from researchforge.score_audit import leaderboard, repo, screening, split_code, split_data
from researchforge.score_audit.models import AuditReport, Finding, FindingStatus, Verdict

_MAX_EVIDENCE = 6


def _num(v: float) -> str:
    """A score as Kaggle shows it: four decimals between 0 and 1, else as it is."""
    return f"{v:.4f}" if 0.0 <= v <= 1.0 else f"{v:g}"


def kaggle_dirs(root: Path, competition: str | None) -> list[Path]:
    """The folder's Kaggle project folders (``.overnight_<slug>``)."""
    if root.name.startswith(".overnight_"):
        found = [root]
    else:
        found = sorted(
            d
            for d in root.glob(".overnight_*")
            if d.is_dir()
            and ((d / "experiment_log.db").is_file() or (d / "submissions.json").is_file())
        )
    if competition:
        found = [d for d in found if d.name == f".overnight_{competition}"]
    return found


def _split_finding(root: Path, spec_scripts: list[Path]) -> Finding:
    files = spec_scripts or split_code.python_files(root)
    where = "the contract's benchmark scripts" if spec_scripts else "the folder's Python files"
    if not files:
        return Finding(
            check="split code",
            status=FindingStatus.UNKNOWN,
            title="No Python split code found to read",
        )
    scan = split_code.scan_files(files, root)
    if not scan.leaks:
        return Finding(
            check="split code",
            status=FindingStatus.OK,
            title=f"No held-out group left on the training side ({len(scan.files)} file(s) read)",
            detail=(
                f"Read {where}. This reads the code, not the data, so it finds the "
                "pattern of holding out one row per group while keeping that group's "
                "other rows; it can't rule out every leak."
            ),
            evidence=[f"unreadable: {u}" for u in scan.unreadable[:_MAX_EVIDENCE]],
        )
    scored = [leak for leak in scan.leaks if leak.answer_line is not None]
    lead = scored[0] if scored else scan.leaks[0]
    evidence = []
    for leak in scan.leaks[:_MAX_EVIDENCE]:
        line = (
            f"{leak.file}:{leak.pick_line} holds out rows per `{leak.key}`: {leak.pick}; "
            f"line {leak.complement_line} keeps the rest: {leak.complement}"
        )
        if leak.answer_line is not None:
            line += f"; line {leak.answer_line} scores guesses against `{leak.key}`"
        evidence.append(line)
    if len(scan.leaks) > _MAX_EVIDENCE:
        evidence.append(f"… and {len(scan.leaks) - _MAX_EVIDENCE} more")
    if scored:
        return Finding(
            check="split code",
            status=FindingStatus.PROBLEM,
            title=f"The held-out `{lead.key}` answers are still in the training/reference data",
            detail=(
                f"{lead.file} holds out one row per `{lead.key}` and keeps that "
                f"`{lead.key}`'s other rows on the other side, then scores each guess "
                f"against `{lead.key}`. Every held-out answer can be looked up, so the "
                f"local score measures lookup, not prediction. Hold out whole `{lead.key}` "
                f"groups instead (rows whose `{lead.key}` is in the held-out set, all of "
                "them)."
            ),
            evidence=evidence,
        )
    return Finding(
        check="split code",
        status=FindingStatus.WARNING,
        title=f"Rows of the same `{lead.key}` sit on both sides of the split",
        detail=(
            f"{lead.file} holds out one row per `{lead.key}` and keeps that group's other "
            f"rows. If `{lead.key}` identifies what is being predicted (a molecule, a "
            "patient, a user's next item), the local score is inflated; if overlap is "
            "intended, this is fine."
        ),
        evidence=evidence,
    )


def _split_data_finding(root: Path, manifest: Path | None) -> Finding:
    path = manifest or split_data.find_manifest(root)
    if path is None:
        return Finding(
            check="split data",
            status=FindingStatus.UNKNOWN,
            title="No split manifest to check the split on the data",
            detail=(
                "A benchmark that writes artifacts/split_manifest.json (held-out and "
                "training ids, and any group columns) lets this check count overlaps on "
                "the rows themselves. See researchforge.split_manifest."
            ),
        )
    try:
        scan = split_data.scan_manifest(path, root)
    except ValueError as exc:
        return Finding(
            check="split data",
            status=FindingStatus.UNKNOWN,
            title="The split manifest couldn't be read",
            detail=str(exc),
        )
    problems: list[str] = []
    notes: list[str] = []
    for g in scan.groups:
        line = (
            f"`{g.column}`: {g.shared} of {g.held_out_groups} held-out groups "
            f"({g.share:.0%}) also have training rows"
        )
        if g.examples:
            line += f", e.g. {', '.join(g.examples)}"
        (problems if g.share >= 0.01 else notes).append(line)
    if scan.shared_ids:
        problems.append(f"{scan.shared_ids} row id(s) are both held out and in training")
    if scan.target_features:
        problems.append(
            "the target is copied in feature(s): "
            + ", ".join(f"`{c}`" for c in scan.target_features)
        )
    if scan.duplicates is not None and scan.eval_ids:
        across = scan.duplicates / scan.eval_ids
        within = scan.within_train_repeats or 0.0
        line = (
            f"{scan.duplicates} of {scan.eval_ids} held-out rows ({across:.1%}) repeat a "
            f"training row; training rows repeat each other at {within:.1%}"
        )
        if scan.duplicate_examples:
            line += f" ({'; '.join(scan.duplicate_examples[:2])})"
        if across > 0.01 and across > 1.5 * within + 0.01:
            problems.append(line + ": far more across the split than within it")
        elif across > 0:
            notes.append(line + ": the data repeats rows, and the split doesn't add to it")
    warning = None
    if scan.separating and scan.separating[0][1] >= 0.75:
        name, auc = scan.separating[0]
        warning = (
            f"`{name}` tells held-out rows from training rows (AUC {auc:.2f}; 0.5 = can't): "
            "the held-out set isn't drawn like the training set"
        )
    elif scan.separating:
        name, auc = scan.separating[0]
        notes.append(f"no feature tells the sides apart (most: `{name}`, AUC {auc:.2f})")
    if scan.table_note:
        notes.append(f"row checks skipped: {scan.table_note}")
    if problems:
        return Finding(
            check="split data",
            status=FindingStatus.PROBLEM,
            title=f"The split leaks on the data ({scan.manifest})",
            detail=problems[0][:1].upper() + problems[0][1:] + ".",
            evidence=problems[1:] + notes,
        )
    if warning:
        return Finding(
            check="split data",
            status=FindingStatus.WARNING,
            title=warning[:1].upper() + warning[1:],
            evidence=notes,
        )
    return Finding(
        check="split data",
        status=FindingStatus.OK,
        title=f"No overlap between held-out and training rows ({scan.manifest})",
        evidence=notes,
    )


def _leaderboard_finding(d: Path) -> Finding:
    cmp = leaderboard.compare(d)
    slug = d.name.removeprefix(".overnight_")
    share = ""
    try:
        from researchforge.kaggle.public_share import CACHE_FILENAME, share_line
        from researchforge.kaggle.workspace import read_json

        cached = read_json(d / CACHE_FILENAME, None)
        if isinstance(cached, dict) and cached.get("status"):
            share = " " + share_line(cached)
    except Exception:  # noqa: BLE001 - the share is context, never a reason to fail
        share = ""
    if not cmp.pairs:
        return Finding(
            check="local vs leaderboard",
            status=FindingStatus.UNKNOWN,
            title=f"{slug}: no round has both a local score and a public score",
            detail=(
                "A round's local score and its submission's public score are needed to "
                "see whether they agree. Rounds that copy a public notebook usually have "
                "no local score." + share
            ),
        )
    rho = cmp.rank_agreement
    locals_ = [p.local for p in cmp.pairs]
    mean = sum(locals_) / len(locals_)
    # Rank order means nothing when the local scores differ only in the fifth decimal
    # (S6E12: 0.838119 to 0.838146): that is noise on both sides.
    spread_matters = mean != 0 and (max(locals_) - min(locals_)) / abs(mean) > 0.005
    rho_text = (
        f" Rank agreement over the {len(cmp.pairs)} pairs (Spearman): {rho:.2f}."
        if rho is not None and spread_matters
        else " The local scores differ too little for their order to mean anything."
        if rho is not None
        else ""
    )
    if cmp.beyond:
        first = cmp.beyond[0]
        return Finding(
            check="local vs leaderboard",
            status=FindingStatus.PROBLEM,
            title=(
                f"{slug}: local and public scores disagree far beyond noise "
                f"({len(cmp.beyond)} of {len(cmp.pairs)} rounds)"
            ),
            detail=(
                f"First on {first.date[:16]}: R{first.round_num} scored {_num(first.local)} "
                f"locally and {_num(first.public)} publicly. Flagged when they differ by "
                f"{cmp.threshold}. A gap this size means the local score measures "
                "something the leaderboard doesn't (a leak, another metric, or a "
                "validation set unlike the test set)." + rho_text + share
            ),
            evidence=[
                f"R{p.round_num} ({p.date[:16]}): local {_num(p.local)}, public {_num(p.public)}"
                for p in cmp.beyond[:_MAX_EVIDENCE]
            ],
        )
    if rho is not None and len(cmp.pairs) >= 5 and rho < 0.3 and spread_matters:
        return Finding(
            check="local vs leaderboard",
            status=FindingStatus.WARNING,
            title=f"{slug}: local order doesn't predict leaderboard order (Spearman {rho:.2f})",
            detail=(
                f"The levels agree ({len(cmp.pairs)} rounds, none past {cmp.threshold}), "
                "but a better local score doesn't mean a better public one." + share
            ),
        )
    if len(cmp.pairs) < 3:
        return Finding(
            check="local vs leaderboard",
            status=FindingStatus.UNKNOWN,
            title=f"{slug}: local and public scores agree, but on only {len(cmp.pairs)} round(s)",
            detail=f"None differs by {cmp.threshold}; three or more rounds are needed to "
            "trust the agreement." + share,
        )
    return Finding(
        check="local vs leaderboard",
        status=FindingStatus.OK,
        title=f"{slug}: local and public scores agree on {len(cmp.pairs)} rounds",
        detail=f"None differs by {cmp.threshold}." + rho_text + share,
    )


def _leaderboard_noise(kdirs: list[Path]) -> Finding | None:
    """The leaderboard's own spread, from repeat submissions already in submissions.json."""
    from researchforge.kaggle.workspace import read_json
    from researchforge.score_audit import lb_noise

    for d in kdirs:
        snap = read_json(d / "submissions.json", {}) or {}
        raw = snap.get("submissions", []) if isinstance(snap, dict) else []
        subs = lb_noise.scored([x for x in raw if isinstance(x, dict)])
        noise = lb_noise.measure(subs)
        if noise is None:
            continue
        facts = read_json(d / "facts.json", {}) or {}
        maximize = str(facts.get("metric_direction") or "maximize") != "minimize"
        judged = [g for g in lb_noise.gains(subs, noise, maximize=maximize) if g.real is not None]
        within = [g for g in judged if g.real is False]
        groups = ", ".join(
            f"{k} ×{len(v)} ({', '.join(f'{x:g}' for x in v)})" for k, v in noise.groups.items()
        )
        return Finding(
            check="noise",
            status=FindingStatus.OK,
            title=(
                f"Leaderboard spread measured from repeat submissions: {noise.sd:.3g} "
                f"(a gain must clear {noise.margin:.3g})"
            ),
            detail=(
                f"The same code submitted more than once: {groups}. "
                + (
                    f"{len(within)} of {len(judged)} new public bests at that score level "
                    "beat the previous best by less than that: noise, not progress."
                    if judged
                    else ""
                )
            ),
            evidence=[
                f"{g.date[:10]}: {g.previous_best:g} → {g.public:g} "
                f"({'beyond the noise' if g.real else 'within the noise'})"
                f"{': ' + g.description[:60] if g.description else ''}"
                for g in judged[-_MAX_EVIDENCE:]
            ],
        )
    return None


def _noise_finding(root: Path, has_repo: bool, kdirs: list[Path]) -> Finding:
    has_kaggle = bool(kdirs)
    lb = _leaderboard_noise(kdirs) if kdirs else None
    if lb is not None:
        return lb
    recorded = repo.recorded_noise(root) if has_repo else []
    # Repeats that scored exactly the same (a fixed seed) can't show noise: a spread of 0
    # is "not measured", not "no noise" (the insurance demo's 3 baseline runs were equal).
    spreads = [n for n in recorded if n.stdev > 0]
    if recorded and not spreads:
        return Finding(
            check="noise",
            status=FindingStatus.UNKNOWN,
            title="Repeats scored exactly the same, so they can't show the noise",
            detail=(
                "The baseline gives the same score every run (usually a fixed seed). How much "
                "a different draw of eval rows would move it is still unknown: have the "
                "benchmark write row_scores.json (one score per eval row) next to its result."
            ),
            evidence=[f"{n.source}: stdev 0, score {n.mean:.4g}" for n in recorded[:_MAX_EVIDENCE]],
        )
    if spreads:
        widest = max(spreads, key=lambda n: n.stdev)
        return Finding(
            check="noise",
            status=FindingStatus.OK,
            title=f"Run-to-run spread measured: up to {widest.stdev:.4g} ({widest.source})",
            detail=("A gain smaller than about twice this spread can't be told from luck."),
            evidence=[
                f"{n.source}: stdev {n.stdev:.4g}, mean {n.mean:.4g}"
                for n in spreads[:_MAX_EVIDENCE]
            ],
        )
    detail = (
        "Nothing was measured more than once, so a small gain can't be told from luck. "
        "Measure the baseline a few times (`researchforge baseline run --n-runs 3`), or "
        "have the benchmark write row_scores.json (one score per eval row) next to its "
        "result."
        if has_repo
        else "No configuration was submitted more than once, and rounds don't record a "
        "run-to-run spread; a round whose scorer prints `SCORE_SPREAD:` uses it to decide "
        "what counts as a gain (0.4.17). Nothing is ever submitted just to measure noise."
        if has_kaggle
        else "No ResearchForge records here to read repeats from."
    )
    return Finding(
        check="noise",
        status=FindingStatus.UNKNOWN,
        title="Run-to-run noise not measured",
        detail=detail,
    )


def _screening_finding(root: Path) -> Finding | None:
    """Whether the quick screen ranks experiments like the full benchmark, when both ran."""
    agree = screening.agreement(root)
    if not agree.pairs:
        return None
    n = len(agree.pairs)
    evidence = [
        f"{name}: screen {s:.4g}, full {f:.4g}" for name, s, f in agree.pairs[:_MAX_EVIDENCE]
    ]
    if agree.rho is None or n < screening.MIN_PAIRS:
        return Finding(
            check="screening vs full",
            status=FindingStatus.UNKNOWN,
            title=f"Only {n} experiment(s) ran both the screen and the full benchmark",
            detail=f"{screening.MIN_PAIRS} or more are needed to compare their order.",
            evidence=evidence,
        )
    if agree.disagrees:
        return Finding(
            check="screening vs full",
            status=FindingStatus.WARNING,
            title=f"The quick screen ranks experiments the opposite way (Spearman {agree.rho:.2f})",
            detail=(
                f"Over {n} experiments that ran both, a better screening score meant a worse "
                "full one, so the screen rejects good variants. Make the screen measure the "
                "same thing on less data (`researchforge baseline screen`)."
            ),
            evidence=evidence,
        )
    status = FindingStatus.OK if agree.rho >= 0.5 else FindingStatus.WARNING
    return Finding(
        check="screening vs full",
        status=status,
        title=(
            f"The quick screen ranks experiments like the full benchmark (Spearman {agree.rho:.2f})"
            if status is FindingStatus.OK
            else "The quick screen only loosely follows the full benchmark "
            f"(Spearman {agree.rho:.2f})"
        ),
        detail=f"Over {n} experiments that ran both.",
        evidence=evidence,
    )


def _grader_finding(spec_files: list[repo.ScoreFile]) -> Finding:
    editable = [f for f in spec_files if f.editable]
    if editable:
        return Finding(
            check="grader safety",
            status=FindingStatus.PROBLEM,
            title="An experiment may change what decides its own score",
            detail=(
                "These files decide the score, and the contract's permissions let an "
                "experiment patch change them. Add them to `protected_paths` in "
                "researchforge.yaml."
            ),
            evidence=[f"{f.path} ({f.role})" for f in editable],
        )
    return Finding(
        check="grader safety",
        status=FindingStatus.OK,
        title="No experiment may change the benchmark, its tests or its result file",
        evidence=[
            f"{f.path} ({f.role}): an experiment can't change it"
            for f in spec_files[:_MAX_EVIDENCE]
        ],
    )


def run_audit(
    root: Path, competition: str | None = None, manifest: Path | None = None
) -> AuditReport:
    root = root.resolve()
    spec, spec_error = repo.load_contract(root)
    kdirs = kaggle_dirs(root, competition)
    has_repo = spec is not None or (root / ".researchforge" / "researchforge.db").is_file()
    kinds = [
        k for k, on in (("a Kaggle project", bool(kdirs)), ("a repository project", has_repo)) if on
    ]

    findings: list[Finding] = []
    spec_scripts: list[Path] = []
    if spec is not None:
        for command in (spec.execution.full_command, spec.execution.screening_command):
            for s in split_code.scripts_in_command(command, root):
                if s not in spec_scripts:
                    spec_scripts.append(s)
    findings.append(_split_finding(root, spec_scripts))
    findings.append(_split_data_finding(root, manifest))

    for d in kdirs:
        findings.append(_leaderboard_finding(d))
    if competition and not kdirs:
        findings.append(
            Finding(
                check="local vs leaderboard",
                status=FindingStatus.UNKNOWN,
                title=f"No project for {competition} in this folder",
                detail=f"Looked for .overnight_{competition} under {root}.",
            )
        )

    findings.append(_noise_finding(root, has_repo, kdirs))
    if has_repo and (screen := _screening_finding(root)) is not None:
        findings.append(screen)

    if spec is not None:
        findings.append(_grader_finding(repo.score_files(spec, root)))
    elif spec_error:
        findings.append(
            Finding(
                check="grader safety",
                status=FindingStatus.UNKNOWN,
                title="researchforge.yaml couldn't be read",
                detail=spec_error,
            )
        )
    elif not kdirs:
        findings.append(
            Finding(
                check="grader safety",
                status=FindingStatus.UNKNOWN,
                title="No experiment contract (researchforge.yaml)",
                detail=(
                    "Nothing says which files an experiment may change, so it can't be "
                    "checked whether one could edit its own benchmark."
                ),
            )
        )

    report = AuditReport(
        path=str(root),
        competition=competition
        or (kdirs[0].name.removeprefix(".overnight_") if len(kdirs) == 1 else None),
        project=" and ".join(kinds) or None,
        findings=findings,
    )
    report.verdict, report.reason = _verdict(findings, bool(kdirs), spec is not None)
    return report


def _verdict(findings: list[Finding], kaggle: bool, contract: bool) -> tuple[Verdict, str]:
    problems = [f for f in findings if f.status is FindingStatus.PROBLEM]
    if problems:
        return Verdict.NOT_TRUSTED, problems[0].title
    by_check = {f.check: f.status for f in findings}
    ok = FindingStatus.OK
    lb_ok = kaggle and by_check.get("local vs leaderboard") is ok
    repo_ok = contract and all(
        by_check.get(c) is ok for c in ("split code", "grader safety", "noise")
    )
    warnings = [f for f in findings if f.status is FindingStatus.WARNING]
    if (lb_ok or repo_ok) and not warnings:
        why = (
            "local and public scores agree"
            if lb_ok
            else "the split, the grader and the noise all check out"
        )
        return Verdict.TRUSTED, why
    open_checks = [f.check for f in findings if f.status is not ok]
    return Verdict.UNKNOWN, "not settled: " + ", ".join(dict.fromkeys(open_checks))
