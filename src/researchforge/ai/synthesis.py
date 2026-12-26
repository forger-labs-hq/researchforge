"""AI-driven synthesis: context bundle → landscape YAML + hypotheses YAML.

This module gives ResearchForge standalone intelligence — it calls a
configured AI provider (Anthropic, Google Gemini, OpenAI, or Ollama) to
perform the synthesis step that was previously only possible through
Claude Code or Cursor.

The synthesis prompt reuses the grounding rules and schemas already embedded
in the context bundle, so the same validation guarantees apply regardless of
which model generates the artifacts.
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

import yaml

from researchforge.ai import tolerant_yaml
from researchforge.ai.providers import AiProvider
from researchforge.ai.usage import purpose
from researchforge.research.context_export import MODEL_KNOWLEDGE_LABEL, SynthesisContext

# ---------------------------------------------------------------------------
# System prompt
# ---------------------------------------------------------------------------

_SYSTEM_PREAMBLE = """\
You are a research synthesis assistant for ResearchForge, an AI-assisted \
research benchmarking tool.

Your task: given a bundle of arXiv papers (titles + abstracts) and a \
research objective, produce TWO structured YAML artifacts:

1. A research landscape (landscape.yaml) that groups papers into research \
directions with evidence claims.
2. A hypotheses file (hypotheses.yaml) containing testable hypotheses, \
grounded in the retrieved papers or, where the grounding rules in the prompt \
allow it, in your own knowledge of the task.

"""

_IDEAS_ONLY_PREAMBLE = """\
You are a research synthesis assistant for ResearchForge, an AI-assisted \
research benchmarking tool.

No papers were retrieved for this project. Your task: given its research \
objective and what it has measured so far, produce ONE structured YAML \
artifact, a hypotheses file (hypotheses.yaml) of testable hypotheses drawn \
from your own knowledge of this kind of task. Prefer techniques that are \
standard or well established for it over exotic ones.

"""

_RULES = """\
CRITICAL RULES:
- Cite ONLY paper_ids present in the provided bundle.
- Base reported_findings ONLY on the abstract text; label anything beyond it \
as evidence_type 'interpretation' or 'speculation'.
- Use gap language: "underexplored", "not established in the retrieved \
literature" — never claim novelty.
- novelty_confidence must be "low", "medium", or "unknown" — NEVER "high".
- feasibility must be "low", "medium", or "high".
- estimated_effort must be "low", "medium", or "high".
- expected_gain must be "low", "medium", or "high": how far the primary metric \
would move if the hypothesis holds. Judge the size of the effect, not how easy \
it is; a costly idea can still have a high expected gain.
- ImpactDirection must be "increase", "decrease", or "unknown".
- direction_id pattern: dir-001, dir-002, ...
- evidence_id pattern: ev-001, ev-002, ...
- hypothesis_id pattern: hyp-001, hyp-002, ...
- EvidenceType must be: published_claim | interpretation | speculation
- EvidenceStrength (paper_annotations.evidence_strength) must be EXACTLY one of:
  "low", "medium", "high", or "unknown".
  NEVER USE: weak, moderate, strong, minimal, substantial, limited,
  high-quality — ONLY those 4 values.
- HypothesisStatus must be: speculative
- Do NOT include fields not in the schema.
- Every YAML block must be valid, parseable YAML.
"""

_SYSTEM = (
    _SYSTEM_PREAMBLE
    + _RULES
    + """
OUTPUT FORMAT — output EXACTLY this structure, nothing else:
<landscape>
(landscape YAML here)
</landscape>
<hypotheses>
(hypotheses YAML here)
</hypotheses>
"""
)

_SYSTEM_IDEAS_ONLY = (
    _IDEAS_ONLY_PREAMBLE
    + _RULES
    + f"""- No paper is available to cite: every hypothesis has an empty \
supporting_paper_ids and its rationale begins with '{MODEL_KNOWLEDGE_LABEL}'.

OUTPUT FORMAT — output EXACTLY this structure, nothing else:
<hypotheses>
(hypotheses YAML here)
</hypotheses>
"""
)


# ---------------------------------------------------------------------------
# User prompt builder
# ---------------------------------------------------------------------------


def _build_user_prompt(ctx: SynthesisContext) -> str:
    """Serialize the context bundle into a model-friendly prompt."""
    lines: list[str] = []

    lines.append(f"## Project objective\n{ctx.project.objective or 'Not specified'}\n")

    if ctx.repository:
        repo = ctx.repository
        kw = ", ".join(repo.keywords[:8]) if repo.keywords else "none"
        lines.append(
            f"## Repository context\n- Compatibility: {repo.compatibility}\n- Keywords: {kw}\n"
        )

    if not ctx.papers:
        lines.append("## Papers\nNone were retrieved for this project.\n")
    else:
        lines.append(f"## Papers ({len(ctx.papers)} retrieved)\n")
    for p in ctx.papers:
        lines.append(
            f"### [{p.paper_id}] {p.title}\n"
            f"Score: {p.relevance_score:.2f} | "
            f"Categories: {', '.join(p.categories[:3])}\n"
            f"Abstract: {p.abstract[:600]}{'...' if len(p.abstract) > 600 else ''}\n"
        )

    n_min = ctx.settings.hypothesis_min
    n_max = ctx.settings.hypothesis_max
    if ctx.papers:
        lines.append(
            f"## Task\n"
            f"1. Group the papers into research directions (landscape.yaml).\n"
            f"2. Generate between {n_min} and {n_max} testable hypotheses (hypotheses.yaml).\n"
            f"What each hypothesis must cite is in the grounding rules below.\n"
        )
    else:
        lines.append(
            f"## Task\n"
            f"Generate between {n_min} and {n_max} testable hypotheses (hypotheses.yaml) "
            f"from your own knowledge of this kind of task.\n"
        )

    lines.append("## Grounding rules\n" + "\n".join(f"- {r}" for r in ctx.instructions))

    lines.append(
        "\n## Expected schemas\n"
        "landscape.yaml schema:\n"
        f"```json\n{json.dumps(ctx.expected_artifacts.landscape_schema, indent=2)}\n```\n"
        "hypotheses.yaml schema:\n"
        f"```json\n{json.dumps(ctx.expected_artifacts.hypotheses_schema, indent=2)}\n```\n"
    )

    lines.append(
        "Now produce the two YAML artifacts wrapped in <landscape>…</landscape> "
        "and <hypotheses>…</hypotheses> tags."
        if ctx.papers
        else "Now produce the hypotheses YAML wrapped in <hypotheses>…</hypotheses> tags."
    )

    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Response parser
# ---------------------------------------------------------------------------


def _extract_tag(text: str, tag: str) -> str | None:
    """Extract content between <tag>…</tag> from model output."""
    pattern = rf"<{tag}>(.*?)</{tag}>"
    match = re.search(pattern, text, re.DOTALL)
    if match:
        return match.group(1).strip()
    return None


def _strip_yaml_fence(text: str) -> str:
    """Remove optional ```yaml fences."""
    text = re.sub(r"^```(?:yaml)?\s*\n?", "", text, flags=re.MULTILINE)
    text = re.sub(r"\n?```\s*$", "", text, flags=re.MULTILINE)
    return text.strip()


def parse_synthesis_response(raw: str) -> tuple[dict[str, Any], dict[str, Any]]:
    """Parse the model's response into landscape and hypotheses dicts.

    Returns (landscape_dict, hypotheses_dict).
    Raises ValueError with a descriptive message if parsing fails.
    """
    landscape_raw = _extract_tag(raw, "landscape")
    hypotheses_raw = _extract_tag(raw, "hypotheses")

    if landscape_raw is None:
        raise ValueError(
            "Could not find <landscape>…</landscape> in model response. "
            "The model may have produced malformed output — try again."
        )
    if hypotheses_raw is None:
        raise ValueError(
            "Could not find <hypotheses>…</hypotheses> in model response. "
            "The model may have produced malformed output — try again."
        )

    landscape_raw = _strip_yaml_fence(landscape_raw)
    hypotheses_raw = _strip_yaml_fence(hypotheses_raw)

    try:
        landscape = tolerant_yaml.load(landscape_raw)
    except yaml.YAMLError as exc:
        raise ValueError(f"landscape YAML parse error: {exc}") from exc

    try:
        hypotheses = tolerant_yaml.load(hypotheses_raw)
    except yaml.YAMLError as exc:
        raise ValueError(f"hypotheses YAML parse error: {exc}") from exc

    if not isinstance(landscape, dict):
        raise ValueError("landscape YAML must be a mapping at the top level.")
    hypotheses = _as_hypotheses_mapping(hypotheses)
    if not isinstance(hypotheses, dict):
        raise ValueError("hypotheses YAML must be a mapping at the top level.")

    return landscape, hypotheses


# ---------------------------------------------------------------------------
# Main entry point
# ---------------------------------------------------------------------------


def synthesize(
    ctx: SynthesisContext,
    provider: AiProvider,
) -> tuple[str, str]:
    """Call the AI provider and return (landscape_yaml_str, hypotheses_yaml_str).

    The returned strings are the raw YAML ready to write to disk; they have
    been round-tripped through PyYAML to verify they are valid.
    """
    user_prompt = _build_user_prompt(ctx)
    with purpose("synthesis"):
        raw = provider.generate(_SYSTEM, user_prompt, max_tokens=16384)

    landscape_dict, hypotheses_dict = parse_synthesis_response(raw)
    if ctx.settings.ideas_from_model_knowledge:
        label_model_knowledge(hypotheses_dict)

    # Re-dump through PyYAML so the files are consistently formatted
    landscape_yaml = yaml.dump(landscape_dict, allow_unicode=True, sort_keys=False)
    hypotheses_yaml = yaml.dump(hypotheses_dict, allow_unicode=True, sort_keys=False)

    return landscape_yaml, hypotheses_yaml


def _as_hypotheses_mapping(parsed: Any) -> Any:
    """A bare list of hypotheses, as small local models often write it, under its key.

    qwen3:8b on the own-knowledge path (benchmarks, 26 Dec) answered with the list
    itself (``- hypothesis_id: …``) instead of ``hypotheses:`` above it, and the whole
    reply was refused. A list of mappings is taken as that list; anything else is
    left for the caller to refuse.
    """
    if isinstance(parsed, list) and parsed and all(isinstance(h, dict) for h in parsed):
        return {"hypotheses": parsed}
    return parsed


def label_model_knowledge(hypotheses: dict[str, Any]) -> dict[str, Any]:
    """Make every hypothesis that cites no paper say so at the start of its rationale.

    The prompt asks for the label; this guarantees it, so a reader of the
    hypothesis list never mistakes the model's own idea for a paper's finding.
    """
    for hypothesis in hypotheses.get("hypotheses") or []:
        if not isinstance(hypothesis, dict) or hypothesis.get("supporting_paper_ids"):
            continue
        rationale = str(hypothesis.get("rationale") or "").strip()
        if not rationale.startswith(MODEL_KNOWLEDGE_LABEL):
            hypothesis["rationale"] = f"{MODEL_KNOWLEDGE_LABEL} {rationale}".strip()
    return hypotheses


def synthesize_hypotheses(ctx: SynthesisContext, provider: AiProvider) -> str:
    """Hypotheses from the model's own knowledge, for a project with no papers.

    Returns the hypotheses YAML. There is no landscape: a research direction
    needs at least one paper behind it.
    """
    with purpose("synthesis"):
        raw = provider.generate(_SYSTEM_IDEAS_ONLY, _build_user_prompt(ctx), max_tokens=16384)
    found = _extract_tag(raw, "hypotheses")
    if found is None:
        raise ValueError(
            "Could not find <hypotheses>…</hypotheses> in model response. "
            "The model may have produced malformed output — try again."
        )
    try:
        hypotheses = tolerant_yaml.load(_strip_yaml_fence(found))
    except yaml.YAMLError as exc:
        raise ValueError(f"hypotheses YAML parse error: {exc}") from exc
    hypotheses = _as_hypotheses_mapping(hypotheses)
    if not isinstance(hypotheses, dict):
        raise ValueError("hypotheses YAML must be a mapping at the top level.")
    label_model_knowledge(hypotheses)
    return yaml.dump(hypotheses, allow_unicode=True, sort_keys=False)


def write_artifacts(
    landscape_yaml: str,
    hypotheses_yaml: str,
    landscape_path: Path,
    hypotheses_path: Path,
) -> None:
    """Write the YAML artifacts to the synthesis directory."""
    landscape_path.parent.mkdir(parents=True, exist_ok=True)
    hypotheses_path.parent.mkdir(parents=True, exist_ok=True)
    landscape_path.write_text(landscape_yaml, encoding="utf-8")
    hypotheses_path.write_text(hypotheses_yaml, encoding="utf-8")
