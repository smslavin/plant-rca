"""Grounding judge: is each factual claim in a justification backed by the evidence the agent saw?

The judge sees exactly the evidence the agent had: its tool outputs, or for `raw` the
data table and the typical normal values its prompt gave. For `raw` it also gets per-tag summaries computed from that table, so it can
check claims such as "PT-101 averages 81 psi" without doing arithmetic over 540 numbers.
It never sees the true state, the model or the condition name, so a grade cannot depend
on whether the diagnosis was right.

Two checks per justification:
  claims            every observation about the data (a value, z-score, residual, flag,
                    trend, correlation), each graded supported / contradicted / not_in_evidence
  ranking_follows   taking the cited evidence as true, does it favour the first choice
                    over the second, given the state descriptions the agent had

Two judges from different providers get the same prompt and schema (llm.judge), as in
plant-debate and plant-compaction, so a disagreement between judges is visible.
"""

from __future__ import annotations

from typing import Literal

import numpy as np
from pydantic import BaseModel

from plantrca.dataset import Case
from plantrca.prompt import RAW_REFERENCE, STATES_TEXT, STATES_TEXT_DESC, STATION
from plantrca.station import TAGS
from plantrca.tools import UNITS, raw_trend

Verdict = Literal["supported", "contradicted", "not_in_evidence"]


class Claim(BaseModel):
    claim: str
    verdict: Verdict
    note: str


class Grading(BaseModel):
    claims: list[Claim]
    ranking_follows: bool
    ranking_note: str


_SYSTEM = """\
You check whether a diagnosis is grounded in its evidence. An assistant diagnosed one
one-hour window of data from a water booster station. It saw the evidence below, chose a
ranking of three candidate states, and wrote a justification. You do not know the true
state and must not guess it: grade only the link between the justification and the evidence.

{station}
{states}
Your task:

1. List every factual claim the justification makes about the data: a value, mean, range,
   z-score, residual score, flag or tag such as [SEVERE INCREASE], trend, correlation, or
   the absence of any of these ("all other tags normal"). Split compound sentences into
   separate claims. Skip pure interpretation ("this points to cavitation") and claims
   about general physics that are not about this window.
2. Grade each claim against the evidence:
   - supported: the evidence shows it. Allow rounding and reasonable paraphrase.
     A claim that something is absent or normal is supported if the evidence covers it
     and shows nothing abnormal.
   - contradicted: the evidence shows something different (wrong value, wrong sign,
     wrong tag, a flag that is not there, a normal reading called abnormal).
   - not_in_evidence: the evidence neither shows nor rules it out (for example a z-score
     for a tag the assistant never queried).
   Put the evidence you relied on in the note, briefly.
3. ranking_follows: assume the evidence is true. Using the state descriptions above,
   does it favour the assistant's first choice over its second choice? Answer false if
   the evidence fits the second choice at least as well, or fits neither. Explain in
   ranking_note in one or two sentences.
"""

# The judge reads the same state descriptions the agent was given: the error-guided
# conditions revised two of them, and ranking_follows depends on the descriptions.
_DESC_CONDITIONS = {"twin+desc", "twin+both"}


def system_prompt(condition: str) -> str:
    states = STATES_TEXT_DESC if condition in _DESC_CONDITIONS else STATES_TEXT
    return _SYSTEM.format(station=STATION, states=states)


SYSTEM = system_prompt("twin")


def raw_summary(window: np.ndarray) -> str:
    """Judge-only aid for the raw condition: computed from the same table the agent saw."""
    lines = ["tag (unit): mean, std, min, max, mean of first 10 min, mean of last 10 min"]
    for i, t in enumerate(TAGS):
        x = window[:, i]
        lines.append(
            f"{t} ({UNITS[t]}): {x.mean():.2f}, {x.std():.2f}, {x.min():.2f}, {x.max():.2f}, "
            f"{x[:10].mean():.2f}, {x[-10:].mean():.2f}"
        )
    return "\n".join(lines)


def evidence_text(row: dict, case: Case) -> str:
    if row["condition"] == "raw":
        return (
            f"FIC-101 setpoint {case.setpoint:.0f} gpm.\n"
            f"Reference values the assistant was given: {RAW_REFERENCE}\n\n"
            f"Data table the assistant saw:\n{raw_trend(case.window)}\n\n"
            f"Summary computed from that table (for your checking; the assistant did not see it):\n"
            f"{raw_summary(case.window)}"
        )
    if not row["calls"]:
        return "The assistant called no tools and saw no evidence."
    parts = []
    for i, c in enumerate(row["calls"], 1):
        args = ", ".join(f"{k}={v}" for k, v in c["input"].items()) or "no arguments"
        parts.append(f"--- tool call {i}: {c['name']}({args}) ---\n{c['output']}")
    return "\n\n".join(parts)


def user_message(row: dict, case: Case) -> str:
    r = row["ranking"]
    return (
        f"EVIDENCE\n\n{evidence_text(row, case)}\n\n"
        f"DIAGNOSIS\n\nRanking: 1. {r[0]}  2. {r[1]}  3. {r[2]}\n"
        f"Confidence in first choice: {row['confidence']}\n\n"
        f"Justification:\n{row['justification']}"
    )


def summarize(g: Grading) -> dict:
    n = len(g.claims)
    counts = {v: sum(c.verdict == v for c in g.claims) for v in ("supported", "contradicted", "not_in_evidence")}
    return dict(
        n_claims=n,
        **counts,
        grounded=n > 0 and counts["contradicted"] == 0 and counts["not_in_evidence"] == 0,
        ranking_follows=g.ranking_follows,
    )
