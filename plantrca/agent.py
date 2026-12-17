"""The diagnosis agent: a manual tool-use loop, one diagnosis per window.

As in the paper: a single agent, a closed set of candidate states, at most 10 evidence
tool calls, and a ranked answer. Differences: no `thought` parameter or written
hypothesis table (the paper's default protocol). Asking the model to write out its
reasoning on every call was refused under the API's reasoning_extraction category,
so the agent reasons internally (adaptive thinking) and the inspectable record is
the evidence-citing justification it submits. This is closest to the paper's
"unstructured" protocol (Sec. 3.3). Also:
the answer is the top three with a probability for the first (the paper outputs a
ranking only; the probability is for calibration), and Sonnet 5.5 runs at the API's
default sampling because it rejects a temperature setting (the paper used 1.0).

Refusals are recorded as failures, not retried on another model: a fallback would
change the model under test.
"""

from __future__ import annotations

import json
import time
from dataclasses import asdict, dataclass, field

from plantrca import llm
from plantrca.dataset import Case
from plantrca.prompt import system_prompt
from plantrca.station import STATES
from plantrca.tools import CONDITION_TOOLS, EVIDENCE_TOOLS, SUBMIT, Toolbox, raw_trend
from plantrca.twin import Twin

MAX_EVIDENCE_CALLS = 10
MAX_TURNS = 16


@dataclass
class Result:
    case: str
    state: str
    severity: float
    condition: str
    model: str
    repeat: int
    ranking: list[str] = field(default_factory=list)
    confidence: float | None = None
    justification: str = ""
    calls: list[dict] = field(default_factory=list)  # {name, input, output}
    error: str | None = None
    seconds: float = 0.0

    @property
    def top1(self) -> bool:
        return bool(self.ranking) and self.ranking[0] == self.state

    @property
    def top2(self) -> bool:
        return self.state in self.ranking[:2]

    def to_json(self) -> str:
        return json.dumps(asdict(self))


def _check_ranking(ranking, states=STATES) -> str | None:
    if not isinstance(ranking, list) or len(ranking) != 3:
        return "ranking must list exactly three states."
    if len(set(ranking)) != 3:
        return "ranking must list three distinct states."
    bad = [r for r in ranking if r not in states]
    if bad:
        return f"unknown states {bad}; use exactly: {', '.join(states)}."
    return None


def diagnose(case: Case, twin: Twin, condition: str, usage: llm.Usage, model: str = llm.AGENT_MODEL, repeat: int = 0, effort: str = "medium") -> Result:
    """The booster station. pronto.diagnose is the same loop on the PRONTO facility."""
    res = Result(case.id, case.state, case.severity, condition, model, repeat)
    box = Toolbox(twin, case.window, case.setpoint)
    if condition == "raw":
        tools = [SUBMIT]
        user = f"Window {case.id}. FIC-101 setpoint {case.setpoint:.0f} gpm.\n\n{raw_trend(case.window)}"
    else:
        tools = [EVIDENCE_TOOLS[n] for n in CONDITION_TOOLS[condition]] + [SUBMIT]
        user = f"Diagnose window {case.id}: one hour of one-minute data from the PT-101 booster station. Use your tools."
    return run_loop(res, system_prompt(condition), user, tools, CONDITION_TOOLS[condition], box, STATES, usage, model, effort)


def run_loop(res: Result, system: str, user: str, tools: list[dict], allowed: list[str], box, states, usage: llm.Usage, model: str, effort: str) -> Result:
    """The tool-use loop shared by every plant. box.call(name, args) runs an evidence tool."""
    t0 = time.time()
    messages: list[dict] = [{"role": "user", "content": user}]
    evidence_calls = 0
    nudges = 0

    for _ in range(MAX_TURNS):
        try:
            r = llm.claude().messages.create(
                model=model,
                max_tokens=16000,
                output_config={"effort": effort},
                system=system,
                tools=tools,
                tool_choice={"type": "auto"},
                cache_control={"type": "ephemeral"},
                messages=messages,
            )
        except Exception as e:  # recorded, the batch carries on
            res.error = f"{type(e).__name__}: {e}"
            break
        usage.add_claude(r)
        if r.stop_reason == "refusal":
            res.error = f"refusal: {r.stop_details}"
            break
        messages.append({"role": "assistant", "content": r.content})
        uses = [b for b in r.content if b.type == "tool_use"]
        if not uses:
            if nudges >= 2:
                res.error = "no diagnosis submitted"
                break
            nudges += 1
            messages.append({"role": "user", "content": "Call submit_diagnosis now with your ranking."})
            continue

        results = []
        done = False
        for b in uses:
            args = b.input if isinstance(b.input, dict) else {}
            if b.name == "submit_diagnosis":
                err = _check_ranking(args.get("ranking"), states)
                if err:
                    results.append({"type": "tool_result", "tool_use_id": b.id, "content": err, "is_error": True})
                    continue
                res.ranking = list(args["ranking"])
                c = args.get("confidence")
                res.confidence = float(c) if isinstance(c, (int, float)) else None
                res.justification = str(args.get("justification", ""))
                results.append({"type": "tool_result", "tool_use_id": b.id, "content": "Diagnosis recorded."})
                done = True
                continue
            if b.name not in allowed:
                results.append({"type": "tool_result", "tool_use_id": b.id, "content": f"Unknown tool {b.name}.", "is_error": True})
                continue
            if evidence_calls >= MAX_EVIDENCE_CALLS:
                out = "Tool budget used up (10 calls). Call submit_diagnosis now."
                results.append({"type": "tool_result", "tool_use_id": b.id, "content": out, "is_error": True})
                continue
            evidence_calls += 1
            out = box.call(b.name, args)
            res.calls.append({"name": b.name, "input": args, "output": out})
            results.append({"type": "tool_result", "tool_use_id": b.id, "content": out})
        if done:
            break
        messages.append({"role": "user", "content": results})
    else:
        res.error = "turn limit"

    if not res.ranking and res.error is None:
        res.error = "no diagnosis submitted"
    res.seconds = round(time.time() - t0, 1)
    return res
