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

import hashlib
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


def window_name(case_id: str) -> str:
    """The name the agent sees for a window. Case ids carry the true state (T-cavitation-05),
    so the agent gets an opaque name instead; results keep the real id."""
    return "W-" + hashlib.sha256(case_id.encode()).hexdigest()[:8]


def user_message(case: Case, condition: str) -> str:
    if condition == "raw":
        return f"Window {window_name(case.id)}. FIC-101 setpoint {case.setpoint:.0f} gpm.\n\n{raw_trend(case.window)}"
    return f"Diagnose window {window_name(case.id)}: one hour of one-minute data from the PT-101 booster station. Use your tools."


def diagnose(case: Case, twin: Twin, condition: str, usage: llm.Usage, model: str = llm.AGENT_MODEL, repeat: int = 0, effort: str = "medium") -> Result:
    """The booster station. pronto.diagnose is the same loop on the PRONTO facility."""
    res = Result(case.id, case.state, case.severity, condition, model, repeat)
    box = Toolbox(twin, case.window, case.setpoint)
    if condition == "raw":
        tools = [SUBMIT]
    else:
        tools = [EVIDENCE_TOOLS[n] for n in CONDITION_TOOLS[condition]] + [SUBMIT]
    return run_loop(res, system_prompt(condition), user_message(case, condition), tools, CONDITION_TOOLS[condition], box, STATES, usage, model, effort)


class _Calls:
    """Runs one model's tool calls against the toolbox, with the same budget and checks for every provider."""

    def __init__(self, res: Result, allowed: list[str], box, states):
        self.res, self.allowed, self.box, self.states = res, allowed, box, states
        self.evidence_calls = 0
        self.done = False

    def run(self, name: str, args) -> tuple[str, bool]:
        """(tool output, is_error)."""
        args = args if isinstance(args, dict) else {}
        res = self.res
        if name == "submit_diagnosis":
            err = _check_ranking(args.get("ranking"), self.states)
            if err:
                return err, True
            res.ranking = list(args["ranking"])
            c = args.get("confidence")
            res.confidence = float(c) if isinstance(c, (int, float)) else None
            res.justification = str(args.get("justification", ""))
            self.done = True
            return "Diagnosis recorded.", False
        if name not in self.allowed:
            return f"Unknown tool {name}.", True
        if self.evidence_calls >= MAX_EVIDENCE_CALLS:
            return "Tool budget used up (10 calls). Call submit_diagnosis now.", True
        self.evidence_calls += 1
        out = self.box.call(name, args)
        res.calls.append({"name": name, "input": args, "output": out})
        return out, False


NUDGE = "Call submit_diagnosis now with your ranking."


def run_loop(res: Result, system: str, user: str, tools: list[dict], allowed: list[str], box, states, usage: llm.Usage, model: str, effort: str) -> Result:
    """The tool-use loop shared by every plant. box.call(name, args) runs an evidence tool."""
    t0 = time.time()
    calls = _Calls(res, allowed, box, states)
    (_loop_gemini if model.startswith("gemini") else _loop_claude)(res, system, user, tools, calls, usage, model, effort)
    if not res.ranking and res.error is None:
        res.error = "no diagnosis submitted"
    res.seconds = round(time.time() - t0, 1)
    return res


def _loop_claude(res, system, user, tools, calls, usage, model, effort) -> None:
    messages: list[dict] = [{"role": "user", "content": user}]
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
            return
        usage.add_claude(r)
        if r.stop_reason == "refusal":
            res.error = f"refusal: {r.stop_details}"
            return
        messages.append({"role": "assistant", "content": r.content})
        uses = [b for b in r.content if b.type == "tool_use"]
        if not uses:
            if nudges >= 2:
                res.error = "no diagnosis submitted"
                return
            nudges += 1
            messages.append({"role": "user", "content": NUDGE})
            continue
        results = []
        for b in uses:
            out, err = calls.run(b.name, b.input)
            results.append({"type": "tool_result", "tool_use_id": b.id, "content": out, **({"is_error": True} if err else {})})
        if calls.done:
            return
        messages.append({"role": "user", "content": results})
    res.error = "turn limit"


def _loop_gemini(res, system, user, tools, calls, usage, model, effort) -> None:
    """The same loop on Gemini: same prompt, tools, budget and checks; thinking level set from effort.

    The model's full turn (thought signatures included) goes back into the history, as the
    API requires for multi-turn function calling with thinking.
    """
    from google.genai import types

    decls = [types.FunctionDeclaration(name=t["name"], description=t["description"], parameters_json_schema=t["input_schema"]) for t in tools]
    config = types.GenerateContentConfig(
        system_instruction=system,
        tools=[types.Tool(function_declarations=decls)],
        tool_config=types.ToolConfig(function_calling_config=types.FunctionCallingConfig(mode="VALIDATED")),
        automatic_function_calling=types.AutomaticFunctionCallingConfig(disable=True),
        thinking_config=types.ThinkingConfig(thinking_level=effort.upper()),
        max_output_tokens=16000,
    )
    contents = [types.Content(role="user", parts=[types.Part(text=user)])]
    nudges = 0
    for _ in range(MAX_TURNS):
        try:
            r = llm.gemini().models.generate_content(model=model, contents=contents, config=config)
        except Exception as e:  # recorded, the batch carries on
            res.error = f"{type(e).__name__}: {e}"
            return
        m = r.usage_metadata
        if m is not None:
            usage.add(model, m.prompt_token_count or 0, (m.candidates_token_count or 0) + (m.thoughts_token_count or 0))
        cand = r.candidates[0] if r.candidates else None
        if cand is None or cand.content is None:
            res.error = f"no content: {getattr(cand, 'finish_reason', None) or r.prompt_feedback}"
            return
        contents.append(cand.content)
        uses = [p.function_call for p in cand.content.parts or [] if p.function_call]
        if not uses:
            if nudges >= 2:
                res.error = "no diagnosis submitted"
                return
            nudges += 1
            contents.append(types.Content(role="user", parts=[types.Part(text=NUDGE)]))
            continue
        parts = []
        for fc in uses:
            out, err = calls.run(fc.name, dict(fc.args or {}))
            parts.append(types.Part.from_function_response(name=fc.name, response={"error" if err else "output": out}))
        if calls.done:
            return
        contents.append(types.Content(role="user", parts=parts))
    res.error = "turn limit"
