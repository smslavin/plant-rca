# plant-rca

A small, standalone replication of **AgentRCA** (Wei & Fink, [arXiv 2607.22385](https://arxiv.org/abs/2607.22385)) on a simulated water booster station. AgentRCA does root-cause diagnosis with an LLM agent: it builds a "digital twin" of normal operation from historical data, gives the agent tools that compare a suspect window against that twin, and has the agent return a ranked top-3 list of candidate causes.

The questions here:

1. **Does the method carry over to a plant with known physics?** Here the station's pump curve, valve and motor relations take the place of the paper's learned autoencoder.
2. **What does each part of the twin contribute?** The agent is run with no tools, with statistics only, and with statistics plus physics.
3. **Does the agent beat a non-LLM baseline that gets the same evidence?**

This is a reimplementation from the paper's description, not a fork. The paper's [code](https://github.com/AmauryWEI/agentrca) is licensed PolyForm Noncommercial and none of it is copied here.

## The station

[plantrca/station.py](plantrca/station.py) simulates the PT-101 booster station from the other plant-* experiments: booster pump P-101, discharge transmitter PT-101, flow control valve FCV-101 under a flow controller, isolation valve XV-101, and reservoir LT-200. A test window is 60 one-minute samples of nine tags:

| Tag | Measures |
|---|---|
| PT-100 / PT-101 / PT-102 | Suction, discharge and header pressure |
| FT-101 | Flow |
| FCV-101 | Control valve position |
| JT-101 | Motor current |
| VT-101 | Pump vibration |
| LT-200 | Reservoir level |
| TT-AMB | Ambient temperature |

The flow setpoint is 1100 gpm in summer (day of year 90–272) and 1200 gpm otherwise, so the twin has to match each window to its operating regime. That matching is the part the paper's ablation found mattered most.

Seven states are diagnosed: `normal`, `pt101_drift` (transmitter reads low as the rack heats up), `impeller_wear`, `cavitation`, `clogged_strainer`, `xv101_throttled` and `motor_bearing_fault`. Each fault has a severity between 0.05 and 0.5. At the paper's usual range of 0.25–1.0, every condition scored close to 100% on the dev set, so the task told the conditions apart only at lower severities.

## The twin and the tools

[plantrca/twin.py](plantrca/twin.py) is fitted on a simulated normal year (8,760 hourly windows). Every 4th week is held out for calibration, and all thresholds are set on that held-out data.

- **Per-regime statistics**, as in the paper. Each regime stores the mean and noise of every tag, the tag-pair correlations, and the temporal features (range, slope, lag-1 autocorrelation).
- **Physics residuals**, in place of the paper's Conv1D autoencoder. Five relations are fitted by least squares: pump head versus flow, suction, motor power, valve flow versus position, and vibration. A residual is scored against the 99th percentile of normal residuals.

[plantrca/tools.py](plantrca/tools.py) gives the agent these tools, closely following the paper's:

- `get_system_setpoints`
- `get_sensor_statistics`, which tags |z| > 3 as a severe increase or decrease and flags extreme noise
- `get_sensor_correlations`
- `get_temporal_signatures`
- `get_physics_residuals`, which is new here
- `submit_diagnosis`, which takes a top-3 ranking, a confidence and a justification

The agent may make at most 10 evidence calls. [plantrca/prompt.py](plantrca/prompt.py) describes each state the way the paper's template does: its physics, its expected signature, and how the controller reacts.

## Conditions

| Condition | What the agent sees |
|---|---|
| `raw` | The 60-sample window as a table. No tools. |
| `stats` | The statistical tools only. This is the paper's toolset without the autoencoder. |
| `twin` | The statistical tools plus physics residuals. |
| `twin+rules` | As `twin`, plus a signature table in the prompt that maps residual patterns to states. |

There are two non-LLM baselines:
- **Rules**, which ranks states by hand-written scores computed from the same physics and statistics evidence.
- **Supervised**, a gradient-boosted classifier trained on 1 to 60 labeled windows per state (5 seeds each), to show how many labels it takes to match the label-free agent.

## Running it

```bash
uv sync
uv run pytest -q
uv run python run.py baselines                                   # rules + supervised, no LLM
uv run python run.py diagnose --condition twin --limit 7 --set dev
uv run python run.py diagnose --condition twin --repeats 3       # full test set
uv run python run.py diagnose --condition twin --model claude-haiku-5-5 --repeats 3
uv run python run.py report
```

`ANTHROPIC_API_KEY` goes in `.env`, or use `ant auth login`. `diagnose` can be resumed: it appends to `results/diagnose.jsonl` and skips any (case, condition, model, repeat) already there. The dev set (5 windows per state) is for tuning; the test set (15 per state, 105 windows) is not used for tuning.

## Results

December 2026. Sonnet 5.5 and Haiku 5.5 with adaptive thinking at effort `medium`, 105 test windows, 3 runs per condition and model. Top-1 is the share of windows where the true state is ranked first, top-2 where it is in the first two. Both are balanced across the seven states. ± is the standard deviation across runs. "Stable" counts the windows that got the same first choice in all 3 runs.

| Condition | Sonnet top-1 | Sonnet top-2 | Sonnet stable | Haiku top-1 | Haiku top-2 | Haiku stable |
|---|---|---|---|---|---|---|
| `raw` | 47.9% ± 1.6 | 92.7% | 85 / 105 | 54.6% ± 2.5 | 95.2% | 76 / 105 |
| `stats` | 77.8% ± 0.9 | 100% | 100 / 105 | 76.8% ± 0.4 | 100% | 99 / 105 |
| `twin` | 90.5% ± 0.8 | 100% | 103 / 105 | 87.6% ± 0.0 | 100% | 100 / 105 |
| `twin+rules` | **91.4% ± 0.0** | 100% | 105 / 105 | 87.6% ± 0.8 | 99.7% | 100 / 105 |

| Baseline, no LLM | Top-1 | Top-2 |
|---|---|---|
| Rules | 89.5% | 96.2% |
| Supervised, 5 labels per state | 55.0% | 72.4% |
| Supervised, 20 labels per state | 74.5% | 87.6% |
| Supervised, 60 labels per state | 84.8% | 94.3% |

Per-state top-1, Sonnet 5.5:

| State | `raw` | `stats` | `twin` | `twin+rules` |
|---|---|---|---|---|
| normal | 100% | 100% | 100% | 100% |
| pt101_drift | 33% | 47% | 89% | 93% |
| impeller_wear | 24% | 91% | 100% | 100% |
| cavitation | 24% | 76% | 67% | 67% |
| clogged_strainer | 40% | 73% | 78% | 80% |
| xv101_throttled | 47% | 58% | 100% | 100% |
| motor_bearing_fault | 67% | 100% | 100% | 100% |

- **Each part of the twin adds accuracy.** Statistics add 30 points over raw data and physics adds 13 more. Both gaps are many times the run-to-run spread.
- **Physics helps most on faults that statistics barely show.** These are a drifting transmitter and a partly closed isolation valve. In both, one reading disagrees with the pump curve while every tag still looks close to normal on its own.
- **A signature table in the prompt adds almost nothing.** `twin+rules` scores one window higher than `twin` with Sonnet and the same with Haiku. It does make Sonnet fully consistent: the same first choice in all 3 runs on every window.
- **The tools matter more than the model.** Haiku 5.5, at a twentieth of Sonnet's price per token, is within 3 points of Sonnet with the twin and within 1 point with statistics only. Haiku makes more tool calls (3.6 against 2.4 per diagnosis) and, with statistics only, flags 4% of normal windows as faults, which Sonnet never does. Without tools Haiku scores higher than Sonnet. Both are far from usable there.
- **No labels needed.** The `twin` agent beats the supervised classifier even when the classifier gets 60 labeled windows per state.
- **The agent ties the rule table.** Given the same evidence, the best agent scores two windows above the rules, within noise. They fail differently. The rules raise false alarms on normal windows. The agent never does with the twin, but it calls the mildest faults normal: all but one `twin` miss in the first Sonnet run had severity 0.13 or below. The agent's advantage is a written justification citing the evidence, not higher accuracy.
- **The errors run the opposite way from the paper's.** On the Tennessee Eastman benchmark, the paper's agent recognized normal operation only 27% of the time. Here normal is recognized every time with the twin, and the remaining errors are faults below the noise floor and cavitation mistaken for a clogged strainer.
- **Confidence carries some signal.** For Sonnet with the twin, stated confidence averages 0.79 on right answers and 0.64 on wrong ones.

The full set of 2,520 diagnoses cost about $16.50 on Sonnet 5.5 and $1.40 on Haiku 5.5.

### Caveats

- The same person wrote the simulator and the state descriptions the agent reads, so the descriptions fit the simulated faults better than they would fit a real plant. A check on the PRONTO multiphase-flow dataset, which is real data, is planned.
- The rule baseline was corrected once after seeing test-set errors: drift and wear are now told apart by the sign of the valve residual. Later tuning uses the dev set only.
- No justification has been graded for grounding yet. The plan is to add an LLM judge that checks each claim against the tool output.
- An earlier version required a "thought" field on every tool call, documenting the agent's reasoning. Sonnet 5.5 refused those requests as reasoning extraction, so the field was removed.

## License

MIT, see [LICENSE](LICENSE). This covers the code in this repository only, not the AgentRCA reference code, which has its own license.
