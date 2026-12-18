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
| `twin+guide`, `twin+desc`, `twin+both` | Error-guided fixes to `twin`, added after the main runs; see below. |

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
uv run python run.py stats --set test                          # CIs over windows, paired tests
uv run python run.py severity --misses                          # accuracy by fault severity
uv run python run.py baselines --set fresh                      # second test set, see below
uv run python run.py diagnose --set fresh --condition twin+both --repeats 3
uv run python run.py judge --judges opus,gemini --repeat 0      # grounding
uv run python run.py judge-report
```

`ANTHROPIC_API_KEY` goes in `.env`, or use `ant auth login`. `diagnose` can be resumed: it appends to `results/diagnose.jsonl` and skips any (case, condition, model, repeat) already there. The dev set (5 windows per state) is for tuning; the test set (15 per state, 105 windows) is not used for tuning. A second test set of the same size (`--set fresh`, seed 2029) was drawn after the error-guided fixes below, to check them on windows nobody had looked at.

## Results

December 2026. Sonnet 5.5 and Haiku 5.5 with adaptive thinking at effort `medium`, 105 test windows, 3 runs per condition and model. Top-1 is the share of windows where the true state is ranked first, top-2 where it is in the first two. Both are balanced across the seven states. ± is the standard deviation across runs; it only says how much the model varies on the same windows. The sampling uncertainty from which windows were drawn is much larger: with 15 windows per state, a 95% confidence interval spans about ±5 points (see [How firm the results are](#how-firm-the-results-are)). "Stable" counts the windows that got the same first choice in all 3 runs.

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
- **A signature table in the prompt adds nothing measurable.** `twin+rules` scores one window higher than `twin` with Sonnet and the same with Haiku (paired difference +1.0 point, 95% CI −1.9 to +3.8), and within one window on the fresh test set too. It does make Sonnet fully consistent: the same first choice in all 3 runs on every window.
- **The tools matter more than the model.** Haiku 5.5, at a twentieth of Sonnet's price per token, is within 3 points of Sonnet with the twin and within 1 point with statistics only. Haiku makes more tool calls (3.6 against 2.4 per diagnosis) and, with statistics only, flags 4% of normal windows as faults, which Sonnet never does. Without tools Haiku scores higher than Sonnet. Both are far from usable there.
- **No labels needed.** The `twin` agent beats the supervised classifier even when the classifier gets 60 labeled windows per state.
- **The agent ties or beats the rule table, depending on the windows.** On this test set the best agent scores two windows above the rules, within noise. On the fresh test set Sonnet `twin` beats the rules by 7.3 points (p = 0.04), mostly because the rules call 10 of 15 normal windows faulty there. They fail differently. The rules raise false alarms on normal windows. The agent never does with the twin, but it calls the mildest faults normal: all but one `twin` miss in the first Sonnet run had severity 0.13 or below. The agent's clearest advantage is a written justification citing the evidence; the accuracy edge is small and set-dependent.
- **The errors run the opposite way from the paper's.** On the Tennessee Eastman benchmark, the paper's agent recognized normal operation only 27% of the time. Here normal is recognized every time with the twin, and the remaining errors are faults below the noise floor and cavitation mistaken for a clogged strainer.
- **Confidence carries some signal.** For Sonnet with the twin, stated confidence averages 0.79 on right answers and 0.64 on wrong ones.

The full set of 2,520 diagnoses cost about $16.50 on Sonnet 5.5 and $1.40 on Haiku 5.5.

### Fixing the cavitation errors (error-guided, not zero-shot)

With the twin, every cavitation window at severity 0.10 or below was called a clogged strainer in all three runs, while every one at 0.13 or above was right. The evidence was there. On those windows, the tools flagged vibration as SEVERE INCREASE (VT-101 z = +4.4 to +10.9), while every clogged-strainer window had vibration within ±2.2, and the rule baseline got all five right. The agent saw the flag and dismissed it: "Vibration is only slightly high (+0.18 mm/s) … VT-101 isn't erratic." The cavitation description had said vibration is "high and erratic", and low-severity cavitation in the simulator raises vibration steadily.

Two fixes were written after seeing these test errors, checked on the dev set, then run on the test set (Sonnet 5.5, 3 runs each):

| Condition | Change from `twin` | Dev top-1 | Test top-1 | Cavitation | PT-101 drift |
|---|---|---|---|---|---|
| `twin` | — | 34 / 35 | 90.5% ± 0.8 | 67% | 89% |
| `twin+guide` | One line of guidance: a flagged reading is evidence even when its absolute change looks small | 33 / 35 | 92.1% ± 0.4 | 69% | 98% |
| `twin+desc` | Cavitation: vibration is raised but steady while incipient, erratic only once developed. Clogged strainer: raised vibration argues against it. | 35 / 35 | 95.9% ± 0.4 | 100% | 91% |
| `twin+both` | Both changes | 35 / 35 | **96.8% ± 0.4** | 100% | 98% |

- **The description edit fixes the confusion completely.** All 15 cavitation→strainer errors are gone, with no new error of any kind. The remaining misses are clogged strainers and drifts at the noise floor, called normal.
- **The general guidance line fixes a different error.** It doesn't touch cavitation, but it cuts PT-101 drift called normal from 5 to 1. A drift's flagged residuals are small in psi, so this fits the failure the line describes: dismissing a flagged reading because it is small.
- **The two fixes add up.** Together they reach 96.8%. Only 10 of 315 diagnoses are wrong: 9 are three clogged-strainer windows at severity 0.08–0.13, where suction pressure is within one standard deviation of normal (PT-100 |z| < 1), and 1 is a mild PT-101 drift. Each is called normal, which is probably as far as this evidence goes.
- **The fixes carry over to Haiku 5.5, and close the gap between the models.** With `twin+both`, Haiku goes from 87.6% to 96.8% ± 0.4, the same score as Sonnet, with the same 10 errors on the same windows. Its 19 cavitation-called-strainer errors and 8 drifts called normal all go. Haiku's run cost $0.39.
- **With both fixes, the agent clearly passes the rule table** (96.8% against 89.5%), but only after fixes guided by test errors. The fresh test set below confirms the gap on unseen windows. The paper reports its own error-guided rules separately for the same reason (97.1% on PRONTO).
- **The dev check is weak.** The dev set has only two low-severity cavitation windows.

The fixes cost about $12 on Sonnet and $0.39 on Haiku.

### How firm the results are

Three checks, added after the fixes: window-level statistics, a fresh test set, and accuracy by fault severity.

**Uncertainty over windows.** `run.py stats` resamples windows with replacement within each state (10,000 draws) to give a 95% interval for balanced top-1, and compares two conditions on the same windows: a paired bootstrap difference, and McNemar's exact test on each window's majority vote. On the original test set:

| Comparison, same 105 windows | Sonnet 5.5 | Haiku 5.5 |
|---|---|---|
| `stats` − `raw` | +29.8 (+22.9 to +36.5), p < 0.001 | +22.2 (+14.9 to +29.5), p < 0.001 |
| `twin` − `stats` | +12.7 (+7.0 to +18.4), p < 0.001 | +10.8 (+5.7 to +16.2), p = 0.013 |
| `twin+rules` − `twin` | +1.0 (−1.9 to +3.8), p = 1.0 | 0.0 (−1.9 to +1.9), p = 0.5 |
| `twin` − rules | +1.0 (−5.1 to +7.3), p = 1.0 | −1.9 (−7.6 to +4.4), p = 0.63 |
| `twin+both` − `twin` | +6.3 (+2.9 to +10.5), p = 0.016 | +9.2 (+4.8 to +14.0), p = 0.001 |

Points of balanced top-1, 95% bootstrap interval, McNemar p. The step from raw data to statistics to the twin is solid. The signature table and the agent-versus-rules gap are not distinguishable from zero. Sonnet's lead over Haiku with the twin (+2.9, interval +0.6 to +5.7) rests on 4 windows (p = 0.13), so it is suggestive at most.

**A fresh test set.** The fixes were written after seeing test-set errors, so the test set flatters them. A second test set was drawn from a new seed (2029), same size and severity range, and run without looking at its windows first:

| Fresh test set, 3 runs | Sonnet 5.5 top-1 | Haiku 5.5 top-1 | Cavitation (S / H) | Clogged strainer (S / H) |
|---|---|---|---|---|
| Rules | 87.6% (82.9–92.4) | | 100% | 87% |
| `twin` | 94.9% (90.8–98.4) | 91.7% (87.0–96.2) | 84% / 67% | 87% / 87% |
| `twin+rules` | 94.3% (89.5–98.1) | 92.4% (87.9–96.5) | 80% / 67% | 87% / 87% |
| `twin+both` | **98.1%** (95.2–100) | **97.5%** (94.6–100) | 100% / 100% | 87% / 87% |

- **The fixes hold on unseen windows.** Cavitation was again the twin's main error, and `twin+both` got every cavitation window right on both models, without breaking any window `twin` had right. The gain is +3.2 points on Sonnet (interval +0.3 to +6.3; only 3 windows differ, p = 0.25) and +5.7 on Haiku (p = 0.03). Sonnet's plain `twin` simply made fewer cavitation errors on these windows.
- **`twin+both` beats the rule table on both test sets,** by 7 to 10 points (p ≤ 0.008 everywhere).
- **The floor is the same.** Every condition, rules included, misses the same faintest clogged strainers.
- **One test set is not enough for a single headline number.** Sonnet `twin` scores 90.5% on the first set and 94.9% on the second; the rules go the other way, 89.5% to 87.6%. Differences of a few points between conditions on one set of 105 windows should be read with the intervals above.

**Accuracy by fault severity.** `run.py severity` pools the fault windows of both test sets (180 windows) and bins them by severity. Share of windows with the right fault ranked first:

| Severity (windows) | 0.05–0.10 (25) | 0.10–0.15 (15) | 0.15–0.20 (22) | 0.20–0.30 (48) | 0.30–0.50 (70) |
|---|---|---|---|---|---|
| Rules | 72% | 87% | 100% | 100% | 100% |
| Sonnet `twin` | 56% | 73% | 100% | 99% | 100% |
| Sonnet `twin+both` | **87%** | **87%** | 100% | 100% | 100% |
| Haiku `twin` | 47% | 64% | 89% | 99% | 100% |
| Haiku `twin+both` | 84% | 87% | 100% | 100% | 100% |

- **Above 0.15 the twin conditions are essentially perfect; every difference between them lies below.** There, plain `twin` falls 16 points behind the rules.
- **Plain `twin` loses those windows by naming the wrong fault, not by missing it.** In the lowest bin Sonnet `twin` calls 77% of windows faulty but names the right fault in only 56%, mostly cavitation called a clogged strainer.
- **`twin+both` never names the wrong fault.** In every bin its share of faults detected equals its top-1: each miss is a fault called normal. The rules instead misname drifts and, on the fresh set, flag normal windows as faults.
- **The remaining misses are the limit of the evidence.** Five of Sonnet `twin+both`'s six missed windows are clogged strainers at severity 0.13 or below, and the rules miss all five too. Only one miss, a drift at 0.08, is the agent's alone.
- **Without physics, size does not help enough.** On the original test set, at severity 0.30–0.50 `stats` still scores only 94% and `raw` 63–68%. Their misses are drifts and throttled valves, which statistics do not show however large they are.

The fresh-set runs cost about $10.50: $9.30 on Sonnet and $1.20 on Haiku.

### Grounding of the justifications

[plantrca/judge.py](plantrca/judge.py) checks whether each justification is backed by the evidence the agent saw. Two judges, Opus 5.5 and Gemini 3.8 Flash, get the same prompt. Each judge sees the agent's tool outputs, or for `raw` the data table and the reference values the agent was given. It never sees the true state, the model or the condition. The judge splits the justification into factual claims about the data and grades each one as supported, contradicted, or not in the evidence. A justification counts as grounded only if every claim is supported. The judge also records whether the evidence, taken as true, favours the agent's first choice over its second.

All 840 first-run diagnoses of the four main conditions, and the 210 of `twin+both`, were graded by both judges. For `twin+both` the judge reads the revised state descriptions the agent was given. Share of justifications graded as grounded:

| Condition | Sonnet, Opus judge | Sonnet, Gemini judge | Haiku, Opus judge | Haiku, Gemini judge |
|---|---|---|---|---|
| `raw` | 78% | 90% | 63% | 93% |
| `stats` | 84% | 95% | 66% | 90% |
| `twin` | 79% | 91% | 66% | 93% |
| `twin+rules` | 90% | 96% | 66% | 90% |
| `twin+both` | 92% | 97% | 66% | 92% |

- **The judges disagree, and Opus is closer to right.** They agree on grounding for 81% of diagnoses. In 158 of the 160 disagreements, Opus finds a problem that Gemini misses. In a hand check of 14 of those cases, 10 were real misreads, 3 were pedantic (for example "sigma" used loosely for a threshold score) and 1 was arguable.
- **A misread usually means treating a flagged reading as normal.** For example, the justification says "the pump differential is essentially normal" when the tool flagged it ABNORMAL LOW, or says "the only strong anomaly" when a second tag was flagged SEVERE DECREASE.
- **Haiku's accuracy hides weaker justifications.** With tools, Haiku is within 3 points of Sonnet on accuracy, but only 66% of its justifications are grounded, against 84% for Sonnet (by the Opus judge). Haiku's justifications make almost twice as many claims (15.9 against 8.9) and get more of them wrong.
- **With the twin, an ungrounded justification is a warning sign.** In the `twin` and `twin+rules` conditions, 30% of diagnoses with an ungrounded justification were wrong, against 5% of those with a grounded one. With raw data or statistics only, grounding does not predict accuracy.
- **The fixes made Sonnet's justifications more grounded, but not Haiku's.** With `twin+both`, Sonnet's grounded share rises from 79% to 92% by the Opus judge: on the same windows, 20 justifications became grounded and 6 stopped being (p = 0.009), and contradicted claims fall from 0.22 to 0.06 per justification. That fits the guidance line, which targets the commonest misread, treating a flagged reading as normal. Haiku stays at 66% (16 windows each way). With both fixes the models are equally accurate (96.8%), so the gap between them is now in the reasoning, not the answers.
- **The judges are mostly stable.** Re-grading 56 diagnoses a second time, Gemini gave the same grounding verdict every time and Opus 93% of the time.

Grading cost about $47: $39 for Opus and $8 for Gemini. Grading `twin+both` cost $11. A first pass that gave the judge the original state descriptions, and so marked correct incipient-cavitation calls as not following from the evidence, was discarded; it cost another $11.

## Real data: PRONTO

[plantrca/pronto.py](plantrca/pronto.py) runs the same agent loop on PRONTO (Stief et al., CC BY 4.0), the real multiphase flow rig on which the paper reports 90.8% top-1. Air and water are mixed, sent up a riser and separated again, with four seeded faults: air blockage, air leakage, diverted flow and slugging.

**What matches the paper:**
- The steady-state segments, taken from the paper's code and cited in `pronto.py` as data annotations.
- The 11 signals.
- Non-overlapping 60-second windows.
- Operating regimes matched on air and water flow, within the paper's tolerances.
- A test set of 21 windows per state, 105 in all.

**What is independent of the paper:**
- All code.
- The random split, so the test windows come from the same pool but are not the paper's exact windows.
- The facility and state descriptions in the prompt, written from the dataset's technical report.

PRONTO has no simple physics model, so the agent gets the statistical tools only. The closest paper number is 89.5%, from its run without the autoencoder.

**One disclosure:** after one test window had been printed, three state descriptions were cut back to what the report states. Two of them claimed pressure effects I had inferred myself, and the third guessed where diverted flow would show. Nothing else was changed after seeing test data.

| Condition | Sonnet 5.5 top-1 | Sonnet top-2 | Haiku 5.5 top-1 | Haiku top-2 | Paper (DeepSeek-V4.1-Flash) |
|---|---|---|---|---|---|
| Statistical tools | 73.7% ± 0.4 | 78.1% | 69.2% ± 1.6 | 85.4% | 89.5% without autoencoder, 90.8% with |
| No tools | 40.3% ± 1.2 | 65.7% | 40.6% ± 0.4 | 59.7% | 28.3% |
| Statistical tools + station's severity line (`stats+guide`) | 73.0% ± 0.4 | 76.2% | 68.9% ± 2.4 | 84.1% | — |
| Statistical tools, the paper's state descriptions (local run, see below) | **84.8% ± 0.0** | 88.6% | 78.7% ± 0.9 | 86.3% | — |

The paper's no-tools baseline was set up differently: it gave the model the dataset's technical report and asked for a single answer.

Per-state top-1 with tools, Sonnet 5.5: normal 75%, air blockage 86%, air leakage 60%, diverted flow 48%, slugging 100%.

- **The tools still carry the method on real data.** They add 33 points over the raw table with Sonnet and 29 with Haiku (95% intervals over windows +24 to +42 and +20 to +38).
- **This reimplementation comes in 16 points below the paper.** The paper's 89.5% is outside the 95% interval for Sonnet (66% to 81%), so this is not sampling noise. Two confusions account for most of the gap. Diverted flow is called air leakage in 32 of 63 Sonnet diagnoses: the technical report says diverted flow is hard to see at the riser top, and the agent reads its small signature as a leak. Air leakage is called air blockage in 17. Most of the gap turns out to be the state descriptions; see below.
- **Normal is missed only where the faults were run.** Every normal window at the eight other setpoints was diagnosed correctly. At the two setpoints shared with the fault tests (120 Sm3/h with 0.1 kg/s, and 150 Sm3/h with 0.5 kg/s), only 14 of 30 were. Those normal windows come from different test days, so day-to-day differences may look like faults against the pooled reference.
- **Slugging is easy for the agent here, as in the paper's setup.** Slugging happens at low air flows with no recorded normal operation, so the setpoint tool reports no normal reference. The slugging description says slugging occurs outside the recorded normal setpoints.
- **Sonnet's second choices are weak on real data:** its top-2 is only 4 points above its top-1, against 8 for the paper's agent.
- **The station's severity fix does not carry over.** `stats+guide` adds the one piece of `twin+both` that applies here unchanged: the line telling the agent not to discount a flagged reading because it is small. The cavitation and strainer descriptions have no PRONTO counterpart, and PRONTO's descriptions were not tuned on its errors, since there is no PRONTO dev set. Accuracy stays flat (Sonnet 73.7% → 73.0%, paired difference −0.6, 95% interval −3.5 to +1.9; Haiku 69.2% → 68.9%), but the errors move. Normal drops from 75% to 67% on Sonnet and from 70% to 56% on Haiku, while the faults gain a few points each. On the station the error was dismissing small flagged readings. Here it is telling two faults apart, and trusting the flags more mostly makes normal windows look faulty. The fix was specific to the station's error.

**Most of the gap is the state descriptions.** The same code was run with the paper's descriptions in place of mine: its sections on variable types, controller behavior and the five states, with its tag names mapped to these, and its autoencoder instructions left out. The facility section, tools, guidance and workflow were unchanged. Because the paper's prompt is under a noncommercial license, this ran locally and its text is not in this repository; the scripts that build and run it are kept out of git.

| PRONTO, 3 runs | Top-1 | Normal | Air blockage | Air leakage | Diverted flow | Slugging |
|---|---|---|---|---|---|---|
| Sonnet 5.5, my descriptions | 73.7% | 75% | 86% | 60% | 48% | 100% |
| Sonnet 5.5, paper's descriptions | **84.8%** | 89% | 86% | 52% | **97%** | 100% |
| Haiku 5.5, my descriptions | 69.2% | 70% | 84% | 56% | 48% | 89% |
| Haiku 5.5, paper's descriptions | **78.7%** | 76% | 86% | 52% | **81%** | 98% |

- **The paper's descriptions add 11 points on Sonnet and 10 on Haiku** (paired differences +11.1, 95% interval +5.7 to +16.5, and +9.5, +5.4 to +13.7; p = 0.002 each). Sonnet is right on 13 windows it got wrong before and wrong on 1 it got right. The paper's 89.5% is now inside Sonnet's interval (78.7% to 90.5%), so the remaining 5 points are not distinguishable from noise.
- **Diverted flow accounts for almost all of it.** Diverted flow called air leakage falls from 32 to 2 on Sonnet. The paper's description says diverted flow shifts the two upstream pressures, the air delivery pressure and the mixing-zone pressure, while the separators stay normal. Mine, kept to the technical report, said the change shows only near the riser base and is small in 1 Hz data. The upstream shift is there in the data, and it is readable.
- **Air leakage does not improve** (60% to 52%) and is still mostly called air blockage. The paper's descriptions predict opposite movements of the air delivery pressure for the two faults, but that does not separate them in these windows.
- **The tools carry over to real data; much of the paper's advantage is in its prompt.** The paper's descriptions predict a direction for most tags under each fault. They read as written by people who knew how these faults show in this rig's data, while mine were limited to what the technical report states. A description of that quality is plant knowledge that someone has to write down, and the method depends on it.

To run it, put the three CSVs (`data/PRONTO/Testday{2,3,4}_merged.csv` in the paper's repository) in `data/pronto/`, then:

```bash
uv run python run.py pronto --condition stats --repeats 3
uv run python run.py pronto --condition raw --model claude-haiku-5-5 --repeats 3
uv run python run.py pronto --condition stats+guide --repeats 3
uv run python run.py pronto-report
uv run python run.py stats --set pronto
```

The PRONTO runs cost about $7.10 for 1,260 diagnoses, plus $3.50 for the 630 `stats+guide` diagnoses.

## Caveats

- The same person wrote the simulator and the state descriptions the agent reads, so the descriptions fit the simulated faults better than they would fit a real plant. The PRONTO check above is the real-data counterpart: there the same tools reach 74% with descriptions written from the technical report, and 85% with the paper's.
- The rule baseline was corrected once after seeing test-set errors: drift and wear are now told apart by the sign of the valve residual. Later tuning uses the dev set only. The fresh test set checks both the rules and the agent fixes on windows drawn afterwards.
- Each test set has 15 windows per state, so a 95% interval on one condition spans about ±5 points. Single-set gaps of a few points are within that.
- The grounding grades come from LLM judges that disagree on about one diagnosis in five. Only a small sample was checked by hand.
- An earlier version required a "thought" field on every tool call, documenting the agent's reasoning. Sonnet 5.5 refused those requests as reasoning extraction, so the field was removed.

## License

MIT, see [LICENSE](LICENSE). This covers the code in this repository only, not the AgentRCA reference code, which has its own license.
