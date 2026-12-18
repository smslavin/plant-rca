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
| `twin+both` | Error-guided fixes to `twin`, added after the first runs; see below. |

There are two non-LLM baselines:
- **Rules**, which ranks states by hand-written scores computed from the same physics and statistics evidence.
- **Supervised**, a gradient-boosted classifier trained on 1 to 60 labeled windows per state (5 seeds each), to show how many labels it takes to match the label-free agent.

## Running it

```bash
uv sync
uv run pytest -q
uv run python run.py baselines                                   # rules + supervised, no LLM
uv run python run.py diagnose --condition twin --limit 7 --set dev
uv run python run.py diagnose --condition twin                   # full test set, 1 run per window
uv run python run.py diagnose --condition twin --model claude-haiku-5-5
uv run python run.py diagnose --condition twin --model gemini-3.8-flash   # needs GEMINI_API_KEY
uv run python run.py report
uv run python run.py stats --set test                            # CIs over windows, paired tests
uv run python run.py severity --misses                           # accuracy by fault severity
uv run python run.py baselines --set fresh                       # second test set, see below
uv run python run.py diagnose --set fresh --condition twin+both
uv run python run.py judge --batch --judges opus,gemini --sample 0.25 --condition twin twin+both
uv run python run.py judge-report
```

`ANTHROPIC_API_KEY` goes in `.env`, or use `ant auth login`. `diagnose` can be resumed: it appends to `results/diagnose.jsonl` and skips any (case, condition, model, repeat) already there. The dev set (5 windows per state) is for tuning; the test set (15 per state, 105 windows) is not used for tuning. A second test set of the same size (`--set fresh`, seed 2029) was drawn after the error-guided fixes below, to check them on windows nobody had looked at.

## A correction: the first results leaked the answer

Every station result published here before 18 December 2026 was wrong. The agent's first message named the window by its case id, such as `T-pt101_drift-03`, which contains the true state. Some justifications said so outright: "The window name suggests pt101_drift, but the data show no drift, so it is ranked second." The agent now sees an opaque name (`W-3f9a1c2b`), and a test fails if any window's first message contains its id or a state name. The PRONTO results were not affected: their ids carry no label.

The leak inflated every station number, by 5 to 32 points. For example, Sonnet 5.5 `twin` went from 90.5% to 77.1%, and `raw` from 47.9% to 16.2%. It also reversed the main conclusion: the agent did not beat the rule baseline, at best it ties it. All station runs below are clean reruns, at one run per window instead of three (the three runs gave the same first choice on 96% of windows before). The leaked results are kept out of git, and the grounding grades were redone on the clean diagnoses.

## Results

December 2026, after the correction above. Sonnet 5.5 and Haiku 5.5 with adaptive thinking at effort `medium`, and Gemini 3.8 Flash at thinking level `medium` as a non-Claude check. 105 test windows, one run per condition and model. Top-1 is the share of windows where the true state is ranked first, top-2 where it is in the first two. Both are balanced across the seven states. With 15 windows per state, a 95% confidence interval spans about ±7 points (see [How firm the results are](#how-firm-the-results-are)).

| Condition | Sonnet top-1 | Sonnet top-2 | Haiku top-1 | Haiku top-2 | Gemini top-1 |
|---|---|---|---|---|---|
| `raw` | 16.2% | 50.5% | 26.7% | 59.0% | |
| `stats` | 62.9% | 91.4% | 66.7% | 91.4% | 68.6% |
| `twin` | 77.1% | 95.2% | 80.0% | 97.1% | 87.6% |
| `twin+rules` | 81.0% | 97.1% | 81.0% | 96.2% | |
| `twin+both` (error-guided, see below) | 84.8% | 97.1% | 89.5% | 96.2% | **93.3%** |

| Baseline, no LLM | Top-1 | Top-2 |
|---|---|---|
| Rules | **89.5%** | 96.2% |
| Supervised, 5 labels per state | 55.0% | 72.4% |
| Supervised, 20 labels per state | 74.5% | 87.6% |
| Supervised, 60 labels per state | 84.8% | 94.3% |

Per-state top-1, Sonnet 5.5:

| State | `raw` | `stats` | `twin` | `twin+rules` | `twin+both` |
|---|---|---|---|---|---|
| normal | 100% | 100% | 100% | 100% | 100% |
| pt101_drift | 0% | 47% | 67% | 67% | 73% |
| impeller_wear | 0% | 60% | 73% | 100% | 80% |
| cavitation | 0% | 47% | 53% | 53% | 100% |
| clogged_strainer | 7% | 53% | 53% | 53% | 53% |
| xv101_throttled | 0% | 33% | 93% | 93% | 87% |
| motor_bearing_fault | 7% | 100% | 100% | 100% | 100% |

- **Each part of the twin adds accuracy.** Statistics add 47 points over raw data on Sonnet and 40 on Haiku, and physics adds 14 and 13 more (p ≤ 0.003 for every step).
- **Raw data alone is close to useless.** Without tools, Sonnet calls 73 of 90 fault windows normal.
- **Physics helps most on faults that statistics barely show.** These are a partly closed isolation valve (33% → 93% on Sonnet) and a drifting transmitter. In both, one reading disagrees with the pump curve while every tag still looks close to normal on its own.
- **The agent does not beat the rule table.** The rules, which rank states by hand-written scores from the same evidence, score 89.5%. Plain `twin` is 12.4 points below on Sonnet (95% interval −20.0 to −4.8, p = 0.011) and 9.5 below on Haiku (p = 0.052). The best agent condition, `twin+both`, ties the rules on both models and both test sets. The agent's clearest advantage is a written justification citing the evidence, not accuracy.
- **Gemini 3.8 Flash is the strongest agent, and shows the same pattern.** With the plain twin it scores 87.6%, within 2 points of the rules, and beats both Claude models on the same windows: it is right on 11 windows Sonnet missed and wrong on none Sonnet got right (p = 0.001; against Haiku 8 and 0, p = 0.008). With statistics only it scores 68.6%, close to Claude (the twin adds 19 points, p < 0.001), and with the error-guided fixes 93.3%, the highest score here but still level with the rules (+3.8 points, p = 0.34). So the ordering of the conditions does not depend on the model family. Gemini makes more tool calls (5.0 per diagnosis with the twin, against 2.7 for Sonnet and 3.6 for Haiku), and its stated confidence is near 0.95 whether it is right or wrong.
- **Haiku is as accurate as Sonnet.** At a twentieth of the price per token, it scores the same or a few points higher in every condition with tools. None of those gaps is significant.
- **The signature table helps unevenly.** `twin+rules` adds 3.8 points on Sonnet and 1.0 on Haiku on the test set (neither significant), but 11.4 on Sonnet (p < 0.001) and 5.7 on Haiku on the fresh set.
- **Labels are cheap competition.** Plain `twin` scores between the supervised classifier's results with 20 and with 60 labeled windows per state.
- **The errors run the opposite way from the paper's.** On the Tennessee Eastman benchmark, the paper's agent recognized normal operation only 27% of the time. Here every agent with the twin recognizes normal every time. The errors are faint faults called normal and cavitation called a clogged strainer.
- **Confidence carries little signal.** For Sonnet with the twin, stated confidence averages 0.80 on right answers and 0.75 on wrong ones.

The clean test-set runs cost about $9.50 on Sonnet 5.5, $0.85 on Haiku 5.5 and $7.90 on Gemini 3.8 Flash.

### Fixing the cavitation errors (error-guided, not zero-shot)

In the leaked runs, low-severity cavitation was regularly called a clogged strainer, though the tools flagged vibration as SEVERE INCREASE on those windows and every clogged-strainer window had vibration within ±2.2 standard deviations. The cavitation description had said vibration is "high and erratic", while low-severity cavitation in the simulator raises vibration steadily. The same error is the commonest one in the clean `twin` runs (7 of 15 cavitation windows on Sonnet, 9 on Haiku).

Two fixes were written after seeing these test errors and checked on the dev set:

- **Guidance:** a flagged reading is evidence even when its absolute change looks small.
- **Descriptions:** cavitation raises vibration steadily while incipient and erratically only once developed, and raised vibration argues against a clogged strainer.

`twin+both` uses both. On the test set, Sonnet 5.5, one run each:

| Condition | Test top-1 | Cavitation | PT-101 drift | Windows gained / lost against `twin` |
|---|---|---|---|---|
| `twin` | 77.1% | 53% | 67% | |
| `twin+guide` | 80.0% | 53% | 80% | 6 / 3 (p = 0.51) |
| `twin+desc` | 84.8% | 100% | 67% | 11 / 3 (p = 0.057) |
| `twin+both` | 84.8% | 100% | 73% | 11 / 3 (p = 0.057) |

- **The description edit does the work.** It alone fixes every cavitation window. The guidance line does not touch cavitation and its small gain, mostly on drifts, is not distinguishable from noise. Together they score the same as the description edit alone.
- **The description edit removes most of the confusion.** With `twin+both`, every cavitation window is right on both models on the test set, and on Sonnet on the fresh set. Haiku still calls 2 of 15 fresh cavitation windows a clogged strainer.
- **The gain is significant on both models and both sets.** `twin+both` − `twin`: +7.6 points on Sonnet (p = 0.057) and +9.5 on Haiku (p = 0.013) on the test set; +13.3 (p < 0.001) and +9.5 (p = 0.006) on the fresh set.
- **What remains is mostly faint faults called normal.** Seven of 15 clogged strainers on Sonnet's test run are called normal, and the drifts that are missed are called normal too.
- **The dev check is weak.** The dev set has only two low-severity cavitation windows. The fresh test set below is the stronger check.

### How firm the results are

Three checks: window-level statistics, a fresh test set, and accuracy by fault severity.

**Uncertainty over windows.** `run.py stats` resamples windows with replacement within each state (10,000 draws) to give a 95% interval for balanced top-1. It compares two conditions on the same windows with a paired bootstrap difference and McNemar's exact test. On the test set:

| Comparison, same 105 windows | Sonnet 5.5 | Haiku 5.5 |
|---|---|---|
| `stats` − `raw` | +46.7 (+38.1 to +55.2), p < 0.001 | +40.0 (+31.4 to +48.6), p < 0.001 |
| `twin` − `stats` | +14.3 (+8.6 to +21.0), p < 0.001 | +13.3 (+7.6 to +20.0), p = 0.003 |
| `twin+rules` − `twin` | +3.8 (0.0 to +8.6), p = 0.22 | +1.0 (−3.8 to +5.7), p = 1.0 |
| `twin+both` − `twin` | +7.6 (+1.9 to +13.3), p = 0.057 | +9.5 (+3.8 to +15.2), p = 0.013 |
| `twin` − rules | −12.4 (−20.0 to −4.8), p = 0.011 | −9.5 (−16.2 to −2.9), p = 0.052 |
| `twin+both` − rules | −4.8 (−11.4 to +1.9), p = 0.33 | 0.0 (−6.7 to +6.7), p = 1.0 |

Points of balanced top-1, 95% bootstrap interval, McNemar p.

**A fresh test set.** The fixes were written after seeing test-set errors, so the test set flatters them. A second test set was drawn from a new seed (2029), with the same size and severity range, and run without looking at its windows first:

| Fresh test set | Sonnet 5.5 top-1 | Haiku 5.5 top-1 |
|---|---|---|
| Rules | 87.6% (82.9–92.4) | |
| `twin` | 77.1% (69.5–83.8) | 82.9% (76.2–89.5) |
| `twin+rules` | 88.6% (82.9–94.3) | 88.6% (82.9–93.3) |
| `twin+both` | **90.5%** (84.8–95.2) | **92.4%** (87.6–97.1) |

- **The fixes hold on unseen windows.** `twin+both` gets every cavitation window right on Sonnet, and beats `twin` on 14 windows and loses on none.
- **The agent with fixes and the rules are level.** `twin+both` is 2.9 points above the rules on Sonnet and 4.8 above on Haiku, and neither gap is significant. They fail differently: the rules call 10 of 15 normal windows faulty on this set, while the agent with the twin calls no normal window faulty on either set.
- **Plain `twin` scores the same on both sets** (Sonnet 77.1% each).

**Accuracy by fault severity.** `run.py severity` pools the fault windows of both test sets (180 windows) and bins them by severity. Share of windows with the right fault ranked first:

| Severity (windows) | 0.05–0.10 (25) | 0.10–0.15 (15) | 0.15–0.20 (22) | 0.20–0.30 (48) | 0.30–0.50 (70) |
|---|---|---|---|---|---|
| Rules | **72%** | **87%** | **100%** | **100%** | **100%** |
| Sonnet `twin` | 12% | 27% | 68% | 88% | 97% |
| Sonnet `twin+both` | 44% | 67% | 82% | 94% | 100% |
| Haiku `twin` | 28% | 27% | 77% | 92% | 99% |
| Haiku `twin+both` | 56% | 73% | 91% | 96% | 100% |

- **The rules win on faint faults.** Below severity 0.15, the rules name the right fault in 78% of windows; the best agent manages 62%. Above 0.30, every condition is close to perfect.
- **The agent is conservative.** Most of its misses at low severity are faults called normal: in the lowest bin, Sonnet `twin+both` detects 56% of faults. The rules detect 88% there, at the price of the false alarms above.
- **The fixes help across the low range,** tripling Sonnet's top-1 below 0.15 (18% to 53%).

The fresh-set runs cost about $5.70 on Sonnet and $0.50 on Haiku.

### Grounding of the justifications

[plantrca/judge.py](plantrca/judge.py) checks whether each justification is backed by the evidence the agent saw. Two judges, Opus 5.5 and Gemini 3.8 Flash, see the agent's tool outputs but never the true state, the model or the condition. For `twin+both` the judge reads the revised state descriptions the agent was given. The judge splits a justification into factual claims about the data and grades each as supported, contradicted, or not in the evidence. A justification counts as grounded only if every claim is supported. The judge also records whether the evidence, taken as true, favours the agent's first choice over its second.

Opus graded all 420 clean `twin` and `twin+both` test-set diagnoses of Sonnet and Haiku, through the [Message Batches API](https://platform.claude.com/docs/en/build-with-claude/batch-processing) (`run.py judge --batch`). Gemini graded every fourth one (105), to check agreement. Share of justifications graded as grounded:

| Condition | Sonnet, Opus judge | Haiku, Opus judge | Sonnet, Gemini judge (sample) | Haiku, Gemini judge (sample) |
|---|---|---|---|---|
| `twin` | 76% | 67% | 96% | 100% |
| `twin+both` | 83% | 71% | 92% | 96% |

- **An ungrounded justification is a warning sign.** Across these diagnoses, 37% of those with an ungrounded justification were wrong, against 10% of those with a grounded one (Opus judge).
- **Haiku's accuracy hides weaker justifications.** Haiku is at least as accurate as Sonnet, but its justifications are grounded less often: on the same windows, 19 Sonnet justifications were grounded where Haiku's were not, and 9 the other way (p = 0.087; with `twin+both` 25 and 13, p = 0.073). Haiku's justifications make almost twice as many claims (16.2 against 9.5 with the twin) and contain more contradicted ones (0.47 against 0.33 per justification).
- **The fixes do not clearly improve grounding.** Sonnet goes from 76% to 83% grounded and its contradicted claims fall from 0.33 to 0.15 per justification, but on the same windows 17 justifications became grounded and 10 stopped being (p = 0.25). Haiku moves from 67% to 71% (p = 0.47).
- **The judges disagree, and Gemini is more lenient.** They agree on grounding for 81% of the diagnoses both graded. In the leaked runs, a hand check of 14 disagreements found Opus right in 10 and pedantic in 3.

The earlier grading of the leaked diagnoses reported a significant grounding gain for Sonnet with the fixes (p = 0.009). That does not hold on the clean runs. The clean grading cost about $10.40: $9.40 for Opus at batch prices and $1.00 for Gemini.

## Real data: PRONTO

[plantrca/pronto.py](plantrca/pronto.py) runs the same agent loop on PRONTO ([Stief et al., 2019](https://doi.org/10.1016/j.jprocont.2019.04.009); [dataset](https://doi.org/10.5281/zenodo.1341583), CC BY 4.0), the real multiphase flow rig on which the paper reports 90.8% top-1. Air and water are mixed, sent up a riser and separated again, with four seeded faults: air blockage, air leakage, diverted flow and slugging.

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

To run it, put the three CSVs (`data/PRONTO/Testday{2,3,4}_merged.csv` in the paper's repository: merged, labeled copies of the [Zenodo recordings](https://doi.org/10.5281/zenodo.1341583)) in `data/pronto/`, then:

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
- The rule baseline was written by the same person, and corrected once after seeing test-set errors: drift and wear are now told apart by the sign of the valve residual. Later tuning uses the dev set only. The fresh test set checks both the rules and the agent fixes on windows drawn afterwards.
- Each test set has 15 windows per state, and the station runs use one run per window, so a 95% interval on one condition spans about ±7 points. Single-set gaps of a few points are within that.
- The station results were rerun after a label leak; see [the correction](#a-correction-the-first-results-leaked-the-answer). The PRONTO results come from the original runs, which did not leak.
- The grounding grades come from LLM judges that agree on about four diagnoses in five, and only a small sample was checked by hand.
- An earlier version required a "thought" field on every tool call, documenting the agent's reasoning. Sonnet 5.5 refused those requests as reasoning extraction, so the field was removed.

## License

MIT, see [LICENSE](LICENSE). This covers the code in this repository only, not the AgentRCA reference code, which has its own license.
