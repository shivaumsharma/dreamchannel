# CAP false-alarm run: summary

**exploratory (not registered); analysis fixed in docs/cap_plan.md at commit b41259a112fabf197a1e2e731246bd23e8aaf4e5 before the run.**

Data: CAP Sleep Database 1.0.0 (PhysioNet, ODC-BY 1.0, doi:10.13026/C2VC79). Frozen detectors and thresholds; nothing trained, tuned or recalibrated. Horizontal EOG is LOC minus ROC. Excluded: n16 (no EOG); rbd11 (EDF byte-identical to rbd10, night counted once). Full plan: `docs/cap_plan.md`. Full numbers: `results/fa_cap.json`; run log: `results/fa_cap.log`.

## Primary result: CNN at the 90% threshold against the 1/h bar

- **Narcolepsy:** the CNN did not stay at or below 1 false alarm per hour of REM (2.13/h, 22 events in 10.3 h; night-bootstrap 95% CI 0.18–5.24, upper end not below 1).
- **RBD:** the CNN did not stay at or below 1 false alarm per hour of REM (1.93/h, 55 events in 28.6 h; night-bootstrap 95% CI 0.81–3.41, upper end not below 1).
- **Controls (bipolar, primary):** the CNN did not stay at or below 1 false alarm per hour of REM (14.80/h, 173 events in 11.7 h; night-bootstrap 95% CI 0.89–44.96, upper end not below 1).

Reference, copied from existing result files (not recomputed): HMC, 8 test nights, 0.46/h (5 events; Poisson 0.15–1.08; night-bootstrap 0.14–0.88), from `results/fa_benchmark_hmc.json` and `results/audit_fa_hmc.json`. Sleep-EDF, 20 nights, 0.54/h (17 events; Poisson 0.32–0.87; night-bootstrap 0.13–1.06), from `results/fa_sleepedf.json`.

## All groups, offline pipeline, REM-only normalisation

| Group | Detector | Threshold | Events | REM h | Rate /h | Poisson 95% CI | Night-bootstrap 95% CI |
|---|---|---|---|---|---|---|---|
| Narcolepsy | cnn | 90% | 22 | 10.34 | 2.13 | 1.33–3.22 | 0.18–5.24 |
| Narcolepsy | cnn | 70% | 5 | 10.34 | 0.48 | 0.16–1.13 | 0.00–1.68 |
| Narcolepsy | cnn_all | 90% | 39 | 10.34 | 3.77 | 2.68–5.16 | 0.88–9.20 |
| Narcolepsy | cnn_all | 70% | 9 | 10.34 | 0.87 | 0.40–1.65 | 0.00–2.70 |
| Narcolepsy | saccade_chain | 90% | 129 | 10.34 | 12.47 | 10.41–14.82 | 9.76–14.41 |
| Narcolepsy | saccade_chain | 70% | 12 | 10.34 | 1.16 | 0.60–2.03 | 0.42–1.82 |
| Narcolepsy | template | 90% | 1098 | 10.34 | 106.17 | 99.98–112.64 | 88.13–115.99 |
| Narcolepsy | template | 70% | 415 | 10.34 | 40.13 | 36.36–44.18 | 29.42–46.95 |
| RBD | cnn | 90% | 55 | 28.57 | 1.93 | 1.45–2.51 | 0.81–3.41 |
| RBD | cnn | 70% | 10 | 28.57 | 0.35 | 0.17–0.64 | 0.10–0.66 |
| RBD | cnn_all | 90% | 162 | 28.57 | 5.67 | 4.83–6.61 | 2.63–9.12 |
| RBD | cnn_all | 70% | 18 | 28.57 | 0.63 | 0.37–1.00 | 0.34–0.96 |
| RBD | saccade_chain | 90% | 329 | 28.57 | 11.52 | 10.31–12.83 | 4.67–21.08 |
| RBD | saccade_chain | 70% | 56 | 28.57 | 1.96 | 1.48–2.55 | 0.24–4.70 |
| RBD | template | 90% | 3206 | 28.57 | 112.23 | 108.38–116.18 | 99.06–126.44 |
| RBD | template | 70% | 1238 | 28.57 | 43.34 | 40.96–45.82 | 36.77–50.39 |
| Controls (bipolar, primary) | cnn | 90% | 173 | 11.69 | 14.80 | 12.67–17.17 | 0.89–44.96 |
| Controls (bipolar, primary) | cnn | 70% | 7 | 11.69 | 0.60 | 0.24–1.23 | 0.00–1.74 |
| Controls (bipolar, primary) | cnn_all | 90% | 190 | 11.69 | 16.25 | 14.02–18.73 | 2.22–43.57 |
| Controls (bipolar, primary) | cnn_all | 70% | 20 | 11.69 | 1.71 | 1.04–2.64 | 0.08–4.12 |
| Controls (bipolar, primary) | saccade_chain | 90% | 362 | 11.69 | 30.96 | 27.85–34.32 | 13.62–63.79 |
| Controls (bipolar, primary) | saccade_chain | 70% | 23 | 11.69 | 1.97 | 1.25–2.95 | 0.62–3.64 |
| Controls (bipolar, primary) | template | 90% | 1216 | 11.69 | 104.01 | 98.24–110.02 | 70.50–128.11 |
| Controls (bipolar, primary) | template | 70% | 451 | 11.69 | 38.57 | 35.10–42.30 | 23.53–52.30 |
| Controls (referential, secondary) | cnn | 90% | 59 | 16.43 | 3.59 | 2.73–4.63 | 2.11–5.31 |
| Controls (referential, secondary) | cnn | 70% | 6 | 16.43 | 0.37 | 0.13–0.79 | 0.06–0.77 |
| Controls (referential, secondary) | cnn_all | 90% | 132 | 16.43 | 8.03 | 6.72–9.53 | 5.28–11.10 |
| Controls (referential, secondary) | cnn_all | 70% | 16 | 16.43 | 0.97 | 0.56–1.58 | 0.44–1.86 |
| Controls (referential, secondary) | saccade_chain | 90% | 185 | 16.43 | 11.26 | 9.69–13.00 | 4.52–19.30 |
| Controls (referential, secondary) | saccade_chain | 70% | 25 | 16.43 | 1.52 | 0.98–2.25 | 0.35–3.14 |
| Controls (referential, secondary) | template | 90% | 1198 | 16.43 | 72.90 | 68.83–77.15 | 50.05–94.86 |
| Controls (referential, secondary) | template | 70% | 470 | 16.43 | 28.60 | 26.07–31.31 | 16.20–40.22 |

## Secondary (in the plan)

**Whole-night normalisation, false alarms per hour by stage (90% threshold).** Sleep period = 30 min before the first to 30 min after the last sleep epoch.

| Group | Detector @90% | W | N1 | N2 | N3 | R | MT | All stages |
|---|---|---|---|---|---|---|---|---|
| Narcolepsy | saccade_chain | 106.91 | 0.81 | 0.71 | 0.46 | 5.31 | – | 25.85 |
| Narcolepsy | template | 175.32 | 41.88 | 45.57 | 175.64 | 91.11 | – | 109.42 |
| Narcolepsy | cnn | 30.29 | 0.40 | 0.71 | 0.35 | 1.06 | – | 7.43 |
| Narcolepsy | cnn_all | 51.21 | 2.01 | 1.27 | 0.93 | 2.51 | – | 12.88 |
| RBD | saccade_chain | 20.49 | 0.64 | 0.40 | 0.14 | 9.34 | – | 5.94 |
| RBD | template | 102.32 | 78.25 | 51.64 | 115.80 | 112.62 | – | 88.97 |
| RBD | cnn | 3.39 | 0.64 | 1.06 | 0.18 | 2.10 | – | 1.47 |
| RBD | cnn_all | 9.75 | 3.07 | 2.80 | 0.87 | 6.54 | – | 4.37 |
| Controls (bipolar, primary) | saccade_chain | 47.95 | 3.43 | 6.83 | 1.58 | 32.37 | – | 14.10 |
| Controls (bipolar, primary) | template | 156.84 | 71.57 | 25.48 | 204.77 | 95.32 | – | 105.46 |
| Controls (bipolar, primary) | cnn | 11.65 | 1.71 | 0.44 | 0.21 | 1.28 | – | 1.45 |
| Controls (bipolar, primary) | cnn_all | 30.61 | 3.43 | 1.44 | 0.96 | 1.96 | – | 3.66 |
| Controls (referential, secondary) | saccade_chain | 46.49 | 0.00 | 0.50 | 0.13 | 7.42 | – | 6.73 |
| Controls (referential, secondary) | template | 150.68 | 75.90 | 30.14 | 233.84 | 67.51 | – | 94.92 |
| Controls (referential, secondary) | cnn | 39.35 | 3.61 | 0.87 | 0.32 | 1.46 | – | 4.93 |
| Controls (referential, secondary) | cnn_all | 46.88 | 5.78 | 2.73 | 0.91 | 4.99 | – | 7.48 |

**Real-time pipeline** (frozen real-time weights and stored thresholds; REM before the 2-min warm-up excluded):

| Group | Detector | Threshold | Events | REM h | Rate /h | Poisson 95% CI | Night-bootstrap 95% CI |
|---|---|---|---|---|---|---|---|
| Narcolepsy | cnn | 90% | 7 | 10.17 | 0.69 | 0.28–1.42 | 0.00–2.35 |
| Narcolepsy | cnn | 70% | 0 | 10.17 | 0.00 | 0.00–0.36 | 0.00–0.00 |
| Narcolepsy | cnn_all | 90% | 19 | 10.17 | 1.87 | 1.13–2.92 | 0.09–5.58 |
| Narcolepsy | cnn_all | 70% | 3 | 10.17 | 0.30 | 0.06–0.86 | 0.00–1.03 |
| Narcolepsy | saccade_chain | 90% | 51 | 10.17 | 5.02 | 3.74–6.60 | 2.66–6.71 |
| Narcolepsy | saccade_chain | 70% | 3 | 10.17 | 0.30 | 0.06–0.86 | 0.00–0.52 |
| Narcolepsy | template | 90% | 867 | 10.17 | 85.28 | 79.70–91.15 | 72.63–92.33 |
| Narcolepsy | template | 70% | 276 | 10.17 | 27.15 | 24.04–30.55 | 21.07–31.25 |
| RBD | cnn | 90% | 11 | 27.87 | 0.39 | 0.20–0.71 | 0.14–0.73 |
| RBD | cnn | 70% | 0 | 27.87 | 0.00 | 0.00–0.13 | 0.00–0.00 |
| RBD | cnn_all | 90% | 85 | 27.87 | 3.05 | 2.44–3.77 | 1.27–5.11 |
| RBD | cnn_all | 70% | 6 | 27.87 | 0.22 | 0.08–0.47 | 0.07–0.39 |
| RBD | saccade_chain | 90% | 151 | 27.87 | 5.42 | 4.59–6.36 | 1.48–10.95 |
| RBD | saccade_chain | 70% | 21 | 27.87 | 0.75 | 0.47–1.15 | 0.07–1.87 |
| RBD | template | 90% | 2418 | 27.87 | 86.77 | 83.35–90.30 | 75.91–98.36 |
| RBD | template | 70% | 796 | 27.87 | 28.56 | 26.61–30.62 | 23.78–33.45 |
| Controls (bipolar, primary) | cnn | 90% | 27 | 11.49 | 2.35 | 1.55–3.42 | 0.38–5.94 |
| Controls (bipolar, primary) | cnn | 70% | 40 | 11.49 | 3.48 | 2.49–4.74 | 0.00–11.35 |
| Controls (bipolar, primary) | cnn_all | 90% | 74 | 11.49 | 6.44 | 5.06–8.08 | 1.32–15.61 |
| Controls (bipolar, primary) | cnn_all | 70% | 5 | 11.49 | 0.44 | 0.14–1.02 | 0.00–1.46 |
| Controls (bipolar, primary) | saccade_chain | 90% | 125 | 11.49 | 10.88 | 9.05–12.96 | 4.53–21.31 |
| Controls (bipolar, primary) | saccade_chain | 70% | 58 | 11.49 | 5.05 | 3.83–6.52 | 0.25–15.58 |
| Controls (bipolar, primary) | template | 90% | 964 | 11.49 | 83.89 | 78.67–89.35 | 61.02–103.10 |
| Controls (bipolar, primary) | template | 70% | 298 | 11.49 | 25.93 | 23.07–29.05 | 17.41–34.57 |
| Controls (referential, secondary) | cnn | 90% | 9 | 16.13 | 0.56 | 0.26–1.06 | 0.32–0.80 |
| Controls (referential, secondary) | cnn | 70% | 0 | 16.13 | 0.00 | 0.00–0.23 | 0.00–0.00 |
| Controls (referential, secondary) | cnn_all | 90% | 67 | 16.13 | 4.15 | 3.22–5.27 | 2.64–5.79 |
| Controls (referential, secondary) | cnn_all | 70% | 8 | 16.13 | 0.50 | 0.21–0.98 | 0.24–0.78 |
| Controls (referential, secondary) | saccade_chain | 90% | 74 | 16.13 | 4.59 | 3.60–5.76 | 1.30–8.61 |
| Controls (referential, secondary) | saccade_chain | 70% | 3 | 16.13 | 0.19 | 0.04–0.54 | 0.05–0.36 |
| Controls (referential, secondary) | template | 90% | 769 | 16.13 | 47.67 | 44.36–51.16 | 32.21–63.57 |
| Controls (referential, secondary) | template | 70% | 230 | 16.13 | 14.26 | 12.47–16.22 | 8.09–20.64 |

**Clipping sensitivity, as named in the plan** (nights with more than 5% of EOG samples at or beyond the range declared in the EDF header left out; see the correction below):

| Group | Nights dropped | CNN 90% rate /h (events, REM h) | Night-bootstrap 95% CI |
|---|---|---|---|
| Narcolepsy | none | 2.13 (22, 10.34) | 0.18–5.24 |
| RBD | rbd6 | 1.93 (53, 27.50) | 0.75–3.33 |
| Controls (bipolar, primary) | n10 | 2.12 (21, 9.90) | 0.29–4.22 |

**Per night, CNN at 90%:**

| Night | Group | REM h | CNN 90% events | CNN 90% rate /h | Share at or beyond declared range |
|---|---|---|---|---|---|
| narco1 | Narcolepsy | 3.33 | 0 | 0.00 | 0.000 |
| narco2 | Narcolepsy | 1.39 | 0 | 0.00 | 0.002 |
| narco3 | Narcolepsy | 1.84 | 14 | 7.60 | 0.004 |
| narco4 | Narcolepsy | 1.99 | 2 | 1.00 | 0.013 |
| narco5 | Narcolepsy | 1.79 | 6 | 3.35 | 0.004 |
| rbd1 | RBD | 1.05 | 6 | 5.71 | 0.002 |
| rbd2 | RBD | 1.52 | 0 | 0.00 | 0.000 |
| rbd3 | RBD | 1.06 | 0 | 0.00 | 0.000 |
| rbd4 | RBD | 2.44 | 2 | 0.82 | 0.002 |
| rbd5 | RBD | 1.37 | 0 | 0.00 | 0.000 |
| rbd6 | RBD | 1.07 | 2 | 1.88 | 0.094 |
| rbd7 | RBD | 0.55 | 0 | 0.00 | 0.005 |
| rbd8 | RBD | 1.19 | 0 | 0.00 | 0.001 |
| rbd9 | RBD | 1.72 | 1 | 0.58 | 0.000 |
| rbd10 | RBD | 0.68 | 0 | 0.00 | 0.001 |
| rbd12 | RBD | 1.33 | 1 | 0.75 | 0.004 |
| rbd13 | RBD | 1.67 | 18 | 10.80 | 0.001 |
| rbd14 | RBD | 2.47 | 1 | 0.41 | 0.000 |
| rbd15 | RBD | 1.37 | 2 | 1.46 | 0.000 |
| rbd16 | RBD | 0.96 | 1 | 1.04 | 0.001 |
| rbd17 | RBD | 1.16 | 2 | 1.73 | 0.000 |
| rbd18 | RBD | 0.76 | 1 | 1.32 | 0.000 |
| rbd19 | RBD | 1.12 | 0 | 0.00 | 0.003 |
| rbd20 | RBD | 1.54 | 6 | 3.89 | 0.001 |
| rbd21 | RBD | 1.07 | 1 | 0.94 | 0.003 |
| rbd22 | RBD | 2.50 | 11 | 4.40 | 0.003 |
| n1 | Controls (bipolar, primary) | 1.99 | 8 | 4.02 | 0.007 |
| n2 | Controls (bipolar, primary) | 1.26 | 0 | 0.00 | 0.001 |
| n3 | Controls (bipolar, primary) | 1.57 | 3 | 1.91 | 0.000 |
| n5 | Controls (bipolar, primary) | 1.92 | 10 | 5.22 | 0.006 |
| n10 | Controls (bipolar, primary) | 1.79 | 152 | 84.84 | 0.079 |
| n11 | Controls (bipolar, primary) | 3.17 | 0 | 0.00 | 0.000 |
| n4 | Controls (referential, secondary) | 1.65 | 8 | 4.85 | 0.000 |
| n6 | Controls (referential, secondary) | 2.20 | 5 | 2.27 | 0.000 |
| n7 | Controls (referential, secondary) | 2.06 | 17 | 8.26 | 0.000 |
| n8 | Controls (referential, secondary) | 1.64 | 9 | 5.48 | 0.000 |
| n9 | Controls (referential, secondary) | 1.88 | 1 | 0.53 | 0.004 |
| n12 | Controls (referential, secondary) | 2.48 | 4 | 1.62 | 0.014 |
| n13 | Controls (referential, secondary) | 1.50 | 3 | 2.00 | 0.000 |
| n14 | Controls (referential, secondary) | 1.38 | 8 | 5.82 | 0.000 |
| n15 | Controls (referential, secondary) | 1.65 | 4 | 2.42 | 0.000 |

Nothing outside the plan was run.

**Correction, 2026-12-22 (wording only; no result changed).** The plan and `results/fa_cap.json` (`clip_frac`) call the share above clipping, "at the recordable limit". It is the share of samples at or beyond the range declared in the EDF header. In n10 and rbd6 nearly all of these samples lie beyond that range and are recorded, not cut off. Measured afterwards, not in the plan: n10 (declared ±400 µV, true limit ±1000 µV) is at its true limit in 1.6% of samples and 5.4% of REM samples; rbd6 (declared ±62.5 µV, true limit ±1000 µV) in under 0.1%. The nights dropped and all rates stand as run. The plan and the JSON are left as committed.

## Caveats (from the plan)
- Narcolepsy is only 5 nights, so its interval is wide.
- RBD patients are older (58–82) and their REM differs (REM without atonia). Controls are 23–42.
- One lab but several amplifiers and montages; the 6 bipolar controls share the patients' channel but have only 11.7 h of REM.
- Descriptive false-alarm rates, not a test of disease effects.

## Per-person calibration on TWC_USA (A1)
Per-person calibration from practice signals: not possible with the released data. No released TWC_USA file contains a period of labelled awake practice signals (known time and count, made while awake before sleep). Each file holds only the last continuous sleep period before the dream report; the Status channel has no practice code (codes present: 1–20, 23, 24, 29, 32, 64, 65; code 24 appears once, in case05, and is not documented). The Records remarks note wake epochs with eye signals or answers in case21, case22, case31, case32 and case15, all during the in-sleep task (test data, not practice); case23's waking eye signal falls about 90 s after its file ends. Nothing further was done.

## Final checks
**Registered and frozen files** (`sha256sum -c` against `docs/osf_preregistration.md` §4):
```
results/fa_benchmark_hmc.json: OK
results/cnn_hmc.pt: OK
results/cnn_all_hmc.pt: OK
results/realtime_benchmark.json: OK
results/cnn_rt_hmc.pt: OK
results/cnn_all_rt_hmc.pt: OK
dreamchannel/prompt_check.py: OK
scripts/score_twc_prompts.py: OK
d6d77aa8d7fe60fa19bd64239b3611f3b1595f464f2fade35285ba411a53e5fa *docs/osf_preregistration.md
```
`docs/osf_preregistration.md` itself: hash unchanged from the start of this work (d6d77aa8…3e5fa); `git diff` on it is empty: yes.

**Existing `results/` files.** Tracked files: `git diff --stat -- results` is empty. Every file present in `results/` before this work (tracked or not), compared with a SHA-256 snapshot taken at the start:
```
results/assumption_sweep.json: OK
results/audit_fa_hmc.json: OK
results/cnn_all_hmc.pt: OK
results/cnn_all_rt_hmc.pt: OK
results/cnn_hmc.pt: OK
results/cnn_rt_hmc.pt: OK
results/duration_sweep.json: OK
results/fa_benchmark_hmc.json: OK
results/fa_hmc_extra.json: FAILED
results/fa_sleepedf.json: OK
results/fig2_sweep.json: OK
results/montage_diagnostic.json: OK
results/real_shape_compare.json: OK
results/realtime_benchmark.json: OK
results/requirement_curve.json: OK
results/requirement_curve.log: OK
results/session_sweep.json: OK
results/shape_shift.json: OK
results/twc_hypnograms.json: OK
results/twc_prompt_check.json: OK
results/twc_prompt_check.log: OK
results/twc_prompt_check_corrected.json: OK
results/twc_prompt_check_corrected.log: OK
results/twc_staging.json: OK
results/v11_sweeps.json: OK
sha256sum: WARNING: 1 computed checksum did NOT match
```
New files from this run: `results/fa_cap.json`, `results/fa_cap.log`, `results/fa_cap_SUMMARY.md`.

**Test suite:** 53 passed in 16.24s.

The one mismatch, `results/fa_hmc_extra.json`, was not touched by the CAP work. It is an untracked, uncommitted file from a separate task started earlier (false alarms on the remaining HMC nights). The job for that task was queued before this work began and, when its download finished, replaced the file's 18-night smoke-test version with the full run (it also wrote `results/fa_hmc_extra.log`). No registered, frozen or committed result changed.

**Commits.** Plan, loader, runner and tests: `b41259a112fabf197a1e2e731246bd23e8aaf4e5` (committed before the run). This summary and the CAP results are added in the next local commit. Nothing was pushed, uploaded, posted or emailed.

