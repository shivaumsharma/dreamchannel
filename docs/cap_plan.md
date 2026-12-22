# CAP false-alarm run: analysis plan

**Status: exploratory, not registered on OSF.** This plan is committed before any detector is run on CAP data, so the analysis is fixed before any result is seen. `scripts/run_fa_cap.py` refuses to run unless this text, the script and the loader match the hashes at the end, and it runs only once (it refuses if `results/fa_cap.json` exists). Every result carries the label "exploratory (not registered); analysis fixed in docs/cap_plan.md at commit <hash> before the run". Nothing here changes the paper or any existing result.

## Question
How often do the frozen detectors fire during REM sleep, when nobody is signalling, in narcolepsy, REM sleep behaviour disorder (RBD) and healthy controls recorded in one clinical lab?

## Data
CAP Sleep Database 1.0.0 (PhysioNet, ODC-BY 1.0, doi:10.13026/C2VC79). Files checked against the dataset's SHA256SUMS.txt (`scripts/fetch_cap.sh`). Stages: R&K, 30 s epochs, from the `.txt` export. Each epoch is placed by its own clock time relative to the EDF start. S3 and S4 are merged into N3. MT is movement time, never REM. REM hours below are REM runs of 60 s or more.

| Group | Role | Nights | REM h | Ages |
|---|---|---|---|---|
| Narcolepsy (narco1–5) | primary | 5 | 10.34 | 18–44 |
| RBD (rbd1–22 except rbd11) | primary | 21 | 28.57 | 58–82 |
| Controls, bipolar ROC-LOC (n1, n2, n3, n5, n10, n11) | primary | 6 | 11.69 | 23–37 |
| Controls, referential eye channels (n4, n6, n7, n8, n9, n12, n13, n14, n15) | secondary | 9 | 16.43 | 24–42 |

Per night (REM h): narco1 3.33, narco2 1.39, narco3 1.84, narco4 1.99, narco5 1.79; rbd1 1.05, rbd2 1.52, rbd3 1.06, rbd4 2.44, rbd5 1.37, rbd6 1.07, rbd7 0.55, rbd8 1.19, rbd9 1.72, rbd10 0.68, rbd12 1.33, rbd13 1.67, rbd14 2.47, rbd15 1.37, rbd16 0.96, rbd17 1.16, rbd18 0.76, rbd19 1.12, rbd20 1.54, rbd21 1.07, rbd22 2.50; n1 1.99, n2 1.26, n3 1.57, n5 1.92, n10 1.79, n11 3.17; n4 1.65, n6 2.20, n7 2.06, n8 1.64, n9 1.88, n12 2.48, n13 1.50, n14 1.38, n15 1.65.

**Exclusions.**
- n16: no EOG channel.
- rbd11: its EDF is byte-identical to rbd10's (same SHA-256), with a second hypnogram and no age entry. The night is counted once, as rbd10 with its own hypnogram.

**Horizontal EOG.** LOC minus ROC, the same sign as HMC (E1 minus E2, E1 = left eye) and TWC_USA (L-HEOG minus R-HEOG). Patients and the 6 primary controls have one bipolar ROC-LOC channel, which is negated. The 9 secondary controls have two referential eye channels, taken as left minus right. In n6, n7, n9 and n12 the two eyes are referenced to different mastoids. In n4, n8, n13, n14 and n15 the reference is not stated. Channels stored in mV are converted to µV. Blank unit fields (n13, n14, n15) are read as µV. Units do not affect detection, because every trace is divided by a robust scale.

**Clipping, known before the run.** Share of raw EOG samples at the recordable limit: rbd6 9.4% (range ±62.5 µV), n10 7.9% (±400 µV), n12 1.4%, narco4 1.3%, all others under 1%.

## Pipeline (identical to the Sleep-EDF run)
- Band-pass 0.3–15 Hz (2nd-order Butterworth, zero-phase), resample to 50 Hz.
- REM runs shorter than 60 s dropped.
- Robust scale computed over REM only.
- Frozen detectors (saccade chain, template match, CNN, cnn_all) and frozen thresholds from `results/fa_benchmark_hmc.json`, at 90% (primary) and 70% synthetic sensitivity. Nothing is trained, tuned or recalibrated.
- An event is a run of samples at or above threshold, with hits within 3 s merged, as in every earlier run.

## Outcomes
- **Primary:** CNN false alarms per hour of REM at the 90% threshold, for each primary group, compared with the 1 false alarm per hour bar used in the paper. A group "stays at or below 1/h" if its point estimate is 1.00 or less. The night-bootstrap interval is reported beside it, and the summary states whether its upper end is below 1.
- For every group × detector × threshold: events, REM hours, rate, exact Poisson 95% CI, and night-level bootstrap 95% CI (4,000 resamples of nights, ratio of summed events to summed REM hours). The bootstrap uses a fresh `default_rng(0)` per group, consumed in the detector order of `fa_benchmark_hmc.json`.
- Reference only, copied from the existing result files and not recomputed: the CNN's 90% rate on the 8 HMC test nights (`results/fa_benchmark_hmc.json`) and on Sleep-EDF (`results/fa_sleepedf.json`).

## Secondary
1. The referential-montage controls, as a separate group.
2. Whole-night normalisation, with false alarms per hour by stage (W, N1, N2, N3, R, MT), as on Sleep-EDF. The sleep period runs from 30 min before the first sleep epoch to 30 min after the last.
3. The real-time pipeline: causal filters, running normaliser and warm-up exactly as in `scripts/run_realtime_benchmark.py`, with its frozen weights (`results/cnn_rt_hmc.pt`, `results/cnn_all_rt_hmc.pt`) and its stored thresholds (`results/realtime_benchmark.json`). REM before the 2-min warm-up is excluded from both events and hours.
4. Clipping sensitivity: each primary group again, without nights whose EOG is at its recordable limit for more than 5% of samples (by this rule, rbd6 and n10).

Anything else that is run later is labelled "exploratory, not in the plan".

## Caveats, stated before the run
- Narcolepsy is only 5 nights (10.3 h REM), so its interval will be wide.
- RBD patients are older (58–82) and their REM differs: REM without atonia, with more movement. Controls are 23–42.
- One lab, but several amplifiers and montages, so lab and montage are only partly separated from disease. The 6 bipolar controls share the patients' channel, but only 11.7 h of REM.
- These are descriptive false-alarm rates. They are not a test of disease effects, and no group comparison is planned.
- Thresholds were set on HMC. CAP is a fourth population, never used for training or calibration.

## SHA-256 of the fixed files
Line endings normalised to LF before hashing. The plan's own hash covers its text before this heading.

```
32d22ef289228eaf96b19773ec1bdab3b61d105443cb8c24922d8abfbd4a658b  docs/cap_plan.md
bc6dddd8188a5a87ffb78b9d18fefc9333df093ac998e8ccf611f76a25903092  scripts/run_fa_cap.py
07e8a947ba9d33ce28508a43705970abd1a9e6370fd6594b1c51cd0b8c22a776  dreamchannel/data/cap.py
```
