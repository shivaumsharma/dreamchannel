# Supplement: An open benchmark of eye-signal detectors for talking with lucid dreamers

**Shivaum Shekhar Sharma**, Manipal Institute of Technology, Bengaluru, India

These sections hold analyses moved out of the main text for length. Section numbers with § refer to the main text. Sections S7, S8 and S10 were added after the registered check and were not registered.

---

## S1. Secondary detector: cnn_all
Same recipe, but the positives are drawn evenly from all seven shape families (S4), with its own random stream. Registered as secondary on 2026-12-14, before any detector was run on TWC_USA.

False alarms per hour of REM at the 90% synthetic-sensitivity threshold:

| Set | Rate (events) | Night-bootstrap 95% CI |
|---|---|---|
| HMC test (10.9 h) | 1.66 (18) | 0.85–2.82 |
| Sleep-EDF (31.2 h) | 0.96 (30) | 0.42–1.64 |
| HMC, real-time pipeline (10.6 h) | 1.70 (18) | 0.92–2.69 |
| Sleep-EDF, real-time pipeline (30.5 h) | 0.62 (19) | 0.24–1.10 |

On TWC_USA (corrected run, offline, 90% threshold) cnn_all made 6 detections in answer windows and 3 in control windows: 3.9 excess detections (bootstrap 95% CI −0.1 to 8.4), 2 exact count matches against 1.7 expected by chance (p = 0.67), and 2.4 detections per hour in control windows. In the registered (uncorrected) run it showed 18 / 3, and 12 of its 18 answer-window detections were on the file-end artifact (S2).

## S2. Which sleep stages produce the false alarms (whole-recording normalisation)
CNN at the 90% threshold, false alarms per hour by stage:

| Set | W | N1 | N2 | N3 | R | All |
|---|---|---|---|---|---|---|
| HMC | 6.1 | 0.4 | 0.1 | 0.2 | 1.0 | 1.2 |
| Sleep-EDF | 8.6 | 1.8 | 0.3 | 0.3 | 0.3 | 1.8 |

- **Wake dominates for every detector.** The saccade chain reaches 86/h in Sleep-EDF wake.
- **Normalising over the whole recording doubles the CNN's REM false alarms on HMC** (0.46 → 1.0/h). A deployed system should normalise over REM it has detected.

## S3. The same benchmark under a real-time pipeline
The pipeline above cannot run live: its filters are zero-phase (they use future samples) and its normalisation uses all of a night's REM. We therefore redid the whole benchmark under a causal pipeline:
- forward-only band-pass and velocity filters;
- a running robust scale (1.4826 × MAD) over the most recent 15 min of REM seen so far, updated every 30 s, with nothing detected before 2 min of REM history exists (that warm-up is excluded from both events and hours);
- both CNNs retrained on causally processed training nights;
- thresholds recalibrated the same way as before (§4.3).

Scored REM still stands in for live sleep staging (§6.4). The resampling filter adds a fixed 0.2 s latency. False alarms per hour of REM at the 90% synthetic-sensitivity threshold:

| Detector | HMC offline | HMC real-time (10.6 h) | Night-bootstrap CI | Sleep-EDF offline | Sleep-EDF real-time (30.5 h) | Night-bootstrap CI |
|---|---|---|---|---|---|---|
| CNN (primary) | 0.46 | **0.09** (1 event) | 0.00–0.35 | 0.54 | **0.07** (2) | 0.00–0.16 |
| cnn_all | 1.66 | 1.70 (18) | 0.92–2.69 | 0.96 | 0.62 (19) | 0.24–1.10 |
| Saccade chain | 34.8 | 17.0 (180) | 13.1–21.2 | 13.6 | 4.3 (130) | 2.6–6.1 |
| Template match | 139.7 | 94.9 (1004) | 85.4–106.0 | 92.0 | 82.3 (2514) | 75.3–90.4 |

**Findings.**
- The ranking is unchanged, and the CNN stays below 1/h in both populations.
- Every rate is lower or about the same in real-time mode. We do not read this as the live pipeline being better. The thresholds were recalibrated under it, and the CNN rates rest on 1–2 events, so the honest summary is "at or below 1/h", not a precise rate. On real answers the real-time CNN found none (§5.2), so its low rate here comes with a complete loss of sensitivity to real signals.
- **Detection delay.** On the calibration injections, the CNNs and the saccade chain fire a median 1.7–2.1 s *before* the signal ends (90th percentile 0.6–0.8 s before), because they need only the first two cycles of a 2–4 cycle signal. Template match fires a median 0.2 s after the end (90th percentile 1.5 s). Delays include each detector's window lookahead and the 0.2 s resampling latency.

Script: `scripts/run_realtime_benchmark.py`; results: `results/realtime_benchmark.json`.

## S4. Shape stress test (synthetic; tells us where to look, not how good the detectors are)
Seven shape families: base, fast (fixations 0.08–0.25 s), slow (0.8–1.6 s), overshoot plus drift, asymmetric, via-centre, and smooth sinusoidal sweeps. These are our assumptions, not fitted to data. All detectors are compared at a **fixed false-alarm rate on real held-out HMC REM** (1/h and 5/h), with 150 injections per family. CNN variants: base-only, all families, and leave-one-family-out.

Synthetic sensitivity at 1 false alarm/h of real HMC REM:

| Family | Chain | Template | CNN base | CNN all | CNN, family held out |
|---|---|---|---|---|---|
| base | 0.69 | 0.12 | 1.00 | 1.00 | 1.00 |
| fast | 0.45 | 0.00 | 0.52 | 0.99 | **0.17** |
| slow | 0.51 | 0.07 | 0.95 | 0.97 | 0.92 |
| overshoot + drift | 0.68 | 0.05 | 0.97 | 0.97 | 0.96 |
| asymmetric | 0.57 | 0.05 | 0.96 | 0.97 | 0.97 |
| via centre | 0.15 | 0.00 | 0.71 | 0.83 | 0.70 |
| smooth | 0.04 | 0.21 | **0.01** | 0.49 | **0.01** |

- **The CNN generalises across timing, balance and drift.** On slow, overshoot and asymmetric families it never saw, it scores 0.92–0.97.
- **It fails on faster rhythms and on smooth sweeps.** No detector handles smooth sweeps well.

## S5. Real waking saccades in place of synthetic ones (diagnostic)
Why does the CNN miss real answers? We tested three explanations without using TWC_USA again. Real saccades came from a public waking EOG dataset (Malta EOG Dataset 1; Barbara et al., 2020): 6 adults made 300 guided saccades each, recorded as bipolar horizontal EOG from the outer eye corners. EOG gain was 8.6–25.3 µV per degree across people (linear fit, r ≥ 0.98). We extracted 1,175 saccades of at least 8°. They rise from 10% to 90% in 40–60 ms and overshoot by a median of 7% (90th percentile 15%); our synthetic base shape has no overshoot. Left-right signals built from these real shapes, with sizes set by the measured gains and 10–25° excursions, were injected into held-out HMC REM and scored at the frozen 90% thresholds:

| Signals injected | Recording condition | CNN caught | CNN false alarms/h on HMC REM |
|---|---|---|---|
| Synthetic base shape | bipolar, REM normalisation (benchmark) | 1.00 | 0.46 |
| Real shapes, relative size | bipolar, REM normalisation | 0.97 | 0.46 |
| Real shapes, real µV size | bipolar, REM normalisation | 0.98 | 0.46 |
| Real shapes, real µV size | bipolar, whole-recording normalisation | 1.00 | 1.01 |
| Real shapes, half the µV size (one electrode) | single eye vs mastoid (as in most of TWC_USA), REM normalisation | 0.93 | 0.74 |
| Real shapes, half the µV size (one electrode) | single eye vs mastoid, whole-recording normalisation | 0.96 | 0.74 |

Rows 1–2: 300 injections each; rows 3–6: 240 each. These are injection results, used only to rule explanations out. Real saccade shape, real size, a single-eye montage and whole-recording normalisation each leave the CNN catching at least 93% of injected signals, so none of them explains its failure on TWC_USA. The difference must lie in how dreamers move their eyes when they signal in REM: perhaps smaller or uneven excursions, irregular pacing, or signals embedded in bursts of ordinary rapid eye movements. Waking data cannot show this; only in-sleep recordings with known signal times can.

## S6. Whole-night simulation: full methods, results and assumption sweeps
**Methods in full.** A whole night is modelled as REM time containing lucid dreams. Spurious input has three sources:
1. **Detector false alarms:** a Poisson process at the measured rate.
2. **Misses:** detector sensitivity is swept over 0.6, 0.8 and 0.95.
3. **Dreamer misperceptions:** the dreamer takes dream content for a prompt and answers it. Such an answer is a genuine deliberate signal, so no detector can reject it. The rate is 4 of 18 lucid dreams (Raduga et al., 2026, Table 1: 'false perceptions of sounds or Remmyo words'). We assume, as Raduga does not report, that a misperceived prompt leads to an answer.

A false alarm during non-lucid REM opens a **false session**. Answer outcomes per prompt follow Konkoly 2021's pooled rates.

The dialogue uses an 8-option menu with a Zipf prior, and four policies are compared:
- fixed list;
- fixed list with the answer asked twice (×2);
- echo handshake, where the dreamer must echo 1..m beeps before a dialogue opens;
- early stop after k silent prompts.

Two further assumptions are swept (S3): **correlated misperceptions**, where a misperceived answer is repeated on the next prompt with probability ρ (default 0), and **wake taken for REM**, where each lucid dream comes with extra monitored minutes that are really wake, during which the detector false-alarms at its measured wake rate (S2).

Settings: 4,000 simulated lucid dreams per cell, 60 min of monitored REM per lucid dream (an assumption, swept 30–240). Outputs are counted per real lucid dream: correct commits, wrong commits (real sessions and false sessions) and precision.

Per real lucid dream, at sensitivity 0.8 with an 8-option menu:

| Detector false alarms | Safeguard | Correct | Wrong (total) | False sessions | Precision |
|---|---|---|---|---|---|
| CNN, 0.46/h | none | 0.260 | 0.154 | 0.46 | 0.63 |
| CNN, 0.46/h | ask twice | 0.063 | 0.002 | 0.45 | 0.98 |
| CNN, 0.46/h | echo handshake (3 beeps, 2 tries) | 0.049 | 0.022 | 0.00 | 0.69 |
| Chain, 6.9/h | none | 0.247 | 1.34 | 6.9 | 0.16 |
| Chain, 34.8/h | none | 0.228 | 19.2 | 34.7 | 0.01 |
| Chain, 34.8/h | echo handshake + ask twice | 0.013 | 0.058 | 2.2 | 0.18 |

**Assumption sweep.**
- **Early stop after 2 silences barely helps** (19.2 → 14.2 wrong at 34.8/h, while correct answers also fall). Real dreamers are silent on 61% of prompts, so silence can't tell a false session from a real one.
- **Response rate is the biggest lever.** At 0.46/h with answers asked twice, doubling it triples correct commits (0.048 → 0.150).
- **Dreamer misperceptions cause most of the CNN's wrong answers** with a plain list (0.128 → 0.048 per lucid dream without them).
- **REM monitored per lucid dream (30–240 min):** CNN precision stays at 0.97–0.98, while saccade-chain precision falls from 0.82 to 0.54.
- **Lucid-dream length (mean 60–240 s; default 113 s).** With the CNN and answers asked twice, precision stays at 0.97–0.99 at every length. With the saccade chain at 34.8/h it stays at or below 0.06 at every length. Length mainly changes how much gets through: correct commits per lucid dream with answers asked twice rise from 0.015 at 60 s to 0.23 at 240 s. Script: `scripts/run_duration_sweep.py`; results: `results/duration_sweep.json`.
- **Correlated misperceptions.** With the CNN and answers asked twice, precision falls from 0.96 when misperception errors are independent (ρ = 0) to 0.73 at ρ = 0.25, 0.64 at ρ = 0.5 and 0.54 at ρ = 1. At ρ ≥ 0.5 asking twice is no more precise than a plain list (0.63–0.64) and still keeps only about a quarter of its correct answers. A plain list is unaffected.
- **Wake taken for REM.** With the CNN at 0.46/h in REM and its measured wake rates (6.1–8.6 false alarms/h), each 15 min of wake per lucid dream adds about 1.5–2.2 false sessions. With answers asked twice, precision stays at 0.89 or above up to 15 min, and is 0.79–0.89 at 30 min and 0.68–0.84 at 60 min; a plain list falls to 0.13–0.30 at 30–60 min. For the saccade chain (wake rate 86/h) wrong commits rise from 1.6 to 14 per lucid dream at 60 min.

![Figure S1](figures/fig2_session_tradeoff.png)

**Figure S1 (simulated).** (a) Wrong and (b) correct commits per real lucid dream as the detector's false-alarm rate varies from 0.1 to 34.8 per hour. Sensitivity is 0.8, the menu has 8 options, and each point is 3,000 simulated lucid dreams. Dotted lines mark the measured HMC rates of the CNN and the saccade chain. Without a safeguard, wrong commits pass 1 per lucid dream at about 5 false alarms/h. At the default dream length (113 s), asking each answer twice gives the fewest wrong commits at every false-alarm rate, and it keeps more correct answers than the echo handshake. Script: `scripts/make_figures.py`; cached rows in `results/fig2_sweep.json`.
- **Echo handshakes** cost about 80% of correct answers, because a handshake passes only when the dreamer answers correctly (18% per prompt). At the CNN's false-alarm rate, the handshake never beats asking twice, at any dream length from 60 to 240 s. With the noisiest detector (34.8/h) and long dreams (≥ 150 s), the handshake makes fewer wrong commits, because false sessions last longer. But precision there is at most 0.03, so neither safeguard rescues that detector. Combining a handshake with asking twice reduces false sessions only when the detector is noisy (table above, saccade chain at 34.8/h), and even then precision stays below 0.2.

## S7. More HMC nights (added after the registered check)
Of the 135 HMC recordings not used in the main benchmark, 134 had at least one REM run of 60 s or more (152.8 h REM in all); one (SN112) had none and was skipped. Nothing was trained, calibrated or tuned on these nights; the frozen detectors and thresholds were run once. This test was added after the registered check and was not registered.

| Detector | Threshold | Rate per hour of REM (events) | Poisson 95% CI | Night-bootstrap 95% CI |
|---|---|---|---|---|
| CNN (primary) | 90% | 1.18 (181) | 1.02–1.37 | 0.70–1.84 |
| CNN (primary) | 70% | 0.60 (91) | 0.48–0.73 | 0.18–1.18 |
| cnn_all (secondary) | 90% | 2.23 (341) | 2.00–2.48 | 1.62–2.93 |
| cnn_all (secondary) | 70% | 0.64 (98) | 0.52–0.78 | 0.27–1.23 |
| Saccade chain | 90% | 19.76 (3019) | 19.07–20.48 | 17.41–22.12 |
| Saccade chain | 70% | 3.26 (498) | 2.98–3.56 | 2.58–4.07 |
| Template | 90% | 111.68 (17059) | 110.01–113.37 | 106.12–117.28 |
| Template | 70% | 45.41 (6937) | 44.35–46.50 | 42.49–48.48 |

For the CNN at the 90% threshold, 84 of 134 nights had no false alarm, the median night rate was 0.00/h, and the five nights with the most false alarms held 45% of them (most in one night: 41). The 8 original test nights gave 0.46/h (Poisson 95% CI 0.15–1.08).

## S8. Automatic sleep staging of TWC_USA (exploratory, added after the registered check)
The extra detections after prompts (§5.2) could be ordinary eye movements during brief arousals, so we checked sleep stage. TWC_USA has no sleep staging, so we staged the 22 prompted recordings automatically with YASA 0.8.1 (Vallat & Walker, 2021), using one central EEG channel referenced to the mastoid, the left EOG and the chin EMG, in 30-s epochs. No detector was run for this analysis; it uses only the registered answer and control windows (§4.4).

| Windows | Minutes | Wake | N1 | N2 | N3 | REM |
|---|---|---|---|---|---|---|
| Answer windows | 50.7 | 19.6% | 12.1% | 16.0% | 11.5% | 40.7% |
| Control windows | 75.3 | 13.6% | 11.2% | 47.6% | 6.2% | 21.5% |

Answer windows contain more epochs staged as wake (19.6% against 13.6%) and as REM (40.7% against 21.5%), and far fewer staged as N2. This does not settle the arousal question, because the stager does not match the protocol. The protocol presented prompts during REM sleep (Konkoly et al., 2021), yet YASA staged only 41 of 128 prompt onsets (32%) as REM, 24 as wake and 22 as N3. Lucid REM shows features of both waking and REM sleep in the EEG (Voss et al., 2009), and an automatic stager trained on ordinary sleep has no class for it. The excess of "wake" after prompts could therefore be arousals, lucid REM misclassified, or both. Settling it needs expert staging of these recordings or the original authors' per-epoch scoring.

This analysis was exploratory and not registered. It adds a look at TWC_USA beyond the registered check, which a planned second registration will disclose.

## S9. Detector settings in full
Each detector gives a score per sample. A detection is a run of samples at or above threshold. Hits within 3 s of each other merge into one event.

- **(a) Saccade chain (rule-based).**
  - Velocity is computed in robust units, and peaks at least 0.1 s apart and at least 1.5 units high are kept.
  - For each height *h* on a grid from 1.5 to 80 (step 0.25), only peaks of at least *h* are kept. The detector then looks for 4 consecutive peaks that alternate in sign with 0.15–1.5 s between them. Two same-sign peaks closer than 0.15 s count as one saccade.
  - The score at a chain's last peak is the largest *h* at which the chain survives.
- **(b) Template match (rule-based).**
  - Normalised cross-correlation of the trace with 2-cycle square waves of period 0.6, 0.9, 1.2, 1.6 and 2.0 s. Each template is padded with 0.5 s of zeros and band-passed like the data.
  - Windows with RMS below 1.5 robust units score 0, so flat noise cannot match.
  - The score is the best correlation across templates.
- **(c) Small 1D CNN (learned; primary).**
  - Input: 4 s windows (200 samples) taken every 0.5 s, clipped to ±20 robust units. Two channels: the trace, and its derivative scaled by 1/10.
  - Architecture: three Conv1d layers (16, 32, 32 filters, kernel 9, ReLU), max-pooling by 2 after the first two, global max-pooling, and one linear output unit. 14,225 parameters.
  - Training: Adam (learning rate 10⁻³), binary cross-entropy on logits, batch 128, 6 epochs, fixed seeds.
  - Training set: 12,000 balanced windows from the 8 training nights' REM. Positives are 2–3-cycle base-shape signals (S4) injected at 0.5–2.5× that night's 99th-percentile absolute REM amplitude (log-uniform). In 30% of them the injected signal is clipped at 60% of its amplitude. Negatives are random REM windows.
  - Scoring uses raw logits, because sigmoid outputs saturate at 1.0 in float32 and create ties.

## S10. A second lab: the CAP Sleep Database (exploratory, added after the registered check)
We ran the frozen detectors once on the CAP Sleep Database (Terzano et al., 2001; PhysioNet), recorded in one Italian sleep centre. Nothing was trained, calibrated or tuned on it. The analysis was exploratory and not registered; its plan, with the hashes of the loader and runner, was committed before the run. Groups: narcolepsy (5 nights, 18–44 y), REM behaviour disorder (RBD; 21 nights, 58–82 y), and healthy controls (23–42 y). Six controls have the same bipolar ROC-LOC channel as the patients and form the primary control group; nine have separate left and right eye channels and are reported separately. We excluded n16 (no EOG) and rbd11 (its recording is byte-identical to rbd10's). Horizontal EOG is left minus right eye, the same sign as HMC and TWC_USA. Stages are the technicians' R&K scores; preprocessing, REM-only normalisation, thresholds and event counting are as in §3–§4.3.

False alarms per hour of REM, offline pipeline, all detectors at the 90% threshold and the CNN also at 70%:

| Group (nights, REM h) | Detector | Threshold | Rate (events) | Poisson 95% CI | Night-bootstrap 95% CI |
|---|---|---|---|---|---|
| Narcolepsy (5, 10.3 h) | CNN (primary) | 90% | 2.13 (22) | 1.33–3.22 | 0.18–5.24 |
|  | CNN (primary) | 70% | 0.48 (5) | 0.16–1.13 | 0.00–1.68 |
|  | cnn_all | 90% | 3.77 (39) | 2.68–5.16 | 0.88–9.20 |
|  | Saccade chain | 90% | 12.47 (129) | 10.41–14.82 | 9.76–14.41 |
|  | Template | 90% | 106.17 (1098) | 99.98–112.64 | 88.13–115.99 |
| RBD (21, 28.6 h) | CNN (primary) | 90% | 1.93 (55) | 1.45–2.51 | 0.81–3.41 |
|  | CNN (primary) | 70% | 0.35 (10) | 0.17–0.64 | 0.10–0.66 |
|  | cnn_all | 90% | 5.67 (162) | 4.83–6.61 | 2.63–9.12 |
|  | Saccade chain | 90% | 11.52 (329) | 10.31–12.83 | 4.67–21.08 |
|  | Template | 90% | 112.23 (3206) | 108.38–116.18 | 99.06–126.44 |
| Controls, bipolar (6, 11.7 h) | CNN (primary) | 90% | 14.80 (173) | 12.67–17.17 | 0.89–44.96 |
|  | CNN (primary) | 70% | 0.60 (7) | 0.24–1.23 | 0.00–1.74 |
|  | cnn_all | 90% | 16.25 (190) | 14.02–18.73 | 2.22–43.57 |
|  | Saccade chain | 90% | 30.96 (362) | 27.85–34.32 | 13.62–63.79 |
|  | Template | 90% | 104.01 (1216) | 98.24–110.02 | 70.50–128.11 |
| Controls, separate eye channels (9, 16.4 h) | CNN (primary) | 90% | 3.59 (59) | 2.73–4.63 | 2.11–5.31 |
|  | CNN (primary) | 70% | 0.37 (6) | 0.13–0.79 | 0.06–0.77 |
|  | cnn_all | 90% | 8.03 (132) | 6.72–9.53 | 5.28–11.10 |
|  | Saccade chain | 90% | 11.26 (185) | 9.69–13.00 | 4.52–19.30 |
|  | Template | 90% | 72.90 (1198) | 68.83–77.15 | 50.05–94.86 |

**Findings.**
- **At the 90% threshold the CNN was above 1/h in every group**, and so was cnn_all. At 70% the CNN made 0.35–0.60/h. The rule-based detectors were far above both, as on HMC and Sleep-EDF.
- **A few nights carry most false alarms.** At the 90% threshold the CNN made none on 11 of 41 nights. The most were on n10 (152), rbd13 (18), n7 (17), narco3 (14). n10's EOG was beyond the range declared in its file header (±400 µV) in 7.9% of samples, and at its true limit (±1000 µV) in 1.6% (5.4% in REM). The plan called the first figure clipping, but values beyond the declared range are recorded, not cut off. By that measure rbd6 was at 9.4% (declared ±62.5 µV), with almost no samples at its true limit. The planned rerun without nights above 5% on that measure (n10 and rbd6) gives 2.12/h for the bipolar controls (21 events in 9.9 h; bootstrap 0.29–4.22) and 1.93/h for RBD (0.75–3.33).
- **Real-time pipeline** (S3; frozen real-time weights and thresholds): CNN at 90%: narcolepsy 0.69/h (bootstrap 0.00–2.35), RBD 0.39/h (0.14–0.73), bipolar controls 2.35/h (0.38–5.94), controls with separate eye channels 0.56/h (0.32–0.80). In the bipolar controls the real-time CNN made more events at the stricter 70% threshold (40) than at 90% (27), all from n10: hits within 3 s merge into one event, so on a very large, partly saturated trace a stricter threshold can split long runs into more events.
- **Wake.** With whole-night normalisation the CNN made 3.4–39.4 false alarms per hour of wake across the four groups (narcolepsy 30.3, RBD 3.4, bipolar controls 11.7, controls with separate eye channels 39.4; HMC and Sleep-EDF in S2).

**Caveats.** Narcolepsy is only 5 nights and the bipolar controls only 11.7 h of REM, so their intervals are wide. Amplifiers and montages differ between groups, so lab, montage and disease are only partly separated. RBD patients are older and lack the usual muscle atonia in REM. These are false-alarm rates, not tests of disease effects. Script: `scripts/run_fa_cap.py`; plan: `docs/cap_plan.md`; results: `results/fa_cap.json`, with every table, per-night rates and rates by stage in `results/fa_cap_SUMMARY.md`.

## References
Works cited here are listed in the main text, except:

- Vallat R, Walker MP (2021). An open-source, high-performance tool for automated sleep staging. *eLife* 10:e70092. doi:10.7554/eLife.70092.
- Voss U, Holzmann R, Tuin I, Hobson JA (2009). Lucid dreaming: a state of consciousness with features of both waking and non-lucid dreaming. *Sleep* 32(9):1191–1200. doi:10.1093/sleep/32.9.1191.
