# Supplement: False alarms in automatic detection of lucid-dream eye signals across REM sleep datasets

**Shivaum Shekhar Sharma**, Manipal Institute of Technology, Bengaluru, India

These sections hold analyses moved out of the main text for length. Section numbers with § refer to the main text. Sections S5, S7, S8, S10 and S11 were added after the registered check and were not registered.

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

- **Wake dominates for every detector.** The saccade chain reaches 86/h in Sleep-EDF wake. In the CAP groups the CNN's wake rate ranged more widely, from 3.4 to 39.4/h (S10).
- **Normalising over the whole recording doubles the CNN's REM false alarms on HMC** (0.46 → 1.0/h). A deployed system should normalise over REM it has detected.

## S3. The same benchmark under a real-time pipeline
The pipeline above cannot run live: its filters are zero-phase (they use future samples) and its normalisation uses all of a night's REM. We therefore redid the whole benchmark under a causal pipeline:
- forward-only band-pass and velocity filters;
- a running robust scale (1.4826 × MAD) over the most recent 15 min of REM seen so far, updated every 30 s, with nothing detected before 2 min of REM history exists (that warm-up is excluded from both events and hours);
- both CNNs retrained on causally processed training nights;
- thresholds recalibrated the same way as before (§4.3).

Scored REM still stands in for live sleep staging (§6.3). The resampling filter adds a fixed 0.2 s latency. False alarms per hour of REM at the 90% synthetic-sensitivity threshold:

| Detector | HMC offline | HMC real-time (10.6 h) | Night-bootstrap CI | Sleep-EDF offline | Sleep-EDF real-time (30.5 h) | Night-bootstrap CI |
|---|---|---|---|---|---|---|
| CNN (primary) | 0.46 | **0.09** (1 event) | 0.00–0.35 | 0.54 | **0.07** (2) | 0.00–0.16 |
| cnn_all | 1.66 | 1.70 (18) | 0.92–2.69 | 0.96 | 0.62 (19) | 0.24–1.10 |
| Saccade chain | 34.8 | 17.0 (180) | 13.1–21.2 | 13.6 | 4.3 (130) | 2.6–6.1 |
| Template match | 139.7 | 94.9 (1004) | 85.4–106.0 | 92.0 | 82.3 (2514) | 75.3–90.4 |

**Findings.**
- The ranking is unchanged, and the CNN stays below 1/h in both populations.
- Every rate is lower or about the same in real-time mode. We do not read this as the live pipeline being better. The thresholds were recalibrated under it, and the CNN rates rest on 1–2 events, so we read them as low on these two sets, not as a rate that holds elsewhere: under the same pipeline the bipolar CAP controls gave 2.35/h (S10). After real prompts the real-time CNN made no detections (§5.2), so its sensitivity to real signals is unknown.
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
The CNN made no detections after real prompts. We tested whether three changes to the signal would by themselves make it fail, without using TWC_USA again. Real saccades came from a public waking EOG dataset (Malta EOG Dataset 1; Barbara et al., 2020): 6 adults made 300 guided saccades each, recorded as bipolar horizontal EOG from the outer eye corners. EOG gain was 8.6–25.3 µV per degree across people (linear fit, r ≥ 0.98). We extracted 1,175 saccades of at least 8°. They rise from 10% to 90% in 40–60 ms and overshoot by a median of 7% (90th percentile 15%); our synthetic base shape has no overshoot. Left-right signals built from these real shapes, with sizes set by the measured gains and 10–25° excursions, were injected into held-out HMC REM and scored at the frozen 90% thresholds:

| Signals injected | Recording condition | CNN caught | CNN false alarms/h on HMC REM |
|---|---|---|---|
| Synthetic base shape | bipolar, REM normalisation (benchmark) | 1.00 | 0.46 |
| Real shapes, relative size | bipolar, REM normalisation | 0.97 | 0.46 |
| Real shapes, real µV size | bipolar, REM normalisation | 0.98 | 0.46 |
| Real shapes, real µV size | bipolar, whole-recording normalisation | 1.00 | 1.01 |
| Real shapes, half the µV size (one electrode) | single eye vs mastoid (as in most of TWC_USA), REM normalisation | 0.93 | 0.74 |
| Real shapes, half the µV size (one electrode) | single eye vs mastoid, whole-recording normalisation | 0.96 | 0.74 |

Rows 1–2: 300 injections each; rows 3–6: 240 each. These are injection results. They show how the CNN does under the changes tested: real waking saccade shape, real size, a single-eye montage and whole-recording normalisation each left it catching at least 93% of injected signals. They do not rule out shape, size or montage effects in sleep. Dreamers may signal with smaller or uneven excursions, irregular pacing, or within bursts of ordinary rapid eye movements, and sleep recordings differ from waking ones in other ways. Only in-sleep recordings with known signal times can show this.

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

Two further assumptions are swept: **correlated misperceptions**, where a misperceived answer is repeated on the next prompt with probability ρ (default 0), and **wake taken for REM**, where each lucid dream comes with extra monitored minutes that are really wake, during which the detector false-alarms at its measured wake rate (S2).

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

Over the 4,000 simulated lucid dreams, asking twice at 0.46/h gave 251 correct and 6 wrong answers (precision 97.7%), or one correct answer per 16 lucid dreams.

**Requirement curve (Figure 3).** False alarms here are evenly spread (Poisson); S11 shows what clustering does. A plain menu never reaches precision 0.9 at any false-alarm rate on the grid (at most 0.70), because dreamer misperceptions alone cap it. With answers asked twice, precision stays at 0.9 or above up to about 2 false alarms per hour at sensitivity 0.5, about 3/h at 0.6–0.8 and about 5/h at 0.9–1.0. At sensitivity 0.8 a plain menu's precision falls from 0.58 at 1/h to 0.48 at 2/h and 0.23 at 5/h; asking twice gives 0.98 at 1/h, 0.95 at 3/h and 0.88 at 5/h. At sensitivity 0.5 it gives 0.96, 0.89 and 0.72. Near the boundary, cells were rerun with 10,000 lucid dreams each.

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

**Caveats.** Narcolepsy is only 5 nights and the bipolar controls only 11.7 h of REM, so their intervals are wide. Age, amplifiers and electrode setup differ between groups as well as diagnosis, so differences between groups should not be read as effects of disease. Script: `scripts/run_fa_cap.py`; plan: `docs/cap_plan.md`; results: `results/fa_cap.json`, with every table, per-night rates and rates by stage in `results/fa_cap_SUMMARY.md`.

## S11. Checks added on 22 December 2026 (exploratory, added after the registered analysis)
These checks were added in response to a critical review of the preprint, after every earlier result was known. None was registered. The registered and corrected results in §5.2 are unchanged. Outputs: `results/revision_2026-12-22/`.

**(a) End-of-file artifact removed before filtering.** The correction in §5.2 cut the last 2 s of the filtered trace. The filter runs in both directions, so the artifact could already have spread backwards (Figure S2). Here the last 1, 2 or 5 s of the raw signal are cut first, then everything is recomputed. Prompt times count from the start of the file and do not move. Each cell gives detections in answer windows / control windows, then count matches.

| Pipeline | Detector | Threshold | Registered | Corrected (2 s, after filter) | Raw first, 1 s | Raw first, 2 s | Raw first, 5 s |
|---|---|---|---|---|---|---|---|
| offline | CNN | 90% | 8 / 0; 0 | 0 / 0; 0 | 0 / 0; 0 | 0 / 0; 0 | 0 / 0; 0 |
| offline | CNN | 70% | 0 / 0; 0 | 0 / 0; 0 | 0 / 0; 0 | 0 / 0; 0 | 0 / 0; 0 |
| offline | cnn_all | 90% | 18 / 3; 1 | 6 / 3; 2 | 6 / 3; 2 | 6 / 3; 2 | 5 / 3; 2 |
| offline | cnn_all | 70% | 5 / 0; 0 | 0 / 0; 0 | 0 / 0; 0 | 0 / 0; 0 | 0 / 0; 0 |
| offline | Saccade chain | 90% | 18 / 6; 8 | 18 / 6; 8 | 19 / 6; 8 | 18 / 6; 8 | 18 / 6; 8 |
| offline | Saccade chain | 70% | 6 / 4; 3 | 6 / 4; 3 | 6 / 4; 3 | 6 / 4; 3 | 6 / 4; 3 |
| offline | Template | 90% | 111 / 79; 22 | 108 / 79; 23 | 109 / 79; 23 | 108 / 79; 23 | 107 / 76; 23 |
| offline | Template | 70% | 62 / 28; 18 | 61 / 28; 19 | 61 / 28; 19 | 61 / 28; 19 | 60 / 26; 19 |
| real-time | CNN | 90% | 1 / 0; 0 | 0 / 0; 0 | 0 / 0; 0 | 0 / 0; 0 | 0 / 0; 0 |
| real-time | CNN | 70% | 0 / 0; 0 | 0 / 0; 0 | 0 / 0; 0 | 0 / 0; 0 | 0 / 0; 0 |
| real-time | cnn_all | 90% | 3 / 2; 0 | 0 / 2; 0 | 0 / 2; 0 | 0 / 2; 0 | 0 / 2; 0 |
| real-time | cnn_all | 70% | 0 / 0; 0 | 0 / 0; 0 | 0 / 0; 0 | 0 / 0; 0 | 0 / 0; 0 |
| real-time | Saccade chain | 90% | 9 / 4; 5 | 9 / 4; 5 | 9 / 4; 5 | 9 / 4; 5 | 9 / 4; 5 |
| real-time | Saccade chain | 70% | 2 / 2; 1 | 2 / 2; 1 | 2 / 2; 1 | 2 / 2; 1 | 2 / 2; 1 |
| real-time | Template | 90% | 57 / 45; 16 | 55 / 45; 17 | 56 / 45; 17 | 55 / 45; 17 | 55 / 43; 17 |
| real-time | Template | 70% | 34 / 18; 12 | 33 / 18; 13 | 33 / 18; 13 | 33 / 18; 13 | 32 / 18; 13 |

Cutting 2 s before or after filtering gives the same counts everywhere. The 2 s cut drops one prompt that falls inside it; the 5 s cut drops five.

![Figure S2](figures/figS2_end_artifact.png)

**Figure S2.** The end-of-file artifact in one recording (case05). Top: raw trace, flat at the file's limit for the last second. Middle: after filtering, with and without the 2 s cut. Bottom: cut after filtering against cut before filtering. The two differ slightly in the last 2 s that are kept. The dotted line marks a CNN detection in the registered run.

**(b) Which movement chain is counted.** The registered counter takes the longest chain of alternating movements near a detection. That chain need not overlap the detection, and two detections can be given the same chain. Below, "overlap" requires the chain to overlap the detection, and "once" credits each chain once. The last columns keep only prompts whose correct answer is 2 or more, because the detectors are not built for single movements. Corrected run; cells are matches (chance mean; p). Raw-first gives the same values.

| Pipeline | Detector | Threshold | Original scoring | Overlap | Once | Overlap and once | Answers ≥ 2 | Answers ≥ 2, overlap and once |
|---|---|---|---|---|---|---|---|---|
| offline | cnn_all | 90% | 2 (1.7; 0.674) | 2 (1.7; 0.674) | 2 (1.7; 0.674) | 2 (1.7; 0.674) | 2 (1.7; 0.674) | 2 (1.7; 0.674) |
| offline | Saccade chain | 90% | 8 (6.1; 0.218) | 8 (6.1; 0.218) | 8 (6.1; 0.218) | 8 (6.1; 0.218) | 8 (6.3; 0.245) | 8 (6.3; 0.245) |
| offline | Saccade chain | 70% | 3 (1.8; 0.167) | 3 (1.8; 0.167) | 3 (1.8; 0.167) | 3 (1.8; 0.167) | 3 (1.8; 0.167) | 3 (1.8; 0.167) |
| offline | Template | 90% | 23 (19.8; 0.220) | 20 (15.9; 0.130) | 22 (17.8; 0.134) | 19 (14.6; 0.112) | 14 (10.5; 0.114) | 12 (9.4; 0.185) |
| offline | Template | 70% | 19 (11.5; 0.008) | 17 (10.1; 0.011) | 17 (10.9; 0.024) | 15 (9.7; 0.035) | 13 (7.9; 0.019) | 11 (7.6; 0.084) |
| real-time | Saccade chain | 90% | 5 (3.4; 0.235) | 5 (3.4; 0.235) | 5 (3.4; 0.235) | 5 (3.4; 0.235) | 5 (3.4; 0.235) | 5 (3.4; 0.235) |
| real-time | Saccade chain | 70% | 1 (0.5; 0.508) | 1 (0.5; 0.508) | 1 (0.5; 0.508) | 1 (0.5; 0.508) | 1 (0.5; 0.508) | 1 (0.5; 0.508) |
| real-time | Template | 90% | 17 (9.2; 0.002) | 17 (9.0; 0.002) | 17 (9.1; 0.002) | 17 (9.1; 0.002) | 11 (7.0; 0.040) | 11 (7.1; 0.044) |
| real-time | Template | 70% | 13 (6.8; 0.007) | 13 (6.5; 0.005) | 12 (6.6; 0.014) | 12 (6.6; 0.014) | 9 (5.3; 0.035) | 8 (5.4; 0.104) |

The CNN had no detections to score. Template matching's secondary matches weaken: with all three restrictions only the real-time 90% case stays below p = 0.05, before any correction for multiple tests. Every scored detection, with its time, its prompt, the span of its chain and its count, is in `twc_events.csv`.

**(c) Permuting whole prompts.** One prompt can hold several detections, and the registered test shuffles answers across detections as if they were independent. Here all detections of a prompt move together, and answers are swapped only within the same protocol version (cases 01–08 and 09–33 use different question keys). Permuting only within blocks that share the same question would hold the answer fixed and test nothing, so we instead treated consecutive repeats of one question as a single unit. The last column also permutes prompts without detections. Corrected run.

| Pipeline | Detector | Threshold | Detections (prompts) | Registered test, p | By prompt, p | By run of one question, p | All prompts, p |
|---|---|---|---|---|---|---|---|
| offline | cnn_all | 90% | 6 (6) | 0.674 | 0.674 | 0.674 | 0.798 |
| offline | Saccade chain | 90% | 18 (17) | 0.218 | 0.210 | 0.210 | 0.156 |
| offline | Saccade chain | 70% | 6 (6) | 0.167 | 0.167 | 0.167 | 0.248 |
| offline | Template | 90% | 108 (71) | 0.220 | 0.212 | 0.190 | 0.203 |
| offline | Template | 70% | 61 (50) | 0.008 | 0.009 | 0.009 | 0.017 |
| real-time | Saccade chain | 90% | 9 (8) | 0.235 | 0.219 | 0.219 | 0.085 |
| real-time | Saccade chain | 70% | 2 (2) | 0.508 | 0.508 | 0.508 | 0.331 |
| real-time | Template | 90% | 55 (47) | 0.002 | 0.002 | 0.001 | 0.002 |
| real-time | Template | 70% | 33 (30) | 0.007 | 0.015 | 0.015 | 0.010 |

**Answer key.** The dataset's text says the early participants' answers lay between 1 and 6. Its key for cases 01–08 also lists 6 + 1 (code 4) and 8 − 0 (code 13). In the prompts actually given, code 4 never occurs and code 13 occurs once. We do not claim an encoding error; that one prompt simply cannot be answered within the stated range.

| Correct answer | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 |
|---|---|---|---|---|---|---|---|---|
| Cases 01–08, prompts | 3 | 0 | 4 | 5 | 5 | 3 | 0 | 1 |
| Cases 09–33, prompts | 20 | 28 | 49 | 11 | 0 | 0 | 0 | 0 |

The full table by code is in `answer_code_table.csv`.

**(d) Control weighting.** The registered excess multiplies one pooled control rate by all the time after prompts. "Within recording" uses each recording's own control rate. One recording has no control windows and is left out of the within-recording figure. Intervals resample the 13 participants, keeping each person's recordings together (100,000 draws). The shifted column moves each recording's prompts by a random amount, wrapping at the end, and repeats the procedure 2,000 times: a mean far from 0 is bias in the method. Offline pipeline, raw-first run (same counts as the corrected run).

| Detector | Threshold | Prompts with detections | Pooled excess (95% CI) | Shifted: mean (95% range) | Within-recording excess (95% CI) | Shifted: mean (95% range) |
|---|---|---|---|---|---|---|
| CNN | 90% | 0 | 0 | — | 0 | — |
| CNN | 70% | 0 | 0 | — | 0 | — |
| cnn_all | 90% | 6 | 3.9 (−0.9 to 8.2) | 0.4 (−2.2 to 3.4) | 4.2 (−0.5 to 8.6) | 0.9 (−0.9 to 3.9) |
| cnn_all | 70% | 0 | 0 | — | 0 | — |
| Saccade chain | 90% | 17 | 13.7 (0.4 to 30.9) | 2.5 (−4.1 to 9.5) | 12.6 (1.0 to 26.6) | 1.8 (−5.1 to 9.1) |
| Saccade chain | 70% | 6 | 3.1 (−0.7 to 7.0) | 0.9 (−2.2 to 4.7) | 3.9 (0.6 to 7.8) | 0.6 (−1.7 to 3.7) |
| Template | 90% | 71 | 51.7 (20.4 to 82.0) | 10.0 (−14.7 to 39.2) | 33.3 (−1.2 to 70.5) | 1.9 (−23.7 to 27.3) |
| Template | 70% | 50 | 41.0 (13.5 to 72.6) | 4.5 (−11.0 to 23.8) | 37.8 (14.2 to 62.5) | 0.8 (−17.4 to 19.8) |

At the primary threshold, template matching's within-recording interval includes zero. In the real-time pipeline its excess is 22.9 pooled (−2.8 to 43.5) and 15.9 within recordings (−29.1 to 50.2) at 90%.

**(e) Is the real-time pipeline causal?** The detectors in that pipeline use only the past, but the registered count of movements used a velocity scale from the whole recording. With a past-only scale, 5 of template matching's 55 counts change at the 90% threshold and 3 of 33 at 70%; its matches go from 17 to 16 (p = 0.002 to 0.012) and from 13 to 12 (p = 0.007 to 0.014). No other detector's count changes. We then reran the pipeline on growing pieces of each recording (one every 97 s) and compared every decision issued by then, 9 s after its detection, with the full run: 2,582 decisions, 0 changed. The 9 s delay is needed because the counter reads up to 8 s after a detection. Leaving the 2 min warm-up out of the observed time in both conditions takes 0.45 min from answer windows and 5 min from control windows; template matching's excess goes from 22.9 to 20.9 at 90%, and the saccade chain's from 6.1 to 6.0.

**(f) Session replay with real alarm times (simulated).** Alarms are replayed in time order. Each simulated lucid dream sits in a random hour of REM taken from the alarm record of the 134 further HMC nights. One session can be open at a time; it ends at a committed answer or after 180 s, and a 60 s lockout follows. An alarm during a silent prompt is read as a random answer. Opening sensitivity, answer sensitivity and counting accuracy are separate settings (0.8, 0.8 and 1.0 by default). There are 10,000 lucid dreams per cell. Different thresholds of the CNN give the different rates. "Even" replaces the real times with the same number of alarms spread at random.

| CNN false alarms/h | Precision, real times, plain | Precision, real times, ask twice | Precision, even, ask twice | Correct per lucid dream, real times, ask twice | False sessions per lucid dream, real times, plain |
|---|---|---|---|---|---|
| 0.26 | 0.59 | 0.79 | 0.98 | 0.061 | 0.13 |
| 0.60 | 0.53 | 0.68 | 0.97 | 0.062 | 0.28 |
| 0.66 | 0.51 | 0.70 | 0.97 | 0.059 | 0.38 |
| 0.84 | 0.48 | 0.72 | 0.97 | 0.056 | 0.54 |
| 1.18 | 0.44 | 0.70 | 0.96 | 0.054 | 0.74 |
| 1.51 | 0.40 | 0.70 | 0.92 | 0.056 | 0.98 |
| 1.94 | 0.33 | 0.67 | 0.92 | 0.057 | 1.27 |
| 2.95 | 0.26 | 0.54 | 0.87 | 0.053 | 1.85 |
| 5.59 | 0.14 | 0.30 | 0.66 | 0.047 | 3.24 |
| 14.26 | 0.05 | 0.10 | 0.19 | 0.047 | 6.55 |
| 89.03 | 0.01 | 0.01 | 0.01 | 0.032 | 20.72 |

Settings changed one at a time, at the frozen threshold (1.18/h) with real alarm times and answers asked twice:

| Setting | Precision | Correct per lucid dream |
|---|---|---|
| default | 0.70 | 0.054 |
| opening sensitivity 0.5 | 0.61 | 0.036 |
| opening sensitivity 1.0 | 0.78 | 0.068 |
| answer sensitivity 0.5 | 0.47 | 0.023 |
| answer sensitivity 1.0 | 0.77 | 0.078 |
| counting accuracy 0.8 | 0.63 | 0.037 |
| counting accuracy 0.9 | 0.68 | 0.048 |
| chance a misperception produces an eye signal 0.0 | 0.73 | 0.054 |
| chance a misperception produces an eye signal 0.25 | 0.72 | 0.052 |
| chance a misperception produces an eye signal 0.5 | 0.71 | 0.057 |
| chance a misperception produces an eye signal 0.75 | 0.71 | 0.054 |
| response rates of the USA team's math trials (6 correct and 1 wrong of 31) | 0.69 | 0.061 |
| lockout, s 0 | 0.66 | 0.056 |
| lockout, s 300 | 0.84 | 0.054 |
| longest session, s 120 | 0.79 | 0.045 |
| longest session, s 300 | 0.63 | 0.069 |

Only one combination in the whole grid reached 0.9 with real alarm times: a 300 s lockout at 0.26/h (0.94). The result depends on a few nights:

| CNN false alarms/h | All nights | Without the worst night | Without the five worst | Night-bootstrap 95% CI, all nights |
|---|---|---|---|---|
| 0.26 | 0.83 | 0.99 | 0.99 | 0.54–0.99 |
| 0.60 | 0.69 | 0.89 | 0.99 | 0.45–0.99 |
| 1.18 | 0.73 | 0.90 | 0.95 | 0.49–0.95 |

This is a separate set of runs with the nights joined in another order, so the "all nights" column differs from the first table by up to 0.04; that is simulation noise. Real alarms are taken from nights with nobody signalling, and we assume they would arrive the same way around a lucid dream.

## References
Works cited here are listed in the main text, except:

- Vallat R, Walker MP (2021). An open-source, high-performance tool for automated sleep staging. *eLife* 10:e70092. doi:10.7554/eLife.70092.
- Voss U, Holzmann R, Tuin I, Hobson JA (2009). Lucid dreaming: a state of consciousness with features of both waking and non-lucid dreaming. *Sleep* 32(9):1191–1200. doi:10.1093/sleep/32.9.1191.
