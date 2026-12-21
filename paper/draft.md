# An open benchmark of eye-signal detectors for talking with lucid dreamers: false alarms on real sleep and a label-free check on real answers

**Shivaum Shekhar Sharma**  
Manipal Institute of Technology, Bengaluru, India  
Correspondence: shivaum.mitblr2023@learner.manipal.edu

*Preprint, December 2026. Not peer reviewed.*

**Keywords:** lucid dreaming; electrooculography; eye-signal detection; REM sleep; false alarms; benchmark; pre-registration

---

## Abstract

Lucid dreamers can answer questions from inside a dream with deliberate left-right eye movements (Konkoly et al., 2021), but a human expert read every signal. A home device or dialogue agent needs an automatic detector. Published detectors are closed and report no false-alarm rate (Raduga et al., 2026) or were tested only on awake people (Amo et al., 2025). We test three detectors (saccade chain, template match, small 1D CNN), trained only on synthetic signals, on open real data. On REM sleep with nobody signalling, the CNN makes 0.46 false alarms per hour (HMC, 8 held-out nights; 95% CI 0.15–1.08) and 0.54/h (Sleep-EDF, 20 nights); the saccade chain makes 13.6–34.8/h and template matching 92–140/h. On real dreamers' answers (TWC_USA: 22 recordings, 129 maths prompts) a label-free check, registered before it was run, asked whether movement counts after each prompt match its known answer more often than chance. After a disclosed correction for a file-end artifact, the CNN detected no answers. The rule-based detectors fired more after prompts than in control windows, which may reflect cue-evoked arousals as well as answers, and at the primary threshold no detector's counts beat chance. Only about 6 correct answers were scored in these recordings, so the null is weak: the CNN's sensitivity could still be up to 46%. A simulator using the measured rates shows that the false-alarm rate decides whether a session is usable: at about 35/h a plain menu commits about 19 wrong answers per real lucid dream. About 1 bit gets through per lucid dream, so menus should offer 2–4 options. Code, thresholds and the registration are public.

---

## 1. Introduction

**The capability.** Konkoly et al. (2021) showed across four labs that lucid dreamers can perceive questions during REM sleep and answer with eye movements or facial muscles. Of 158 prompts during verified lucid REM, 29 (18%) got a correct answer, 5 a wrong one, 28 an ambiguous one and 96 (61%) none.

**The gap.** Every answer in that work was scored offline by experts who knew when each prompt was given. A system that talks back in real time, at home, without an expert, has to decide alone and in the moment whether a deliberate signal occurred. Two things make that hard:
1. Ordinary REM sleep is full of rapid left-right eye movements that look like the signal.
2. Lucid-dream time is scarce: only 15 of 57 lab sessions (26%) reached a verified lucid dream in Konkoly et al., so every false alarm and every miss matters.

Recent systems in HCI cue dreamers or detect REM (LuciEntry, DIS '25; DreamCeption, CHI EA '24). The closest prior work, Raduga et al. (2026), detected the eye signal automatically in 14 of 18 verified lucid dreams. It reports no false-alarm rate, and its algorithm and data are not public. Amo et al. (2025) decoded eye gestures with deep networks, but only in awake participants (§2).

**Our argument.** For this channel, a detector's **false-alarm rate on real REM** matters more than its sensitivity or overall accuracy. A false alarm does more than add noise to one answer. It can open a whole dialogue with someone who is not lucid. We make this argument quantitative.

**Contributions.**
1. **A benchmark** for automatic detection of deliberate horizontal eye signals in sleep. Training uses synthetic data only. Testing uses real false alarms in two populations and a label-free check on real in-dream answers, under pre-registered rules.
2. **Measured false-alarm rates** for three detector families, with night-level uncertainty. At a synthetic operating point (90% sensitivity on injected signals), a small CNN makes 25–300× fewer false alarms than rule-based detectors, and the ranking replicates across populations and under a causal, real-time pipeline. The CNN was trained on the same signal generator used to set that operating point, so the comparison favours it. A registered, label-free check on real dreamers' answers (§4.5, §5.4) shows the cost: the CNN detected none of them.
3. **Diagnostics of the miss.** A synthetic stress test on signal shape shows where the learned detector should fail (fast rhythms, smooth sweeps), recorded before any detector was run on real in-dream signals. A second diagnostic with real waking saccades rules out shape, size and montage as the cause of the real-signal miss.
4. **A whole-night session simulator** fed with measured rates. Under stated model assumptions, it shows which dialogue safeguards help (repeat-to-confirm, if errors are independent) and which do not (echo handshakes, early stopping), and that the dreamer's response rate is the largest lever on useful output.

---

## 2. Related work

- **Two-way dream communication.** Konkoly et al. (2021) report four independent teams (France, Germany, the Netherlands, USA) and 36 people, with 158 communication attempts. LRLR eye signals were first used to verify lucidity during REM by LaBerge et al. (1981). Carr et al. (2020) induced lucid dreams in a single lab nap by pairing pre-sleep training with REM stimulation. Raduga (2021) showed that pre-agreed chin (submentalis EMG) movements can signal lucidity: 4 of 5 volunteers were verified with both eye and chin signals. He also notes that spontaneous phasic chin bursts could mimic a signal, but measures no false-alarm rate. That is the gap our benchmark fills for eye signals. Raduga et al. (2026) ran an automatic server with 7 experienced lucid dreamers at home over two nights. A custom algorithm detected the pre-agreed left-right-left eye signal (with low chin EMG) in 14 of 18 PSG-verified lucid dreams (78%). The server then sent a word, and the dreamer repeated it through facial EMG (Remmyo). Six exchanges succeeded (33% of 18). In 4 of 18 dreams (22%), the dreamer heard sounds or words that were part of the dream and had not been sent. This is the closest prior work. It reports no false-alarm rate, and its algorithm and data are not public. Amo et al. (2025) built two deep-network decoders for horizontal and vertical eye gestures: a CNN gesture classifier, and a transformer that decodes sentences typed on a grid. They reached 77.6% and 97.6% gesture accuracy in two pilot studies with awake participants. They did not test them in sleep and report no false-alarm rate.
- **Devices and HCI.**
  - LuciEntry (Wang et al., DIS '25) uses OpenBCI and YASA for REM-triggered cues. It does no LRLR detection and reports no accuracy against PSG.
  - DreamCeption (CHI EA '24) mentions an "LR signal" but describes no detection method or accuracy.
  - Dreamento (Jafarzadeh Esfahani et al., 2023) is open-source real-time tooling for the ZMax headband.
  - Hobby projects (dreamphone, OpenLD) decode EOG without validation.
- **Eye-movement detection in sleep.** Yetton et al. 2016 detect general REM eye movements (78.1% recall, 82.6% precision, against three expert scorers). That is a different target: all eye movements, not deliberate signals.
- **Low-bandwidth communication and LLMs.** Language models speed up text entry for eye-gaze users with ALS (SpeakFaster; Cai et al., 2024: 29–60% faster than baselines, 2 ALS users) and suggest words in a P300 speller (ChatBCI; Hong et al., 2024). We use them only to motivate the information budget (§6.3).
- **Open data.** The DREAM database (Wong et al., 2025) collects sleep recordings with dream reports from many labs. Of the datasets it lists (version 10), only two contain deliberate in-dream eye signals: TWC_USA and a Donders set whose event markers were lost in conversion. Larger lucid-dreaming collections exist (e.g. Demirel et al., 2025) but are shared on request. We found no public, annotated set of in-dream eye signals in searches of the literature, GitHub and the web.

---

## 3. Data

| Set | Role | People | Recordings | Rate | Horizontal EOG | Notes |
|---|---|---|---|---|---|---|
| HMC (PhysioNet) | CNN training (8 nights), false-alarm test (8 nights) | clinical referrals, whole cohort 53.9 ± 15.4 y | 16 of 151 | 256 Hz | left and right eye channels | 10.85 h REM in test nights. |
| Sleep-EDF sleep-cassette | second false-alarm test, never trained on | healthy, 25–34 y, 10 F / 10 M | 20 (first night of subjects 0–19) | 100 Hz | `EOG horizontal` (EEG Fpz-Cz, Pz-Oz) | 31.2 h REM, R&K stages mapped to AASM |
| TWC_USA (DREAM database) | label-free real-signal check, held out | 19 people | 33 (22 with maths prompts) | 1000 Hz | R-HEOG (mastoid ref.) | 129 timestamped maths prompts. No signal markers. CC BY 4.0. |
| Donders (DREAM) | **not used** | 5 | 7 | 500 Hz | yes | No event markers; requested from the authors. |
| Malta EOG Dataset 1 (University of Malta) | real waking saccade shapes, diagnostic only (§5.6) | 6 healthy adults, 24.7 ± 3.1 y | 6 × 300 guided saccades | 256 Hz | bipolar, outer eye corners | Targets within ±23°, labelled per saccade. |

**HMC nights.** SN001–SN017 except SN014 (16 nights). The first 8 nights train the CNN; SN009–SN017 (8 nights) are held out for testing.

**Horizontal EOG.** HMC: E1 minus E2, both referenced to M2. Sleep-EDF: the `EOG horizontal` channel. TWC_USA: L-HEOG minus R-HEOG where both exist (cases 30–33); otherwise R-HEOG against the mastoid.

**Preprocessing.**
- Every trace is band-passed 0.3–15 Hz (2nd-order Butterworth, zero-phase) and resampled to 50 Hz (polyphase).
- REM runs shorter than 60 s are dropped.
- Each recording is normalised by a robust scale: 1.4826 × the median absolute deviation of the trace. A second robust scale is computed on velocity: the trace low-passed at 8 Hz, then differentiated.
- In the false-alarm sets the scales are computed over REM only. TWC_USA has no staging, so it is normalised over the whole recording (a limitation; see §5.2 and §6.4).

---

## 4. Methods

### 4.1 Target signal
A **deliberate horizontal eye signal of 2 or more full left-right movements**. This covers the LRLR lucidity signal and counted answers of 2 or more. Single-movement answers cannot be told apart from ordinary REM. The detectors are not built for them; in the arithmetic check (§4.5) they count against the detector.

### 4.2 Detectors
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
  - Training set: 12,000 balanced windows from the 8 training nights' REM. Positives are 2–3-cycle base-shape signals (§4.4) injected at 0.5–2.5× that night's 99th-percentile absolute REM amplitude (log-uniform). In 30% of them the injected signal is clipped at 60% of its amplitude. Negatives are random REM windows.
  - Scoring uses raw logits, because sigmoid outputs saturate at 1.0 in float32 and create ties.
- **(c′) cnn_all (secondary).** Same recipe, but the positives are drawn evenly from all seven shape families (§4.4), with its own random stream. Registered as secondary on 2026-12-14, before any detector was run on TWC_USA.

None of the detectors uses peak height alone, so that signals flattened by amplifier saturation would still be caught. 

### 4.3 Thresholds and false-alarm measurement
Each detector's threshold is set where its **synthetic** sensitivity on held-out HMC nights reaches 90% (primary) or 70%. Sensitivity here is measured on 600 base-shape injections of 2–4 cycles into 30 s stretches of test-night REM, half of them clipped at 60% amplitude. A detector catches an injection if its score peaks above threshold between onset and 1 s after offset. Thresholds are stored to 3 decimals (`results/fa_benchmark_hmc.json`), and every later score uses the stored values. Synthetic sensitivity is used only to set operating points and is **never reported as a result**. Two caveats follow from this design. First, the CNN was trained on the same generator, while the rule-based detectors' internal settings were fixed by hand and not tuned on it, so this operating point favours the CNN; the fair comparison needs real sensitivity. The TWC_USA check (§4.5) gives a first real-signal comparison, and a matched-sensitivity comparison needs the original authors' per-trial scoring. Second, the calibration injections go into the same held-out HMC nights whose false alarms are then counted, a mild form of leakage. Sleep-EDF, on which nothing was calibrated or tuned, is the clean replication. A false alarm is any detection in REM from these datasets, where nobody is signalling. Rates are given per hour of REM with:
- an exact Poisson 95% CI, and
- a night-level bootstrap 95% CI (4,000 resamples of nights, ratio of summed events to summed REM hours), which we treat as the honest one because false alarms cluster within nights.

### 4.4 Shape stress test (synthetic, diagnostic only)
Seven shape families: base, fast (fixations 0.08–0.25 s), slow (0.8–1.6 s), overshoot plus drift, asymmetric, via-centre, and smooth sinusoidal sweeps. These are our assumptions, not fitted to data. All detectors are compared at a **fixed false-alarm rate on real held-out HMC REM** (1/h and 5/h), with 150 injections per family. CNN variants: base-only, all families, and leave-one-family-out.

### 4.5 Real-signal check on TWC_USA, without hand labels
TWC_USA marks every math prompt in its Status channel (codes 1–20), and the dataset's documentation gives the problem behind each code. So the correct answer to every prompt, a number of left-right movements, is known without anyone reading the traces. We use this in place of hand labels, which removes the problem of the designer also being the rater. The check was registered before any detector was run on TWC_USA (§8).
- **Answer windows** run from each prompt to 40 s after it, merged across bursts of prompts. **Control windows** are 40 s long, at least 60 s from every prompt, and within 300 s of one, so that they fall in the same sleep period. TWC_USA has no staging.
- **Primary outcome: arithmetic agreement.** Each detection in an answer window is assigned to the latest prompt within 40 s. A fixed counter reads its number of left-right movements from alternating velocity peaks (at least 4 robust units and 40% of the largest peak nearby, gaps ≤ 1.5 s; count = saccades ÷ 2). We count exact matches with the correct answer and compare them with a permutation null, shuffling the answers across those detections 10,000 times. The counter was set on synthetic signals only, where it reads 89–98% of counts exactly (1–5 movements, injected into real HMC REM). This test needs no control windows, so differences between sleep stages cannot drive it.
- **Secondary outcomes.**
  - Detections per minute in answer windows vs control windows (rate ratio, and excess detections with a case-level bootstrap CI).
  - Detections in the 60 s before each burst of prompts, where the lucidity signal usually falls.
  - The detection rate in control windows, an upper bound on false alarms.
  - The real-time pipeline.

  On HMC with fake prompt times, template matching showed a rate ratio of 1.7, so the rate comparison is descriptive only.
- **Reference.** The original authors scored each attempt by a 4-rater consensus. For the USA team, 31 trials fell in signal-verified lucid REM: 6 correct, 1 incorrect, 5 ambiguous, 19 with no response (Konkoly et al., 2021, Table 2). We report our numbers next to theirs. The authors shared their per-trial scoring on request after this check had been run (17 December 2026). It covers the maths answers only, without times. A direct sensitivity estimate from it needs its own registration and is not part of this version.
- **Prediction recorded beforehand.** Under whole-recording normalisation, the CNN's false-alarm rate on TWC_USA will be about **1–2/h**, driven by wake.

### 4.6 Session simulator
A whole night is modelled as REM time containing lucid dreams. Spurious input has three sources:
1. **Detector false alarms:** a Poisson process at the measured rate.
2. **Misses:** detector sensitivity is swept over 0.6, 0.8 and 0.95.
3. **Dreamer misperceptions:** the dreamer takes dream content for a prompt and answers it. Such an answer is a genuine deliberate signal, so no detector can reject it. The rate is 4 of 18 lucid dreams (Raduga et al., 2026, Table 1: 'false perceptions of sounds or Remmyo words'). We assume, as Raduga does not report, that a misperceived prompt leads to an answer.

A false alarm during non-lucid REM opens a **false session**. Answer outcomes per prompt follow Konkoly 2021's pooled rates.

The dialogue uses an 8-option menu with a Zipf prior, and four policies are compared:
- fixed list;
- fixed list with the answer asked twice (×2);
- echo handshake, where the dreamer must echo 1..m beeps before a dialogue opens;
- early stop after k silent prompts.

Two further assumptions are swept (§5.7): **correlated misperceptions**, where a misperceived answer is repeated on the next prompt with probability ρ (default 0), and **wake taken for REM**, where each lucid dream comes with extra monitored minutes that are really wake, during which the detector false-alarms at its measured wake rate (§5.2).

Settings: 4,000 simulated lucid dreams per cell, 60 min of monitored REM per lucid dream (an assumption, swept 30–240). Outputs are counted per real lucid dream: correct commits, wrong commits (real sessions and false sessions) and precision.

---

## 5. Results

### 5.1 False alarms on real REM (main result)

False alarms per hour of REM at the 90% synthetic-sensitivity threshold (frozen HMC thresholds, nothing tuned on Sleep-EDF):

| Detector | HMC test (10.9 h) | HMC night-bootstrap CI | Sleep-EDF (31.2 h) | Sleep-EDF night-bootstrap CI |
|---|---|---|---|---|
| CNN (primary) | **0.46** (5 events) | 0.14–0.88 | **0.54** (17) | 0.13–1.06 |
| cnn_all (secondary) | 1.66 (18) | 0.85–2.82 | 0.96 (30) | 0.42–1.64 |
| Saccade chain | 34.8 (378) | 27.9–42.7 | 13.6 (423) | 10.4–16.9 |
| Template match | 139.7 (1516)† | 119.7–162.5 | 92.0 (2871) | 83.5–101.1 |

† At the frozen threshold as stored (0.668, 3 decimals). The benchmark run's unrounded threshold gave 140.7 (1526). Every downstream score (Sleep-EDF, TWC_USA) uses the stored value.

At the 70% threshold: CNN 0.0/h on HMC (Poisson upper bound 0.34) and 0.03/h on Sleep-EDF. Saccade chain 6.9/h on HMC and 0.87/h on Sleep-EDF.

**Findings.**
- The ranking replicates across a clinical and a healthy young population.
- The CNN is the only detector that stays near or below 1/h in both.
- The rule-based detectors vary more between populations: the saccade chain makes 2.5× fewer false alarms on Sleep-EDF.

![Figure 1](figures/fig1_false_alarms.png)

**Figure 1.** False alarms per hour of real REM (log scale) for each detector at its 90% synthetic-sensitivity threshold, on HMC (clinical) and Sleep-EDF (healthy, 25–34 y). Dots are rates; bars are night-level bootstrap 95% CIs. The dashed line marks 1 false alarm per hour. Only the CNN stays at or below it in both populations. Template match on HMC is drawn at the benchmark run's unrounded threshold (140.7/h; 139.7/h at the stored threshold, see the table note).

### 5.2 Which sleep stages produce the false alarms (whole-recording normalisation)

CNN at the 90% threshold, false alarms per hour by stage:

| Set | W | N1 | N2 | N3 | R | All |
|---|---|---|---|---|---|---|
| HMC | 6.1 | 0.4 | 0.1 | 0.2 | 1.0 | 1.2 |
| Sleep-EDF | 8.6 | 1.8 | 0.3 | 0.3 | 0.3 | 1.8 |

- **Wake dominates for every detector.** The saccade chain reaches 86/h in Sleep-EDF wake.
- **Normalising over the whole recording doubles the CNN's REM false alarms on HMC** (0.46 → 1.0/h). A deployed system should normalise over REM it has detected.

### 5.3 The same benchmark under a real-time pipeline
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
- Every rate is lower or about the same in real-time mode. We do not read this as the live pipeline being better. The thresholds were recalibrated under it, and the CNN rates rest on 1–2 events, so the honest summary is "at or below 1/h", not a precise rate. On real answers the real-time CNN found none (§5.4), so its low rate here comes with a complete loss of sensitivity to real signals.
- **Detection delay.** On the calibration injections, the CNNs and the saccade chain fire a median 1.7–2.1 s *before* the signal ends (90th percentile 0.6–0.8 s before), because they need only the first two cycles of a 2–4 cycle signal. Template match fires a median 0.2 s after the end (90th percentile 1.5 s). Delays include each detector's window lookahead and the 0.2 s resampling latency.

Script: `scripts/run_realtime_benchmark.py`; results: `results/realtime_benchmark.json`.

### 5.4 Real-signal check on TWC_USA (registered, run once, then corrected)
The check was registered on OSF before it was run (https://osf.io/cr2yd/) and run once on 2026-12-15. Data: the 22 TWC_USA recordings with math prompts, 129 prompts, 53.7 min of answer windows (54.3 before the correction) and 75.3 min of control windows.

**Deviation from the registration (an error we made, corrected and disclosed).** Every TWC_USA file ends with about 1 s of flat signal at the file's physical limit, a conversion artifact that the dataset's README says to disregard. Our registered answer windows could run to the end of a recording, while control windows keep 60 s from the ends. In the registered run, all 8 CNN detections after prompts sat 0.5–1.0 s before the end of a file, on this artifact. The "near clipping" flag marked the same artifact; TWC_USA has no other samples at its limits, so it shows no amplifier saturation. We reran the registered analysis unchanged except for dropping the last 2 s of every recording. Both results are kept (`results/twc_prompt_check.json`, `results/twc_prompt_check_corrected.json`); the corrected one is reported below.

Offline pipeline, 90% synthetic-sensitivity threshold, corrected:

| Detector | Detections: answer windows / control windows | Excess detections (bootstrap 95% CI) | Exact count matches (null mean; p) | Control-window rate per hour |
|---|---|---|---|---|
| CNN (primary) | 0 / 0 | 0 | — (no detections) | 0 (95% upper 2.9) |
| cnn_all | 6 / 3 | 3.9 (−0.1 to 8.4) | 2 (1.7; 0.67) | 2.4 |
| Saccade chain | 18 / 6 | 13.7 (2.8–27.6) | 8 (6.1; 0.22) | 4.8 |
| Template | 108 / 79 | 51.7 (21.7–79.3) | 23 (19.8; 0.22) | 63 |

Registered (uncorrected) run, for the record: the CNN showed 8 / 0 detections and cnn_all 18 / 3; the CNN's 8 and 12 of cnn_all's were on the artifact. The saccade chain was unchanged, and template matching lost 3 answer-window detections.

**Findings.**
- **The primary prediction failed.** The CNN detected no real answer, offline or in real time. Per the registration, we do not claim it detects real dreamers' answers.
- **The rule-based detectors fire more after prompts than in nearby control windows.** The excess is 14 for the saccade chain and 52 for template matching, with intervals that exclude zero. This does not show that they caught answers. TWC_USA has no staging, and the sound cues can cause brief arousals with eye movements. Such arousals would raise the rate after prompts too. The count test is the part arousals cannot pass, and it failed at the primary threshold. Their rates in control windows (5 and 63 per hour) are far above the 1-per-hour bar.
- **Counts.** At the primary threshold, no detector's counts matched the correct answers above chance. Template matching's did at the 70% threshold (19 vs 11.5 expected, p = 0.008) and in real time (90%: 17 vs 9.2, p = 0.003; 70%: 13 vs 6.8, p = 0.006). These are 3 of 12 secondary count comparisons, uncorrected, and template matching also makes about 60 false alarms per hour in control windows.
- **Figure 2** shows both outcomes for each detector.
- **Lucidity signal before prompting.** In the 60 s before each burst of prompts, the saccade chain fired 0.54 times per minute against 0.08 in control windows. The CNN never fired there.
- **Prediction recorded beforehand.** We predicted 1–2 CNN false alarms per hour on TWC_USA (§4.5). It made none in 75 min of control windows (95% upper bound 2.9/h), so the prediction can be neither confirmed nor ruled out.
- **Reference.** In 31 trials scored as lucid REM, the original authors' 4-rater consensus found 12 responses (Konkoly et al., 2021, Table 2). Our 129 prompts are every prompt marked in the released recordings, lucid or not, so this is a guide to scale rather than a direct comparison.
- **How weak the null is.** Only 6 of those responses were scored correct. Even if all 6 are in the released recordings and the CNN missed every one, 0 of 6 only puts its sensitivity at 0–46% (95% CI, Clopper-Pearson). The result rules out a good detector, not a moderate one. With so few answers, the registered count test also had little chance of passing, even for a detector that works.

![Figure 2](figures/fig3_twc_check.png)

**Figure 2.** The registered check on TWC_USA (corrected run, offline pipeline, 90% synthetic-sensitivity threshold). (a) Detections per hour in answer windows (up to 40 s after a prompt) and in nearby control windows. (b) Detections whose movement count equals the prompt's correct answer, against the mean of a permutation null; p from 10,000 permutations. The CNN made no detections in either window.

**Interpretation.** Real answers exist in these recordings: the original authors scored them. The simple detectors fire more after prompts, but this may be cue-evoked arousals rather than answers, and their counts did not match the answers at the primary threshold. Either way, they run at false-alarm rates far too high for a live system. The CNN, trained and calibrated on synthetic signals, finds none. Its low false-alarm rate on HMC and Sleep-EDF says nothing about usability until it can catch real signals. Section 5.5 warned that unseen signal shapes would defeat it, and real answers are such shapes.

### 5.5 Shape stress test (synthetic; tells us where to look, not how good the detectors are)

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

### 5.6 Real waking saccades in place of synthetic ones (diagnostic)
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

### 5.7 Whole-night simulation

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
- **Wake taken for REM.** At the CNN's measured wake rates (6.1–8.6 false alarms/h), each 15 min of wake per lucid dream adds about 1.5–2.2 false sessions. With answers asked twice, precision stays at 0.89 or above up to 15 min, and is 0.79–0.89 at 30 min and 0.68–0.84 at 60 min; a plain list falls to 0.13–0.30 at 30–60 min. For the saccade chain (wake rate 86/h) wrong commits rise from 1.6 to 14 per lucid dream at 60 min.

![Figure 3](figures/fig2_session_tradeoff.png)

**Figure 3 (simulated).** (a) Wrong and (b) correct commits per real lucid dream as the detector's false-alarm rate varies from 0.1 to 34.8 per hour. Sensitivity is 0.8, the menu has 8 options, and each point is 3,000 simulated lucid dreams. Dotted lines mark the measured HMC rates of the CNN and the saccade chain. Without a safeguard, wrong commits pass 1 per lucid dream at about 5 false alarms/h. At the default dream length (113 s), asking each answer twice gives the fewest wrong commits at every false-alarm rate, and it keeps more correct answers than the echo handshake. Script: `scripts/make_figures.py`; cached rows in `results/fig2_sweep.json`.

---

## 6. Discussion

### 6.1 The false-alarm rate is the gate, and sensitivity is the bottleneck
Across both populations and every simulator assumption, a usable session needs a detector at about **1 false alarm per hour of REM or below**. Above that, false sessions outnumber real ones, and no dialogue policy we tested rescues precision without giving up almost all correct answers. The real-signal check (§5.4) shows the other side. The only detector that meets this bar found no real answers at all, while the detectors that fire more after prompts fire 5–63 times per hour in control windows. None of the detectors tested here has both ≤ 1 false alarm per hour and shown sensitivity to real signals. The waking-saccade diagnostic (§5.6) shows that more realistic saccade shapes and sizes are not enough. Building one needs real in-sleep positive examples for training or calibration, and a separate in-sleep set to test on.

### 6.2 Safeguards (simulated): confirm, don't handshake
These conclusions come from the simulator, not from data.
- **Asking for each answer twice** fixes the error source a clean detector leaves behind, namely answers to misperceived prompts. This assumes the two answers' errors are independent. If a misperceived answer is repeated, the gain shrinks quickly: at a repeat probability of 0.25, precision falls from 0.96 to 0.73, and at 0.5 asking twice is no better than a plain list (§5.7). How often real misperceptions repeat is unknown, so we suggest, untested, that a deployed system vary the question between the two asks (for example, reverse the answer mapping) rather than repeat it.
- **Echo handshakes** cost about 80% of correct answers, because a handshake passes only when the dreamer answers correctly (18% per prompt). At the CNN's false-alarm rate, the handshake never beats asking twice, at any dream length from 60 to 240 s. With the noisiest detector (34.8/h) and long dreams (≥ 150 s), the handshake makes fewer wrong commits, because false sessions last longer. But precision there is at most 0.03, so neither safeguard rescues that detector. Combining a handshake with asking twice reduces false sessions only when the detector is noisy (§5.7, saccade chain at 34.8/h), and even then precision stays below 0.2.

### 6.3 Implications for LLM-driven dream dialogue
A lucid dream carries about 1 bit. The calculation: with a prompt every 30 s, a mean lucid dream of 113 s allows 3 prompts. Each is answered correctly with probability 0.18 (Konkoly et al., 2021); the rest are silent (61%), ambiguous or wrong. With detection sensitivity 0.8 and no safeguard, the simulator gives 0.26 correct answers per lucid dream (§5.7). At 3 bits per answer (an 8-option menu), that is 0.26 × 3 ≈ 0.8 bits per lucid dream, and one correct answer takes about 1/0.26 ≈ 4 lucid dreams. An LLM's value here would be:
- a good prior over what the dreamer wants;
- small adaptive menus;
- choices carried across several dreams.

It cannot be free-form conversation. Lucid dreams are also scarce outside the lab: in a large home study, the best induction techniques gave a lucid dream on about 16–17% of mornings (MILD 16.5%, SSILD 16.9%; Aspy, 2020). Answers take time too: motor tasks in lucid dreams took 23–53% longer than awake (gymnastics +23.2%, n = 8; walking +52.5%, n = 7; both p = 0.03), while counting (+27.2%, n = 5) was not significant (Erlacher et al., 2014, Table 2). This supports a prompt interval of tens of seconds rather than a few. Raising the response rate (better cues, training) would add more than any policy change.

### 6.4 Limitations
- **One real-signal dataset.** The real-signal check rests on 22 recordings from one lab and one montage (TWC_USA), with 129 prompts, and on the answers dreamers actually gave, which are few.
- **No per-signal ground truth on real data.** The TWC_USA check uses known answers instead of hand labels. It shows whether detections carry the right count, but not exactly what share of all real signals is caught. That needs the original authors' per-trial scoring, which they have since shared (§4.5); a separately registered check that uses it is not part of this version. Answers of 1 movement, which the detectors are not built for, count against them.
- **Training and thresholds rely on a synthetic generator.** §5.5 shows the failure modes this can cause.
- **TWC_USA normalisation** is over the whole recording because it has no staging. This inflates false alarms there (§5.2).
- **Arousals.** Without staging, we cannot tell how many detections after prompts are answers and how many are brief arousals caused by the cues. The rate comparison in §5.4 is therefore descriptive. Only the count test speaks to answers.
- **HMC is a 16-night subset**, and HMC is clinical. The thresholds were calibrated on the same HMC test nights (§4.3).
- **Unequal tuning.** The synthetic operating point favours the CNN (§4.3). On real answers (§5.4) it was the weakest detector, so the false-alarm comparison in §5.1 should not be read as a ranking of usefulness.
- **Live sleep staging.** Both benchmarks use technician-scored REM, and the simulator assumes REM is detected perfectly. Wake produces 6–9 false alarms/h against 0.3–1 in REM (§5.2), so a home device that mistakes wake for REM will do worse. In simulation, asking twice holds CNN precision at 0.89 or above with up to 15 min of such wake per lucid dream (§5.7), but the real staging error of a home device is unmeasured.
- **A registered analysis needed a correction.** The registered TWC_USA check did not exclude a documented file-end artifact. The correction (§5.4) changes the CNN's result from 8 apparent detections to none. Both results are reported.
- **Electrodes.** Lab EOG differs from forehead headbands such as ZMax, so deployment needs recalibration.
- **Simulator inputs.** The misperception rate (4/18) comes from one study: 7 experienced dreamers, an EMG-word protocol, and sounds rather than our prompts. We assume each misperception produces an answer. The default lucid-dream length (lognormal, mean 113 s, clipped to 25–385 s) is taken from a secondary summary of Carr et al. (2020). We could not verify it in the paper itself, so we swept the mean from 60 to 240 s (§5.7). The conclusions hold across that range. Only the absolute number of correct answers depends on it.
- **Donders data** could not be used without its event markers, which we have requested.

---

## 7. Data and code availability
Code, frozen thresholds, network weights, every result file and the scripts that produce each table and figure are public at https://github.com/shivaumsharma/dreamchannel (code under the MIT licence; this paper under CC BY 4.0). All datasets are public: HMC and Sleep-EDF on PhysioNet, TWC_USA from the DREAM database (CC BY 4.0), and the Malta EOG dataset from the University of Malta. The registered TWC_USA analysis, including the frozen file hashes, is on OSF (https://osf.io/cr2yd/).

## 8. Pre-registration statement
- On 11 December 2026: the three detectors, the CNN weights and the thresholds.
- On 14 December 2026: the secondary detector cnn_all, the TWC false-alarm prediction, and the real-time detectors.
- On 15 December 2026: the label-free TWC_USA check (§4.5; `dreamchannel/prompt_check.py`, `scripts/score_twc_prompts.py`). It replaced an earlier plan of blind hand labelling by the first author, which was dropped before any label was exported because the author is not trained in reading EOG.

The 11 and 14 December dates come from the author's private development history, so others cannot check them. The first date others can check is the OSF registration of 15 December 2026. The SHA-256 hashes of the frozen files, registered on OSF, match the published files byte for byte. No detector had been run on TWC_USA when these were fixed. The label-free check, with its commit and file hashes, was registered on OSF (https://osf.io/cr2yd/) and run once, on 2026-12-15. The registration holds the analysis plan, which lists the SHA-256 hashes of all eight frozen files, and the two analysis scripts (`prompt_check.py`, `score_twc_prompts.py`); the thresholds and network weights are on GitHub, where they match the registered hashes. The three registered files were uploaded at 04:13–04:14 UTC and the registration was submitted at 04:15 UTC; the check's output is time-stamped 04:17 UTC. One deviation followed: a disclosed correction excluding a documented file-end artifact (§5.4). The waking-saccade diagnostic (§5.6) was done after the check and was not registered.

## 9. Ethics
This study used only public, de-identified recordings released under open licences: HMC (CC BY 4.0), Sleep-EDF (ODC-BY), TWC_USA (CC BY 4.0) and the Malta EOG dataset (University of Malta, openly downloadable). No new data were collected and no participants were contacted.

## 10. Author contributions
S.S.S.: conceptualisation, methodology, data curation, formal analysis, writing.

**Use of AI tools.** An AI assistant (Claude, Anthropic) wrote most of the analysis code and drafted much of the text under the author's direction. The author set the research questions, made every design and registration decision, checked the results, and takes full responsibility for the content.

## 11. Competing interests
None.

## 12. Acknowledgements
We thank the teams who released the data: Konkoly, Mallett, Paller and colleagues (TWC_USA, via the DREAM database), Alvarez-Estevez and Rijsman (HMC), and Kemp and colleagues (Sleep-EDF). We also thank Barbara, Camilleri and Camilleri for the Malta EOG dataset, and the DREAM database team. We thank Karen Konkoly for sharing the per-trial scoring of the TWC_USA answers.

## 13. Funding
None.

---

## References

- Alvarez-Estevez D, Rijsman RM (2021). Inter-database validation of a deep learning approach for automatic sleep scoring. *PLoS ONE* 16(8):e0256111. doi:10.1371/journal.pone.0256111. Dataset: HMC sleep staging database v1.1, PhysioNet, CC BY 4.0.
- Amo V, Godt N, Leugering J, Appel K (2025). Leveraging deep neural networks for lucid dream communication via two-dimensional electrooculography. *Dreaming* 35(Suppl 1):S7–S40. doi:10.1037/drm0000304.
- Aspy DJ [Adventure-Heart DJ] (2020). Findings from the International Lucid Dream Induction Study. *Frontiers in Psychology* 11:1746. doi:10.3389/fpsyg.2020.01746.
- Barbara N, Camilleri TA, Camilleri KP (2020). A comparison of EOG baseline drift mitigation techniques. *Biomedical Signal Processing and Control* 57:101738. doi:10.1016/j.bspc.2019.101738. Dataset: University of Malta EOG Dataset 1.
- Cai S, Venugopalan S, Seaver K, et al. (2024). Using large language models to accelerate communication for eye gaze typing users with ALS. *Nature Communications* 15:9449. doi:10.1038/s41467-024-53873-3.
- Carr M, Konkoly K, Mallett R, Edwards C, Appel K, Blagrove M (2023; online 2020). Combining presleep cognitive training and REM-sleep stimulation in a laboratory morning nap for lucid dream induction. *Psychology of Consciousness: Theory, Research, and Practice* 10(4):413–430. doi:10.1037/cns0000227.
- Demirel Ç, et al. (2025). Electrophysiological correlates of lucid dreaming: sensor and source level signatures. *Journal of Neuroscience* 45(20):e2237242025. doi:10.1523/JNEUROSCI.2237-24.2025.
- Erlacher D, Schädlich M, Stumbrys T, Schredl M (2014). Time for actions in lucid dreams: effects of task modality, length, and complexity. *Frontiers in Psychology* 4:1013. doi:10.3389/fpsyg.2013.01013.
- Goldberger AL, Amaral LAN, Glass L, et al. (2000). PhysioBank, PhysioToolkit, and PhysioNet. *Circulation* 101(23):e215–e220. doi:10.1161/01.CIR.101.23.e215.
- Hong J, Wang W, Najafizadeh L (2024). ChatBCI: a P300 speller BCI leveraging large language models for improved sentence composition in realistic scenarios. arXiv:2411.15395.
- Jafarzadeh Esfahani M, Daraie AH, Zerr P, Weber FD, Dresler M (2023). Dreamento: an open-source dream engineering toolbox for sleep EEG wearables. *SoftwareX* 24:101595. doi:10.1016/j.softx.2023.101595.
- Kemp B, Zwinderman AH, Tuk B, Kamphuisen HAC, Oberyé JJL (2000). Analysis of a sleep-dependent neuronal feedback loop: the slow-wave microcontinuity of the EEG. *IEEE Trans Biomed Eng* 47(9):1185–1194. doi:10.1109/10.867928. Dataset: Sleep-EDF Database Expanded, PhysioNet, doi:10.13026/C2X676, ODC-BY.
- Konkoly KR, Appel K, Chabani E, et al. (2021). Real-time dialogue between experimenters and dreamers during REM sleep. *Current Biology* 31(7):1417–1427.e6. doi:10.1016/j.cub.2021.01.026.
- LaBerge SP, Nagel LE, Dement WC, Zarcone VP (1981). Lucid dreaming verified by volitional communication during REM sleep. *Perceptual and Motor Skills* 52(3):727–732. doi:10.2466/pms.1981.52.3.727.
- Raduga M (2021). Detecting lucid dreams only by submentalis electromyography. *Sleep Medicine* 88:221–230. doi:10.1016/j.sleep.2021.10.030.
- Raduga M, Shashkov A, Pankratov V, Elibekof G, Brauns A, Kalinin S (2026). Server-human communication in lucid dreams. *International Journal of Dream Research* 19(1). doi:10.11588/ijodr.2026.1.107481.
- Wang P, et al. (2025). LuciEntry: Towards understanding the design of lucid dream induction. *DIS '25*, 2208–2225. doi:10.1145/3715336.3735790.
- Wang P, Rajesh R, Lee NYX, Loose AS, Overdevest N, Semertzidis N, Mueller F (2024). DreamCeption: towards understanding the design of targeted lucid dream mediation. *CHI EA '24*. doi:10.1145/3613905.3649121.
- Wong W, et al. (2025). A dream EEG and mentation database. *Nature Communications* 16:7495. doi:10.1038/s41467-025-61945-1.
- Yetton BD, Niknazar M, Duggan KA, McDevitt EA, Whitehurst LN, Sattari N, Mednick SC (2016). Automatic detection of rapid eye movements (REMs): a machine learning approach. *J Neurosci Methods* 259:72–82. doi:10.1016/j.jneumeth.2015.11.015.
- DREAM database (Monash Bridges, figshare 22133105, CC BY 4.0): TWC_USA, doi:10.6084/m9.figshare.22106123.
