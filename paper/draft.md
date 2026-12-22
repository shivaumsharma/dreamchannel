# An open benchmark of eye-signal detectors for talking with lucid dreamers: false alarms on real sleep and a label-free check on real answers

**Shivaum Shekhar Sharma**  
Manipal Institute of Technology, Bengaluru, India  
Correspondence: shivaum.mitblr2023@learner.manipal.edu

*Preprint, December 2026. Not peer reviewed.*

**Keywords:** lucid dreaming; electrooculography; eye-signal detection; REM sleep; false alarms; benchmark; pre-registration

---

## Abstract

Lucid dreamers can answer questions during REM sleep with deliberate left-right eye movements (Konkoly et al., 2021), but a home device or dialogue system would have to spot those signals automatically. We tested eye-signal detectors on both sides of that problem, with public recordings. On released recordings of real dreamers' answers (TWC_USA: 22 recordings, 129 math prompts), checked without hand labels by a test registered before it was run, the small 1D CNN that made the fewest false alarms detected no answers. A saccade-chain detector and template matching fired more after prompts than in control windows (about 14 and 52 excess detections; 95% CIs 3–28 and 22–79), but at 5 and 63 detections per hour there, and the registered primary test, whether each detection's movement count matched the prompt's correct answer, failed for all (p > 0.2). The original authors scored only 6 correct answers in this team's lucid trials, so the check could flag only a detector that catches most real answers. On real REM with nobody signalling, the CNN made 0.46 false alarms per hour on a clinical cohort (HMC; 95% CI 0.15–1.08) and 0.54/h on healthy young adults (Sleep-EDF; night-level bootstrap 0.13–1.06), against 34.8/h and 13.6/h for the saccade chain and 92–140/h for template matching. This did not hold on data added later (not registered): 1.18/h on 134 further HMC nights (bootstrap 0.70–1.84) and 1.9–3.6/h in another lab's patients and controls (CAP; exploratory), where one control night with unusually large EOG pushed its group to 14.8/h. A whole-night simulator suggests that a usable session needs about 1 false alarm per hour of REM or fewer (2–3 if each answer is asked twice). No detector we tested meets that bar while catching real answers. What is missing is a larger set of verified in-sleep signals; we describe how to collect it. The protocol, frozen thresholds and code are public.

---

## 1. Introduction

**The capability.** Konkoly et al. (2021) showed across four labs that lucid dreamers can perceive questions during REM sleep and answer with eye movements or facial muscles. Of 158 prompts during verified lucid REM, 29 (18%) got a correct answer, 5 a wrong one, 28 an ambiguous one and 96 (61%) none.

**The gap.** Every answer in that work was scored offline by experts who knew when each prompt was given. A system that talks back in real time, at home, has to decide alone whether a deliberate signal occurred. Two things make that hard:
1. Ordinary REM sleep is full of rapid left-right eye movements that look like the signal.
2. Lucid-dream time is scarce: only 15 of 57 lab sessions (26%) reached a verified lucid dream in Konkoly et al., so every false alarm and every miss matters.

Two lines of work come closest. Raduga et al. (2026) detected the eye signal automatically in 14 of 18 verified lucid dreams, with a closed algorithm and no reported false-alarm rate. Amo et al. (2025) decoded deliberate eye gestures with deep neural networks for lucid-dream messaging, tested on awake participants. Neither measures how often a detector fires during ordinary REM when nobody is signalling (§2).

**Our argument.** A detector for this channel has to pass two tests at once. It must stay quiet during ordinary REM, because a false alarm can open a whole dialogue with someone who is not lucid. And it must catch real answers, which are rare. Either number alone says little. We measure both on open data, and no detector we tested passes both. The CNN stayed quiet on the original test sets but not on data added later, and it caught no real answers. The rule-based detectors fired more after prompts, but far too often in ordinary REM.

**Contributions.**
1. **A registered, label-free check** of eye-signal detectors on real dreamers' answers (TWC_USA). The known answer to each math prompt stands in for hand labels, so the designer never rates the signals.
2. **False-alarm rates on real REM** for three detector families in two populations, with night-level uncertainty, extended after the registered check to 134 more HMC nights and a second lab's patients and controls (not registered). These are the bar any detector must beat, not a ranking: at a synthetic operating point the CNN makes 25–300× fewer false alarms than the rule-based detectors on the original test sets, but that operating point favours it, and on real answers it caught none.
3. **A whole-night session simulator** fed with the measured rates. It shows the false-alarm rate a detector needs for a usable session, and which dialogue safeguards help under stated assumptions.
4. **An open protocol, frozen thresholds and code**, so that any new detector or new in-sleep dataset can be scored the same way.

---

## 2. Related work

- **Two-way dream communication.** Konkoly et al. (2021) report four independent teams and 36 people, with 158 communication attempts. LRLR eye signals were first used to verify lucidity during REM by LaBerge et al. (1981). Raduga (2021) showed that pre-agreed chin (submentalis EMG) movements can also signal lucidity, and noted that spontaneous chin bursts could mimic a signal, without measuring a false-alarm rate. Raduga et al. (2026) ran an automatic server with 7 experienced lucid dreamers at home. A custom algorithm detected the pre-agreed left-right-left eye signal in 14 of 18 PSG-verified lucid dreams (78%), and six word exchanges succeeded. In 4 of 18 dreams (22%) the dreamer heard sounds or words that had not been sent. It reports no false-alarm rate, and its algorithm and data are not public.
- **Automatic detection of deliberate eye signals.** Amo et al. (2025; preprint 2023) proposed decoding deliberate horizontal and vertical eye gestures with deep neural networks, so that dreamers could spell messages. In the two pilot studies of the preprint, with awake participants, they reached 77.6% and 97.6% average gesture accuracy. LaBerge et al. (2018) found lucid dreamers' left-right signals with a custom algorithm combining template matching and successive-saccade detection, and two expert judges validated every detection. Konkoly et al. (2026) recorded 150 real-time signals from 11 dreamers; later sessions used sniffs, which the experimenters found most distinctive. None of these reports how often an automatic detector fires during ordinary REM when nobody is signalling, measured on open data. That is the gap this benchmark addresses.
- **Devices and HCI.** LuciEntry (Wang et al., 2025) cues dreamers in REM staged by YASA, and DreamCeption (Wang et al., 2024) mentions an "LR signal"; neither describes LRLR detection or reports its accuracy. Dreamento (Jafarzadeh Esfahani et al., 2023) is open-source real-time tooling for the ZMax headband, and hobby projects (dreamphone, OpenLD) decode EOG without validation.
- **Eye-movement detection in sleep.** Yetton et al. (2016) detect all rapid eye movements in REM (78.1% recall, 82.6% precision against three expert scorers), a different target from deliberate signals.
- **Low-bandwidth communication and LLMs.** Language models speed up text entry for eye-gaze users with ALS (Cai et al., 2024) and in a P300 speller (Hong et al., 2024). We use them only to motivate the information budget (§6.3).
- **Open data.** The DREAM database (Wong et al., 2025) collects sleep recordings with dream reports from many labs. Of the datasets it lists (version 10), only two contain deliberate in-dream eye signals: TWC_USA and a Donders set whose event markers were lost in conversion. Larger lucid-dreaming collections (e.g. Demirel et al., 2025) are shared on request; we found no public, annotated set of in-dream eye signals.

---

## 3. Data

| Set | Role | People | Recordings | Rate | Horizontal EOG | Notes |
|---|---|---|---|---|---|---|
| HMC (PhysioNet; Goldberger et al., 2000) | CNN training (8 nights), false-alarm test (8 nights) | clinical referrals, whole cohort 53.9 ± 15.4 y | 16 of 151 | 256 Hz | left and right eye channels | 10.85 h REM in test nights. The first 16 recordings by number (the release has no SN014). |
| Sleep-EDF sleep-cassette | second false-alarm test, never trained on | healthy, 25–34 y, 10 F / 10 M | 20 (first night of subjects 0–19) | 100 Hz | `EOG horizontal` (EEG Fpz-Cz, Pz-Oz) | 31.2 h REM, R&K stages mapped to AASM |
| TWC_USA (DREAM database) | label-free real-signal check, held out | 19 people | 33 (22 with maths prompts) | 1000 Hz | R-HEOG (mastoid ref.) | 129 timestamped maths prompts. No signal markers. CC BY 4.0. |
| HMC, further nights | false-alarm test added after the registered check, never trained or calibrated on | as above | 135 of 151 (134 with REM) | 256 Hz | as above | 152.8 h REM. Not registered (Supplement S7). |
| CAP Sleep Database (PhysioNet) | false-alarm test in another lab, added after the registered check; exploratory | narcolepsy 5 (18–44 y), REM behaviour disorder 21 (58–82 y), healthy controls 15 (23–42 y) | 41 | 100–512 Hz | bipolar ROC-LOC, sign-flipped to LOC − ROC (patients, 6 controls) or separate eye channels (9 controls) | 67.0 h REM. ODC-BY 1.0. Not registered (Supplement S10). |
| Donders (DREAM) | **not used** | 5 | 7 | 500 Hz | yes | No event markers; requested from the authors. |
| Malta EOG Dataset 1 (University of Malta) | real waking saccade shapes, diagnostic only (Supplement S5) | 6 healthy adults, 24.7 ± 3.1 y | 6 × 300 guided saccades | 256 Hz | bipolar, outer eye corners | Targets within ±23°, labelled per saccade. |

**HMC nights.** SN001–SN017 except SN014 (16 nights). The first 8 nights train the CNN; SN009–SN017 (8 nights) are held out for testing.

**Horizontal EOG.** HMC: E1 minus E2, both referenced to M2. Sleep-EDF: the `EOG horizontal` channel. TWC_USA: L-HEOG minus R-HEOG where both exist (cases 30–33); otherwise R-HEOG against the mastoid. CAP: left minus right eye (LOC − ROC).

**Preprocessing.**
- Every trace is band-passed 0.3–15 Hz (2nd-order Butterworth, zero-phase) and resampled to 50 Hz (polyphase).
- REM runs shorter than 60 s are dropped.
- Each recording is normalised by a robust scale: 1.4826 × the median absolute deviation of the trace. A second robust scale is computed on velocity: the trace low-passed at 8 Hz, then differentiated.
- In the false-alarm sets the scales are computed over REM only. TWC_USA has no staging, so it is normalised over the whole recording (a limitation; see Supplement S2 and §6.4).

---

## 4. Methods

### 4.1 Target signal
A **deliberate horizontal eye signal of 2 or more full left-right movements**. This covers the LRLR lucidity signal and counted answers of 2 or more. Single-movement answers cannot be told apart from ordinary REM. The detectors are not built for them; in the arithmetic check (§4.4) they count against the detector.

### 4.2 Detectors
Each detector gives a score per sample. A detection is a run of samples at or above threshold. Hits within 3 s of each other merge into one event.

- **(a) Saccade chain (rule-based)** looks for 4 consecutive velocity peaks that alternate in sign, 0.15–1.5 s apart. Its score is the largest peak height at which such a chain survives.
- **(b) Template match (rule-based)** takes the best normalised cross-correlation of the trace with 2-cycle square waves of period 0.6–2.0 s.
- **(c) Small 1D CNN (learned; primary)** has three convolutional layers (14,225 parameters) and reads 4-s windows of the trace and its derivative. It was trained on 12,000 balanced windows from the 8 training nights' REM, with synthetic 2–3-cycle signals injected as positives.

Full settings are in Supplement S9. A secondary CNN trained on all seven synthetic shape families (cnn_all), registered as secondary before any detector was run on TWC_USA, is reported in Supplement S1.

None of the detectors uses peak height alone, so that signals flattened by amplifier saturation would still be caught. 

### 4.3 Thresholds and false-alarm measurement
Each detector's threshold is set where its **synthetic** sensitivity on held-out HMC nights reaches 90% (primary) or 70%. Sensitivity here is measured on 600 base-shape injections of 2–4 cycles into 30 s stretches of test-night REM, half of them clipped at 60% amplitude. A detector catches an injection if its score peaks above threshold between onset and 1 s after offset. Thresholds are stored to 3 decimals (`results/fa_benchmark_hmc.json`), and every later score uses the stored values. Synthetic sensitivity is used only to set operating points and is **never reported as a result**. Two caveats follow. First, the CNN was trained on the same generator, while the rule-based detectors were not tuned on it, so this operating point favours the CNN. Second, the calibration injections go into the same HMC test nights whose false alarms are then counted, a mild form of leakage. Sleep-EDF, the further HMC nights and CAP, on which nothing was calibrated, are the clean tests. A false alarm is any detection in REM from these datasets, where nobody is signalling. Rates are given per hour of REM with:
- an exact Poisson 95% CI, and
- a night-level bootstrap 95% CI (4,000 resamples of nights, ratio of summed events to summed REM hours), which we treat as the honest one because false alarms cluster within nights.

### 4.4 Real-signal check on TWC_USA, without hand labels
TWC_USA marks every math prompt in its Status channel (codes 1–20), and the dataset's documentation gives the problem behind each code. So the correct answer to every prompt, a number of left-right movements, is known without anyone reading the traces. We use this in place of hand labels, which removes the problem of the designer also being the rater. The check was registered before any detector was run on TWC_USA (§8).
- **Answer windows** run from each prompt to 40 s after it, merged across bursts of prompts. **Control windows** are 40 s long, at least 60 s from every prompt, and within 300 s of one, so that they fall in the same sleep period. TWC_USA has no staging.
- **Primary outcome: arithmetic agreement.** Each detection in an answer window is assigned to the latest prompt within 40 s. A fixed counter reads its number of left-right movements from alternating velocity peaks (at least 4 robust units and 40% of the largest peak nearby, gaps ≤ 1.5 s; count = saccades ÷ 2). We count exact matches with the correct answer and compare them with a permutation null, shuffling the answers across those detections 10,000 times. The counter was set on synthetic signals only, where it reads 89–98% of counts exactly (1–5 movements, injected into real HMC REM). This test needs no control windows, so differences between sleep stages cannot drive it.
- **Secondary outcomes:** detections per minute in answer versus control windows (rate ratio, and excess detections with a case-level bootstrap CI); detections in the 60 s before each burst of prompts, where the lucidity signal usually falls; the control-window rate, an upper bound on false alarms; and the real-time pipeline. On HMC with fake prompt times, template matching showed a rate ratio of 1.7, so the rate comparison is descriptive only.
- **Reference.** The original authors scored each attempt by a 4-rater consensus. For the USA team, 31 trials fell in signal-verified lucid REM: 6 correct, 1 incorrect, 5 ambiguous, 19 with no response (Konkoly et al., 2021, Table 2). After the check was run, the authors shared their per-trial scoring of these trials. It gives no signal times and does not link trials to the released files, so it does not yet allow a direct sensitivity estimate (§6.4).
- **Prediction recorded beforehand:** under whole-recording normalisation, about **1–2** CNN false alarms per hour on TWC_USA, driven by wake.

### 4.5 Session simulator
A whole night is modelled as REM time containing lucid dreams. Spurious input has three sources: detector false alarms (a Poisson process at the measured rate), misses (sensitivity swept), and dreamer misperceptions, where the dreamer takes dream content for a prompt and answers it. A misperceived answer is a genuine deliberate signal, so no detector can reject it; its rate is 4 of 18 lucid dreams (Raduga et al., 2026, Table 1), and we assume each one produces an answer. A false alarm during non-lucid REM opens a **false session**. Answer outcomes per prompt follow Konkoly et al. (2021)'s pooled rates. The dialogue uses an 8-option menu with a Zipf prior, with or without asking each answer twice. Outputs are counted per real lucid dream: correct commits, wrong commits (in real and false sessions) and precision. Other policies (echo handshakes, early stopping) and assumption sweeps (monitored REM, dream length, correlated misperceptions, wake taken for REM) are in Supplement S6.

---

## 5. Results

### 5.1 False alarms on real REM

False alarms per hour of REM at the 90% synthetic-sensitivity threshold (frozen HMC thresholds, nothing tuned on Sleep-EDF):

| Detector | HMC test (10.9 h) | HMC night-bootstrap CI | Sleep-EDF (31.2 h) | Sleep-EDF night-bootstrap CI |
|---|---|---|---|---|
| CNN (primary) | **0.46** (5 events) | 0.14–0.88 | **0.54** (17) | 0.13–1.06 |
| Saccade chain | 34.8 (378) | 27.9–42.7 | 13.6 (423) | 10.4–16.9 |
| Template match | 139.7 (1516)† | 119.7–162.5 | 92.0 (2871) | 83.5–101.1 |

† At the frozen threshold as stored (0.668, 3 decimals). The benchmark run's unrounded threshold gave 140.7 (1526). Every downstream score (Sleep-EDF, TWC_USA) uses the stored value.

At the 70% threshold: CNN 0.0/h on HMC (Poisson upper bound 0.34) and 0.03/h on Sleep-EDF. Saccade chain 6.9/h on HMC and 0.87/h on Sleep-EDF.

**Findings.**
- The ranking replicates across a clinical and a healthy young population.
- On these two sets the CNN is the only detector that stays near or below 1/h.
- The rule-based detectors vary more between populations: the saccade chain makes 2.5× fewer false alarms on Sleep-EDF.

**Data added after the registered check (not registered).** The frozen detectors were run once on the 134 remaining HMC nights with REM and on the CAP Sleep Database from another lab (Terzano et al., 2001; exploratory, plan committed before the run). CNN at 90%:

| Set | Nights | REM h | CNN false alarms/h (events) | Night-bootstrap 95% CI |
|---|---|---|---|---|
| HMC, further nights | 134 | 152.8 | 1.18 (181) | 0.70–1.84 |
| CAP, narcolepsy | 5 | 10.3 | 2.13 (22) | 0.18–5.24 |
| CAP, REM behaviour disorder | 21 | 28.6 | 1.93 (55) | 0.81–3.41 |
| CAP, controls, bipolar EOG | 6 | 11.7 | 14.80 (173); 2.12 without n10 | 0.89–44.96 |
| CAP, controls, separate eye channels | 9 | 16.4 | 3.59 (59) | 2.11–5.31 |

- **The CNN's low rate did not hold.** It was above 1/h on more nights from the same hospital and in every CAP group. In the bipolar controls one night (n10) made 152 of 173 false alarms. Its EOG was unusually large: 7.9% of samples were beyond the ±400 µV range declared in the file, and 1.6% (5.4% in REM) were at the true recording limit of ±1000 µV.
- **False alarms bunch in a few nights.** On the further HMC nights 84 of 134 had none and the five worst held 45%, so 8 or 20 nights cannot pin down a rate.
- **The ranking held:** the saccade chain made 11–31/h and template matching 73–112/h (Supplements S7 and S10).
- **Wake and real time.** Wake produces 6–9 CNN false alarms per hour against 0.3–1 in REM, so a device must not take wake for REM (Supplement S2). The ranking holds when the whole pipeline is made causal, as a live system requires (Supplement S3).

![Figure 1](figures/fig1_false_alarms.png)

**Figure 1.** False alarms per hour of real REM (log scale) for each detector at its 90% synthetic-sensitivity threshold, on HMC (clinical, 8 test nights) and Sleep-EDF (healthy, 25–34 y). cnn_all is the secondary CNN (Supplement S1). Dots are rates; bars are night-level bootstrap 95% CIs. The dashed line marks 1 false alarm per hour. Only the CNN stays at or below it in both populations, but not on the data added later (table above). Template match on HMC is drawn at the benchmark run's unrounded threshold (140.7/h; 139.7/h at the stored threshold, see the table note).

### 5.2 Real-signal check on TWC_USA (registered, run once, then corrected)
The check was registered on OSF before it was run (https://osf.io/cr2yd/) and run once on 2026-12-15. Data: the 22 TWC_USA recordings with math prompts, 129 prompts, 53.7 min of answer windows (54.3 before the correction) and 75.3 min of control windows.

**Deviation from the registration (an error we made, corrected and disclosed).** Every TWC_USA file ends with about 1 s of flat signal at the file's physical limit, a conversion artifact that the dataset's README says to disregard. Our registered answer windows could run to the end of a recording, while control windows keep 60 s from the ends. In the registered run, all 8 CNN detections after prompts sat 0.5–1.0 s before the end of a file, on this artifact; TWC_USA has no other samples at its limits. We reran the registered analysis unchanged except for dropping the last 2 s of every recording. Both results are kept (`results/twc_prompt_check.json`, `results/twc_prompt_check_corrected.json`); the corrected one is reported below.

Offline pipeline, 90% synthetic-sensitivity threshold, corrected:

| Detector | Detections: answer windows / control windows | Excess detections (bootstrap 95% CI) | Exact count matches (null mean; p) | Control-window rate per hour |
|---|---|---|---|---|
| CNN (primary) | 0 / 0 | 0 | — (no detections) | 0 (95% upper 2.9) |
| Saccade chain | 18 / 6 | 13.7 (2.8–27.6) | 8 (6.1; 0.22) | 4.8 |
| Template | 108 / 79 | 51.7 (21.7–79.3) | 23 (19.8; 0.22) | 63 |

Registered (uncorrected) run, for the record: the CNN showed 8 / 0 detections, all 8 on the artifact. The saccade chain was unchanged, and template matching lost 3 answer-window detections.

**Findings** (Figure 2).
- **The primary prediction failed.** The CNN detected no real answer, offline or in real time. Per the registration, we do not claim it detects real dreamers' answers.
- **The rule-based detectors fire more after prompts than in nearby control windows.** The excess is 14 for the saccade chain and 52 for template matching, with intervals that exclude zero. Whether this excess is answers is discussed under Interpretation. Their rates in control windows (5 and 63 per hour) are far above the 1-per-hour bar.
- **Counts.** At the primary threshold, no detector's counts matched the correct answers above chance. Template matching's did at the 70% threshold (19 vs 11.5 expected, p = 0.008) and in real time (90%: 17 vs 9.2, p = 0.003; 70%: 13 vs 6.8, p = 0.006). These are 3 of 12 secondary count comparisons, uncorrected.
- **Lucidity signal before prompting.** In the 60 s before each burst of prompts, the saccade chain fired 0.54 times per minute against 0.08 in control windows. The CNN never fired there.
- **Prediction recorded beforehand** (§4.4): neither confirmed nor ruled out. The CNN made no detections in 75 min of control windows (95% upper bound 2.9/h).
- **Diagnostics.** Real waking saccades and a synthetic stress test (Supplements S4 and S5; not registered) show that signal shape, signal size and electrode montage do not explain the CNN's miss.
- **Reference.** In 31 trials scored as lucid REM, the original authors' 4-rater consensus found 12 responses, 6 of them correct (Konkoly et al., 2021, Table 2). Our 129 prompts include every prompt in the released recordings, lucid or not, so most answer windows probably hold no deliberate answer.

![Figure 2](figures/fig3_twc_check.png)

**Figure 2.** The registered check on TWC_USA (corrected run, offline pipeline, 90% synthetic-sensitivity threshold). (a) Detections per hour in answer windows (up to 40 s after a prompt) and in nearby control windows. (b) Detections whose movement count equals the prompt's correct answer, against the mean of a permutation null; p from 10,000 permutations. The CNN made no detections in either window; cnn_all is the secondary CNN (Supplement S1).

**What this check could detect** (added after the check was run; not registered). At most about 6 real answers were there to catch: the original authors scored 6 correct answers in the 31 lucid trials, some may be single movements, and not all may fall in the released files. A detector that caught none of 6 could still have a true sensitivity anywhere from 0 to 46% (exact binomial 95% CI). The count test could flag only a detector that catches most real answers, so the CNN's miss means "low and uncertain", not "zero".

**Interpretation.** The rule-based detectors' excess after prompts need not be answers. Prompts are sensory cues delivered during sleep, which can cause brief arousals with ordinary eye movements, and at the primary threshold their counts did not match the correct answers. Automatic staging could not tell the two apart (Supplement S8). So something follows prompts, but these detectors are not shown to catch real signals, and they fire 5–63 times per hour in control windows. The CNN fired on nothing, so its low false-alarm rate says nothing about usability until it catches real signals.

### 5.3 Whole-night simulation: what a detector needs
Per real lucid dream, at sensitivity 0.8 with an 8-option menu (simulated):

| Detector false alarms | Safeguard | Correct | Wrong (total) | False sessions | Precision |
|---|---|---|---|---|---|
| CNN, 0.46/h | none | 0.260 | 0.154 | 0.46 | 0.63 |
| CNN, 0.46/h | ask twice | 0.063 | 0.002 | 0.45 | 0.98 |
| Chain, 6.9/h | none | 0.247 | 1.34 | 6.9 | 0.16 |
| Chain, 34.8/h | none | 0.228 | 19.2 | 34.7 | 0.01 |

- **False alarms decide whether a session is usable.** At 34.8/h a plain menu commits about 19 wrong answers per real lucid dream, mostly in false sessions with people who are not lucid.
- **At the CNN's rate, most remaining errors come from the dreamer.** Asking each answer twice removes them (precision 0.63 → 0.98), but keeps only about a quarter of the correct answers, and only if misperception errors are independent: if a misperceived answer is repeated a quarter of the time, precision falls to 0.73.
- **Response rate is the biggest lever.** Doubling the dreamer's response rate triples correct commits with answers asked twice (0.048 → 0.150).

**Requirement curve.** Figure 3 sweeps false-alarm rate and sensitivity together. A plain menu never reaches precision 0.9 at any false-alarm rate on the grid (at most 0.70), because dreamer misperceptions alone cap it. With answers asked twice, precision stays at 0.9 or above up to about 2 false alarms per hour at sensitivity 0.5, about 3/h at sensitivity 0.6–0.8 and about 5/h at 0.9–1.0. Inside that region the yield is low: at sensitivity 0.8 a detector gives about 0.07 correct answers per lucid dream, one per about 14 lucid dreams. On the data added later the CNN made 1.2–3.6 false alarms per hour (leaving out the bipolar CAP controls, whose 14.8/h came mostly from one night). Around that range, at sensitivity 0.8, a plain menu's precision falls from 0.58 at 1/h to 0.48 at 2/h and 0.23 at 5/h. Asking twice gives 0.98 at 1/h, 0.95 at 3/h and 0.88 at 5/h. At sensitivity 0.5 it gives 0.96, 0.89 and 0.72.

![Figure 3](figures/fig4_requirement.png)

**Figure 3 (simulated).** Precision of committed answers with each answer asked twice, over detector false-alarm rate and sensitivity (8-option menu; 3,000 simulated lucid dreams per cell). The blue line marks precision 0.9; it is noisy at low sensitivity, where few answers are committed. Orange marks the measured false-alarm rates: the CNN at 0.46/h on the original test sets, with real sensitivity unknown (0–46%, §5.2), and the band of its rates on the data added later (1.2–3.6/h, without the bipolar CAP controls at 14.8/h), the saccade chain at 13.6–34.8/h, and template matching at 92–140/h, off the right edge. Near the boundary, cells were rerun with 10,000 lucid dreams each.

---

## 6. Discussion

### 6.1 The false-alarm rate is the gate, and sensitivity is the bottleneck
Without a safeguard, a usable session needs a detector at about **1 false alarm per hour of REM or below**; above that, false sessions outnumber real ones. Asking each answer twice tolerates 2–3 false alarms per hour, but keeps only about a quarter of the correct answers (§5.3). The real-signal check (§5.2) shows the other side. The only detector that met the bar on the original test sets found no real answers, while the detectors that fire more after prompts fire 5–63 times per hour in control windows. None of the detectors we tested combines a low false-alarm rate with catching real signals. On the requirement curve, the rule-based detectors sit far outside the usable region on false alarms. The CNN's rate on the original test sets is inside it, but on more nights and in another lab (1.2–3.6/h; 14.8/h in the bipolar CAP controls) it sits at the edge or outside. Its sensitivity is unknown and at most 46%; even at 46% it would give about one correct answer per 75 lucid dreams. More realistic saccade shapes and sizes do not fix the miss (Supplement S5). A working detector needs real in-sleep signals for training or calibration, a separate in-sleep set to test on, and false-alarm tests on many nights from more than one lab.

### 6.2 Safeguards (simulated): confirm, don't handshake
These conclusions come from the simulator, not from data.
- **Asking for each answer twice** fixes the error source a clean detector leaves behind, namely answers to misperceived prompts. This assumes the two answers' errors are independent. If a misperceived answer is repeated, the gain shrinks quickly: at a repeat probability of 0.25, precision falls from 0.96 to 0.73 (this sweep is a separate simulation run; the table in §5.3 gives 0.98 for the first figure), and at 0.5 asking twice is no better than a plain list (§5.3). How often real misperceptions repeat is unknown, so we suggest, untested, that a deployed system vary the question between the two asks (for example, reverse the answer mapping) rather than repeat it.
- **Echo handshakes**, where the dreamer must echo a number of beeps before a dialogue opens, cost about 80% of correct answers and never beat asking twice at the CNN's rate (Supplement S6).


### 6.3 Implications for LLM-driven dream dialogue
At the simulated rates, a lucid dream carries about 1 bit: about 0.8 bits with an 8-option menu and no safeguard (§5.3), and one correct answer takes about 4 lucid dreams. A language model could help only by holding a good prior over what the dreamer wants, keeping menus small (2–4 options) and carrying choices across dreams. Free-form conversation is out of reach. Raising the dreamer's response rate, through better cues or training, would add more than any change of dialogue policy.

### 6.4 Limitations
- **One real-signal dataset, without per-signal ground truth.** The real-signal check rests on 22 recordings from one lab and one montage (TWC_USA). The known answers show whether detections carry the right count, but not what share of real signals is caught. The original authors' per-trial scoring gives no signal times and no link from trials to the released files, so it cannot yet give that share. With about 6 correct answers available, even a clean miss leaves sensitivity anywhere from 0 to 46% (§5.2). Answers of 1 movement, which the detectors are not built for, count against them.
- **No practice signals.** The released files start at the sleep period before each dream report, so the awake practice signals that participants made before sleep are not included, and the detectors could not be tuned to each dreamer.
- **No staging on TWC_USA.** Extra detections after prompts may be ordinary eye movements during brief arousals rather than answers (§5.2), and whole-recording normalisation inflates false alarms there (Supplement S2). Automatic staging could not settle this (Supplement S8).
- **Synthetic training and unequal tuning.** Training and thresholds rely on a synthetic generator, which has known failure modes (Supplement S4). The operating point favours the CNN (§4.3), and on real answers it was the weakest detector, so §5.1 is not a ranking of usefulness.
- **HMC is clinical**, and the thresholds were calibrated on the same 8 HMC test nights (§4.3). Sleep-EDF, the further HMC nights and CAP (§5.1) are the clean tests.
- **False-alarm rates vary between nights and labs.** The rates below 1/h on the original test sets did not hold on more HMC nights or in CAP. The CAP test was exploratory, with small groups whose montages, ages and REM physiology differ (Supplement S10).
- **Live sleep staging.** All false-alarm sets use technician-scored REM. Wake produces 6–9 CNN false alarms/h (Supplement S2), so a home device that mistakes wake for REM will do worse; in simulation, at the original 0.46/h in REM, asking twice holds CNN precision at 0.89 or above with up to 15 min of such wake per lucid dream (Supplement S6), and it would be lower at the rates on the data added later.
- **A registered analysis needed a correction** for a documented file-end artifact (§5.2). It changes the CNN's result from 8 apparent detections to none. Both results are reported.
- **Electrodes.** Lab EOG differs from forehead headbands such as ZMax, so deployment needs recalibration.
- **Simulator inputs.** The misperception rate (4/18) comes from one study of 7 experienced dreamers, and we assume each misperception produces an answer. The default lucid-dream length (mean 113 s) comes from a secondary summary of Carr et al. (2020); the conclusions hold across means of 60–240 s (Supplement S6).
- **Donders data** could not be used without its event markers, which we have requested.

### 6.5 What would settle it
The missing piece is a set of verified in-sleep signals with known times. A lab could ask lucid dreamers to make the left-right signal on a cue at logged times, recording polysomnography and a forehead headband together, until it has 30 to 50 signals verified by experts. Running the frozen detectors from this paper on that set, against the same 1-per-hour bar, would give a usable sensitivity estimate: 24 of 30 caught would place true sensitivity between 61% and 92%, and 40 of 50 between 66% and 90% (exact binomial 95% CIs). The same sessions could test three changes the results point to: adding chin EMG to the eye signal (Raduga, 2021), recalibrating detectors for the headband, and reversing the answer mapping between the two asks (§6.2).

---

## 7. Data and code availability
Code, frozen thresholds, network weights, every result file and the scripts that produce each table and figure are public at https://github.com/shivaumsharma/dreamchannel (code under the MIT licence; this paper under CC BY 4.0). All datasets are public: HMC, Sleep-EDF and the CAP Sleep Database on PhysioNet, TWC_USA from the DREAM database (CC BY 4.0), and the Malta EOG dataset from the University of Malta. The registered TWC_USA analysis, including the frozen file hashes, is on OSF (https://osf.io/cr2yd/). The registration is public.

## 8. Pre-registration statement
- On 11 December 2026: the three detectors, the CNN weights and the thresholds (commit b91eb25).
- On 14 December 2026: the secondary detector cnn_all (d1a6132), the TWC false-alarm prediction (640ce16), and the real-time detectors (a587b56).
- On 15 December 2026: the label-free TWC_USA check (§4.4; `dreamchannel/prompt_check.py`, `scripts/score_twc_prompts.py`). It replaced an earlier plan of blind hand labelling by the first author, which was dropped before any label was exported because the author is not trained in reading EOG.

Commit identifiers refer to the author's private development history and cannot be checked by readers; the 11 and 14 December entries rest on the author's word. What readers can check is this: the SHA-256 hashes of the frozen files, registered on OSF, match the published files byte for byte, and the registration was submitted before the check's output was produced. No detector had been run on TWC_USA when these were fixed. The label-free check was registered on OSF (https://osf.io/cr2yd/) and run once, on 2026-12-15. The registration holds the analysis plan, which lists the SHA-256 hashes of all eight frozen files, and the two analysis scripts (`prompt_check.py`, `score_twc_prompts.py`); the thresholds and network weights are on GitHub, where they match the registered hashes. The three registered files were uploaded at 04:13–04:14 UTC and the registration was submitted at 04:15 UTC; the check's output is time-stamped 04:17 UTC. One deviation followed: a disclosed correction excluding a documented file-end artifact (§5.2). Supplements S5, S7, S8 and S10 (waking saccades, further HMC nights, TWC_USA staging, CAP) were done after the check and were not registered.

## 9. Ethics
This study used only public, de-identified recordings released under open licences: HMC (CC BY 4.0), Sleep-EDF (ODC-BY), the CAP Sleep Database (ODC-BY 1.0), TWC_USA (CC BY 4.0) and the Malta EOG dataset (University of Malta, openly downloadable). No new data were collected and no participants were contacted.

## 10. Author contributions
S.S.S.: conceptualisation, methodology, data curation, formal analysis, writing.

## 11. Use of AI tools
Claude (Anthropic, 2026) was used for three purposes: writing most of the analysis code under the author's direction; drafting and editing much of the manuscript text, including this revision; and checking references. The author set the research questions, made every design and registration decision, checked every result and every sentence, and takes full responsibility for the content.

## 12. Competing interests
None.

## 13. Acknowledgements
We thank the teams who released the data: Konkoly, Mallett, Paller and colleagues (TWC_USA, via the DREAM database), Alvarez-Estevez and Rijsman (HMC), Kemp and colleagues (Sleep-EDF), and Terzano and colleagues (CAP Sleep Database). We also thank Barbara, Camilleri and Camilleri for the Malta EOG dataset, and the DREAM database team.

## 14. Funding
None.

---

## References

- Alvarez-Estevez D, Rijsman RM (2021). Inter-database validation of a deep learning approach for automatic sleep scoring. *PLoS ONE* 16(8):e0256111. doi:10.1371/journal.pone.0256111. Dataset: HMC sleep staging database v1.1, PhysioNet, CC BY 4.0.
- Amo V, Godt N, Leugering J, Appel K (2025). Leveraging deep neural networks for lucid dream communication via two-dimensional electrooculography. *Dreaming* 35(Suppl 1):S7–S40. doi:10.1037/drm0000304.
- Anthropic (2026). Claude [Large language model]. https://claude.ai
- Barbara N, Camilleri TA, Camilleri KP (2020). A comparison of EOG baseline drift mitigation techniques. *Biomedical Signal Processing and Control* 57:101738. doi:10.1016/j.bspc.2019.101738. Dataset: University of Malta EOG Dataset 1.
- Cai S, Venugopalan S, Seaver K, et al. (2024). Using large language models to accelerate communication for eye gaze typing users with ALS. *Nature Communications* 15:9449. doi:10.1038/s41467-024-53873-3.
- Carr M, Konkoly K, Mallett R, Edwards C, Appel K, Blagrove M (2023; online 2020). Combining presleep cognitive training and REM-sleep stimulation in a laboratory morning nap for lucid dream induction. *Psychology of Consciousness: Theory, Research, and Practice* 10(4):413–430. doi:10.1037/cns0000227.
- Demirel Ç, Gott J, Appel K, Lüth K, Fischer C, Raffaelli C, Westner B, Wang X, Zavecz Z, Steiger A, Erlacher D, LaBerge S, Mota-Rolim S, Ribeiro S, Zeising M, Adelhöfer N, Dresler M (2025). Electrophysiological correlates of lucid dreaming: sensor and source level signatures. *Journal of Neuroscience* 45(20):e2237242025. doi:10.1523/JNEUROSCI.2237-24.2025.
- Goldberger AL, Amaral LAN, Glass L, et al. (2000). PhysioBank, PhysioToolkit, and PhysioNet. *Circulation* 101(23):e215–e220. doi:10.1161/01.CIR.101.23.e215.
- Hong J, Wang W, Najafizadeh L (2024). ChatBCI: a P300 speller BCI leveraging large language models for improved sentence composition in realistic scenarios. arXiv:2411.15395. doi:10.48550/arXiv.2411.15395.
- Jafarzadeh Esfahani M, Daraie AH, Zerr P, Weber FD, Dresler M (2023). Dreamento: an open-source dream engineering toolbox for sleep EEG wearables. *SoftwareX* 24:101595. doi:10.1016/j.softx.2023.101595.
- Kemp B, Zwinderman AH, Tuk B, Kamphuisen HAC, Oberyé JJL (2000). Analysis of a sleep-dependent neuronal feedback loop: the slow-wave microcontinuity of the EEG. *IEEE Trans Biomed Eng* 47(9):1185–1194. doi:10.1109/10.867928. Dataset: Sleep-EDF Database Expanded, PhysioNet, doi:10.13026/C2X676, ODC-BY.
- Konkoly KR, Appel K, Chabani E, Mangiaruga A, Gott J, Mallett R, Caughran B, Witkowski S, Whitmore NW, Mazurek CY, Berent JB, Weber FD, Türker B, Leu-Semenescu S, Maranci JB, Pipa G, Arnulf I, Oudiette D, Dresler M, Paller KA (2021). Real-time dialogue between experimenters and dreamers during REM sleep. *Current Biology* 31(7):1417–1427.e6. doi:10.1016/j.cub.2021.01.026.
- Konkoly KR, Al-Youssef S, Mazurek CY, Mallett R, Morris DJ, Gales A, Arnulf I, Oudiette D, Paller KA (2026). Using real-time reporting to investigate visual experiences in dreams. *Journal of Cognitive Neuroscience* 38(2):365–380. doi:10.1162/JOCN.a.107.
- LaBerge S, Baird B, Zimbardo PG (2018). Smooth tracking of visual targets distinguishes lucid REM sleep dreaming and waking perception from imagination. *Nature Communications* 9:3298. doi:10.1038/s41467-018-05547-0.
- LaBerge SP, Nagel LE, Dement WC, Zarcone VP (1981). Lucid dreaming verified by volitional communication during REM sleep. *Perceptual and Motor Skills* 52(3):727–732. doi:10.2466/pms.1981.52.3.727.
- Raduga M (2021). Detecting lucid dreams only by submentalis electromyography. *Sleep Medicine* 88:221–230. doi:10.1016/j.sleep.2021.10.030.
- Raduga M, Shashkov A, Pankratov V, Elibekof G, Brauns A, Kalinin S (2026). Server-human communication in lucid dreams. *International Journal of Dream Research* 19(1). doi:10.11588/ijodr.2026.1.107481.
- Terzano MG, Parrino L, et al. (2001). Atlas, rules, and recording techniques for the scoring of cyclic alternating pattern (CAP) in human sleep. *Sleep Medicine* 2(6):537–553. doi:10.1016/S1389-9457(01)00149-6. Dataset: CAP Sleep Database v1.0.0, PhysioNet, doi:10.13026/C2VC79, ODC-BY 1.0.
- Wang PY, Fang XZ, Ducos G, Lee NYX, Loose AS, Rajesh R, Botheju N, Chen E, Montoya MF, Kitson A, Konkoly K, Sagi R, Patibanda R, Whitmore NW, Jafarzadeh Esfahani M, Deng J, Bu J, Dresler M, Elvitigala DS, …, Mueller F (2025). LuciEntry: Towards understanding the design of lucid dream induction. *DIS '25*, 2208–2225. doi:10.1145/3715336.3735790.
- Wang P, Rajesh R, Lee NYX, Loose AS, Overdevest N, Semertzidis N, Mueller F (2024). DreamCeption: towards understanding the design of targeted lucid dream mediation. *CHI EA '24*. doi:10.1145/3613905.3649121.
- Wong W, Herzog R, Andrade KC, Andrillon T, de Araujo DB, Arnulf I, Ataei S, Avvenuti G, Baird B, Bellesi M, Bergamo D, Bernardi G, Blagrove M, Decat N, Demirel Ç, Dresler M, Eichenlaub JB, Elce V, Gais S, …, Tsuchiya N (2025). A dream EEG and mentation database. *Nature Communications* 16:7495. doi:10.1038/s41467-025-61945-1.
- Yetton BD, Niknazar M, Duggan KA, McDevitt EA, Whitehurst LN, Sattari N, Mednick SC (2016). Automatic detection of rapid eye movements (REMs): a machine learning approach. *J Neurosci Methods* 259:72–82. doi:10.1016/j.jneumeth.2015.11.015.
- DREAM database (Monash Bridges, figshare 22133105, CC BY 4.0): TWC_USA, doi:10.6084/m9.figshare.22106123.
