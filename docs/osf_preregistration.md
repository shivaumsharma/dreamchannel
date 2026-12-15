# OSF registration: DreamChannel, sensitivity check on TWC_USA

*Prepared 2026-12-15 for the author to post on OSF before the check is run. Post this text with the file hashes below. This file does not publish anything by itself. It replaces the earlier draft of 14 December, which planned blind hand labels; that draft was never posted.*

## 1. Study
An open benchmark of detectors for deliberate horizontal eye signals (left-right movements) that lucid dreamers make during REM sleep.
- **False alarms** are measured on real REM from public sleep datasets (HMC, Sleep-EDF). That part is complete.
- **Sensitivity** is checked on the public TWC_USA recordings (Konkoly et al., 2021; DREAM database). It uses the prompt times and correct answers the dataset itself provides, so no hand labels are needed.

## 2. Why the plan changed
The earlier plan had the author label 157 blind pages by eye. The author is not trained in reading EOG, so those labels would not be reliable ground truth. **No label was ever exported or scored.** The labelling plan is withdrawn and replaced by the label-free check below. It removes the "designer is the rater" problem.

## 3. Timeline (from the git history)
| Date (IST) | Commit | What was fixed |
|---|---|---|
| 2026-12-11 15:39 | b91eb25 | Three detectors (saccade chain, template match, small CNN); CNN weights; thresholds set on HMC |
| 2026-12-14 15:19 | d1a6132 | Secondary detector `cnn_all` added |
| 2026-12-14 17:31 | 640ce16 | Prediction: the CNN makes about 1–2 false alarms/h on TWC_USA |
| 2026-12-14 | a587b56 | Real-time (causal) detectors, weights and thresholds fixed on HMC |
| 2026-12-15 | this registration | Label-free sensitivity check (§5) fixed; the left-right counter was checked on synthetic signals only |

**What has been seen of TWC_USA so far:**
- Six labelling pages, during development.
- The dataset's own README and records file, which give the prompt codes and the answer key.
- The Status channel prompt times, used to build the pages.

No detector has been run on TWC_USA, and no result from it exists.

## 4. Frozen files (SHA-256)
```
142732e346a14971d485b072280dfbecd1e2957c1f78ca0477df5cb52ad37791  results/fa_benchmark_hmc.json
cc34d4a8ba758f0c1a3965b326b3b0266b3bd06d26dc25823b849eff19ab3589  results/cnn_hmc.pt
91174dad42990ad9546e792186e20c909e778314edfe220920575c18a12b5382  results/cnn_all_hmc.pt
8f4e06ed9062ac02bb68612919ee0a26650c85d99c7cc93898d271dbbbf03c3e  results/realtime_benchmark.json
a90cf7d8ab7ba37cd885495ed2029f4c316f23dbe33901bdd48d056fb43aec61  results/cnn_rt_hmc.pt
b7c8ac7e7f745c07cd2073d4aca5b984dab989313f7a613e6b94693fe569c732  results/cnn_all_rt_hmc.pt
5a861fa6819fdb6abb7a8ccb8bcc1f8c38c757e3e35555f6c84eca6493c23676  dreamchannel/prompt_check.py
eda508f2a4bc4c29ca88d4ecb9cbc8f45eb4cfb89320ed706e839e73eaec3af4  scripts/score_twc_prompts.py
```
Analysis frozen at git commit 0217571b25c8d92e6ec73c202ceafbcad23c41bf (2026-12-15). Hashes are of the files as committed.

## 5. Analysis
**Data.**
- Every TWC_USA recording with math prompts.
- A prompt is a Status-channel code from 1 to 20.
- Its correct answer, a number of left-right movements, comes from the dataset's ExperimentalDescription.txt, which uses one key for cases 01–08 and another for cases 09–33.

**Windows.**
- **Answer windows** run from each prompt to 40 s after it, merged across bursts of prompts.
- **Control windows** are 40 s long and start or end at least 60 s from every prompt and from the ends of the recording. Each must lie within 300 s of some prompt, so that it falls in the same sleep period as the answers. TWC_USA has no staging.

**Detectors and pipeline.**
- The frozen offline detectors use thresholds from `fa_benchmark_hmc.json` and normalise over the whole recording.
- The primary detector is the CNN at the 90% synthetic-sensitivity threshold.

**Primary outcome: arithmetic agreement.**
1. Each detection inside an answer window is assigned to the most recent prompt within 40 s.
2. A fixed counter (`count_lr`) reads the number of left-right movements around the detection.
3. The outcome is the number of exact matches with the correct answer.
4. The null is a permutation test: correct answers are shuffled across those detections 10,000 times, giving a one-sided p.

This test does not depend on the control windows, so it is immune to sleep-stage differences.

**Secondary outcomes.**
- Detections per minute in answer windows vs control windows: the rate ratio and the excess detections, with a case-level bootstrap 95% CI (4,000 resamples). This is descriptive. A smoke test on HMC with fake prompt times gave a ratio of 1.7 for template matching, so a stage or time confound remains.
- Detections in the 60 s before each answer burst (where the lucidity signal usually falls) vs the control rate.
- All of the above for every detector, at both thresholds, and under the real-time pipeline (forward-only filters, running 15-min scale, real-time weights and thresholds).
- The share of answer-window detections near amplifier clipping.

**Reference, descriptive only.** Konkoly et al. (2021), Table 2, USA team: 31 trials in signal-verified lucid REM, scored by a 4-rater consensus. Of these, 6 were correct, 1 incorrect, 5 ambiguous and 19 had no response. Our numbers are reported next to these. Their trials cannot be matched to ours one by one without the authors' per-trial file.

**If the authors share their per-trial scoring before the run,** it becomes an additional primary reference. Sensitivity is then the share of expert-scored responses (correct, incorrect or ambiguous) that have a detection in that trial's answer window, with a Clopper-Pearson 95% CI.

**Run once:** `python -E -P scripts/score_twc_prompts.py`. The script refuses to run a second time.

## 6. Predictions
1. **CNN arithmetic matches** exceed the permutation null (p < 0.05).
2. **CNN false alarms on TWC_USA** (offline pipeline, all stages): about 1–2 per hour, driven by wake (made on 14 December).
3. **Missed signals.** Signals the CNN misses will tend to be fast or smooth, as the synthetic shape test predicts.

## 7. What would change the paper's conclusion
If the CNN's matches do not exceed chance (p ≥ 0.05), the paper will not claim that the CNN detects real dreamers' answers. It will report the false-alarm benchmark alone, with sensitivity on real signals as an open question.
