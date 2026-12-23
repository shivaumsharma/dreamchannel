# DreamChannel

An open benchmark of false alarms when detecting the deliberate left-right eye signals that lucid dreamers use to communicate, together with a whole-night session simulator.

Paper (preprint, not peer reviewed): [`arxiv/main.pdf`](arxiv/main.pdf). The real-signal check was registered on OSF before it was run: https://osf.io/cr2yd/.

## What it finds

| | Small CNN | Saccade chain | Template match |
|---|---|---|---|
| False alarms per hour of REM, HMC (clinical, 8 held-out nights) | 0.46 | 34.8 | 139.7 |
| False alarms per hour of REM, Sleep-EDF (healthy, 20 nights) | 0.54 | 13.6 | 92.0 |
| False alarms per hour of REM, further HMC nights (134 nights)* | 1.18 | 19.8 | 111.7 |
| False alarms per hour of REM, CAP (another lab; patients and controls, 4 groups, 41 nights)* | 1.9–14.8 | 11.3–31.0 | 72.9–112.2 |
| Extra detections after prompts in TWC_USA, over control windows (not shown to be answers) | 0 | 13.7 | 51.7 |

\* Added after the registered check with the same frozen detectors and thresholds; not registered. The CAP run is exploratory, with its plan fixed before the run.

A rate reliably below 1 false alarm per hour is not shown: the CNN was near 0.5 on the first two test sets and 1.18 (night-bootstrap 95% CI 0.70–1.84) on the largest. In CAP's highest group, one night made 152 of the 173 false alarms; without it that group is at 2.1 per hour. The CNN made no detections after real prompts. The other two fire more after prompts, but their movement counts did not match the correct answers in the registered primary test, and they fire 5–63 times per hour in TWC_USA's control windows. Without verified signal times, sensitivity to real in-sleep signals is unknown. Detectors are trained and calibrated on synthetic signals; synthetic numbers are used only to set operating points and are never reported as results. See the paper for confidence intervals, the real-time pipeline, and a disclosed correction to the registered check (§5.2).

## Install

Python 3.11 or later (tested on 3.13).

```
pip install -r requirements.txt
python -m pytest -q
```

## Data (not included; all public)

Put each dataset under `data/raw/` as shown.

| Dataset | Source | Place at |
|---|---|---|
| HMC sleep staging v1.1 | PhysioNet (`hmc-sleep-staging`), CC BY 4.0. Nights SN001–SN017 except SN014: `SNxxx.edf` and `SNxxx_sleepscoring.txt` | `data/raw/HMC/`, plus a `picked.txt` listing the 16 IDs one per line in order |
| Sleep-EDF Expanded, sleep-cassette | PhysioNet (`sleep-edfx`), ODC-BY. First night of subjects 0–19 (`SC4ss1*-PSG.edf` and hypnograms) | `data/raw/SleepEDF/` |
| Further HMC nights (all except the 16 above) | As above. Put PhysioNet's `SHA256SUMS.txt` in `data/raw/HMC/`, then run `sh scripts/fetch_hmc_extra.sh` | `data/raw/HMC_extra/` |
| CAP Sleep Database 1.0.0 (narco1–5, rbd1–22, n1–16; about 15 GB) | PhysioNet (`capslpdb`), ODC-BY 1.0, doi:10.13026/C2VC79. Run `sh scripts/fetch_cap.sh` | `data/raw/CAP/` |
| TWC_USA (Konkoly et al., 2021) | DREAM database, figshare doi:10.6084/m9.figshare.22106123, CC BY 4.0 | `data/raw/TWC_USA/inner/TWC_USA.zip` |
| Malta EOG Dataset 1 (Barbara et al., 2020) | University of Malta, `DATASET.zip` | extract to `data/raw/MaltaEOG/x/DATASET/` |

## Reproduce

All scripts run from the repository root as `python -E -P scripts/<name>.py`. Training scripts overwrite the committed weights and thresholds; compare against git to check reproduction.

| Paper | Script | Writes |
|---|---|---|
| §5.1 false alarms, HMC (trains the CNNs, sets thresholds) | `run_fa_benchmark.py`, then `audit_fa.py` | `results/fa_benchmark_hmc.json`, `results/cnn_*hmc.pt`, `results/audit_fa_hmc.json` |
| §5.1, App. B false alarms, Sleep-EDF; stage breakdown | `run_fa_sleepedf.py` | `results/fa_sleepedf.json` |
| §5.1, App. G further HMC nights (not registered) | `run_fa_hmc_extra.py` | `results/fa_hmc_extra.json` |
| §5.1, App. J CAP (exploratory) | `run_fa_cap.py` (runs once: refuses if its result exists, or if the plan, script or loader has changed) | `results/fa_cap.json`, `results/fa_cap.log` |
| App. C real-time pipeline | `run_realtime_benchmark.py` | `results/realtime_benchmark.json`, `results/cnn_*rt_hmc.pt` |
| §5.2 registered TWC_USA check | `score_twc_prompts.py` (refuses to run if its result exists) | `results/twc_prompt_check.json` |
| §5.2 disclosed correction | `score_twc_prompts_corrected.py` | `results/twc_prompt_check_corrected.json` |
| App. D shape stress test | `run_shape_shift.py` | `results/shape_shift.json` |
| App. H automatic staging of TWC_USA (exploratory) | `stage_twc.py` (needs YASA in its own environment, see the script), then `analyse_twc_staging.py` | `results/twc_hypnograms.json`, `results/twc_staging.json` |
| App. E real waking saccades | `compare_real_shapes.py`, `diagnose_montage.py` | `results/real_shape_compare.json`, `results/montage_diagnostic.json` |
| §5.4 requirement curve (Fig 3) | `run_requirement_curve.py` | `results/requirement_curve.json`, `paper/figures/fig4_requirement.*` |
| §5.4, App. F session simulator | `run_session_sweep.py`, `run_assumption_sweep.py`, `run_duration_sweep.py` | `results/*_sweep.json` |
| App. F correlated misperceptions; wake taken for REM | `run_v11_sweeps.py` | `results/v11_sweeps.json` |
| §5.3, §5.5, App. K checks added 2026-12-22 (exploratory) | `revision/reproduce.py results/my_rerun` reruns them all into a new folder and compares with the committed results | `results/revision_2026-12-22/` |
| Figures | `make_figures.py` (Figs 1 and 4), `make_fig3_twc.py` (Fig 2) | `paper/figures/` |
| Paper | in `arxiv/`: `pdflatex main`, `bibtex main`, `pdflatex main` twice | `arxiv/main.pdf` |

## Verifying the registered files

The SHA-256 hashes registered on OSF are listed in `docs/osf_preregistration.md` §4. The published files match them byte for byte (`.gitattributes` stops line-ending conversion for these files):

```
sed -n '/^```/,/^```/p' docs/osf_preregistration.md | grep -E '^[0-9a-f]{64}' | sha256sum -c
```

The development history is kept private; the commit identifiers in the paper refer to it.

## Layout

- `dreamchannel/data/`: loaders (EDF reader, HMC, Sleep-EDF, CAP, TWC_USA, Malta)
- `dreamchannel/detect/`: detectors and the synthetic signal generator
- `dreamchannel/realtime.py`: causal filters and running normalisation
- `dreamchannel/prompt_check.py`: the registered label-free TWC_USA check
- `dreamchannel/revision.py`, `replay.py`: the exploratory checks added on 2026-12-22
- `dreamchannel/channel.py`, `session.py`, `policies.py`, `sim.py`: session simulator
- `arxiv/`: the paper with its appendices (LaTeX source and PDF)
- `paper/figures/`: the figures, as the scripts write them

Assisted by Claude.

## Licence and citation

Code: MIT (see `LICENSE`). Paper text and figures: CC BY 4.0. Each dataset keeps its own licence. If you use this work, please cite the preprint (see `CITATION.cff`).
