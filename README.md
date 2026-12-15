# DreamChannel

An open benchmark for detecting the deliberate left-right eye signals that lucid dreamers use to communicate, together with a whole-night session simulator.

Paper (preprint, not peer reviewed): [`paper/preprint/DreamChannel_preprint.pdf`](paper/preprint/DreamChannel_preprint.pdf). The real-signal check was registered on OSF before it was run: https://osf.io/cr2yd/.

## What it finds

| | Small CNN | Saccade chain | Template match |
|---|---|---|---|
| False alarms per hour of REM, HMC (clinical, 8 held-out nights) | 0.46 | 34.8 | 139.7 |
| False alarms per hour of REM, Sleep-EDF (healthy, 20 nights) | 0.54 | 13.6 | 92.0 |
| Real answers detected in TWC_USA (excess over control windows) | **0** | 13.7 | 51.7 |

The CNN is the only detector at about 1 false alarm per hour or below, and it detected none of the real dreamers' answers. The detectors that do find real answers fire 5–63 times per hour. Detectors are trained and calibrated on synthetic signals; synthetic numbers are used only to set operating points and are never reported as results. See the paper for confidence intervals, the real-time pipeline, and a disclosed correction to the registered check (§5.4).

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
| TWC_USA (Konkoly et al., 2021) | DREAM database, figshare doi:10.6084/m9.figshare.22106123, CC BY 4.0 | `data/raw/TWC_USA/inner/TWC_USA.zip` |
| Malta EOG Dataset 1 (Barbara et al., 2020) | University of Malta, `DATASET.zip` | extract to `data/raw/MaltaEOG/x/DATASET/` |

## Reproduce

All scripts run from the repository root as `python -E -P scripts/<name>.py`. Training scripts overwrite the committed weights and thresholds; compare against git to check reproduction.

| Paper | Script | Writes |
|---|---|---|
| §5.1 false alarms, HMC (trains the CNNs, sets thresholds) | `run_fa_benchmark.py`, then `audit_fa.py` | `results/fa_benchmark_hmc.json`, `results/cnn_*hmc.pt`, `results/audit_fa_hmc.json` |
| §5.1–5.2 false alarms, Sleep-EDF; stage breakdown | `run_fa_sleepedf.py` | `results/fa_sleepedf.json` |
| §5.3 real-time pipeline | `run_realtime_benchmark.py` | `results/realtime_benchmark.json`, `results/cnn_*rt_hmc.pt` |
| §5.4 registered TWC_USA check | `score_twc_prompts.py` (refuses to run if its result exists) | `results/twc_prompt_check.json` |
| §5.4 disclosed correction | `score_twc_prompts_corrected.py` | `results/twc_prompt_check_corrected.json` |
| §5.5 shape stress test | `run_shape_shift.py` | `results/shape_shift.json` |
| §5.6 real waking saccades | `compare_real_shapes.py`, `diagnose_montage.py` | `results/real_shape_compare.json`, `results/montage_diagnostic.json` |
| §5.7 session simulator | `run_session_sweep.py`, `run_assumption_sweep.py`, `run_duration_sweep.py` | `results/*_sweep.json` |
| §5.7 correlated misperceptions; wake taken for REM | `run_v11_sweeps.py` | `results/v11_sweeps.json` |
| Figures | `make_figures.py` (Figs 1–2), `make_fig3_twc.py` (Fig 3) | `paper/figures/` |
| Preprint | `export_preprint.py` | `paper/preprint/` |

## Verifying the registered files

The SHA-256 hashes registered on OSF are listed in `docs/osf_preregistration.md` §4. The published files match them byte for byte (`.gitattributes` stops line-ending conversion for these files):

```
sed -n '/^```/,/^```/p' docs/osf_preregistration.md | grep -E '^[0-9a-f]{64}' | sha256sum -c
```

The development history is kept private; the commit identifiers in the paper refer to it.

## Layout

- `dreamchannel/data/`: loaders (EDF reader, HMC, Sleep-EDF, TWC_USA, Malta)
- `dreamchannel/detect/`: detectors and the synthetic signal generator
- `dreamchannel/realtime.py`: causal filters and running normalisation
- `dreamchannel/prompt_check.py`: the registered label-free TWC_USA check
- `dreamchannel/channel.py`, `session.py`, `policies.py`, `sim.py`: session simulator
- `paper/`: the paper source (`draft.md`), figures and built preprint

## Licence and citation

Code: MIT (see `LICENSE`). Paper text and figures: CC BY 4.0. Each dataset keeps its own licence. If you use this work, please cite the preprint (see `CITATION.cff`).
