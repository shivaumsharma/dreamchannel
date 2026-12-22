# Log: checks added on 22 December 2026

All of these are EXPLORATORY and were added after the registered analysis, with every earlier result known. No registered file or stored result was changed. Times are IST.

| Date | Item | What was run | Output |
|---|---|---|---|
| 2026-12-22 16:47 | A1, A2 input | Frozen detectors rerun on TWC_USA with five ways of handling the file end. All 704 case rows equal the stored registered and corrected results | `twc_extract.json` |
| 2026-12-22 16:49 | A5 input | CNN and saccade chain alarm times on the 134 further HMC nights. Per-night counts equal `results/fa_hmc_extra.json` | `hmc_alarm_times.json` |
| 2026-12-22 16:49 | A1 | Artifact cut from the raw signal first (1, 2, 5 s) | `a1_end_artifact.json`, `a1_end_artifact.png` |
| 2026-12-22 16:49 | A2 | Chain must overlap; one credit per chain; answers of 2 or more | `a2_chain_credit.json`, `twc_events.csv` |
| 2026-12-22 16:49 | A3 | Permutation by prompt within protocol; answer codes | `a3_prompt_permutation.json`, `answer_code_table.csv` |
| 2026-12-22 17:10 | A4 | Within-recording excess, participant bootstrap, shifted prompts | `a4_control_weighting.json` |
| 2026-12-22 17:10 | A6 | Past-only count scale, warm-up left out | `a6_past_only_counting.json` |
| 2026-12-22 17:12 | A5 | Session replay (simulated) | `a5_replay.json` |
| 2026-12-22 17:40 | A5 | How far the replay depends on a few nights. Added after seeing `a5_replay.json` | `a5_clustering_check.json` |
| 2026-12-22 17:45 | A6 | Decisions on growing prefixes against the full run | `a6_prefix_check.json` |

Notes
- Two early runs of the A4 script were stopped before they wrote anything. `control_windows` can loop forever on some non-integer prompt times, which only the shifted prompts produce. Shifted times are now rounded to 1/256 s. The registered runs finished and are not affected.
- The prefix step was changed from 60 s to 97 s before the first run, so that prefixes do not always end on a 30 s scale update.
- `twc_extract.json`, `twc_events.csv` and the trace plot derive from TWC_USA (Konkoly et al., 2021; CC BY 4.0).
