# Usage

Run every command from the root of the repository, with the virtual environment active.

## Offline commands (free)

| Command | What it does |
|---|---|
| `python -m pytest -q` | Run the unit tests |
| `python -m zerolabel.reproduce` | Rebuild the results for seed 0 |
| `python -m zerolabel.reproduce --seeds 0 1 2 3` | Same for the 20 videos |
| `python -m zerolabel.reproduce --force` | Also recompute the OpenCV tracks |
| `.\tasks.ps1 test`, `reproduce` or `all` | Shortcuts; they expect the environment in `.venv` |

`reproduce` generates the missing videos, runs OpenCV, reads the cached SAM responses if there are any, then writes the tables and figures. It never calls a paid API. Without SAM responses, the SAM rows and the figures that need them are left out.

## Paid commands

SAM and Muse Spark are billed by Meta. Put your key in a file named `.env` at the root. Git ignores this file; never commit it.

```
MODEL_API_KEY=your_key
```

**Run SAM on benchmark videos.** Start with `--dry-run`, which lists the calls and makes none:

```powershell
python -m zerolabel.sam_batch --videos level1 level2 level3 level4 level5 --dry-run
python -m zerolabel.sam_batch --videos level1 level2 level3 level4 level5
python -m zerolabel.reproduce
```

The videos must exist first, so run `reproduce` once before. A video that already has a complete response is skipped. If the connection drops, the script tries again, up to 3 times (`--retries`), and each attempt is a new call.

SAM usage is reported in frames (150 per video here). The price per frame is not recorded in this repository: check it with Meta before a large run.

**Repeat identical calls** to study the variability:

```powershell
python -m zerolabel.sam_batch --videos level3 --repeat 2 --dry-run
```

**Write the reports:**

```powershell
python -m zerolabel.report_agent --measures outputs/measures/level1.json outputs/measures/level3.json --out outputs/reports --dry-run
python -m zerolabel.report_agent --measures outputs/measures/level1.json outputs/measures/level3.json --out outputs/reports
```

## Use your own video

This path has not been evaluated on real footage yet. Replace `30` with the frame rate of your video and `150` with its number of frames.

```powershell
python -m zerolabel.sam_client --video my_video.mp4 --out outputs/sam_raw/my_video      # paid
python -m zerolabel.sam_parse --raw outputs/sam_raw/my_video/circle.jsonl --out outputs/sam_tracks/my_video.json --frames 150
python -m zerolabel.baseline_cv --video my_video.mp4 --out outputs/cv_tracks/my_video.json
python -m zerolabel.measure --sam outputs/sam_tracks/my_video.json --cv outputs/cv_tracks/my_video.json --fps 30 --out outputs/measures/my_video.json
```

The OpenCV step expects a fixed camera, because it subtracts the median image of the video. Unlike `sam_batch`, `sam_client` does not check the cache: running it again is a new paid call.

## Output files

| Path | Content |
|---|---|
| `data/synth/<video>/` | `video.mp4` and `truth.json` |
| `outputs/sam_raw/<video>/` | Raw SAM responses (the cache, keep it) |
| `outputs/sam_tracks/`, `outputs/cv_tracks/` | Detections per frame |
| `outputs/measures/` | Measurements and estimated coverage |
| `outputs/benchmark.md` | SAM against OpenCV, seed 0 |
| `outputs/analysis/analysis.md` | All the analyses, all seeds |
| `outputs/figures/` | Figures |

## Training environment

`requirements-train.txt` prepares the next phase, a small report-writing model. It needs Python 3.11 or 3.12. No training code is in the repository yet.
