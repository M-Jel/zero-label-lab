# zero-label-lab

Measure drops in lab videos without labelling any frame, and get a warning when the measurement should not be trusted.

A general-purpose segmentation model (Meta SAM 3.1) finds and follows the drops from one word, `circle`. A classical OpenCV detector runs next to it as a cross-check. A language model (Meta Muse Spark) then writes a short report, and a rule-based verifier checks every number in it.

So far it has only been tested on synthetic videos. Real droplet videos are the next step.

![Level 2, frame 75: drops found by SAM in green, missed drops in red](assets/gallery_level2_f75.png)

## Main results

Measured on 20 synthetic videos (5 difficulty levels × 4 random seeds, 150 frames each) where the exact position and size of every drop is known.

- SAM is precise but misses the small drops. At least 98% of its detections are real drops at every level. But it finds 0% of the drops with a radius under 4 px, 42% between 6 and 8 px, and 98% or more from 12 px.
- The cross-check detects this without ground truth. The estimated coverage follows the true recall (Pearson r = 0.94, 95% CI 0.86 to 1.00). All 16 videos where SAM missed more than 20% of the drops got a warning.
- The cross-check also raises false alarms. Two of the four easiest videos got a warning although SAM was perfect, because OpenCV saw drops that do not exist.

| Level | SAM recall | SAM precision | OpenCV recall | OpenCV precision |
|---|---|---|---|---|
| 1 (clear) | 1.000 | 0.999 | 0.951 | 0.663 |
| 2 (clear) | 0.704 | 0.992 | 0.971 | 0.904 |
| 3 (needs focus) | 0.272 | 0.980 | 0.817 | 0.930 |
| 4 (very hard) | 0.008 | 1.000 | 0.601 | 0.798 |
| 5 (beyond the human eye) | 0.001 | 1.000 | 0.161 | 0.735 |

Recall is the share of real drops that were found, averaged over 4 videos. Precision is the share of detections that are real drops. At levels 4 and 5, SAM's precision rests on only 133 and 21 detections.

![Recall by drop radius, SAM against OpenCV](assets/recall_by_radius.png)

All tables, figures and caveats: [docs/RESULTS.md](docs/RESULTS.md).

## How it works

```mermaid
flowchart LR
    V[Video] --> S["SAM 3.1<br/>prompt: circle"]
    V --> O["OpenCV<br/>cross-check"]
    S --> M["Measurements<br/>counts, sizes, speeds"]
    S --> G["Estimated coverage"]
    O --> G
    M --> R["Muse Spark<br/>writes the report"]
    G --> R
    R --> C{"Verifier"}
    C -- "problems, up to 2 fixes" --> R
    C -- "ok" --> F["VERIFIED report"]
```

When the estimated coverage is below 0.8, the report must start with a warning. For example, on level 3:

> WARNING: The main model probably missed many drops, so the counts are too low. On our synthetic benchmark, the drops that SAM missed were mostly the small ones, so the size statistics are probably biased toward larger drops.

Details of each step: [docs/METHOD.md](docs/METHOD.md).

## Quick start

Tested on Windows with Python 3.15. No API key is needed for this part.

```powershell
git clone https://github.com/M-Jel/zero-label-lab.git
cd zero-label-lab
python -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
python -m pytest -q              # unit tests
python -m zerolabel.reproduce    # generate the videos, run OpenCV, score it
```

The SAM responses are not in the repository, so a fresh clone rebuilds the OpenCV results only. To get the SAM results you need a Meta Model API key, and those calls are billed. See [docs/USAGE.md](docs/USAGE.md).

## Limits

- The videos are synthetic. Nothing here shows yet how well this works on real footage.
- Size and contrast change together across the levels, so the difficulty levels do not isolate one cause.
- Only one prompt (`circle`) was used.
- The verifier checks numbers, not meaning: a correct number attached to the wrong quantity can pass.

## Next steps

- Test on real droplet videos, starting with public datasets whose licence allows it.
- Reduce the false alarms of the cross-check, using videos that are not in this benchmark.
- Train a small open model to write the reports, with the verifier as the reward.

## Repository

| Path | Content |
|---|---|
| `zerolabel/` | Python package, one module per step |
| `tests/` | Offline unit tests |
| `docs/` | [Method](docs/METHOD.md), [results](docs/RESULTS.md), [usage](docs/USAGE.md) |
| `assets/` | Figures used in the documentation |

`data/` and `outputs/` are created locally and are not versioned.

## Licence

The code is under the [MIT licence](LICENSE). SAM 3.1 and Muse Spark are Meta services, used through their API under Meta's own terms.
