# Results

Date of the SAM runs: November 2026. 20 synthetic videos: 5 levels × 4 seeds, 150 frames each. A detection matches a true drop if the centres are at most 8 px apart.

## Summary per level

Recall is averaged over the 4 videos of a level, with the lowest and highest video in brackets. Precision is computed over all the detections of the level.

| Level | Method | Recall | Precision | Detections | Identity switches | Correct merges / checked / total |
|---|---|---|---|---|---|---|
| 1 | SAM 3.1 | 1.000 (1.000 to 1.000) | 0.999 | 5025 | 0 | 28 / 28 / 28 |
| 1 | OpenCV | 0.951 (0.914 to 0.975) | 0.663 | 7228 | 168 | 6 / 27 / 28 |
| 2 | SAM 3.1 | 0.704 (0.684 to 0.730) | 0.992 | 8427 | 8 | 37 / 37 / 41 |
| 2 | OpenCV | 0.971 (0.961 to 0.981) | 0.904 | 12781 | 222 | 29 / 39 / 41 |
| 3 | SAM 3.1 | 0.272 (0.107 to 0.421) | 0.980 | 4759 | 4 | 35 / 35 / 75 |
| 3 | OpenCV | 0.817 (0.755 to 0.880) | 0.930 | 15275 | 1558 | 64 / 75 / 75 |
| 4 | SAM 3.1 | 0.008 (0.000 to 0.034) | 1.000 | 133 | 0 | 2 / 2 / 57 |
| 4 | OpenCV | 0.601 (0.536 to 0.672) | 0.798 | 12753 | 3161 | 39 / 57 / 57 |
| 5 | SAM 3.1 | 0.001 (0.000 to 0.004) | 1.000 | 21 | 0 | 1 / 1 / 131 |
| 5 | OpenCV | 0.161 (0.138 to 0.188) | 0.735 | 5476 | 2424 | 22 / 120 / 131 |

A merge is checked only if the method saw a parent and the new drop. SAM follows the drops it sees very well, but it found nothing at all in 6 of the 8 videos of levels 4 and 5.

OpenCV finds more drops but loses their identity often, and it invents drops, even on the easiest level.

## Size bias

![Recall by true radius](../assets/recall_by_radius.png)

| True radius (px) | True drops (all frames) | SAM recall | OpenCV recall |
|---|---|---|---|
| under 4 | 21836 | 0.000 | 0.191 |
| 4 to 6 | 26530 | 0.022 | 0.565 |
| 6 to 8 | 14508 | 0.419 | 0.892 |
| 8 to 12 | 9213 | 0.786 | 0.924 |
| 12 to 16 | 1965 | 0.999 | 0.969 |
| 16 and more | 2371 | 0.982 | 0.934 |

Harder levels have drops that are both smaller and fainter, so part of this gap comes from contrast. The bias also appears inside a single level, where the contrast is the same for all drops: on `level2`, SAM recall is 0.064 at 4 to 6 px and 0.927 at 6 to 8 px.

In practice, sizes measured with SAM alone are biased toward large drops.

| Level 3, frame 75 | Level 4, frame 75 |
|---|---|
| ![15 of 28 drops found](../assets/gallery_level3_f75.png) | ![0 of 24 drops found](../assets/gallery_level4_f75.png) |

Green: found by SAM. Red: missed. The contrast is stretched to make the faint drops visible.

## Does the estimated coverage tell the truth?

![Estimated coverage against true recall](../assets/coverage_vs_recall.png)

The coverage is computed without ground truth. Compared with the true recall of SAM on the 20 videos:

- Pearson r = 0.941 (95% bootstrap interval 0.862 to 0.997)
- Spearman ρ = 0.926 (0.720 to 0.998)
- average gap 0.078

The 16 videos with a recall under 0.8 all got a warning. The coverage never exceeds the true recall by more than 0.043.

There were also two false alarms. On level 1, SAM found every drop, but two of the four videos got a warning:

| Video | Estimated coverage | True SAM recall | OpenCV precision |
|---|---|---|---|
| `level1` | 0.880 | 1.000 | 0.876 |
| `level1_s1` | 0.634 | 1.000 | 0.628 |
| `level1_s2` | 0.876 | 1.000 | 0.871 |
| `level1_s3` | 0.423 | 1.000 | 0.402 |

The cause is the false detections of OpenCV. I did not change the threshold after seeing this, because tuning it on the test videos would make the result look better than it is.

The correlation should be read with care. The videos cover a very wide range of difficulty, and 8 of the 20 are close to zero on both axes, which helps the correlation. On levels 1 to 3 only (12 videos), Pearson r falls to 0.82 and Spearman ρ to 0.66, because of the two false alarms.

## Is SAM repeatable?

Three identical calls on `level3`:

| Run | Recall | Precision | Detections | Identities |
|---|---|---|---|---|
| 1 | 0.421 | 0.991 | 1839 | 16 |
| 2 | 0.416 | 0.987 | 1820 | 16 |
| 3 | 0.416 | 0.983 | 1832 | 16 |

The outputs are not identical, but they are close: 95 to 98% of the detections are shared between two runs, and the centres of shared detections move by 0.2 to 0.3 px on average. This was tested on one video only.

## Matching distance

Changing the matching distance from 8 px to 4 or 12 px (seed 0) moves SAM recall by 0.002 at most. OpenCV is more sensitive on faint drops. On `level4` its recall goes from 0.558 at 4 px to 0.679 at 12 px.

## Reports

Muse Spark wrote one report for each of the 5 videos of seed 0. All 5 ended `VERIFIED`. Four passed at the first attempt and `level4` needed one correction. That correction came from a verifier rule that was too strict about "10% of drops", since fixed. The estimated cost is 0.065 $ for the 5 reports.
