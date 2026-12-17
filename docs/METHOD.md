# Method

Each step reads files and writes files, so any step can be rerun alone.

## 1. Synthetic videos (`synth.py`)

The videos are drawn by a script, so the position, radius and identity of every drop are known exactly. This is the ground truth, saved in `truth.json`.

Drops drift with a random push at each frame, bounce on the walls, and merge when they overlap (area and momentum are kept). The background has uneven lighting, then blur and noise are added. Every video is 640 × 480, 150 frames, 30 frames per second.

| Level | Drops at start | Radius at start (px) | Drop opacity | Noise (grey levels) | Blur (px) |
|---|---|---|---|---|---|
| 1 | 12 | 6 to 20 | 0.50 | 10 | 1.0 |
| 2 | 25 | 3 to 10 | 0.30 | 12 | 1.0 |
| 3 | 40 | 2 to 8 | 0.20 | 15 | 1.5 |
| 4 | 35 | 2 to 7 | 0.15 | 15 | 1.5 |
| 5 | 60 | 2 to 6 | 0.12 | 18 | 2.0 |

A level and a seed always give the same video. Seed 0 is named `level1` to `level5`, the others `level1_s1`, `level1_s2`, and so on.

## 2. SAM 3.1 (`sam_client.py`, `sam_batch.py`, `sam_parse.py`)

The video is sent to the Meta Model API with the text prompt `circle`. SAM returns, for each frame, the objects it found with a box, a confidence and an identity that it keeps from frame to frame. The centre and radius of a drop are computed from its box.

SAM sends nothing for a frame without detection, so the parser fills those frames with an empty list. Every raw response is kept on disk and reused, so a video is not paid for twice.

## 3. OpenCV baseline (`baseline_cv.py`)

No AI here:

1. Subtract the median image of the video to remove the background.
2. Smooth, then keep the pixels above 4 times the estimated noise.
3. Keep the connected blobs of at least 6 pixels.
4. Link each blob to the nearest one in the previous frame (10 px at most).

## 4. Measurements and coverage (`measure.py`)

This step never uses the ground truth. From the SAM tracks it computes the number of drops, their radius and their speed.

It also compares SAM with OpenCV. An OpenCV blob with no SAM detection within 8 px may be a drop that SAM missed:

```
estimated coverage = SAM detections / (SAM detections + unmatched OpenCV blobs)
```

Below 0.8, the report must carry a warning. The weak point is built in: if OpenCV sees noise, the noise counts as missed drops and the coverage is too low.

## 5. Report and verifier (`report_agent.py`, `verifier.py`)

Muse Spark receives the measurements as JSON and writes a report of at most 180 words. The verifier is plain code with fixed rules. It rejects a report if:

- a number is not in the measurements (rounding and percentages are accepted);
- the warning is missing, or present when it should not be;
- a warning does not mention the bias toward larger drops;
- a raw field name such as `estimated_coverage` appears;
- a number has more than 2 decimals;
- two words are glued together.

The problems are sent back to the model, which gets two more attempts. The final report is marked `VERIFIED` or `NOT VERIFIED`.

The verifier does not understand sentences. It cannot see that a correct number describes the wrong thing.

## 6. Scoring (`evaluate.py`, `analysis.py`)

Scoring is the only part that uses the ground truth. In each frame, detections and true drops are paired one to one to minimise the total distance, and a pair counts if the centres are at most 8 px apart.

- **Recall:** share of the true drops that were found.
- **Precision:** share of the detections that are true drops.
- **Identity switch:** a true drop whose predicted identity changes.
- **Correct merge:** after a merge, the new drop keeps the identity of one of its two parents.
