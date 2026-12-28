# Final project: two cars at once that recognise objects

This branch (`The-finel-project`) extends Ex4 "The Amazing Race". In Ex4 one car follows a lane around a board as fast as it can.
In the final project **two cars drive on the board at the same time**, and each one recognises certain objects.
Changed 2026-12-28: no city, no traffic lights, no roundabout.
More features may be added later.
The Ex4 hand-in stays as it is on `main`. Everything for the final project is added here.

## Goal
1. **Two cars at the same time**, each driving its own lane on its own.
2. **Recognising objects** in each car's camera: which objects is still to be decided (for example the other car, or an object that blocks the lane).
3. A possible reaction to an object that blocks the lane: stop and back up, replaying the last seconds of commands backwards (the camera looks forward only).

All of it uses classic image processing with OpenCV and NumPy, which are already in `requirements.txt`. No neural network (no YOLO) and no new libraries.

**Two cars, one laptop each.** Every car is its own Wi-Fi network (`WL_FPV_CAR_...`) with the same address (172.16.11.1).
A laptop with one Wi-Fi card can join only one car, so the plan is two laptops, one per car, each running `go.py`.
One laptop with a second USB Wi-Fi adapter would also work, but the code would have to bind each car to its own network card.

## How we work
- Every feature is first tested **on recorded video** (no car), then in the simulator, and only then on the real car.
- A change stays only if it **improves the numbers** on the same recordings (before vs. after).
- The lane driving is the Ex4 one: `go.py race` (Steady Drive, `config/steady_drive.json`) with fixes 11-13 (see the main [README](../README.md)).

## Stages
| # | Stage | Status |
|---|---|---|
| 1 | Lane image accuracy, measured on recorded runs | done (2026-12-28), see below |
| 2 | Object detection on recorded video: extend `src/mobilcar/obstacle_detector.py` | next: needs recordings with objects |
| 3 | Two cars at the same time (two laptops, one car each) | planned |
| 4 | The reaction to an object (e.g. stop and back up) | planned |
| 5 | Real cars together, video, documentation | planned |

## Stage 1: lane image accuracy (2026-12-28)
We replayed four recorded runs of 2026-12-27 offline through Steady Drive's detection: 14:33, 16:31, 13:50 and 13:20, pink board, 60-90 s each.
Only frames with the car on the board count (the board is at least 60 % of the near picture).

| | Lane detected (tier 0-1) | Far point jumps (> half a lane between frames) | Time per frame |
|---|---|---|---|
| Today | 72.8 % | 69 (2.9 % of frame pairs) | ~25 ms replayed alone (16-19 ms live) |

**Why detection fails** (12 failed frames looked at by eye, run 14:33):

| Cause | Frames |
|---|---|
| A line left the picture: the car is near the board's edge and sees one line only | 5 |
| A sharp bend: the line curves out of the picture | 2 |
| Motion blur | 2 |
| A hand in the picture (someone moving the car) | 2 |
| Many lines together (the S) | 1 |

There is no glare (almost no white pixels on the board), and the board is about as bright in failed frames as in good ones, so shadows are not the cause.
Failed frames are about 15 % blurrier.

**Three enhancer changes, each tested alone** on the same four runs:

| Change | Detected | Jumps | Kept? |
|---|---|---|---|
| A: keep small dash pieces (`min_blob_area_sm` 180 -> 90) | 72.8 % | 69 | no, no change |
| B: darker ink (`gamma_ink` 1.45 -> 1.8) | 72.4 % | 74 | no, worse |
| C: higher black level (`black_frac` 0.15 -> 0.25) | 72.9 % | 77 | no, more jumps |

None was kept. The picture is not the problem. The car drifts away from the dashed line until the line is out of view, and a better picture cannot show a line the camera does not see.

## Stage 2: object detection (next)
What exists: `src/mobilcar/obstacle_detector.py` finds orange/red cones (`cone_mask`) and objects darker than the road (`generic_mask`).
It finds where an object touches the ground, projects it to a top view, and confirms it over 2 frames in a row.
It is used only by the older pipeline (`src/mobilcar/pipeline.py`, the simulator), not by `tools/pink30/drive.py`, and it is off by default.
Reverse exists only in manual driving (key S, at most 30 steps below 0x80).

Plan:
- an obstacle = a region **inside the lane** that is neither the board's colour nor a painted line, taken from the **original** picture (not the enhancer's);
- ignore shadows, the lines, and everything outside the lane; confirm over several frames in a row;
- distance from the point where the object touches the floor;
- a red box on the overlay.

### Recordings needed (manual driving, `python go.py`, press **Rec** on the page)
Drive slowly towards each object standing in the lane and stop just before it:
- dark (a phone, a wallet);
- light (a white cup or box);
- coloured (a blue bottle, a green toy);
- large (a bag, a standing book);
- the board's colour (something pink or red): the hardest case;
- one recording with **no** object, to check that nothing is found when nothing is there.

Each recording is saved in `outputs/web_*` (`original.mp4` = the car's camera).
