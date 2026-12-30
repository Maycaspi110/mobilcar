# Part 1 (the original assignment): open tasks

Autonomous driving, lane detection, the city app, traffic lights, pedestrians, objects, stopping, going round,
back to the lane. Kept apart from part 2 (the visual odometry research, `docs/ODOMETRY_VO.md`).

Restore point of the driving that works: tag `restore-good-driving-2026-12-30` (commit a685f54).
Work in progress (not in the drive): local branch `part1-wip-stops`.

## Found on the recordings (2026-12-30), not yet in the drive
1. **Stopping for an object: missed when the detection flickers.** Run 18:05, 401.8-404.2 s: a shoe at the board's
   side was "near" in 4 frames with misses between them, never 3 in a row (`AvoidConfig.confirm`): no stop, only
   slower. Fix on `part1-wip-stops`: 3 of the last 5 frames. On the runs of 28-12 .. 30-12 it adds that stop, one
   beside the earbuds case (28-12 20:48, 162 s) and one false one at the board's edge (28-12 18:47, 28 s), none on
   the laps without objects (15:09, 15:56, 09:44). Needs a test on the car.
2. **The pedestrian / red light stop can end early.** `CityState.apply` stops only while the map's distance to the
   zebra / line is <= 22 cm; that distance is taken round the lap (`tools/city_view.py` `places`), so a stop a little
   past it, or the estimate moving on while standing, reads "a lap away" and the car drives on. Fix on
   `part1-wip-stops`: once stopped, held until green / the crossing is over; then at most speed 13 for 1.5 s.
   3 tests of `tests/test_city.py` still to update.
3. **Going round is off** in `go.py city` since a685f54 (`--go-around` turns it on). To turn back on by default once
   1 and 2 are on the car.
4. **The object's base is out of sight close up.** The camera sees the board from 5.5 cm in front of it = 3.6 cm in
   front of the bumper; at a 2 cm stop the base is under the picture (the avoider carries the distance on with the
   speed, `approach_hold_s`). Check on the car: the stop distance (target ~2 cm), and that "nothing seen" right after
   a stop is not taken as "the road is clear" (`front_blocked`).
5. **Going round, step by step** (detect, slow, stop, measure, look at the next lane, plan with the car's size and
   turning radius, out, past it including the rear, back, on): the planner exists (`src/mobilcar/avoid.py`
   `plan_bypass`, the body inside the solid lines); to test on the car with 1-4 in place. Reverse only when the
   space behind is known to be free: the front camera alone cannot see it (open question).
6. **Priorities** (emergency > collision / lost lane > red light, pedestrian, app stop > object handling > lane):
   the drive step already applies them in this order (`tools/pink30/drive.py` step: lane, floor guard, avoider,
   then the city last); to be written down and tested as one table of cases.
7. Tests to add: object in the middle of the lane with room; both lanes blocked; object in a bend; object lost from
   sight close up; pedestrian; green while the pedestrian still crosses; emergency while going round; back to the
   lane after going round.
