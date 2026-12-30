# Claude Code instructions for Mobilcar

Before making changes, read `AGENTS.md` and follow its repository rules. Also inspect the relevant current implementation before proposing replacements.

## Current Visual Odometry work

- Treat Visual Odometry as an **offline analysis feature first**. Do not integrate it into the live driving/control loop unless the user explicitly asks.
- Do not modify `drive.py`, steering/speed control, or hardware-driving behavior as part of an offline odometry task without explicit approval.
- Prefer a new isolated module and tools/tests over changing the stable driving pipeline.
- Keep the ground-motion and far-field-rotation measurements separately observable and testable before fusion (for example, before introducing an EKF).
- Do not claim a drift target is met unless the relevant evaluation was run against a documented ground-truth reference.
- Keep camera geometry explicit: image coordinate convention, ground-plane convention, camera-to-rear-axle extrinsics, lens distortion, and transformation direction must be documented and tested.
- Use actual per-frame timestamps when available. Do not assume a constant FPS if timing data exists.

## Repository-specific facts

See `AGENTS.md` for the authoritative repository map, test commands, and data formats. In particular, its recorded command semantics are:
- `wheel`: steering command in the range 0–100; 50 is straight and values above 50 steer right.
- `speed`: command in the range 0–100; recorded as forward-only, with 0 meaning stopped.
- `processed`: whether the command was computed on that frame.

Do not silently reinterpret command values as physical steering angles or speeds. Calibrate/derive those mappings and state their uncertainty.

## Verification and reporting

- Run the relevant tests and report the exact command and result.
- Separate measured facts, assumptions, and unverified hypotheses.
- Do not commit videos, secrets, private run data, or generated outputs unless explicitly requested.
- Prefer a branch and pull request for non-trivial changes. Never merge a pull request without explicit user approval.
