# The ego pose

Implementation: `moonpilot/pose.py`, whose docstring holds the design; `leadd` publishes it as `moonpilotState.egoPose`. Its one consumer is `MoonpilotSqueeze`'s corridor history.

- **Frames.** Modeld publishes the pose network output in the calibrated frame, aligned in pitch and yaw with the car, as are the road edges, the wheel speed and the GPS heading; rotating odometry into the device frame would mix frames whenever the mounting is not straight. `cameraOdometry` is forward-right-down, so a right turn is a positive `rot[2]` and a rightward slide a positive `trans[1]`; the tracker is ENU, CCW/left-positive, and `push_odometry_sample` flips both at that boundary (integrated `rot[2]` matched the clockwise GPS bearing change on 7 of 7 turn intervals of recorded routes). Calibrated roll is device roll, not necessarily car roll; the planar pose approximates road-plane motion.
- **The wheel speed is read at the odometry's exposure time.** Latest-with-latest pairing adds 0.15–0.35 m/s error while braking; publish-time pairing retains 30 % of it. Publish lag measured 30.5 ms median (p95 33.5, max 200) over 13k frames. `PriorChannel` interpolates there and never extrapolates.
- **A std at locationd's floor is not evidence.** `odometry_sample` refuses a frame whose raw `transStd` has any component at or under `MIN_STD_SANITY_CHECK`, or a norm past locationd's upper bound. A refused frame does not step the pose.
- **The corridor matches each strip's `timestampEof` to `egoPose.monoTime`**, within half a model period. Camera odometry describes motion `CAM_ODO_POSE_DELAY` before its own frame, so a later odometry frame provides the pose at the strip's capture time. A strip waits that delay plus three model periods and is dropped, not given a neighbour's pose, if it never arrives. A GPS streak rebase snaps position without invalidating the pose, so a jump between consecutive matched poses beyond twice the planner's travel plus 1 m clears the history.

`python -m moonpilot.lab pose --routes latest` puts the chained pose 2.6 / 3.7 m RMSE from `gpsLocation` on `0000043f` / `0000043e`. Those drives carry no `gpsLocationExternal`.

## Why it does not correct the ego speed

The fork once blended this odometry with the wheel speed over 5 s and planned from the result (`egoCorrection`, now a deprecated field, behind `MoonpilotSlam`). It is gone for three reasons:

- **It was less accurate than the wheel speed it corrected**: speed RMSE against GPS 0.538 / 0.378 m/s on `0000043f` / `0000043e`, where wheel speed alone had 0.517 / 0.339.
- **It put its error into the closing speed.** radard builds the lead's speed as `vRel` plus the raw `vEgo`, so correcting `vEgo` alone changes the difference of the two, which the lead law acts on.
- **It did little**: ±0.12 m/s of zero-mean noise, moving the planner's ask by at most 0.04 m/s² at p95.
