"""moonpilot's GPS-gated dead-reckoned 2D ego pose.

Short-horizon pose uses `cameraOdometry` (wheel speed forward, VO lateral and yaw) and soft-corrects
position against accepted GPS fixes. The pose feeds the planner's pose-stitched corridor history.

Four things that are not obvious:

- **Forward comes from the wheel, not the VO.** Measured scale is 0.99 to 1.02 either way
  (`slam-spike.md`), but the wheel is the prior every other consumer already trusts, and the
  VO's job here is lateral slip and yaw rate — what the wheels cannot see. When there is no
  wheel sample at the pose time the VO's forward is used, so a bare replay still integrates.
- **The first accepted fix rebases to the origin.** Local ENU is meaningless without one, and
  dead-reckoning from an unknown absolute start is exactly the drift this gate exists to stop.
  The rebase drops position history on purpose: absolute continuity before the first fix is
  not something this module can honestly claim.
- **Yaw is steered by GPS course-over-ground while moving, not only seeded once.** `wz` from
  the VO is a rate and cannot discover a wrong absolute heading. Each accepted moving fix blends
  yaw toward course, and a streak of radius rejects rebases position instead of leaving the
  estimate stuck behind a lost dead-reckon.
- **The gate is `hasFix` plus a horizontal-accuracy ceiling, with a radius reject on top.**
  `horizontalAccuracy == 0` is treated as unknown rather than perfect — qcom's `gpsLocation`
  reports 0 on every corpus sample — so it passes the ceiling and leans on `hasFix` alone.
  A fix farther than `MOONPILOT_POSE_GATE_RADIUS` from the dead-reckon is an outlier (a
  multipath jump or a clock step), not a correction: pulling toward it would be the bug —
  unless it keeps happening, which is the streak rebase above.
- **The wheel speed is read at the odometry's pose time.** `cameraOdometry` describes the pose at
  `timestampEof - CAM_ODO_POSE_DELAY`; `PriorChannel` interpolates the wheel speed there and never
  extrapolates. Keep the odometry in its calibrated frame, which is aligned with the car in pitch
  and yaw, as the wheel speed, GPS course and model road edges are.
"""

import math
from collections import deque
from typing import NamedTuple

import numpy as np
from openpilot.selfdrive.locationd.locationd import CAM_ODO_POSE_DELAY, MIN_STD_SANITY_CHECK, TRANS_SANITY_CHECK

R_EARTH = 6378137.0  # m; WGS84 equatorial radius

# Fork-owned tuning. Tune by replaying a route and watching chained RMSE against LLK
# (`python -m moonpilot.lab pose`; the cached drives carry gpsLocation only).
MOONPILOT_POSE_MAX_HACC = 15.0  # m; worse than this is not a gate we trust
MOONPILOT_POSE_GATE_RADIUS = 50.0  # m; reject a fix this far from the dead-reckon as an outlier
MOONPILOT_POSE_GPS_ALPHA = 0.25  # per-fix blend toward GPS ENU; 1 Hz ≈ 4 s time constant
MOONPILOT_POSE_MIN_DT = 1e-3  # s; below this the odom step is a repeat, not an interval
MOONPILOT_POSE_MAX_DT = 0.5  # s; a longer gap is a hole — skip rather than leap
MOONPILOT_POSE_BEARING_MIN_SPEED = 3.0  # m/s; below this GPS bearing is noise, not heading
MOONPILOT_POSE_YAW_ALPHA = 0.25  # per-fix blend of yaw toward course-over-ground; same τ as position
# Consecutive radius rejects before position is rebased hard. Multipath does not sit >50 m off
# for five seconds while the dead-reckon is healthy; a lost heading does.
MOONPILOT_POSE_REBASE_STREAK = 5
MOONPILOT_POSE_PRIOR_WINDOW_S = 1.0  # s of wheel-speed samples kept


class OdometrySample(NamedTuple):
  mono_time: float  # s, monotonic; the odometry's pose time
  v_ego: float | None  # m/s, the wheel speed at that time; None when no samples span it
  trans: np.ndarray
  rot: np.ndarray


class PriorChannel:
  """The wheel speed, sampled in time and read by interpolation; `at` returns None rather than extrapolating."""

  def __init__(self):
    self.window: deque[tuple[float, float]] = deque()

  def push(self, mono_time: float, value: float) -> None:
    if not (math.isfinite(mono_time) and math.isfinite(value)):
      return
    self.window.append((mono_time, value))
    while self.window[0][0] < mono_time - MOONPILOT_POSE_PRIOR_WINDOW_S:
      self.window.popleft()

  def at(self, mono_time: float) -> float | None:
    if not math.isfinite(mono_time) or len(self.window) < 2:
      return None
    times = [sample[0] for sample in self.window]
    if not (times[0] <= mono_time <= times[-1]):
      return None
    return float(np.interp(mono_time, times, [sample[1] for sample in self.window]))


def odometry_sample(odometry, prior: PriorChannel, valid=True) -> OdometrySample | None:
  """Validate one camera-odometry message and align it to its pose-time wheel speed."""
  if not valid or min(len(odometry.trans), len(odometry.transStd), len(odometry.rot)) < 3:
    return None
  mono_time = odometry.timestampEof * 1e-9 - CAM_ODO_POSE_DELAY
  trans_std = np.asarray(odometry.transStd, dtype=float)[:3]
  # locationd's checks on the raw calibrated-frame std: at the floor is a failed estimate, past the upper bound no evidence.
  if not (np.all(np.isfinite(trans_std)) and trans_std.min() > MIN_STD_SANITY_CHECK
          and np.linalg.norm(trans_std) <= 10 * TRANS_SANITY_CHECK):
    return None
  return OdometrySample(mono_time, prior.at(mono_time), np.asarray(odometry.trans, dtype=float)[:3], np.asarray(odometry.rot, dtype=float)[:3])


def latlon_to_enu(lat: float, lon: float, lat0: float, lon0: float) -> tuple[float, float]:
  """Geodetic degrees -> local ENU meters relative to (lat0, lon0). x east, y north."""
  x = math.radians(lon - lon0) * R_EARTH * math.cos(math.radians(lat0))
  y = math.radians(lat - lat0) * R_EARTH
  return x, y


def _wrap_pi(a: float) -> float:
  """Wrap to (-π, π]."""
  return (a + math.pi) % (2.0 * math.pi) - math.pi


class PoseTracker:
  """Dead-reckoned body pose in a GPS-seeded local ENU frame, soft-gated by fixes."""

  def __init__(self) -> None:
    self.x = 0.0  # m east of the origin
    self.y = 0.0  # m north of the origin
    self.yaw = 0.0  # rad, CCW from +x (east), right-handed
    self.lat0: float | None = None
    self.lon0: float | None = None
    self.t: float | None = None  # s; last odom stamp
    self._reject_streak = 0
    self.mono_time = 0.0  # s; last odom pose time, for the published message's stamp


  @property
  def has_origin(self) -> bool:
    return self.lat0 is not None


  def push_odom(self, mono_time: float, v_forward: float, yaw_rate: float, v_lateral: float = 0.0) -> None:
    """One body-frame step at the odometry's pose time (seconds, monotonic); yaw_rate CCW and v_lateral left-positive."""
    if not all(math.isfinite(v) for v in (mono_time, v_forward, yaw_rate, v_lateral)):
      return
    if self.t is None:
      self.t = mono_time
      return
    dt = mono_time - self.t
    self.t = mono_time
    if not (MOONPILOT_POSE_MIN_DT < dt < MOONPILOT_POSE_MAX_DT):
      return
    # Mid-point yaw so a constant turn integrates without the end-of-step bias.
    yaw_mid = self.yaw + 0.5 * yaw_rate * dt
    c, s = math.cos(yaw_mid), math.sin(yaw_mid)
    self.x += (c * v_forward - s * v_lateral) * dt
    self.y += (s * v_forward + c * v_lateral) * dt
    self.yaw += yaw_rate * dt
    self.mono_time = mono_time

  def push_gps(self, lat: float, lon: float, horizontal_accuracy: float | None = None,
               has_fix: bool = True, bearing_deg: float | None = None, speed: float | None = None) -> bool:
    """Gate and apply one GPS fix. True when the fix moved the estimate (rebase, blend, or streak rebase)."""
    if not has_fix:
      return False
    if not (math.isfinite(lat) and math.isfinite(lon)):
      return False
    h_acc = MOONPILOT_POSE_MAX_HACC if horizontal_accuracy is None else float(horizontal_accuracy)
    if not math.isfinite(h_acc) or h_acc < 0.0 or h_acc > MOONPILOT_POSE_MAX_HACC:
      return False

    steer = (
      bearing_deg is not None and speed is not None
      and math.isfinite(bearing_deg) and math.isfinite(speed)
      and speed >= MOONPILOT_POSE_BEARING_MIN_SPEED
    )

    if self.lat0 is None:
      self.lat0, self.lon0 = lat, lon
      self.x = 0.0
      self.y = 0.0
      if steer and bearing_deg is not None:
        # GPS bearing is course-over-ground, degrees clockwise from true north; local yaw is
        # CCW from east.
        self.yaw = math.pi / 2.0 - math.radians(bearing_deg)
      return True

    # Yaw is steered even when the position gate below rejects: a multipath jump moves the
    # reported position, not the course, and a wrong heading is what makes the radius trip.
    if steer and bearing_deg is not None:
      target = math.pi / 2.0 - math.radians(bearing_deg)
      self.yaw += MOONPILOT_POSE_YAW_ALPHA * _wrap_pi(target - self.yaw)

    assert self.lat0 is not None and self.lon0 is not None  # the first fix above is what sets them
    gx, gy = latlon_to_enu(lat, lon, self.lat0, self.lon0)
    if math.hypot(gx - self.x, gy - self.y) > MOONPILOT_POSE_GATE_RADIUS:
      self._reject_streak += 1
      if self._reject_streak < MOONPILOT_POSE_REBASE_STREAK:
        return False
      # Sustained disagreement means the dead-reckon lost position; trust the fix.
      self.x, self.y = gx, gy
      self._reject_streak = 0
      return True

    self._reject_streak = 0
    self.x += MOONPILOT_POSE_GPS_ALPHA * (gx - self.x)
    self.y += MOONPILOT_POSE_GPS_ALPHA * (gy - self.y)
    return True

def push_odometry_sample(tracker, sample) -> None:
  # cameraOdometry is forward-right-down (log.capnp, common/transformations/README.md): a right turn is +rot[2] and a
  # rightward slide +trans[1]. The tracker is ENU, CCW/left-positive, so both flip here, at the boundary.
  tracker.push_odom(sample.mono_time, v_forward=sample.v_ego if sample.v_ego is not None else float(sample.trans[0]),
                    yaw_rate=-float(sample.rot[2]), v_lateral=-float(sample.trans[1]))


def fill_ego_pose(message, tracker: PoseTracker, now: float) -> None:
  """Write one pose onto a `moonpilotState` message. The publisher's half of the contract.

  `valid` is false until the first accepted fix has set the origin, and when `now` says the last
  odometry sample is stale: a consumer that has not seen a rebase has no frame to read x/y in, and
  a dead tracker must not keep a last pose alive.
  """
  field = message.moonpilotState.egoPose
  field.valid = tracker.has_origin
  if not tracker.has_origin:
    return
  field.monoTime = int(tracker.mono_time * 1e9)
  field.x = tracker.x
  field.y = tracker.y
  field.yaw = tracker.yaw
  age = now - tracker.mono_time
  field.valid = 0.0 <= age <= MOONPILOT_POSE_MAX_DT


def read_ego_pose(state, now_ns: int) -> tuple[float, float, float] | None:
  """`(x, y, yaw)` from a `moonpilotState` whose pose is valid, fresh and finite, or None. The consumer's half."""
  if state is None or not state.egoPose.valid:
    return None
  pose = state.egoPose
  age = now_ns - pose.monoTime
  if age < 0 or age > MOONPILOT_POSE_MAX_DT * 1e9:
    return None
  if not all(math.isfinite(v) for v in (pose.x, pose.y, pose.yaw)):
    return None
  return (pose.x, pose.y, pose.yaw)
