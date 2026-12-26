"""Replay of the chained ego pose against recorded GPS."""
import numpy as np

from openpilot.tools.lib.logreader import LogReader

from moonpilot.lab import DEFAULT_ROOT, cached, expand
from moonpilot.pose import PoseTracker, PriorChannel, latlon_to_enu, odometry_sample, push_odometry_sample
from moonpilot.lab.routes import add_routes_arg

EXTRACT_VERSION = 1


def _build(segs: list[str]) -> dict[str, np.ndarray]:
  prior, tracker = PriorChannel(), PoseTracker()
  truth_service, gps_origin = None, None
  truth, logged, poses = [], [], []
  for msg in LogReader(segs, sort_by_time=True):
    service = msg.which()
    t = msg.logMonoTime * 1e-9
    if service == "moonpilotState":
      pose = msg.moonpilotState.egoPose
      logged.append((t, bool(pose.valid), float(pose.x), float(pose.y)))
    elif service == "carState":
      prior.push(t, float(msg.carState.vEgo))
    elif service == "cameraOdometry":
      sample = odometry_sample(msg.cameraOdometry, prior, valid=bool(msg.valid))
      if sample is not None:
        push_odometry_sample(tracker, sample)
      if tracker.has_origin:
        poses.append((tracker.mono_time, tracker.x, tracker.y))
    elif service in ("gpsLocationExternal", "gpsLocation"):
      g = getattr(msg, service)
      if service == "gpsLocationExternal" and truth_service != service:
        truth, gps_origin, truth_service = [], None, service
      elif truth_service is None:
        truth_service = service
      if service == truth_service and g.hasFix:
        lat, lon = float(g.latitude), float(g.longitude)
        gps_origin = gps_origin or (lat, lon)
        truth.append((t, *latlon_to_enu(lat, lon, *gps_origin)))
      tracker.push_gps(float(g.latitude), float(g.longitude), horizontal_accuracy=float(g.horizontalAccuracy),
                       has_fix=bool(g.hasFix), bearing_deg=float(g.bearingDeg), speed=float(g.speed))
  return {"truth": np.asarray(truth, dtype=float).reshape((-1, 3)),
          "pose": np.asarray(poses, dtype=float).reshape((-1, 3)),
          "logged": np.asarray(logged, dtype=float).reshape((-1, 4)),
          "truth_service": np.asarray(truth_service or "none")}


def extract(route: str, root: str = DEFAULT_ROOT) -> dict[str, np.ndarray]:
  return cached(route, "pose", EXTRACT_VERSION, root, _build)


def _rms(x):
  x = np.asarray(x, dtype=float)
  x = x[np.isfinite(x)]
  return float(np.sqrt(np.mean(x * x))) if len(x) else float("nan")


def _nearest(t, logged):
  if not len(t) or not len(logged):
    return np.empty((0, 4))
  if len(logged) == 1:
    return np.repeat(logged, len(t), axis=0)
  right = np.searchsorted(logged[:, 0], t)
  right = np.clip(right, 1, len(logged) - 1)
  left = right - 1
  choose_left = np.abs(t - logged[left, 0]) <= np.abs(logged[right, 0] - t)
  return logged[np.where(choose_left, left, right)]


def _run(args):
  for route in expand(args.routes, args.root):
    d = extract(route, args.root)
    truth, pose, truth_service = d["truth"], d["pose"], str(d["truth_service"])
    if len(truth) and len(pose):
      xy = np.column_stack([np.interp(pose[:, 0], truth[:, 0], truth[:, j]) for j in (1, 2)])
      pose_rmse = _rms(np.linalg.norm(pose[:, 1:3] - xy, axis=1))
      print(f"{route}: truth={truth_service}; chained pose RMSE {pose_rmse:.3f} m ({len(pose)} poses, {len(truth)} truth fixes)")
    else:
      print(f"{route}: truth={truth_service}; chained pose RMSE unavailable (no pose origin or truth)")
    match = _nearest(pose[:, 0], d["logged"])
    mask = match[:, 1].astype(bool)
    err = np.linalg.norm(pose[mask, 1:3] - match[mask, 2:4], axis=1) if len(match) else []
    print(f"  egoPose replay/logged RMSE {_rms(err):.3f} m ({int(mask.sum())} valid matches)")


def register(sub):
  p = sub.add_parser("pose", help="replay the ego pose against recorded drives")
  add_routes_arg(p, ["latest"])
  p.set_defaults(fn=_run)
