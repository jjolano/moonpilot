"""Online longitudinal estimator replays on locally cached drives."""
from openpilot.common.realtime import DT_MDL

import numpy as np

from openpilot.tools.lib.logreader import LogReader

from moonpilot.lab import expand, segments
from moonpilot.lab.planner import replay_params
from moonpilot.lab.routes import add_routes_arg
from moonpilot.lead import LeadAccelEstimator
from moonpilot.latency import MOONPILOT_LAG_ESTIMATE_EVERY, LongLagEstimator
from moonpilot.pitch import PitchOffsetEstimator
from moonpilot.radar_latency import RadarLatencyEstimator



def _frames(route, root):
  """Yield planner ticks, retaining each input message until its next log update. The final fields are the retained
  radarState's own log stamp and the vehicleParameters event (whose validity gates the pitch estimator)."""
  latest = {}
  for path in segments(route, root):
    for m in LogReader(path, sort_by_time=True):
      kind = m.which()
      if kind in ("carParams", "carState", "carControl", "controlsState", "radarState", "longitudinalPlan", "vehicleParameters"):
        latest[kind] = m
      if kind != "longitudinalPlan" or not all(k in latest for k in ("carParams", "carState", "carControl", "controlsState", "radarState")):
        continue
      cp, cs, cc, controls, radar = (getattr(latest[k], k) for k in ("carParams", "carState", "carControl", "controlsState", "radarState"))
      yield m.logMonoTime * 1e-9, cp, cs, cc, controls, radar, m.longitudinalPlan, latest["radarState"].logMonoTime, latest.get("vehicleParameters")




def _pitch(args):
  for route in expand(args.routes, args.root):
    est = PitchOffsetEstimator()
    params = replay_params(route, args.root)
    est.restore(params)
    frames = valid = 0
    for _, _, cs, cc, _, _, _, _, vp in _frames(route, args.root):
      pose = cc.orientationNED
      ok = vp is not None and vp.valid and len(pose) == 3 and cs.vEgo > 5.0 and not cs.standstill
      est.update(float(pose[1]) if len(pose) == 3 else 0.0, ok)
      frames += 1
      valid += int(ok)
    print(f"{route}: ticks={frames} valid={valid} status={est.status} estimate={np.degrees(est.estimate):.3f}° applied={np.degrees(est.applied()):.3f}°")


def radar_replay(est, ticks) -> int:
  """Feed `est` once per new radarState frame, as the planner does (a reused frame between two ticks teaches nothing new).
  `ticks` yields `(radar_stamp, leadOne, leadTwo, aEgo)`; returns the number of fresh frames."""
  stamp, fresh = None, 0
  for new_stamp, one, two, a_ego in ticks:
    if new_stamp != stamp:
      est.update((one, two), a_ego)
      stamp, fresh = new_stamp, fresh + 1
  return fresh


def _radar(args):
  for route in expand(args.routes, args.root):
    est = RadarLatencyEstimator()
    est.restore(replay_params(route, args.root))
    ticks = ((radar_t, radar.leadOne, radar.leadTwo, cs.aEgo) for _, _, cs, _, _, radar, _, radar_t, _ in _frames(route, args.root))
    frames = radar_replay(est, ticks)
    applied_ms = est.applied() * 1000
    estimate_ms = est.estimate * 1000
    print(f"{route}: radar_frames={frames} gated_samples={est.samples} status={est.status} estimate={estimate_ms:.1f} ms applied={applied_ms:.1f} ms")


def _fresh_lead_samples(ticks):
  """Replay the lead estimators on the same fresh radar frames and timestamps as the planner."""
  estimators = (LeadAccelEstimator(), LeadAccelEstimator())
  stamp = None
  for new_stamp, radar in ticks:
    if new_stamp == stamp:
      continue
    stamp = new_stamp
    t = stamp * 1e-9
    leads = (radar.leadOne, radar.leadTwo)
    yield t, leads, tuple(est.update(lead, t)[0] for est, lead in zip(estimators, leads, strict=True))


def _lead_replay(args):
  for route in expand(args.routes, args.root):
    estimates, speeds, kalman, present, tracks = ([[], []] for _ in range(5))
    times = []
    ticks = ((radar_t, radar) for _, _, _, _, _, radar, _, radar_t, _ in _frames(route, args.root))
    for t, leads, values in _fresh_lead_samples(ticks):
      times.append(t)
      for i, (lead, estimate) in enumerate(zip(leads, values, strict=True)):
        estimates[i].append(estimate)
        speeds[i].append(lead.vLead)
        kalman[i].append(lead.aLeadK)
        present[i].append(bool(lead.present and lead.radar))
        tracks[i].append(lead.radarTrackId)
    errors, base_errors, under = [], [], 0
    count = 0
    for est, v, base, mask, track in zip(estimates, speeds, kalman, present, tracks, strict=True):
      v, est, base, mask, track = map(np.asarray, (v, est, base, mask, track))
      n = len(v)
      if n < 41:
        continue
      # Centered slope on real radar times, only across a continuous, unchanged radar track.
      duration = np.asarray(times[40:]) - np.asarray(times[:-40])
      ref = (v[40:] - v[:-40]) / np.where(duration > 0, duration, 1.0)
      windows = np.lib.stride_tricks.sliding_window_view(mask, 41)
      ids = np.lib.stride_tricks.sliding_window_view(track, 41)
      valid = windows.all(axis=1) & (ids == ids[:, :1]).all(axis=1) & (duration > 0)
      e, b = est[20:-20][valid], base[20:-20][valid]
      r = ref[valid]
      if len(r):
        errors.extend((e - r).tolist())
        base_errors.extend((b - r).tolist())
        under += int(np.count_nonzero(e < -1.0))
        count += len(e)
    if count:
      kalman_sd = np.std(base_errors)
      current_sd = np.std(errors)
      print(f"{route}: radar_frames={count} aLeadK_error_sd={kalman_sd:.3f} current_error_sd={current_sd:.3f} current_below_-1={under / count:.2%}")
    else:
      print(f"{route}: no scored radar-lead intervals")


def _lag(args):
  from openpilot.selfdrive.controls.lib.longcontrol import LongCtrlState

  for route in expand(args.routes, args.root):
    estimator = None
    frames = attempts = 0
    for _, cp, cs, cc, controls, _, plan, _, _ in _frames(route, args.root):
      if estimator is None:
        estimator = LongLagEstimator(cp, DT_MDL)
        estimator.restore(replay_params(route, args.root))
      valid = (cc.longActive and controls.longControlState == LongCtrlState.pid and cs.vEgo > 5.0 and not cs.standstill
               and not cs.brakePressed and not cs.gasPressed and not controls.forceDecel)
      if estimator.frame % MOONPILOT_LAG_ESTIMATE_EVERY == 0:
        attempts += 1
      estimator.update(float(plan.aTarget), float(cs.aEgo), valid)
      frames += 1
    if estimator is None:
      print(f"{route}: no planner ticks")
    else:
      estimate_ms = estimator.estimate * 1000
      applied_ms = estimator.applied_delay() * 1000
      summary = f"{route}: ticks={frames} attempts={attempts} status={estimator.status} blocks={estimator.valid_blocks}"
      print(f"{summary} estimate={estimate_ms:.1f} ms applied={applied_ms:.1f} ms")


def register(sub):
  for name, fn in (("pitch", _pitch), ("radar-latency", _radar), ("lead-accel", _lead_replay), ("long-lag", _lag)):
    parser = sub.add_parser(name, help=f"Replay the {name} estimator per drive")
    add_routes_arg(parser, ["estimator-engaged"])
    parser.set_defaults(fn=fn)
