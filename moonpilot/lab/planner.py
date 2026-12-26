"""Recorded-drive replay of the fork longitudinal planner.

Every route is replayed in the configuration its own initData recorded, one planner tick per logged `modelV2`, with
each message's real `logMonoTime` and the module's wall clock shimmed to the row's time — so the planner's own age
math (lead age, curve-path age, the pose's staleness check) sees what it saw on the drive. Two ceilings are named
rather than hidden: window overrides the drive did not carry (a marketplace model's smoothing, a car-side constant)
and the car's own brake arbitration, which no replay models — `brake-lamps` reports the drive's real BRKON, not what
the band would have produced.
"""
import contextlib
import math
from collections import deque
from contextlib import contextmanager
from unittest import mock
from functools import partial
from itertools import pairwise
from types import SimpleNamespace
from typing import NamedTuple

import numpy as np
from openpilot.cereal import messaging
from openpilot.cereal.services import SERVICE_LIST
from opendbc.car.car_helpers import interfaces
from openpilot.common.params import Params
from opendbc.car.toyota.values import CAR as ToyotaCar
from opendbc.car.structs import car
from openpilot.common.constants import CV
from openpilot.common.realtime import DT_CTRL, DT_MDL
from openpilot.tools.lib.logreader import LogReader
from moonpilot.latency import MOONPILOT_LAG_BLOCKS_KEY, MOONPILOT_LAG_HISTORY_KEY, MOONPILOT_LAG_KEY
from moonpilot.radar_latency import MOONPILOT_RADAR_LATENCY_KEY, MOONPILOT_RADAR_LATENCY_SAMPLES_KEY, MOONPILOT_RADAR_LATENCY_EVIDENCE_KEY
from moonpilot.features import BRAKE_BAND, ENGINE_COAST
from moonpilot.longcontrol import MoonpilotLongControl
from moonpilot.longitudinal import MOONPILOT_STOP_REST, LongitudinalPlanSource, MoonpilotLongitudinalPlanner, lead_band
from moonpilot.tests.harness import fly, inputs, lead, planner as make_planner, plant_planner
from moonpilot.lab import (
  DEFAULT_ROOT, cached, decode_car_params, drive_config, expand, lag_s, manual_authority, moving_mean, param_index, p95_abs_err, route_moving_mean, runs,
)
from moonpilot.lab.routes import STOP_SHAPE_ROUTE, add_calibration_arg, add_routes_arg

EXTRACT_VERSION = 2
LAMP_VERSION = 1
LAMP_ADDRESS = 0x320  # VSC1S07: the skid-control ECU's own frame, where BRKON is the brake-lamp proxy
CONTROL_VERSION = 1  # one row per carControl frame: the rate the acceleration controller is written for
MANUAL_VERSION = 2
CUES_VERSION = 1
MESSAGES = ("carState", "controlsState", "carControl", "vehicleParameters", "radarState", "selfdriveState", "moonpilotState", "modelV2")
_DEFAULT_PARAMS = Params()


class ReplayParams:
  def __init__(self, values):
    self.values = dict(values)

  def get(self, key, block=False, return_default=False):
    value = self.values.get(key)
    if value is None:
      return _DEFAULT_PARAMS.get_default_value(key) if return_default else None
    if isinstance(value, (bool, int, float, list, dict)):
      return value
    value = value.encode() if isinstance(value, str) else value
    return _DEFAULT_PARAMS.cpp2python(key, value)

  def put(self, key, value):
    self.values[key] = value


class ReplayClock:
  def __init__(self):
    self.now_ns = 0

  def monotonic(self):
    return self.now_ns * 1e-9

  def monotonic_ns(self):
    return self.now_ns


class ReplaySubMaster:
  """The plannerd SubMaster subset, with row-level message timestamps.

  `valid` is snapshot presence, `alive` is stamp age against SERVICE_LIST's frequency, and `freq_ok` is an
  approximation: replay has no process receive history. `recv_time` is likewise publish time, not a process
  read time; the planner's path-age calculation needs the model's publish stamp there.
  """

  def __init__(self, messages, stamps, now_ns, prev_stamps=None):
    self.messages = messages
    self.logMonoTime = dict(stamps)
    self.recv_time = {k: v * 1e-9 for k, v in stamps.items()}
    self.valid = {k: bool(messages[k].valid) if k in messages else False for k in MESSAGES}
    # a service is `updated` when its stamp differs from the previous row's; the first row has no previous, so all are
    self.updated = {k: prev_stamps is None or stamps.get(k) != prev_stamps.get(k) for k in MESSAGES}
    self.alive = {}
    self.freq_ok = dict.fromkeys(MESSAGES, True)
    now = now_ns * 1e-9
    for kind in MESSAGES:
      frequency = SERVICE_LIST[kind].frequency
      stamp = stamps.get(kind)
      self.alive[kind] = stamp is not None and (frequency <= 0.0 or now - stamp * 1e-9 < 10.0 / frequency)
    self.frame = 0

  def __getitem__(self, key):
    return getattr(self.messages[key], key)

  def all_checks(self):
    return all(self.valid.values()) and all(self.alive.values()) and all(self.freq_ok.values())


def _build(segs):
  latest, rows, plans, cp = {}, [], {}, None
  for msg in LogReader(segs, sort_by_time=True):
    kind = msg.which()
    if kind == "carParams":
      cp = msg.carParams.as_builder().to_bytes()
    elif kind == "longitudinalPlan":
      plans[msg.longitudinalPlan.modelMonoTime] = msg.as_builder().to_bytes()
    elif kind in MESSAGES:
      latest[kind] = (msg.as_builder().to_bytes(), int(msg.logMonoTime))
      if kind == "modelV2" and cp is not None and all(k in latest for k in MESSAGES[:-1]):
        rows.append((int(msg.logMonoTime), dict(latest)))
  if not cp or not rows:
    raise ValueError("no planner frames or carParams")
  blob, offsets = bytearray(), []
  for mono, snapshots in rows:
    row = [mono]
    for kind in MESSAGES:
      data, stamp = snapshots.get(kind, (b"", 0))
      row.extend((len(blob), len(data), stamp))
      blob.extend(data)
    plan = plans.get(mono, b"")
    row.extend((len(blob), len(plan)))
    blob.extend(plan)
    offsets.append(row)
  return {"cp": np.frombuffer(cp, dtype=np.uint8), "blob": np.frombuffer(blob, dtype=np.uint8), "offsets": np.asarray(offsets, dtype=np.int64)}


def extract(route, root=DEFAULT_ROOT):
  return cached(route, "planner", EXTRACT_VERSION, root, _build)


class ExtractReader:
  def __init__(self, data):
    self.blob, self.offsets = data["blob"], data["offsets"]

  def stamp(self, row, kind):
    return int(row[2 + MESSAGES.index(kind) * 3])

  def rows(self):
    for row in self.offsets:
      messages, stamps = {}, {}
      for i, kind in enumerate(MESSAGES):
        start, size, stamp = row[1 + i * 3:4 + i * 3]
        if size:
          messages[kind] = messaging.log_from_bytes(self.blob[start:start + size].tobytes())
          stamps[kind] = int(stamp)
      start, size = row[1 + len(MESSAGES) * 3:3 + len(MESSAGES) * 3]
      plan = messaging.log_from_bytes(self.blob[start:start + size].tobytes()) if size else None
      yield int(row[0]), messages, stamps, plan


def replay_params(route, root, overrides=None):
  values = {k: v.encode() for k, v in drive_config(route, root)[1].items()}
  if overrides:
    values.update({k: str(v).encode() for k, v in overrides.items()})
  return ReplayParams(values)



def replay(route, data, root=DEFAULT_ROOT, overrides=None, details=False):
  cp = decode_car_params(data["cp"].tobytes())
  params = replay_params(route, root, overrides)
  clock = ReplayClock()
  planner = MoonpilotLongitudinalPlanner(cp, params=params, clock=clock)
  replayed, logged, active = [], [], []
  detail_rows = [] if details else None
  prev_stamps = None
  for mono, messages, stamps, plan in ExtractReader(data).rows():
    clock.now_ns = mono
    sm = ReplaySubMaster(messages, stamps, mono, prev_stamps)
    prev_stamps = stamps
    planner.update(sm)
    replayed.append(planner.output_a_target)
    plan_reader = plan.longitudinalPlan if plan is not None else None
    logged.append(float(plan_reader.aTarget) if plan_reader is not None else np.nan)
    active.append(bool(messages["carControl"].carControl.longActive))
    if detail_rows is None:
      continue
    lead = messages["radarState"].radarState.leadOne
    cs = messages["carState"].carState
    cc = messages["carControl"].carControl
    mv = messages["modelV2"].modelV2
    detail_rows.append({
      "t": mono * 1e-9,
      "lead_age": (mono - stamps.get("radarState", 0)) * 1e-9 if lead.present else np.nan,
      "manual_authority": manual_authority(cc.longActive, cs.cruiseState.enabled, cs.gearShifter == car.CarState.GearShifter.drive),
      "radar_present": bool(lead.radar),
      "v_ego": float(cs.vEgo),
      "a_ego": float(cs.aEgo),
      "v_cruise": float(cs.vCruise),
      "brake_pressed": bool(cs.brakePressed),
      "gas_pressed": bool(cs.gasPressed),
      "standstill": bool(cs.standstill),
      "cruise_standstill": bool(cs.cruiseState.standstill),
      "long_active": bool(cc.longActive),
      "curvature": float(mv.action.desiredCurvature),
      "model_accel": float(mv.action.desiredAcceleration),
      "lead_present": bool(lead.present),
      "d_rel": float(lead.dRel),
      "v_lead": float(lead.vLead),
      "plan_allow_throttle": bool(planner.allow_throttle),
      "replay_should_stop": bool(planner.output_should_stop),
      "logged_a_target": float(plan_reader.aTarget) if plan_reader is not None else np.nan,
      "logged_should_stop": bool(plan_reader.shouldStop) if plan_reader is not None else False,
      "logged_allow_throttle": bool(plan_reader.allowThrottle) if plan_reader is not None else False,
      "logged_accel": float(cc.actuators.accel),
      "band_pressing": bool(planner.brake_band.pressing),
      "model_slot": bool(planner.model_braking),
      "source": int(planner.source),
    })
  details_array = _details_arrays(detail_rows) if detail_rows else {}
  return np.asarray(replayed), np.asarray(logged), np.asarray(active), details_array


def _details_arrays(details):
  return {k: np.asarray([row[k] for row in details]) for k in details[0]}


def _curve_mask(d):
  """Engaged curve frames: the logged model path's requested lateral accel reaches 1 m/s^2."""
  return d["long_active"] & (np.abs(d["curvature"]) * np.maximum(d["v_ego"], 0.0) ** 2 >= 1.0)


def _rms_about_mean(x, mask):
  mean = moving_mean(x, round(1.0 / DT_MDL))
  return float(np.sqrt(np.mean((x - mean)[mask] ** 2))) if mask.any() else float("nan")


def _skip_no_engaged(route, active):
  if not active.any():
    print(f"{route}: no longActive frames, skipping")
    return True
  return False

class RouteReplay(NamedTuple):
  route: str
  replayed: np.ndarray
  logged: np.ndarray
  active: np.ndarray
  mask: np.ndarray
  err: float
  commit: str
  details: dict


def replay_route(route, root=DEFAULT_ROOT, data=None, overrides=None, details=False):
  commit, _ = drive_config(route, root)
  data = extract(route, root) if data is None else data
  replayed, logged, active, detail_arrays = replay(route, data, root, overrides, details)
  if _skip_no_engaged(route, active):
    return None
  mask = active & np.isfinite(logged)
  return RouteReplay(route, replayed, logged, active, mask, p95_abs_err(replayed, logged, mask), commit, detail_arrays)


def engaged_replays(args, details=False, routes=None):
  for route in expand(args.routes if routes is None else routes, args.root):
    result = replay_route(route, args.root, details=details)
    if result is not None:
      yield result


def _fidelity(args):
  for result in engaged_replays(args):
    print(f"{result.route}: commit {result.commit}, frames {result.mask.sum()}, p95 |aTarget error| {result.err:.4f} m/s^2")


def _band(args):
  for result in engaged_replays(args):
    _, cfg = drive_config(result.route, args.root)
    off, _, _, _ = replay(result.route, extract(result.route, args.root), args.root, {BRAKE_BAND.key: 0})
    off_err = p95_abs_err(off, result.logged, result.mask)
    print(f"{result.route}: commit {result.commit}, as-driven MoonpilotBrakeBand={cfg.get(BRAKE_BAND.key, '0')};")
    print(f"  p95 logged as-driven {result.err:.4f}, band-off {off_err:.4f};")
    print(f"  engaged command sd band on/off {np.std(result.replayed[result.mask]):.4f}/"
          + f"{np.std(off[result.mask]):.4f}; see `brake-lamps` for the car's own BRKON")


def _hf_sd(x, mask):
  """Standard deviation of the command residual after a centered one-second mean."""
  mean = moving_mean(x, round(1.0 / DT_MDL))
  return float(np.std((x - mean)[mask]))


def _smooth(args):
  for result in engaged_replays(args):
    off, _, _, _ = replay(result.route, extract(result.route, args.root), args.root, {BRAKE_BAND.key: 0})
    print(f"{result.route}: commit {result.commit}, engaged aTarget sd band on/off "
          + f"{np.std(result.replayed[result.mask]):.4f}/{np.std(off[result.mask]):.4f} m/s^2,")
    print(f"  HF sd band on/off {_hf_sd(result.replayed, result.mask):.4f}/{_hf_sd(off, result.mask):.4f}, "
          + f"logged p95 {result.err:.4f}")


def _events(args):
  for result in engaged_replays(args):
    duration = result.mask.sum() * DT_MDL
    press_episodes = runs(result.mask & (result.replayed < -0.4))
    represses = sum(start.start - previous.stop <= 2 * round(1 / DT_MDL) for previous, start in pairwise(press_episodes))
    per_minute = len(press_episodes) / max(duration, 1) * 60
    print(
      f"{result.route}: commit {result.commit}, engaged {duration:.1f} s; presses {len(press_episodes)} ({per_minute:.2f}/min),",
      f"re-presses within 2 s {represses} ({represses / max(duration, 1) * 60:.2f}/min);",
    )
    print(f"  peak min/max {np.nanmin(result.replayed[result.mask]):.3f}/{np.nanmax(result.replayed[result.mask]):.3f} m/s^2")


def _lamps_build(segs):
  """BRKON from the car's own VSC1S07 (0x320), decoded from the pt-bus frames the log carries."""
  from opendbc.can.parser import CANParser
  from opendbc.car.toyota.values import Bus, DBC

  parser, times, on = None, [], []
  for msg in LogReader(segs, sort_by_time=True):
    if msg.which() == "carParams" and parser is None:
      cp = decode_car_params(msg.carParams.as_builder().to_bytes())
      parser = CANParser(DBC[cp.carFingerprint][Bus.pt], [("VSC1S07", 50)], 0)
    elif msg.which() == "can" and parser is not None:
      frames = [[c.address, bytes(c.dat), c.src] for c in msg.can if c.address == LAMP_ADDRESS and c.src == 0]
      if frames:
        parser.update([(int(msg.logMonoTime), frames)])
        times.append(int(msg.logMonoTime))
        on.append(bool(parser.vl["VSC1S07"]["BRKON"]))
  return {"lamp_t": np.asarray(times, dtype=np.int64), "lamp": np.asarray(on, dtype=bool)}


def extract_lamps(route, root=DEFAULT_ROOT):
  return cached(route, "lamps", LAMP_VERSION, root, _lamps_build)


def _lamps(args):
  """The car's own brake lamp, beside the planner's press episodes, over engaged speed-control frames above 5 m/s."""
  for result in engaged_replays(args, details=True):
    d = result.details
    lamp = extract_lamps(result.route, args.root)
    if not len(lamp["lamp"]):
      print(f"{result.route}: commit {result.commit}, no VSC1S07 frames in the logs")
      continue
    held = lamp["lamp"][np.clip(np.searchsorted(lamp["lamp_t"], (d["t"] * 1e9).astype(np.int64), side="right") - 1, 0, len(lamp["lamp"]) - 1)]
    mask = result.active & (d["v_ego"] > 5.0)
    duration = mask.sum() * DT_MDL
    press = runs(mask & (result.replayed < -0.4))
    reps = sum(a.start - b.stop <= round(2 / DT_MDL) for b, a in pairwise(press))
    lit = runs(mask & held)
    relights = sum(a.start - b.stop <= round(2 / DT_MDL) for b, a in pairwise(lit))
    print(f"{result.route}: commit {result.commit}, engaged>5 {duration:.1f} s; brake-lamp episodes {len(lit)} ({len(lit) / max(duration, 1) * 60:.2f}/min),"
          + f" re-lights within 2 s {relights} ({relights / max(duration, 1) * 60:.2f}/min), lit {100 * held[mask].mean():.0f}% of frames")
    print(f"  planner presses {len(press)} ({len(press) / max(duration, 1) * 60:.2f}/min), re-presses within 2 s {reps}"
          + " — the lamp is the drive's own; its counterfactual under the band still needs the switching-rate model")


def _lead_ages(args):
  for result in engaged_replays(args, details=True):
    ages = result.details["lead_age"][result.active & np.isfinite(result.details["lead_age"])]
    if not len(ages):
      print(f"{result.route}: commit {result.commit}, no engaged lead-present frames")
      continue
    print(f"{result.route}: commit {result.commit}, frames {len(ages)}, lead age median {np.median(ages) * 1e3:.1f} ms, max {np.max(ages) * 1e3:.1f} ms")


def _curve_metrics(args):
  for result in engaged_replays(args, details=True):
    d = result.details
    curve = _curve_mask(d) & np.isfinite(result.logged)
    flips = int(np.sum(d["plan_allow_throttle"][result.mask][1:] != d["plan_allow_throttle"][result.mask][:-1]))
    duration = result.mask.sum() * DT_MDL
    curve_hf = _hf_sd(result.replayed, curve) if curve.any() else float("nan")
    print(f"{result.route}: commit {result.commit}, p95 logged {result.err:.4f}; curve mask |a_y|>=1 m/s^2, frames {curve.sum()}")
    print(f"  curve HF sd current {curve_hf:.4f}, pre-brake frames driven<-1 {int(np.sum(curve & (result.replayed < -1.0)))};",
          f"allowThrottle flips {flips} ({flips / max(duration, 1):.3f}/s)")
    closing = result.mask & d["lead_present"] & (d["v_ego"] > d["v_lead"])
    print(f"  closing-approach RMS about 1s mean current/logged {_rms_about_mean(result.replayed, closing):.4f}/{_rms_about_mean(result.logged, closing):.4f}")


def _window_metrics(args, start, end, label):
  for result in engaged_replays(args, details=True):
    d = result.details
    elapsed = d["t"] - d["t"][0]
    window = (elapsed >= start) & (elapsed <= end) & result.active & np.isfinite(result.logged)
    if not window.any():
      print(f"{result.route}: commit {result.commit}, no {label} frames in {start}-{end} s")
      continue
    err = p95_abs_err(result.replayed, result.logged, window)
    idx = np.flatnonzero(window)
    near = idx[np.argmin(np.abs(d["v_ego"][idx] - 0.30))]
    peak_i = idx[np.argmin(result.replayed[idx])]
    print(f"{result.route}: commit {result.commit}, {label} {start}-{end} s, frames {len(idx)}, p95 logged {err:.4f}")
    print(f"  at v=0.30 nearest {d['v_ego'][near]:.3f} m/s: ask {result.replayed[near]:.3f}, logged {result.logged[near]:.3f}")
    print(f"  window peak ask {result.replayed[peak_i]:.3f}, logged {result.logged[peak_i]:.3f} at v={d['v_ego'][peak_i]:.3f}")
    for i in idx[::round(1 / DT_MDL)]:
      print(f"  t={elapsed[i]:.1f}s v={d['v_ego'][i]:.2f} ask={result.replayed[i]:.3f} logged={result.logged[i]:.3f} gap={d['d_rel'][i]:.1f}")


def _queue_stop(args):
  _window_metrics(args, 126.0, 138.0, "queue stop")


def _crawl_stop(args):
  _window_metrics(args, 440.0, 456.0, "crawl stop")


def _rolling_exits(args):
  for route in expand(args.routes, args.root):
    commit, _ = drive_config(route, args.root)
    driven, logged, active, d = replay(route, extract(route, args.root), args.root, details=True)
    if _skip_no_engaged(route, active):
      continue
    mask = active & np.isfinite(logged)
    engaged = np.flatnonzero(mask)
    releases = engaged[1:][(driven[engaged[1:]] > 0.0) & (driven[engaged[:-1]] <= 0.0)]
    if not len(releases):
      print(f"{route}: commit {commit}, no release events")
      continue
    err = p95_abs_err(driven, logged, mask)
    best = []
    for i in releases:
      j = min(i + 100, len(driven))
      window = np.arange(i + 1, j)
      window = window[mask[window]]
      if not len(window):
        continue
      peak_i = int(window[np.nanargmax(driven[window])])
      peak = float(driven[peak_i])
      rise = float((peak - driven[i]) / max((peak_i - i) / 20.0, 0.05))
      best.append((peak, rise, d["t"][i] - d["t"][0]))
    best.sort(reverse=True)
    print(f"{route}: commit {commit}, p95 logged {err:.4f}, release events {len(best)}")
    for peak, rise, at in best[:3]:
      print(f"  release t={at:.1f}s peak={peak:.3f} rise={rise:.3f} m/s^3")


def _control_build(segs):
  """One row per carControl frame: the tick rate the acceleration controller is written for (`DT_CTRL`).

  Everything else is the newest logged message controlsd had at that tick, so a rate-based controller
  (`MoonpilotLongControl`'s jerk ramps and PID) sees the inputs and the cadence it was tuned at."""
  cp, latest = b"", {}
  rows = []
  # One reader per segment, so each is freed once read: a LogReader over the whole route keeps every segment it has read.
  for msg in (m for seg in segs for m in LogReader(seg, sort_by_time=True)):
    kind = msg.which()
    if kind == "carParams":
      cp = msg.carParams.as_builder().to_bytes()
    elif kind == "carState":
      cs = msg.carState
      latest[kind] = (cs.vEgo, cs.aEgo, cs.standstill, cs.cruiseState.standstill, cs.brakePressed, cs.gasPressed, cs.vCruise)
    elif kind == "longitudinalPlan":
      latest[kind] = (msg.longitudinalPlan.aTarget, msg.longitudinalPlan.shouldStop)
    elif kind == "carControl":
      cc = msg.carControl
      if cp and all(k in latest for k in ("carState", "longitudinalPlan")):
        rows.append((int(msg.logMonoTime), float(cc.longActive), float(cc.actuators.accel), *latest["longitudinalPlan"], *latest["carState"]))
  if not rows:
    raise ValueError("no complete control frames or carParams")
  cols = np.asarray(rows, dtype=float).T
  keys = ("t", "long_active", "accel", "a_target", "should_stop", "v_ego", "a_ego", "standstill", "cruise_standstill",
          "brake_pressed", "gas_pressed", "v_cruise")
  d = dict(zip(keys, cols, strict=True))
  for k in ("long_active", "should_stop", "standstill", "cruise_standstill", "brake_pressed", "gas_pressed"):
    d[k] = d[k].astype(bool)
  d["cp"] = np.frombuffer(cp, dtype=np.uint8)
  return d


def extract_control(route: str, root: str = DEFAULT_ROOT) -> dict[str, np.ndarray]:
  return cached(route, "control", CONTROL_VERSION, root, _control_build)


def control_rate_dt(t_ns: np.ndarray) -> float:
  """The median spacing of control frames, refusing anything that is not the rate the controller is written for.

  A rate-based controller replayed at the wrong tick rate is a different controller: its jerk ramps and its
  integrator advance per call, so a 20 Hz feed is one fifth the accel change per second. Fail loudly instead."""
  if len(t_ns) < 10:
    raise ValueError(f"only {len(t_ns)} control frames: too few to replay a rate-based controller")
  dt = float(np.median(np.diff(t_ns)) * 1e-9)
  if abs(dt - DT_CTRL) > 0.25 * DT_CTRL:
    raise ValueError(f"control frames are {1e3 * dt:.1f} ms apart, not {1e3 * DT_CTRL:.0f} ms: this is not the control rate")
  return dt


def _longcontrol(args):
  """The acceleration controller on the drive's own control ticks: the same `CI.get_pid_accel_limits` call controlsd
  makes (nothing in cereal logs the limits), the logged plan and `carState`, and the logged accel as the reference."""
  for route in expand(args.routes, args.root):
    commit, _ = drive_config(route, args.root)
    c = extract_control(route, args.root)
    dt = control_rate_dt(c["t"])
    d = extract(route, args.root)
    replayed, _, active, plan = replay(route, d, args.root, details=True)
    if not active.any():
      continue
    # The replayed plan, held at the value the planner last published, on the control ticks.
    held = np.clip(np.searchsorted(plan["t"], c["t"] * 1e-9, side="right") - 1, 0, len(replayed) - 1)
    cp = decode_car_params(d["cp"].tobytes())
    ci = interfaces[cp.carFingerprint](cp)
    out_logged, out_replayed = np.zeros(len(c["t"])), np.zeros(len(c["t"]))
    for target, out in ((c["a_target"], out_logged), (replayed[held], out_replayed)):
      loc = MoonpilotLongControl(cp)
      for i in range(len(out)):
        cs = SimpleNamespace(vEgo=float(c["v_ego"][i]), aEgo=float(c["a_ego"][i]), vCruise=float(c["v_cruise"][i]),
                             standstill=bool(c["standstill"][i]), brakePressed=bool(c["brake_pressed"][i]),
                             gasPressed=bool(c["gas_pressed"][i]), cruiseState=SimpleNamespace(standstill=bool(c["cruise_standstill"][i])))
        limits = ci.get_pid_accel_limits(cp, cs.vEgo, cs.vCruise * CV.KPH_TO_MS)
        if not c["long_active"][i]:
          loc.reset()  # controlsd's own line, so the integrator does not carry across a disengagement
        out[i] = loc.update(bool(c["long_active"][i]), cs, float(target[i]), bool(c["should_stop"][i]), limits)
    mask = c["long_active"] & np.isfinite(c["accel"])
    err_logged = p95_abs_err(out_logged, c["accel"], mask)
    err_replayed = p95_abs_err(out_replayed, c["accel"], mask)
    plan_err = p95_abs_err(replayed, plan["logged_a_target"], active)
    print(f"{route}: commit {commit}, control frames {mask.sum()} at {1e3 * dt:.1f} ms;")
    print(f"  controller p95 vs logged accel: on the logged plan {err_logged:.4f} (isolates the controller),"
          + f" on the replayed plan {err_replayed:.4f} m/s^2 (that plus the planner's own {plan_err:.4f})")


BRAKE_GAIN_DEPTHS = ((-0.7, -0.3), (-1.2, -0.7), (-2.0, -1.2), (-10.0, -2.0))  # m/s^2 of target
BRAKE_GAIN_SPEEDS = ((2.0, 8.0), (8.0, 15.0), (15.0, 40.0))  # m/s


def _brake_gain_route(job):
  """One drive's target and lag-aligned aEgo over engaged frames above 2 m/s with no pedal and no stop, and whether it
  ran engine coast, which holds the friction brakes off near the coast: a different plant for a shallow ask."""
  route, root = job
  c = extract_control(route, root)
  dt = control_rate_dt(c["t"])
  ok = c["long_active"] & (c["v_ego"] > 2.0) & ~c["brake_pressed"] & ~c["gas_pressed"] & ~c["should_stop"]
  if np.sum(ok & (c["a_target"] < -0.3)) * dt < 5.0:
    return route, None
  lag = lag_s(c["a_target"], c["a_ego"], ok, dt=dt, max_lag=1.0)
  k, half = max(int(round(lag / dt)), 1), int(round(0.5 / dt))
  change = np.full(len(c["t"]), np.inf)  # the target's change over the surrounding second
  change[half:-half] = np.abs(c["a_target"][2 * half:] - c["a_target"][:-2 * half])
  felt, asked = moving_mean(c["a_ego"], half), moving_mean(c["a_target"], half)
  return route, {"lag": lag, "dt": dt, "t": c["t"][:-k] * 1e-9, "cmd": c["a_target"][:-k], "asked": asked[:-k], "a": c["a_ego"][k:], "felt": felt[k:],
                 "v": c["v_ego"][:-k], "ok": ok[:-k] & ok[k:], "steady": change[:-k] < 0.3, "ec": param_index(drive_config(route, root)[1], ENGINE_COAST.key)}


def _brake_gain(args):
  """How hard the car brakes for what the planner asks: `carState.aEgo` against the published `aTarget`, aligned by the
  whole chain's own lag (controlsd, Toyota's carcontroller PID, the PCM). Steady frames — the target moving less than
  0.3 m/s^2 over the surrounding second — give the gain the chain settles at, by depth and speed; each brake episode
  (target under -0.7 for 1 s) gives its deepest aEgo, up to 0.5 s past its end, against its deepest target, both 0.5 s means.
  Engine-coast drives and drives whose lag sits on the search bound are listed but not pooled."""
  from concurrent.futures import ProcessPoolExecutor
  with ProcessPoolExecutor(4) as pool:
    results = list(pool.map(_brake_gain_route, [(r, args.root) for r in expand(args.routes, args.root)]))
  steady, episodes = [], []
  print("drive: braking s (target < -0.3), lag, steady aEgo / target median, episodes, peak aEgo / peak target median")
  for route, r in results:
    if r is None:
      print(f"  {route}: under 5 s of engaged braking, skipped")
      continue
    braking = r["ok"] & (r["cmd"] < -0.3)
    s = braking & r["steady"]
    tail = int(round(0.5 / r["dt"]))
    mine = []
    for run in runs(r["ok"] & (r["cmd"] < -0.7)):
      if (run.stop - run.start) * r["dt"] >= 1.0:
        i = run.start + int(np.argmin(r["asked"][run]))
        window = np.arange(run.start, min(run.stop + tail, len(r["a"])))
        mine.append((r["asked"][i], r["felt"][window[r["ok"][window]]].min(), r["v"][i]))
    pooled = not r["ec"] and r["lag"] < 0.95
    if pooled:
      steady.append(np.column_stack((r["cmd"][s], r["a"][s], r["v"][s])))
      episodes += mine
    ratio = np.median(r["a"][s] / r["cmd"][s]) if s.any() else np.nan
    peak = np.median([a / c for c, a, _ in mine]) if mine else np.nan
    note = "" if pooled else "  (engine coast on: not pooled)" if r["ec"] else "  (lag on the search bound: not pooled)"
    print(f"  {route}: {braking.sum() * r['dt']:6.1f} s  lag {r['lag']:.3f} s  steady {ratio:.2f} (n {s.sum():5d})  "
          + f"episodes {len(mine):3d}  peak {peak:.2f}{note}")
  st, ep = np.concatenate(steady), np.asarray(episodes)
  print(f"\nsteady braking, aEgo / target median (n): {len(st)} frames of {len(steady)} drives")
  print("  target \\ speed    " + "".join(f"{lo:4.0f}-{hi:<4.0f} m/s     " for lo, hi in BRAKE_GAIN_SPEEDS) + "all")
  for lo, hi in BRAKE_GAIN_DEPTHS:
    cells = []
    for vlo, vhi in (*BRAKE_GAIN_SPEEDS, (0.0, 99.0)):
      m = (st[:, 0] >= lo) & (st[:, 0] < hi) & (st[:, 2] >= vlo) & (st[:, 2] < vhi)
      cells.append(f"{np.median(st[m, 1] / st[m, 0]):5.2f} ({m.sum():6d})" if m.sum() >= 50 else f"{'-':>5} ({m.sum():6d})")
    print(f"  {lo:5.1f}..{hi:5.1f}     " + "   ".join(cells))
  print(f"\nbrake episodes: deepest aEgo against the deepest target, both 0.5 s means, {len(ep)} episodes")
  for lo, hi in BRAKE_GAIN_DEPTHS[1:]:
    m = (ep[:, 0] >= lo) & (ep[:, 0] < hi)
    if m.any():
      ratio, over = ep[m, 1] / ep[m, 0], ep[m, 1] - ep[m, 0]
      print(f"  target {lo:5.1f}..{hi:5.1f} (n {m.sum():3d}): ratio median {np.median(ratio):.2f} p75 {np.percentile(ratio, 75):.2f} "
            + f"p90 {np.percentile(ratio, 90):.2f}; aEgo past the target median {np.median(over):+.2f} p10 {np.percentile(over, 10):+.2f} m/s^2")


def _curve_replay(route, root):
  """One drive replayed through today's planner with each update's live `policy` call recorded: the raw ask and its
  source, the path pre-brake's own term, the in-curve hold, and the deepest binding path sample (`d` ahead at `v_target`)
  — the pattern of `bursts._burst_replay`, restored in `finally`."""
  import moonpilot.longitudinal as longitudinal
  from moonpilot.curve import MOONPILOT_CURVE_MIN_SLACK, MOONPILOT_CURVE_MIN_T
  policy0, update0 = longitudinal.policy, longitudinal.MoonpilotLongitudinalPlanner.update
  calls, frames = [], []

  def policy(v_ego, leads, *a, **k):
    accel, source = policy0(v_ego, leads, *a, **k)
    if not calls:  # the live call; the plan rollout's follow
      curve, x_ego, v_hold = k.get("curve"), k.get("x_ego", 0.0), k.get("v_hold", math.inf)
      d = v_target = math.nan
      if curve is not None:
        ahead = curve.x - x_ego
        binding = (ahead > 0.0) & (curve.v < v_ego)
        if binding.any():
          slack = np.maximum(ahead[binding], max(MOONPILOT_CURVE_MIN_SLACK, v_ego * MOONPILOT_CURVE_MIN_T))
          i = int(np.argmin((curve.v[binding] ** 2 - v_ego**2) / (2.0 * slack)))
          d, v_target = float(ahead[binding][i]), float(curve.v[binding][i])
      calls.append((float(accel), int(source), float(longitudinal.curve_accel(v_ego, x_ego, curve)),
                    float(longitudinal.lat_accel_hold(v_ego, v_hold)), d, v_target))
    return accel, source

  def update(self, sm):
    calls.clear()
    update0(self, sm)
    frames.append(calls[0] if calls else (math.nan,) * 6)

  longitudinal.policy, longitudinal.MoonpilotLongitudinalPlanner.update = policy, update  # ty: ignore[invalid-assignment]
  try:
    result = replay_route(route, root, details=True)
  finally:
    longitudinal.policy, longitudinal.MoonpilotLongitudinalPlanner.update = policy0, update0
  return (None, None) if result is None else (result, np.asarray(frames, dtype=float).reshape(-1, 6))


CURVE_EPISODE_A, CURVE_EPISODE_S = -1.0, 0.3  # m/s^2 of path pre-brake held this long is an episode


def _curve_episodes(active, source, accel, path):
  """Runs where the path pre-brake is the policy's own ask: openpilot has the pedals, the cruise slot won, the raw ask
  equals the path term, and that term is at or under `CURVE_EPISODE_A`, for `CURVE_EPISODE_S` or longer."""
  binding = active & (source == int(LongitudinalPlanSource.cruise)) & (np.abs(accel - path) < 1e-6) & (path <= CURVE_EPISODE_A)
  return [r for r in runs(binding) if (r.stop - r.start) * DT_MDL >= CURVE_EPISODE_S - 1e-9]


def _curve_episode_report(args):
  """`curve-episodes`: every episode where a deep path pre-brake was the policy's whole ask — its onset, the binding
  sample, the requested lateral accel, and the car's response against it (`_brake_gain`'s lag-aligned gain). What the
  request was is command-path evidence; how the car answered it is its own recorded aEgo."""
  for route in expand(args.routes, args.root):
    result, f = _curve_replay(route, args.root)
    if result is None:
      continue
    d = result.details
    accel, source, path, hold, dist, v_target = f.T
    lat = np.abs(d["curvature"]) * np.maximum(d["v_ego"], 0.0) ** 2
    _, gain = _brake_gain_route((route, args.root))
    episodes = _curve_episodes(d["long_active"], source, accel, path)
    print(f"{route}: commit {result.commit}, p95 logged {result.err:.4f}; {len(episodes)} path pre-brake episodes")
    for r in episodes:
      i = r.start + int(np.argmin(path[r]))
      t0, t1 = d["t"][r.start], d["t"][r.stop - 1]
      print(f"  {t0:.2f} s (mono), {t0 - d['t'][0]:.1f} s in: {(r.stop - r.start) * DT_MDL:.2f} s at {d['v_ego'][r.start]:.1f} m/s; "
            + f"onset {path[r.start]:+.2f} with the sample {dist[r.start] / max(d['v_ego'][r.start], 0.1):.1f} s ahead; "
            + f"deepest {path[i]:+.2f} ({v_target[i]:.1f} m/s {dist[i]:.1f} m ahead, hold {hold[i]:.2f}); "
            + f"lat peak {lat[r.start:min(r.start + round(6.0 / DT_MDL), len(lat))].max():.2f} m/s^2")
      inside = np.zeros(0, dtype=bool) if gain is None else gain["ok"] & (gain["t"] >= t0) & (gain["t"] <= t1)
      if not inside.any():
        print(f"    response n/a (no qualifying control frames); asked {path[r].min():+.2f}")
        continue
      after = gain["ok"] & (gain["t"] >= t0) & (gain["t"] <= t1 + 0.5)
      asked = gain["asked"][inside].min()
      felt = gain["felt"][after].min() if after.any() else np.nan
      print(f"    asked {asked:+.2f} felt {felt:+.2f} ({felt / asked:.2f}x, lag {gain['lag']:.2f} s)")


def _approach_windows(mask, times, gaps, minimum_duration):
  windows, start = [], None
  for i in range(len(mask) + 1):
    joined = i < len(mask) and mask[i] and (start is None or 0 < times[i] - times[i - 1] <= 0.15)
    if joined:
      if start is None:
        start = i
    elif start is not None:
      end = i - 1
      duration = times[end] - times[start]
      if duration >= minimum_duration:
        windows.append((float(np.median(gaps[start:end + 1])), float(duration)))
      start = i if i < len(mask) and mask[i] else None
  return windows


def _window_summary(label, windows):
  if not windows:
    print(f"  {label}: 0 windows meeting duration threshold")
    return
  gaps = np.asarray([w[0] for w in windows])
  durations = np.asarray([w[1] for w in windows])
  print(f"  {label}: {len(windows)} unpaired lead-slot windows; median gap {np.median(gaps):.2f} m "
        + f"(range {np.min(gaps):.2f}-{np.max(gaps):.2f}); duration median {np.median(durations):.1f} s "
        + f"(range {np.min(durations):.1f}-{np.max(durations):.1f} s)")


def _approach_scenarios():

  scenarios = (
    ("steady lead", 12.0, 43.2, 80.0, 3.0, lambda t: 0.0),
    ("stopped lead", 12.0, 43.2, 80.0, 0.0, lambda t: 0.0),
    ("lead brakes after 4s", 12.0, 43.2, 80.0, 3.0, lambda t: -1.5 if t >= 4.0 else 0.0),
    ("ordinary 16->11.7m/s", 16.0, 58.0, 119.0, 11.7, lambda t: 0.0),
  )

  def report(label, result):
    cmd, times, gaps = np.asarray(result["cmd"]), np.arange(len(result["cmd"])) * 0.05, np.asarray(result["gap"])
    for threshold in (-0.05, -0.25):
      crossed = np.flatnonzero(cmd < threshold)
      print(f"  first cmd < {threshold:.2f}: " +
            (f"{times[crossed[0]]:.2f}s, gap {gaps[crossed[0]]:.2f}m" if len(crossed) else "not reached"))
    print(f"  {label}: peak {result['peak']:.3f} m/s^2, end gap {result['end_gap']:.2f} m, "
          + f"minimum gap {result['min_gap']:.2f} m, contact={result['contact']}")

  print("Current full planner, existing _fly point-mass harness (no actuator delay):")
  for label, v0, setpoint, gap, v_lead, accel in scenarios:
    report(label, fly(v0, setpoint, gap, v_lead, accel, 55.0))


def _lead_approach(args):
  if not args.smoke_only:
    pooled = {"moving": [], "stationary": []}
    for result in engaged_replays(args, details=True):
      d = result.details
      mask = result.mask
      p95 = p95_abs_err(result.replayed, result.logged, mask)
      print(f"{result.route}: commit {result.commit}, config {drive_config(result.route, args.root)[1]}")
      print(f"  replay-vs-logged p95 |aTarget error| {p95:.4f} m/s^2 on {mask.sum()} engaged frames "
            + "(current-code mismatch is expected on pre-change logs)")
      times, gaps = d["t"], d["d_rel"]
      manual = d["manual_authority"] & d["radar_present"] & d["lead_present"]
      manual_seconds = float(np.sum(np.minimum(np.diff(times, prepend=times[0]), 0.1) * manual))
      moving = manual & (d["v_lead"] >= 1.0) & (d["v_lead"] < 5.0) & (np.abs(d["v_ego"] - d["v_lead"]) < 0.5) & (gaps > 2.0) & (gaps < 30.0)
      stationary = manual & d["brake_pressed"] & (d["v_ego"] < 0.05) & (np.abs(d["v_lead"]) < 0.2) & (gaps > 2.0) & (gaps < 20.0)
      windows = {"moving": _approach_windows(moving, times, gaps, 1.0), "stationary": _approach_windows(stationary, times, gaps, 2.0)}
      _window_summary("moving lead (1<=vLead<5, speed match <0.5 m/s)", windows["moving"])
      _window_summary("braked stationary lead", windows["stationary"])
      for kind, found in windows.items():
        pooled[kind] += found
      print(f"  manual-authority lead data: {manual_seconds / 60:.1f} minutes")
    print("All routes:")
    _window_summary("moving lead (1<=vLead<5, speed match <0.5 m/s)", pooled["moving"])
    _window_summary("braked stationary lead", pooled["stationary"])
    print("  Descriptive unpaired lead-slot windows only; radar track IDs may swap. Not a fixed driver target or safety proof.")
  _approach_scenarios()


def _register_lead_approach(sub):
  parser = sub.add_parser("lead-approach", help="manual lead windows and full-planner approach diagnostic")
  add_routes_arg(parser, ["lead-approach"])
  parser.add_argument("--smoke-only", action="store_true", help="skip route replay and run only planner scenarios")
  parser.set_defaults(fn=_lead_approach)


def _manual_frames(route, root=DEFAULT_ROOT):
  """The driver's own longitudinal and the radar lead, one row per planner tick of the route's extract, with the lead's
  accel from the planner's own `LeadAccelEstimator` run over the same rows."""
  from moonpilot.lead import LeadAccelEstimator

  def build(_segs):
    data = extract(route, root)
    estimator, rows = LeadAccelEstimator(), []
    for mono, messages, _, _ in ExtractReader(data).rows():
      cs, cc, lead = messages["carState"].carState, messages["carControl"].carControl, messages["radarState"].radarState.leadOne
      a_lead, _ = estimator.update(lead)
      manual = manual_authority(cc.longActive, cs.cruiseState.enabled, cs.gearShifter == car.CarState.GearShifter.drive)
      rows.append((mono * 1e-9, manual, cs.vEgo, cs.aEgo, cs.gasPressed, cs.brakePressed, lead.present and lead.radar, lead.dRel, lead.vLead,
                   a_lead, estimator.a_slow))
    keys = ("t", "manual", "v", "a", "gas", "brake", "lead", "gap", "v_lead", "a_lead", "a_slow")
    return {k: np.asarray(col, dtype=float) for k, col in zip(keys, zip(*rows, strict=True), strict=True)}

  return cached(route, "manual", MANUAL_VERSION, root, build)


def _pooled_manual(routes, root):
  """Every route's manual frames end to end, with `route` numbering them so episodes never span two drives."""
  frames = [_manual_frames(r, root) for r in routes]
  d = {k: np.concatenate([f[k] for f in frames]) for k in frames[0] if k != "segments"}
  d["route"] = np.concatenate([np.full(len(f["t"]), i) for i, f in enumerate(frames)])
  return d


def _bin_rows(d, mask, need, bins):
  for lo, hi in pairwise(bins):
    m = mask & (need >= lo) & (need < hi)
    if m.any():
      print(f"    [{lo:5.2f}, {hi:5.2f})  {m.sum():6d}  gas {d['gas'][m].mean() * 100:3.0f}%  brake {d['brake'][m].mean() * 100:3.0f}%  "
            + f"median aEgo {np.median(d['a'][m]):6.2f} (p25 {np.percentile(d['a'][m], 25):6.2f}, p75 {np.percentile(d['a'][m], 75):6.2f})")


HOLD_FLY_DEAD_S, HOLD_FLY_TAU_S = 0.2, 0.25  # the plant: dead time, then a first-order lag on the command


class _LaggedPlant:
  """Acceleration following the command after `dead` s of dead time, then a first-order lag of `tau` s (by default
  `HOLD_FLY_DEAD_S` and `HOLD_FLY_TAU_S`), exactly discretized at the tick: the command fed on frame i first moves `a` on
  frame i + dead/dt. `gain` is a scalar or `(cmd, v) -> factor`, applied to the delayed command."""

  def __init__(self, dead=HOLD_FLY_DEAD_S, tau=HOLD_FLY_TAU_S, dt=DT_MDL, gain=None):
    self.queue = deque([0.0] * round(dead / dt))
    self.alpha = 1.0 - math.exp(-dt / tau)
    self.a = 0.0
    self.gain = gain

  def step(self, cmd, v=0.0):
    delayed = self.queue.popleft()  # the oldest leaves before this frame's command joins
    self.queue.append(cmd)
    factor = float(self.gain(delayed, v)) if callable(self.gain) else (1.0 if self.gain is None else float(self.gain))
    self.a += (delayed * factor - self.a) * self.alpha
    return self.a



def _fly_lagged(v0, v_set_kph, gap0, v_lead0, a_lead_fn, T, seed=None, engine_coast=True, gain=None, visible_fn=None):
  """The RAV4 planner against a scripted lead through a lagged point-mass plant; with a seed, white radar
  noise on `dRel` (0.3 m + 0.4 %) and `vLead` (0.05 m/s). `gain` scales the delayed command, and `visible_fn(t)`
  drops the lead when it returns False."""
  rng = np.random.default_rng(seed) if seed is not None else None
  planner, plant, v, gap, v_lead = make_planner(engine_coast, car=ToyotaCar.TOYOTA_RAV4_TSS2), _LaggedPlant(gain=gain), v0, gap0, v_lead0
  out = {k: [] for k in ("v", "gap", "v_lead", "cmd")}
  for i in range(round(T / DT_MDL)):
    d_seen, v_seen = gap, v_lead
    if rng is not None:
      d_seen, v_seen = gap + rng.normal(0.0, 0.3 + 0.004 * gap), v_lead + rng.normal(0.0, 0.05)
    present = visible_fn(i * DT_MDL) if visible_fn is not None else True
    planner.update(inputs(v_ego=max(v, 0.0), v_cruise_kph=v_set_kph, a_ego=plant.a,
                           lead=lead(max(d_seen, 0.0), max(v_seen, 0.0), present=present), personality=1))
    for k, x in zip(out, (v, gap, v_lead, float(planner.output_a_target)), strict=True):
      out[k].append(x)
    a = plant.step(float(planner.output_a_target), v)
    v_next = max(0.0, v_lead + float(a_lead_fn(i * DT_MDL, v_lead)) * DT_MDL)
    v_prev, v = v, max(0.0, v + a * DT_MDL)
    gap += (0.5 * (v_lead + v_next) - 0.5 * (v_prev + v)) * DT_MDL
    v_lead = v_next
  return {k: np.asarray(x) for k, x in out.items()}


def _rest_gaps(route, v, lead, v_lead, gap, settle_s=1.0):
  """The gap behind a stopped radar lead, once per ego stop: the ego arms above 2 m/s and the stop fires on its first
  standstill frame (below 0.1 m/s) in the same route; the lead is read on that frame or up to `settle_s` into the
  standstill (a radar dropout at the stop frame). Only motion above 2 m/s re-arms, so radar reacquisition or `vLead`
  jitter during one standstill, and a creep and re-stop, are the same stop."""
  settle = round(settle_s / DT_MDL)
  gaps, armed = [], False
  for i in range(len(v)):
    if i and route[i] != route[i - 1]:
      armed = False
    if v[i] > 2.0:
      armed = True
    elif armed and v[i] < 0.1:
      armed = False
      for j in range(i, min(i + settle, len(v))):
        if route[j] != route[i] or v[j] >= 0.1:
          break
        if lead[j] and v_lead[j] < 0.2 and gap[j] < 20.0:
          gaps.append(float(gap[j]))
          break
  return np.asarray(gaps)


def _manual_decel(args):
  """The lead law's approach requirement against the driver's own longitudinal: `stopping_decel` (the lead's braking held
  for up to its sustain, positive lead accel ignored) to the arrival target, max(moving rest, t_follow * v_lead), on
  manual frames behind a radar lead; then where the driver actually ends up — rest gaps and settled headways."""
  from moonpilot.longitudinal import MOONPILOT_STOP_REST, lead_accel_estimate, stopping_decel
  t_follow = args.t_follow
  routes = expand(args.routes, args.root)
  d = _pooled_manual(routes, args.root)
  v, v_lead, gap = d["v"], d["v_lead"], d["gap"]
  target = lead_band(v_lead, t_follow)[0]
  lead = (d["manual"] > 0) & (d["lead"] > 0)
  a_lead = np.array([lead_accel_estimate(x) for x in d["a_lead"]])
  need = np.array([stopping_decel(*x) if m else 0.0 for m, x in zip(lead, zip(v, v_lead, a_lead, np.maximum(gap - target, 0.1), strict=True), strict=True)])
  approach = lead & (v > 2.0) & (gap - target > 1.0) & (need < 0.0)
  # A lead that leaves within 5 s (radar lead gone, or its gap jumping 5 m in a frame: another object) is one the
  # driver may already be passing or watching turn off; the ratios below are on the leads that stay.
  leaves = np.zeros(len(v), dtype=bool)
  for i in np.flatnonzero(approach):
    ahead = slice(i, min(i + round(5.0 / DT_MDL), len(v)))
    same = d["route"][ahead] == d["route"][i]
    leaves[i] = not (d["lead"][ahead][same] > 0).all() or bool((np.abs(np.diff(gap[ahead][same])) > 5.0).any())
  to_target = (gap - target) / np.maximum(v - v_lead, 0.05)
  print(f"{approach.sum() * DT_MDL / 60:.1f} min of manual approach frames on {len(set(d['route'][approach]))} of {len(routes)} routes; "
        + "the requirement, binned, against what the driver did:")
  for lo, hi in ((2.0, 8.0), (8.0, 15.0), (15.0, 45.0)):
    band = approach & (v >= lo) & (v < hi)
    deep = band & (need <= -0.2)
    stays = deep & ~leaves
    ratio = d["a"][stays] / need[stays]
    print(f"  {lo:.0f}-{hi:.0f} m/s: {band.sum() * DT_MDL / 60:.1f} min. Asking -0.2 or deeper, the lead leaves within 5 s on "
          + f"{leaves[deep].mean() * 100:.0f}% of frames; where it stays the driver's aEgo / requirement is "
          + (f"median {np.median(ratio):.2f} (p25 {np.percentile(ratio, 25):.2f}, p75 {np.percentile(ratio, 75):.2f})" if ratio.size else "n/a"))
    by_time = [(a, b, stays & (to_target >= a) & (to_target < b)) for a, b in ((0, 3), (3, 6), (6, 10), (10, np.inf))]
    print("    by time to the target at the current closing: " + ", ".join(
      f"{a}-{b} s {np.median(d['a'][m] / need[m]):.2f} (n {m.sum()})" for a, b, m in by_time if m.sum() >= 50))
    _bin_rows(d, band, need, (-10.0, -1.5, -1.0, -0.5, -0.33, -0.2, -0.1, 0.0))

  rests = _rest_gaps(d["route"], v, lead, v_lead, gap)
  if rests.size:
    print(f"\nRest gap behind a stopped lead ({rests.size} stops from above 2 m/s): median {np.median(rests):.2f} m, p10 {np.percentile(rests, 10):.2f}, "
          + f"p90 {np.percentile(rests, 90):.2f}; the law's rest point is {MOONPILOT_STOP_REST} m")
  follow = lead & (v > 8.0) & (np.abs(v - v_lead) < 0.3) & (np.abs(a_lead) < 0.3)
  headway = gap[follow] / v[follow]
  if headway.size:
    print(f"Settled following above 8 m/s ({follow.sum() * DT_MDL / 60:.1f} min, speeds within 0.3 m/s, lead steady): headway median "
          + f"{np.median(headway):.2f} s, p10 {np.percentile(headway, 10):.2f}, p90 {np.percentile(headway, 90):.2f}; the law's is {t_follow} s")



def _lead_ask(t_follow):
  """(v, gap, v_lead, a_lead, a_slow) -> the lead law's ask as `policy` gives it for the engine-coast RAV4 with cruise at the
  ego's speed, before the brake band."""
  import moonpilot.longitudinal as longitudinal
  from opendbc.car.toyota.interface import CarInterface
  from opendbc.car.toyota.values import CAR, ToyotaFlags
  CP = CarInterface.get_non_essential_params(CAR.TOYOTA_RAV4_TSS2)
  CP.openpilotLongitudinalControl = True
  CP.flags |= ToyotaFlags.MOONPILOT_ENGINE_COAST.value
  src = longitudinal.LongitudinalPlanSource.lead0

  def ask(v, gap, v_lead, a_lead, a_slow):
    lead = longitudinal.LeadState(src, gap, v_lead, a_lead, longitudinal.brake_sustain(a_lead), a_slow)
    return longitudinal.policy(v, [lead], v, t_follow, False, None, 0.0, CP, -0.3, True)[0]
  return ask


def _approach_runs(t, route, ok, gap, target, lead_in=10.0, min_s=3.0):
  """Runs of `ok` frames (one route, the gap moving under 5 m a frame) lasting `min_s`, starting `lead_in` m past the target."""
  runs, start = [], None
  for i in range(len(ok) + 1):
    if i < len(ok) and ok[i] and start is not None and route[i] == route[i - 1] and abs(gap[i] - gap[i - 1]) < 5.0:
      continue
    if start is not None and t[i - 1] - t[start] >= min_s and gap[start] - target[start] >= lead_in:
      runs.append((start, i))
    start = i if i < len(ok) and ok[i] else None
  return runs


def _onset(event, s, e, hold=1):
  """First index in [s, e) where boolean `event` has held `hold` frames; -1 if it already holds at s (it began before the
  window, onset unknown: left-censored); None if it never does."""
  held = np.convolve(event[s:e], np.ones(hold), mode="valid") >= hold
  if not held.any():
    return None
  k = int(np.argmax(held))
  return -1 if k == 0 else s + k


def _paired(t, runs, ref, cand, shift):
  """`cand`'s onset (+ `shift` s) against `ref`'s, on runs where both are observed."""
  first, after, censored = [], [], 0
  for s, e in runs:
    a, b = ref(s, e), cand(s, e)
    if a == -1 or b == -1:
      censored += 1
    elif a is not None and b is not None:
      dt = t[a] - (t[b] + shift)
      (first if dt > 0.0 else after).append(abs(dt))
  n = len(first) + len(after)

  def med(x):
    return f"{np.median(x):4.1f} s" if x else "   - "
  return f"first {len(first):3d}/{n:<3d} by {med(first)}, after {len(after):3d} by {med(after)}, censored {censored}"


def _onset_report(label, runs, t, v, gap, closing, rows):
  """`rows`: (name, reference onset, candidate onset, shift s), each onset `(s, e) -> index | -1 | None`."""
  print(f"\n{label}: {len(runs)} approaches")
  for lo, hi in ((5.0, 12.0), (12.0, 20.0), (20.0, 45.0)):
    band = [(s, e) for s, e in runs if lo <= v[s] < hi]
    if band:
      print(f"  {lo:.0f}-{hi:.0f} m/s at the start: {len(band)}, gap {np.median([gap[s] for s, _ in band]):.0f} m, "
            + f"closing {np.median([closing[s] for s, _ in band]):.1f} m/s (medians)")
      for name, ref, cand, shift in rows:
        print(f"    {name:40s} {_paired(t, band, ref, cand, shift)}")


def _approach_onsets(args):
  """Where approaches to a slower radar lead start slowing — descriptive. Manual drives: the lead law is asked at
  the states the driver drove (cruise at the ego's speed, so it holds where the driver may still be accelerating) and
  its ask onset compared with the driver's decisions (gas release, brake press) and, shifted by `--lag`, with the
  driver's physical slowing. A closed-loop law would leave the driver's states once its command differs, so 'first' and
  'after' do not predict closed-loop onset. Windows that open already slowing are left-censored, not counted. Engaged
  drives (`--engaged`): the logged command against today's planner replayed on them."""
  t_follow = args.t_follow
  d = _pooled_manual(expand(args.routes, args.root), args.root)
  t, v, gap, v_lead = d["t"], d["v"], d["gap"], d["v_lead"]
  target, closing = lead_band(v_lead, t_follow)[0], v - v_lead
  ok = (d["manual"] > 0) & (d["lead"] > 0) & (v > 5.0) & (closing > 1.0) & (gap > target)
  runs = _approach_runs(t, d["route"], ok, gap, target)
  idx = np.unique(np.concatenate([np.arange(s, e) for s, e in runs])) if runs else np.array([], dtype=int)
  gas, brake, a = d["gas"] > 0, d["brake"] > 0, d["a"]
  hold = round(0.5 / DT_MDL)
  ask_now = _lead_ask(t_follow)
  ask = np.zeros(len(v))
  ask[idx] = [ask_now(v[i], gap[i], v_lead[i], d["a_lead"][i], d["a_slow"][i]) for i in idx]
  rows = [
    ("ask -0.05 vs gas release", lambda s, e: _onset(~gas, s, e), lambda s, e: _onset(ask <= -0.05, s, e), 0.0),
    ("ask -0.5 vs brake press", lambda s, e: _onset(brake, s, e), lambda s, e: _onset(ask <= -0.5, s, e), 0.0),
    ("ask -0.05 + lag vs aEgo -0.05", lambda s, e: _onset(a <= -0.05, s, e, hold), lambda s, e: _onset(ask <= -0.05, s, e), args.lag),
  ]
  _onset_report("Manual approaches: law asks on the driver's states; 'first' = the law's onset precedes the driver's", runs, t, v, gap, closing, rows)

  for result in engaged_replays(args, details=True, routes=args.engaged):
    e = result.details
    target_e, closing_e = lead_band(e["v_lead"], t_follow)[0], e["v_ego"] - e["v_lead"]
    ok_e = result.active & e["lead_present"] & e["radar_present"] & (e["v_ego"] > 5.0) & (closing_e > 1.0) & (e["d_rel"] > target_e)
    runs_e = _approach_runs(e["t"], np.zeros(len(ok_e)), ok_e, e["d_rel"], target_e)
    logged = result.logged
    logged_mask = result.active & np.isfinite(logged)
    p95 = p95_abs_err(result.replayed, logged, logged_mask)
    logged = np.nan_to_num(logged)
    rows_e = [(f"now vs logged at {thr}", lambda s, e, x=logged <= thr: _onset(x, s, e), lambda s, e, x=result.replayed <= thr: _onset(x, s, e), 0.0)
              for thr in (-0.05, -0.3)]
    _onset_report(f"Engaged {result.route} (ran {result.commit[:9]}; replay vs logged p95 {p95:.3f})",
                  runs_e, e["t"], e["v_ego"], e["d_rel"], closing_e, rows_e)


def _plant_inputs(v, a, track, v_cruise):
  """Upstream's maneuver messages (`maneuver.py`): radard's own lead in path, and a model that expects the accel radard reads
  to hold — upstream's own flights hand the model the lead's future."""
  from openpilot.cereal import log
  from openpilot.selfdrive.controls.lib.longcontrol import LongCtrlState
  from openpilot.selfdrive.modeld.constants import ModelConstants
  radar, control, ss, cs, model = (messaging.new_message(s) for s in ("radarState", "controlsState", "selfdriveState", "carState", "modelV2"))
  radar.radarState.leadOne = radar.radarState.leadTwo = log.RadarState.LeadData.new_message(**track.get_RadarState(1.0))
  model.modelV2.position = log.XYZTData.new_message(x=[float(x) for x in (v + 0.5) * np.array(ModelConstants.T_IDXS)], t=ModelConstants.T_IDXS)
  for model_lead in model.modelV2.init("leadsV3", len(ModelConstants.LEAD_T_OFFSETS)):
    model_lead.prob, model_lead.a = 1.0, [track.aLeadK] * len(ModelConstants.LEAD_T_IDXS)
  model.modelV2.action.desiredAcceleration = float(a + 0.5)
  model.modelV2.velocity = log.XYZTData.new_message(x=[float(v)] + [float(v + 0.5)] * (len(ModelConstants.T_IDXS) - 1))
  model.modelV2.acceleration = log.XYZTData.new_message(x=[0.0] * len(ModelConstants.T_IDXS))
  control.controlsState.longControlState = LongCtrlState.pid
  ss.selfdriveState.personality = log.LongitudinalPersonality.standard
  cs.carState.vEgo, cs.carState.aEgo, cs.carState.vCruise = float(v), float(a), float(v_cruise * CV.MS_TO_KPH)
  return {"radarState": radar.radarState, "carState": cs.carState, "controlsState": control.controlsState,
          "selfdriveState": ss.selfdriveState, "modelV2": model.modelV2, "vehicleParameters": log.VehicleParameters()}


def _hard_brake_run(kind, v0, a_brake, lag, onset=5.0, T=30.0, gain=None):
  """A 1.45 s follow at v0 whose lead brakes to rest at `onset`: (min gap, peak, s to an ask <= -3.0, s to FCW)."""
  from openpilot.selfdrive.controls.lib.longitudinal_planner import ACCEL_MIN, LongitudinalPlanner
  from openpilot.selfdrive.controls.radard import KalmanParams, Track
  from opendbc.car.toyota.interface import CarInterface
  from opendbc.car.toyota.values import CAR
  if kind == "upstream":
    CP = CarInterface.get_non_essential_params(CAR.TOYOTA_RAV4_TSS2)
    CP.openpilotLongitudinalControl = True
    planner = LongitudinalPlanner(CP, init_v=v0)
    update = planner.update
  elif kind == "ideal":
    planner, update = None, None
  else:
    planner = make_planner(kind == "fork+engine", car=ToyotaCar.TOYOTA_RAV4_TSS2)
    planner = plant_planner(params=planner.params)(planner.CP)
    update = planner.update
  plant = _LaggedPlant(gain=gain) if lag else None
  v, v_lead, gap, a = v0, v0, 1.45 * v0, 0.0
  track = Track(0, v0, KalmanParams(DT_MDL))  # the lead's accel lags on the car, so it does here
  gaps, cmds, fcw = [], [], []
  for i in range(round(T / DT_MDL)):
    t = i * DT_MDL
    if planner is None or update is None:
      cmd, warned = (ACCEL_MIN if t >= onset else 0.0), False
    else:
      track.update(gap, 0.0, v_lead - v, v_lead)
      update(_plant_inputs(v, a, track, v0 + 1.0))
      cmd, warned = float(planner.output_a_target), bool(planner.fcw)
    cmds.append(cmd)
    fcw.append(warned)
    a = plant.step(cmd, v) if plant else cmd
    v_next = max(0.0, v_lead + (a_brake * DT_MDL if t >= onset else 0.0))
    v_ego_next = max(0.0, v + a * DT_MDL)
    gap += (0.5 * (v_lead + v_next) - 0.5 * (v + v_ego_next)) * DT_MDL  # both cars on the trapezoid
    v, v_lead = v_ego_next, v_next
    gaps.append(gap)
  deep, warn = np.flatnonzero(np.asarray(cmds) <= -3.0), np.flatnonzero(fcw)
  return min(gaps), min(cmds), (deep[0] * DT_MDL - onset) if deep.size else math.nan, (warn[0] * DT_MDL - onset) if warn.size else math.nan


def _hard_brake(args):
  """A lead braking hard to rest from a 1.45 s follow: upstream's planner, the fork's (default, engine coast) and an ideal
  response (ACCEL_MIN from the lead's first braking frame), on upstream's plant inputs, through no plant and the lagged
  one. Contact is a min gap under 0.4 m, upstream's maneuver bar."""
  kinds = ("upstream", "fork", "fork+engine", "ideal")
  print("min gap m / peak / s to ask <= -3.0 / s to FCW, per planner")
  print(f"{'plant':5s} {'v0':>4s} {'lead a':>6s}  " + "  ".join(f"{k:>30s}" for k in kinds))
  for lag in (False, True):
    for v0 in (20.0, 25.0, 30.0):
      for a_brake in (-3.5, -5.0):
        cells = (_hard_brake_run(k, v0, a_brake, lag) for k in kinds)
        print(f"{'lag' if lag else 'none':5s} {v0:4.0f} {a_brake:6.1f}  "
              + "  ".join(f"{g:7.2f} {pk:5.2f} {d:5.2f} {w:5.2f}{' X' if g < 0.4 else '  '}" for g, pk, d, w in cells))


SUSTAIN_RULES = {  # sustain(v_lead, a_lead, braking_s, shipped): braking_s is how long the planner's lead accel has read <= -1.0
  "2.0 s": lambda v, a, b, s: 2.0,
  "3.0 s": lambda v, a, b, s: 3.0,
  "to rest": lambda v, a, b, s: math.inf,
  "|a| s": lambda v, a, b, s: s,  # shipped: brake_sustain of the measured accel (None: of the one given)
  "2 s+braking": lambda v, a, b, s: 2.0 + b,
  "2 s+2x braking": lambda v, a, b, s: 2.0 + 2.0 * b,
}


@contextmanager
def _sustain_rule(rule):
  """Every comfort-horizon `stopping_decel` call takes `rule`'s sustain (FCW's `inf` passes through). The braking time is
  counted per planner update from the deepest lead accel the previous update's calls saw, so it reads only what the
  planner itself observed."""
  from unittest import mock
  import moonpilot.longitudinal as longitudinal
  original, update = longitudinal.stopping_decel, MoonpilotLongitudinalPlanner.update
  state = {"deepest": 0.0, "braking": 0.0}

  def decel(v_ego, v_lead, a_lead, slack, sustain=None):
    if sustain is not None and math.isinf(sustain):
      return original(v_ego, v_lead, a_lead, slack, sustain)
    state["deepest"] = min(state["deepest"], float(a_lead))
    return original(v_ego, v_lead, a_lead, slack, rule(v_lead, float(a_lead), state["braking"], sustain))

  def tick(self, sm):
    state["braking"] = state["braking"] + DT_MDL if state["deepest"] <= -1.0 else 0.0
    state["deepest"] = 0.0
    return update(self, sm)

  with mock.patch.object(longitudinal, "stopping_decel", decel), mock.patch.object(MoonpilotLongitudinalPlanner, "update", tick):
    yield


def _sustain_flights(names):
  print("hard brake to rest from a 1.45 s follow (fork, RAV4): min gap m, contact < 0.4")
  print(f"{'plant':5s} {'v0':>4s} {'lead a':>6s}  " + "  ".join(f"{n:>14s}" for n in names))
  for lag in (False, True):
    for v0 in (20.0, 25.0, 30.0):
      for a_brake in (-3.5, -5.0):
        gaps = []
        for n in names:
          with _sustain_rule(SUSTAIN_RULES[n]):
            gaps.append(_hard_brake_run("fork", v0, a_brake, lag)[0])
        print(f"{'lag' if lag else 'none':5s} {v0:4.0f} {a_brake:6.1f}  " + "  ".join(f"{g:12.2f}{' X' if g < 0.4 else '  '}" for g in gaps))
  taps = (  # (label, v0, gap0, lead brake, tap length s)
    ("30 m/s, 60 m, -5 x 0.5 s", 30.0, 60.0, -5.0, 0.5),
    ("25 m/s follow, -3.5 x 1 s", 25.0, 36.25, -3.5, 1.0),
    ("20 m/s follow, -2 x 1.5 s", 20.0, 29.0, -2.0, 1.5),
    ("15 m/s follow, -3 x 1 s", 15.0, 21.75, -3.0, 1.0),
  )
  print("\nlead taps then holds speed: peak command m/s^2 (end gap m); the brake band presses below -0.40")
  print(f"{'scenario':28s}  " + "  ".join(f"{n:>14s}" for n in names))
  for label, v0, gap0, brake, length in taps:
    cells = []
    for n in names:
      with _sustain_rule(SUSTAIN_RULES[n]):
        s = fly(v0, v0 * CV.MS_TO_KPH + 10.0, gap0, v0, lambda t, b=brake, n_=length: b if 1.0 < t < 1.0 + n_ else 0.0, 20.0)
      cells.append(f"{s['peak']:6.2f} ({s['end_gap']:5.1f})")
    print(f"{label:28s}  " + "  ".join(f"{c:>14s}" for c in cells))


def _sustain_drives(args, names):
  print("engaged drives replayed: replay vs logged p95 (current code), then frames deeper than 2.0 s by > 0.05 m/s^2, deepest delta")
  for route in expand(args.routes, args.root):
    data = extract(route, args.root)
    shipped, logged, active, _ = replay(route, data, args.root)
    if _skip_no_engaged(route, active):
      continue
    m = active & np.isfinite(logged)
    with _sustain_rule(SUSTAIN_RULES["2.0 s"]):
      base = replay(route, data, args.root)[0]
    cells = []
    for n in names[1:]:
      with _sustain_rule(SUSTAIN_RULES[n]):
        cmd = replay(route, data, args.root)[0]
      delta = (cmd - base)[active]
      cells.append(f"{n} {int((delta < -0.05).sum()):4d} {delta.min():6.2f}")
    err = p95_abs_err(shipped, logged, m)
    print(f"{route} ({int(active.sum())} engaged, p95 {err:.4f}): " + "  ".join(cells), flush=True)


def _sustain(args):
  """How long `stopping_decel` assumes a braking lead keeps braking: the fixed 2.0 s against longer and scaled horizons,
  on the hard brakes it must survive, the taps it must not over-answer, and the engaged drives' own commands."""
  names = ("2.0 s", *(n for n in args.rules if n != "2.0 s"))
  if args.part != "drives":
    _sustain_flights(names)
  if args.part != "flights":
    _sustain_drives(args, names)


PEAK_DECEL_A, PEAK_LEAD_IN_S, PEAK_TAIL_S = -0.3, 4.0, 4.0  # a decel: aEgo over 0.5 s below this; flown this much either side


def _advance(s, v, v_new):
  """One tick of travel on the trapezoid: the logged lead path and the flown ego both step with this, so flying the
  logged speeds recovers the logged `dRel` exactly."""
  return s + 0.5 * (v + v_new) * DT_MDL


def _calibration(route, root):
  """The learned horizons a drive's initData recorded — longitudinal lag and radar latency — as planner params."""
  params = replay_params(route, root)
  keys = (MOONPILOT_LAG_KEY, MOONPILOT_LAG_BLOCKS_KEY, MOONPILOT_LAG_HISTORY_KEY,
          MOONPILOT_RADAR_LATENCY_KEY, MOONPILOT_RADAR_LATENCY_SAMPLES_KEY, MOONPILOT_RADAR_LATENCY_EVIDENCE_KEY)
  return {key: params.get(key) for key in keys if params.values.get(key)}




def _fly_logged_lead(job, plant=(HOLD_FLY_DEAD_S, HOLD_FLY_TAU_S), engine_coast=True, gain=None):
  """The RAV4 planner (engine coast on unless `engine_coast` is False), seeded with `calibration`, on the lagged plant
  (`plant`: dead time, first-order lag) from a logged start behind the logged lead's own path. The set speed is the
  start's unless a sixth element gives one, so by default only the lead terms brake; a seventh is the drive's model ask,
  frame by frame. `gain` scales the delayed command (a scalar or `(cmd, v) -> factor)."""
  v_log, gap_log, v_lead, a0, calibration, *extra = job
  v_cruise_kph = extra[0] if extra else v_log[0] * CV.MS_TO_KPH
  model = extra[1] if len(extra) > 1 else np.zeros(len(v_log))
  s_ego = [0.0]
  for v0, v1 in pairwise(v_log):
    s_ego.append(_advance(s_ego[-1], v0, v1))
  s_lead = np.asarray(s_ego) + gap_log
  planner, plant = make_planner(engine_coast, calibration, car=ToyotaCar.TOYOTA_RAV4_TSS2), _LaggedPlant(*plant, gain=gain)
  plant.a, plant.queue = a0, deque([a0] * len(plant.queue))
  v, s, out = v_log[0], 0.0, {"v": [], "a": [], "gap": [], "pressing": [], "cmd": []}
  for i in range(len(v_log)):
    planner.update(inputs(v_ego=v, v_cruise_kph=v_cruise_kph, a_ego=plant.a, lead=lead(max(s_lead[i] - s, 0.0), max(v_lead[i], 0.0)),
                           standstill=v < 0.05, personality=1, model_accel=float(model[i])))
    for k, x in zip(out, (v, plant.a, s_lead[i] - s, planner.brake_band.pressing, float(planner.output_a_target)), strict=True):
      out[k].append(x)
    v_new = max(0.0, v + plant.step(float(planner.output_a_target), v) * DT_MDL)
    s, v = _advance(s, v, v_new), v_new
  return {k: np.asarray(x) for k, x in out.items()}


def _centered_slope(v, half):
  """The least-squares slope of `v` over `half` samples either side, NaN where the window does not fit."""
  n = 2 * half + 1
  out = np.full(len(v), np.nan)
  if len(v) >= n:
    out[half:-half] = np.convolve(v, ((np.arange(n) - half) * (12.0 / (DT_MDL * n * (n * n - 1))))[::-1], mode="valid")
  return out


def _decel_jobs(d, a_s):
  """Every manual decel a radar lead caused (aEgo over 0.5 s, `a_s`, past PEAK_DECEL_A for 2 s, shedding 2 m/s from 4 m/s,
  one radar track throughout), as flight jobs from PEAK_LEAD_IN_S before to PEAK_TAIL_S after, and the driver's (onset
  speed, peak decel above 2 m/s, minimum gap) on each."""
  from moonpilot.lab.model_braking import episodes
  v, gap, v_lead = d["v"], d["gap"], d["v_lead"]
  n_in, n_tail = round(PEAK_LEAD_IN_S / DT_MDL), round(PEAK_TAIL_S / DT_MDL)
  jobs, drv = [], []
  for sl in episodes((a_s < PEAK_DECEL_A) & (d["manual"] > 0), d["t"], d["route"], 0.5):
    w = slice(sl.start - n_in, min(sl.stop + n_tail, len(v)))
    if d["t"][sl.stop - 1] - d["t"][sl.start] < 2.0 or v[sl.start] < 4.0 or v[sl.start] - v[sl.stop - 1] < 2.0 or w.start < 0:
      continue
    vw, gw, lw = v[w], gap[w], v_lead[w]
    if (d["route"][w] != d["route"][sl.start]).any() or not (d["manual"][w] > 0).all() or not (d["lead"][w] > 0).all() or gw[n_in] > 80.0:
      continue
    if np.max(np.abs(np.diff(gw) - (lw[:-1] - vw[:-1]) * DT_MDL)) > 1.0:  # one radar track throughout
      continue
    if lw[n_in] < vw[n_in] - 0.5 or gw[-1] < 15.0:  # the lead's doing: slower at the onset, or close at the end
      jobs.append((vw, gw, lw, d["a"][w][0]))
      drv.append((vw[n_in], a_s[w][vw > 2.0].min(), gw.min()))
  return jobs, np.asarray(drv)


def _decel_peaks(args):
  """The driver's share of a slowing lead's accel by headway, then every manual decel a radar lead caused, flown from the
  same start behind the same logged lead, seeded with the calibration `--calibration`'s drive recorded: peak decel (aEgo
  over 0.5 s, above 2 m/s) and the minimum gap against the driver's; the hard brakes (`hard-brake`'s default
  calibration); engaged drives' press time."""
  from concurrent.futures import ProcessPoolExecutor
  d = _pooled_manual(expand(args.routes, args.root), args.root)
  v, gap, v_lead = d["v"], d["gap"], d["v_lead"]
  a_s = route_moving_mean(d, 10)
  near = (d["manual"] > 0) & (d["lead"] > 0) & (v > 5.0) & (np.abs(v - v_lead) < 1.5)
  print("Driver, lead slowing, |closing| < 1.5 m/s, above 5 m/s: median aEgo / aLead by headway (n)")
  for lo_a, hi_a in ((-0.6, -0.2), (-1.0, -0.6), (-1.6, -1.0)):
    cells = []
    for lo, hi in ((0.5, 1.0), (1.0, 1.5), (1.5, 2.0), (2.0, 2.5), (2.5, 3.0), (3.0, 4.0), (4.0, 6.0)):
      m = near & (d["a_lead"] >= lo_a) & (d["a_lead"] < hi_a) & (gap >= lo * v) & (gap < hi * v)
      cells.append(f"{lo:.1f}-{hi:.1f} s {np.median(d['a'][m] / d['a_lead'][m]):5.2f} ({m.sum()})" if m.sum() >= 40 else f"{lo:.1f}-{hi:.1f} s   -")
    print(f"  aLead [{lo_a}, {hi_a}): " + "  ".join(cells))

  # The estimate on leads steady over +-3 s (centered slope under 0.1, speed within 0.6 m/s) and on a -0.3..-0.8 slowing
  # (centered +-1 s slope), raw and low-passed (`LeadAccelEstimator.a_slow`).
  ref1, ref3, spread = np.full(len(v), np.nan), np.full(len(v), np.nan), np.full(len(v), np.nan)
  cut = np.r_[True, (np.abs(np.diff(v_lead)) > 2.5) | (np.diff(d["route"]) != 0)]
  for r in runs((d["lead"] > 0) & ~cut):
    if r.stop - r.start > 121:
      vl = v_lead[r]
      ref1[r], ref3[r] = _centered_slope(vl, 20), _centered_slope(vl, 60)
      spread[r.start + 60:r.stop - 60] = np.ptp(np.lib.stride_tricks.sliding_window_view(vl, 121), axis=1)
  moving = (d["lead"] > 0) & (v_lead > 3.0)
  steady, slowing = moving & (np.abs(ref3) < 0.1) & (spread < 0.6), moving & (ref1 > -0.8) & (ref1 < -0.3)
  print(f"\nLead accel on {steady.sum() * DT_MDL / 60:.1f} min of leads steady over +-3 s, and {slowing.sum() * DT_MDL / 60:.1f} min slowing at -0.3..-0.8:")
  for name, x in (("estimate", d["a_lead"]), ("slow", d["a_slow"])):
    print(f"  {name:8s} steady: below -0.2 on {np.mean(x[steady] < -0.2) * 100:5.2f} %, below -0.3 on {np.mean(x[steady] < -0.3) * 100:5.2f} %, "
          + f"min {x[steady].min():5.2f}; slowing reads {np.median(x[slowing] / ref1[slowing]):.2f} of itself")

  jobs, drv = _decel_jobs(d, a_s)
  calibration = _calibration(args.calibration, args.root) if args.calibration != "none" else {}
  seeded = make_planner(True, calibration, car=ToyotaCar.TOYOTA_RAV4_TSS2)
  jobs = [(*job, calibration) for job in jobs]
  print(f"\n{len(jobs)} manual decels a radar lead caused, flown (engine-coast RAV4, {HOLD_FLY_DEAD_S} s dead time + {HOLD_FLY_TAU_S} s lag; "
        + f"calibration {args.calibration}: action_t {seeded.action_t:.3f} s, radar latency {seeded.radar_latency.applied():.3f} s). "
        + "Median peak decel and minimum gap; 'deeper' = planner peak past the driver's by more than 0.5:")
  with ProcessPoolExecutor(4) as pool:
    flown = list(pool.map(_fly_logged_lead, jobs))
  from moonpilot.lab.probes import flight_peak
  peak = np.asarray([flight_peak(f) for f in flown])
  min_gap = np.asarray([f["gap"].min() for f in flown])
  print(f"  closest {min_gap.min():.1f} m")
  for lo, hi in ((4, 10), (10, 16), (16, 40)):
    b = (drv[:, 0] >= lo) & (drv[:, 0] < hi)
    print(f"    from {lo:2d}-{hi:2d} m/s (n {b.sum():2d}): peak driver {np.median(drv[b, 1]):5.2f} planner {np.median(peak[b]):5.2f}, "
          + f"deeper in {np.mean(peak[b] < drv[b, 1] - 0.5) * 100:3.0f}%; min gap driver {np.median(drv[b, 2]):4.1f} planner {np.median(min_gap[b]):4.1f} m")
  hard = [_hard_brake_run("fork+engine", v0, a, lag)[0] for lag in (False, True) for v0 in (20.0, 25.0, 30.0) for a in (-3.5, -5.0)]
  print("  hard-brake min gap, default calibration (20/25/30 m/s x -3.5/-5, then lagged): " + " ".join(f"{g:5.1f}" for g in hard))
  # Brake-band press edges (`BrakeBand.pressing` rising) flown through 30 s stretches of every manual follow behind one
  # radar track, the lead's real (correlated) estimate noise included, and those starting while the lead is steady
  # over +-3 s: what the law adds where nothing is slowing.
  win, follows = round(30.0 / DT_MDL), []
  for r in runs((d["manual"] > 0) & (d["lead"] > 0) & (v > 5.0) & ~cut):
    for s0 in range(r.start, r.stop - win + 1, win):
      w = slice(s0, s0 + win)
      if np.max(np.abs(np.diff(gap[w]) - (v_lead[w][:-1] - v[w][:-1]) * DT_MDL)) <= 1.0:
        follows.append(w)
  print(f"\nBrake-band press edges flown through {len(follows) * 30.0 / 60:.0f} min of manual follows (30 s stretches):")
  with ProcessPoolExecutor(4) as pool:
    flown = list(pool.map(_fly_logged_lead, [(v[w], gap[w], v_lead[w], d["a"][w][0], calibration) for w in follows]))
  edges = [np.flatnonzero(np.diff(np.asarray(f["pressing"], dtype=int)) > 0) + 1 for f in flown]
  quiet = sum(int(steady[w][e].sum()) for w, e in zip(follows, edges, strict=True))
  print(f"  {sum(len(e) for e in edges)} presses, {quiet} of them while the lead was steady")

  for result in engaged_replays(args, details=True, routes=args.engaged):
    m = result.details
    mask = result.active & np.isfinite(result.logged)
    presses = int(np.sum(mask[1:] & (np.diff(m["band_pressing"].astype(int)) > 0)))
    braking = np.sum(mask & (result.replayed < -0.4)) * DT_MDL
    print(f"{result.route}: {mask.sum()} engaged frames; ask < -0.4 for {braking:.1f} s; "
          + f"band presses {presses}; peak {result.replayed[mask].min():.2f}")


def _engaged_fly(args):
  """An engaged window flown closed-loop: today's planner on the lagged plant from the car's state at `--start`, behind
  the logged lead's own path, fed the drive's model ask and set speed — against what the car did there. The model's ask
  is open-loop (what it asked from where the car really was), so a flight that strays far from the car reads it less."""
  _, logged, _, m = replay(args.route, extract(args.route, args.root), args.root, details=True)
  t = m["t"] - m["t"][0]
  w = (t >= args.start) & (t < args.end)
  v_cruise = float(np.nanmedian(m["v_cruise"][w]))
  flown = _fly_logged_lead((m["v_ego"][w], m["d_rel"][w], m["v_lead"][w], float(m["a_ego"][w][0]), _calibration(args.route, args.root),
                            v_cruise, m["model_accel"][w]))

  def line(name, a, cmd, gap, v):
    s = np.sign(np.where(np.abs(cmd) < 0.05, 0.0, cmd))
    s = s[s != 0]
    return (f"  {name:8s} peak aEgo {moving_mean(a, 10).min():+.2f}  command {cmd.min():+.2f}  "
            + f"sign flips {int(np.sum(s[1:] != s[:-1])):2d}  closest {gap.min():5.2f} m  ends {v[-1]:.2f} m/s at {gap[-1]:5.2f} m")

  print(f"{args.route} {args.start:.1f}-{args.end:.1f} s, set speed {v_cruise:.0f} kph:")
  print(line("car", m["a_ego"][w], logged[w], m["d_rel"][w], m["v_ego"][w]))
  print(line("planner", flown["a"], flown["cmd"], flown["gap"], flown["v"]))




# stop-shape's arms: (braking-match shares, the ease rate while a lead brakes); None keeps today's value, and an infinite ease
# rate is no ease limit at all.
SHAPE_ARMS: dict[str, tuple[list[float] | None, float | None]] = {
  "flat 0.85": ([0.85, 0.85, 0.85], math.inf),
  "scheduled": (None, math.inf),
  "today": (None, None),
  "ease 0.3": (None, 0.3),
}


@contextmanager
def _shape_arm(arm):
  """The planner's constants under one `SHAPE_ARMS` arm, restored on exit."""
  import moonpilot.jerk as jerk
  import moonpilot.longitudinal as longitudinal
  shares, ease = SHAPE_ARMS[arm]
  with contextlib.ExitStack() as stack:
    if shares is not None:
      stack.enter_context(mock.patch.object(longitudinal, "MOONPILOT_TRACK_BRAKE_V", shares))
    if ease is not None:
      stack.enter_context(mock.patch.object(jerk, "MOONPILOT_JERK_EASE_LEAD_BRAKING", ease))
    yield


def _shape_fly(job):
  """One `stop-shape` flight under one `SHAPE_ARMS` arm, engine coast off as the device runs."""
  arm, flight = job
  with _shape_arm(arm):
    return _fly_logged_lead(flight, engine_coast=False)


def _shape(v, a, gap, cmd=None):
  """A decel's shape over its braking (aEgo over 0.5 s past -0.3): peak, where in the braking it lands, the first and last
  thirds' mean, closest gap, brake pumps."""
  from moonpilot.lab.driver import _pumps
  felt = moving_mean(a, 10)
  braking = np.flatnonzero(felt < -0.3)
  if not len(braking):
    return (math.nan, math.nan, math.nan, math.nan, gap.min(), _pumps(cmd) if cmd is not None else 0)
  seg = felt[braking[0]:braking[-1] + 1]
  n = len(seg)
  return (seg.min(), np.argmin(seg) / max(n - 1, 1), seg[:n // 3].mean(), seg[2 * n // 3:].mean(), gap.min(), _pumps(cmd) if cmd is not None else 0)


def _stop_shape(args):
  """Where a lead-caused decel's braking peaks: the 57 manual decels `decel-peaks` flies, split into stops (the driver
  ends at rest) and slowdowns, the driver against `SHAPE_ARMS` — the flat 0.85 braking match, the headway schedule alone,
  today's schedule with its ease limit while a lead brakes, and a slower ease; then one engaged stop flown with its own
  model ask (`engaged-fly`'s window)."""
  from concurrent.futures import ProcessPoolExecutor
  d = _pooled_manual(expand(args.routes, args.root), args.root)
  a_s = route_moving_mean(d, 10)
  jobs, _ = _decel_jobs(d, a_s)
  calibration = _calibration(args.calibration, args.root)
  jobs = [(*job, calibration) for job in jobs]
  stops = np.asarray([job[0][-1] < 0.5 for job in jobs], dtype=bool)
  shapes = {"driver": [_shape(job[0], np.r_[np.diff(job[0]) / DT_MDL, 0.0], job[1]) for job in jobs]}
  with ProcessPoolExecutor(4) as pool:
    for name in SHAPE_ARMS:
      shapes[name] = [_shape(f["v"], f["a"], f["gap"], f["cmd"]) for f in pool.map(_shape_fly, [(name, job) for job in jobs])]
  print(f"{len(jobs)} manual lead-caused decels (calibration {args.calibration}): median peak, where in the braking it lands, "
        + "first / last third, closest gap, brake pumps")
  for kind, mask in (("stops", stops), ("slowdowns", ~stops)):
    print(f"  {kind} (n {mask.sum()}):")
    for name, rows in shapes.items():
      x = np.asarray(rows)[mask]
      print(f"    {name:10s} peak {np.median(x[:, 0]):+.2f} at {np.median(x[:, 1]):4.0%}  thirds {np.median(x[:, 2]):+.2f} / {np.median(x[:, 3]):+.2f}  "
            + f"closest {x[:, 4].min():4.1f} m  pumps {int(x[:, 5].sum()):3d}")

  # The gate before the counterfactual: the drive replayed under the arm it drove (`--route-match`), against the aTarget
  # it logged. Everything below is flown on the lab's plant; this is the only line about the car's own code.
  with _shape_arm(args.route_match):
    replayed, logged, active, m = replay(args.route, extract(args.route, args.root), args.root, details=True)
  t = m["t"] - m["t"][0]
  w = (t >= args.start) & (t < args.end)
  commit, _ = drive_config(args.route, args.root)
  for name, mask in (("drive", active & np.isfinite(logged)), ("window", active & np.isfinite(logged) & w)):
    err = np.abs(replayed[mask] - logged[mask])
    print(f"{args.route} (commit {commit}, replayed as '{args.route_match}') replay-vs-logged |aTarget error| over the {name}, "
          + f"{mask.sum()} engaged frames: median {np.median(err):.4f} p95 {p95_abs_err(replayed, logged, mask):.4f} max {err.max():.4f} m/s^2")
  flight = (m["v_ego"][w], m["d_rel"][w], m["v_lead"][w], float(m["a_ego"][w][0]), _calibration(args.route, args.root),
            float(np.nanmedian(m["v_cruise"][w])), m["model_accel"][w])
  print(f"{args.route} {args.start:g}-{args.end:g} s: peak, where, thirds, s to rest, rest gap, pumps — the car as recorded, "
        + "then every arm flown on the lab's plant (simulation against simulation)")
  for name, f in (("car (log)", {"v": m["v_ego"][w], "a": m["a_ego"][w], "gap": m["d_rel"][w], "cmd": logged[w]}),
                  *((arm, _shape_fly((arm, flight))) for arm in SHAPE_ARMS)):
    peak, where, first, last, _, pumps = _shape(f["v"], f["a"], f["gap"], f["cmd"])
    rest = np.flatnonzero(f["v"] < 0.3)
    print(f"  {name:10s} peak {peak:+.2f} at {where:4.0%}  thirds {first:+.2f} / {last:+.2f}  "
          + f"under 0.3 m/s at {rest[0] * DT_MDL if len(rest) else float('nan'):4.1f} s, {f['gap'][-1]:.1f} m  pumps {pumps}")


def _cue_frames(route, root=DEFAULT_ROOT):
  """leadOne, leadTwo and the driving model's stop intent, one row per planner tick of the route's extract, with leadOne's
  slow accel from the planner's own `LeadAccelEstimator` over the same rows (as `_manual_frames`)."""
  from moonpilot.lead import LeadAccelEstimator

  def build(_segs):
    data = extract(route, root)
    estimator, rows = LeadAccelEstimator(), []
    for mono, messages, _, _ in ExtractReader(data).rows():
      radar = messages["radarState"].radarState
      model = messages.get("modelV2")
      one, two = radar.leadOne, radar.leadTwo
      estimator.update(one)
      m = model.modelV2 if model is not None else None
      vel = m.velocity if m is not None and len(m.velocity.x) else None
      rows.append((mono * 1e-9, one.radarTrackId if one.present and one.radar else -1, one.dRel, one.vLead, estimator.a_slow,
                   two.present, two.dRel, two.vLead, bool(m.action.shouldStop) if m is not None else False,
                   float(m.action.desiredAcceleration) if m is not None else np.nan,
                   float(np.interp(6.0, list(vel.t), list(vel.x))) if vel is not None else np.nan, float(vel.x[-1]) if vel is not None else np.nan))
    keys = ("t", "track", "gap", "v_lead", "a_slow", "two", "gap_two", "v_two", "should_stop", "model_accel", "model_v6", "model_v10")
    return {k: np.asarray(col, dtype=float) for k, col in zip(keys, zip(*rows, strict=True), strict=True)}

  return cached(route, "cues", CUES_VERSION, root, build)


STOP_CUE_HOLD_S = 4.0  # s after a braking read ends in which the same track must reach rest, or stay visible to count as released


def _stop_cues(args):
  """Whether a braking lead ends at rest, from what the planner can see while it brakes: how long it has braked, its time to
  rest, the driving model's stop intent and leadTwo. One lead is, by `--identity`, a gap and speed that move continuously
  (at most 1 m and 1 m/s a tick) under any `radarTrackId` — the radar re-issues ids to one car — or one id with no vLead
  jump past 2.5 m/s; a braking read starting within 1 s of its lead's first frame is skipped, the slow accel being the
  previous lead's. Each read is stopped (the same lead under 0.5 m/s within `STOP_CUE_HOLD_S` of its end), released (the
  lead then stays visible that long without stopping) or censored (the lead or the drive ends first) — censored reads are
  counted and kept out of every share."""
  hold, settle = round(STOP_CUE_HOLD_S / DT_MDL), round(1.0 / DT_MDL)
  rows, censored = [], 0
  for route in expand(args.routes, args.root):
    c = _cue_frames(route, args.root)
    track, v1, a_slow = c["track"], c["v_lead"], c["a_slow"]
    if args.identity == "track":
      same = np.r_[False, (track[1:] == track[:-1]) & (np.abs(np.diff(v1)) <= 2.5)]
    else:  # the radar re-issues ids to one car: the same lead is a gap and speed that move continuously, under any id
      same = np.r_[False, (track[1:] >= 0) & (track[:-1] >= 0) & (np.abs(np.diff(v1)) <= 1.0) & (np.abs(np.diff(c["gap"])) <= 1.0)]
    starts = np.flatnonzero((track >= 0) & ~same)
    for r in runs(track >= 0):
      bounds = [r.start, *(p for p in starts if r.start < p < r.stop), r.stop]  # a new track id, or a vLead jump, starts a new lead
      for s, e in pairwise(bounds):
        for b in runs(a_slow[s:e] < args.threshold):
          if b.start < settle:
            continue
          b0, b1 = s + b.start, s + b.stop
          if (v1[b0:min(b1 + hold, e)] < 0.5).any():
            outcome = 1
          elif b1 + hold <= e:
            outcome = 0
          else:
            censored += 1
            continue
          for into in (1.0, 2.0, 3.0, 4.0):
            k = b0 + round(into / DT_MDL)
            if k >= b1:
              break
            stopped_two = c["two"][k] > 0 and c["v_two"][k] < 1.0 and c["gap_two"][k] > c["gap"][k] + 2.0
            rows.append((outcome, (b1 - b0) * DT_MDL, into, v1[k] / -a_slow[k], c["model_v10"][k] < 1.0, c["model_v6"][k] < 1.0,
                         c["should_stop"][k] > 0, c["model_accel"][k] <= -1.0, stopped_two))
  x = np.asarray(rows, dtype=float)
  first = x[x[:, 2] == 1.0]
  stop = x[:, 0] > 0
  print(f"leadOne braking reads (slow accel < {args.threshold}) that last past 1 s, one lead each ({args.identity} identity): {len(first)} decided "
        + f"({np.mean(first[:, 0]) * 100:.0f}% stop), {censored} censored (all lengths) and left out")
  print("  braked tau s so far: n, share that stop")
  for tau in (1.0, 2.0, 3.0, 4.0, 6.0):
    m = first[:, 1] >= tau
    if m.sum() >= 10:
      print(f"    {tau:3.1f} s: n {m.sum():4d}  {np.mean(first[m, 0]) * 100:3.0f}%")
  print("  1 s in, by time to rest at the current slow accel: n, share that stop")
  for lo, hi in ((0, 3), (3, 5), (5, 8), (8, 12), (12, 20), (20, math.inf)):
    m = (first[:, 3] >= lo) & (first[:, 3] < hi)
    if m.any():
      print(f"    {lo:2d}-{hi:<3g} s: n {m.sum():4d}  {np.mean(first[m, 0]) * 100:3.0f}%")
  print("  gentle (time to rest > 3 s at that point): share that stop with / without each cue, and the stops it catches")
  for when in (1.0, 2.0, 3.0, 4.0):
    g = (x[:, 2] == when) & (x[:, 3] > 3.0)
    cells = []
    for name, col in (("model v10<1", 4), ("model v6<1", 5), ("shouldStop", 6), ("model<=-1", 7), ("leadTwo at rest", 8)):
      cue = x[:, col] > 0
      hit = cue & g
      share = f"{np.mean(stop[hit]) * 100:3.0f}%" if hit.any() else "  -"
      caught = f"{np.mean(cue[stop & g]) * 100:3.0f}%" if (stop & g).any() else "  -"
      cells.append(f"{name} n {int(hit.sum()):3d} {share} (else {np.mean(stop[~cue & g]) * 100:3.0f}%) catches {caught}")
    print(f"    {when:.0f} s in, n {int(g.sum()):3d} ({np.mean(stop[g]) * 100:3.0f}% stop): " + " | ".join(cells))


def _launch_episodes(d, windows_out=None):
  """Each manual standstill behind a stopped radar lead that then launches: (lead launch accel over its first 2 s, gap at
  rest, brake held when the lead moved, then brake release, gas and ego-moving times from the lead's onset, the ego's own
  accel over its first 2 s moving, the lead's own travel (integrated vLead) and its speed at the release).

  Every marker is read only inside the launch's window: from the onset to the first frame that is not the same drive, the
  same `radarTrackId`, timestamp-contiguous, a continuous gap and speed, a radar lead and manual. A marker seen there is
  its time; one not seen in a window that lasted the full 6 s is `inf`; one not seen in a window cut short is NaN,
  censored. The ego's accel needs its whole 2 s inside the window, and a launch whose window is shorter than the lead's
  own 2 s is dropped. `windows_out`, when given, gets each kept launch's (rest start, onset, window end) indices, row for row."""
  n2, n6, settle = round(2.0 / DT_MDL), round(6.0 / DT_MDL), round(1.0 / DT_MDL)
  v, v_lead, gap, brake, gas = d["v"], d["v_lead"], d["gap"], d["brake"] > 0, d["gas"] > 0
  lead = (d["manual"] > 0) & (d["lead"] > 0) & (d["lead_radar"] > 0)
  joined = np.r_[False, (np.abs(np.diff(gap)) <= 1.0) & (np.abs(np.diff(v_lead)) <= 1.0) & (d["route"][1:] == d["route"][:-1])
                 & (np.diff(d["track_id"]) == 0) & (np.diff(d["t"]) <= 1.5 * DT_MDL)] & lead
  rows = []
  for r in runs(lead & (v < 0.1)):
    fast = np.flatnonzero(v_lead[r.start:min(r.stop + n6, len(v))] > 1.0)
    if not len(fast):
      continue
    k1 = r.start + fast[0]
    slow = np.flatnonzero(v_lead[r.start:k1] < 0.2)
    if not len(slow):
      continue
    t0 = r.start + slow[-1]  # the lead's onset: its last frame under 0.2 m/s before it passes 1 m/s (0.2/a after it starts)
    # the lead judged stopped, and the gap at rest, only before it launched and only on the lead that launches: the rest
    # starts at the last break (a new track or drive, a gap) before the onset, so an old lead's wait is not credited to it
    breaks = np.flatnonzero(~joined[r.start + 1:t0 + 1])
    rest = slice(r.start + 1 + breaks[-1] if len(breaks) else r.start, t0)
    if t0 - rest.start < settle or t0 >= r.stop or np.median(v_lead[rest]) > 0.3 or np.median(gap[rest]) > 20.0:
      continue
    end = t0 + 1
    while end < min(t0 + n6 + n2, len(v)) and joined[end]:
      end += 1
    if end - t0 <= n2:
      continue
    full = end - t0 >= n6

    def first(mask, t0=t0, end=end, full=full):
      hit = np.flatnonzero(mask[t0:min(end, t0 + n6)])
      return hit[0] * DT_MDL if len(hit) else (math.inf if full else math.nan)

    moving = first(v > 0.3)
    held = bool(brake[t0])
    release = first(~brake) if held else math.nan  # a brake already off when the lead moved is not a reaction
    k_rel = t0 + round(release / DT_MDL) if math.isfinite(release) else None
    k_move = t0 + round(moving / DT_MDL) if math.isfinite(moving) else None
    ego_a = (v[k_move + n2] - v[k_move]) / 2.0 if k_move is not None and k_move + n2 < end else math.nan
    lead_travel = float(np.sum(v_lead[t0:k_rel]) * DT_MDL) if k_rel is not None else math.nan  # its own, not the gap: the ego creeps
    v_rel = v_lead[k_rel] if k_rel is not None else math.nan
    rows.append(((v_lead[t0 + n2] - v_lead[t0]) / 2.0, float(np.median(gap[rest])), held, release, first(gas), moving, ego_a, lead_travel, v_rel))
    if windows_out is not None:
      windows_out.append((rest.start, t0, end))
  return np.asarray(rows, dtype=float).reshape(-1, 9)


def _launch_frames(args):
  """The driver extract pooled over `--routes` (every drive with rlogs by default), with `route` numbering the drives."""
  from moonpilot.lab import driver
  routes = expand(args.routes, args.root) if args.routes else driver._routes(args.root)
  frames = [driver.extract(r, args.root) for r in routes]
  keys = ("t", "manual", "v", "a", "brake", "gas", "lead", "lead_radar", "gap", "v_lead", "track_id", "desired_a")
  d = {k: np.concatenate([f[k] for f in frames]) for k in keys}
  d["route"] = np.concatenate([np.full(len(f["t"]), i) for i, f in enumerate(frames)])
  return routes, d


LAUNCH_FLY_PRE_S, LAUNCH_FLY_POST_S, LAUNCH_FLY_REST_GAP = 2.0, 8.0, 4.3
LAUNCH_FLY_MIN_POST_S = 3.0  # scorecard: a launch needs this much after the onset, not the whole 8 s
LAUNCH_ARMS = {"as flown": (None, None), f"own rest gap {LAUNCH_FLY_REST_GAP}": (LAUNCH_FLY_REST_GAP, None),
               f"{LAUNCH_FLY_REST_GAP}, reserve 0": (LAUNCH_FLY_REST_GAP, 0.0),
               f"planner's rest gap {MOONPILOT_STOP_REST}": (MOONPILOT_STOP_REST, None)}


def _launch_fly_one(job, gain=None):
  """One `launch-fly` flight: today's planner from rest behind the logged lead (engine coast off, the drive's model ask),
  under one `LAUNCH_ARMS` arm — the rest gap moved to the planner's own (the same lead path, the ego resting further back),
  and the moving-lead reserve changed."""
  import moonpilot.longitudinal as longitudinal
  arm, (v_log, gap, v_lead, model, calibration) = job
  rest_gap, reserve = LAUNCH_ARMS[arm]
  n_pre = round(LAUNCH_FLY_PRE_S / DT_MDL)
  if rest_gap is not None:
    gap = gap + (rest_gap - float(np.mean(gap[:n_pre])))
  saved = longitudinal.MOONPILOT_MOVING_STOP_RESERVE
  if reserve is not None:
    longitudinal.MOONPILOT_MOVING_STOP_RESERVE = reserve  # ty: ignore[invalid-assignment]  # the arm's reserve, a float like the constant
  try:
    f = _fly_logged_lead((v_log, gap, v_lead, 0.0, calibration, 50.0, model), engine_coast=False, gain=gain)
  finally:
    longitudinal.MOONPILOT_MOVING_STOP_RESERVE = saved
  return {k: f[k][n_pre:] for k in ("cmd", "a", "v", "gap")}


def _launch_fly(args):
  """Today's planner flown from rest behind the leads of `launch-reaction`'s launches, the same selection, kept only where
  that launch's own window — one drive, one radar track, contiguous — covers the whole flight (`LAUNCH_FLY_PRE_S` before
  the onset to `LAUNCH_FLY_POST_S` after). The ego's logged path is the lead's frame; the planner flies its own on the lab's
  plant (`HOLD_FLY_DEAD_S` dead time, `HOLD_FLY_TAU_S` lag) at a 50 kph set speed with the drive's own model ask. The car's
  own resume out of standstill is not simulated: command-path evidence, against the driver's recorded launch."""
  from concurrent.futures import ProcessPoolExecutor
  routes, d = _launch_frames(args)
  windows = []
  x = _launch_episodes(d, windows)
  n_pre, n_post = round(LAUNCH_FLY_PRE_S / DT_MDL), round(LAUNCH_FLY_POST_S / DT_MDL)
  calibration = _calibration(args.calibration, args.root)
  keep = [i for i, (rest, t0, end) in enumerate(windows) if rest <= t0 - n_pre and end >= t0 + n_post]
  jobs = []
  for i in keep:
    w = slice(windows[i][1] - n_pre, windows[i][1] + n_post)
    jobs.append((d["v"][w], d["gap"][w], d["v_lead"][w], np.nan_to_num(d["desired_a"][w], nan=0.0), calibration))
  driver_a = [d["a"][windows[i][1]:windows[i][1] + n_post] for i in keep]
  driver_gap = [float(np.median(d["gap"][windows[i][1] + n_post - round(2.0 / DT_MDL):windows[i][1] + n_post])) for i in keep]
  driver_v = [float(d["v"][windows[i][1] + n_post - 1]) for i in keep]
  print(f"{len(routes)} drives, {len(x)} launches, {len(keep)} whose own window covers the flight; the driver releases after "
        + f"{np.nanmedian(x[keep, 7]):.2f} m of lead travel and is moving at {np.nanmedian(x[keep, 5][np.isfinite(x[keep, 5])]):.2f} s")
  times = (0.5, 1.0, 1.5, 2.0, 2.5, 3.0)
  with ProcessPoolExecutor(4) as pool:
    for arm in LAUNCH_ARMS:
      flown = list(pool.map(_launch_fly_one, [(arm, job) for job in jobs]))
      ask, mv, travel = [], [], []
      for f, job in zip(flown, jobs, strict=True):
        pos, moving = np.flatnonzero(f["cmd"] > 0.05), np.flatnonzero(f["v"] > 0.3)
        ask.append(pos[0] * DT_MDL if len(pos) else math.inf)
        mv.append(moving[0] * DT_MDL if len(moving) else math.inf)
        travel.append(float(np.sum(job[2][n_pre:n_pre + pos[0]]) * DT_MDL) if len(pos) else math.nan)
      ask, mv = np.asarray(ask), np.asarray(mv)
      print(f"  {arm:18s} ask > 0.05 at {np.median(ask[np.isfinite(ask)]):4.2f} s after {np.nanmedian(travel):4.2f} m of lead travel, "
            + f"moving {np.median(mv[np.isfinite(mv)]):4.2f} s (never {int(np.sum(mv == math.inf))}), "
            + f"gap {LAUNCH_FLY_POST_S - 2:g}-{LAUNCH_FLY_POST_S:g} s in {np.median([np.median(f['gap'][-round(2.0 / DT_MDL):]) for f in flown]):4.1f} m")
      if arm == f"own rest gap {LAUNCH_FLY_REST_GAP}":
        traced = flown
  print("  s after onset             " + " ".join(f"{s:5.1f}" for s in times))
  for name, series in (("planner ask (own rest)", [f["cmd"] for f in traced]), ("plant aEgo (own rest)", [f["a"] for f in traced]),
                       ("model desired", [job[3][n_pre:] for job in jobs]), ("driver aEgo", driver_a)):
    print(f"  {name:24s}  " + " ".join(f"{np.median([s[round(t / DT_MDL)] for s in series]):+5.2f}" for t in times))
  print(f"  driver gap {LAUNCH_FLY_POST_S - 2:g}-{LAUNCH_FLY_POST_S:g} s in {np.median(driver_gap):.1f} m at {np.median(driver_v):.1f} m/s")


def _launch_reaction(args):
  """The driver's reaction from a standstill behind a stopped radar lead when it launches, against how hard it launches:
  from the lead's onset (its last frame under 0.2 m/s before it passes 1 m/s), how long to the brake release, the gas and
  the ego moving. Pedal booleans at the driver extract's 20 Hz: switch timing, not pressure, and a switch can lag the pedal
  (this car leaves `carState.brake`/`gas` unpopulated). Every drive with rlogs under --root by default; one lead is one
  `radarTrackId` whose gap and speed move continuously through the launch."""
  routes, d = _launch_frames(args)
  x = _launch_episodes(d)
  print(f"{len(routes)} drives")
  a_lead, gap, held, release, gas, moving, ego_a, opened, v_rel = x.T  # opened: the lead's own travel to the release
  held = held > 0
  print(f"{len(x)} manual launches behind a stopped radar lead (median gap at rest {np.median(gap):.1f} m); brake held at the lead's "
        + f"onset on {held.sum()} ({int((held & (release == math.inf)).sum())} still held 6 s later, {int((held & np.isnan(release)).sum())} "
        + f"censored before a release), already released on {(~held).sum()} (no reaction to time)")

  def cell(y):
    y = y[np.isfinite(y)]
    return f"{np.median(y):4.2f} ({np.percentile(y, 25):4.2f}-{np.percentile(y, 75):4.2f}) n {len(y):3d}" if len(y) >= 3 else f"{'-':>21s}"

  print(f"  {'lead launch, m/s^2':20s} {'brake release s':>24s} {'gas s':>24s} {'ego moving s':>24s}  {'lead travel to release m':>24s}"
        + f"  {'lead speed at release':>24s}  ego accel, first 2 s")
  for lo, hi in ((0.0, 0.5), (0.5, 1.0), (1.0, 1.5), (1.5, 2.5), (2.5, math.inf)):
    m = (a_lead >= lo) & (a_lead < hi)
    print(f"  {lo:3.1f}-{hi:<3g} (n {m.sum():3d})       {cell(release[m & held]):>24s} {cell(gas[m & held]):>24s} {cell(moving[m & held]):>24s}  "
          + f"{cell(opened[m & held]):>24s}  {cell(v_rel[m & held]):>24s}  " + (f"{np.nanmedian(ego_a[m & held]):+.2f}" if (m & held).sum() >= 3 else "-"))

  def spearman(a, b):
    """`driver._corr`'s tie-averaged Spearman (NaN under 30 pairs or a constant side), with the pairs it saw."""
    from moonpilot.lab.driver import _corr
    return _corr(a, b), int((np.isfinite(a) & np.isfinite(b)).sum())

  for name, y in (("brake release", release), ("gas", gas), ("ego moving", moving), ("ego accel", ego_a), ("lead travel", opened)):
    rho, n = spearman(a_lead[held], y[held])
    print(f"  Spearman rho, lead launch accel vs {name:13s}: {rho:+.2f} (n {n})")


SCORECARD_HOLDOUT = 0.25


def _split_routes(routes, holdout=SCORECARD_HOLDOUT, seed=0):
  """Deterministic train/holdout split by route name, so an added route does not move the existing ones."""
  import zlib
  if not 0.0 < holdout < 1.0:
    raise ValueError("holdout must be between 0 and 1")
  routes = sorted(set(routes))
  train, held = [], []
  for route in routes:
    bucket = zlib.crc32(f"{seed}:{route}".encode()) / 2**32
    (held if bucket < holdout else train).append(route)
  if not train or not held:
    raise ValueError(f"the {holdout:.0%} split leaves {len(train)} train / {len(held)} holdout routes")
  return train, held


def _score_subset(d, routes):
  """The pooled manual frames of `routes`, keeping the arrays' route and route_id columns for episode builders."""
  mask = np.isin(d["route"], routes)
  return {k: v[mask] for k, v in d.items()}


def _median_text(x, fmt=".2f"):
  x = np.asarray(x, dtype=float)
  x = x[np.isfinite(x)]
  return f"{np.median(x):{fmt}}" if len(x) else "-"


def _shape_line(rows):
  x = np.asarray(rows, dtype=float)
  if not len(x):
    return "no flights"
  def med(col, fmt="+.2f"):
    y = x[:, col][np.isfinite(x[:, col])]
    return f"{np.median(y):{fmt}}" if len(y) else "-"
  closest = x[:, 4][np.isfinite(x[:, 4])]
  if not len(closest):
    return "no braking"
  no_brake = int(np.sum(~np.isfinite(x[:, 0])))
  suffix = f"  ({no_brake} no brake)" if no_brake else ""
  return (f"peak {med(0)} at {med(1, '4.0%')}  thirds {med(2)}/{med(3)}  "
          + f"closest {closest.min():.1f} m  pumps {int(np.sum(x[np.isfinite(x[:, 5]), 5]))}{suffix}")


def _score_following(d, calibration, engine_coast, gain=None):
  from concurrent.futures import ProcessPoolExecutor
  from moonpilot.lab.driver import _follow_line, _follow_stretches, _stretch_rows
  jobs, drv = _follow_stretches(d, calibration)
  if not jobs:
    print("  following: no stretches")
    return
  minutes = len(jobs) * 30.0 / 60.0
  with ProcessPoolExecutor(max_workers=6) as pool:
    flown = list(pool.map(partial(_fly_logged_lead, engine_coast=engine_coast, gain=gain), jobs))
  print(f"  following: {len(jobs)} stretches ({minutes:.0f} min)")
  print("    " + _follow_line("driver", drv, minutes))
  planner_rows = _stretch_rows(flown)
  print("    " + _follow_line("planner", planner_rows, minutes))
  return {"driver": drv, "planner": planner_rows}


def _score_decels(d, calibration, engine_coast, gain=None):
  from concurrent.futures import ProcessPoolExecutor
  from moonpilot.lab.driver import _decel_line, _fly_stages
  a_s = route_moving_mean(d, 10)
  jobs, drv = _decel_jobs(d, a_s)
  if not jobs:
    print("  lead-caused decels: none")
    return
  with ProcessPoolExecutor(max_workers=6) as pool:
    flown = list(pool.map(partial(_fly_stages, engine_coast=engine_coast, gain=gain), [(*job, calibration) for job in jobs]))
  print(f"  lead-caused decels: {len(jobs)}")
  print("    " + _decel_line(flown, drv))
  stops = np.asarray([job[0][-1] < 0.5 for job in jobs], dtype=bool)
  for label, mask in (("stops", stops), ("slowdowns", ~stops)):
    idx = np.flatnonzero(mask)
    if not len(idx):
      continue
    driver_rows = [_shape(jobs[i][0], np.r_[np.diff(jobs[i][0]) / DT_MDL, 0.0], jobs[i][1]) for i in idx]
    planner_rows = [_shape(flown[i]["v"], flown[i]["a"], flown[i]["gap"], flown[i]["cmd"]) for i in idx]
    print(f"    {label} (n {len(idx)}): driver  {_shape_line(driver_rows)}")
    print(f"    {label} (n {len(idx)}): planner {_shape_line(planner_rows)}")
  return {"jobs": jobs, "drv": drv, "flown": flown, "stops": stops}


def _score_launches(d, calibration, gain=None):
  from concurrent.futures import ProcessPoolExecutor
  windows = []
  x = _launch_episodes(d, windows)
  if not len(x):
    print("  launches: none")
    return
  n_pre, n_post = round(LAUNCH_FLY_PRE_S / DT_MDL), round(LAUNCH_FLY_POST_S / DT_MDL)
  n_short = round(LAUNCH_FLY_MIN_POST_S / DT_MDL)
  keep = [i for i, (rest, t0, end) in enumerate(windows) if rest <= t0 - n_pre and end >= t0 + n_short]
  print(f"  launches: {len(x)} manual, {len(keep)} with at least {LAUNCH_FLY_MIN_POST_S:g} s after the onset")
  print(f"    driver  release {_median_text(x[:, 3])} s, gas {_median_text(x[:, 4])} s, moving {_median_text(x[:, 5])} s, "
        + f"accel {_median_text(x[:, 6])} m/s^2, rest gap {_median_text(x[:, 1])} m")
  if not keep:
    return {"x": x, "keep": [], "ask": [], "moving": [], "gap": []}
  jobs = []
  for i in keep:
    t0 = windows[i][1]
    w = slice(t0 - n_pre, min(t0 + n_post, windows[i][2]))
    jobs.append((d["v"][w], d["gap"][w], d["v_lead"][w], np.nan_to_num(d["desired_a"][w], nan=0.0), calibration))
  arm = f"own rest gap {LAUNCH_FLY_REST_GAP}"
  with ProcessPoolExecutor(max_workers=4) as pool:
    flown = list(pool.map(partial(_launch_fly_one, gain=gain), [(arm, job) for job in jobs]))
  ask, moving, gap = [], [], []
  for f in flown:
    pos, mv = np.flatnonzero(f["cmd"] > 0.05), np.flatnonzero(f["v"] > 0.3)
    ask.append(pos[0] * DT_MDL if len(pos) else math.inf)
    moving.append(mv[0] * DT_MDL if len(mv) else math.inf)
    gap.append(float(np.median(f["gap"][-round(2.0 / DT_MDL):])))
  missing = (f" (never {int(np.sum(~np.isfinite(ask)))} ask, {int(np.sum(~np.isfinite(moving)))} move)"
             if not np.all(np.isfinite(ask)) or not np.all(np.isfinite(moving)) else "")
  print(f"    planner ask {_median_text(ask)} s, moving {_median_text(moving)} s, gap {_median_text(gap)} m{missing}")
  return {"x": x, "keep": keep, "ask": ask, "moving": moving, "gap": gap}


def _score_hard_brakes(engine_coast, gain=None):
  kind = "fork+engine" if engine_coast else "fork"
  print("\n== synthetic hard brake (no manual reference; lagged plant) ==")
  rows = []
  for v0 in (20.0, 25.0, 30.0):
    cells = []
    for a_brake in (-3.5, -5.0):
      gap, _, deep, fcw = _hard_brake_run(kind, v0, a_brake, True, gain=gain)
      rows.append((v0, a_brake, gap, deep, fcw))
      cells.append(f"{a_brake:+.1f}: gap {gap:4.2f} m, ask<=-3 {deep:4.2f} s, FCW {fcw:4.2f} s{' CONTACT' if gap < 0.4 else ''}")
    print(f"  {v0:.0f} m/s  " + " | ".join(cells))
  return rows


def _score_coverage(d):
  """The split's manual minutes by speed band, so the highway-data limit is visible beside the metrics."""
  v = d["v"][d["manual"] > 0]
  parts = []
  for lo, hi in ((0, 5), (5, 15), (15, 25), (25, 45)):
    m = (v >= lo) & (v < hi)
    parts.append(f"{lo}-{hi} m/s {m.sum() * 0.05 / 60:.0f} min")
  print("  coverage: " + " | ".join(parts))


def _scorecard(args):
  """Driver against the current planner on the existing manual flights, split into train and held-out routes: following,
  lead-caused decels with their stop shape, and launches. Synthetic hard brakes are reported without a split; crawl is
  not scored because the plant has no standstill resume or low-speed brake arbitration."""
  from moonpilot.lab import driver
  from moonpilot.lab.plant import _PlantGain, _plant_results, _plant_table, _plant_table_text
  from moonpilot.lab.probes import _scorecard_checks
  available = driver._routes(args.root)
  short_available = {r.split("--")[0] for r in available}
  routes = [r.split("--")[0] for r in expand(args.routes, args.root)] if args.routes else sorted(short_available)
  if not routes:
    raise ValueError("no routes with rlogs")
  train, holdout = _split_routes(routes, args.holdout, args.seed)
  train_full = [r for r in available if r.split("--")[0] in set(train)]
  holdout_full = [r for r in available if r.split("--")[0] in set(holdout)]
  keys = ("t", "manual", "v", "a", "lead", "lead_radar", "gap", "v_lead", "a_lead", "a_slow", "brake", "gas", "track_id", "desired_a")
  d = driver._load(args.root, keys)
  calibration = _calibration(args.calibration, args.root)
  print(f"scorecard: {len(routes)} routes, {len(train)} train / {len(holdout)} holdout ({len(holdout) / len(routes):.0%}), "
        + f"calibration {args.calibration}, engine coast {'on' if args.engine_coast else 'off'}, plant {args.plant}")
  plant_gain = None
  if args.plant == "fitted":
    plant_results = _plant_results(args.root, train_full)
    if not plant_results:
      raise ValueError("no engaged train drives to fit the plant")
    plant_table, plant_counts = _plant_table(plant_results)
    plant_gain = _PlantGain(plant_table)
    print("  plant fitted on train: " + _plant_table_text(plant_table, plant_counts))
  results = {}
  for name, group, full in (("train", train, train_full), ("holdout", holdout, holdout_full)):
    sub = _score_subset(d, full)
    if not len(sub["t"]):
      print(f"\n== {name}: {len(group)} routes, no frames ==")
      continue
    print(f"\n== {name}: {len(group)} routes, {np.sum(sub['manual'] > 0) * 0.05 / 60:.0f} manual min ==")
    _score_coverage(sub)
    results[name] = {"following": _score_following(sub, calibration, args.engine_coast, plant_gain),
                     "decels": _score_decels(sub, calibration, args.engine_coast, plant_gain),
                     "launches": _score_launches(sub, calibration, plant_gain)}
  hard_rows = _score_hard_brakes(args.engine_coast, plant_gain)
  print("\n  crawl: not scored — the plant has no standstill resume or low-speed brake arbitration; see `crawl-stop`.")
  if args.check:
    checks = _scorecard_checks(results, hard_rows)
    failures = [c for c in checks if c[1] is False]
    print("\n== checks ==")
    for name, ok, detail in checks:
      print(f"  {'PASS' if ok is True else 'FAIL' if ok is False else 'SKIP'}  {name}: {detail}")
    if failures:
      raise SystemExit(1)


def _register_manual(sub):
  parser = sub.add_parser("manual-decel", help="the lead law's approach requirement against the driver's own longitudinal")
  add_routes_arg(parser, ["manual-approach"])
  parser.add_argument("--t-follow", type=float, default=1.45, help="the target's time gap, s (standard personality's 1.45)")
  parser.set_defaults(fn=_manual_decel)
  parser = sub.add_parser("approach-onsets", help="where approaches to a slower lead start slowing: driver vs the lead law, logged vs now")
  add_routes_arg(parser, ["manual-approach"])
  parser.add_argument("--engaged", nargs="+", default=[], help="engaged drives to replay: logged command against today's planner")
  parser.add_argument("--t-follow", type=float, default=1.45, help="the target's time gap, s")
  parser.add_argument("--lag", type=float, default=0.36, help="command to aEgo lag, s (MoonpilotLongLag on this device)")
  parser.set_defaults(fn=_approach_onsets)
  sub.add_parser("hard-brake", help="lead braking hard from a follow: upstream vs fork vs ideal, with and without lag").set_defaults(fn=_hard_brake)
  parser = sub.add_parser("sustain", help="the lead-brake sustain horizon: fixed vs scaled, hard brakes, taps, drives")
  add_routes_arg(parser, ["longitudinal"])
  parser.add_argument("--part", choices=("all", "flights", "drives"), default="all", help="flown scenarios, replayed drives or both")
  parser.add_argument("--rules", nargs="+", choices=tuple(SUSTAIN_RULES), default=list(SUSTAIN_RULES), help="horizons beside the fixed 2.0 s")
  parser.set_defaults(fn=_sustain)
  parser = sub.add_parser("decel-peaks", help="manual lead-caused decels flown: peaks, gaps, hard brakes")
  add_routes_arg(parser, ["decel"])
  parser.add_argument("--engaged", nargs="+", default=[], help="engaged drives to replay")
  add_calibration_arg(parser)
  parser.set_defaults(fn=_decel_peaks)
  parser = sub.add_parser("brake-gain", help="how hard the car brakes for what the planner asks, over every engaged drive")
  add_routes_arg(parser, ["longitudinal-engaged"])
  parser.set_defaults(fn=_brake_gain)
  parser = sub.add_parser("engaged-fly", help="an engaged window flown closed-loop through today's planner, with the drive's model ask")
  parser.add_argument("route", help="full route name, e.g. 0000045a--8c1d34e64d")
  parser.add_argument("--start", type=float, required=True, help="s from the drive's first plan")
  parser.add_argument("--end", type=float, required=True, help="s from the drive's first plan")
  parser.set_defaults(fn=_engaged_fly)
  parser = sub.add_parser("stop-shape", help="where a lead-caused decel's braking peaks: driver vs the braking match, flat and headway-scheduled")
  add_routes_arg(parser, ["decel"])
  add_calibration_arg(parser)
  parser.add_argument("--route", default=STOP_SHAPE_ROUTE, help="engaged drive whose stop is flown with its own model ask")
  parser.add_argument("--start", type=float, default=597.0, help="s from the drive's first plan")
  parser.add_argument("--end", type=float, default=623.0, help="s from the drive's first plan")
  parser.add_argument("--route-match", choices=tuple(SHAPE_ARMS), default="flat 0.85",
                      help="the arm the route drove: 'flat 0.85' before a48c66e63, 'scheduled' to the ease limit, 'today' after")
  parser.set_defaults(fn=_stop_shape)
  parser = sub.add_parser("stop-cues", help="whether a braking lead ends at rest: braking time, time to rest, model stop intent, leadTwo")
  add_routes_arg(parser, ["stop-cues"])
  parser.add_argument("--threshold", type=float, default=-0.3, help="slow accel that reads as braking, m/s^2")
  parser.add_argument("--identity", choices=("track", "kinematic"), default="kinematic",
                      help="one lead = one radarTrackId, or a gap and speed that move continuously under any id")
  parser.set_defaults(fn=_stop_cues)
  parser = sub.add_parser("launch-reaction", help="the driver's brake release, gas and move times behind a launching lead, by its launch accel")
  add_routes_arg(parser, [])
  parser.set_defaults(fn=_launch_reaction)
  parser = sub.add_parser("launch-fly", help="today's planner flown from rest behind launch-reaction's launching leads, against the driver")
  add_routes_arg(parser, [])
  add_calibration_arg(parser)
  parser.set_defaults(fn=_launch_fly)
  parser = sub.add_parser("scorecard", help="driver vs planner over following, lead-caused decels/stops and launches, train vs held-out")
  add_routes_arg(parser, [])
  parser.add_argument("--holdout", type=float, default=SCORECARD_HOLDOUT, help="fraction of routes held out")
  parser.add_argument("--seed", type=int, default=0, help="split seed")
  add_calibration_arg(parser)
  parser.add_argument("--engine-coast", action="store_true", help="fly with the engine-coast planner (default off, the device's setting)")
  parser.add_argument("--plant", choices=("default", "fitted"), default="default", help="plant gain: the 1.0 point mass or the train-fitted table")
  parser.add_argument("--check", action="store_true", help="enforce the scorecard's regression thresholds and exit nonzero on a failure")
  parser.set_defaults(fn=_scorecard)


def register(sub):
  _register_lead_approach(sub)
  _register_manual(sub)
  commands = (
    ("planner-fidelity", _fidelity),
    ("brake-band", _band),
    ("long-smoothness", _smooth),
    ("long-events", _events),
    ("lead-ages", _lead_ages),
    ("brake-lamps", _lamps),
    ("curve-metrics", _curve_metrics),
    ("queue-stop", _queue_stop),
    ("crawl-stop", _crawl_stop),
    ("rolling-exits", _rolling_exits),
    ("longcontrol", _longcontrol),
    ("curve-episodes", _curve_episode_report),
  )
  for name, fn in commands:
    parser = sub.add_parser(name, help=fn.__name__)
    add_routes_arg(parser, ["longitudinal"])
    parser.set_defaults(fn=fn)
