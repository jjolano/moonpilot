"""Lateral replays: controlsd's request chain and the fork torque controller over recorded control frames.

  python -m moonpilot.lab torque   # MoonpilotSteerHysteresis: torque reversals per second (AGENTS.md, The lateral controller)
  python -m moonpilot.lab smooth   # MoonpilotPathSmooth: request lag behind the model's action (docs/curvature.md)
  python -m moonpilot.lab stick    # MoonpilotSteerFrictionRamp: command change, and the lurch's torque peak (AGENTS.md)
  python -m moonpilot.lab low-friction   # MoonpilotSteerLowSpeedFriction: stick reversals, command change, reversals (AGENTS.md)

`extract` is the shared lateral extract; other lab modules may read it.
"""
from types import SimpleNamespace
from typing import NamedTuple

import numpy as np

from opendbc.car.car_helpers import interfaces
from opendbc.car.vehicle_model import VehicleModel
from openpilot.common.realtime import DT_CTRL
from openpilot.selfdrive.modeld.constants import ModelConstants
from openpilot.tools.lib.logreader import LogReader

from moonpilot.curvature import MOONPILOT_PREVIEW_MIN_SPEED, PathSmooth, curvature_reference
from moonpilot.features import PATH_SMOOTH, STEER_DAMPING, STEER_FRICTION_RAMP, STEER_HYSTERESIS, STEER_LOW_SPEED_FRICTION, car_reason
from moonpilot.lab import DEFAULT_ROOT, cached, decode_car_params, drive_config, expand, lag_s, param_index, predates, reversals_per_s, runs
from moonpilot.lagd import applied_lat_delay
from moonpilot.latcontrol import MOONPILOT_FRICTION_RISE, MoonpilotLatControlTorque
from moonpilot.lab.routes import LURCH_EVENT, add_routes_arg

EXTRACT_VERSION = 2  # bump whenever _build() changes what it stores; v1's steer_limited paired the wrong frames
LANE_VERSION = 1
SMOOTH_IN_DELAY_UNTIL = "d8b15bd1b"  # before this commit controlsd added PathSmooth's tau to the controller's lat_delay


def _build(segs: list[str]) -> dict[str, np.ndarray]:
  n_t = ModelConstants.IDX_N
  rows: list[tuple] = []
  models: dict[str, list] = {k: [] for k in ("m_t", "m_action", "m_eof", "m_grid", "m_yaw", "m_yaw_rate", "m_valid")}
  latest: dict[str, tuple] = {}
  cp, sds_t, co_torque, steer_limited, prev_torque = b"", None, None, False, None
  for m in LogReader(segs, sort_by_time=True):
    w, t = m.which(), m.logMonoTime * 1e-9
    if w == "carParams":
      cp = m.carParams.as_builder().to_bytes()
    elif w == "carState":
      latest[w] = (m.carState.vEgo, m.carState.steeringAngleDeg, m.carState.steeringRateDeg, m.carState.steeringPressed)
    elif w == "vehicleParameters":
      vp = m.vehicleParameters
      latest[w] = (vp.angleOffsetDeg, vp.roll, vp.stiffnessFactor, vp.steerRatio)
    elif w == "lateralDelay":
      latest[w] = (m.lateralDelay.lateralDelay,)
    elif w == "lateralTorqueParameters":
      tp = m.lateralTorqueParameters
      latest[w] = (m.valid and tp.useParams, tp.latAccelFactorFiltered, tp.latAccelOffsetFiltered, tp.frictionCoefficientFiltered)
    elif w == "selfdriveState":
      sds_t = t
    elif w == "carOutput":
      co_torque = m.carOutput.actuatorsOutput.torque
    elif w == "modelV2":
      mv = m.modelV2
      grid, yaw, rate = list(mv.orientation.t), list(mv.orientation.z), list(mv.orientationRate.z)
      ok = m.valid and len(grid) == len(yaw) == len(rate) == n_t and grid == list(mv.orientationRate.t)
      for k, v in (("m_t", t), ("m_action", mv.action.desiredCurvature), ("m_eof", mv.timestampEof * 1e-9), ("m_valid", ok),
                   ("m_grid", grid if ok else [0.0] * n_t), ("m_yaw", yaw if ok else [0.0] * n_t), ("m_yaw_rate", rate if ok else [0.0] * n_t)):
        models[k].append(v)
    elif w == "carControl":
      cc = m.carControl
      if sds_t is not None and models["m_t"] and all(k in latest for k in ("carState", "vehicleParameters", "lateralDelay", "lateralTorqueParameters")):
        rows.append((t, sds_t, len(models["m_t"]) - 1, cc.latActive, cc.actuators.curvature, cc.actuators.torque, steer_limited,
                     *latest["carState"], *latest["vehicleParameters"], *latest["lateralDelay"], *latest["lateralTorqueParameters"]))
      # controlsd judges the frame it just published against the newest carOutput, and the next frame reads the verdict.
      prev_torque = cc.actuators.torque
      if co_torque is not None:
        steer_limited = abs(prev_torque - co_torque) > 1e-2

  if not rows or not cp:
    raise ValueError("no complete control frames or no carParams")
  cols = np.array(rows, dtype=float).T
  keys = ("t", "now", "model_idx", "lat_active", "curvature", "torque", "steer_limited", "v_ego", "angle", "rate", "pressed",
          "angle_offset", "roll", "stiffness", "steer_ratio", "lat_delay", "tp_ok", "tp_factor", "tp_offset", "tp_friction")
  d = dict(zip(keys, cols, strict=True))
  d["model_idx"] = d["model_idx"].astype(int)
  for k in ("lat_active", "steer_limited", "pressed", "tp_ok"):
    d[k] = d[k].astype(bool)
  d.update({k: np.array(v, dtype=bool if k == "m_valid" else float) for k, v in models.items()})
  d["cp"] = np.frombuffer(cp, dtype=np.uint8)
  return d


def extract(route: str, root: str = DEFAULT_ROOT) -> dict[str, np.ndarray]:
  """One row per carControl frame, holding the newest of every input controlsd had when it published that frame,
  plus every modelV2's action and path (`model_idx` maps a frame to the model it held)."""
  return cached(route, "lateral", EXTRACT_VERSION, root, _build)


class TorqueConfig(NamedTuple):
  hysteresis: float = 0.0
  damping_t: float = 0.0
  delay_offset: float = 0.0  # s added to the logged lateralDelay
  friction_rise: float = 0.0  # MoonpilotSteerFrictionRamp: m/s^2 per second, 0 = no ramp
  low_speed_friction: bool = False  # MoonpilotSteerLowSpeedFriction


def as_driven(route: str, root: str = DEFAULT_ROOT) -> TorqueConfig:
  """replay_torque's settings as the drive had them, from its initData params and commit.
  Ceiling: a marketplace model's LAT_SMOOTH_SECONDS is not reconstructed (the bundled model's is 0)."""
  commit, params = drive_config(route, root)
  tau = PATH_SMOOTH.at(param_index(params, PATH_SMOOTH.key))
  return TorqueConfig(
    hysteresis=STEER_HYSTERESIS.at(param_index(params, STEER_HYSTERESIS.key)),
    damping_t=STEER_DAMPING.at(param_index(params, STEER_DAMPING.key)),
    delay_offset=tau if predates(commit, SMOOTH_IN_DELAY_UNTIL) else 0.0,
    friction_rise=MOONPILOT_FRICTION_RISE if param_index(params, STEER_FRICTION_RAMP.key) else 0.0,
    low_speed_friction=bool(param_index(params, STEER_LOW_SPEED_FRICTION.key)),
  )


def replay_torque(d: dict[str, np.ndarray], cfg: TorqueConfig, lac_out: list | None = None) -> np.ndarray:
  """The fork torque controller's output per frame (carControl's sign), driven the way controlsd drives it.
  Pass `lac_out` to collect each frame's torque log."""
  CP = decode_car_params(d["cp"].tobytes())
  damping_t = cfg.damping_t if car_reason(STEER_DAMPING, CP) is None else 0.0  # as `moonpilot_latcontrol`: D needs a signed rate sensor
  lac = MoonpilotLatControlTorque(CP, interfaces[CP.carFingerprint](CP), DT_CTRL, cfg.hysteresis, damping_t, cfg.friction_rise,
                                  cfg.low_speed_friction)
  VM = VehicleModel(CP)
  out = np.zeros(len(d["t"]))
  for k in range(len(out)):
    VM.update_params(max(d["stiffness"][k], 0.1), max(d["steer_ratio"][k], 0.1))
    if d["tp_ok"][k]:
      lac.update_torque_parameters(float(d["tp_factor"][k]), float(d["tp_offset"][k]), float(d["tp_friction"][k]))
    active = bool(d["lat_active"][k])
    if not active:
      lac.reset()
    CS = SimpleNamespace(vEgo=d["v_ego"][k], steeringAngleDeg=d["angle"][k], steeringRateDeg=d["rate"][k], steeringPressed=bool(d["pressed"][k]))
    lp = SimpleNamespace(angleOffsetDeg=d["angle_offset"][k], roll=d["roll"][k])
    out[k], _, torque_log = lac.update(active, CS, VM, lp, bool(d["steer_limited"][k]), float(d["curvature"][k]), False,
                                       applied_lat_delay(float(d["lat_delay"][k])) + cfg.delay_offset)
    if lac_out is not None:
      lac_out.append(torque_log)
  return out


def fidelity(d: dict[str, np.ndarray], torque: np.ndarray) -> float:
  """p99 |replayed - logged| torque over steering frames."""
  return float(np.percentile(np.abs(torque - d["torque"])[d["lat_active"]], 99))


def action(d: dict[str, np.ndarray]) -> np.ndarray:
  """modelV2.action.desiredCurvature as controlsd held it at each frame."""
  return d["m_action"][d["model_idx"]]


def model_at(d: dict[str, np.ndarray], i: int) -> SimpleNamespace:
  """The fields of model `i` that moonpilot.curvature reads, shaped like a modelV2 reader."""
  return SimpleNamespace(timestampEof=d["m_eof"][i] * 1e9, orientation=SimpleNamespace(z=d["m_yaw"][i], t=d["m_grid"][i]),
                         orientationRate=SimpleNamespace(z=d["m_yaw_rate"][i], t=d["m_grid"][i]))


def reference_at(d: dict[str, np.ndarray], k: int, i: int, request: float, *, lookahead=None, lead: float = 0.0) -> float:
  return curvature_reference(model_at(d, i), request, v_ego=float(d["v_ego"][k]), lat_delay=applied_lat_delay(float(d["lat_delay"][k])),
                             model_recv_time=float(d["m_t"][i]), now=float(d["now"][k]), model_valid=bool(d["m_valid"][i]),
                             lookahead=lookahead, lead=lead)


def replay_smooth(d: dict[str, np.ndarray], tau: float, lead: bool) -> np.ndarray:
  """The curvature request after MoonpilotPathSmooth at `tau`, with or without the reference's lead of `tau`."""
  request = action(d)
  if tau == 0.0:
    return request
  smooth, out = PathSmooth(tau), np.zeros(len(request))
  for k, i in enumerate(d["model_idx"]):
    active, u = bool(d["lat_active"][k]), float(request[k])
    if lead and active:
      u = reference_at(d, k, i, u, lead=tau)
    out[k] = smooth.update(u, active)
  return out


def _torque(args):
  for route in expand(args.routes, args.root):
    d, cfg = extract(route, args.root), as_driven(route, args.root)
    active = d["lat_active"]
    err = fidelity(d, replay_torque(d, cfg))
    print(f"{route}: {active.sum() * DT_CTRL:.0f} s steering, as driven {cfg}, replay vs logged p99 |err| {err:.4f}, "
          + f"logged {reversals_per_s(d['torque'], active):.1f} reversals/s")
    for h in STEER_HYSTERESIS.values:
      print(f"  hysteresis {h * 100:.1f}%: {reversals_per_s(replay_torque(d, cfg._replace(hysteresis=h)), active):5.1f} reversals/s")


def _smooth(args):
  pad = int(round(0.5 / DT_CTRL)) + 1  # keeps the lag search from pairing frames across two routes
  parts: dict[str, list[np.ndarray]] = {}
  for route in expand(args.routes, args.root):
    d = extract(route, args.root)
    series = {"mask": d["lat_active"] & (d["v_ego"] > MOONPILOT_PREVIEW_MIN_SPEED), "action": action(d)}
    for tau in PATH_SMOOTH.values[1:]:
      series[f"{tau} no lead"] = replay_smooth(d, tau, lead=False)
      series[f"{tau} lead"] = replay_smooth(d, tau, lead=True)
    for k, v in series.items():
      parts.setdefault(k, []).extend((v, np.zeros(pad, dtype=v.dtype)))
  s = {k: np.concatenate(v) for k, v in parts.items()}
  print(f"{s['mask'].sum() * DT_CTRL:.0f} s steering above {MOONPILOT_PREVIEW_MIN_SPEED:.0f} m/s; lag behind the model's action:")
  for tau in PATH_SMOOTH.values[1:]:
    no_lead, led = (lag_s(s["action"], s[f"{tau} {k}"], s["mask"]) * 1e3 for k in ("no lead", "lead"))
    print(f"  tau {tau:.2f} s: {no_lead:4.0f} ms no lead, {led:4.0f} ms lead tau")


def _stick_route(job):
  route, root, rises = job
  try:
    d, cfg = extract(route, root), as_driven(route, root)
  except (FileNotFoundError, ValueError) as e:
    return route, None, str(e)
  base = replay_torque(d, cfg._replace(friction_rise=0.0))
  return route, {"t": d["t"], "mask": d["lat_active"] & ~d["pressed"] & (d["v_ego"] > 10.0), "base": base,
                 "arms": {r: replay_torque(d, cfg._replace(friction_rise=r)) for r in rises}}, None


def _stick(args):
  """MoonpilotSteerFrictionRamp over engaged driving above 10 m/s: how much of the command the ramp changes and how often,
  and the torque peak and swing through route 0000046b's lurch. Command-path evidence only: whether the wheel stops
  snapping is a drive's answer, because the replay holds the recorded wheel."""
  from concurrent.futures import ProcessPoolExecutor
  with ProcessPoolExecutor(3) as pool:
    results = list(pool.map(_stick_route, [(r, args.root, tuple(args.rise)) for r in expand(args.routes, args.root)]))
  done = [(route, r) for route, r, _ in results if r is not None]
  for route, _, err in results:
    if err is not None:
      print(f"{route}: skipped, {err}")
  print(f"{len(done)} drives, {sum(r['mask'].sum() for _, r in done) * DT_CTRL / 60:.0f} min steering above 10 m/s; "
        + "command change against no ramp, |delta| torque:")
  for rise in args.rise:
    dd = np.concatenate([np.abs(r["arms"][rise] - r["base"])[r["mask"]] for _, r in done])
    print(f"  rise {rise}: >0.02 {np.mean(dd > 0.02) * 100:5.2f}%  >0.05 {np.mean(dd > 0.05) * 100:5.2f}%  >0.10 {np.mean(dd > 0.10) * 100:5.2f}%  "
          + f"p99 {np.percentile(dd, 99):.3f}")
  route, lo, hi = LURCH_EVENT
  event = next((r for name, r in done if name == route), None)
  if event is not None:
    w = (event["t"] >= lo) & (event["t"] <= hi)
    print(f"\n{route}, the lurch (route 640-644 s), command peak / min / swing:")
    for name, series in (("no ramp", event["base"]), *((f"rise {r}", event["arms"][r]) for r in args.rise)):
      tq = series[w]
      print(f"  {name:9s} {tq.max():+.3f} / {tq.min():+.3f} / {tq.max() - tq.min():.3f}")


def _stick_reversals(d: dict[str, np.ndarray], lo: float, hi: float, look: int = 15, lag: int = 5) -> list[float]:
  """Hands-off steering at lo-hi m/s: each time the wheel stops for 0.2-3 s and then moves the other way, the command's
  change toward the new direction, from `lag` frames before the last moving frame to `lag` before the first. Moving is
  3 deg/s of the smoothed angle's rate, stopped under 1 deg/s."""
  ok = d["lat_active"] & ~d["pressed"] & (d["v_ego"] >= lo) & (d["v_ego"] < hi)
  rate = np.gradient(np.convolve(d["angle"], np.ones(5) / 5, mode="same"), d["t"])
  out = []
  for sl in runs((np.abs(rate) < 1.0) & ok):
    i, j = sl.start, sl.stop
    if not 0.2 <= (j - i) * DT_CTRL <= 3.0 or i < look + lag or j + look >= len(rate) or not ok[i - look:j + look].all():
      continue
    before, after = np.flatnonzero(np.abs(rate[i - look:i]) >= 3.0), np.flatnonzero(np.abs(rate[j:j + look]) >= 3.0)
    if len(before) and len(after):
      a, b = i - look + before[-1], j + after[0]
      if np.sign(rate[a]) != np.sign(rate[b]):
        out.append(float((d["torque"][b - lag] - d["torque"][a - lag]) * np.sign(rate[b])))
  return out


def _low_friction_route(job):
  route, root = job
  try:
    d, cfg = extract(route, root), as_driven(route, root)
  except (FileNotFoundError, ValueError) as e:
    return route, None, str(e)
  if not d["lat_active"].any():
    return route, None, "no steering"
  arms = {on: replay_torque(d, cfg._replace(low_speed_friction=on)) for on in (False, True)}
  return route, {"d": {k: d[k] for k in ("lat_active", "pressed", "v_ego")}, "arms": arms,
                 "fidelity": fidelity(d, arms[cfg.low_speed_friction]),
                 "reversals": {band: _stick_reversals(d, *band) for band in ((3.0, 8.0), (8.0, 17.0))}}, None


def _low_friction(args):
  """MoonpilotSteerLowSpeedFriction: the command swing that turns a stuck wheel back on the recorded drives, then each
  drive replayed with the toggle off and on. Command-path evidence only: the replay holds the recorded wheel, so whether
  the weave falls, or the wheel gets busier, is a drive's answer."""
  from concurrent.futures import ProcessPoolExecutor
  with ProcessPoolExecutor(3) as pool:
    results = list(pool.map(_low_friction_route, [(r, args.root) for r in expand(args.routes, args.root)]))
  done = [(route, r) for route, r, _ in results if r is not None]
  for route, _, err in results:
    if err is not None:
      print(f"{route}: skipped, {err}")
  print(f"{len(done)} drives, replay vs logged p99 |err| median {np.median([r['fidelity'] for _, r in done]):.4f}")
  for band in ((3.0, 8.0), (8.0, 17.0)):
    swing = np.concatenate([r["reversals"][band] for _, r in done])
    if len(swing):
      print(f"turning a stuck wheel back at {band[0]:.0f}-{band[1]:.0f} m/s: command swing median {np.median(swing):.3f} "
            + f"(IQR {np.percentile(swing, 25):.3f}-{np.percentile(swing, 75):.3f}, n={len(swing)})")
  for lo, hi in ((3.0, 10.0), (10.0, 20.0), (20.0, 40.0)):
    masks = [r["d"]["lat_active"] & ~r["d"]["pressed"] & (r["d"]["v_ego"] >= lo) & (r["d"]["v_ego"] < hi) for _, r in done]
    minutes = sum(m.sum() for m in masks) * DT_CTRL / 60
    if not minutes:
      continue
    delta = np.concatenate([np.abs(r["arms"][True] - r["arms"][False])[m] for (_, r), m in zip(done, masks, strict=True)])
    rev = {on: np.mean([reversals_per_s(r["arms"][on], m) for (_, r), m in zip(done, masks, strict=True) if m.any()]) for on in (False, True)}
    print(f"  {lo:.0f}-{hi:.0f} m/s ({minutes:.0f} min hands-off): command changed >0.02 on {np.mean(delta > 0.02) * 100:5.2f}%, "
          + f">0.05 on {np.mean(delta > 0.05) * 100:5.2f}% (p99 {np.percentile(delta, 99):.3f}); "
          + f"torque reversals {rev[False]:.1f} -> {rev[True]:.1f} per s")


def _lane_build(segs: list[str]) -> dict[str, np.ndarray]:
  """Per modelV2: the ego lane's center and width from laneLines 1/2 at x = 0 (y right-positive, so a positive center is
  the ego left of it), the weaker line's prob, the path's curvature, speed, and who steered."""
  rows, lat, cs = [], False, (0.0, False)
  for m in LogReader(segs, sort_by_time=True):
    w = m.which()
    if w == "carControl":
      lat = m.carControl.latActive
    elif w == "carState":
      cs = (m.carState.vEgo, m.carState.steeringPressed)
    elif w == "modelV2" and len(m.modelV2.laneLines) == 4 and len(m.modelV2.laneLineProbs) == 4:
      mv = m.modelV2
      left, right = mv.laneLines[1].y[0], mv.laneLines[2].y[0]
      rows.append((m.logMonoTime * 1e-9, lat, cs[1], cs[0], 0.5 * (left + right), right - left, min(mv.laneLineProbs[1], mv.laneLineProbs[2]),
                   mv.action.desiredCurvature))
  keys = ("t", "lat", "pressed", "v", "center", "width", "prob", "curv")
  return {k: np.asarray(c, dtype=float) for k, c in zip(keys, zip(*rows, strict=True), strict=True)}


def _lane_position(args):
  """Where in the lane the car sits, openpilot steering (hands off) against the driver, on well-seen lanes above 8 m/s:
  offset left of the lane center on straights, and toward the inside of curves (by the path's lateral accel), left and
  right turns apart: the camera mount's own offset adds to one direction's inside and takes from the other's."""
  parts = []
  for r in expand(args.routes, args.root):
    try:
      parts.append(cached(r, "lanes", LANE_VERSION, args.root, _lane_build))
    except FileNotFoundError as e:
      print(f"{r}: skipped, {e}")
  d = {k: np.concatenate([p[k] for p in parts]) for k in parts[0]}
  seen = (d["v"] > 8.0) & (d["prob"] > 0.7) & (d["width"] > 2.8) & (d["width"] < 4.5)
  who = {"openpilot": seen & (d["lat"] > 0) & (d["pressed"] == 0), "driver": seen & (d["lat"] == 0)}
  a_lat = d["curv"] * d["v"] ** 2
  inside = -d["center"] * np.sign(d["curv"])  # desiredCurvature is positive to the right (y right, z down): the inside is right
  q = lambda x: f"{np.median(x):+.2f} (p10 {np.percentile(x, 10):+.2f}, p90 {np.percentile(x, 90):+.2f}, n {x.size})" if x.size else "n/a"  # noqa: E731
  for name, m in who.items():
    print(f"{name}: {m.sum() * 0.05 / 60:.0f} min on well-seen lanes")
    for lo, hi in ((8.0, 15.0), (15.0, 25.0), (25.0, 45.0)):
      band = m & (d["v"] >= lo) & (d["v"] < hi)
      print(f"  {lo:.0f}-{hi:.0f} m/s straight (|a_lat| < 0.3): left of center {q(d['center'][band & (np.abs(a_lat) < 0.3)])}")
    for lo, hi in ((0.5, 1.0), (1.0, 2.0), (2.0, 10.0)):
      for side, s in (("left", -1.0), ("right", 1.0)):
        band = m & (np.abs(a_lat) >= lo) & (np.abs(a_lat) < hi) & (np.sign(d["curv"]) == s)
        print(f"  {side:5s} curve {lo:.1f}-{hi:.1f} m/s^2: toward the inside {q(inside[band])}")


def register(sub):
  for name, fn, default, help_text in (
    ("torque", _torque, "hysteresis", "MoonpilotSteerHysteresis: torque reversals per second"),
    ("smooth", _smooth, "smooth", "MoonpilotPathSmooth: request lag behind the model's action"),
    ("stick", _stick, "stick", "MoonpilotSteerFrictionRamp: command change and the lurch's torque peak"),
    ("low-friction", _low_friction, "low-friction", "MoonpilotSteerLowSpeedFriction: stick reversals, command change and torque reversals"),
    ("lane-position", _lane_position, "lanes", "where in the lane the car sits: openpilot steering against the driver"),
  ):
    p = sub.add_parser(name, help=help_text, description=help_text)
    add_routes_arg(p, [default])
    if name == "stick":
      p.add_argument("--rise", nargs="+", type=float, default=[MOONPILOT_FRICTION_RISE], help="friction rise, m/s^2 per second")
    p.set_defaults(fn=fn)
