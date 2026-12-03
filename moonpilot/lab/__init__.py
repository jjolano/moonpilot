"""moonpilot's offline lab: replay recorded drives through fork code and measure the result.

The replay numbers in moonpilot/docs and AGENTS.md come from runs like these. Each submodule here owns one
subsystem's extraction, replay and metrics and registers its subcommands; `python -m moonpilot.lab -h` lists them.

Inputs are rlogs under --root, one `<route>--<seg>/rlog.zst` per segment, pulled the way the log-analysis skill
does. Extracts in .cache/moonpilot-extract are a derived cache holding only what a replay reads: keep the rlogs,
they are what a new question re-extracts from.

Every replay runs the code as it is now. A replay that has a logged counterpart first runs the drive's own
configuration — the `Moonpilot*` params and commit its initData recorded — and prints the replay-vs-logged error
beside the metric, then varies one setting from that same configuration. A large error means the drive ran code
this replay does not reconstruct, not that the metric is wrong; read it before the metric.

Command-path evidence only: what is recorded (the wheel, the car's speed) is held as recorded, so a replay says
what the fork would have asked for, never how the car would have moved. Dev tooling; nothing on a device imports it.
"""
import argparse
import glob
import hashlib
import importlib
import os
import pkgutil
import subprocess
from functools import cache

import numpy as np

from opendbc.car.structs import car
from openpilot.cereal import messaging
from openpilot.common.realtime import DT_CTRL, DT_MDL
from openpilot.tools.lib.logreader import LogReader
from moonpilot.lab.routes import DEFAULT_ROOT as DEFAULT_ROOT
from moonpilot.lab.routes import expand as expand

DEFAULT_CACHE = ".cache/moonpilot-extract"
BURST_RISE, BURST_END, BURST_T = 0.4, 0.3, 1.0


def moving_mean(x: np.ndarray, n: int) -> np.ndarray:
  return np.convolve(x, np.ones(n) / n, mode="same")


def route_moving_mean(data: dict, n: int) -> np.ndarray:
  return np.concatenate([moving_mean(data["a"][data["route"] == r], n) for r in np.unique(data["route"])])


def p95_abs_err(replayed: np.ndarray, logged: np.ndarray, mask: np.ndarray) -> float:
  return float(np.percentile(np.abs(replayed[mask] - logged[mask]), 95)) if mask.any() else float("nan")


def manual_authority(long_active, cruise_enabled, drive_gear):
  return np.logical_not(long_active) & np.logical_not(cruise_enabled) & drive_gear


def segments(route: str, root: str = DEFAULT_ROOT) -> list[str]:
  """The route's rlogs in segment order."""
  paths = glob.glob(os.path.join(root, f"{route}--*", "rlog.zst"))
  if not paths:
    raise FileNotFoundError(f"no {route}--*/rlog.zst under {root}")
  return sorted(paths, key=lambda p: int(os.path.basename(os.path.dirname(p)).rsplit("--", 1)[1]))


def decode_car_params(payload: bytes):
  """Decode an extracted CarParams, including logs recorded before the mass normalization."""
  cp = messaging.log_from_bytes(payload, car.CarParams)
  if cp.deprecated.mass <= 0:
    return cp

  from openpilot.selfdrive.test.process_replay.migration import migrate_carParams

  event = messaging.new_message("carParams")
  event.carParams = cp
  [(_, migrated)], _, _ = migrate_carParams([(0, event.as_reader())])
  return migrated.carParams


def cached(route: str, name: str, version: int, root: str, build) -> dict[str, np.ndarray]:
  """`build(segment_paths)`'s arrays, cached per route, root, extract name and version; rebuilt when the segments on disk change."""
  segs = segments(route, root)
  names = [os.path.basename(os.path.dirname(s)) for s in segs]
  # The same route id under another root is another drive; the default root keeps the unsuffixed name, so the existing
  # extracts stay valid.
  where = "" if os.path.abspath(root) == os.path.abspath(DEFAULT_ROOT) else "." + hashlib.sha1(os.path.abspath(root).encode()).hexdigest()[:8]
  path = os.path.join(DEFAULT_CACHE, f"{route}.{name}.v{version}{where}.npz")
  if os.path.exists(path):
    d = dict(np.load(path))
    if d["segments"].tolist() == names:
      return d
  d = build(segs)
  d["segments"] = np.array(names)
  os.makedirs(DEFAULT_CACHE, exist_ok=True)
  tmp = f"{path}.{os.getpid()}.tmp.npz"  # a write cut short (a kill, a reboot) must never be read back as the cache
  np.savez(tmp, **d)
  os.replace(tmp, path)
  return d


@cache
def drive_config(route: str, root: str = DEFAULT_ROOT) -> tuple[str, dict[str, str]]:
  """(git commit, Moonpilot* params) as the drive's initData recorded them."""
  for m in LogReader(segments(route, root)[0]):
    if m.which() == "initData":
      params = {e.key: e.value.decode(errors="replace") for e in m.initData.params.entries if e.key.startswith("Moonpilot")}
      return m.initData.gitCommit, params
  raise ValueError(f"{route}: no initData")


def param_index(params: dict[str, str], key: str) -> int:
  """A choice or toggle param as the drive had it; absent or unreadable reads as 0, which is every row's off."""
  try:
    return int(params.get(key, "0"))
  except ValueError:
    return 0


@cache
def predates(commit: str, ref: str) -> bool:
  """True when `ref` is not in the drive's history, so the drive ran code from before that change."""
  code = subprocess.run(["git", "merge-base", "--is-ancestor", ref, commit], capture_output=True).returncode
  if code not in (0, 1):
    raise ValueError(f"commit {commit} is not in this checkout; fetch it to replay the drive's configuration")
  return code == 1


def runs(mask: np.ndarray) -> list[slice]:
  """The contiguous True stretches of a boolean mask."""
  edges = np.flatnonzero(np.diff(np.concatenate(([0], mask.astype(np.int8), [0]))))
  return [slice(a, b) for a, b in zip(edges[::2], edges[1::2], strict=True)]


def burst_starts(a: np.ndarray, mask: np.ndarray | None = None, dt: float = DT_MDL) -> list[int]:
  n = round(BURST_T / dt)
  out = []
  for run in runs(mask) if mask is not None else (slice(0, len(a)),):
    i = run.start
    while i < run.stop - n:
      if a[i + n] > BURST_END and a[i + n] - a[i] >= BURST_RISE:
        out.append(i)
        i += n
      else:
        i += 1
  return out


def reversals_per_s(x: np.ndarray, mask: np.ndarray, dt: float = DT_CTRL) -> float:
  """Direction changes of a command per second of masked time. A frame that holds still continues the last direction,
  so a held (hysteresis) output only counts the moves that reach the car."""
  count = 0
  for run in runs(mask):
    step = np.sign(np.diff(x[run]))
    step = step[step != 0]
    count += int(np.count_nonzero(step[1:] != step[:-1]))
  return count / max(mask.sum() * dt, dt)


def lag_s(ref: np.ndarray, x: np.ndarray, mask: np.ndarray, dt: float = DT_CTRL, max_lag: float = 0.5) -> float:
  """How far `x` trails `ref`: the shift minimizing their mean squared difference over frames masked at both ends,
  refined to below a frame by a parabola through the minimum."""
  cost = []
  for s in range(int(round(max_lag / dt)) + 1):
    both = mask[s:] & mask[:len(mask) - s]
    cost.append(np.mean((x[s:][both] - ref[:len(ref) - s][both]) ** 2))
  i = int(np.argmin(cost))
  if 0 < i < len(cost) - 1:
    a, b, c = cost[i - 1], cost[i], cost[i + 1]
    i += 0.5 * (a - c) / (a - 2 * b + c) if a - 2 * b + c > 0 else 0.0
  return i * dt





def main(argv: list[str] | None = None):
  parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
  parser.add_argument("--root", default=DEFAULT_ROOT, help="directory of <route>--<seg>/rlog.zst")
  sub = parser.add_subparsers(required=True)
  for info in pkgutil.iter_modules(__path__):
    if info.name.startswith("_"):
      continue
    module = importlib.import_module(f"{__name__}.{info.name}")
    if hasattr(module, "register"):
      module.register(sub)
  args = parser.parse_args(argv)
  args.fn(args)
