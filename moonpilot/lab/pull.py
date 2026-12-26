"""Copy the car's drive logs to this PC before the car's own cleanup deletes them.

The car keeps drives only until space runs low, and its link drops within minutes of parking, so the copy resumes
where it stopped and takes the newest drive first. A drive the car has begun to delete is left to it, unless named: the
cleanup takes segments oldest first, so such a drive has a gap. Logs only: cameras are 15x the bytes. It runs while the car is
parked, since a copy during a drive would compete for the CPU and a metered link. Each copied drive's settings are
cached at once (`drive_config`), so a replay still knows them after its logs are gone from here too.
"""
import os
import re
import shutil
import subprocess
import time

from moonpilot.lab import drive_config

REMOTE = "/data/media/0/realdata"
SEGMENT = re.compile(r"([0-9a-f]{8}--[0-9a-f]{10})--(\d+)/?")  # skips the boot and crash logs beside the drives
SSH = ("ssh", "-o", "BatchMode=yes", "-o", "ConnectTimeout=8", "-o", "ServerAliveInterval=5")
MIN_FREE = 10e9  # bytes left alone on this disk
WATCH_S = 60.0


def newest_first(listing: str, wanted) -> list[str]:
  """The routes in a segment listing, newest first: the ones starting with any name in `wanted`, or without one every
  route that still has all its segments."""
  segments: dict[str, set[int]] = {}
  for line in listing.splitlines():
    if m := SEGMENT.fullmatch(line.strip()):
      segments.setdefault(m[1], set()).add(int(m[2]))
  return sorted((r for r, s in segments.items() if (r.startswith(tuple(wanted)) if wanted else len(s) == max(s) + 1)), reverse=True)


def pull(host: str, root: str, wanted=()) -> str:
  """One pass over the car's drives; what stopped it, or that everything is here."""
  listing = subprocess.run([*SSH, host, f'[ "$(cat /data/params/d/IsOffroad)" = 1 ] || exit 3; ls {REMOTE}'],
                           capture_output=True, text=True)
  if listing.returncode == 3:
    return "the car is not parked"
  if listing.returncode != 0:
    return "the car is unreachable"
  os.makedirs(root, exist_ok=True)
  routes = newest_first(listing.stdout, wanted)
  for route in routes:
    if shutil.disk_usage(root).free < MIN_FREE:
      return f"stopped at {route}: under {MIN_FREE / 1e9:.0f} GB free here"
    copy = subprocess.run(["rsync", "-a", "--partial", "--timeout=30", "-e", " ".join(SSH), "--out-format=%n", f"--include={route}--*/",
                           "--include=rlog.zst", "--include=qlog.zst", "--exclude=*", f"{host}:{REMOTE}/", f"{root}/"],
                          capture_output=True, text=True)
    copied = sum(line.endswith("log.zst") for line in copy.stdout.splitlines())
    if copied:
      print(f"{route}: {copied} logs copied", flush=True)
    if copy.returncode != 0:
      return f"the link dropped during {route}"
    try:
      drive_config(route, root)
    except (FileNotFoundError, ValueError) as error:
      print(f"{route}: settings not cached, {error}", flush=True)
  return f"all {len(routes)} drives to copy are here"


def _run(args):
  last = None
  while True:
    state = pull(args.host, args.root, args.routes)
    if state != last:
      print(state, flush=True)
    if not args.watch:
      return
    last = state
    time.sleep(WATCH_S)


def register(sub):
  p = sub.add_parser("pull", help="copy new drive logs off the parked car, newest first, resuming a dropped copy")
  p.add_argument("--host", default="moonpilot", help="ssh host of the car")
  p.add_argument("--routes", nargs="+", default=[], help="only drives starting with these names")
  p.add_argument("--watch", action="store_true", help="keep running and copy whenever the car is parked and reachable")
  p.set_defaults(fn=_run)
