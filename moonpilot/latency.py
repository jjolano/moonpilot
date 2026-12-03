"""The fork's own estimate of the longitudinal chain's lag.

`moonpilot/longitudinal.py` compensates the actuator by predicting the ego and the leads forward to
`action_t`, and that has been `CP.longitudinalActuatorDelay + DT_MDL` — upstream's `0.15` for every
car without an override, marked `# TODO estimate car specific lag` (`opendbc/car/interfaces.py`).
Nothing measures it: upstream's carcontroller compensates the PCM's own slow response with a nested
PID, but the planner never learns the delay it plans against. This module measures it, on the one
signal pair the planner already has: the command it published and the acceleration the car delivered.

The identification math is upstream's, not a copy — `openpilot/selfdrive/locationd/lagd.py` already
solves exactly this problem for the *lateral* chain, always onroad, with a masked normalized
cross-correlation over a 60 s sliding window and a block average over the estimates that clear its
gates. So this is the same machinery (`Points`, `BlockAverage`, `masked_symmetric_moving_average`,
`LateralLagEstimator.actuator_delay`) driven by a different signal pair and its own gates, rather
than a second implementation of an FFT cross-correlation that would drift from it. `lagd` is not
edited: its thresholds (`MIN_NCC`, `MIN_CONFIDENCE`, `MAX_LAG_STD`, `SMOOTH_K`, `SMOOTH_SIGMA`) are
imported, not re-typed, so the two estimators cannot disagree about what a good estimate looks like.

Three things are this module's own:

- **The signals.** `expected` is the planner's published `a_target`, `actual` is `carState.aEgo`, so
  the lag measured is the whole chain from the command to the road — planner output, the fork's
  acceleration controller, the car's own longitudinal actuator. `aEgo` is the wheel-speed KF
  (`opendbc/car/interfaces.py`, gains 0.174 / 1.659 at DT_CTRL): 50 % of a step at 0.04 s and 90 % at
  0.08 s, i.e. at or below this ROI's floor, so a measured lag is the chain's and not the filter's to
  within one frame. The planner feeds the command it has just computed beside the `aEgo` of the same frame (co-timed),
  so the measured delay is the true command-to-response delay and `action_t = applied_delay + dt` is that delay plus one
  model period.
- **The ROI (0.05 … 0.60 s).** `lagd`'s floor is 0.15 s because a steering actuator is slower than
  this; `CP.longitudinalActuatorDelay` is 0.15 s *before* the controller and the car, so the floor
  moves down to one 20 Hz frame. The ceiling mirrors `lagd`'s `MAX_LAG`: past 0.6 s the planner's
  projection is longer than the horizon it makes decisions over.
- **The cadence, and what a block is.** The estimate runs every 5th frame (4 Hz), as `lagd` does —
  but `lagd`'s block is 100 accepted estimates, i.e. 25 s of them, against a lateral signal that only
  excites in corners. A longitudinal estimate should converge inside one drive, so a block here is
  5 s: `MOONPILOT_LAG_BLOCK_SIZE = 20` accepted estimates at that 4 Hz cadence. The block count and
  the number of blocks needed are upstream's, which puts the first usable estimate 25 s after the
  window fills (5 blocks of 5 s) and the ring at 250 s.
- **The window fill.** `Points` prefills its deque with zeros and `okay=False`, so `lagd`'s
  `points_enough` — `num_points >= okay_window_sec / dt`, against a deque that is always full — is
  true from the first frame, and the masked moving average returns NaN for the unfilled region, which
  an FFT turns into an all-NaN correlation. Here the window is required to be genuinely full first,
  and an estimate with a non-finite delay, correlation or confidence is dropped rather than fed to the
  block average, where a single NaN would poison the running mean for the life of the drive. Both are
  the conservative direction: no estimate is better than a wrong one.

`applied_delay()` is the consumer's entry point, and it may only ever *lengthen* the projection: the
maneuver suite and the stopping floor's bounds were validated at or above the stock value, so a
shorter projection is the direction that would need its own evidence. Unestimated, invalid, or a
measurement below the stock constant all give the stock constant, i.e. the planner this fork had
before any of this existed.

**What the corpus says, measured rather than assumed.** The offline corpus this fork already has
(`/home/coder/route-corpus`, 199 rlog segments off the car, read through the frozen `custom` worktree
whose cereal matches it) runs the estimator to `unestimated` everywhere — the intended outcome on a
corpus that cannot support the measurement — and the reason is *not* the excitation floor. Over 42,980
estimate attempts, **98.4 % were rejected on `num_okay`**: not enough valid samples inside one
window's worth of driving — the figure is from the run at the 60 s window the header's sizing sweep
then widened to 90 s, which changes nothing — because the corpus holds only ~2.4 min of engaged
longitudinal control in total. The
excitation-range gate bound nothing, and only 24 estimates were ever accepted against the 100 a first
trusted block needs. So the contingency to reach for is more engaged driving, never a lower
`MOONPILOT_LAG_RANGE`.

**Which is why the evidence count is persisted with the value, and not the value alone.** Replayed
per *drive* — the estimator spans log segments, and feeding it segment by segment would restart it
every minute — the two routes that carry engaged long control give the split above a shape: 3,688
attempts, of which **82 % lack valid samples**, 14 % fail the confidence gate and 4 % the NCC gate;
the attempts that clear both quality gates read 0.245 s (sd 0.016) and 0.350 s (sd 0.043), i.e. the
estimator is right where it can speak. What it cannot do is speak often enough: those drives reach
**1 block of the 5** a trusted mean needs, and a sweep of the sizing constants changes nothing —
window 40/90/120/180 s, valid gate 5/15/25 s, and speed gate 1/2/5 m/s all end at 0 trusted blocks,
best case 1. The gate is not mis-tuned, the evidence is thin. Carrying the count across drives is
therefore the one lever the data supports: a drive that earns a block adds it to what earlier drives
left, the mean is applied only once the blocks are there, and `MAX_LAG_STD` is what checks that the
blocks agree. `MoonpilotLongLagBlocks` is that count; a value written before the key existed was only
ever written when trusted, so a missing count reads as the needed one. `MoonpilotLongLagHistory` holds
the completed blocks themselves and is what a boot resumes (`persisted_blocks`, `restore_blocks`):
`BlockAverage.__init__` would tile the mean into every slot, flattening the history each boot and
zeroing the spread `MAX_LAG_STD` checks. The value and count stay beside it as a summary. Both consumers —
the planner and `modeld`'s `applied_long_delay` — derive the delay from the validated history, so an interrupted
write cannot make them disagree; the scalar is only the fallback for a store that never had a history. The history is
versioned, `{"version": 2, "blocks": [...]}`: version 1 paired the previous frame's command with this frame's `aEgo` and
so measured one model period less, and a legacy bare list (or the scalar) is migrated by `+DT_MDL` on read.

Two more numbers from the same run, both worth knowing before reading a device result. Where the
estimator did get to run it reported 0.33 to 0.40 s with NCC 0.965 to 0.986, and an independent high-pass
lag scan of the same data — which shares no machinery with `lagd` — peaks at 0.34 s (r 0.576 against
0.510 at zero lag, and ~0.01 against a shuffled command), so the chain is measurably slower than the
0.15 s this car's `carParams` actually carry. But the identification is soft: 99.8 % of the command's
variance in that corpus sits above a 2 s timescale, so the raw correlation is nearly flat across every
lag (0.970 at 0 s, 0.976 at 0.35 s) and the confidence gate lands exactly on its 0.700 threshold. A
sharp on-device number should not be expected; a lengthened projection, eventually, is.

**And one route replayed as a control, which settled the risk that mattered most.** The TOYOTA2
`process_replay` segment (`0982d79ebb0de295|2021-01-03--20-03-36--6`, a 2017 RAV4) fed through this
class ends `unestimated` with `valid_blocks == 0` and `applied_delay()` at the stock constant — the
outcome the plan predicted, but *not* for the reason it predicted. The plan expected the car's
longitudinal to be off; its `carParams` say `openpilotLongitudinalControl = True`, `longControlState`
is `pid` on **all 402** planner ticks, and the planner's own `lag_valid` gate admits every one. What
stops the estimate is the window: 402 ticks at 20 Hz is 20 s against `MOONPILOT_LAG_WINDOW_SEC`, so
the estimate step never even runs. The gate that answers "is the planner's command what moves the
car" is therefore *not* what this route exercised — the corpus sweep above is what does — and reading
a pass here as evidence for it would be reading the wrong mechanism.

The same replay does settle the one silent-death risk in this wiring: upstream reads
`sm['controlsState'].longControlState == LongCtrlState.off` and this module's caller reads
`== LongCtrlState.pid`, and a capnp enum read off a message is a `_DynamicEnum`, not the plain `int`
the schema member is — `int()` on it raises, which is why `moonpilot/longitudinal.py`'s personality
lookup is keyed by the raw value. Equality still holds across that boundary (**402/402** ticks
matched `pid` on a real message), so the gate is live on a car and not merely in the tests' plain-int
fakes. If it ever stops matching, the estimator goes quietly dead rather than wrong.
"""

import math
from typing import Any

import numpy as np

from openpilot.common.realtime import DT_MDL
from openpilot.selfdrive.locationd.lagd import (
  MAX_LAG_STD,
  MIN_CONFIDENCE,
  MIN_NCC,
  SMOOTH_K,
  SMOOTH_SIGMA,
  BlockAverage,
  LateralLagEstimator,
  Points,
  masked_symmetric_moving_average,
)

from moonpilot.features import LONGITUDINAL, in_force
from moonpilot.learned import completed_blocks, restore_blocks

MOONPILOT_LAG_KEY = "MoonpilotLongLag"  # the param the learned value persists in, as FLOAT
MOONPILOT_LAG_BLOCKS_KEY = "MoonpilotLongLagBlocks"  # its evidence, in blocks, as INT
MOONPILOT_LAG_HISTORY_KEY = "MoonpilotLongLagHistory"  # the completed blocks, oldest first: {"version": 2, "blocks": [...]}, as JSON
MOONPILOT_LAG_HISTORY_VERSION = 2  # co-timed pairing; older formats (a bare list, the scalar alone) read one DT_MDL short
MOONPILOT_LAG_MIN = 0.05  # s; ROI floor, one frame of the 20 Hz command
MOONPILOT_LAG_MAX = 0.60  # s; ROI ceiling
MOONPILOT_LAG_MIN_SPEED = 5.0  # m/s; below this the stopping ramp owns the command, not the policy
MOONPILOT_LAG_MAX_ABS_AEGO = 4.0  # m/s^2; sanity gate on the measurement itself
MOONPILOT_LAG_RANGE = 0.5  # m/s^2; excitation floor, mirrors lagd's MIN_LAT_ACCEL_RANGE
MOONPILOT_LAG_WINDOW_SEC = 90.0  # s of samples per correlation: lagd's 60 s, extended because the
# gate that decides whether an estimate is possible is the *valid-sample* count inside the window, and
# this car's engaged long control comes in ~60 s stretches (measured: at 60 s the best engaged route
# earns 0 blocks, at 90 s it earns 1). A longer window is how sparse engagement accumulates into one
# correlation; the quality gates (NCC, confidence, block spread) are untouched, and the estimates the
# two windows produce agree to 0.06 s.
MOONPILOT_LAG_MIN_OKAY_SEC = 25.0  # s of valid samples in the window before an estimate is used
MOONPILOT_LAG_RECOVERY_SEC = 2.0  # s of hold-off after an invalid frame, lagd's own buffer
MOONPILOT_LAG_BLOCK_SIZE = 20  # estimates per block: 5 s at the 4 Hz estimate cadence below
MOONPILOT_LAG_BLOCK_COUNT = 50  # blocks in the ring, 250 s of history
MOONPILOT_LAG_BLOCKS_NEEDED = 5  # blocks before the mean is trusted: 25 s of estimates
MOONPILOT_LAG_ESTIMATE_EVERY = 5  # frames between estimates, 4 Hz at DT_MDL, as lagd's `sm.frame % 5`
MOONPILOT_LAG_MODEL_REFRESH_FRAMES = 100  # frames between `modeld`'s re-reads of the persisted
# estimate, 5 s at 20 Hz: the planner persists a trusted value every 60 s, so the model's ask horizon
# follows within about a minute of the planner's projection without a message of its own.


def persisted_seed(params: Any) -> tuple[float, int] | None:
  """The persisted estimate as a seed: `(delay, evidence blocks)` when usable, else None."""
  seeded = params.get(MOONPILOT_LAG_KEY, return_default=True)
  if seeded is None or not math.isfinite(seeded) or seeded < MOONPILOT_LAG_MIN:
    return None
  seeded_blocks = params.get(MOONPILOT_LAG_BLOCKS_KEY, return_default=True)
  blocks = seeded_blocks if isinstance(seeded_blocks, int) else 0
  if blocks <= 0:
    blocks = MOONPILOT_LAG_BLOCKS_NEEDED
  return min(seeded, MOONPILOT_LAG_MAX), min(blocks, MOONPILOT_LAG_BLOCK_COUNT)


def validated_long_delay(blocks: list[float], estimate: float) -> float | None:
  """Return a learned delay only when its evidence is sufficient and internally consistent."""
  if len(blocks) < MOONPILOT_LAG_BLOCKS_NEEDED or not math.isfinite(estimate) or \
     not all(math.isfinite(block) for block in blocks) or float(np.std(blocks)) > MAX_LAG_STD:
    return None
  return min(MOONPILOT_LAG_MAX, max(MOONPILOT_LAG_MIN, estimate))


def _usable_blocks(blocks: Any, shift: float) -> list[float] | None:
  """A well-formed block list moved by `shift`, or None."""
  if isinstance(blocks, list) and 0 < len(blocks) < MOONPILOT_LAG_BLOCK_COUNT and \
     all(isinstance(b, (int, float)) and not isinstance(b, bool) and math.isfinite(b) and MOONPILOT_LAG_MIN <= b <= MOONPILOT_LAG_MAX for b in blocks):
    return [min(float(b) + shift, MOONPILOT_LAG_MAX) for b in blocks]
  return None


def persisted_blocks(params: Any) -> list[float]:
  """The blocks the planner and `modeld` resume: the persisted history when it is well-formed (a version-2 history as it
  is, a legacy bare list migrated by `+DT_MDL`), else the legacy scalar and count as that many equal blocks, migrated
  the same way — the formats read before the next persist writes a version-2 history."""
  history = params.get(MOONPILOT_LAG_HISTORY_KEY, return_default=True)
  if isinstance(history, dict):
    blocks = _usable_blocks(history.get("blocks") if history.get("version") == MOONPILOT_LAG_HISTORY_VERSION else None, 0.0)
  else:
    blocks = _usable_blocks(history, DT_MDL)
  if blocks is not None:
    return blocks
  seed = persisted_seed(params)
  return [] if seed is None else [min(seed[0] + DT_MDL, MOONPILOT_LAG_MAX)] * min(seed[1], MOONPILOT_LAG_BLOCK_COUNT - 1)


def applied_long_delay(CP, params: Any, smoothing: float = 0.0) -> float:
  """The model ask's horizon: the stock delay with the fork planner off, otherwise the validated learned delay the planner
  projects through (the persisted history's mean), never below stock, plus smoothing."""
  stock = float(CP.longitudinalActuatorDelay)
  blocks = persisted_blocks(params) if in_force(LONGITUDINAL, params, CP) else []
  delay = validated_long_delay(blocks, float(np.mean(blocks))) if blocks else None
  return (stock if delay is None else max(stock, delay)) + float(smoothing)


class LongLagEstimator:
  """Command -> delivered-accel delay, measured live. numpy only, and no messaging: the planner
  feeds it, so it needs neither a service nor a process of its own."""

  def __init__(self, CP, dt: float = DT_MDL):
    self.CP = CP
    self.dt = dt
    self.t = 0.0
    self.frame = 0
    self.last_invalid_t = -math.inf
    self.last_estimate_t = 0.0
    self.points = Points(int(MOONPILOT_LAG_WINDOW_SEC / self.dt))
    self.block_avg = BlockAverage(MOONPILOT_LAG_BLOCK_COUNT, MOONPILOT_LAG_BLOCK_SIZE, 0, 0.0)

  def restore(self, params: Any) -> None:
    """Restore the usable persisted history so its mean and spread govern both consumers."""
    restore_blocks(self.block_avg, persisted_blocks(params))

  def persist(self, params: Any) -> None:
    """The estimate, its count and the blocks themselves: a drive that earned one block hands it on, and the blocks are
    what keep the spread `MAX_LAG_STD` judges rather than one number tiled into every slot. The history goes first, as
    it is what both consumers read."""
    if self.valid_blocks <= 0:
      return
    params.put(MOONPILOT_LAG_HISTORY_KEY, {"version": MOONPILOT_LAG_HISTORY_VERSION, "blocks": [round(block, 4) for block in completed_blocks(self.block_avg)]})
    params.put(MOONPILOT_LAG_KEY, round(self.estimate, 3))
    params.put(MOONPILOT_LAG_BLOCKS_KEY, self.valid_blocks)

  def update(self, cmd: float, a_ego: float, valid: bool) -> None:
    """One frame. `valid` is the caller's judgment that the command is what is moving the car;
    the magnitude, finiteness and recovery gates are this module's."""
    a_ego = float(a_ego)
    cmd = float(cmd)
    okay = bool(valid) and math.isfinite(a_ego) and math.isfinite(cmd) and abs(a_ego) <= MOONPILOT_LAG_MAX_ABS_AEGO
    if not okay:
      self.last_invalid_t = self.t
    recovered = self.t - self.last_invalid_t >= MOONPILOT_LAG_RECOVERY_SEC
    self.points.update(self.t, cmd, a_ego, okay and recovered)

    if self.frame % MOONPILOT_LAG_ESTIMATE_EVERY == 0:
      self._update_estimate()
    self.frame += 1
    self.t += self.dt

  def _update_estimate(self) -> None:
    # The window has to be full of real samples: `Points` prefills with zeros, and a moving average
    # over an unfilled region is NaN, which the FFT below would spread over the whole correlation.
    if self.frame * self.dt < MOONPILOT_LAG_WINDOW_SEC:
      return

    times, cmd, a_ego, okay = self.points.get()
    is_valid = self.points.num_okay >= int(MOONPILOT_LAG_MIN_OKAY_SEC / self.dt)
    # Both signals have to move: a correlation of two constants has no peak to find. Measured on the samples the
    # correlation will use (`okay`, before smoothing): a masked spike is not excitation. Not the gate that ever binds on
    # the corpus — `num_okay` rejects 98.4 % of attempts and this one nothing — but the guard against a degenerate window.
    is_valid = is_valid and np.ptp(cmd[okay]) >= MOONPILOT_LAG_RANGE and np.ptp(a_ego[okay]) >= MOONPILOT_LAG_RANGE
    # Only estimate on data newer than the last accepted estimate, so the block average averages
    # estimates of different windows rather than the same one repeatedly.
    if self.last_estimate_t != 0.0 and times[0] <= self.last_estimate_t:
      new_values_start_idx = next(-i for i, t in enumerate(reversed(times)) if t <= self.last_estimate_t)
      is_valid = is_valid and not (new_values_start_idx == 0 or not np.any(okay[new_values_start_idx:]))

    cmd = masked_symmetric_moving_average(cmd, okay, SMOOTH_K, SMOOTH_SIGMA)
    a_ego = masked_symmetric_moving_average(a_ego, okay, SMOOTH_K, SMOOTH_SIGMA)

    delay, corr, confidence = LateralLagEstimator.actuator_delay(cmd, a_ego, okay, self.dt, MOONPILOT_LAG_MIN, MOONPILOT_LAG_MAX)
    # A NaN passes every `<` comparison below, so it is excluded here rather than by them.
    if not (np.isfinite(delay) and np.isfinite(corr) and np.isfinite(confidence)):
      return
    if corr < MIN_NCC or confidence < MIN_CONFIDENCE or not is_valid:
      return

    self.block_avg.update(float(delay))
    self.last_estimate_t = self.t

  def applied_delay(self) -> float:
    """What `action_t` must use. The live value can only lengthen the projection — see the module
    docstring — and every state but a trusted estimate is the stock constant."""
    if self.status != "estimated":
      return self.CP.longitudinalActuatorDelay
    return max(self.CP.longitudinalActuatorDelay, min(MOONPILOT_LAG_MAX, max(MOONPILOT_LAG_MIN, self.estimate)))

  @property
  def estimate(self) -> float:
    """The raw block mean, for logging and persisting. The stock constant while there is no mean."""
    valid_mean, _ = self.block_avg.get()[:2]
    return self.CP.longitudinalActuatorDelay if not math.isfinite(valid_mean) else float(valid_mean)

  @property
  def status(self) -> str:
    return "estimated" if validated_long_delay(completed_blocks(self.block_avg), self.estimate) is not None else "unestimated"

  @property
  def valid_blocks(self) -> int:
    return self.block_avg.valid_blocks
