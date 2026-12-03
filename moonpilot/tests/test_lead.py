import unittest
from itertools import pairwise

import numpy as np
from openpilot.common.filter_simple import FirstOrderFilter
from openpilot.common.realtime import DT_MDL
from openpilot.cereal import messaging
from openpilot.selfdrive.controls.lib.longitudinal_mpc_lib.long_mpc import LEAD_DANGER_FACTOR
from openpilot.selfdrive.controls.lib.longitudinal_planner import LongitudinalPlanner
from openpilot.selfdrive.modeld.constants import ModelConstants
from opendbc.car.honda.interface import CarInterface
from opendbc.car.honda.values import CAR
from moonpilot.lead import (
  MOONPILOT_INPATH_GRID,
  MOONPILOT_INPATH_RC,
  MOONPILOT_LEAD_ACCEL_MIN_SAMPLES,
  MOONPILOT_LEAD_ACCEL_FAST_STREAK,
  MOONPILOT_LEAD_ACCEL_TAU,
  MOONPILOT_LEAD_ACCEL_WINDOW,
  MOONPILOT_LEAD_PROB_GATE,
  MOONPILOT_LEAD_PROB_RC,
  MOONPILOT_LEAD_SAME_CAR_GAP,
  MOONPILOT_LEAD_SPEED_JUMP,
  MOONPILOT_MIN_Y_STD,
  MOONPILOT_OUT_OF_PATH_DANGER,
  MOONPILOT_PATH_HALF_WIDTH,
  MOONPILOT_RADAR_TO_CAMERA,
  MOONPILOT_INPATH_YSTD_FLOOR,
  LeadAccelEstimator,
  lead_danger_factor,
  lead_in_path,
  lead_in_path_prob,
  lead_yaw_rel,
  normalize_lead,
  LeadSlot,
  nearest_lead_in_path,
)
from moonpilot.longitudinal import MOONPILOT_OUT_OF_PATH_ENTER, MOONPILOT_OUT_OF_PATH_LEAVE
from moonpilot.tests.fakes import params
from moonpilot.tests.harness import SubMaster, inputs, lead, slot


STRAIGHT_PATH_X = list(np.linspace(0.0, 60.0, 33))
STRAIGHT_PATH_Y = [0.0] * 33

# A model-style lead: 6 samples, 2 s apart, drifting laterally.
LEAD_T = ModelConstants.LEAD_T_IDXS


class ModelLead:
  def __init__(self, x, y, v=None, y_std=None, prob=0.9):
    n = len(x)
    self.t = list(LEAD_T[:n])
    self.x = list(x)
    self.y = list(y)
    self.v = list(v if v is not None else [10.0] * n)
    self.a = [0.0] * n
    self.xStd = [1.0] * n
    self.yStd = list(y_std if y_std is not None else [0.2] * n)
    self.vStd = [1.0] * n
    self.aStd = [1.0] * n
    self.prob = prob
    self.probTime = 0.0


class FusedLead:
  def __init__(self, d_rel, y_rel, v_lead=10.0, a_lead=0.0, present=True, radar=False, model_prob=0.9, a_lead_tau=1.5, track_id=0):
    self.dRel = d_rel
    self.yRel = y_rel
    self.vLead = v_lead
    self.aLeadK = a_lead
    self.present = present
    self.radar = radar
    self.modelProb = model_prob
    self.aLeadTau = a_lead_tau
    self.radarTrackId = track_id





def _filter(x0=1.0):
  return FirstOrderFilter(x0, MOONPILOT_INPATH_RC, DT_MDL)


def _prob_filter(x0=1.0):
  """The gate's own filter (radard's shape), separate from the inPath one."""
  return FirstOrderFilter(x0, MOONPILOT_LEAD_PROB_RC, DT_MDL)


class TestRadardMirrors(unittest.TestCase):
  """Every constant lead.py mirrors instead of importing, pinned to the radard line it copies.

  The reason to mirror rather than import is that `radard.py` pulls messaging and opendbc while this
  module is on plannerd's and both renderers' import path — but that only holds if drift fails
  loudly. `_LEAD_ACCEL_TAU` has a module-level constant in radard to compare against; the filter's
  time constant and the reset threshold are inline literals there (`radard.py:55,76`), so nothing can
  be asserted about them and the estimator's docstring is the only record.
  """

  def test_radar_to_camera_matches_radard(self):
    # upstream changing radard's value must fail here rather than silently shifting published x
    from openpilot.selfdrive.controls.radard import RADAR_TO_CAMERA

    self.assertEqual(MOONPILOT_RADAR_TO_CAMERA, RADAR_TO_CAMERA)

  def test_lead_accel_tau_matches_radard(self):
    from openpilot.selfdrive.controls.radard import _LEAD_ACCEL_TAU

    self.assertEqual(MOONPILOT_LEAD_ACCEL_TAU, _LEAD_ACCEL_TAU)


class TestLeadAccelEstimator(unittest.TestCase):
  """The estimator that replaced radard's `aLeadK` as the planner's lead accel.

  Every case feeds a constant-accel speed history with `aLeadK = 0.0` (or a sentinel), so a return
  that reads the field instead of the window cannot pass.
  """

  @staticmethod
  def _feed(estimator, v0=20.0, a=-3.0, frames=MOONPILOT_LEAD_ACCEL_WINDOW, a_lead=0.0, track_id=0, present=True, radar=True, d_rel=35.0, y_rel=0.0):
    """Feed `frames` samples of v = v0 + a*i*DT_MDL, oldest first; returns the last (accel, tau)."""
    out = None
    for i in range(frames):
      out = estimator.update(FusedLead(d_rel, y_rel, v_lead=v0 + a * i * DT_MDL, a_lead=a_lead, present=present, radar=radar, track_id=track_id))
    return out

  @classmethod
  def _accel(cls, *args, **kwargs):
    """Just the accel, for the cases whose subject is the slope rather than the decay."""
    return cls._feed(*args, **kwargs)[0]

  def test_a_braking_lead_is_recognized_within_the_window(self):
    """The whole point: a -3 m/s^2 ramp reads as -3 m/s^2 after three frames, where radard's filter
    is at -0.12 m/s^2 on that same frame and needs 1.2 s to reach 90 % of it."""
    self.assertAlmostEqual(self._accel(LeadAccelEstimator(), frames=MOONPILOT_LEAD_ACCEL_WINDOW), -3.0, delta=0.01)
    self.assertLess(self._accel(LeadAccelEstimator(), frames=MOONPILOT_LEAD_ACCEL_MIN_SAMPLES), -2.0)

  @staticmethod
  def _step_times(bare_window=False):
    """Settled follow, then a step onto -3.5 m/s^2 at frame 0 of the second loop. Times are measured
    from that frame; `bare_window` is the same estimator with the onset window made inert, which is
    the arm this change is measured against."""
    estimator = LeadAccelEstimator(fast_streak=10**9 if bare_window else MOONPILOT_LEAD_ACCEL_FAST_STREAK)
    hit = {}
    for _ in range(30):
      estimator.update(FusedLead(35.0, 0.0, v_lead=20.0, radar=True))
    for k in range(15):
      a_lead, _ = estimator.update(FusedLead(35.0, 0.0, v_lead=20.0 - 3.5 * k * DT_MDL, radar=True))
      for threshold in (-2.0, -3.0):
        if threshold not in hit and a_lead <= threshold:
          hit[threshold] = k * DT_MDL
    return hit

  def test_the_onset_window_reads_a_brake_before_the_full_window_does(self):
    """The bias the onset window exists for: after a step the fifteen-sample slope is still half
    pre-onset samples, so it needs 0.40 s to pass -2.0 m/s^2 and 0.55 s to pass -3.0, where the
    newest three samples have it once their streak is held — 0.20 s at four frames. Both arms are
    asserted, so a change that made the bare window slower would fail here too. The planner's command
    does not see the difference (a -3.5 brake from a settled follow draws the same 0.30 / 0.55 / 0.90 s
    either way); the published plan's tail and the FCW, which read `a_lead` directly, do."""
    with_window = self._step_times()
    bare = self._step_times(bare_window=True)

    self.assertLessEqual(with_window[-2.0], 0.20)
    self.assertLessEqual(with_window[-3.0], 0.20)
    self.assertLessEqual(bare[-2.0], 0.40)
    self.assertLessEqual(bare[-3.0], 0.55)
    for threshold in (-2.0, -3.0):
      self.assertLess(with_window[threshold], bare[threshold], f"the onset window did not beat the bare window at {threshold}")

  def test_the_onset_window_can_only_deepen_the_estimate(self):
    """The property the policy rests on. `moonpilot/longitudinal.py` only ever uses `a_lead` to add
    braking (`min(a_lead, 0.0)` in the preview, and the stopping floor keys off the resulting closing
    rate), so a deeper estimate is more braking and a shallower one is less — which makes "may only
    deepen" the direction that cannot cost safety. It is also rare on a signal with no real onset:
    22 of 600 frames of a 0.05 m/s random walk on the fifteen-sample window, the deepest of them 2.12 m/s^2.
    """
    rng = np.random.default_rng(0)
    v = 20.0 + np.cumsum(rng.normal(0.0, 0.05, 600))
    series = []
    for streak in (MOONPILOT_LEAD_ACCEL_FAST_STREAK, 10**9):
      estimator = LeadAccelEstimator(fast_streak=streak)
      series.append(np.array([estimator.update(FusedLead(35.0, 0.0, v_lead=float(x), radar=True))[0] for x in v]))

    self.assertFalse(bool((series[0] > series[1] + 1e-12).any()), "the onset window lifted the estimate")
    self.assertLess(float((series[0] < series[1] - 1e-12).mean()), 0.05)

  def test_a_lone_deep_frame_is_not_an_onset(self):
    """The shape the streak gate is for: one frame of radar noise — 0.5 m/s at 20 m/s, a -10 m/s^2
    spike in the newest sample — must leave the estimate exactly where the bare window leaves it.
    The next frame's short window reads the recovery, so the streak never reaches two."""
    v = np.array([20.0] * 20 + [19.5] + [20.0] * 20)
    series = []
    for streak in (MOONPILOT_LEAD_ACCEL_FAST_STREAK, 10**9):
      estimator = LeadAccelEstimator(fast_streak=streak)
      series.append(np.array([estimator.update(FusedLead(35.0, 0.0, v_lead=float(x), radar=True))[0] for x in v]))

    np.testing.assert_array_equal(series[0], series[1])

  def test_noise_is_averaged_not_amplified(self):
    """0.05 m/s of measurement noise on a steady follower: bounded, and far below the jerk limits.
    A one-frame difference would put 1.4 m/s^2 of jitter on the same input."""
    estimator = LeadAccelEstimator()
    rng = np.random.default_rng(0)
    estimates = np.array([estimator.update(FusedLead(35.0, 0.0, v_lead=20.0 + rng.normal(0.0, 0.05)))[0] for _ in range(200)])
    self.assertLess(float(np.abs(estimates).max()), 0.6)
    self.assertLess(float(estimates[MOONPILOT_LEAD_ACCEL_MIN_SAMPLES:].std()), 0.25)

  def test_the_slow_accel_ignores_a_steady_leads_noise_and_follows_a_slowing(self):
    """`a_slow` is the lead law's prediction input: on a steady radar lead with 0.05 m/s of `vLead` noise it stays
    above -0.2 m/s^2, where the prediction moves the lead's speed by under 0.2 m/s, 3 s of a -0.5 m/s^2 slowing reach it,
    and a new vehicle starts it from zero."""
    estimator, rng = LeadAccelEstimator(), np.random.default_rng(0)
    slow = []
    for _ in range(400):
      estimator.update(FusedLead(35.0, 0.0, v_lead=20.0 + rng.normal(0.0, 0.05), radar=True))
      slow.append(estimator.a_slow)
    self.assertGreater(min(slow), -0.2)
    for i in range(60):
      estimator.update(FusedLead(35.0, 0.0, v_lead=20.0 - 0.5 * i * DT_MDL, radar=True))
    self.assertLess(estimator.a_slow, -0.4)
    estimator.update(FusedLead(80.0, 3.0, v_lead=10.0, radar=True, track_id=99))
    self.assertEqual(estimator.a_slow, 0.0)

  def test_the_slow_accel_recovers_from_a_non_finite_sample_on_the_same_track(self):
    """A vision lead forwards the model's `a[0]` as `aLeadK`; one NaN there must not stay in the filter for the rest of
    the track, or every later frame's predicted lead speed would be NaN too."""
    estimator = LeadAccelEstimator()
    for a_lead in (-0.5, float("nan"), -0.5, -0.5):
      estimator.update(FusedLead(35.0, 0.0, v_lead=20.0, a_lead=a_lead, radar=False))
    self.assertTrue(np.isfinite(estimator.a_slow))
    self.assertLess(estimator.a_slow, 0.0)

  def test_a_vision_lead_keeps_the_model_accel(self):
    """Only a radar-matched lead has a speed history to fit; the model's own accel is already there."""
    estimator = LeadAccelEstimator()
    for frame in range(10):
      self.assertEqual(self._accel(estimator, frames=1, a_lead=-1.7, radar=False, v0=20.0 - 3.0 * frame * DT_MDL), -1.7)

  def test_a_new_track_does_not_inherit_the_old_one(self):
    estimator = LeadAccelEstimator()
    step = 3.0 * DT_MDL
    self.assertAlmostEqual(self._accel(estimator), -3.0, delta=0.01)
    # a different vehicle, 10 m further on: radard's value stands until this track's own window fills
    self.assertEqual(self._accel(estimator, frames=1, v0=20.0 - step, a_lead=0.0, track_id=1, d_rel=45.0), 0.0)
    self.assertAlmostEqual(self._accel(estimator, frames=2, v0=20.0 - 2 * step, track_id=1, d_rel=45.0), -3.0, delta=0.01)

  def test_a_new_track_on_the_same_vehicle_keeps_its_window(self):
    """radard tracks one car as several returns and hands the slot between them several times a
    second near a stop (route 00000400 seg 4: tracks 517 and 541 on one stopped car). Same range, same
    speed is the same car, so the estimate carries on instead of falling back to the new track's
    `aLeadK` and refitting from three samples."""
    estimator = LeadAccelEstimator()
    step = 3.0 * DT_MDL
    self.assertAlmostEqual(self._accel(estimator), -3.0, delta=0.01)
    v0 = 20.0 - MOONPILOT_LEAD_ACCEL_WINDOW * step
    self.assertAlmostEqual(self._accel(estimator, frames=1, v0=v0, a_lead=-9.9, track_id=1, d_rel=35.5), -3.0, delta=0.01)
    # past the same-car bound it is another vehicle again
    self.assertEqual(self._accel(estimator, frames=1, v0=v0 - step, a_lead=-9.9, track_id=2, d_rel=35.5 + MOONPILOT_LEAD_SAME_CAR_GAP), -9.9)

  def test_a_car_alongside_at_the_same_range_and_speed_is_another_vehicle(self):
    """Equal range and speed is what an adjacent-lane car pacing the lead has; its history is not
    this lead's accel. A track change a lane over starts fresh, on radard's own value."""
    estimator = LeadAccelEstimator()
    step = 3.0 * DT_MDL
    self.assertAlmostEqual(self._accel(estimator), -3.0, delta=0.01)
    v0 = 20.0 - MOONPILOT_LEAD_ACCEL_WINDOW * step
    self.assertEqual(self._accel(estimator, frames=1, v0=v0, a_lead=-9.9, track_id=1, y_rel=3.5), -9.9)

  def test_a_speed_jump_is_reassociation_not_braking(self):
    """A lead that re-associates 3.5 m/s away is a new object, not a 70 m/s^2 brake."""
    estimator = LeadAccelEstimator()
    step = 3.0 * DT_MDL
    self.assertAlmostEqual(self._accel(estimator), -3.0, delta=0.01)
    jumped = 20.0 - 3.0 * (MOONPILOT_LEAD_ACCEL_WINDOW - 1) * DT_MDL - (MOONPILOT_LEAD_SPEED_JUMP + 1.0)
    self.assertEqual(self._accel(estimator, frames=1, v0=jumped, a_lead=-9.9), -9.9)
    self.assertEqual(self._accel(estimator, frames=1, v0=jumped - step, a_lead=-9.9), -9.9)  # still two samples
    self.assertAlmostEqual(self._accel(estimator, frames=1, v0=jumped - 2 * step, a_lead=-9.9), -3.0, delta=0.01)

  def test_the_decay_describes_the_estimate_it_travels_with(self):
    """The decay must match the accel it is returned with, and the fork's estimate goes deep before
    radard's Kalman does: on a -3.5 m/s^2 onset the fork crosses the 0.5 m/s^2 reset on its third
    sample (0.10 s) where `aLeadK` needs ~0.25 s, so pairing radard's `aLeadTau` with the fork's
    accel is what let the published plan's tail decay the braking away."""
    estimator = LeadAccelEstimator()
    tau = []
    for i in range(MOONPILOT_LEAD_ACCEL_WINDOW):
      a_lead, a_lead_tau = estimator.update(FusedLead(35.0, 0.0, v_lead=20.0 - 3.5 * i * DT_MDL, a_lead_tau=0.3, radar=True))
      tau.append((round(a_lead, 2), round(a_lead_tau, 4)))

    # the first two frames have no window yet: radard's own pair, untouched
    self.assertEqual(tau[0], (0.0, 0.3))
    self.assertEqual(tau[1], (0.0, 0.3))
    # from the third frame the fork's accel is deep, so its own decay takes over. Not a reset to 1.5
    # on that frame: radard decays from 1.5 too (radard.py:76-79), it just starts 0.15 s later
    self.assertLess(tau[2][0], -2.0)
    self.assertEqual(tau[2][1], MOONPILOT_LEAD_ACCEL_TAU * 0.9)
    self.assertTrue(all(a_lead_tau < MOONPILOT_LEAD_ACCEL_TAU for _, a_lead_tau in tau[3:]))
    self.assertTrue(all(later < earlier for (_, earlier), (_, later) in pairwise(tau[3:])))

    # and a lead that is not braking keeps the long decay, radard's own judgment
    settled = LeadAccelEstimator()
    for _ in range(MOONPILOT_LEAD_ACCEL_WINDOW + 5):
      _, a_lead_tau = settled.update(FusedLead(35.0, 0.0, v_lead=20.0, radar=True))
    self.assertEqual(a_lead_tau, MOONPILOT_LEAD_ACCEL_TAU)

  def test_the_decay_re_arms_so_one_brake_does_not_flatten_it_for_the_drive(self):
    """radard re-arms its filter's own state when |a| falls back under the reset threshold
    (`radard.py:77`), not merely the value it reports. Setting only the reported value leaves the
    filter ratcheting toward 0, so after the first hard brake every later onset — and every later
    lead — would report tau ~ 0 and the rollout would be told the accel holds for the whole horizon.
    """
    estimator = LeadAccelEstimator()
    v_lead = 20.0
    for _ in range(40):  # a long brake, which drives the filter's state to ~0
      v_lead -= 3.5 * DT_MDL
      _, a_lead_tau = estimator.update(FusedLead(35.0, 0.0, v_lead=v_lead, radar=True))
    self.assertLess(a_lead_tau, 0.1)  # the state really did collapse

    for _ in range(40):  # two seconds of holding speed
      _, a_lead_tau = estimator.update(FusedLead(35.0, 0.0, v_lead=v_lead, radar=True))
    self.assertEqual(a_lead_tau, MOONPILOT_LEAD_ACCEL_TAU)


    # so a second onset decays from the long tau again, rather than from the first brake's residue
    for _ in range(MOONPILOT_LEAD_ACCEL_MIN_SAMPLES):
      v_lead -= 3.5 * DT_MDL
      _, a_lead_tau = estimator.update(FusedLead(35.0, 0.0, v_lead=v_lead, radar=True))
    self.assertGreater(a_lead_tau, 1.0)

  def test_a_new_track_starts_its_decay_fresh(self):
    """radard builds a whole new `Track`, filter included, for a new `radarTrackId`. Inheriting the
    previous lead's collapsed decay would describe this lead's accel as holding far longer than
    anything known about it."""
    estimator = LeadAccelEstimator()
    v_lead = 20.0
    for _ in range(40):
      v_lead -= 3.5 * DT_MDL
      _, a_lead_tau = estimator.update(FusedLead(35.0, 0.0, v_lead=v_lead, radar=True, track_id=1))
    self.assertLess(a_lead_tau, 0.1)

    for i in range(MOONPILOT_LEAD_ACCEL_MIN_SAMPLES):
      _, a_lead_tau = estimator.update(FusedLead(50.0, 0.0, v_lead=13.0 - 3.5 * i * DT_MDL, radar=True, track_id=2))
    # the third frame's estimate is -3.5, so the decay has begun — from 1.5, not from the old track's
    self.assertEqual(a_lead_tau, MOONPILOT_LEAD_ACCEL_TAU * 0.9)

  def test_an_absent_slot_clears_the_window(self):
    """The planner ticks every instance every frame for this reason: an absent or replaced lead may
    not leave samples behind for the next one to inherit."""
    estimator = LeadAccelEstimator()
    step = 3.0 * DT_MDL
    self.assertAlmostEqual(self._accel(estimator), -3.0, delta=0.01)
    self.assertEqual(self._accel(estimator, frames=1, present=False, a_lead=-9.9), -9.9)
    self.assertEqual(self._accel(estimator, frames=MOONPILOT_LEAD_ACCEL_MIN_SAMPLES - 1, v0=20.0 - step, a_lead=-9.9), -9.9)
    self.assertAlmostEqual(self._accel(estimator, frames=1, v0=20.0 - 3 * step, a_lead=-9.9), -3.0, delta=0.01)

  def test_real_times_recover_the_slope_across_a_skipped_frame(self):
    """Planner polls that miss a radar frame leave a 0.10 s gap in the window; fitted on nominal spacing the slope is
    stretched, on the frames' own times it is the lead's."""
    frames = [i for i in range(MOONPILOT_LEAD_ACCEL_WINDOW) if i != 7]
    real, nominal = LeadAccelEstimator(), LeadAccelEstimator()
    for i in frames:
      lead_i = FusedLead(35.0, 0.0, v_lead=20.0 - 3.0 * i * DT_MDL, radar=True)
      a_real, a_nominal = real.update(lead_i, t=100.0 + i * DT_MDL)[0], nominal.update(lead_i)[0]
    self.assertAlmostEqual(a_real, -3.0, places=6)
    self.assertGreater(abs(a_nominal + 3.0), 0.1)

  def test_regular_times_are_the_nominal_estimate(self):
    timed, bare = LeadAccelEstimator(), LeadAccelEstimator()
    for i in range(MOONPILOT_LEAD_ACCEL_WINDOW + 5):
      lead_i = FusedLead(35.0, 0.0, v_lead=20.0 - 3.0 * i * DT_MDL + 0.05 * (i % 3), radar=True)
      self.assertAlmostEqual(timed.update(lead_i, t=7.0 + i * DT_MDL)[0], bare.update(lead_i)[0], places=9)


class TestNormalizeLead(unittest.TestCase):
  def test_anchors_index_zero_to_fused_lead(self):
    model = ModelLead(x=[41.52, 61.52, 81.52], y=[-0.5, -0.6, -0.7])
    out = normalize_lead(0, model, FusedLead(40.0, 0.5), STRAIGHT_PATH_X, STRAIGHT_PATH_Y, _filter(), _prob_filter())

    assert out["present"]
    self.assertAlmostEqual(out["x"][0], 40.0, places=6)
    self.assertAlmostEqual(out["y"][0], 0.5, places=6)
    self.assertAlmostEqual(out["x"][1], 40.0 + (61.52 - 41.52), places=6)
    self.assertEqual(out["v"], model.v)
    self.assertEqual(out["yStd"], model.yStd)

  def test_normalized_dict_round_trips_through_capnp(self):
    model = ModelLead(x=[41.52, 61.52, 81.52], y=[-0.5, -0.6, -0.7])
    values = normalize_lead(0, model, FusedLead(40.0, 0.5), STRAIGHT_PATH_X, STRAIGHT_PATH_Y, _filter(), _prob_filter())
    message = messaging.new_message("moonpilotState")
    slot = message.moonpilotState.init("leads", 3)[0]
    for field, value in values.items():
      setattr(slot, field, value)
    self.assertTrue(slot.present)
    self.assertEqual(slot.source, "vision")
    self.assertAlmostEqual(slot.x[0], 40.0)
    self.assertEqual(len(slot.yawRel), len(model.x))

  def test_model_y_is_right_positive(self):
    # model_y increasing = drifting right = published y decreases, heading turns negative.
    model = ModelLead(x=[41.52 + 20 * i for i in range(3)], y=[-0.5, 0.5, 1.5])
    out = normalize_lead(0, model, FusedLead(40.0, 0.5), STRAIGHT_PATH_X, STRAIGHT_PATH_Y, _filter(), _prob_filter())

    assert out["y"][1] < out["y"][0]
    assert all(yaw < 0.0 for yaw in out["yawRel"])

  def test_vision_only_uses_raw_conventions(self):
    model = ModelLead(x=[41.52, 61.52], y=[-0.5, -0.5])
    out = normalize_lead(2, model, None, STRAIGHT_PATH_X, STRAIGHT_PATH_Y, _filter(), _prob_filter())

    self.assertEqual(out["source"], "vision")
    self.assertAlmostEqual(out["x"][0], 41.52 - 1.52, places=6)
    self.assertAlmostEqual(out["y"][0], 0.5, places=6)

  def test_radar_only_override_has_no_trajectory(self):
    # A low model prob on purpose: radard's low-speed override is a track it saw, not a slot the
    # model rates, so the gate below must not reach this branch.
    model = ModelLead(x=[41.52, 61.52], y=[-0.5, -0.5], prob=0.0)
    out = normalize_lead(0, model, FusedLead(12.0, 0.3, radar=True, model_prob=0.0), STRAIGHT_PATH_X, STRAIGHT_PATH_Y, _filter(), _prob_filter())

    assert out["present"]
    self.assertEqual(out["source"], "radar")
    self.assertEqual(out["t"], [0.0])
    self.assertEqual(out["x"], [12.0])
    self.assertEqual(out["yawRel"], [])
    self.assertEqual(out["inPathProb"], [])
    self.assertEqual(out["inPath"], 1.0)

  def test_a_slot_the_model_does_not_believe_is_published_empty(self):
    """The gate is what keeps a phantom slot off the line and out of the planner's time gap."""
    model = ModelLead(x=[41.52, 61.52, 81.52], y=[-0.5, -0.6, -0.7], prob=MOONPILOT_LEAD_PROB_GATE - 0.01)
    out = normalize_lead(0, model, None, STRAIGHT_PATH_X, STRAIGHT_PATH_Y, _filter(0.3), _prob_filter(0.0))

    assert not out["present"]
    self.assertEqual(out["source"], "none")
    self.assertEqual(out["x"], [])
    self.assertEqual(out["inPath"], 1.0)

  def test_the_gate_is_the_models_own_probability(self):
    for prob, present in ((MOONPILOT_LEAD_PROB_GATE, True), (MOONPILOT_LEAD_PROB_GATE - 1e-6, False)):
      out = normalize_lead(0, ModelLead(x=[41.52, 61.52], y=[-0.5, -0.5], prob=prob), None, STRAIGHT_PATH_X, STRAIGHT_PATH_Y, _filter(), _prob_filter(0.0))
      self.assertEqual(out["present"], present)

  def test_a_lead_already_believed_survives_one_low_frame(self):
    """Radard's filter shape is why: a rise is instant, a fall decays, so the gate cannot blink the
    line on and off at 20 Hz -- measured on the corpus, 29 % of the crossings under the gate are a
    single frame long."""
    model = ModelLead(x=[41.52, 61.52], y=[-0.5, -0.5], prob=0.02)
    prob_filter = _prob_filter(1.0)
    out = normalize_lead(0, model, None, STRAIGHT_PATH_X, STRAIGHT_PATH_Y, _filter(), prob_filter)

    assert out["present"]
    assert MOONPILOT_LEAD_PROB_GATE <= out["prob"] < 1.0, out["prob"]

  def test_a_sustained_low_prob_drops_the_lead(self):
    model = ModelLead(x=[41.52, 61.52], y=[-0.5, -0.5], prob=0.02)
    prob_filter = _prob_filter(1.0)
    for _ in range(20):  # 1 s at DT_MDL, five times the filter's own time constant
      out = normalize_lead(0, model, None, STRAIGHT_PATH_X, STRAIGHT_PATH_Y, _filter(), prob_filter)

    assert not out["present"]
    self.assertEqual(out["source"], "none")

  def test_a_fused_lead_is_not_gated_on_the_models_prob(self):
    """The other direction: a track radard published is not the model's to drop, whatever the model
    thinks of the slot behind it."""
    model = ModelLead(x=[41.52, 61.52], y=[-0.5, -0.5], prob=0.0)
    out = normalize_lead(0, model, FusedLead(40.0, 0.5, model_prob=0.3), STRAIGHT_PATH_X, STRAIGHT_PATH_Y, _filter(), _prob_filter(0.0))

    assert out["present"]
    self.assertAlmostEqual(out["prob"], 0.3, places=6)

  def test_missing_data_is_a_planner_no_op(self):
    for model, fused in ((None, None), (ModelLead(x=[], y=[]), None)):
      out = normalize_lead(0, model, fused, STRAIGHT_PATH_X, STRAIGHT_PATH_Y, _filter(), _prob_filter())
      assert not out["present"]
      self.assertEqual(out["source"], "none")
      self.assertEqual(out["inPath"], 1.0)
      self.assertEqual(out["inPathProb"], [])
      self.assertEqual(out["x"], [])

    no_path = normalize_lead(0, ModelLead(x=[41.52], y=[-0.5]), None, [], [], _filter(), _prob_filter())
    assert not no_path["present"]

  def test_a_non_finite_model_publishes_the_slot_empty(self):
    for field in ("yStd", "x", "y"):
      model = ModelLead(x=[41.52, 61.52, 81.52], y=[-0.5, -0.6, -0.7])
      getattr(model, field)[1] = float("nan")
      for fused in (None, FusedLead(40.0, 0.5)):
        out = normalize_lead(0, model, fused, STRAIGHT_PATH_X, STRAIGHT_PATH_Y, _filter(0.3), _prob_filter())
        assert not out["present"], field
        self.assertEqual((out["source"], out["inPath"], out["inPathProb"]), ("none", 1.0, []))


class TestLeadSlot(unittest.TestCase):
  """The published inPath across frames: `_empty` reset the filter on every present frame, so it never fell below ~0.95."""
  PATH_X, PATH_Y = list(np.linspace(0.0, 200.0, 41)), [0.0] * 41

  def _run(self, model_y, seconds):
    slot_ = LeadSlot(0)
    model = ModelLead(x=[41.52 + 20.0 * i for i in range(6)], y=[model_y] * 6)
    return [slot_.normalize(model, None, self.PATH_X, self.PATH_Y)["inPath"] for _ in range(round(seconds / DT_MDL))]

  def test_a_lead_off_the_path_decays(self):
    self.assertLess(self._run(3.5, 3.0)[-1], 0.10)

  def test_a_centered_lead_stays_in_path(self):
    self.assertEqual(set(self._run(0.0, 3.0)), {1.0})

  def test_an_empty_slot_resets_the_filter(self):
    slot_ = LeadSlot(0)
    model = ModelLead(x=[41.52 + 20.0 * i for i in range(6)], y=[3.5] * 6)
    for _ in range(60):
      slot_.normalize(model, None, self.PATH_X, self.PATH_Y)
    slot_.normalize(None, None, self.PATH_X, self.PATH_Y)
    self.assertEqual(slot_.in_path_filter.x, 1.0)


class TestLeadYawRel(unittest.TestCase):
  def test_straight_lead_has_no_heading(self):
    np.testing.assert_allclose(lead_yaw_rel([0.0, 2.0, 4.0], [0.0, 0.0, 0.0], [10.0] * 3), [0.0] * 3)

  def test_too_short_is_empty(self):
    self.assertEqual(lead_yaw_rel([0.0], [0.0], [10.0]), [])


def _wire(y, y_std=None):
  """A constant-lateral 6-sample lead at 20 m spacing, as lead_in_path's arguments."""
  n = len(LEAD_T)
  return {
    "t": list(LEAD_T),
    "x": [30.0 + 20.0 * i for i in range(n)],
    "y": [y] * n,
    "y_std": [0.2] * n if y_std is None else y_std,
    "ego_path_x": STRAIGHT_PATH_X,
    "ego_path_y": STRAIGHT_PATH_Y,
  }


class TestLeadInPathProb(unittest.TestCase):
  def test_centered_lead_is_in_path(self):
    probs = lead_in_path_prob([30.0], [0.0], [0.2], STRAIGHT_PATH_X, STRAIGHT_PATH_Y)
    assert probs[0] > 0.99, probs

  def test_far_lead_is_out_of_path(self):
    probs = lead_in_path_prob([30.0], [4.0], [0.2], STRAIGHT_PATH_X, STRAIGHT_PATH_Y)
    assert probs[0] < 0.01, probs

  def test_corridor_edge_is_half(self):
    probs = lead_in_path_prob([30.0], [MOONPILOT_PATH_HALF_WIDTH], [MOONPILOT_MIN_Y_STD], STRAIGHT_PATH_X, STRAIGHT_PATH_Y)
    self.assertAlmostEqual(probs[0], 0.5, places=6)

  def test_no_ego_path_is_empty(self):
    self.assertEqual(lead_in_path_prob([30.0], [0.0], [0.2], [], []), [])

  def test_missing_y_std_falls_back_to_the_floor(self):
    probs = lead_in_path_prob([30.0], [0.0], [], STRAIGHT_PATH_X, STRAIGHT_PATH_Y)
    assert probs[0] > 0.99, probs


class TestLeadInPath(unittest.TestCase):
  def _scalar(self, y, y_std=None):
    return lead_in_path(**_wire(y, y_std), filt=_filter(1.0))

  def test_continuity_is_why_this_is_a_probability(self):
    values = [self._scalar(0.1 * i) for i in range(41)]  # y from 0 m to 4 m

    assert all(values[i] >= values[i + 1] - 1e-9 for i in range(len(values) - 1)), values
    assert max(abs(values[i + 1] - values[i]) for i in range(len(values) - 1)) <= 0.1, values

  def test_asymmetric_filter(self):
    # Rises instantly, decays one first-order step per frame. A 50 m lateral offset sits
    # outside the Gaussian's support, so its raw probability is exactly 0.0.
    alpha = DT_MDL / (MOONPILOT_INPATH_RC + DT_MDL)
    self.assertAlmostEqual(lead_in_path(**_wire(y=50.0), filt=_filter(1.0)), 1.0 - alpha, places=9)

    # Resting low, one in-path frame restores stock behavior exactly.
    assert lead_in_path(**_wire(y=0.0), filt=_filter(0.0)) == 1.0


  # A far lead on a straight path, in the model's own shape (route 0000044d at 211 s, and the corpus' p90 / p10 of the 4 s
  # knot): near the 0 s sample the std is a few tenths, at 2 s it is wide, and the 4 s knot sits meters off the lead's own
  # position with a tiny std. That knot is the hazard: with inverse-variance weights it outvotes everything else.
  FAR_X = [75.0 + 20.0 * i for i in range(6)]
  FAR_PATH_X, FAR_PATH_Y = list(np.linspace(0.0, 200.0, 33)), [0.0] * 33

  def _settled(self, y, y_std):
    """The filtered inPath after ten seconds of the same frame: the raw value, long past the filter's one-second decay."""
    filt, out = _filter(1.0), None
    for _ in range(int(10.0 / DT_MDL)):
      out = lead_in_path(list(LEAD_T), self.FAR_X, y, y_std, self.FAR_PATH_X, self.FAR_PATH_Y, filt)
    return out

  def test_one_confident_far_knot_does_not_outvote_an_in_lane_lead(self):
    """Measured on 98k in-lane radar-lead frames (`python -m moonpilot.lab inpath`): the 4 s knot is a median 4 m off with a 0.17 m
    std, so it took 0.64 of the weight (0.92 at 60-90 m) and an in-lane lead read below the latch's ENTER on 73 % of 60-90 m
    frames. The lead here is in lane now (y 0 at 0 s) and the model's 4 s knot is off with a std an order below the others."""
    in_lane = self._settled([0.0, 0.0, 6.0, 1.2, 3.0, -6.8], [0.47, 2.66, 0.05, 1.26, 1.71, 1.85])
    assert in_lane > MOONPILOT_OUT_OF_PATH_LEAVE, in_lane

  def test_an_adjacent_lead_still_reads_out_of_path(self):
    """The floor flattens the weights, it does not move the probabilities: a lead 3.5 m off across the whole horizon, with
    the model modestly unsure, is out of path by every sample."""
    adjacent = self._settled([3.5] * 6, [0.45, 1.0, 0.3, 0.5, 0.6, 1.0])
    assert adjacent < MOONPILOT_OUT_OF_PATH_ENTER, adjacent

  def test_the_floor_is_on_the_weights_not_the_probabilities(self):
    """Below the floor every sample weighs the same, so a flat 0.2 m std is a plain mean of the per-sample probabilities - and
    each of those is still the true-std Gaussian, a far lead's 4 s sample included."""
    y, y_std = [0.0, 0.0, 6.0, 1.2, 3.0, -6.8], [0.2] * 6
    assert MOONPILOT_INPATH_YSTD_FLOOR > max(y_std)
    x_d, y_d = np.interp(MOONPILOT_INPATH_GRID, LEAD_T, self.FAR_X), np.interp(MOONPILOT_INPATH_GRID, LEAD_T, y)
    probs = lead_in_path_prob(x_d, y_d, np.interp(MOONPILOT_INPATH_GRID, LEAD_T, y_std), self.FAR_PATH_X, self.FAR_PATH_Y)
    assert probs[-1] < 0.01, probs
    settled = lead_in_path(list(LEAD_T), self.FAR_X, y, y_std, self.FAR_PATH_X, self.FAR_PATH_Y, _filter(0.0))
    self.assertAlmostEqual(settled, float(np.mean(probs)), places=9)

  def test_samples_beyond_the_path_carry_no_evidence(self):
    """`np.interp` holds the path's last y past its end, so a short path (13.5 m at low speed) made the heading offset
    the reference for every sample out to 100 m. Those samples read 1.0 and are left out of the mean."""
    short_x = list(np.linspace(0.0, 10.0, 11))
    wire = _wire(4.0)
    wire.update(ego_path_x=short_x, ego_path_y=[0.0] * 11)
    self.assertEqual(lead_in_path_prob([30.0, 80.0], [4.0, 4.0], [0.2, 0.2], short_x, [0.0] * 11), [1.0, 1.0])
    self.assertEqual(lead_in_path(**wire, filt=_filter(0.0)), 1.0)  # nothing left to judge: raw 1.0

    # Only the samples on the path vote: the lead's 30..40 m (t 0..1 s) are 4 m off a 45 m path, the rest are beyond it.
    wire.update(ego_path_x=list(np.linspace(0.0, 45.0, 46)), ego_path_y=[0.0] * 46)
    inside = np.interp(MOONPILOT_INPATH_GRID, LEAD_T, wire["x"]) <= 45.0
    assert 0 < inside.sum() < inside.size
    self.assertLess(lead_in_path(**wire, filt=_filter(0.0)), 1e-6)



class TestLeadDangerFactor(unittest.TestCase):
  def test_toggle_off_is_the_upstream_default(self):
    sm = SubMaster({}, moonpilot_leads=[slot(0.0)])
    assert lead_danger_factor(sm, params(on=False), 0.75) == 0.75

  def test_invalid_state_is_the_upstream_default(self):
    for valid, alive in ((False, True), (True, False)):
      sm = SubMaster({}, moonpilot_leads=[slot(0.0)])
      sm.valid["moonpilotState"], sm.alive["moonpilotState"] = valid, alive
      assert lead_danger_factor(sm, params(), 0.75) == 0.75

  def test_no_lead_is_the_upstream_default(self):
    for leads in ([], [slot(1.0, present=False)]):
      assert lead_danger_factor(SubMaster({}, moonpilot_leads=leads), params(), 0.75) == 0.75


  def test_plain_dict_submaster_is_the_upstream_default(self):
    # The longitudinal maneuver harness passes a dict, not a SubMaster.
    assert lead_danger_factor({"radarState": None}, params(), 0.75) == 0.75

  def test_in_path_lead_is_bit_identical(self):
    sm = SubMaster({}, moonpilot_leads=[slot(1.0)])
    assert lead_danger_factor(sm, params(), 0.75) == 0.75

  def test_out_of_path_lead_relaxes_the_constraint(self):
    sm = SubMaster({}, moonpilot_leads=[slot(0.0)])
    assert lead_danger_factor(sm, params(), 0.75) == MOONPILOT_OUT_OF_PATH_DANGER

  def test_a_non_finite_in_path_is_the_default(self):
    sm = SubMaster({}, moonpilot_leads=[slot(float("nan"))])
    assert lead_danger_factor(sm, params(), 0.75) == 0.75
    assert nearest_lead_in_path(sm) == 1.0


class TestPlannerSeam(unittest.TestCase):
  """The number the MPC actually solves with, not just the helper's return value."""

  @staticmethod
  def _mpc_danger_factor(in_path, toggle_on=True):
    planner = LongitudinalPlanner(CarInterface.get_non_essential_params(CAR.HONDA_CIVIC), init_v=20.0)
    planner.params = params(on=toggle_on)
    lead_msg = lead(60.0, 22.0, a_lead_tau=0.3, model_prob=0.9)
    sm = inputs(v_ego=20.0, v_cruise_kph=100.0, lead=lead_msg, moonpilot_leads=[slot(in_path)])
    for model_lead in sm["modelV2"].init("leadsV3", len(ModelConstants.LEAD_T_OFFSETS)):
      model_lead.a = [0.0] * len(LEAD_T)
    planner.update(sm)
    return float(planner.mpc.params[0, 5])

  def test_in_path_lead_uses_the_upstream_factor(self):
    self.assertEqual(self._mpc_danger_factor(1.0), LEAD_DANGER_FACTOR)

  def test_out_of_path_lead_relaxes_the_mpc_constraint(self):
    self.assertEqual(self._mpc_danger_factor(0.0), MOONPILOT_OUT_OF_PATH_DANGER)

  def test_toggle_off_ignores_the_prediction(self):
    self.assertEqual(self._mpc_danger_factor(0.0, toggle_on=False), LEAD_DANGER_FACTOR)


if __name__ == "__main__":
  unittest.main()
