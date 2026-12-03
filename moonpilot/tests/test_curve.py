"""The fork's curve math (`moonpilot/curve.py`): the budget, the targets, the three terms, and the
learned scale.

Every expected value here is computed from the module's own constants, so a constant that moves takes
its test with it rather than leaving a number behind that no longer means anything. The properties the
planner's seam depends on are the ones pinned: `None` for a model message with no path, `ACCEL_MAX` as
the inactive sentinel for each term, the bank correction copied from `clip_curvature`, and
`applied()`'s one-sided clamp — the rule that a learned scale can only ever make the plan more
conservative.
"""

import math
import unittest
from unittest import mock

import numpy as np

from openpilot.common.constants import ACCELERATION_DUE_TO_GRAVITY
from openpilot.common.realtime import DT_MDL
from openpilot.cereal import log, messaging
from openpilot.selfdrive.modeld.constants import ModelConstants
from opendbc.car.interfaces import ACCEL_MAX

from moonpilot.curve import (
  MOONPILOT_CURVE_A_LAT,
  MOONPILOT_CURVE_A_LAT_MIN,
  MOONPILOT_CURVE_ACCEL_MIN,
  MOONPILOT_CURVE_BIAS_MAX,
  MOONPILOT_CURVE_BIAS_T,
  MOONPILOT_CURVE_BIAS_MIN_LAT_ACCEL,
  MOONPILOT_CURVE_BIAS_MIN_SAMPLES,
  MOONPILOT_CURVE_BIAS_RC,
  MOONPILOT_CURVE_BIAS_TRACKING_TOLERANCE,
  MOONPILOT_CURVE_HOLD_MARGIN,
  MOONPILOT_CURVE_HOLD_MIN_CURVATURE,
  MOONPILOT_CURVE_HOLD_MIN_SPEED,
  MOONPILOT_CURVE_J_LAT,
  MOONPILOT_CURVE_MIN_PATH_SPEED,
  MOONPILOT_CURVE_MIN_SLACK,
  MOONPILOT_CURVE_MIN_T,
  MOONPILOT_CURVE_PREVIEW_T,
  MOONPILOT_CURVE_T_IDX,
  MOONPILOT_CURVE_V_MIN,
  CurveTarget,
  LatAccelBiasEstimator,
  curve_accel,
  curve_targets,
  hold_speed,
  jerk_ceiling_speed,
  lat_accel_budget,
  lat_accel_hold,
  predicted_lat_accel,
)

T_IDXS = np.array(ModelConstants.T_IDXS)
X_IDXS = np.array(ModelConstants.X_IDXS)


def _path(curvature, v_path=20.0, x=None):
  """A `modelV2` message carrying the path arrays `curve_targets` reads. `curvature` is a scalar or an
  array over the samples; `orientationRate.z` is it times the path speed, which is how modeld fills
  the two."""
  x = X_IDXS if x is None else np.asarray(x, dtype=float)
  curv = np.broadcast_to(np.asarray(curvature, dtype=float), x.shape)
  v_path = np.broadcast_to(np.asarray(v_path, dtype=float), x.shape)
  model = messaging.new_message("modelV2").modelV2
  model.position = log.XYZTData.new_message(x=[float(v) for v in x], t=T_IDXS.tolist())
  model.velocity = log.XYZTData.new_message(x=[float(v) for v in v_path], t=T_IDXS.tolist())
  model.orientationRate = log.XYZTData.new_message(z=[float(v) for v in curv * v_path], t=T_IDXS.tolist())
  return model


def _targets(*args, **kwargs) -> CurveTarget:
  target = curve_targets(*args, **kwargs)
  assert target is not None
  return target


class TestLatAccelBudget(unittest.TestCase):
  def test_flat_road_is_the_budget_itself(self):
    self.assertAlmostEqual(float(lat_accel_budget(1.0, 0.0)), MOONPILOT_CURVE_A_LAT, delta=1e-12)
    self.assertAlmostEqual(float(lat_accel_budget(-1.0, 0.0)), MOONPILOT_CURVE_A_LAT, delta=1e-12)

  def test_bank_is_credited_the_way_clip_curvature_credits_it(self):
    """A positive roll adds budget to a left turn and takes it from a right one, by exactly
    `g * roll` — `drive_helpers.clip_curvature`'s own shift of the achievable band."""
    roll = 0.05
    self.assertAlmostEqual(float(lat_accel_budget(1.0, roll)), MOONPILOT_CURVE_A_LAT + ACCELERATION_DUE_TO_GRAVITY * roll, delta=1e-12)
    self.assertAlmostEqual(float(lat_accel_budget(-1.0, roll)), MOONPILOT_CURVE_A_LAT - ACCELERATION_DUE_TO_GRAVITY * roll, delta=1e-12)

  def test_a_bank_large_enough_to_go_negative_floors(self):
    """A downhill right-hander in a steep bank would otherwise ask for zero lateral accel, i.e. a
    stop; the floor is what keeps the budget a budget."""
    roll = -(MOONPILOT_CURVE_A_LAT + 0.5) / ACCELERATION_DUE_TO_GRAVITY
    self.assertEqual(float(lat_accel_budget(1.0, roll)), MOONPILOT_CURVE_A_LAT_MIN)

  def test_the_scale_only_ever_divides(self):
    self.assertAlmostEqual(float(lat_accel_budget(1.0, 0.0, 1.25)), MOONPILOT_CURVE_A_LAT / 1.25, delta=1e-12)
    # below 1.0 is not a scale this can be handed: the one-sided clamp is applied here too
    self.assertAlmostEqual(float(lat_accel_budget(1.0, 0.0, 0.8)), MOONPILOT_CURVE_A_LAT, delta=1e-12)

  def test_it_broadcasts_over_per_sample_directions(self):
    """`curve_targets` passes the array of per-sample turn directions and the in-curve term a scalar
    from the same formula."""
    out = lat_accel_budget(np.array([-1.0, 0.0, 1.0]), 0.05)
    self.assertEqual(out.shape, (3,))
    self.assertAlmostEqual(float(out[2] - out[0]), 2 * ACCELERATION_DUE_TO_GRAVITY * 0.05, delta=1e-12)


class TestCurveTargets(unittest.TestCase):
  def test_no_path_arrays_is_no_candidate(self):
    """The inertness statement: a model message with no path takes this branch, which is exactly the
    planner this fork had before the feature existed."""
    self.assertIsNone(curve_targets(messaging.new_message("modelV2").modelV2, True))
    self.assertIsNone(curve_targets(_path(0.0), False))

  def test_the_path_is_referenced_to_the_car_now(self):
    """`position.x` is measured from the pose of the frame the model saw, so `ahead` is the travel the
    caller can account for since then: the returned `x` is exactly that much closer, which is what
    makes it meters ahead of the car now for the command and the published rollout alike."""
    model = _path(0.004)
    base = _targets(model, True)
    shifted = _targets(model, True, ahead=2.0)
    np.testing.assert_allclose(shifted.x, base.x - 2.0, atol=1e-12)
    np.testing.assert_allclose(shifted.v, base.v, atol=1e-12)
    for ahead in (0.0, -1.0, float("nan"), float("inf")):
      with self.subTest(ahead=ahead):
        np.testing.assert_allclose(_targets(model, True, ahead=ahead).x, base.x, atol=1e-12)

  def test_a_constant_radius_gives_the_budget_speed(self):
    curv = 0.004
    target = _targets(_path(curv), True)
    self.assertIsNotNone(target)
    expected = math.sqrt(MOONPILOT_CURVE_A_LAT / curv)
    self.assertTrue(np.allclose(target.v, expected, atol=1e-9))

  def test_the_route_calibrated_budget_brakes_a_moderate_entry(self):
    curv = 0.0045
    target = _targets(_path(curv, v_path=20.0), True)
    self.assertLess(curve_accel(20.0, float(target.x[0]) - 50.0, target), 0.0)
    self.assertAlmostEqual(float(target.v[0]), math.sqrt(MOONPILOT_CURVE_A_LAT / curv), delta=1e-5)

  def test_a_spurious_curvature_cannot_ask_for_a_stop(self):
    target = _targets(_path(0.5), True)
    self.assertTrue(np.allclose(target.v, MOONPILOT_CURVE_V_MIN, atol=1e-9))

  def test_the_preview_window_is_bounded(self):
    """Past `MOONPILOT_CURVE_PREVIEW_T` the prediction is not worth braking on, so those samples are
    not admitted at all."""
    target = _targets(_path(0.004), True)
    keep = T_IDXS <= MOONPILOT_CURVE_PREVIEW_T
    self.assertEqual(len(target.x), int(keep.sum()))
    self.assertTrue(np.all(T_IDXS[keep] <= MOONPILOT_CURVE_PREVIEW_T))

  def test_a_path_speed_below_the_floor_does_not_divide_by_zero(self):
    """A path whose own speed is ~0 divides by the floor rather than by zero, so the curvature stays
    finite and the target is the one that curvature implies rather than an inf."""
    psi_rate = 0.02
    model = messaging.new_message("modelV2").modelV2
    model.position = log.XYZTData.new_message(x=X_IDXS.tolist())
    model.velocity = log.XYZTData.new_message(x=np.zeros(len(X_IDXS)).tolist())
    model.orientationRate = log.XYZTData.new_message(z=np.full(len(X_IDXS), psi_rate).tolist())
    target = _targets(model, True)
    self.assertTrue(np.all(np.isfinite(target.v)))
    expected = math.sqrt(MOONPILOT_CURVE_A_LAT / (psi_rate / MOONPILOT_CURVE_MIN_PATH_SPEED))
    self.assertTrue(np.allclose(target.v, expected, rtol=1e-5))

  def test_the_jerk_ceiling_bounds_a_tightening_entry(self):
    """Curvature ramping with distance at `dκ/ds` makes the jerk ceiling the speed ceiling wherever
    the accel target is above it. At `dκ/ds = 1e-4` 1/m^2 that is `cbrt(J_LAT / 1e-4)`, and the model
    grid's early samples are well under the 19.7 m where the two cross."""
    dk_ds = 1e-4
    curv = dk_ds * X_IDXS  # κ linear in x, so np.gradient reads dk_ds exactly
    keep = T_IDXS <= MOONPILOT_CURVE_PREVIEW_T
    target = _targets(_path(curv), True)
    self.assertEqual(len(target.v), int(keep.sum()))
    v_jerk = (MOONPILOT_CURVE_J_LAT / dk_ds) ** (1.0 / 3.0)
    v_accel = np.sqrt(MOONPILOT_CURVE_A_LAT / np.maximum(curv[keep], 1e-6))
    early = v_accel > v_jerk
    self.assertTrue(early.any(), "the sweep never reached the jerk-governed region")
    self.assertTrue(np.allclose(target.v[early], v_jerk, atol=1e-6))

  def test_a_constant_radius_has_no_jerk_ceiling(self):
    """`np.gradient` of a constant is zero, so the ceiling stops binding and the accel target is what
    governs — the far end of the ramp above, checked as its own case."""
    curv = 0.002
    target = _targets(_path(curv), True)
    self.assertAlmostEqual(float(target.v[-1]), math.sqrt(MOONPILOT_CURVE_A_LAT / curv), delta=1e-5)

  def test_a_ten_meter_ramp_still_governs(self):
    """The window does not lose the entry this ceiling exists for. A 10 m ramp to a 250 m radius is
    `dk/ds = 4e-4`, i.e. `cbrt(3.0 / 4e-4)` = 19.6 m/s — and it is only two or three samples wide on
    the model's own grid at 20 m/s, so the interpolated curvature under-reads its slope by ~10 %
    (measured here: 20.7 m/s against the budget's 42 at that sample). It still governs, which is the
    point: the entry is slowed before the budget would slow it."""
    ramp = np.clip((X_IDXS - 20.0) / 10.0, 0.0, 1.0) * 0.004
    target = _targets(_path(ramp), True)
    keep = T_IDXS <= MOONPILOT_CURVE_PREVIEW_T
    v_jerk = (MOONPILOT_CURVE_J_LAT / 4e-4) ** (1.0 / 3.0)
    inside = (target.x >= 20.0) & (target.x <= 30.0) & (ramp[keep] < 0.004)
    v_budget_here = np.sqrt(MOONPILOT_CURVE_A_LAT / np.maximum(ramp[keep][inside], 1e-6))
    self.assertTrue(inside.any(), "the model grid has no sample inside the ramp")
    self.assertTrue(np.all(target.v[inside] < v_budget_here))
    self.assertLessEqual(float(target.v[inside].min()), v_jerk * 1.15)

  def test_one_sample_of_curvature_noise_does_not_govern_the_ceiling(self):
    """The ceiling is differenced over `MOONPILOT_CURVE_JERK_STEP` meters rather than between the
    model's own samples, because the pre-brake takes the *deepest* sample of the window: at the sample
    scale one bad sample governs the whole term. The corpus says which samples those are — of the 741
    frames where only this ceiling asks for braking, the 33 % the window drops sit at a median 0.47 m
    spacing with incoherent steps (net over summed |dκ| 0.42) and |κ| at 0.6x its own neighbourhood,
    while the 67 % it keeps are coherent ramps at 1.7 m spacing with |κ| at 1.7x.

    Here the step is 4e-4 across the 0.19 m between two of the model grid's first samples — the
    sub-meter class — so every sample keeps the speed the *budget* gives it, where the sample-scale
    gradient reads that step as a ramp and caps three of them. The budget's own per-sample dip at the
    spike is untouched: it is a level rather than a derivative.
    """
    curv = np.full(len(X_IDXS), 0.001)
    curv[1] += 4e-4  # X_IDXS[1] = 0.19 m, 0.19 m from the sample before it and 0.56 m from the one after
    target = _targets(_path(curv), True)
    keep = T_IDXS <= MOONPILOT_CURVE_PREVIEW_T
    v_budget = np.sqrt(MOONPILOT_CURVE_A_LAT / np.maximum(curv[keep], 1e-6))
    self.assertEqual(len(target.v), int(keep.sum()))
    self.assertTrue(np.allclose(target.v, v_budget, rtol=1e-4))

    # what the sample-scale gradient made of the same step: a ramp, capped below the budget
    with np.errstate(divide='ignore', invalid='ignore'):
      dk_ds = np.abs(np.gradient(curv[keep], X_IDXS[keep]))
    v_jerk_raw = np.cbrt(MOONPILOT_CURVE_J_LAT / np.maximum(dk_ds, 1e-9))
    self.assertTrue(np.any(v_jerk_raw < v_budget), "the step was too small to have governed at the sample scale")

  def test_a_nan_sample_is_dropped_rather_than_planned_on(self):
    curv = np.full(len(X_IDXS), 0.004)
    curv[3] = np.nan
    target = _targets(_path(curv), True)
    self.assertLess(len(target.x), len(X_IDXS))
    self.assertTrue(np.all(np.isfinite(target.x)) and np.all(np.isfinite(target.v)))

  def test_the_path_is_measured_along_the_road_not_along_the_heading(self):
    """A tight left-hand clothoid, `dk/ds = 1e-3` from 0.02 1/m: its forward projection runs 14 % short of its length
    over the previewed 30 m, and both the distance to brake in and the curvature's rate are per meter of road."""
    s = 1.5 * np.arange(len(X_IDXS))
    fine = np.linspace(0.0, s[-1], 20001)
    heading = 0.02 * fine + 0.5 * 1e-3 * fine**2
    px = np.interp(s, fine, np.concatenate(([0.0], np.cumsum(np.cos(heading[1:]) * np.diff(fine)))))
    py = np.interp(s, fine, np.concatenate(([0.0], np.cumsum(np.sin(heading[1:]) * np.diff(fine)))))
    model = _path(0.02 + 1e-3 * s, v_path=10.0, x=px)
    model.position.y = py.tolist()
    keep = T_IDXS <= MOONPILOT_CURVE_PREVIEW_T
    self.assertGreater(float((s[keep][-1] - px[keep][-1]) / s[keep][-1]), 0.1, "the fixture does not curve enough to tell them apart")
    np.testing.assert_allclose(_targets(model, True).x, s[keep], rtol=2e-3)
    with mock.patch("moonpilot.curve.jerk_ceiling_speed", wraps=jerk_ceiling_speed) as ceiling:
      _targets(model, True)
    np.testing.assert_allclose(ceiling.call_args.args[1], s[keep], rtol=2e-3)
    # the ceiling itself: a linear ramp in path length reads its own slope, where the projection over-reads it
    k = 0.02 + 1e-3 * s[keep]
    self.assertAlmostEqual(float(jerk_ceiling_speed(k, s[keep])[-3]), (MOONPILOT_CURVE_J_LAT / 1e-3) ** (1.0 / 3.0), delta=1e-6)
    self.assertLess(float(jerk_ceiling_speed(k, px[keep])[-3]), 0.9 * float(jerk_ceiling_speed(k, s[keep])[-3]))

  def test_the_scale_slows_the_target(self):
    curv = 0.004
    plain = float(_targets(_path(curv), True).v[0])
    scaled = float(_targets(_path(curv), True, scale=1.25).v[0])
    # the message's own arrays are Float32, so the readback carries its precision
    self.assertTrue(math.isclose(plain, math.sqrt(MOONPILOT_CURVE_A_LAT / curv), rel_tol=1e-5))
    self.assertTrue(math.isclose(scaled, math.sqrt(MOONPILOT_CURVE_A_LAT / 1.25 / curv), rel_tol=1e-5))
    self.assertLess(scaled, plain)


class TestCurveAccel(unittest.TestCase):
  def test_the_pre_brake_arrives_at_the_curve_at_its_target(self):
    curv, gap = 0.004, 150.0
    target = _targets(_path(curv), True)
    x_ego = float(target.x[0]) - gap
    self.assertAlmostEqual(curve_accel(25.0, x_ego, target), (math.sqrt(MOONPILOT_CURVE_A_LAT / curv) ** 2 - 25.0**2) / (2 * gap), delta=1e-6)

  def test_a_tight_curve_close_in_clamps_to_the_terms_floor(self):
    target = _targets(_path(0.05), True)
    self.assertEqual(curve_accel(30.0, float(target.x[0]) - 10.0, target), MOONPILOT_CURVE_ACCEL_MIN)

  def test_the_denominator_is_floored(self):
    """A sample a hair ahead of the car divides by `MOONPILOT_CURVE_MIN_SLACK`, not by ~0."""
    target = _targets(_path(0.004), True)
    self.assertEqual(curve_accel(30.0, float(target.x[0]) - 1e-9, target), MOONPILOT_CURVE_ACCEL_MIN)
    self.assertTrue(MOONPILOT_CURVE_MIN_SLACK > 0.0)

  def test_a_near_binding_sample_asks_its_speed_error_over_the_travel_time_floor(self):
    """A sample a few meters out and 0.6 m/s under the car is the model path's sample noise, not a
    curve: unfloored its 4 m slack read the -1.5 floor on alternate frames (route 000003f8 segment 0).
    Floored at `MOONPILOT_CURVE_MIN_T` of travel it asks the gentle `(v_t^2 - v^2) / (2 v T)`. A real
    late curve — a large overspeed inside that same floored distance — still takes the whole floor."""
    v = 20.0
    near = CurveTarget(x=np.array([4.0]), v=np.array([v - 0.6]))
    a = curve_accel(v, 0.0, near)
    self.assertAlmostEqual(a, ((v - 0.6) ** 2 - v**2) / (2.0 * v * MOONPILOT_CURVE_MIN_T), delta=1e-9)
    self.assertGreater(a, 0.5 * MOONPILOT_CURVE_ACCEL_MIN)
    # the route's late sharp curve: 12.7 m/s, 10 m short of a 9 m/s sample
    late = CurveTarget(x=np.array([10.0]), v=np.array([9.0]))
    self.assertLess(10.0, 12.7 * MOONPILOT_CURVE_MIN_T)  # inside the floored distance
    self.assertEqual(curve_accel(12.7, 0.0, late), MOONPILOT_CURVE_ACCEL_MIN)

  def test_the_inactive_sentinel_is_accel_max(self):
    target = _targets(_path(0.004), True)
    self.assertEqual(curve_accel(25.0, 0.0, None), ACCEL_MAX)  # no candidate
    self.assertEqual(curve_accel(5.0, 0.0, target), ACCEL_MAX)  # every target above the ego speed
    self.assertEqual(curve_accel(25.0, float(target.x[-1]) + 1.0, target), ACCEL_MAX)  # all behind us


class TestHoldSpeed(unittest.TestCase):
  def test_it_holds_the_budget_speed_with_the_margin(self):
    curv = 0.008
    self.assertAlmostEqual(
      hold_speed(curv, 20.0, MOONPILOT_CURVE_A_LAT, False, True), math.sqrt(MOONPILOT_CURVE_HOLD_MARGIN * MOONPILOT_CURVE_A_LAT / curv), delta=1e-9
    )

  def test_every_state_where_the_measurement_cannot_speak(self):
    """`inf` is the term's off switch, and each of these is a reason to trust something else instead:
    a standstill, a paramsd that has not validated its own calibration (`vehicleParameters.valid` is
    false in a bare capnp message, which is how the maneuver plant and the existing tests stay
    inert), a speed too low for the steer angle to mean anything, and a curvature at the noise
    floor."""
    tau = 0.008
    self.assertEqual(hold_speed(tau, 20.0, MOONPILOT_CURVE_A_LAT, True, True), math.inf)
    self.assertEqual(hold_speed(tau, 20.0, MOONPILOT_CURVE_A_LAT, False, False), math.inf)
    self.assertEqual(hold_speed(tau, MOONPILOT_CURVE_HOLD_MIN_SPEED, MOONPILOT_CURVE_A_LAT, False, True), math.inf)
    self.assertEqual(hold_speed(MOONPILOT_CURVE_HOLD_MIN_CURVATURE / 2, 20.0, MOONPILOT_CURVE_A_LAT, False, True), math.inf)
    self.assertEqual(hold_speed(float("nan"), 20.0, MOONPILOT_CURVE_A_LAT, False, True), math.inf)


class TestLatAccelHold(unittest.TestCase):
  def test_it_is_proportional_on_the_speed_error(self):
    curv = 0.005
    v_hold = hold_speed(curv, 20.0, MOONPILOT_CURVE_A_LAT, False, True)
    self.assertAlmostEqual(lat_accel_hold(19.8, v_hold), 0.6 * (v_hold - 19.8), delta=1e-9)

  def test_it_clamps_at_the_terms_floor(self):
    v_hold = hold_speed(0.008, 20.0, MOONPILOT_CURVE_A_LAT, False, True)
    self.assertEqual(lat_accel_hold(20.0, v_hold), MOONPILOT_CURVE_ACCEL_MIN)

  def test_it_is_inactive_at_or_below_the_setpoint(self):
    self.assertEqual(lat_accel_hold(16.0, 16.0), ACCEL_MAX)
    self.assertEqual(lat_accel_hold(10.0, math.inf), ACCEL_MAX)


class TestPredictedLatAccel(unittest.TestCase):
  def test_it_reads_the_message_arrays(self):
    """`|κ| v^2` is `|orientationRate.z| * velocity.x`, evaluated at the estimator's pairing time."""
    model = _path(0.004, v_path=np.full(len(X_IDXS), 20.0))
    t = 1.0
    expected = 0.004 * float(np.interp(t, T_IDXS, np.full(len(T_IDXS), 20.0))) ** 2
    self.assertAlmostEqual(predicted_lat_accel(model, t), expected, delta=1e-6)

  def test_a_short_path_predicts_nothing(self):
    self.assertEqual(predicted_lat_accel(messaging.new_message("modelV2").modelV2), 0.0)


class TestLatAccelBiasEstimator(unittest.TestCase):
  def _run(self, est, predicted, measured, frames):
    for _ in range(frames):
      est.update(predicted, measured, True)
    return est

  def test_it_recovers_a_car_that_pulls_harder_than_predicted(self):
    """2.0 predicted against 2.5 realized is a ratio of 1.25, and the filter is the one-order lag the
    constants describe, so the value after N pairs is the closed form rather than a tolerance."""
    est = LatAccelBiasEstimator()
    delay_frames = est.delay_frames
    pairs = MOONPILOT_CURVE_BIAS_MIN_SAMPLES + int(4 * MOONPILOT_CURVE_BIAS_RC / DT_MDL)
    self._run(est, 2.0, 2.5, delay_frames + pairs)
    alpha = DT_MDL / (MOONPILOT_CURVE_BIAS_RC + DT_MDL)
    ratio = 2.5 / 2.0
    self.assertEqual(est.samples, pairs)
    self.assertAlmostEqual(est.estimate, ratio - (ratio - 1.0) * (1 - alpha) ** pairs, delta=1e-9)
    self.assertAlmostEqual(est.applied(), est.estimate, delta=1e-9)

  def test_before_the_sample_threshold_nothing_is_applied(self):
    est = LatAccelBiasEstimator()
    self._run(est, 2.0, 2.5, MOONPILOT_CURVE_BIAS_MIN_SAMPLES - 1)
    self.assertEqual(est.status, "measuring")
    self.assertEqual(est.applied(), 1.0)
    self.assertGreater(est.estimate, 1.0)  # the filter really has moved; it is simply not trusted

  def test_a_car_that_pulls_less_learns_a_value_it_cannot_use(self):
    """The one-sided clamp. A measurement below the prediction is the lateral controller failing to
    track or the model over-predicting, and either way the fork may not take *less* braking than the
    geometry says — so `estimate` records it and `applied()` stays 1.0."""
    est = LatAccelBiasEstimator()
    self._run(est, 2.0, 1.6, est.delay_frames + MOONPILOT_CURVE_BIAS_MIN_SAMPLES + int(4 * MOONPILOT_CURVE_BIAS_RC / DT_MDL))
    self.assertEqual(est.status, "estimated")
    self.assertLess(est.estimate, 1.0)
    self.assertEqual(est.applied(), 1.0)

  def test_the_applied_scale_is_bounded_above(self):
    est = LatAccelBiasEstimator()
    est.seed(5.0, MOONPILOT_CURVE_BIAS_MIN_SAMPLES)
    self.assertEqual(est.applied(), MOONPILOT_CURVE_BIAS_MAX)

  def test_a_seed_is_used_from_the_first_frame(self):
    est = LatAccelBiasEstimator()
    est.seed(1.3, MOONPILOT_CURVE_BIAS_MIN_SAMPLES)
    self.assertEqual(est.status, "estimated")
    self.assertAlmostEqual(est.applied(), 1.3, delta=1e-12)

  def test_an_invalid_frame_empties_the_queue(self):
    """Otherwise a prediction from before a disengage or a driver override would score a measurement
    from after it — two different cars in the same ratio."""
    est = LatAccelBiasEstimator()
    est.update(2.0, 2.0, True)
    self.assertEqual(len(est.predicted), 1)
    est.update(2.0, 2.0, False)
    self.assertEqual(len(est.predicted), 0)
    self.assertEqual(est.samples, 0)

  def test_straight_frames_teach_nothing(self):
    """Both magnitudes have to clear the floor: a pair of near-zero values is a ratio of noise."""
    below = MOONPILOT_CURVE_BIAS_MIN_LAT_ACCEL - 0.1
    est = LatAccelBiasEstimator()
    self._run(est, below, below, 2 * (est.delay_frames + 50))
    self.assertEqual(est.samples, 0)
    self.assertEqual(est.applied(), 1.0)

  def test_the_pairing_really_is_the_configured_delay_apart(self):
    """The queue's head, not the current sample: a prediction spike scores the measurement
    `delay_frames` later, so a prediction made about now is scored against what the car is doing when
    it arrives there."""
    est = LatAccelBiasEstimator()
    delay_frames = est.delay_frames
    est.update(5.0, 5.0, True)  # the spike, and the queue's head for the first pair
    for _ in range(delay_frames - 1):
      est.update(2.0, 5.0, True)
    self.assertEqual(est.samples, 0, "the queue filled early and a pair was scored off the wrong delay")
    est.update(2.0, 5.0, True)  # the measurement that pairs with the spike
    self.assertEqual(est.samples, 1)
    self.assertAlmostEqual(est.estimate, 5.0 / 5.0, delta=1e-12)

  def test_stamped_pairing_scores_the_prediction_made_about_the_measurement_moment(self):
    """The true lateral accel swings over a 3 s period; each frame predicts it 1 s ahead. Planner ticks drop out (100 ms
    at a time) and the measurement is stamped 40 ms after the frame, as transport makes it: every stamped pair is
    the right 1 s, so the ratio is 1.0, while the same stream paired by update count reads 1.04."""
    def a_true(t):
      return 4.0 + 3.0 * math.sin(2.0 * math.pi * t / 3.0)

    ticks = [100.0 + DT_MDL * k for k in range(1200) if k % 7 not in (3, 4)]
    est, counted = LatAccelBiasEstimator(), LatAccelBiasEstimator()
    for t in ticks:
      est.update(a_true(t + 1.0), a_true(t + 0.04), True, capture_t=t, measured_t=t + 0.04)
      counted.update(a_true(t + 1.0), a_true(t + 0.04), True)
    self.assertGreater(est.samples, 300)
    self.assertAlmostEqual(est.estimate, 1.0, delta=0.005)
    self.assertGreater(abs(counted.estimate - 1.0), 0.02, "the fixture no longer separates the two pairings")

  def test_stamped_pairing_skips_a_measurement_with_no_prediction_near_it(self):
    est = LatAccelBiasEstimator()
    for k in range(10):
      est.update(2.0, 5.0, True, capture_t=100.0 + DT_MDL * k, measured_t=100.0 + DT_MDL * k)
    self.assertEqual(est.samples, 0)  # nothing is a second old yet
    est.update(2.0, 5.0, True, capture_t=100.5, measured_t=100.0 + MOONPILOT_CURVE_BIAS_T)
    self.assertEqual(est.samples, 1)
    # the same measurement again is not a second sample, nor is one with no frame a second before it
    est.update(2.0, 5.0, True, capture_t=100.55, measured_t=100.0 + MOONPILOT_CURVE_BIAS_T)
    est.update(2.0, 5.0, True, capture_t=100.6, measured_t=103.0)
    self.assertEqual(est.samples, 1)

  def test_a_missing_stamp_is_the_update_count_pairing(self):
    for stamps in ({"capture_t": 100.0}, {"measured_t": 100.0}, {"capture_t": None, "measured_t": None},
                   {"capture_t": float("nan"), "measured_t": 100.0}):
      with self.subTest(**stamps):
        est = LatAccelBiasEstimator()
        est.update(5.0, 5.0, True, **stamps)
        for _ in range(est.delay_frames - 1):
          est.update(2.0, 5.0, True, **stamps)
        self.assertEqual(est.samples, 0)
        est.update(2.0, 5.0, True, **stamps)
        self.assertEqual(est.samples, 1)
        self.assertAlmostEqual(est.estimate, 1.0, delta=1e-12)

  def test_the_model_grid_is_the_paths_own(self):
    """The target arrays are indexed on the model's grid, which is what makes `x` a distance rather
    than a sample count."""
    self.assertEqual(len(MOONPILOT_CURVE_T_IDX), len(T_IDXS))
    self.assertAlmostEqual(MOONPILOT_CURVE_MIN_PATH_SPEED, 1.0, delta=1e-12)


class TestLatAccelBiasTrackingGate(unittest.TestCase):
  """The planner only learns from the fork's torque logger when that logger says it tracked."""

  @staticmethod
  def _inputs():
    from moonpilot.tests.harness import inputs, path

    return inputs(
      v_ego=20.0,
      path=path(20.0, 0.006),
      steer_angle_deg=10.0,
      vp_valid=True,
      steer_ratio=15.0,
      stiffness_factor=1.0,
    )

  @classmethod
  def _samples(cls, torque=None):
    from moonpilot.tests.harness import planner as make_planner

    sm = cls._inputs()
    if torque is not None:
      sm['controlsState'].lateralControlState.torqueState = torque
    planner = make_planner()
    for _ in range(planner.lat_bias.delay_frames + MOONPILOT_CURVE_BIAS_MIN_SAMPLES):
      planner.update(sm)
    return planner.lat_bias.samples

  def test_a_saturated_torque_log_does_not_teach_bias(self):
    torque = log.ControlsState.LateralTorqueState.new_message(
      version=1000,
      active=True,
      saturated=True,
      actualLateralAccel=2.0,
      desiredLateralAccel=2.0,
    )
    self.assertEqual(self._samples(torque), 0)

  def test_an_in_tolerance_active_torque_log_teaches_bias(self):
    torque = log.ControlsState.LateralTorqueState.new_message(
      version=1000,
      active=True,
      saturated=False,
      actualLateralAccel=2.0,
      desiredLateralAccel=2.0 + MOONPILOT_CURVE_BIAS_TRACKING_TOLERANCE / 2,
    )
    self.assertGreater(self._samples(torque), 0)

  def test_a_non_torque_union_member_keeps_learning(self):
    self.assertGreater(self._samples(), 0)


if __name__ == "__main__":
  unittest.main()
