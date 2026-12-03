"""Curve-speed and squeeze policy tests, through the planner seam.

Split out of `test_longitudinal.py` for the 120 KB size gate; helpers live there.
"""

import math
import time
import unittest
from unittest import mock

import numpy as np

from opendbc.car.interfaces import ACCEL_MIN
from opendbc.car.vehicle_model import VehicleModel
from openpilot.cereal import custom
from openpilot.common.realtime import DT_MDL
from openpilot.selfdrive.modeld.constants import ModelConstants

from moonpilot.corridor import MOONPILOT_SQUEEZE_ACCEL_MIN, MOONPILOT_SQUEEZE_FULL_WIDTH, MOONPILOT_SQUEEZE_MIN_WIDTH
from moonpilot.curve import (
  MOONPILOT_CURVE_A_LAT,
  MOONPILOT_CURVE_ACCEL_MIN,
  MOONPILOT_CURVE_BIAS_KEY,
  MOONPILOT_CURVE_BIAS_MIN_SAMPLES,
  MOONPILOT_CURVE_EXIT_JERK,
  MOONPILOT_CURVE_EXIT_LAT_ACCEL,
  MOONPILOT_CURVE_HOLD_MARGIN,
  MOONPILOT_CURVE_K_HOLD,
  MOONPILOT_CURVE_PATH_MAX_AGE,
  curve_accel,
  curve_targets,
  lat_accel_hold,
)
from moonpilot.jerk import (
  MOONPILOT_LONG_JERK_MIN_SAMPLES,
  MOONPILOT_LONG_JERK_SCALE_KEY,
)
from moonpilot.learned import PERSIST_EVERY
from moonpilot.longitudinal import MOONPILOT_COAST_FLAT_ACCEL, coast_accel
from moonpilot.jerk import MOONPILOT_BRAKE_EXIT_JERK, MOONPILOT_JERK_RAMP_V, MOONPILOT_JERK_UP
from moonpilot.tests.harness import Source, car_params, inputs, lead as make_lead, path, planner as make_planner


class TestCurveSpeed(unittest.TestCase):
  """`MoonpilotCurveSpeed`, through the planner's own seam (`moonpilot/tests/test_curve.py` holds the
  pure math). The two things worth pinning here are the inertness — no path arrays, or a paramsd that
  has not validated its calibration, is exactly the planner this fork had before this existed — and
  that both terms reach the command *and* the published rollout.

  `_inputs` leaves `vehicleParameters.valid` false and the path arrays empty by default, which is also
  why the maneuver suite in `test_longitudinal.py` is untouched: its plant fills `position` and `velocity` but never
  `orientationRate`, and its `vehicleParameters` message is bare.
  """

  V_EGO = 20.0
  # A curve the car can hold at the budget: 1 / 0.006 is a 167 m radius, and at 20 m/s the in-curve
  # setpoint lands below the ego speed by ~1.34 m/s, i.e. inside the term's proportional range rather
  # than pinned on its floor — so the test reads the gain, not the clamp.
  KAPPA = 0.006

  @staticmethod
  def _steer_angle_for(curvature: float, v_ego: float) -> float:
    """The steering angle whose *measured* curvature is `curvature`: `controlsd` and this planner both
    read `-VM.calc_curvature(radians(angle), v, roll)`, and `get_steer_from_curvature` is that model's
    own inverse, so the angle is exact rather than fitted."""
    vm = VehicleModel(car_params())
    vm.update_params(1.0, 15.0)
    return math.degrees(vm.get_steer_from_curvature(-curvature, v_ego, 0.0))

  def _ramp_curve(self, v_path, onset, ramp=40.0, curvature=0.004):
    """A curve that ramps in over `ramp` meters from `onset` and then holds — the shape a path has, and
    the shape the jerk ceiling is meant for. A step would be read as a jerk spike by `np.gradient`."""
    x, _, _ = path(v_path, 0.0)
    return path(v_path, np.clip((x - onset) / ramp, 0.0, 1.0) * curvature)

  # The curve the closed loop flies at, and the road layout it sits on: the car starts `START_ONSET`
  # meters short of a curve that ramps in over `RAMP` and then holds. The set speed is the starting
  # speed, so nothing accelerates on the way in and the approach is the feature's alone.
  CLOSED_LOOP_ONSET = 150.0
  CLOSED_LOOP_V0 = 25.0
  CLOSED_LOOP_RAMP = 40.0
  CLOSED_LOOP_KAPPA = 0.004

  def _fly_to_the_curve(self, scale=None, curvature=None):
    """The closed loop: the path is rebuilt each frame from the car's own travel, so the curve is a
    fixed piece of road, and the speed is integrated from the command. Returns the speed where the
    curve reaches full strength (the end of its ramp — measuring at the ramp's *start* would measure a
    target speed that is still rising), the deepest command, and the speeds along the way."""
    curvature = self.CLOSED_LOOP_KAPPA if curvature is None else curvature
    v_ego, travel = self.CLOSED_LOOP_V0, 0.0
    planner = make_planner()
    if scale is not None:
      planner.lat_bias.seed(scale, MOONPILOT_CURVE_BIAS_MIN_SAMPLES)
    speeds, deepest = [v_ego], 0.0
    for _ in range(4000):
      x, _, _ = path(v_ego, 0.0)
      road_path = path(v_ego, np.clip((x + travel - self.CLOSED_LOOP_ONSET) / self.CLOSED_LOOP_RAMP, 0.0, 1.0) * curvature)
      planner.update(inputs(v_ego=v_ego, v_cruise_kph=self.CLOSED_LOOP_V0 * 3.6, path=road_path, standstill=v_ego < 0.05))
      self.assertGreaterEqual(planner.output_a_target, MOONPILOT_CURVE_ACCEL_MIN - 1e-9)
      deepest = min(deepest, planner.output_a_target)
      v_ego = max(0.0, v_ego + planner.output_a_target * DT_MDL)
      travel += v_ego * DT_MDL
      speeds.append(v_ego)
      if travel >= self.CLOSED_LOOP_ONSET + self.CLOSED_LOOP_RAMP:
        return v_ego, deepest, np.array(speeds)
    self.fail("the car never reached the curve")

  def test_no_path_arrays_is_the_planner_without_the_feature(self):
    """The inertness statement the maneuver suite rests on: a model message with no path gives no
    candidate at all, so the command is identical with the feature on and off."""
    self.assertIsNone(curve_targets(inputs()['modelV2'], True))
    on, off = make_planner(), make_planner(params_on=False)
    for _ in range(20):
      on.update(inputs())
      off.update(inputs())
    self.assertAlmostEqual(on.output_a_target, off.output_a_target, delta=1e-12)
    self.assertEqual(on.source, off.source)

  def test_the_toggle_off_is_the_cruise_planner_with_a_path_present(self):
    """The other half of the inertness: the same curved path with the feature off is the planner
    without the feature, still cruising to its set speed."""
    path = self._ramp_curve(30.0, 60.0)
    off = make_planner(params_on=False)
    for _ in range(20):
      off.update(inputs(v_ego=30.0, v_cruise_kph=130.0, path=path))
    self.assertGreater(off.output_a_target, 0.0)
    self.assertEqual(off.source, Source.cruise)

  def test_it_pre_brakes_before_the_curve(self):
    """The pre-brake is the stopping floor's own kinematics against the curve's distance: from 30 m/s
    towards a target of `sqrt(A_LAT / 0.004)` it is negative at any distance the preview admits, and
    bounded by the term's own floor rather than by `ACCEL_MIN`."""
    planner = make_planner()
    for _ in range(40):
      planner.update(inputs(v_ego=30.0, path=self._ramp_curve(30.0, 60.0)))
    self.assertLess(planner.output_a_target, 0.0)
    self.assertGreaterEqual(planner.output_a_target, MOONPILOT_CURVE_ACCEL_MIN - 1e-9)
    self.assertEqual(planner.source, Source.cruise)

  def test_the_path_age_is_the_consuming_tick_not_the_publish_stamp(self):
    """`recv_time` is stamped when the planner reads the message — msgq buffers, so it is the age the
    shift must use — and the publish lag is only the fallback for a clock that does not line up with
    the stamps. The two are not the same number: measured over the corpus, the interval from the
    model publish to the plan's own send is ~16 ms median on top of the ~31 ms publish lag."""
    path = self._ramp_curve(30.0, 20.0, curvature=0.0022)

    def command(**ages):
      planner = make_planner()
      for _ in range(40):
        planner.update(inputs(v_ego=30.0, path=path, **ages))
      return planner.output_a_target

    plain = command(model_age_s=0.05)
    tick = command(model_age_s=0.05, recv_age_s=0.03)  # the tick sees 0.08 s
    self.assertLess(tick, plain, "the tick anchor did not deepen the pre-brake")
    self.assertAlmostEqual(tick, command(model_age_s=0.08), delta=1e-12)

  def test_an_unusable_clock_falls_back_to_the_publish_lag(self):
    """A replay reads wall time against a log's stamps, so its tick age is absurd; the publish lag is
    computable from the stamps alone and is the fallback. A tick that is merely *late* — past
    `MOONPILOT_CURVE_PATH_MAX_AGE` but inside the sanity bound — is a real staleness and drops the
    shift instead, the same direction the bound always had."""
    path = self._ramp_curve(30.0, 20.0, curvature=0.0022)

    def command(**ages):
      planner = make_planner()
      for _ in range(40):
        planner.update(inputs(v_ego=30.0, path=path, **ages))
      return planner.output_a_target

    plain = command(model_age_s=0.05)
    self.assertAlmostEqual(command(model_age_s=0.05, recv_age_s=1e6), plain, delta=1e-12)
    self.assertAlmostEqual(command(model_age_s=0.05, recv_age_s=0.5), command(model_age_s=0.0), delta=1e-12)

  def test_the_pre_brake_is_the_terms_own_floor_at_the_deepest_point(self):
    """At 30 m/s even a 60 m approach to the 250 m-radius curve's ~20.6 m/s target needs more than the term's authority, so
    what bounds this is `MOONPILOT_CURVE_ACCEL_MIN` and not the geometry — the actuator's own
    `ACCEL_MIN` is never reached, which is the point of the term's floor."""
    planner = make_planner()
    for _ in range(40):
      planner.update(inputs(v_ego=30.0, path=self._ramp_curve(30.0, 60.0)))
    self.assertAlmostEqual(planner.output_a_target, MOONPILOT_CURVE_ACCEL_MIN, delta=1e-6)
    self.assertGreater(MOONPILOT_CURVE_ACCEL_MIN, ACCEL_MIN)

  def test_the_closed_loop_arrives_at_the_target(self):
    """Flown, not sampled: the arrival bound is the target plus 1 m/s of slack for the jerk-limited
    onset, and the floor is well below it — the term is a braking authority that converges on the
    target, not a speed limiter with its own dynamics.

    `MOONPILOT_CURVE_PREVIEW_T` admits 4 s of path, ~100 m at 25 m/s, and slowing 25 to 20.62 at the
    term's -1.5 m/s^2 floor needs about 67 m, so the approach is inside the term's authority. At 30 m/s the
    same arithmetic does not close — 158 m of braking against a 117 m preview — which is why this
    flies at 25.
    """
    v_target = math.sqrt(MOONPILOT_CURVE_A_LAT / self.CLOSED_LOOP_KAPPA)
    arrival, deepest, speeds = self._fly_to_the_curve()
    self.assertLessEqual(arrival, v_target + 1.0)
    self.assertGreaterEqual(arrival, 14.0)
    self.assertGreaterEqual(deepest, MOONPILOT_CURVE_ACCEL_MIN - 1e-9)
    # it braked on the way in rather than arriving at the curve at its starting speed
    self.assertLess(arrival, self.CLOSED_LOOP_V0 - 1.0)
    self.assertTrue(np.all(np.diff(speeds) <= 1e-9), "the speed rose on the way in")

  def test_a_learned_scale_slows_the_arrival_and_below_one_is_ignored(self):
    """The one-sided clamp, end to end: seeded above 1.0 the car plans for a tighter curve and arrives
    slower, and seeded below it the scale is not a scale — `applied()` floors at 1.0, because the
    opposite direction would hand the feature less braking than the geometry justifies."""
    plain, _, _ = self._fly_to_the_curve()
    biased, _, _ = self._fly_to_the_curve(scale=1.4)
    ignored, _, _ = self._fly_to_the_curve(scale=0.7)
    self.assertLess(biased, plain)
    self.assertAlmostEqual(ignored, plain, delta=1e-9)

  def test_the_in_curve_hold_brakes_with_no_path_at_all(self):
    """The in-curve regulator needs no preview: the curvature is the one the car is *pulling*, from the
    steer angle and the vehicle model. This input carries no path arrays, so nothing but this term can
    be braking.

    The command is the term evaluated where the car will be at the actuator delay — every candidate in
    this planner is, and here that is visible in the magnitude: a proportional gain on a speed that the
    command itself moves solves to `K * (v_hold - v_ego) / (1 + K * action_t)`, i.e. 0.536 of the error
    rather than 0.6. Pinned rather than tolerated, because it is the composition the whole planner
    rests on.
    """
    planner = make_planner()
    angle = self._steer_angle_for(self.KAPPA, self.V_EGO)
    sm = inputs(v_ego=self.V_EGO, steer_angle_deg=angle, vp_valid=True, steer_ratio=15.0, stiffness_factor=1.0)
    self.assertEqual(len(sm['modelV2'].position.x), 0, "the input was meant to carry no path at all")
    for _ in range(60):
      planner.update(sm)
    v_hold = math.sqrt(MOONPILOT_CURVE_HOLD_MARGIN * MOONPILOT_CURVE_A_LAT / self.KAPPA)
    gain, action_t = MOONPILOT_CURVE_K_HOLD, car_params().longitudinalActuatorDelay + DT_MDL
    expected = max(gain * (v_hold - self.V_EGO) / (1.0 + gain * action_t), MOONPILOT_CURVE_ACCEL_MIN)
    self.assertAlmostEqual(planner.output_a_target, expected, delta=0.01)
    # the unprojected value the term itself computes, for the reader: deeper, and not what is delivered
    self.assertLess(lat_accel_hold(self.V_EGO, v_hold), planner.output_a_target)

  def test_the_in_curve_hold_needs_a_validated_paramsd(self):
    """`vehicleParameters.valid` is paramsd's own composition of its sensor, angle-offset and roll
    validity, and it is false in a bare capnp message — which is what keeps this term out of the
    maneuver plant and out of every existing test that passes a steer angle. Unvalidated, this input
    is the planner with the feature off: the steer angle still reaches `cruise_accel`'s cornering
    budget, and nothing else.
    """
    angle = self._steer_angle_for(self.KAPPA, self.V_EGO)
    input_values = {"v_ego": self.V_EGO, "steer_angle_deg": angle, "steer_ratio": 15.0, "stiffness_factor": 1.0}
    held = make_planner()
    for _ in range(60):
      held.update(inputs(vp_valid=True, **input_values))
    self.assertLess(held.output_a_target, 0.0)

    unvalidated = make_planner()
    for _ in range(60):
      unvalidated.update(inputs(vp_valid=False, **input_values))
    off = make_planner(overrides={"MoonpilotCurveSpeed": False})
    for _ in range(60):
      off.update(inputs(vp_valid=True, **input_values))
    self.assertAlmostEqual(unvalidated.output_a_target, off.output_a_target, delta=1e-12)

  def test_the_in_curve_hold_is_inert_at_low_speed(self):
    """Below `MOONPILOT_CURVE_HOLD_MIN_SPEED` the steer angle implies curvatures no plan should chase,
    so the term is off and the cruise term governs."""
    planner = make_planner()
    angle = self._steer_angle_for(self.KAPPA, 3.0)
    for _ in range(60):
      planner.update(inputs(v_ego=3.0, steer_angle_deg=angle, vp_valid=True, steer_ratio=15.0, stiffness_factor=1.0))
    self.assertGreater(planner.output_a_target, 0.0)

  def test_the_bench_correction_reaches_the_budget(self):
    """A bank adds budget to a left turn and takes it from a right one, so the same measured curvature
    on a banked road asks for a different speed. One angle, two rolls, two commands."""
    angle = self._steer_angle_for(self.KAPPA, self.V_EGO)
    commands = []
    for roll in (-0.05, 0.05):
      planner = make_planner()
      for _ in range(60):
        planner.update(inputs(v_ego=self.V_EGO, steer_angle_deg=angle, vp_valid=True, steer_ratio=15.0, stiffness_factor=1.0, roll=roll))
      commands.append(planner.output_a_target)
    self.assertNotAlmostEqual(commands[0], commands[1], delta=0.01)

  def test_the_bias_only_learns_while_lateral_is_ours(self):
    """What makes the learned scale a measurement of this car rather than of whoever is steering: a
    disengaged or overridden frame pairs a prediction about the model's path with a measurement of the
    driver's own steering, so it teaches nothing."""
    road_path = path(self.V_EGO, self.KAPPA)
    angle = self._steer_angle_for(self.KAPPA, self.V_EGO)
    input_values = {"v_ego": self.V_EGO, "path": road_path, "steer_angle_deg": angle, "vp_valid": True, "steer_ratio": 15.0, "stiffness_factor": 1.0}

    learned = make_planner()
    for _ in range(100):
      learned.update(inputs(**input_values))
    self.assertGreater(learned.lat_bias.samples, 0)

    for disengaged_kwargs in ({"lat_active": False}, {"steering_pressed": True}):
      with self.subTest(**disengaged_kwargs):
        planner = make_planner()
        for _ in range(100):
          planner.update(inputs(**input_values, **disengaged_kwargs))
        self.assertEqual(planner.lat_bias.samples, 0)

  def test_the_path_is_referenced_from_the_frame_the_model_saw(self):
    """`modelV2.position.x` is measured from the pose of the frame the model saw — `T_IDXS` is
    published unshifted (`fill_model_msg.py:84`) — while every candidate in the `min` is evaluated at
    model publish + `action_t`, which is where `lead_age` puts the lead pair. So the pre-brake has to
    read the path `v_ego * (logMonoTime - timestampEof)` of the way in, or it brakes as if the car
    were still where that frame was taken. Measured publish lag over seven corpus segments: 29 ms
    median, 34 p95, 38 max — ~0.9 m at 30 m/s.

    The geometry is chosen so the answer is the term's own arithmetic rather than its floor: a 40 m
    ramp to a 250 m radius starting 20 m out, at 30 m/s, where one sample binds at ~66 m and the ask
    is ~-0.25 m/s². A 3 m shift (the bound, 0.1 s) is then `|a| * 3 / 66` ≈ 0.013 deeper.
    """
    path = self._ramp_curve(30.0, 20.0, curvature=0.0022)

    def settle(age):
      planner = make_planner()
      for _ in range(40):
        planner.update(inputs(v_ego=30.0, path=path, model_age_s=age))
      return planner

    plain, shifted = settle(0.0), settle(0.1)
    delta = plain.output_a_target - shifted.output_a_target
    self.assertEqual(shifted.source, plain.source)
    self.assertGreater(delta, 0.005, "the shift did not reach the command")
    self.assertLess(delta, 0.05, "the shift moved the command by more than the term's own arithmetic")
    self.assertLess(float(shifted.a_desired_trajectory.min()), float(plain.a_desired_trajectory.min()))

  def test_the_path_age_is_bounded_and_absent_stamps_are_the_old_planner(self):
    """Two model periods, the same bound `moonpilot/curvature.py` puts on the age of this same
    message: past it the shift is dropped rather than extrapolated, and a missing, zero or impossible
    stamp is the zero shift this planner had before it existed. That direction matters — a shift that
    is too large empties the pre-brake's binding set, which stops it asking at all — so the guard is a
    window rather than `max(0.0, ...)`."""
    path = self._ramp_curve(30.0, 20.0, curvature=0.0022)

    def command(sm):
      planner = make_planner()
      for _ in range(40):
        planner.update(sm)
      return planner.output_a_target

    plain = command(inputs(v_ego=30.0, path=path))
    for age in (MOONPILOT_CURVE_PATH_MAX_AGE + 1e-9, 0.5):
      with self.subTest(model_age_s=age):
        self.assertAlmostEqual(command(inputs(v_ego=30.0, path=path, model_age_s=age)), plain, delta=1e-9)

    unset = inputs(v_ego=30.0, path=path, model_age_s=0.1)
    unset['modelV2'].timestampEof = 0  # a message that never carried one
    self.assertAlmostEqual(command(unset), plain, delta=1e-9)

    no_stamp = inputs(v_ego=30.0, path=path, model_age_s=0.1)
    no_stamp.logMonoTime.pop('modelV2')  # a bare dict, as the maneuver plant hands the planner
    no_stamp.recv_time.pop('modelV2')  # and no tick stamp: the tick anchor is the primary one now
    self.assertAlmostEqual(command(no_stamp), plain, delta=1e-9)

  def test_the_rollout_carries_the_curve(self):
    """The published plan is the policy the command came from, so the rollout has to see the same
    terms — otherwise the plan reads as if the car were still cruising."""
    planner = make_planner()
    for _ in range(40):
      planner.update(inputs(v_ego=30.0, path=self._ramp_curve(30.0, 60.0)))
    self.assertLess(float(planner.a_desired_trajectory.min()), 0.0)
    self.assertTrue(np.all(np.diff(planner.v_desired_trajectory) <= 1e-9))

    without = make_planner()
    for _ in range(40):
      without.update(inputs(v_ego=30.0))
    self.assertTrue(np.all(without.a_desired_trajectory >= 0.0))
    self.assertTrue(np.all(np.diff(without.v_desired_trajectory) >= -1e-9))

  def test_the_exit_rebuilds_the_positive_ask_at_the_exit_jerk(self):
    """Route 000003f8 segment 0: below set speed the command went -1.50 -> +1.17 within 2 s of a curve
    letting go, the positive ask behind the comfort jerk, and the car pulled +1.35 m/s^2 with 20 degrees
    of wheel still in. Once the curve terms stop braking with the car still cornering, the positive ask
    rebuilds from zero at `MOONPILOT_CURVE_EXIT_JERK`: at k frames after the release it is at most
    `JERK * k * dt`, so +0.5 takes ~2 s where the positive ramp alone gets there in ~1 s. The ramp only
    ever caps the positive side and is armed only by braking, so a straight road that never braked is
    the planner without it, frame for frame."""
    v_ego, v_cruise_kph = 20.0, 108.0
    straight = path(v_ego, 0.0)
    # 0.003 1/m at 20 m/s is 1.2 m/s^2 of measured lateral: the wheel is still in, inside the cruise
    # term's own turn budget. `vp_valid` stays false so the in-curve hold term is off and only the exit
    # ramp shapes the command.
    cornering = {"steer_angle_deg": self._steer_angle_for(0.003, v_ego), "steer_ratio": 15.0, "stiffness_factor": 1.0}
    self.assertGreater(0.003 * v_ego**2, MOONPILOT_CURVE_EXIT_LAT_ACCEL)
    planner = make_planner()
    for _ in range(40):
      planner.update(inputs(v_ego=v_ego, v_cruise_kph=v_cruise_kph, path=self._ramp_curve(v_ego, 30.0, curvature=0.01)))
    self.assertAlmostEqual(planner.output_a_target, MOONPILOT_CURVE_ACCEL_MIN, delta=1e-6)
    exit_cmds = []
    for k in range(1, 61):
      planner.update(inputs(v_ego=v_ego, v_cruise_kph=v_cruise_kph, path=straight, **cornering))
      exit_cmds.append(planner.output_a_target)
      self.assertLessEqual(planner.output_a_target, MOONPILOT_CURVE_EXIT_JERK * k * DT_MDL + 1e-9, f"frame {k} after the release")
    self.assertGreater(exit_cmds[-1], 0.5)  # it does rebuild, to the cruise rung's side of +0.5

    def cruise(planner):
      cmds = []
      for _ in range(20):
        planner.update(inputs(v_ego=v_ego, v_cruise_kph=v_cruise_kph, path=straight))
        cmds.append(planner.output_a_target)
      return cmds

    with mock.patch("moonpilot.longitudinal.MOONPILOT_CURVE_EXIT_JERK", math.inf):
      uncapped = cruise(make_planner())
    self.assertEqual(cruise(make_planner()), uncapped)
    # the step out of zero is the comfort jerk in both; past it the capped arm rebuilds at the exit jerk and the uncapped
    # one at the positive ramp, four times faster
    self.assertAlmostEqual(uncapped[0], MOONPILOT_JERK_UP * DT_MDL, places=9)
    positive = next(i for i, c in enumerate(exit_cmds) if c > 0.0)
    self.assertAlmostEqual(float(np.median(np.diff(exit_cmds[positive + 1:]))), MOONPILOT_CURVE_EXIT_JERK * DT_MDL, places=9)
    self.assertAlmostEqual(float(np.median(np.diff(uncapped[1:]))), MOONPILOT_JERK_RAMP_V[-1] * DT_MDL, places=9)

  def test_a_straight_wheel_with_no_curve_ahead_rebuilds_at_the_brake_exit_jerk(self):
    """Route 00000408: a predicted intersection turn the car never took asked -0.04..-0.32 m/s^2 with the
    wheel at 3 degrees, and the slow exit ramp then held a pull-away near zero for 5 s while the cruise
    term asked +1.5. With the wheel straight and nothing on the path that would brake at the set speed,
    the ramp rebuilds at `MOONPILOT_BRAKE_EXIT_JERK`, the driver's own post-brake pace; a curve still
    ahead keeps the slow ramp, so a pre-brake that has met its target cannot re-accelerate into the curve."""
    v_ego, v_cruise_kph = 20.0, 108.0
    ahead = self._ramp_curve(v_ego, 20.0, curvature=0.0027)  # inside the 4 s preview at 20 m/s
    target = curve_targets(inputs(path=ahead)['modelV2'], True)
    self.assertGreaterEqual(curve_accel(v_ego, 0.0, target), 0.0)  # not braking at the current speed
    self.assertLess(curve_accel(v_cruise_kph / 3.6, 0.0, target), 0.0)  # but it would at the set speed

    def exit_after_brake(path):
      planner = make_planner()
      for _ in range(40):
        planner.update(inputs(v_ego=v_ego, v_cruise_kph=v_cruise_kph, path=self._ramp_curve(v_ego, 30.0, curvature=0.01)))
      cmds = []
      for _ in range(40):
        planner.update(inputs(v_ego=v_ego, v_cruise_kph=v_cruise_kph, path=path))
        cmds.append(planner.output_a_target)
      return cmds

    # Out of -1.5 the up-jerk governs either way until the command crosses zero; past it the slow ramp
    # holds +0.5 at 2 s and the straight wheel's rebuild is clearly ahead of it, inside its own ramp.
    clear = exit_after_brake(path(v_ego, 0.0))
    curve_still_ahead = exit_after_brake(ahead)
    self.assertGreater(clear[-1], curve_still_ahead[-1] + 0.1)
    for k, cmd in enumerate(clear, start=1):
      self.assertLessEqual(cmd, MOONPILOT_BRAKE_EXIT_JERK * k * DT_MDL + 1e-9, f"frame {k} after the release")
    for k, cmd in enumerate(curve_still_ahead, start=1):
      self.assertLessEqual(cmd, MOONPILOT_CURVE_EXIT_JERK * k * DT_MDL + 1e-9, f"frame {k} after the release")

  def test_the_learned_scale_persists(self):
    """The value handed to the next drive, on the estimator's own cadence and gate: a trusted
    estimate only, so an unestimated one never becomes the next boot's scale."""
    planner = make_planner()
    planner.lat_bias.seed(1.2, MOONPILOT_CURVE_BIAS_MIN_SAMPLES)
    for _ in range(PERSIST_EVERY):
      planner.update(inputs())
    self.assertEqual(planner.params.puts.get(MOONPILOT_CURVE_BIAS_KEY), 1.2)

    measuring = make_planner()
    for _ in range(PERSIST_EVERY):
      measuring.update(inputs())
    self.assertNotIn(MOONPILOT_CURVE_BIAS_KEY, measuring.params.puts)

  def test_the_longitudinal_jerk_scale_persists_only_after_estimation(self):
    # A brake press keeps the learner from teaching on the planner's own ramp out of rest, which has no road response
    # in this fixture: what is pinned is persistence of the seed, not learning.
    def pressed():
      sm = inputs()
      sm["carState"].brakePressed = True
      return sm

    planner = make_planner()
    planner.long_jerk.seed(0.75, MOONPILOT_LONG_JERK_MIN_SAMPLES)
    for _ in range(PERSIST_EVERY):
      planner.update(pressed())
    self.assertAlmostEqual(planner.params.puts.get(MOONPILOT_LONG_JERK_SCALE_KEY), 0.75, places=9)

    measuring = make_planner()
    for _ in range(PERSIST_EVERY):
      measuring.update(inputs())
    self.assertNotIn(MOONPILOT_LONG_JERK_SCALE_KEY, measuring.params.puts)


class TestSqueeze(unittest.TestCase):
  """`MoonpilotSqueeze`, through the planner's own seam (`test_corridor.py` holds the pure math).

  The inertness statement is the same one curve rests on: no road edges (the default `_inputs`,
  which is also what upstream's maneuver plant fills) is exactly the planner this fork had before
  this existed, feature on or off — and a pinched corridor with the toggle off is too.
  """

  @staticmethod
  def _edges(width, xs=None):
    xs = list(np.asarray(xs if xs is not None else ModelConstants.X_IDXS, dtype=float))
    half = float(width) / 2.0
    return (xs, [-half] * len(xs)), (xs, [half] * len(xs))

  def test_narrow_corridor_adds_bounded_braking(self):
    edges = self._edges(MOONPILOT_SQUEEZE_FULL_WIDTH - 1.0)
    on = make_planner()
    off = make_planner(overrides={"MoonpilotSqueeze": False})
    for _ in range(20):
      on.update(inputs(road_edges=edges))
      off.update(inputs(road_edges=edges))
    self.assertLess(on.output_a_target, off.output_a_target)
    self.assertGreaterEqual(on.output_a_target, MOONPILOT_SQUEEZE_ACCEL_MIN - 1e-9)
    self.assertEqual(on.source, off.source)  # still the cruise slot

  def test_wide_corridor_is_the_planner_without_the_feature(self):
    edges = self._edges(MOONPILOT_SQUEEZE_FULL_WIDTH + 2.0)
    on, off = make_planner(), make_planner(overrides={"MoonpilotSqueeze": False})
    for _ in range(20):
      on.update(inputs(road_edges=edges))
      off.update(inputs(road_edges=edges))
    self.assertAlmostEqual(on.output_a_target, off.output_a_target, delta=1e-12)

  def test_no_road_edges_is_inert_even_when_on(self):
    on, off = make_planner(), make_planner(overrides={"MoonpilotSqueeze": False})
    for _ in range(20):
      on.update(inputs())
      off.update(inputs())
    self.assertAlmostEqual(on.output_a_target, off.output_a_target, delta=1e-12)

  def test_toggle_off_is_inert_on_a_pinch(self):
    edges = self._edges(MOONPILOT_SQUEEZE_MIN_WIDTH)
    off = make_planner(overrides={"MoonpilotSqueeze": False})
    baseline = make_planner(overrides={"MoonpilotSqueeze": False})
    for _ in range(20):
      off.update(inputs(road_edges=edges))
      baseline.update(inputs())
    self.assertAlmostEqual(off.output_a_target, baseline.output_a_target, delta=1e-12)

  def test_valid_ego_pose_uses_the_rolling_history(self):
    """With a valid pose the planner pushes into `RollingCorridor`; without one it clears and
    falls back to single-frame. Both must still add the bounded brake on a pinch."""
    edges = self._edges(MOONPILOT_SQUEEZE_FULL_WIDTH - 1.0)
    on = make_planner()
    # Give the harness's moonpilotState a valid egoPose at the origin.
    pose_msg = custom.MoonpilotState.new_message()
    pose_msg.egoPose.valid = True
    pose_msg.egoPose.x = 0.0
    pose_msg.egoPose.y = 0.0
    pose_msg.egoPose.yaw = 0.0
    for _ in range(20):
      pose_msg.egoPose.monoTime = time.monotonic_ns()
      sm = inputs(road_edges=edges)
      sm["moonpilotState"] = pose_msg
      sm.valid["moonpilotState"] = True
      sm.alive["moonpilotState"] = True
      on.update(sm)
    self.assertLess(on.output_a_target, 0.0)
    self.assertGreaterEqual(on.output_a_target, MOONPILOT_SQUEEZE_ACCEL_MIN - 1e-9)

  def test_invalid_pose_falls_back_to_single_frame(self):
    edges = self._edges(MOONPILOT_SQUEEZE_FULL_WIDTH - 1.0)
    on = make_planner()
    # moonpilotState present but egoPose.valid false (the default SubMaster case).
    for _ in range(5):
      on.update(inputs(road_edges=edges))
    self.assertGreaterEqual(on.output_a_target, MOONPILOT_SQUEEZE_ACCEL_MIN - 1e-9)


class TestPlannerInputs(unittest.TestCase):
  """What the planner reads each frame: pose validity, the radar frame's freshness, and what the learners are fed."""

  def _settle(self, pitch=0.0, pose=True, vp_valid=True, frames=150):
    planner = make_planner()
    for _ in range(frames):
      sm = inputs(v_ego=20.0, v_cruise_kph=108.0, throttle_prob=0.0, pitch=pitch)
      if not pose:
        sm["carControl"].orientationNED = []
      sm.valid["vehicleParameters"] = vp_valid
      planner.update(sm)
    return planner

  def test_no_pose_with_throttle_denied_settles_at_the_level_road_coast(self):
    planner = self._settle(pose=False)
    self.assertLessEqual(planner.output_a_target, 0.0)
    self.assertAlmostEqual(planner.output_a_target, MOONPILOT_COAST_FLAT_ACCEL, places=6)

  def test_a_valid_descent_still_permits_its_positive_coast(self):
    planner = self._settle(pitch=-0.1)
    self.assertAlmostEqual(planner.output_a_target, coast_accel(-0.1), places=6)
    self.assertGreater(planner.output_a_target, 0.2)

  def test_invalid_vehicle_parameters_is_no_pose(self):
    """`paramsd`'s validity carries deviceMotion's, and controlsd copies the orientation whatever locationd says."""
    valid, invalid = self._settle(pitch=-0.1), self._settle(pitch=-0.1, vp_valid=False)
    self.assertGreater(valid.pitch_offset.samples, 0)
    self.assertEqual(invalid.pitch_offset.samples, 0)
    self.assertAlmostEqual(invalid.output_a_target, MOONPILOT_COAST_FLAT_ACCEL, places=6)

  def test_nonfinite_or_unavailable_car_control_is_no_pose(self):
    for pitch, valid, alive in ((float("nan"), True, True), (float("inf"), True, True),
                                (-0.1, False, True), (-0.1, True, False)):
      with self.subTest(pitch=pitch, valid=valid, alive=alive):
        planner = make_planner()
        for _ in range(150):
          sm = inputs(v_ego=20.0, v_cruise_kph=108.0, throttle_prob=0.0, pitch=pitch)
          sm.valid.update(vehicleParameters=True, carControl=valid)
          sm.alive["carControl"] = alive
          planner.update(sm)
        self.assertEqual(planner.pitch_offset.samples, 0)
        self.assertAlmostEqual(planner.output_a_target, MOONPILOT_COAST_FLAT_ACCEL, places=6)

  def test_a_reused_radar_frame_adds_no_estimator_sample(self):
    planner = make_planner()
    fresh = inputs(v_ego=20.0, lead=make_lead(40.0, 18.0))
    reused = inputs(v_ego=20.0, lead=make_lead(40.0, 18.0))
    reused.updated = {"radarState": False}
    with mock.patch.object(planner.radar_latency, "update", wraps=planner.radar_latency.update) as latency, \
         mock.patch.object(planner.lead_accel[0], "update", wraps=planner.lead_accel[0].update) as lead_update:
      planner.update(fresh)
      held = planner.lead_prev[0]
      for _ in range(5):
        planner.update(reused)
      self.assertEqual((latency.call_count, lead_update.call_count), (1, 1))
      self.assertEqual(len(planner.lead_accel[0]._samples), 1)
      self.assertEqual(planner.lead_prev[0], held)
      planner.update(fresh)
      self.assertEqual((latency.call_count, lead_update.call_count), (2, 2))
      self.assertEqual(len(planner.lead_accel[0]._samples), 2)
    # the estimator is stamped with the radar frame's time and the latency one is fed raw aEgo
    self.assertEqual(lead_update.call_args.args[1], fresh.logMonoTime["radarState"] * 1e-9)
    self.assertEqual(latency.call_args.args[1], fresh["carState"].aEgo)

  def test_reused_radar_does_not_refresh_the_hold_snapshot(self):
    # Closing at 10 m/s for six ticks spends 3 m. At dropout only the second track is
    # still outside the hold's 40 m cutoff; counting only the final tick would retain both.
    for gap, source in ((42.0, Source.cruise), (45.0, Source.lead0)):
      with self.subTest(gap=gap):
        planner = make_planner()
        sm = inputs(v_ego=20.0, lead=make_lead(gap, 10.0))
        planner.update(sm)
        sm.updated = {"radarState": False}
        for _ in range(5):
          planner.update(sm)
        planner.update(inputs(v_ego=20.0))
        self.assertEqual(planner.source, source)

  def test_learners_see_the_command_and_the_measurement_of_the_same_frame(self):
    planner = make_planner()
    with mock.patch.object(planner.long_lag, "update") as lag, mock.patch.object(planner.long_jerk, "update") as jerk:
      previous = planner.output_a_target
      sm = inputs(v_ego=20.0, v_cruise_kph=108.0, a_ego=3.7, lead=make_lead(30.0, 15.0))  # a_ego beyond ACCEL_MAX: raw, unclipped
      planner.update(sm)
    self.assertNotEqual(planner.output_a_target, previous)
    for estimator in (lag, jerk):
      command, measured = estimator.call_args.args[:2]
      self.assertEqual(command, planner.output_a_target)
      self.assertEqual(measured, sm["carState"].aEgo)
      self.assertAlmostEqual(measured, 3.7, places=5)
    self.assertTrue(lag.call_args.args[2])
    self.assertEqual(planner.action_t, planner.long_lag.applied_delay() + planner.dt)


if __name__ == "__main__":
  unittest.main()
