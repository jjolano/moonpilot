"""The fork acceleration controller: the tracking contract controlsd calls it with.

The controller must hold up its half of controlsd's contract — same `update` signature, the
LongControlState that controlsState and both UIs read, a command inside the car's own accel limits —
and the three things the fork owns on top of upstream's loop: the output rate limit (and the one
place it is deliberately dropped, a positive-plan handover out of the stopping state), the
integrator freeze, and planned rolling braking before the stationary hold.
"""

import unittest

from opendbc.car.honda.interface import CarInterface
from opendbc.car.honda.values import CAR
from opendbc.car.structs import car
from openpilot.cereal import log
from openpilot.common.realtime import DT_CTRL

from openpilot.selfdrive.controls.lib.longcontrol import LongControl

from moonpilot.longcontrol import (
  MOONPILOT_ACCEL_JERK,
  MOONPILOT_CRAWL_RELEASE_MAX_ASK,
  MOONPILOT_CRAWL_RELEASE_SPEED,
  MOONPILOT_HOLD_EASE_ACCEL,
  MOONPILOT_HOLD_EASE_ASK,
  MOONPILOT_MIN_ROLLING_STOP_DECEL,
  MOONPILOT_STANDSTILL_SPEED,
  MoonpilotLongControl,
  moonpilot_hold_cue,
  moonpilot_longcontrol,
)
from moonpilot.longitudinal import moonpilot_longitudinal_planner
from moonpilot.tests.fakes import params
from moonpilot.tests.harness import inputs

LongCtrlState = car.CarControl.Actuators.LongControlState

ACCEL_LIMITS = (-4.0, 2.0)


def _controller():
  CP = CarInterface.get_non_essential_params(CAR.HONDA_CIVIC)
  return MoonpilotLongControl(CP), CP.as_reader()


def _state(v_ego=20.0, a_ego=0.0, brake=False, gas=False, standstill=False):
  CS = car.CarState.new_message()
  CS.vEgo = float(v_ego)
  CS.aEgo = float(a_ego)
  CS.brakePressed = bool(brake)
  CS.gasPressed = bool(gas)
  CS.standstill = bool(standstill)
  CS.cruiseState.standstill = bool(standstill)
  return CS


def _step(controller, CS, a_target, should_stop=False, active=True, frames=1, limits=ACCEL_LIMITS):
  for _ in range(frames):
    output = controller.update(active, CS, a_target, should_stop, limits)
  return output


class TestMoonpilotLongControl(unittest.TestCase):
  def test_off_is_a_zero_command_and_a_reset_integrator(self):
    controller, _ = _controller()
    CS = _state(v_ego=20.0, a_ego=0.0)
    _step(controller, CS, -1.0, frames=10)  # wind the integrator up first
    self.assertNotEqual(controller.pid.i, 0.0)

    output = _step(controller, CS, -1.0, active=False)
    self.assertEqual(output, 0.0)
    self.assertEqual(controller.pid.i, 0.0)
    self.assertEqual(controller.long_control_state, LongCtrlState.off)

  def test_a_matched_target_is_applied_as_feedforward(self):
    controller, _ = _controller()
    CS = _state(v_ego=20.0, a_ego=1.0)
    # enough frames for the output rate limit to walk the command up to the matched target
    self.assertAlmostEqual(_step(controller, CS, 1.0, frames=20), 1.0, delta=1e-6)
    self.assertEqual(controller.pid.i, 0.0)

  def test_the_command_is_rate_limited(self):
    """A step in the plan is not a step at the actuator: the whole point of the first fork change."""
    controller, _ = _controller()
    CS = _state(v_ego=20.0, a_ego=0.0)
    bound = MOONPILOT_ACCEL_JERK * DT_CTRL + 1e-9
    _step(controller, CS, 0.0, frames=5)

    previous = 0.0
    for _ in range(100):
      output = _step(controller, CS, 2.0)
      self.assertLessEqual(abs(output - previous), bound)
      previous = output
    self.assertAlmostEqual(previous, 2.0, delta=0.1)  # and it does get there

  def test_the_rate_limit_applies_to_braking_too(self):
    controller, _ = _controller()
    CS = _state(v_ego=20.0, a_ego=0.0)
    previous = _step(controller, CS, 0.0, frames=5)
    for _ in range(100):
      output = _step(controller, CS, -3.0)
      self.assertLessEqual(abs(output - previous), MOONPILOT_ACCEL_JERK * DT_CTRL + 1e-9)
      previous = output

  def test_rolling_stop_tracks_the_easing_target(self):
    controller, _ = _controller()
    controller.long_control_state = LongCtrlState.stopping
    controller.last_output_accel = -0.93
    CS = _state(v_ego=0.28)

    output = _step(controller, CS, -0.33, should_stop=True, frames=20)
    self.assertAlmostEqual(output, -0.33, delta=1e-6)

  def test_rolling_stop_preserves_stronger_emergency_braking(self):
    controller, _ = _controller()
    CS = _state(v_ego=0.28)

    output = _step(controller, CS, -3.0, should_stop=True, frames=60)
    self.assertAlmostEqual(output, -3.0, delta=1e-6)

  def test_zero_target_still_finishes_a_rolling_stop(self):
    controller, _ = _controller()
    CS = _state(v_ego=0.28)

    output = _step(controller, CS, 0.0, should_stop=True, frames=20)
    self.assertAlmostEqual(output, -MOONPILOT_MIN_ROLLING_STOP_DECEL, delta=1e-6)

  def test_rolling_stop_does_not_treat_cruise_standstill_as_physical_standstill(self):
    controller, _ = _controller()
    CS = _state(v_ego=0.28)
    CS.cruiseState.standstill = True

    output = _step(controller, CS, -0.33, should_stop=True, frames=20)
    self.assertAlmostEqual(output, -0.33, delta=1e-6)

  def test_physical_standstill_ramps_to_the_car_stop_accel(self):
    controller, CP = _controller()
    CS = _state(v_ego=0.0, standstill=True)

    output = _step(controller, CS, -0.33, should_stop=True, frames=300)
    self.assertAlmostEqual(output, CP.stopAccel, delta=1e-6)

  def test_stopping_never_brakes_past_the_limits(self):
    controller, _ = _controller()
    CS = _state(v_ego=0.0, a_ego=0.0, standstill=True)
    for _ in range(200):
      output = _step(controller, CS, -1.0, should_stop=True, limits=(-1.0, 2.0))
    self.assertGreaterEqual(output, -1.0)

  def test_integrator_freezes_at_standstill(self):
    controller, _ = _controller()
    CS = _state(v_ego=MOONPILOT_STANDSTILL_SPEED / 2, a_ego=0.0)
    _step(controller, CS, 1.0, frames=50)
    self.assertEqual(controller.pid.i, 0.0)

  def test_integrator_freezes_while_the_driver_is_on_a_pedal(self):
    for brake, gas in ((True, False), (False, True)):
      controller, _ = _controller()
      CS = _state(v_ego=20.0, a_ego=0.0, brake=brake, gas=gas)
      _step(controller, CS, 1.0, frames=50)
      self.assertEqual(controller.pid.i, 0.0)

  def test_integrator_runs_while_tracking(self):
    """The freeze must be a freeze, not a permanently disabled integrator."""
    controller, _ = _controller()
    CS = _state(v_ego=20.0, a_ego=0.0)
    _step(controller, CS, 1.0, frames=50)
    self.assertGreater(controller.pid.i, 0.0)

  def test_reset_clears_the_integrator(self):
    controller, _ = _controller()
    CS = _state(v_ego=20.0, a_ego=0.0)
    _step(controller, CS, 1.0, frames=50)
    controller.reset()
    self.assertEqual(controller.pid.i, 0.0)

  def test_the_command_stays_inside_the_car_limits(self):
    controller, _ = _controller()
    controller.last_output_accel = 1.0
    CS = _state(v_ego=20.0, a_ego=0.0)
    for _ in range(50):
      self.assertGreaterEqual(_step(controller, CS, 5.0, limits=(-1.0, 0.5)), -1.0)
    self.assertLessEqual(controller.last_output_accel, 0.5)

  def test_leaving_the_stop_hold_does_not_ramp_back_through_the_brake(self):
    """The handover out of `stopping`, and the one place the fork's own rate limit is wrong.

    In the stopping state `last_output_accel` sits at `CP.stopAccel`, but that is a brake command rather
    than a command being tracked toward the plan, and the clearance that releases the car's own
    standstill hold is downstream of the delivered accel — Toyota's carcontroller drops its PCM
    standstill request on `actuators.accel > 0`. So the first pid frame has to command the plan rather
    than walk up from -2.0, which at MOONPILOT_ACCEL_JERK * DT_CTRL is 25 frames, 240 ms of commanded
    braking after the hold came off.

    Closed loop that is the cost of a car pinned in stopping by its own brake or the PCM's standstill
    bit. Measured from the `stopping -> pid` edge, held 20 s and then cleared: pre-fix commands -1.92,
    -1.84, -1.76, -1.68 where the plan asks +0.15 and turns positive 240 ms later; with the reset it
    commands +0.08 on the first frame. The free path pays the same 240 ms from a 10 s dwell up;
    `test_a_shallow_stop_hold_does_not_delay_the_release_either` covers the shallower holds.
    """
    controller, CP = _controller()
    held = _state(v_ego=0.0, standstill=True)
    for _ in range(200):
      output = _step(controller, held, 0.0, should_stop=True)
    self.assertEqual(controller.long_control_state, LongCtrlState.stopping)
    self.assertAlmostEqual(output, CP.stopAccel, delta=1e-6)

    # the lead moves off: shouldStop clears and the plan asks for +0.5
    released = _state(v_ego=0.0)
    self.assertGreaterEqual(_step(controller, released, 0.5, should_stop=False), 0.0)
    self.assertEqual(controller.long_control_state, LongCtrlState.pid)
    # and the rate limit still owns the rest of the ramp inside the pid state
    self.assertAlmostEqual(_step(controller, released, 0.5, frames=20), 0.5, delta=1e-6)

  def test_a_shallow_stop_hold_does_not_delay_the_release_either(self):
    """A shallow held brake must release immediately when the plan asks to go, too."""
    controller, _ = _controller()
    creeping = _state(v_ego=0.2, standstill=False)
    for _ in range(80):
      _step(controller, creeping, -0.5, should_stop=True)
    self.assertEqual(controller.long_control_state, LongCtrlState.stopping)
    self.assertTrue(-1.0 < controller.last_output_accel < 0.0)  # nowhere near the stationary floor

    output = _step(controller, creeping, 0.5, should_stop=False)
    self.assertGreater(output, 0.0)  # already on the plan's side, not still ramping through the brake
    self.assertAlmostEqual(output, MOONPILOT_ACCEL_JERK * DT_CTRL, delta=1e-6)

  def test_negative_braking_request_survives_stopping_to_pid_transition(self):
    controller, _ = _controller()
    controller.long_control_state = LongCtrlState.stopping
    controller.last_output_accel = -0.93
    CS = _state(v_ego=0.28)

    output = _step(controller, CS, -0.33, should_stop=False)
    self.assertEqual(controller.long_control_state, LongCtrlState.pid)
    self.assertLess(output, -0.3)

  def test_engaging_from_a_standstill_starts_stopping_not_driving(self):
    """long_control_state_trans' contract, which is why the fork reuses upstream's function."""
    controller, _ = _controller()
    CS = _state(v_ego=0.0, standstill=True)
    _step(controller, CS, 1.0, should_stop=True)
    self.assertEqual(controller.long_control_state, LongCtrlState.stopping)


class TestCrawlRelease(unittest.TestCase):
  """`MoonpilotCrawlRelease`: the last of a gentle stop asks less, and nothing else moves."""

  @staticmethod
  def _settled(release, v_ego, a_target, should_stop=False, standstill=False):
    CP = CarInterface.get_non_essential_params(CAR.HONDA_CIVIC)
    controller = MoonpilotLongControl(CP, crawl_release=release)
    return _step(controller, _state(v_ego=v_ego, a_ego=a_target, standstill=standstill), a_target, should_stop=should_stop, frames=100)

  def test_a_gentle_crawl_ask_eases_with_speed_and_still_brakes(self):
    for should_stop in (False, True):
      with self.subTest(should_stop=should_stop):
        slow, slower = (self._settled(True, v, -0.16, should_stop) for v in (0.4, 0.15))
        off = self._settled(False, 0.4, -0.16, should_stop)
        self.assertLess(off, slow)  # lighter than without the release
        self.assertLess(slow, slower)  # and lighter the slower the car rolls
        self.assertLess(slower, 0.0)  # but a rolling stop still finishes

  def test_a_firm_ask_a_launch_a_faster_car_and_a_standstill_are_untouched(self):
    for v_ego, a_target, should_stop, standstill in ((0.3, -MOONPILOT_CRAWL_RELEASE_MAX_ASK - 0.2, True, False), (0.3, 0.5, False, False),
                                                     (MOONPILOT_CRAWL_RELEASE_SPEED + 0.1, -0.16, True, False), (0.0, -0.16, True, True)):
      with self.subTest(v_ego=v_ego, a_target=a_target, standstill=standstill):
        self.assertEqual(self._settled(True, v_ego, a_target, should_stop, standstill), self._settled(False, v_ego, a_target, should_stop, standstill))

  def test_plan_noise_across_either_end_of_the_release_moves_nothing(self):
    """A running controller whose plan jitters across the release's depth limit, or across zero while stopping, settles
    to one command: neither end of the release is a step for noise to pump."""
    for edge, should_stop in ((-MOONPILOT_CRAWL_RELEASE_MAX_ASK, False), (-MOONPILOT_CRAWL_RELEASE_MAX_ASK, True), (0.0, True)):
      with self.subTest(edge=edge, should_stop=should_stop):
        CP = CarInterface.get_non_essential_params(CAR.HONDA_CIVIC)
        controller = MoonpilotLongControl(CP, crawl_release=True)
        CS = _state(v_ego=0.25, a_ego=edge)
        outputs = [_step(controller, CS, edge + (1e-6 if k % 2 else -1e-6), should_stop=should_stop) for k in range(200)]
        self.assertLess(max(outputs[-50:]) - min(outputs[-50:]), 1e-4)

  def test_an_integral_carried_into_the_release_neither_cancels_nor_deepens_the_eased_ask(self):
    """Rolling in pid with an integral already wound either way, the release commands its eased ask exactly: a retained
    positive integral does not cancel the braking, a negative one does not deepen it."""
    CP = CarInterface.get_non_essential_params(CAR.HONDA_CIVIC)
    CS = _state(v_ego=0.4, a_ego=-0.3)
    expected = self._settled(True, 0.4, -0.16)
    self.assertLess(expected, -0.1)  # still braking
    for integral in (0.2, -0.2):
      with self.subTest(integral=integral):
        controller = MoonpilotLongControl(CP, crawl_release=True)
        _step(controller, CS, 0.0)  # into pid
        controller.pid.i = integral
        self.assertAlmostEqual(_step(controller, CS, -0.16, frames=100), expected, places=9)


class TestHoldEase(unittest.TestCase):
  """`MoonpilotHoldEase`: the stationary hold eases on the model's cue, never releases, and never survives a slip."""

  HELD = {"v_ego": 0.0, "standstill": True}

  def _held(self, ease=True, cue=True):
    """A controller settled on the full hold, then given 0.5 s of the cue."""
    CP = CarInterface.get_non_essential_params(CAR.HONDA_CIVIC)
    controller = MoonpilotLongControl(CP, hold_ease=ease)
    self.assertAlmostEqual(_step(controller, _state(**self.HELD), -0.1, should_stop=True, frames=300), CP.stopAccel, delta=1e-6)
    controller.go_cue = cue
    return controller, CP, _step(controller, _state(**self.HELD), -0.1, should_stop=True, frames=50)

  def test_the_cue_eases_the_hold_and_it_still_brakes(self):
    self.assertAlmostEqual(self._held()[2], MOONPILOT_HOLD_EASE_ACCEL, delta=1e-6)

  def test_without_the_toggle_or_the_cue_the_hold_stays_full(self):
    for ease, cue in ((False, True), (True, False)):
      with self.subTest(ease=ease, cue=cue):
        _, CP, output = self._held(ease, cue)
        self.assertAlmostEqual(output, CP.stopAccel, delta=1e-6)

  def test_a_withdrawn_cue_brings_the_full_hold_back(self):
    controller, CP, _ = self._held()
    controller.go_cue = False
    self.assertAlmostEqual(_step(controller, _state(**self.HELD), -0.1, should_stop=True, frames=300), CP.stopAccel, delta=1e-6)

  def test_a_wheel_that_turns_brings_the_full_hold_back_at_once_and_for_the_rest_of_the_stop(self):
    controller, CP, eased = self._held()
    rolling = _state(v_ego=0.05)
    self.assertAlmostEqual(_step(controller, rolling, -0.1, should_stop=True), eased - MOONPILOT_ACCEL_JERK * DT_CTRL, delta=1e-6)
    self.assertAlmostEqual(_step(controller, rolling, -0.1, should_stop=True, frames=50), CP.stopAccel, delta=1e-6)
    # stopped again with the cue still up: this stop does not ease twice
    self.assertAlmostEqual(_step(controller, _state(**self.HELD), -0.1, should_stop=True, frames=100), CP.stopAccel, delta=1e-6)
    # the next one does
    _step(controller, _state(v_ego=1.0), 0.5, frames=20)
    self.assertAlmostEqual(_step(controller, _state(**self.HELD), -0.1, should_stop=True, frames=300), MOONPILOT_HOLD_EASE_ACCEL, delta=1e-6)

  def test_a_car_that_never_eased_keeps_the_ordinary_rolling_stop(self):
    controller, _, _ = self._held(cue=False)
    self.assertAlmostEqual(_step(controller, _state(v_ego=0.28), 0.0, should_stop=True, frames=300), -MOONPILOT_MIN_ROLLING_STOP_DECEL, delta=1e-6)

  def test_the_cue_needs_a_lead_and_the_models_own_ask(self):
    controller = MoonpilotLongControl(CarInterface.get_non_essential_params(CAR.HONDA_CIVIC), hold_ease=True)
    for has_lead, ask, cue in ((True, MOONPILOT_HOLD_EASE_ASK + 0.01, True), (True, 0.0, False), (False, 1.0, False), (True, float("nan"), False)):
      with self.subTest(has_lead=has_lead, ask=ask):
        sm = inputs(v_ego=0.0, model_accel=ask)
        sm["longitudinalPlan"] = log.LongitudinalPlan.new_message(hasLead=has_lead)
        moonpilot_hold_cue(controller, sm)
        self.assertEqual(controller.go_cue, cue)

  def test_the_seam_leaves_upstreams_controller_alone(self):
    upstream = LongControl(CarInterface.get_non_essential_params(CAR.HONDA_CIVIC))
    before = dict(vars(upstream))
    moonpilot_hold_cue(upstream, {})
    self.assertEqual(vars(upstream), before)


class TestLongControlSeam(unittest.TestCase):
  def test_factory_returns_the_fork_controller_only_when_wanted(self):
    CP = CarInterface.get_non_essential_params(CAR.HONDA_CIVIC)
    self.assertIsInstance(moonpilot_longcontrol(CP, params(on=True)), MoonpilotLongControl)
    self.assertIsNone(moonpilot_longcontrol(CP, params(on=False)))

  def test_stock_acc_cars_use_upstream_longcontrol(self):
    CP = CarInterface.get_non_essential_params(CAR.HONDA_CIVIC)
    CP.openpilotLongitudinalControl = False
    self.assertIsNone(moonpilot_longcontrol(CP, params(on=True)))

  def test_stock_acc_cars_use_upstream_planner(self):
    CP = CarInterface.get_non_essential_params(CAR.HONDA_CIVIC)
    CP.openpilotLongitudinalControl = False
    self.assertIsNone(moonpilot_longitudinal_planner(CP, params(on=True)))

  def test_the_stop_toggles_are_read_at_construction(self):
    CP = CarInterface.get_non_essential_params(CAR.HONDA_CIVIC)
    for key, field in (("MoonpilotCrawlRelease", "crawl_release"), ("MoonpilotHoldEase", "hold_ease")):
      for on in (False, True):
        with self.subTest(key=key, on=on):
          controller = moonpilot_longcontrol(CP, params(on=True, overrides={key: on}))
          assert controller is not None
          self.assertIs(getattr(controller, field), on)


if __name__ == "__main__":
  unittest.main()
