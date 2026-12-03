"""The learned radar sensor latency (`moonpilot/radar_latency.py`) and its planner wiring.

The estimator's physics is one signed slope: radard composes `vLead` with an ego speed that is
`CP.radarDelay` older than "now", so on a car with `radarDelay = 0` a near-rest target reads
`vLead = v_track + aEgo · τ`, and `τ` is the within-track slope of `vLead` on `aEgo`. Every number
quoted here is either the RAV4 route measurement (0.136 s over 429 near-rest samples) or a synthetic
frame that clears or misses the module's own gates.
"""

import unittest

import numpy as np

from opendbc.car.honda.interface import CarInterface
from opendbc.car.honda.values import CAR

from moonpilot.learned import PERSIST_EVERY
from moonpilot.longitudinal import MoonpilotLongitudinalPlanner
from moonpilot.radar_latency import (
  MOONPILOT_RADAR_LATENCY_EVIDENCE_KEY,
  MOONPILOT_RADAR_LATENCY_KEY,
  MOONPILOT_RADAR_LATENCY_MAX,
  MOONPILOT_RADAR_LATENCY_MIN_AEGO,
  MOONPILOT_RADAR_LATENCY_MIN_SAMPLES,
  MOONPILOT_RADAR_LATENCY_SAMPLES_KEY,
  RadarLatencyEstimator,
)
from moonpilot.tests.fakes import params

from moonpilot.tests.harness import inputs, lead as make_lead, planner as make_planner

CP = CarInterface.get_non_essential_params(CAR.HONDA_CIVIC)

ROUTE_TAU = 0.136  # s; the RAV4 route's measured ratio


def _lead(v_lead: float, track: int = 1, radar: bool = True, present: bool = True):
  lead = make_lead(30.0, v_lead)
  lead.radar = radar
  lead.present = present
  lead.radarTrackId = track
  return lead


def _frame(v_lead: float, a_ego: float, radar: bool = True, present: bool = True):
  return (_lead(v_lead, radar=radar, present=present),), a_ego


def _drive(est: RadarLatencyEstimator, frames: int, v_of_a, seed: int = 0, track: int = 1) -> None:
  """`frames` frames of one track under random braking and accelerating past the excitation floor."""
  rng = np.random.default_rng(seed)
  for _ in range(frames):
    a = float(rng.uniform(MOONPILOT_RADAR_LATENCY_MIN_AEGO, 2.5)) * (1.0 if rng.random() < 0.5 else -1.0)
    est.update((_lead(v_of_a(a, rng), track),), a)


class TestRadarLatencyEstimator(unittest.TestCase):
  def test_a_stationary_lead_under_excitation_recovers_the_route_tau(self):
    """The feature's reason to exist: alternating brake and accel frames around a near-rest lead
    read back the RAV4's measured 0.136 s, and only once the sample count clears."""
    est = RadarLatencyEstimator()
    for i in range(MOONPILOT_RADAR_LATENCY_MIN_SAMPLES):  # the track's first frame only sets its mean
      a = -2.0 if i % 2 == 0 else 2.0
      est.update(*_frame(ROUTE_TAU * a, a))
    self.assertEqual(est.status, "measuring")
    self.assertEqual(est.applied(), 0.0)

    est.update(*_frame(ROUTE_TAU * -2.0, -2.0))
    self.assertEqual(est.status, "estimated")
    # capnp stores float32, so the slope recovers ROUTE_TAU only to single precision
    self.assertAlmostEqual(est.applied(), ROUTE_TAU, delta=1e-5)

  def test_symmetric_noise_on_a_stationary_target_learns_nothing(self):
    """Zero residual, ±0.12 m/s of range-rate noise. A one-sided acceptance window rectifies this into a 120 ms
    latency; the signed regression averages it to zero."""
    est = RadarLatencyEstimator()
    _drive(est, 2000, lambda a, rng: rng.uniform(-0.12, 0.12))
    self.assertEqual(est.status, "estimated")
    self.assertLess(abs(est.estimate), 0.01)
    self.assertLess(est.applied(), 0.01)

  def test_a_creeping_lead_with_zero_residual_learns_nothing(self):
    """A target at a constant 0.2 m/s under +acceleration is its own speed, not a latency: the track mean takes it out."""
    est = RadarLatencyEstimator()
    rng = np.random.default_rng(1)
    for _ in range(2000):
      a = float(rng.uniform(MOONPILOT_RADAR_LATENCY_MIN_AEGO, 2.5))
      est.update((_lead(0.2),), a)
    self.assertEqual(est.status, "estimated")
    self.assertLess(abs(est.estimate), 0.002)
    self.assertEqual(est.applied(), 0.0)

  def test_a_known_residual_is_recovered_through_noise_and_a_track_offset(self):
    est = RadarLatencyEstimator()
    _drive(est, 1000, lambda a, rng: 0.15 * a + 0.3 + rng.uniform(-0.1, 0.1), track=7)
    # the second track has a different own speed; fixed effects pool the slope, not the offset
    _drive(est, 1000, lambda a, rng: 0.15 * a - 0.4 + rng.uniform(-0.1, 0.1), seed=1, track=8)
    self.assertAlmostEqual(est.estimate, 0.15, delta=0.01)
    self.assertAlmostEqual(est.applied(), 0.15, delta=0.01)

  def test_a_duplicate_slot_of_the_same_track_counts_once(self):
    single, double = RadarLatencyEstimator(), RadarLatencyEstimator()
    rng = np.random.default_rng(2)
    for _ in range(200):
      a = float(rng.uniform(MOONPILOT_RADAR_LATENCY_MIN_AEGO, 2.5)) * (1.0 if rng.random() < 0.5 else -1.0)
      v = ROUTE_TAU * a + float(rng.uniform(-0.05, 0.05))
      single.update((_lead(v), _lead(0.0, track=0, present=False)), a)
      double.update((_lead(v), _lead(v)), a)
    self.assertGreater(single.samples, 0)
    self.assertEqual(double.samples, single.samples)
    self.assertAlmostEqual(double.estimate, single.estimate, delta=1e-12)

  def test_vision_absent_and_unexcited_frames_teach_nothing(self):
    for leads, a_ego in (
      _frame(ROUTE_TAU * 2.0, 2.0, radar=False),
      _frame(ROUTE_TAU * 2.0, 2.0, present=False),
      _frame(ROUTE_TAU * 2.0, MOONPILOT_RADAR_LATENCY_MIN_AEGO - 0.01),
      _frame(ROUTE_TAU * 2.0, float("nan")),
      _frame(float("nan"), 2.0),
    ):
      with self.subTest(v_lead=leads[0].vLead, a_ego=a_ego):
        est = RadarLatencyEstimator()
        for i in range(100):
          est.update(leads, a_ego if i % 2 else -a_ego)
        self.assertEqual(est.samples, 0)
        self.assertEqual(est.applied(), 0.0)

  def test_a_moving_lead_is_rejected_by_the_near_rest_gate(self):
    est = RadarLatencyEstimator()
    for _ in range(100):
      est.update(*_frame(5.0 + ROUTE_TAU * 2.0, 2.0))  # lead doing 5 m/s while ego accelerates
      est.update(*_frame(5.0 + ROUTE_TAU * -2.0, -2.0))  # lead doing 5 m/s while ego brakes
    self.assertEqual(est.samples, 0)
    self.assertEqual(est.applied(), 0.0)

  def test_the_applied_value_is_one_sided_and_clamped_but_the_estimate_is_signed(self):
    est = RadarLatencyEstimator()
    est.seed(5.0, MOONPILOT_RADAR_LATENCY_MIN_SAMPLES)
    self.assertAlmostEqual(est.applied(), MOONPILOT_RADAR_LATENCY_MAX, delta=1e-9)
    est.seed(-1.0, MOONPILOT_RADAR_LATENCY_MIN_SAMPLES)
    self.assertEqual(est.applied(), 0.0)
    self.assertAlmostEqual(est.estimate, -MOONPILOT_RADAR_LATENCY_MAX, delta=1e-9)

  def test_a_seed_is_trusted_immediately(self):
    est = RadarLatencyEstimator()
    est.seed(ROUTE_TAU, MOONPILOT_RADAR_LATENCY_MIN_SAMPLES)
    self.assertEqual(est.status, "estimated")
    self.assertAlmostEqual(est.applied(), ROUTE_TAU, delta=1e-9)

  def test_a_partial_seed_carries_samples_without_trusting(self):
    est = RadarLatencyEstimator()
    est.seed(ROUTE_TAU, MOONPILOT_RADAR_LATENCY_MIN_SAMPLES - 1)
    self.assertEqual(est.status, "measuring")
    self.assertEqual(est.applied(), 0.0)
    est.update(*_frame(ROUTE_TAU * 2.0, 2.0))  # the track's first frame carries no slope
    self.assertEqual(est.status, "measuring")
    est.update(*_frame(ROUTE_TAU * -2.0, -2.0))
    self.assertEqual(est.status, "estimated")
    self.assertAlmostEqual(est.applied(), ROUTE_TAU, delta=1e-5)

  def test_ten_persisted_samples_restore_as_ten_and_apply_nothing(self):
    est = RadarLatencyEstimator()
    est.seed(ROUTE_TAU, 10)
    store = params(on=False)
    est.persist(store)
    restored = RadarLatencyEstimator()
    restored.restore(store)
    self.assertEqual(restored.samples, 10)
    self.assertEqual(restored.status, "measuring")
    self.assertEqual(restored.applied(), 0.0)

  def test_a_negative_estimate_persists_with_its_count(self):
    est = RadarLatencyEstimator()
    est.seed(-0.1, 200)
    store = params(on=False)
    est.persist(store)
    restored = RadarLatencyEstimator()
    restored.restore(store)
    self.assertEqual(restored.samples, 200)
    self.assertAlmostEqual(restored.estimate, -0.1, delta=1e-9)
    self.assertEqual(restored.applied(), 0.0)

  def test_legacy_scalar_and_count_do_not_prove_excitation(self):
    store = params(on=False, overrides={
      MOONPILOT_RADAR_LATENCY_KEY: ROUTE_TAU,
      MOONPILOT_RADAR_LATENCY_SAMPLES_KEY: 80,
    })
    restored = RadarLatencyEstimator()
    restored.restore(store)
    self.assertEqual(restored.status, "measuring")
    self.assertEqual(restored.applied(), 0.0)

  def test_many_low_excitation_samples_remain_untrusted_after_restart(self):
    est = RadarLatencyEstimator()
    for i in range(102):
      a = 1.0 if i % 2 else 1.01
      est.update((_lead(0.2 * a),), a)
    self.assertGreaterEqual(est.samples, MOONPILOT_RADAR_LATENCY_MIN_SAMPLES)
    self.assertEqual(est.status, "measuring")
    store = params(on=False)
    est.persist(store)
    restored = RadarLatencyEstimator()
    restored.restore(store)
    self.assertEqual(restored.samples, est.samples)
    self.assertAlmostEqual(restored.aa, est.aa)
    self.assertAlmostEqual(restored.av, est.av)
    self.assertEqual(restored.status, "measuring")
    self.assertEqual(restored.applied(), 0.0)


class TestLabReplay(unittest.TestCase):
  def test_a_reused_radar_frame_is_fed_once(self):
    """The lab replays at the planner's tick rate; a tick that reuses the previous radarState stamp is not a new frame."""
    from moonpilot.lab.estimators import radar_replay
    rng = np.random.default_rng(3)
    fresh_ticks = []
    for k in range(300):
      a = float(rng.uniform(MOONPILOT_RADAR_LATENCY_MIN_AEGO, 2.5)) * (1.0 if rng.random() < 0.5 else -1.0)
      fresh_ticks.append((k, _lead(ROUTE_TAU * a + float(rng.uniform(-0.05, 0.05))), _lead(0.0, present=False), a))
    once, twice = RadarLatencyEstimator(), RadarLatencyEstimator()
    self.assertEqual(radar_replay(once, fresh_ticks), 300)
    doubled = [tick for tick in fresh_ticks for _ in range(2)]  # every radar stamp seen on two consecutive ticks
    self.assertEqual(radar_replay(twice, doubled), 300)
    self.assertEqual(twice.samples, once.samples)
    self.assertAlmostEqual(twice.estimate, once.estimate, delta=1e-12)


class TestPlannerWiring(unittest.TestCase):
  def test_an_unseeded_planner_applies_nothing(self):
    planner = make_planner()
    self.assertEqual(planner.radar_latency.applied(), 0.0)
    self.assertAlmostEqual(planner.lead_age(make_lead(30.0, 0.0), 0.05), 0.05 + planner.CP.radarDelay, delta=1e-9)

  def test_a_seeded_latency_reaches_only_radar_leads(self):
    planner = make_planner()
    planner.radar_latency.seed(ROUTE_TAU, MOONPILOT_RADAR_LATENCY_MIN_SAMPLES)
    radar = make_lead(30.0, 0.0)
    vision = make_lead(30.0, 0.0)
    vision.radar = False
    self.assertAlmostEqual(planner.lead_age(radar, 0.05), 0.05 + planner.CP.radarDelay + ROUTE_TAU, delta=1e-9)
    self.assertAlmostEqual(planner.lead_age(vision, 0.05), 0.05, delta=1e-9)

  def test_gated_frames_reach_the_estimator_through_update(self):
    planner = make_planner()
    tau = ROUTE_TAU
    for i in range(MOONPILOT_RADAR_LATENCY_MIN_SAMPLES + 2):
      a = -2.0 if i % 2 == 0 else 2.0
      lead = make_lead(30.0, tau * a)
      planner.update(inputs(v_ego=10.0, v_cruise_kph=72.0, a_ego=a, lead=lead))
    self.assertEqual(planner.radar_latency.status, "estimated")
    self.assertAlmostEqual(planner.radar_latency.applied(), tau, delta=0.02)

  def test_a_persisted_value_is_seeded_on_construction(self):
    store = params(on=False, overrides={
      MOONPILOT_RADAR_LATENCY_EVIDENCE_KEY: {"samples": 50, "aa": 50.0, "av": 50.0 * ROUTE_TAU},
    })
    seeded = MoonpilotLongitudinalPlanner(CP, params=store)
    self.assertEqual(seeded.radar_latency.status, "estimated")
    self.assertAlmostEqual(seeded.radar_latency.applied(), ROUTE_TAU, delta=1e-9)

  def test_the_value_and_its_evidence_persist_together(self):
    planner = make_planner()
    planner.radar_latency.seed(ROUTE_TAU, 10)
    for _ in range(PERSIST_EVERY):
      planner.update(inputs())
    self.assertAlmostEqual(planner.params.puts.get(MOONPILOT_RADAR_LATENCY_KEY), ROUTE_TAU, places=4)
    self.assertEqual(planner.params.puts.get(MOONPILOT_RADAR_LATENCY_SAMPLES_KEY), 10)


if __name__ == "__main__":
  unittest.main()
