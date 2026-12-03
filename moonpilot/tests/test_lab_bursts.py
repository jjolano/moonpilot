import unittest

import numpy as np

from moonpilot.lab import burst_starts
from moonpilot.lab.bursts import _transition
from moonpilot.lab.ramp import _launch_stages, _rest_launches

N, LEAD_IN, K = 100, 40, 300  # a burst second, the delay lead-in and the burst start, in 100 Hz frames


def _chain(active_from=None, active_until=None, gas_until=None):
  """A chain of 600 frames, active from `active_from` (frame) to `active_until`, the gas pressed until `gas_until`."""
  n = 600
  active, gas = np.ones(n), np.zeros(n)
  if active_from is not None:
    active[:active_from] = 0
  if active_until is not None:
    active[active_until:] = 0
  if gas_until is not None:
    gas[:gas_until] = 1
  return {"long_active": active, "gas": gas, "brake": np.zeros(n)}


class TestBurstStarts(unittest.TestCase):
  def test_masked_bursts_stay_inside_each_segment(self):
    a = np.zeros(9)
    a[[2, 6]] = 0.5
    mask = np.array([1, 1, 1, 0, 1, 1, 1, 0, 0], dtype=bool)
    self.assertEqual(burst_starts(a, mask, dt=0.5), [0, 4])


class TestControlTransition(unittest.TestCase):
  """`burst-chain` names a pedal hand-back only for a real inactive-to-active edge before the burst with a pedal just
  before it; any other inactive frame in the window is a transition of some other kind, never the pedal's."""

  def test_releasing_the_gas_just_before_the_burst_is_a_hand_back(self):
    self.assertEqual(_transition(_chain(active_from=K - 20, gas_until=K - 20), K, LEAD_IN, N), 2)

  def test_an_engagement_with_no_pedal_is_another_transition(self):
    self.assertEqual(_transition(_chain(active_from=K - 20), K, LEAD_IN, N), 1)

  def test_a_disengagement_after_the_burst_is_another_transition(self):
    self.assertEqual(_transition(_chain(active_until=K + 50, gas_until=10), K, LEAD_IN, N), 1)

  def test_active_throughout_is_no_transition(self):
    self.assertEqual(_transition(_chain(gas_until=10), K, LEAD_IN, N), 0)


class TestLaunchStages(unittest.TestCase):
  """`launch-stages` times each stage from its own last non-positive frame before the car moves, and refuses a launch
  whose plan was already asking when the hold began: its onset is not in the window."""

  @staticmethod
  def _hold(plan_at=2.0, n=600):
    t = np.arange(n) * 0.01
    return {"t": t * 1e9, "long_active": np.ones(n), "gas": np.zeros(n), "brake": np.zeros(n),
            "a_target": np.where(t >= plan_at, 0.66, 0.0), "accel": np.where(t >= 2.05, 0.66, -2.0),
            "output": np.where(t >= 2.6, 0.5, -2.0), "v_ego": np.where(t >= 3.6, 0.5, 0.0)}

  def test_each_stage_is_timed_from_its_own_edge(self):
    rows, censored = _launch_stages(self._hold())
    self.assertEqual((len(rows), censored), (1, 0))
    np.testing.assert_allclose(rows[0], [2.0, 0.05, 0.55, 1.0, 1.6, -2.0], atol=0.011)

  def test_a_plan_already_asking_when_the_hold_begins_is_censored(self):
    rows, censored = _launch_stages(self._hold(plan_at=0.0))
    self.assertEqual((len(rows), censored), (0, 1))


class TestRestLaunches(unittest.TestCase):
  def _launches(self, v, ok, n=0):
    return _rest_launches(np.arange(len(v)) * 0.01, np.asarray(v, dtype=float), np.asarray(ok, dtype=bool), np.zeros(len(v)), 0.01, n)

  def test_a_clean_launch_is_its_first_moving_frame(self):
    self.assertEqual(self._launches([0.0] * 100 + [0.5] * 5, [True] * 105), [100])

  def test_a_standstill_that_runs_to_the_end_of_the_log_is_not_a_launch(self):
    self.assertEqual(self._launches([0.0] * 100, [True] * 100), [])

  def test_a_hold_ended_by_the_driver_is_not_a_launch(self):
    ok = [True] * 100 + [False] * 5
    self.assertEqual(self._launches([0.0] * 105, ok), [])


if __name__ == "__main__":
  unittest.main()
