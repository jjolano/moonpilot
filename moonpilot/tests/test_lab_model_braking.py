import unittest
from types import SimpleNamespace
from unittest import mock

import numpy as np

from opendbc.car.structs import car
from moonpilot.lab import model_braking
from moonpilot.lab.model_braking import episodes


class TestEpisodes(unittest.TestCase):
  def test_runs_within_merge_join_and_farther_runs_split(self):
    t = np.arange(40) * 0.05
    mask = np.zeros(40, dtype=bool)
    mask[2:5] = mask[10:12] = True  # 0.25 s apart: one episode
    mask[30:32] = True  # 0.9 s after the last masked frame: still within 1 s
    self.assertEqual(episodes(mask, t, np.zeros(40), merge_s=0.5), [slice(2, 12), slice(30, 32)])
    self.assertEqual(episodes(mask, t, np.zeros(40), merge_s=1.0), [slice(2, 32)])

  def test_never_spans_two_drives(self):
    t = np.arange(10) * 0.05
    mask = np.ones(10, dtype=bool)
    group = np.array([0] * 5 + [1] * 5)
    self.assertEqual(episodes(mask, t, group), [slice(0, 5), slice(5, 10)])

  def test_a_timestamp_gap_cuts_a_run(self):
    t = np.array([0.0, 0.05, 60.0, 60.05])
    self.assertEqual(episodes(np.ones(4, dtype=bool), t, np.zeros(4)), [slice(0, 2), slice(2, 4)])


class TestBuild(unittest.TestCase):
  def test_frames_without_a_logged_plan_read_as_no_plan(self):
    cs = SimpleNamespace(vEgo=20.0, aEgo=0.0, gasPressed=False, brakePressed=False, cruiseState=SimpleNamespace(enabled=False),
                         gearShifter=car.CarState.GearShifter.drive)
    lead = SimpleNamespace(present=False, radar=False, dRel=0.0, vLead=0.0, aLeadK=0.0)
    mv = SimpleNamespace(leadsV3=[], velocity=SimpleNamespace(x=[]), action=SimpleNamespace(desiredAcceleration=-1.0, shouldStop=False))
    messages = {"carState": SimpleNamespace(carState=cs), "carControl": SimpleNamespace(carControl=SimpleNamespace(longActive=True)),
                "radarState": SimpleNamespace(radarState=SimpleNamespace(leadOne=lead)), "modelV2": SimpleNamespace(modelV2=mv)}
    plan = SimpleNamespace(longitudinalPlan=SimpleNamespace(longitudinalPlanSource="e2e", aTarget=-0.7))

    class Reader:
      def __init__(self, data):
        pass

      def rows(self):
        return iter([(1_000_000_000, messages, {}, None), (1_050_000_000, messages, {}, plan)])

    with (
      mock.patch.object(model_braking, "LogReader", lambda path: [SimpleNamespace(logMonoTime=0)]),
      mock.patch.object(model_braking, "extract", return_value={}),
      mock.patch.object(model_braking, "ExtractReader", Reader),
    ):
      out = model_braking._build("route", "root", ["seg"])
    np.testing.assert_array_equal(out["e2e"], [0.0, 1.0])
    self.assertTrue(np.isnan(out["plan_a"][0]))
    self.assertEqual(out["plan_a"][1], -0.7)


if __name__ == "__main__":
  unittest.main()
