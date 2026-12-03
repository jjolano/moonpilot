import contextlib
import unittest
from types import SimpleNamespace
from unittest import mock

import numpy as np

from openpilot.common.filter_simple import FirstOrderFilter
from openpilot.common.realtime import DT_MDL

from moonpilot.lab import inpath
from moonpilot.lab.inpath import emulate_t_follow, grid, raw_in_path
from moonpilot.lead import MOONPILOT_INPATH_GRID, MOONPILOT_INPATH_RC, rise_hold, lead_in_path
from moonpilot.longitudinal import MOONPILOT_T_FOLLOW
from moonpilot.tests.harness import inputs, lead, planner as make_planner, slot


class TestInPathEmulation(unittest.TestCase):
  def test_raw_is_the_unfiltered_lead_in_path(self):
    """The lab's vectorized inPath is `lead.lead_in_path` before its filter, on leadd's own grid."""
    t = np.array([0.0, 2.0, 4.0, 6.0, 8.0, 10.0])
    x = np.array([60.0, 90.0, 120.0, 150.0, 180.0, 210.0])
    y = np.array([0.4, 0.9, 5.0, 1.0, 3.0, -6.0])
    s = np.array([0.4, 2.5, 0.1, 1.2, 1.7, 1.8])
    path_x, path_y = np.linspace(0.0, 192.0, 33), np.linspace(0.0, 3.0, 33)  # right-positive, as modelV2 logs it
    real = lead_in_path(t, x, y, s, path_x, path_y, FirstOrderFilter(0.0, MOONPILOT_INPATH_RC, DT_MDL))
    grid = lambda v: np.interp(MOONPILOT_INPATH_GRID, t, v)[None]  # noqa: E731
    lead_x = grid(x)
    mine = raw_in_path(grid(y), grid(s), -np.interp(lead_x, path_x, path_y))
    self.assertAlmostEqual(float(mine[0]), real, places=9)

  def test_the_emulated_latch_is_the_planners(self):
    """Rise-hold filter, hysteresis latch and slew, frame for frame against the real `time_gap`."""
    raw = np.array([1.0] * 5 + [0.02] * 60 + [0.2] * 5 + [0.6] * 3 + [0.0] * 50 + [0.9] * 60 + [0.05] * 70)
    n = len(raw)
    d = {
      "route": np.zeros(n), "mp_present": np.ones(n), "mp_source": np.ones(n), "lead": np.ones(n),
      "base": np.full(n, MOONPILOT_T_FOLLOW[1]),
    }
    tf, leaving = emulate_t_follow(raw, d, np.ones(n, dtype=bool))

    planner, filt = make_planner(), FirstOrderFilter(1.0, MOONPILOT_INPATH_RC, DT_MDL)
    for i in range(n):
      trajectory = slot(rise_hold(float(raw[i]), filt))
      self.assertAlmostEqual(planner.time_gap(inputs(lead=lead(35.0, 20.0), moonpilot_leads=[trajectory])), tf[i], places=9, msg=f"frame {i}")
      self.assertEqual(planner.lead_leaving, bool(leaving[i]), f"frame {i}")
    self.assertTrue(leaving.any() and not leaving.all())

  def test_a_radar_only_frame_resets_the_filter_like_an_empty_slot(self):
    """leadd resets its in-path filter whenever the slot is not a present vision slot: after a radar-only stretch the filter
    restarts from 1.0, so one low frame cannot latch what the held low value would."""
    n = 85
    present, source = np.ones(n), np.ones(n)
    source[80:84] = 2  # four radar-only frames
    d = {"route": np.zeros(n), "mp_present": present, "mp_source": source, "lead": np.ones(n), "base": np.full(n, MOONPILOT_T_FOLLOW[1])}
    _, leaving = emulate_t_follow(np.full(n, 0.02), d, source == 1)
    self.assertTrue(leaving[79])
    self.assertFalse(leaving[84])

  def test_beyond_path_samples_carry_no_evidence_unless_clamped(self):
    t = np.array([0.0, 2.0, 4.0, 6.0, 8.0, 10.0])
    d = {
      "lx": np.array([[60.0, 90.0, 120.0, 150.0, 180.0, 210.0]]), "lt": t[None], "ly": np.full((1, 6), 1.5), "lystd": np.full((1, 6), 0.5),
      "px": np.linspace(0.0, 100.0, 33)[None], "py": np.linspace(0.0, -3.0, 33)[None],
    }
    x, y, s, p = grid(d, [0])
    beyond = x[0] > 100.0
    self.assertTrue(beyond.any() and not beyond.all())
    self.assertTrue(np.isnan(p[0][beyond]).all() and np.isfinite(p[0][~beyond]).all())
    inside = raw_in_path(y[:, ~beyond], s[:, ~beyond], p[:, ~beyond])
    self.assertAlmostEqual(float(raw_in_path(y, s, p)[0]), float(inside[0]), places=12)
    # the drives' leadd held the path's end value for those samples
    _, _, _, held = grid(d, [0], "clamp")
    self.assertTrue(np.isfinite(held).all())
    self.assertNotAlmostEqual(float(raw_in_path(y, s, held)[0]), float(inside[0]), places=6)
    # nothing inside the path: no evidence at all
    d["px"] = np.linspace(0.0, 10.0, 33)[None]
    x, y, s, p = grid(d, [0])
    self.assertEqual(float(raw_in_path(y, s, p)[0]), 1.0)

  def test_the_lab_matches_leadd_with_samples_beyond_the_path(self):
    t = np.array([0.0, 2.0, 4.0, 6.0, 8.0, 10.0])
    x = np.array([60.0, 90.0, 120.0, 150.0, 180.0, 210.0])
    y, s = np.array([0.4, 0.9, 1.5, 1.0, 3.0, -6.0]), np.array([0.4, 1.5, 0.3, 1.2, 1.7, 1.8])
    path_x, path_y = np.linspace(0.0, 100.0, 33), np.linspace(0.0, 1.0, 33)
    real = lead_in_path(t, x, y, s, path_x, path_y, FirstOrderFilter(0.0, MOONPILOT_INPATH_RC, DT_MDL))
    d = {"lx": x[None], "lt": t[None], "ly": y[None], "lystd": s[None], "px": path_x[None], "py": path_y[None]}
    _, gy, gs, gp = grid(d, [0])
    self.assertAlmostEqual(float(raw_in_path(gy, gs, gp)[0]), real, places=9)


class TestLatchBuild(unittest.TestCase):
  def test_it_returns_the_arrays_the_pooled_reports_read(self):
    class Planner:
      lead_leaving = False

      def __init__(self, cp):
        self.calls = 0

      def time_gap(self, sm):
        self.calls += 1
        self.lead_leaving = self.calls > 1
        return 1.0 + self.calls

    class Reader:
      def __init__(self, data):
        pass

      def rows(self):
        return iter([(i, {}, {}, None) for i in range(3)])

    with (
      mock.patch.object(inpath.lab_planner, "extract", return_value={"cp": np.zeros(1, dtype=np.uint8)}),
      mock.patch.object(inpath.lab_planner, "ExtractReader", Reader),
      mock.patch.object(inpath, "decode_car_params", return_value=None),
      mock.patch.object(inpath, "MoonpilotLongitudinalPlanner", Planner),
      mock.patch.object(inpath, "_replay_env", lambda *a: contextlib.nullcontext(SimpleNamespace(now_ns=0))),
    ):
      out = inpath._latch_build([], "root", "route")
    np.testing.assert_array_equal(out["t_follow"], [2.0, 3.0, 4.0])
    np.testing.assert_array_equal(out["leaving"], [False, True, True])


if __name__ == "__main__":
  unittest.main()
