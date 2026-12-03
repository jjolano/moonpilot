import unittest
from types import SimpleNamespace
from unittest import mock

import numpy as np

from openpilot.common.realtime import DT_CTRL

from moonpilot.lab import lateral
from moonpilot.lab.damping import _curve_windows, _shape, _stretches, _turns
from moonpilot.lagd import MOONPILOT_LAT_LAG_MAX_APPLIED


class TestTurnDetection(unittest.TestCase):
  def setUp(self):
    self.t = np.arange(1000) * DT_CTRL
    self.la = np.zeros(1000)
    self.la[200:401] = np.r_[np.linspace(0, 1.5, 101), np.linspace(1.5, 0, 101)[1:]]
    self.mask = np.ones(1000, dtype=bool)

  def test_turns(self):
    self.assertEqual(_turns(self.la, self.mask), [300])
    self.la[800] = 0.9
    self.assertEqual(_turns(self.la, self.mask), [300])  # below 1 m/s^2
    self.la[500:701] = np.linspace(0, 1.2, 201)
    self.assertEqual(_turns(self.la, self.mask), [300, 700])  # more than +-2 s apart, so both count
    self.mask[700] = False
    self.assertEqual(_turns(self.la, self.mask), [300])  # the peak itself must be under the mask

  def test_stretches(self):
    self.assertEqual(_stretches(self.la, 300, self.mask), [(210, 300), (300, 391)])
    self.mask[250] = False
    self.assertEqual(_stretches(self.la, 300, self.mask), [None, (300, 391)])  # only the side leaving the mask is dropped
    self.mask[350] = False
    self.assertEqual(_stretches(self.la, 300, self.mask), [None, None])

  def test_shape(self):
    la = np.zeros(1000)
    la[100:301] = np.linspace(0, 1, 201)  # a linear 2 s build: steepest rate 0.5 /s of a peak of 1
    self.assertAlmostEqual(_shape(la, self.t, 300, -1, self.mask), 0.5)
    self.mask[200] = False
    self.assertIsNone(_shape(la, self.t, 300, -1, self.mask))

  def test_curve_windows(self):
    t = np.arange(3000) * DT_CTRL
    d = {
      "t": t,
      "v_ego": np.full(3000, 10.0),
      "lat_active": np.r_[np.zeros(500, bool), np.ones(2000, bool), np.zeros(500, bool)],
      "pressed": np.zeros(3000, dtype=bool),
    }
    la = np.zeros(3000)
    la[600:700] = 1.2
    la[1200:1300] = 1.2
    self.assertEqual(_curve_windows(d, la), [600, 900, 1200])  # the 300-frame step grid's windows over the two bumps
    d["pressed"][1250] = True  # a press kills the windows containing it, not the earlier one
    self.assertEqual(_curve_windows(d, la), [600])
    d["v_ego"][:] = 20.0
    self.assertEqual(_curve_windows(d, la), [])  # outside the measured 3-17 m/s


class TestControllerReplayInputs(unittest.TestCase):
  """The replay drives the controller with what controlsd does: the capped lateral delay, and no damping on a car without a signed rate."""

  def _replay(self, brand, delay):
    n, calls = 3, {}
    d = {"cp": np.zeros(1, dtype=np.uint8), "t": np.arange(n), "lat_delay": np.full(n, delay), "tp_ok": np.zeros(n), "lat_active": np.ones(n),
         **{k: np.zeros(n) for k in ("stiffness", "steer_ratio", "v_ego", "angle", "rate", "pressed", "angle_offset", "roll", "steer_limited", "curvature")}}

    class Controller:
      def __init__(self, CP, CI, dt, hysteresis, damping_t, *rest):
        calls["damping_t"] = damping_t

      def reset(self):
        pass

      def update(self, active, CS, VM, lp, limited, curvature, steer_limited, lat_delay):
        calls.setdefault("lat_delay", []).append(lat_delay)
        return 0.0, 0.0, None

    CP = SimpleNamespace(carFingerprint="x", brand=brand)
    with (
      mock.patch.object(lateral, "decode_car_params", return_value=CP), mock.patch.object(lateral, "interfaces", {"x": lambda CP: None}),
      mock.patch.object(lateral, "VehicleModel", lambda CP: SimpleNamespace(update_params=lambda *a: None)),
      mock.patch.object(lateral, "MoonpilotLatControlTorque", Controller),
    ):
      lateral.replay_torque(d, lateral.TorqueConfig(damping_t=0.1, delay_offset=0.05))
    return calls

  def test_the_published_delay_is_capped_before_the_controller_reads_it(self):
    calls = self._replay("toyota", 0.5)
    self.assertEqual(calls["lat_delay"], [MOONPILOT_LAT_LAG_MAX_APPLIED + 0.05] * 3)
    self.assertAlmostEqual(self._replay("toyota", 0.1)["lat_delay"][0], 0.15)

  def test_the_reference_reads_the_capped_delay_too(self):
    d = {"lat_delay": np.array([0.5]), "v_ego": np.array([10.0]), "m_t": np.array([0.0]), "now": np.array([0.0]), "m_valid": np.array([True])}
    with mock.patch.object(lateral, "curvature_reference", return_value=0.0) as ref, mock.patch.object(lateral, "model_at"):
      lateral.reference_at(d, 0, 0, 0.0)
    self.assertEqual(ref.call_args.kwargs["lat_delay"], MOONPILOT_LAT_LAG_MAX_APPLIED)

  def test_damping_is_off_where_the_steering_rate_is_unsigned(self):
    self.assertEqual(self._replay("hyundai", 0.2)["damping_t"], 0.0)


if __name__ == "__main__":
  unittest.main()
