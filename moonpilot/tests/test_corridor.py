import unittest
from types import SimpleNamespace

import numpy as np

from opendbc.car.interfaces import ACCEL_MAX

from moonpilot.corridor import (
  MOONPILOT_CORRIDOR_HISTORY_S,
  MOONPILOT_SQUEEZE_ACCEL_MIN,
  MOONPILOT_SQUEEZE_FULL_WIDTH,
  MOONPILOT_SQUEEZE_MIN_WIDTH,
  RollingCorridor,
  _warp_xy,
  corridor_bounds,
  corridor_width,
  path_in_corridor,
  path_outside_alert,
  path_outside_fraction,
  squeeze_accel,
)
from moonpilot.tests.fakes import params
from moonpilot.tests.harness import inputs
from openpilot.cereal import log
from openpilot.selfdrive.locationd.locationd import CAM_ODO_POSE_DELAY
from openpilot.selfdrive.modeld.constants import ModelConstants




def _edge(x, y):
  return (list(x), list(y))


class TestCorridorBounds(unittest.TestCase):
  def test_orders_by_y_not_by_edge_index(self):
    # Swapped arguments: bounds must still be left ≤ right in the calibrated frame.
    xs = [0.0, 100.0]
    left, right = corridor_bounds(_edge(xs, [-4.0, -4.0]), _edge(xs, [4.0, 4.0]), [0.0, 50.0])
    self.assertTrue(np.allclose(left, -4.0))
    self.assertTrue(np.allclose(right, 4.0))
    left2, right2 = corridor_bounds(_edge(xs, [4.0, 4.0]), _edge(xs, [-4.0, -4.0]), [0.0, 50.0])
    self.assertTrue(np.allclose(left2, -4.0))
    self.assertTrue(np.allclose(right2, 4.0))

  def test_sample_outside_edge_span_is_unknown(self):
    xs = [10.0, 100.0]
    left, _ = corridor_bounds(_edge(xs, [-3.0, -3.0]), _edge(xs, [3.0, 3.0]), [0.0, 50.0, 150.0])
    self.assertTrue(np.isnan(left[0]))
    self.assertTrue(np.isfinite(left[1]))
    self.assertTrue(np.isnan(left[2]))

  def test_empty_or_mismatched_edge_is_all_unknown(self):
    left, right = corridor_bounds(_edge([0.0], [-1.0]), _edge([0.0, 1.0], [1.0, 1.0]), [0.0])
    self.assertTrue(np.isnan(left[0]) and np.isnan(right[0]))

  def test_width_is_positive_and_nan_off_span(self):
    xs = [0.0, 192.0]
    w = corridor_width(_edge(xs, [-5.0, -6.0]), _edge(xs, [5.0, 6.0]), [0.0, 96.0, 200.0])
    self.assertAlmostEqual(w[0], 10.0)
    self.assertAlmostEqual(w[1], 11.0)
    self.assertTrue(np.isnan(w[2]))


class TestPathInCorridor(unittest.TestCase):
  def _straight(self):
    # Parallel edges at ±4 m, path down the middle.
    xs = [0.0, 100.0]
    return _edge(xs, [-4.0, -4.0]), _edge(xs, [4.0, 4.0])

  def test_centered_path_is_inside(self):
    left, right = self._straight()
    flags = path_in_corridor([0.0, 50.0], [0.0, 0.0], left, right)
    self.assertTrue(np.all(flags == 1.0))

  def test_path_beyond_edge_is_outside(self):
    left, right = self._straight()
    flags = path_in_corridor([50.0], [5.0], left, right)
    self.assertEqual(flags[0], 0.0)

  def test_path_on_edge_is_inside_within_margin(self):
    left, right = self._straight()
    # Exactly on the left edge: inside by construction (margin ≥ 0).
    flags = path_in_corridor([50.0], [-4.0], left, right)
    self.assertEqual(flags[0], 1.0)
    # Past the margin: outside.
    flags = path_in_corridor([50.0], [-4.2], left, right, margin=0.15)
    self.assertEqual(flags[0], 0.0)

  def test_unknown_span_is_nan_not_free(self):
    left, right = self._straight()
    flags = path_in_corridor([150.0], [0.0], left, right)
    self.assertTrue(np.isnan(flags[0]))

  def test_empty_path_is_empty(self):
    left, right = self._straight()
    self.assertEqual(path_in_corridor([], [], left, right).size, 0)


class TestSqueezeAccel(unittest.TestCase):
  def _edges(self, width, xs=None):
    xs = list(np.asarray(xs if xs is not None else [0.0, 192.0], dtype=float))
    half = float(width) / 2.0
    return _edge(xs, [-half] * len(xs)), _edge(xs, [half] * len(xs))

  def test_wide_enough_is_inactive(self):
    left, right = self._edges(MOONPILOT_SQUEEZE_FULL_WIDTH + 0.5)
    self.assertEqual(squeeze_accel(left, right, [0.0, 50.0, 100.0]), ACCEL_MAX)

  def test_narrow_adds_a_bounded_brake(self):
    left, right = self._edges(MOONPILOT_SQUEEZE_FULL_WIDTH - 1.0)
    a = squeeze_accel(left, right, [0.0, 20.0, 40.0])
    self.assertLess(a, 0.0)
    self.assertGreaterEqual(a, MOONPILOT_SQUEEZE_ACCEL_MIN)

  def test_at_or_under_min_width_is_the_floor(self):
    for width in (MOONPILOT_SQUEEZE_MIN_WIDTH, MOONPILOT_SQUEEZE_MIN_WIDTH - 1.0, 0.0):
      with self.subTest(width=width):
        left, right = self._edges(width)
        self.assertAlmostEqual(squeeze_accel(left, right, [0.0, 10.0]), MOONPILOT_SQUEEZE_ACCEL_MIN, delta=1e-9)

  def test_narrow_outside_the_lookahead_is_inactive(self):
    # Pinch only after the 40 m window: the sample still spans it, but the binding width is past it.
    xs = [0.0, 45.0, 100.0]
    left, right = _edge(xs, [-6.0, -1.0, -1.0]), _edge(xs, [6.0, 1.0, 1.0])
    self.assertEqual(squeeze_accel(left, right, xs, x_ego=0.0), ACCEL_MAX)
    # Same edges with the car already past the wide part: the pinch is now inside the window.
    self.assertLess(squeeze_accel(left, right, xs, x_ego=40.0), 0.0)

  def test_unknown_span_is_inactive_not_free_braking(self):
    # Edges that only start at 50 m: samples 0…40 are NaN, so no candidate.
    left, right = self._edges(3.0, xs=[50.0, 192.0])
    self.assertEqual(squeeze_accel(left, right, [0.0, 10.0, 40.0]), ACCEL_MAX)

  def test_empty_edges_are_inactive(self):
    self.assertEqual(squeeze_accel(_edge([], []), _edge([], []), [0.0]), ACCEL_MAX)


class TestPathOutside(unittest.TestCase):
  def _straight(self, half=4.0):
    xs = [0.0, 100.0]
    return _edge(xs, [-half] * 2), _edge(xs, [half] * 2)

  def test_centered_path_is_not_outside(self):
    left, right = self._straight()
    self.assertEqual(path_outside_fraction([0.0, 20.0, 40.0], [0.0, 0.0, 0.0], left, right), 0.0)

  def test_path_beyond_edge_counts(self):
    left, right = self._straight()
    # Half the known samples outside → fraction 0.5 ≥ 0.25.
    frac = path_outside_fraction([10.0, 20.0, 30.0, 40.0], [5.0, 5.0, 0.0, 0.0], left, right)
    self.assertAlmostEqual(frac, 0.5)

  def test_unknown_samples_are_excluded_not_counted_as_inside(self):
    left, right = self._straight()
    # Only one known sample, and it is outside: fraction is 1.0, not 0.25 of four.
    frac = path_outside_fraction([10.0, 150.0], [5.0, 0.0], left, right)
    self.assertEqual(frac, 1.0)

  def test_no_known_samples_is_zero(self):
    left, right = self._straight()
    self.assertEqual(path_outside_fraction([150.0], [0.0], left, right), 0.0)

  def test_empty_path_is_zero(self):
    left, right = self._straight()
    self.assertEqual(path_outside_fraction([], [], left, right), 0.0)

  def test_lookahead_window_excludes_far_samples(self):
    left, right = self._straight()
    # Far sample outside, near samples inside: window is 40 m, so far does not count.
    frac = path_outside_fraction([10.0, 20.0, 80.0], [0.0, 0.0, 99.0], left, right)
    self.assertEqual(frac, 0.0)



def _outside_inputs():
  # Path half outside a ±4 m corridor over the near horizon.
  xs = [float(x) for x in np.linspace(0.0, 40.0, 9)]
  ys = [5.0 if x < 20.0 else 0.0 for x in xs]
  edge_xs = [0.0, 100.0]
  edges = [_edge(edge_xs, [-4.0, -4.0]), _edge(edge_xs, [4.0, 4.0])]
  sm = inputs(road_edges=edges)
  sm["modelV2"].position = log.XYZTData.new_message(x=xs, y=ys)
  return sm


class TestPathOutsideAlert(unittest.TestCase):
  def test_feature_off_returns_none(self):
    self.assertIsNone(path_outside_alert(_outside_inputs(), params(overrides={"MoonpilotPathOutside": False})))

  def test_lat_inactive_returns_none(self):
    sm = _outside_inputs()
    sm["carControl"].latActive = False
    self.assertIsNone(path_outside_alert(sm, params(overrides={"MoonpilotPathOutside": True})))


  def test_missing_edges_returns_none(self):
    sm = inputs()
    sm["modelV2"].position = log.XYZTData.new_message(x=[0.0], y=[0.0])
    self.assertIsNone(path_outside_alert(sm, params(overrides={"MoonpilotPathOutside": True})))


  def test_inside_path_returns_none(self):
    xs = [float(x) for x in np.linspace(0.0, 40.0, 9)]
    ys = [0.0] * 9
    edges = [_edge([0.0, 100.0], [-4.0, -4.0]), _edge([0.0, 100.0], [4.0, 4.0])]
    sm = inputs(road_edges=edges)
    sm["modelV2"].position = log.XYZTData.new_message(x=xs, y=ys)
    self.assertIsNone(path_outside_alert(sm, params(overrides={"MoonpilotPathOutside": True})))

  def test_outside_path_returns_event(self):
    sm = _outside_inputs()
    self.assertEqual(
      path_outside_alert(sm, params(overrides={"MoonpilotPathOutside": True})),
      log.OnroadEvent.EventName.pathOutside,
    )


class TestRollingCorridor(unittest.TestCase):
  def _edges(self, width, xs=None):
    xs = list(np.asarray(xs if xs is not None else [0.0, 192.0], dtype=float))
    half = float(width) / 2.0
    return _edge(xs, [-half] * len(xs)), _edge(xs, [half] * len(xs))


  def test_clear_drops_history(self):
    rc = RollingCorridor()
    left, right = self._edges(MOONPILOT_SQUEEZE_MIN_WIDTH)
    rc.push(0.0, (0.0, 0.0, 0.0), left, right)
    self.assertLess(rc.squeeze_accel((0.0, 0.0, 0.0), [0.0, 10.0]), 0.0)
    rc.clear()
    self.assertEqual(rc.squeeze_accel((0.0, 0.0, 0.0), [0.0, 10.0]), ACCEL_MAX)

  def test_history_expires_after_window(self):
    rc = RollingCorridor()
    left, right = self._edges(MOONPILOT_SQUEEZE_MIN_WIDTH)
    rc.push(0.0, (0.0, 0.0, 0.0), left, right)
    # Query far past the history window with a fresh push that also expires the old one.
    rc.push(MOONPILOT_CORRIDOR_HISTORY_S + 1.0, (100.0, 0.0, 0.0), *self._edges(MOONPILOT_SQUEEZE_FULL_WIDTH + 1.0))
    # Only the wide strip remains: inactive.
    self.assertEqual(rc.squeeze_accel((100.0, 0.0, 0.0), [0.0, 10.0]), ACCEL_MAX)

  def test_single_frame_matches_free_function(self):
    rc = RollingCorridor()
    left, right = self._edges(MOONPILOT_SQUEEZE_FULL_WIDTH - 1.0)
    rc.push(0.0, (0.0, 0.0, 0.0), left, right)
    a_roll = rc.squeeze_accel((0.0, 0.0, 0.0), [0.0, 20.0, 40.0])
    a_free = squeeze_accel(left, right, [0.0, 20.0, 40.0])
    self.assertAlmostEqual(a_roll, a_free, delta=1e-12)

  def test_intersection_keeps_narrowest_strip(self):
    # Frame 0: wide. Frame 1 (same pose): narrow. Intersection must be narrow.
    rc = RollingCorridor()
    wide = self._edges(MOONPILOT_SQUEEZE_FULL_WIDTH + 1.0)
    narrow = self._edges(MOONPILOT_SQUEEZE_MIN_WIDTH)
    rc.push(0.0, (0.0, 0.0, 0.0), *wide)
    rc.push(0.05, (0.0, 0.0, 0.0), *narrow)
    a = rc.squeeze_accel((0.0, 0.0, 0.0), [0.0, 10.0])
    self.assertAlmostEqual(a, MOONPILOT_SQUEEZE_ACCEL_MIN, delta=1e-9)

  def test_translation_warp_preserves_strip_under_straight_motion(self):
    # Car moves +10 m in x; strip stored at origin should still be under the car when queried
    # at the new pose after warp (relative SE2, identity yaw).
    rc = RollingCorridor()
    left, right = self._edges(MOONPILOT_SQUEEZE_MIN_WIDTH, xs=[0.0, 192.0])
    rc.push(0.0, (0.0, 0.0, 0.0), left, right)
    # Query at pose (10, 0, 0): warped strip is x' = x - 10, so sample_x=0 is still near the
    # original geometry's x=10 (inside the strip's span and still narrow).
    a = rc.squeeze_accel((10.0, 0.0, 0.0), [0.0, 10.0])
    self.assertLess(a, 0.0)



def _world_edges(phi, half=1.75, radius=100.0):
  """Left/right road edges of a left-hand arc as ENU (x east, y north) polylines, the car starting at the origin heading east."""
  c = np.stack([radius * np.sin(phi), radius * (1.0 - np.cos(phi))])
  n = np.stack([-np.sin(phi), np.cos(phi)])
  return c + half * n, c - half * n


def _observe(world, pose):
  """A world (ENU, left-positive) polyline as the model reports it: calibrated frame, y right-positive, sorted by x."""
  px, py, yaw = pose
  dx, dy = world[0] - px, world[1] - py
  x, y = np.cos(yaw) * dx + np.sin(yaw) * dy, -(-np.sin(yaw) * dx + np.cos(yaw) * dy)
  order = np.argsort(x)
  return x[order], y[order]


class TestWarp(unittest.TestCase):
  def test_edges_are_right_positive(self):
    # An observer 1 m north: a point straight ahead on the old axis is 1 m to its right, which is +y in the edges' frame.
    _, y = _warp_xy(np.array([10.0]), np.array([0.0]), (0.0, 0.0, 0.0), (0.0, 1.0, 0.0))
    self.assertAlmostEqual(float(y[0]), 1.0, delta=1e-12)

  def test_fixed_world_edges_warp_onto_each_other_along_a_curve(self):
    pose_a, pose_b = (0.0, 0.0, 0.0), (100.0 * np.sin(0.3), 100.0 * (1.0 - np.cos(0.3)), 0.3)
    for edge in range(2):
      with self.subTest(edge=edge):
        a_x, a_y = _observe(_world_edges(np.linspace(-0.05, 0.6, 3001))[edge], pose_a)
        b_x, b_y = _observe(_world_edges(np.linspace(-0.0499, 0.6, 3001))[edge], pose_b)
        wx, wy = _warp_xy(a_x, a_y, pose_a, pose_b)
        keep = (b_x[0] < wx) & (wx < b_x[-1])
        self.assertGreater(int(keep.sum()), 1000)
        self.assertLess(float(np.max(np.abs(np.interp(wx[keep], b_x, b_y) - wy[keep]))), 1e-3)


def _model(edges, eof_s):
  return SimpleNamespace(roadEdges=[SimpleNamespace(x=e[0], y=e[1]) for e in edges], timestampEof=int(eof_s * 1e9))


def _state(pose, pose_s):
  """The published pose is stamped at the odometry pose time, not its later camera frame."""
  return SimpleNamespace(egoPose=SimpleNamespace(valid=True, x=pose[0], y=pose[1], yaw=pose[2],
                                                monoTime=int(pose_s * 1e9)))


class TestSqueezeTiming(unittest.TestCase):
  V = 20.0
  T0 = 10.0

  def _straight(self, width, pinch=None):
    xs = np.linspace(0.0, 192.0, 193)
    w = np.full(xs.shape, float(width))
    if pinch is not None:
      w[(xs >= pinch[0]) & (xs <= pinch[1])] = MOONPILOT_SQUEEZE_MIN_WIDTH + 1.0
    return [(xs, -w / 2.0), (xs, w / 2.0)]

  def _call(self, rc, i, edges, state_i, pose_i):
    """Model frame `i` with the pose of frame `state_i` published, poses `V * 0.05` m apart along +x."""
    now = int((self.T0 + 0.05 * i + 0.05) * 1e9)
    state = _state((pose_i, 0.0, 0.0), self.T0 + 0.05 * state_i)
    return rc.squeeze(_model(edges, self.T0 + 0.05 * i), state, now, 0.0, self.V)

  def test_a_duplicated_pose_does_not_misregister_the_next_frame(self):
    # A 45-degree road, 4.5 m wide: the same world seen 1 m further on is shifted 1 m sideways if its frame reuses the
    # previous pose, which reads 3.5 m wide and fabricates -0.375 m/s^2.
    xs = np.linspace(-10.0, 250.0, 2000)
    world = [np.stack([xs, -xs + c]) for c in (2.25, -2.25)]
    def obs(x):
      return [_observe(w, (x, 0.0, 0.0)) for w in world]
    rc = RollingCorridor()
    self.assertEqual(self._call(rc, 0, obs(0.0), 0, 0.0), ACCEL_MAX)
    # Frame 1's pose has not been published yet: the state still carries frame 0's.
    self.assertEqual(self._call(rc, 1, obs(1.0), 0, 0.0), ACCEL_MAX)
    self.assertEqual(self._call(rc, 2, obs(2.0), 1, 1.0), ACCEL_MAX)
    self.assertEqual([h[1][0] for h in rc._hist], [0.0, 1.0])
    # The fixture does see the misregistration this guards.
    bad = RollingCorridor()
    bad.push(0.0, (0.0, 0.0, 0.0), *obs(0.0))
    bad.push(0.05, (0.0, 0.0, 0.0), *obs(1.0))
    self.assertAlmostEqual(bad.squeeze_accel((0.0, 0.0, 0.0), ModelConstants.X_IDXS, 1.0), -0.375, delta=1e-6)

  def test_a_matched_frame_equals_the_single_frame(self):
    edges = self._straight(6.0, pinch=(20.0, 30.0))
    rc = RollingCorridor()
    a = rc.squeeze(_model(edges, self.T0), _state((0.0, 0.0, 0.0), self.T0), int((self.T0 + 0.05) * 1e9), 0.5, self.V)
    self.assertAlmostEqual(a, squeeze_accel(*edges, ModelConstants.X_IDXS, x_ego=0.5), delta=1e-12)
    self.assertLess(a, 0.0)

  def test_a_pose_a_tick_late_still_matches(self):
    edges = self._straight(MOONPILOT_SQUEEZE_MIN_WIDTH, pinch=None)
    rc = RollingCorridor()
    self.assertAlmostEqual(self._call(rc, 0, edges, 0, 0.0), MOONPILOT_SQUEEZE_ACCEL_MIN, delta=1e-9)
    self._call(rc, 1, edges, 0, 0.0)
    self.assertEqual(len(rc._pending), 1)  # frame 1 waits for its own pose
    self._call(rc, 2, edges, 1, 1.0)
    self.assertEqual((len(rc._hist), len(rc._pending)), (2, 1))

  def test_current_narrow_strip_brakes_while_its_pose_is_delayed(self):
    wide, narrow = self._straight(6.0), self._straight(MOONPILOT_SQUEEZE_MIN_WIDTH)
    rc = RollingCorridor()
    self.assertEqual(self._call(rc, 0, wide, 0, 0.0), ACCEL_MAX)
    self.assertEqual(self._call(rc, 1, wide, 0, 0.0), ACCEL_MAX)
    self.assertEqual(self._call(rc, 2, narrow, 0, 0.0), MOONPILOT_SQUEEZE_ACCEL_MIN)
    self.assertEqual(len(rc._hist), 1)  # the narrow frame is not yet registered
    self.assertEqual(len(rc._pending), 2)

  def test_delayed_odometry_matches_capture_time_during_changing_motion(self):
    poses = [(0.0, 0.0, 0.0), (0.5, 0.0, 0.02), (1.2, 0.03, 0.06),
             (2.1, 0.12, 0.12), (3.2, 0.30, 0.20)]
    rc = RollingCorridor()
    world = _world_edges(np.linspace(-0.1, 1.0, 3001))
    delay_frames = round(CAM_ODO_POSE_DELAY / 0.05)
    for i in range(delay_frames, len(poses)):
      edges = [_observe(edge, poses[i]) for edge in world]
      pose_time = self.T0 + (i - delay_frames) * 0.05
      rc.squeeze(_model(edges, self.T0 + i * 0.05), _state(poses[i - delay_frames], pose_time),
                 int((self.T0 + i * 0.05 + 0.05) * 1e9), 0.0, 20.0)
    # A later odometry frame supplies the pose at frame 2's capture, not frame 2's own older pose.
    self.assertEqual(len(rc._hist), 1)
    np.testing.assert_allclose(rc._hist[0][1], poses[2])

  def test_a_pose_snap_clears_the_history(self):
    narrow, wide = self._straight(3.0), self._straight(6.0)
    rc = RollingCorridor()
    self.assertLess(self._call(rc, 0, narrow, 0, 0.0), 0.0)
    for i in range(1, 5):  # the narrow strip bridges while the poses are consistent with driving
      self.assertLess(self._call(rc, i, wide, i, float(i)), 0.0)
    self.assertEqual(self._call(rc, 5, wide, 5, 65.0), ACCEL_MAX)  # a 60 m GPS rebase between two frames
    self.assertEqual(len(rc._hist), 1)

  def test_no_pose_is_the_single_frame_and_forgets_the_history(self):
    narrow, wide = self._straight(3.0), self._straight(6.0)
    rc = RollingCorridor()
    self.assertLess(self._call(rc, 0, narrow, 0, 0.0), 0.0)
    now = int((self.T0 + 0.1) * 1e9)
    self.assertEqual(rc.squeeze(_model(wide, self.T0 + 0.05), None, now, 0.0, self.V), ACCEL_MAX)
    self.assertEqual(len(rc._hist), 0)

  def test_fewer_than_two_edges_is_inactive(self):
    rc = RollingCorridor()
    self.assertEqual(self._call(rc, 0, self._straight(3.0)[:1], 0, 0.0), ACCEL_MAX)



if __name__ == "__main__":
  unittest.main()
