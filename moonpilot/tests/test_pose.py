"""Synthetic behavior checks for the GPS-gated pose tracker."""

import math
import unittest

import numpy as np

from openpilot.cereal import messaging
from openpilot.selfdrive.locationd.locationd import CAM_ODO_POSE_DELAY, MIN_STD_SANITY_CHECK

from moonpilot.pose import (
  MOONPILOT_POSE_GATE_RADIUS,
  MOONPILOT_POSE_GPS_ALPHA,
  MOONPILOT_POSE_MAX_HACC,
  MOONPILOT_POSE_PRIOR_WINDOW_S,
  MOONPILOT_POSE_REBASE_STREAK,
  OdometrySample,
  PoseTracker,
  PriorChannel,
  fill_ego_pose,
  latlon_to_enu,
  odometry_sample,
  push_odometry_sample,
  read_ego_pose,
)

# An arbitrary monotonic time in the same order of magnitude as the runtime's, so the pose-time
# subtraction and the nanosecond round trip are exercised at the size they happen at.
ODOMETRY_MONO = 5_980_000.0

class TestPoseTracker(unittest.TestCase):
  def test_fill_ego_pose_is_invalid_until_the_first_fix_rebases(self):
    from openpilot.cereal import messaging

    t = PoseTracker()
    t.push_odom(1.0, v_forward=10.0, yaw_rate=0.0)
    msg = messaging.new_message("moonpilotState")
    fill_ego_pose(msg, t, 1.0)
    self.assertFalse(msg.moonpilotState.egoPose.valid)

    self.assertTrue(t.push_gps(43.7, -79.8, horizontal_accuracy=2.0))
    t.push_odom(1.05, v_forward=10.0, yaw_rate=0.0)
    fill_ego_pose(msg, t, 1.05)
    pose = msg.moonpilotState.egoPose
    self.assertTrue(pose.valid)
    self.assertEqual(pose.monoTime, int(1.05 * 1e9))
    self.assertAlmostEqual(pose.x, 0.5, delta=1e-6)
    self.assertAlmostEqual(pose.y, 0.0, delta=1e-6)
    self.assertAlmostEqual(pose.yaw, 0.0, delta=1e-6)
    self.assertEqual(read_ego_pose(msg.moonpilotState, int(1.05e9)), (pose.x, pose.y, pose.yaw))
    fill_ego_pose(msg, t, 1.6)
    self.assertFalse(pose.valid)
    self.assertIsNone(read_ego_pose(msg.moonpilotState, int(1.6e9)))

  def test_latlon_to_enu_is_local_and_linear(self):
    x, y = latlon_to_enu(43.7, -79.8, 43.7, -79.8)
    self.assertEqual((x, y), (0.0, 0.0))
    # One degree of latitude is ~111 km; one of longitude at this latitude is shorter.
    _, y = latlon_to_enu(44.7, -79.8, 43.7, -79.8)
    self.assertAlmostEqual(y, 111_000, delta=1_000)
    x, _ = latlon_to_enu(43.7, -78.8, 43.7, -79.8)
    self.assertAlmostEqual(x, 81_000, delta=2_000)

  def test_first_fix_rebases_and_later_fixes_soft_correct(self):
    t = PoseTracker()
    # Dead-reckon 10 m east with no origin yet — still allowed, just not absolute.
    for i in range(21):
      t.push_odom(i * 0.05, v_forward=10.0, yaw_rate=0.0)
    self.assertFalse(t.has_origin)
    self.assertAlmostEqual(t.x, 10.0, delta=1e-6)

    # First fix: origin set, position snapped to 0, history dropped on purpose.
    self.assertTrue(t.push_gps(43.7, -79.8, horizontal_accuracy=2.0))
    self.assertTrue(t.has_origin)
    self.assertEqual((t.x, t.y), (0.0, 0.0))

    # A fix 5 m north of where VO put us pulls the estimate partway there.
    lat = 43.7 + math.degrees(5.0 / 6_378_137.0)
    self.assertTrue(t.push_gps(lat, -79.8, horizontal_accuracy=2.0))
    self.assertAlmostEqual(t.y, 5.0 * MOONPILOT_POSE_GPS_ALPHA, delta=1e-9)
    self.assertAlmostEqual(t.x, 0.0, delta=1e-9)

  def test_gated_fixes_do_not_move_the_estimate(self):
    t = PoseTracker()
    self.assertFalse(t.push_gps(43.7, -79.8, has_fix=False))
    self.assertFalse(t.has_origin)
    # Above the accuracy ceiling: unknown-but-huge is not a gate we trust either.
    self.assertFalse(t.push_gps(43.7, -79.8, horizontal_accuracy=MOONPILOT_POSE_MAX_HACC + 1.0))
    self.assertFalse(t.has_origin)
    # Negative accuracy is nonsense.
    self.assertFalse(t.push_gps(43.7, -79.8, horizontal_accuracy=-1.0))
    self.assertFalse(t.has_origin)

    # hacc == 0 is "unknown" on qcom (every corpus sample), and passes as hasFix-only.
    self.assertTrue(t.push_gps(43.7, -79.8, horizontal_accuracy=0.0))
    self.assertTrue(t.has_origin)

  def test_an_outlier_fix_is_rejected_by_radius(self):
    t = PoseTracker()
    self.assertTrue(t.push_gps(43.7, -79.8, horizontal_accuracy=2.0))
    # 100 m north: past the radius, so not a correction.
    lat = 43.7 + math.degrees(100.0 / 6_378_137.0)
    self.assertFalse(t.push_gps(lat, -79.8, horizontal_accuracy=2.0))
    self.assertEqual((t.x, t.y), (0.0, 0.0))
    # Just inside the radius still corrects.
    lat = 43.7 + math.degrees((MOONPILOT_POSE_GATE_RADIUS - 1.0) / 6_378_137.0)
    self.assertTrue(t.push_gps(lat, -79.8, horizontal_accuracy=2.0))

  def test_a_rejected_streak_rebases_instead_of_dying_in_the_gate(self):
    """Sustained >radius disagreement is a lost dead-reckon, not multipath forever."""
    t = PoseTracker()
    self.assertTrue(t.push_gps(43.7, -79.8, horizontal_accuracy=2.0))
    lat_far = 43.7 + math.degrees(100.0 / 6_378_137.0)
    for _ in range(MOONPILOT_POSE_REBASE_STREAK - 1):
      self.assertFalse(t.push_gps(lat_far, -79.8, horizontal_accuracy=2.0))
    self.assertTrue(t.push_gps(lat_far, -79.8, horizontal_accuracy=2.0))
    self.assertAlmostEqual(t.y, 100.0, delta=1e-6)
    # The streak resets: the next fix, now near the rebased position, soft-corrects.
    # A fix still near the original origin would be 95 m out and correctly rejected again.
    lat_ok = 43.7 + math.degrees(105.0 / 6_378_137.0)
    self.assertTrue(t.push_gps(lat_ok, -79.8, horizontal_accuracy=2.0))
    self.assertAlmostEqual(t.y, 100.0 + MOONPILOT_POSE_GPS_ALPHA * 5.0, delta=1e-6)

  def test_a_parked_bearing_does_not_steal_the_heading(self):
    t = PoseTracker()
    t.push_odom(0.0, v_forward=0.0, yaw_rate=0.0)
    t.yaw = 0.5  # already moving / turning before the fix
    self.assertTrue(t.push_gps(43.7, -79.8, bearing_deg=180.0, speed=0.1))
    self.assertAlmostEqual(t.yaw, 0.5)

  def test_a_moving_fix_seeds_yaw_from_course_over_ground(self):
    t = PoseTracker()
    # Course 90° = due east; local yaw is CCW from east, so 0.
    self.assertTrue(t.push_gps(43.7, -79.8, bearing_deg=90.0, speed=10.0))
    self.assertAlmostEqual(t.yaw, 0.0, delta=1e-9)
    # Course 0° = due north = +90° local.
    t2 = PoseTracker()
    self.assertTrue(t2.push_gps(43.7, -79.8, bearing_deg=0.0, speed=10.0))
    self.assertAlmostEqual(t2.yaw, math.pi / 2.0, delta=1e-9)

  def test_a_slow_first_fix_leaves_yaw_for_later_course_blends(self):
    """The corpus case: first fix under the speed gate, so yaw is not seeded."""
    t = PoseTracker()
    self.assertTrue(t.push_gps(43.7, -79.8, bearing_deg=214.0, speed=1.2))
    self.assertEqual(t.yaw, 0.0)  # not seeded — below MOONPILOT_POSE_BEARING_MIN_SPEED
    # Once moving, each fix blends toward course (bearing 0° = north = +π/2).
    self.assertTrue(t.push_gps(43.7, -79.8, bearing_deg=0.0, speed=10.0))
    self.assertGreater(t.yaw, 0.0)
    self.assertLess(t.yaw, math.pi / 2.0)

  def test_odom_gaps_are_skipped_not_leapt(self):
    t = PoseTracker()
    t.push_odom(0.0, v_forward=10.0, yaw_rate=0.0)
    # A 2 s hole: do not integrate 20 m through the gap.
    t.push_odom(2.0, v_forward=10.0, yaw_rate=0.0)
    self.assertAlmostEqual(t.x, 0.0, delta=1e-9)

  def test_a_fused_chain_beats_raw_dead_reckoning_under_scale_error(self):
    """Periodic GPS fixes correct a VO forward speed scale that runs 10 % fast."""
    dt = 0.05
    v_true = 10.0
    n = 400  # 20 s, 200 m east (yaw stays 0, matching the odom integrate)
    fused = PoseTracker()
    raw_x = 0.0
    lat0, lon0 = 43.7, -79.8
    m_per_deg_lon = 6_378_137.0 * math.cos(math.radians(lat0))

    for i in range(n + 1):
      t = i * dt
      if i % int(round(1.0 / dt)) == 0:
        # Eastward truth as a noiseless GPS fix. The t=0 fix sets the origin before any
        # motion, so fused.x and truth_x share a frame (a later rebase would drop the
        # first leg and leave a constant offset against absolute truth).
        lon = lon0 + math.degrees(v_true * t / m_per_deg_lon)
        fused.push_gps(lat0, lon, horizontal_accuracy=2.0)
      # Fused dead-reckons on the true (wheel) forward; raw integrates the bad VO scale.
      fused.push_odom(t, v_forward=v_true, yaw_rate=0.0)
      if i > 0:
        raw_x += v_true * 1.1 * dt

    truth_x = v_true * n * dt
    fused_err = abs(fused.x - truth_x)
    raw_err = abs(raw_x - truth_x)
    self.assertLess(fused_err, raw_err)
    # With a 1 Hz gate the residual is small, not merely "better than terrible".
    self.assertLess(fused_err, 5.0)

  def test_camera_odometry_is_forward_right_down_and_the_pose_is_enu(self):
    """A right turn (+rot z) heading east lowers the CCW yaw; a rightward slide (+trans y) heading east moves south."""
    def step(rot_z, trans_y):
      t = PoseTracker()
      for time_s in (0.0, 0.1):
        push_odometry_sample(t, OdometrySample(time_s, 0.0, np.array([0.0, trans_y, 0.0]), np.array([0.0, 0.0, rot_z])))
      return t

    self.assertAlmostEqual(step(0.2, 0.0).yaw, -0.02, delta=1e-12)
    self.assertAlmostEqual(step(0.0, 1.0).y, -0.1, delta=1e-12)


class TestPriorChannel(unittest.TestCase):
  def test_reads_the_pose_time_not_the_latest_sample(self):
    channel = PriorChannel()
    for i in range(20):  # 0.2 s at 100 Hz
      channel.push(i * 0.01, 20.0 + i)
    at_pose_time = channel.at(0.15)
    assert at_pose_time is not None  # the samples span it, which is the claim under test
    self.assertAlmostEqual(at_pose_time, 35.0, delta=1e-9)

  def test_a_time_it_cannot_span_is_not_extrapolated(self):
    channel = PriorChannel()
    for i in range(10):
      channel.push(i * 0.01, 20.0)
    self.assertIsNone(channel.at(5.0))  # after the samples
    self.assertIsNone(channel.at(-1.0))  # before them
    self.assertIsNone(channel.at(float("nan")))
    self.assertIsNone(PriorChannel().at(0.0))  # nothing pushed at all

  def test_a_non_finite_sample_never_enters_the_channel(self):
    channel = PriorChannel()
    for i in range(10):
      channel.push(i * 0.01, float("nan") if i == 5 else 20.0)
    at_pose_time = channel.at(0.05)
    assert at_pose_time is not None
    self.assertAlmostEqual(at_pose_time, 20.0, delta=1e-9)

  def test_the_channel_forgets_what_left_it(self):
    channel = PriorChannel()
    for i in range(300):
      channel.push(i * 0.01, 20.0)
    self.assertGreaterEqual(channel.window[0][0], 2.99 - MOONPILOT_POSE_PRIOR_WINDOW_S)


class TestIngest(unittest.TestCase):
  """The calibrated-frame odometry and the wheel speed read at its pose time."""

  @staticmethod
  def _odometry(trans_std=(0.02, 0.02, 0.02), rot_z=0.0, mono=ODOMETRY_MONO):
    odometry = messaging.new_message("cameraOdometry").cameraOdometry
    odometry.trans, odometry.transStd, odometry.rot = [20.0, 0.0, 0.0], list(trans_std), [0.0, 0.0, rot_z]
    odometry.timestampEof = int(mono * 1e9)
    return odometry

  @staticmethod
  def _prior(v_ego=20.0, ramp=0.0):
    prior = PriorChannel()
    for i in range(40):
      t = ODOMETRY_MONO - 0.2 + i * 0.01
      prior.push(t, v_ego + ramp * (t - ODOMETRY_MONO))
    return prior

  def test_the_sample_is_stamped_from_the_exposure_not_the_publish_time(self):
    """The prior is a ramp, so the stamp decides the speed: the publish time trails the exposure by a median 30.5 ms, and
    reading there would be 0.3 m/s off."""
    sample = odometry_sample(self._odometry(), self._prior(ramp=10.0))
    assert sample is not None and sample.v_ego is not None
    self.assertAlmostEqual(sample.mono_time, ODOMETRY_MONO - CAM_ODO_POSE_DELAY, delta=1e-9)
    self.assertAlmostEqual(sample.v_ego, 20.0 - 10.0 * CAM_ODO_POSE_DELAY, delta=1e-6)

  def test_a_frame_the_model_does_not_trust_is_skipped(self):
    self.assertIsNotNone(odometry_sample(self._odometry(), self._prior()))  # the control
    self.assertIsNone(odometry_sample(self._odometry(), self._prior(), valid=False))
    for trans_std in ([1e-6, 0.02, 0.02], [MIN_STD_SANITY_CHECK, 0.02, 0.02], [0.02, 0.0, 0.02],
                      [float("nan"), 0.02, 0.02], [1e5, 1e5, 1e5]):
      with self.subTest(trans_std=trans_std):
        self.assertIsNone(odometry_sample(self._odometry(trans_std), self._prior()))

  def test_the_pose_steps_at_the_wheel_speed_and_falls_back_to_the_odometrys(self):
    for prior, v_forward in ((self._prior(v_ego=19.5), 19.5), (PriorChannel(), 20.0)):
      with self.subTest(v_forward=v_forward):
        tracker, dt = PoseTracker(), 0.05
        for k in range(2):
          push_odometry_sample(tracker, odometry_sample(self._odometry(rot_z=0.1, mono=ODOMETRY_MONO + k * dt), prior))
        self.assertAlmostEqual(tracker.x, v_forward * math.cos(0.5 * 0.1 * dt) * dt, delta=1e-6)
        self.assertAlmostEqual(tracker.yaw, -0.1 * dt, delta=1e-6)  # +rot z is a right turn; the tracker is CCW



if __name__ == "__main__":
  unittest.main()
