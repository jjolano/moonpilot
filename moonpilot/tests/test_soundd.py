import unittest
from unittest.mock import patch

from openpilot.selfdrive.ui.soundd import ALERT_MAX_TIME, ALERT_RAMP_TIME, MAX_VOLUME, AudibleAlert, Soundd, critical_max_sounds


class TestSounddAlertVolume(unittest.TestCase):
  def test_system_warning_holds_volume_user_warning_ramps_and_both_switch_sounds(self):
    for alert in critical_max_sounds:
      with self.subTest(alert=alert):
        soundd = Soundd.__new__(Soundd)
        soundd.current_alert = AudibleAlert.none
        soundd.current_sound = AudibleAlert.none
        soundd.current_volume = 0.37
        soundd.current_sound_frame = 0
        soundd.ramp_start_volume = 0.1
        soundd.ramp_start_time = 0.0
        soundd.pending_stop = False

        with patch("openpilot.selfdrive.ui.soundd.time.monotonic", return_value=10.0):
          soundd.update_alert(alert)

        self.assertEqual(soundd.ramp_start_volume, 0.37)
        for elapsed in (ALERT_RAMP_TIME / 2, ALERT_MAX_TIME):
          with patch("openpilot.selfdrive.ui.soundd.time.monotonic", return_value=10.0 + elapsed):
            soundd.update_alert_volume()
          expected_volume = 0.37
          if alert == AudibleAlert.warningImmediateUser:
            expected_volume += (MAX_VOLUME - expected_volume) * min(elapsed / ALERT_RAMP_TIME, 1)
          self.assertAlmostEqual(soundd.current_volume, expected_volume)
          if elapsed < ALERT_MAX_TIME:
            self.assertEqual(soundd.current_sound, alert)
          else:
            self.assertEqual(soundd.current_sound, critical_max_sounds[alert])
            self.assertEqual(soundd.current_sound_frame, 0)

  def test_non_warning_alert_does_not_change_volume_or_sound(self):
    soundd = Soundd.__new__(Soundd)
    soundd.current_alert = AudibleAlert.engage
    soundd.current_sound = AudibleAlert.engage
    soundd.current_volume = 0.37
    soundd.current_sound_frame = 7
    soundd.ramp_start_volume = 0.1
    soundd.ramp_start_time = 0.0

    soundd.update_alert_volume()

    self.assertEqual(soundd.current_volume, 0.37)
    self.assertEqual(soundd.current_sound, AudibleAlert.engage)
    self.assertEqual(soundd.current_sound_frame, 7)


if __name__ == "__main__":
  unittest.main()
