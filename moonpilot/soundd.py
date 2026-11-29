"""Sound policy delegated from openpilot's soundd seam."""

from openpilot.cereal import log


def moonpilot_alert_volume(alert: int, start_volume: float) -> float | None:
  """Keep system-warning volume at its cabin-derived opening level, not driver warnings."""
  if alert == log.SelfdriveState.AudibleAlert.warningImmediateUser:
    return None
  return start_volume
