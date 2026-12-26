#!/usr/bin/env python3
"""Publish moonpilotState: lead trajectories and the ego pose. One publisher owns the service."""

import time

from openpilot.cereal import messaging
from openpilot.common.gps import get_gps_location_service
from openpilot.common.params import Params
from openpilot.common.realtime import config_realtime_process
from openpilot.selfdrive.modeld.constants import ModelConstants

from moonpilot.lead import LeadSlot
from moonpilot.pose import PoseTracker, PriorChannel, fill_ego_pose, odometry_sample, push_odometry_sample
RADAR_LEAD_SLOT_COUNT = len(ModelConstants.LEAD_T_OFFSETS) - 1


def main() -> None:
  # The small cores at the estimators' priority, like lagd. Unpinned, the scheduler can place it on a big core beside
  # the control and model processes: it does not count their realtime load, so those cores look idle to it.
  config_realtime_process([0, 1, 2, 3], 5)

  gps_service = get_gps_location_service(Params())
  sm = messaging.SubMaster(
    ['modelV2', 'radarState', 'carState', 'cameraOdometry', gps_service],
    poll='modelV2',
  )
  pm = messaging.PubMaster(['moonpilotState'])
  # The wheel-speed prior, fed with its own message times and read at the odometry's pose time.
  prior = PriorChannel()
  pose = PoseTracker()
  lead_slots = tuple(LeadSlot(i) for i in range(len(ModelConstants.LEAD_T_OFFSETS)))

  while True:
    sm.update()

    # Keep each new carState sample for interpolation at the odometry pose time.
    if sm.updated['carState']:
      prior.push(sm.logMonoTime['carState'] * 1e-9, float(sm['carState'].vEgo))

    if sm.updated[gps_service]:
      g = sm[gps_service]
      pose.push_gps(
        float(g.latitude), float(g.longitude), horizontal_accuracy=float(g.horizontalAccuracy),
        has_fix=bool(g.hasFix), bearing_deg=float(g.bearingDeg), speed=float(g.speed),
      )
    if sm.updated['cameraOdometry']:
      sample = odometry_sample(sm['cameraOdometry'], prior, valid=sm.valid['cameraOdometry'])
      if sample is not None:
        push_odometry_sample(pose, sample)

    if not sm.updated['modelV2']:
      continue

    model = sm['modelV2']
    radar = sm['radarState'] if sm.valid['radarState'] else None
    ego_path_x = model.position.x
    ego_path_y = model.position.y

    msg = messaging.new_message('moonpilotState')
    # The two services the leads need, named explicitly: cameraOdometry and carState are this
    # process's own business and must not be able to take the leads down with them.
    msg.valid = sm.all_checks(['modelV2', 'radarState'])

    leads = msg.moonpilotState.init('leads', len(lead_slots))
    for i, slot in enumerate(leads):
      model_lead = model.leadsV3[i] if i < len(model.leadsV3) else None
      fused_lead = (radar.leadOne, radar.leadTwo)[i] if radar is not None and i < RADAR_LEAD_SLOT_COUNT else None
      for field, value in lead_slots[i].normalize(model_lead, fused_lead, ego_path_x, ego_path_y).items():
        setattr(slot, field, value)

    fill_ego_pose(msg, pose, time.monotonic())
    pm.send('moonpilotState', msg)


if __name__ == "__main__":
  main()
