import unittest
from types import SimpleNamespace
from typing import Any, cast

import numpy as np

from openpilot.common.realtime import DT_MDL
from openpilot.selfdrive.controls.lib.longitudinal_mpc_lib.long_mpc import T_IDXS, LongitudinalMpc
from moonpilot.long_mpc import MOONPILOT_MPC_HOLD_T, MoonpilotSolve

ACADOS_QP_FAILURE = 4


def _radar(d_rel, v_lead, present=True):
  lead = SimpleNamespace(present=present, dRel=d_rel, vLead=v_lead, aLeadK=0.0, aLeadTau=1.5, modelProb=1.0)
  return SimpleNamespace(leadOne=lead, leadTwo=lead)


def _step(mpc, v, a, radar):
  mpc.set_weights()
  mpc.set_cur_state(v, a)
  mpc.update(None, radar)


class _FailNext:
  """The compiled solver, with its next `fail` solve() calls reported as QP failures after they ran."""

  def __init__(self, real):
    self.real, self.fail = real, 0

  def solve(self):
    status = self.real.solve()
    if self.fail > 0:
      self.fail -= 1
      return ACADOS_QP_FAILURE
    return status

  def __getattr__(self, name):
    return getattr(self.real, name)


def _fly_stop(test, fail_at, fails, check):
  """15 m/s onto a stopped lead 40 m out, the state advanced along a clean MPC's plan; a twin is fed the same state and
  fails `fails` solve() calls from frame `fail_at`. `check(frame, clean, faulted)` runs from that frame on."""
  clean, faulted = LongitudinalMpc(), LongitudinalMpc()
  solver = _FailNext(faulted.solver)
  cast(Any, faulted).solver = solver
  v, a, gap = 15.0, 0.0, 40.0
  for frame in range(fail_at + 20):
    if frame == fail_at:
      solver.fail = fails
    for mpc in (clean, faulted):
      _step(mpc, v, a, _radar(gap, 0.0))
    if frame >= fail_at:
      test.assertLess(clean.a_solution[1], -1.0)  # still a real stop while it fails
      check(frame, clean, faulted)
    a_next = float(np.interp(DT_MDL, T_IDXS, clean.a_solution))
    v_next = v + DT_MDL * (a + a_next) / 2
    gap -= DT_MDL * (v + v_next) / 2
    v, a = v_next, a_next


class TestLongMpcSolve(unittest.TestCase):
  def test_one_failed_solve_keeps_the_braking_plan(self):
    """Upstream's reset zeroed the plan and a_prev on any failure: the lead candidate read 0 m/s^2 that frame and
    A_CHANGE_COST held the next plans near zero. One failed solve mid-stop must leave the plan where it was."""
    def check(frame, clean, faulted):
      np.testing.assert_allclose(faulted.a_solution, clean.a_solution, atol=0.05, err_msg=f"frame {frame}")
    _fly_stop(self, 30, 1, check)

  def test_a_failure_the_retry_cannot_clear_holds_the_last_plan_then_resets(self):
    """Every solve failing: the plan the car was following keeps braking through `MOONPILOT_MPC_HOLD_T`, and past it the
    MPC is upstream's reset, a zero plan, rather than a stale plan held indefinitely."""
    hold = round(MOONPILOT_MPC_HOLD_T / DT_MDL)

    def check(frame, clean, faulted):
      if frame - 30 < hold:
        self.assertLess(faulted.a_solution[1], -1.0, f"frame {frame}")
        if frame == 30:
          np.testing.assert_allclose(faulted.a_solution, clean.a_solution, atol=0.05)
      else:
        self.assertFalse(np.any(faulted.a_solution), f"frame {frame}")
    _fly_stop(self, 30, 10**6, check)

  def test_a_lead_that_appears_is_braked_for_in_its_first_frame(self):
    """SQP_RTI takes one step per frame from the last plan, which with no lead was accelerating: the frame a stopped
    lead appeared 60 m ahead at 20 m/s, its plan still rose to +1.2 m/s^2 over the first second where the converged
    plan brakes at -0.8 to -1.3. The frame a lead appears, the plan is the converged one."""
    mpc = LongitudinalMpc()
    for _ in range(40):
      _step(mpc, 20.0, 0.0, _radar(200.0, 0.0, present=False))
    _step(mpc, 20.0, 0.0, _radar(60.0, 0.0))
    first = mpc.a_solution.copy()
    for _ in range(60):
      mpc.run()
    self.assertLess(mpc.a_solution[1], -0.5)  # the converged plan brakes for it
    np.testing.assert_allclose(first, mpc.a_solution, atol=0.05)


class _ScriptedSolver:
  """acados' solver surface as a script of solve() statuses. A successful solve k writes the plan x_i = [i, 10 + k, k] (so
  every step differs from the last and the iteration never settles early); a failed one leaves NaN, as a failed QP leaves
  an unusable iterate."""

  def __init__(self, statuses, n=2):
    self.statuses, self.solves, self.resets = list(statuses), 0, 0
    self.x = [np.zeros(3) for _ in range(n + 1)]
    self.u = [np.zeros(1) for _ in range(n)]

  def solve(self):
    self.solves += 1
    status = self.statuses.pop(0) if self.statuses else ACADOS_QP_FAILURE
    for i in range(len(self.x)):
      self.x[i] = np.array([i, 10.0 + self.solves, self.solves]) if status == 0 else np.full(3, np.nan)
    for i in range(len(self.u)):
      self.u[i] = np.array([float(self.solves)]) if status == 0 else np.full(1, np.nan)
    return status

  def get(self, i, field):
    return (self.x if field == 'x' else self.u)[i].copy()

  def set(self, i, field, value):
    (self.x if field == 'x' else self.u)[i] = np.array(value, dtype=float)

  def get_stats(self, name):
    return [0.001]

  def reset(self):
    self.resets += 1


class TestRefinementFailure(unittest.TestCase):
  def _solve(self, statuses):
    solver = _ScriptedSolver(statuses)
    held_x, held_u = np.full((3, 3), 7.0), np.full((2, 1), 7.0)  # the previous frame's plan: not what the step reached
    mpc = MoonpilotSolve(np.array([0.0, 0.05, 0.1]), 0.05)
    status, _ = mpc(solver, np.zeros(3), held_x, held_u)
    return mpc, solver, status

  def test_a_failed_refinement_keeps_the_last_good_step(self):
    """RTI step 1 succeeded, step 2 failed, and the retry would fail too: the frame was a failure that held the previous
    plan (+1.72 m/s^2 against the first step's -1.28 in the probe). It is a success on step 1's plan, with no reset."""
    mpc, solver, status = self._solve([0, ACADOS_QP_FAILURE])
    self.assertEqual(status, 0)
    self.assertEqual((solver.solves, solver.resets, mpc.held), (2, 0, 0))  # no cold retry, no hold
    for i, x in enumerate(solver.x):
      np.testing.assert_array_equal(x, [i, 11.0, 1.0])
    for u in solver.u:
      np.testing.assert_array_equal(u, [1.0])

  def test_the_last_good_step_is_the_one_before_the_failure(self):
    mpc, solver, status = self._solve([0, 0, ACADOS_QP_FAILURE])
    self.assertEqual((status, solver.resets, mpc.held), (0, 0, 0))
    np.testing.assert_array_equal(solver.x[0], [0, 12.0, 2.0])

  def test_a_first_step_failure_is_still_retried_cold(self):
    _, solver, status = self._solve([ACADOS_QP_FAILURE, 0, ACADOS_QP_FAILURE])
    self.assertEqual((status, solver.resets), (0, 1))
    np.testing.assert_array_equal(solver.x[0], [0, 12.0, 2.0])  # the cold retry's own first step


if __name__ == "__main__":
  unittest.main()
