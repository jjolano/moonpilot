"""What the runtime does with a committed selection, and the two conventions it must not confuse.

The runtime is the last place a wrong model can reach the car, so these tests are mostly about its
refusals: a bundled entry, a build that is not there, a build made for another protocol, a member
whose bytes have changed. Each returns `None` -- "run upstream's model" -- and writes the reason to
`MoonpilotModelsActive*`, the only thing a panel can show for a load that failed after the boot
commit had already approved it.

The decode conventions get their own group because the two are indistinguishable from a model's
shape: `curvature-100` is a curvature times a hundred, `lateral-accel` is a lateral acceleration,
and applying the wrong one is a wrong steering request, silently. The same numbers through both are
therefore asserted to *differ* in the way the conventions differ.

The artifact round trip checks the fork's compiler output against the runtime's reader.
"""

import os
import re
import subprocess
import sys
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

from moonpilot import modelprotocols, models
from moonpilot.tests.fakes import FakeParams
from moonpilot.tests.model_store import TempStoreMixin, write_build, write_package
ROOT = Path(__file__).resolve().parents[2]
RECIPE = "a" * 64


class PrevAction:
  """The fields `get_action` reads off `log.ModelDataV2.Action`, without building a message."""

  def __init__(self, curvature: float = 0.0, accel: float = 0.0):
    self.desiredCurvature = curvature
    self.desiredAcceleration = accel


def flat_plan() -> np.ndarray:
  """A straight, steady plan trajectory: 33 samples of the 15-wide plan, which is enough for
  `get_accel_from_plan`/`get_curvature_from_plan` to produce a number."""
  from openpilot.selfdrive.modeld.constants import ModelConstants, Plan

  plan = np.zeros((ModelConstants.IDX_N, ModelConstants.PLAN_WIDTH), dtype=np.float32)
  plan[:, Plan.VELOCITY][:, 0] = 20.0
  plan[:, Plan.T_FROM_CURRENT_EULER][:, 2] = [t * 0.01 for t in range(ModelConstants.IDX_N)]
  return plan[np.newaxis]


def driver_runtime(contract: str, *, lat: float = 0.0, long: float = 0.3):
  from moonpilot import modelruntime

  entry = {
    "kind": "custom",
    "id": RECIPE,
    "protocol": modelprotocols.SUPERCOMBO.id,
    "build": "/nonexistent",
    "members": {},
    "configuration": {"LAT_SMOOTH_SECONDS": lat, "LONG_SMOOTH_SECONDS": long},
  }
  return modelruntime.DriverRuntime(entry, {"action_contract": contract}, None)


class TestActionConventions(unittest.TestCase):
  OUTPUT = {"action": np.array([[42.0, -1.5]])}
  V_EGO = 20.0

  def test_the_old_convention_divides_by_a_hundred(self):
    # No smoothing (both constants 0), so the head's numbers reach the message unchanged.
    action = driver_runtime("curvature-100", lat=0.0, long=0.0)._action_from_curvature_100(self.OUTPUT, PrevAction(), self.V_EGO)
    # 42 / 100, not 42 / v² = 0.105: that head is a curvature, not an acceleration.
    self.assertAlmostEqual(action.desiredCurvature, 0.42, places=6)
    self.assertAlmostEqual(action.desiredAcceleration, -1.5, places=6)
    self.assertFalse(action.shouldStop)

  def test_the_two_conventions_disagree_on_the_same_numbers(self):
    from openpilot.selfdrive.modeld.modeld import get_action_from_model

    current = get_action_from_model({"action": self.OUTPUT["action"], "plan": flat_plan()}, PrevAction(), 0.15, 0.15, self.V_EGO)
    old = driver_runtime("curvature-100", lat=0.0, long=0.0)._action_from_curvature_100(self.OUTPUT, PrevAction(), self.V_EGO)
    self.assertAlmostEqual(current.desiredCurvature, 42.0 / (20.0**2), places=6)
    self.assertNotAlmostEqual(current.desiredCurvature, old.desiredCurvature, places=3)

  def test_plan_decode_uses_the_builds_smoothing(self):
    from openpilot.selfdrive.controls.lib.drive_helpers import get_curvature_from_plan, smooth_value
    from openpilot.selfdrive.modeld.constants import ModelConstants, Plan

    plan = flat_plan()
    prev = PrevAction(curvature=0.01)
    raw = get_curvature_from_plan(plan[0][:, Plan.T_FROM_CURRENT_EULER][:, 2], plan[0][:, Plan.ORIENTATION_RATE][:, 2],
                                  ModelConstants.T_IDXS, 5.0, 0.1)
    self.assertNotAlmostEqual(raw, 0.01, places=3)
    action = driver_runtime("plan", lat=0.1).get_action({"plan": plan}, prev, 0.1, 0.1, 5.0)
    self.assertAlmostEqual(action.desiredCurvature, float(smooth_value(raw, 0.01, 0.1)), places=7)
    # with no smoothing the raw decode reaches the message: upstream's constant (0.0) is not applied
    self.assertAlmostEqual(driver_runtime("plan", lat=0.0).get_action({"plan": plan}, prev, 0.1, 0.1, 5.0).desiredCurvature, raw, places=7)

  def test_with_upstreams_constants_the_decode_is_upstreams(self):
    from openpilot.selfdrive.modeld.modeld import LAT_SMOOTH_SECONDS, LONG_SMOOTH_SECONDS, get_action_from_model

    for output in ({"plan": flat_plan()}, {"plan": flat_plan(), "action": np.array([[0.7, -0.4]])}):
      for v_ego in (0.1, 5.0):
        prev = PrevAction(curvature=0.01, accel=0.2)
        ours = driver_runtime("lateral-accel", lat=LAT_SMOOTH_SECONDS, long=LONG_SMOOTH_SECONDS).get_action(output, prev, 0.15, 0.2, v_ego)
        upstream = get_action_from_model(output, prev, 0.15, 0.2, v_ego)
        self.assertEqual((ours.desiredCurvature, ours.desiredAcceleration, ours.shouldStop),
                         (upstream.desiredCurvature, upstream.desiredAcceleration, upstream.shouldStop))

  def test_an_old_split_head_wider_than_two_columns_decodes(self):
    # fixture 03a42d6f..: action slice [0, 4]
    action = driver_runtime("curvature-100", lat=0.0, long=0.0)._action_from_curvature_100(
      {"action": np.array([[42.0, -1.5, 9.0, 9.0]])}, PrevAction(), self.V_EGO)
    self.assertAlmostEqual(action.desiredCurvature, 0.42, places=6)
    self.assertAlmostEqual(action.desiredAcceleration, -1.5, places=6)

  def test_the_builds_smoothing_constants_are_applied(self):
    # 0.3 s of longitudinal smoothing means the first frame carries a fraction of the ask, which is
    # the whole reason the constants come from the build rather than from a fork default.
    smoothed = driver_runtime("curvature-100", long=0.3)._action_from_curvature_100(self.OUTPUT, PrevAction(), self.V_EGO)
    self.assertLess(smoothed.desiredAcceleration, 0.0)
    self.assertGreater(smoothed.desiredAcceleration, -1.5)
    unsmoothed = driver_runtime("curvature-100", long=0.0)._action_from_curvature_100(self.OUTPUT, PrevAction(), self.V_EGO)
    self.assertAlmostEqual(unsmoothed.desiredAcceleration, -1.5, places=6)

  def test_should_stop_needs_to_be_slow_and_asking_to_stop(self):
    slow = driver_runtime("curvature-100")._action_from_curvature_100({"action": np.array([[0.0, -0.5]])}, PrevAction(), 0.1)
    self.assertTrue(slow.shouldStop)
    moving = driver_runtime("curvature-100")._action_from_curvature_100({"action": np.array([[0.0, -0.5]])}, PrevAction(), 5.0)
    self.assertFalse(moving.shouldStop)

  def test_below_the_control_speed_the_previous_curvature_is_held(self):
    action = driver_runtime("curvature-100")._action_from_curvature_100({"action": np.array([[42.0, 0.0]])}, PrevAction(curvature=0.123), 0.1)
    self.assertAlmostEqual(action.desiredCurvature, 0.123, places=6)


class TestEntries(TempStoreMixin, unittest.TestCase):
  """`runtime_from_entry` is the seam's whole decision: `None` means upstream's model runs."""

  def setUp(self):
    super().setUp()
    from moonpilot import modelruntime

    self.runtime = modelruntime
  def entry(self, *, selection: str = RECIPE, **overrides) -> dict:
    """A committed entry, with the build directory its own selection would have produced."""
    entry = {
      "kind": "custom",
      "id": selection,
      "protocol": modelprotocols.SUPERCOMBO.id,
      "build": models.build_dir(selection, modelprotocols.SUPERCOMBO.id, models.CAMERA_RESOLUTIONS),
      "members": {},
      "configuration": {},
    }
    entry.update(overrides)
    return entry


  def test_a_bundled_entry_runs_upstream(self):
    params = FakeParams()
    self.assertIsNone(self.runtime.runtime_from_entry(modelprotocols.DRIVING, {"kind": "bundled", "id": ""}, params))
    self.assertTrue(models.ACTIVE_DRIVING_KEY not in params.values)

  def test_a_malformed_entry_is_not_a_verdict_on_the_car(self):
    for entry in (None, {}, {"kind": "custom"}, {"kind": "custom", "id": RECIPE, "protocol": "nope", "build": ""}):
      with self.subTest(entry=entry):
        self.assertIsNone(self.runtime.runtime_from_entry(modelprotocols.DRIVING, entry, FakeParams()))

  def test_a_missing_build_falls_back_with_the_reason(self):
    params = FakeParams()
    self.assertIsNone(self.runtime.runtime_from_entry(modelprotocols.DRIVING, self.entry(), params))
    self.assertTrue(str(params.values[models.ACTIVE_DRIVING_KEY]).startswith("stock: "))

  def test_a_record_without_a_contract_decodes_from_the_plan(self):
    # A build written before the field existed falls back to upstream's own decode -- never to the
    # old split family's `/100`, which would be a wrong steering request on a model nobody checked.
    self.selection = write_package("supercombo")
    write_build(self.selection, modelprotocols.SUPERCOMBO.id, action_contract=None)
    runtime = self.runtime.runtime_from_entry(modelprotocols.DRIVING, self.entry(selection=self.selection), FakeParams())
    assert isinstance(runtime, self.runtime.DriverRuntime)
    self.assertEqual(runtime.action_contract, "plan")

  def test_a_build_of_another_protocol_is_refused(self):
    self.selection = write_package("supercombo")
    write_build(self.selection, modelprotocols.SUPERCOMBO.id, record_protocol=modelprotocols.SPLIT_VISION_OFF_ON.id,
                action_contract="lateral-accel")
    params = FakeParams()
    self.assertIsNone(self.runtime.runtime_from_entry(modelprotocols.DRIVING, self.entry(selection=self.selection), params))
    self.assertTrue("another protocol" in str(params.values[models.ACTIVE_DRIVING_KEY]))

  def test_the_wrong_kind_never_constructs_a_runtime(self):
    # The boot commit already refuses this; the runtime refuses it again because the commit ran in
    # another process, and a driving runtime handed to `dmonitoringmodeld` would load a driving
    # build into the monitoring path.
    write_build(RECIPE, modelprotocols.SUPERCOMBO.id, action_contract="lateral-accel")
    params = FakeParams()
    self.assertIsNone(self.runtime.runtime_from_entry(modelprotocols.MONITORING, self.entry(), params))

  def test_a_verified_build_yields_the_runtime_for_its_kind(self):
    self.selection = write_package("supercombo")
    write_build(self.selection, modelprotocols.SUPERCOMBO.id, action_contract="lateral-accel")
    runtime = self.runtime.runtime_from_entry(modelprotocols.DRIVING, self.entry(selection=self.selection), FakeParams())
    assert isinstance(runtime, self.runtime.DriverRuntime)
    self.assertEqual(runtime.protocol, modelprotocols.SUPERCOMBO.id)
    self.assertEqual(runtime.smoothness, (0.0, 0.3))
    # The contract comes from the record, because that is what the model's `action` head means.
    self.assertEqual(runtime.action_contract, "lateral-accel")


class TestLoadFailure(TempStoreMixin, unittest.TestCase):
  """The path the boot commit cannot cover: the build is there, it is just not loadable.

  This is the on-device corruption case -- a truncated or overwritten artifact -- and what has to
  happen is the bundled model, not a crash loop and not a half-loaded one. `create_model` is where
  the two meet: it returns `None` and the reason is left on the Active param for the panel.
  """

  def setUp(self):
    super().setUp()
    from moonpilot import modelruntime

    self.runtime = modelruntime
    self.params = FakeParams()
    self.build = os.path.join(self.tmp.name, "build")
    os.makedirs(self.build, exist_ok=True)
    with open(os.path.join(self.build, models.MODEL_FILE), "wb") as handle:
      handle.write(b"not an artifact at all")
    self.entry = {"kind": "custom", "id": RECIPE, "protocol": modelprotocols.SUPERCOMBO.id, "build": self.build,
                  "members": {}, "configuration": {"LAT_SMOOTH_SECONDS": 0.0, "LONG_SMOOTH_SECONDS": 0.3}}
  def test_a_corrupt_build_falls_back_to_the_bundled_model(self):
    runtime = self.runtime.DriverRuntime(self.entry, {"action_contract": "lateral-accel"}, self.params)
    self.assertIsNone(runtime.create_model(1928, 1208))
    self.assertTrue(str(self.params.values[models.ACTIVE_DRIVING_KEY]).startswith("stock: "))

  def test_the_monitoring_half_fails_the_same_way(self):
    runtime = self.runtime.MonitoringRuntime({**self.entry, "protocol": modelprotocols.DMONITORING.id}, self.params)
    self.assertIsNone(runtime.create_model(1928, 1208))
    self.assertTrue(str(self.params.values[models.ACTIVE_MONITORING_KEY]).startswith("stock: "))



class TestMonitoringParse(unittest.TestCase):
  """The DM heads the tree reads, and the ones a legacy model does not have."""

  class Model:
    def __init__(self, heads):
      self.output_slices = {name: slice(0, 1) for name in heads}

  SHARED = (
    "face_descs_lhd",
    "face_descs_rhd",
    "face_prob_lhd",
    "face_prob_rhd",
    "left_eye_prob_lhd",
    "right_eye_prob_lhd",
    "left_blink_prob_lhd",
    "right_blink_prob_lhd",
    "sunglasses_prob_lhd",
    "using_phone_prob_lhd",
    "wheel_on_right",
  )

  def sliced(self, heads) -> dict:
    return {name: np.full((1, 1), 2.0, dtype=np.float32) for name in heads if "face_descs" not in name} | {
      name: np.full((1, 12), 0.5, dtype=np.float32) for name in heads if "face_descs" in name
    }

  def test_the_sleep_head_is_optional_and_the_rest_are_identical(self):
    from moonpilot import modelruntime

    runtime = modelruntime.MonitoringRuntime(
      {"kind": "custom", "id": RECIPE, "protocol": modelprotocols.DMONITORING.id, "build": "/nonexistent", "members": {}, "configuration": {}}, None
    )
    with_sleep = tuple(self.SHARED) + ("sleep_prob_lhd", "sleep_prob_rhd")
    old = runtime.parse(self.sliced(with_sleep), self.Model(with_sleep))
    without_sleep = tuple(self.SHARED)
    new = runtime.parse(self.sliced(without_sleep), self.Model(without_sleep))

    for head, value in old.items():
      if head.startswith("sleep_prob"):
        continue
      self.assertTrue(np.array_equal(new[head], value), head)
    # `fill_driver_data` reads this key unconditionally, so a model without the head supplies a
    # zero rather than raising -- the same value the capnp default would have been.
    self.assertEqual(new["sleep_prob_lhd"].tolist(), [[0.0]])
    self.assertEqual(new["sleep_prob_rhd"].tolist(), [[0.0]])
    self.assertTrue(np.allclose(old["sleep_prob_lhd"], 1.0 / (1.0 + np.exp(-2.0))))

  def test_a_sigmoid_head_is_not_pass_through(self):
    from moonpilot import modelruntime

    runtime = modelruntime.MonitoringRuntime(
      {"kind": "custom", "id": RECIPE, "protocol": modelprotocols.DMONITORING.id, "build": "/nonexistent", "members": {}, "configuration": {}}, None
    )
    heads = ("wheel_on_right",)
    parsed = runtime.parse(self.sliced(heads), self.Model(heads))
    self.assertTrue(np.allclose(parsed["wheel_on_right"], 1.0 / (1.0 + np.exp(-2.0))))


class TestBuildAgreement(unittest.TestCase):
  """The compiler's record and the runtime's reader must agree."""

  def test_the_queues_are_rebuilt_from_the_record(self):
    # The compiled JIT is called with these buffers: a shape the runtime re-derives differently from
    # the compiler is a reshape error on the road, so the record is the only source and this pins
    # that the runtime reads it rather than recomputing it.
    from moonpilot import modelruntime

    metadata = {
      "queue_shapes": [["img_q", [8, 6, 128, 256], "uint8"], ["big_img_q", [8, 6, 128, 256], "uint8"]],
      "npy_shapes": [["tfm", [3, 3]], ["big_tfm", [3, 3]], ["prev_feat", [1, 512]]],
      "packed_npy_size": (9 + 9 + 512) * 4,
      "input_keys": ["img_q", "big_img_q", "packed_npy_inputs"],
    }
    queues, npy, frame_views = modelruntime.make_queues(metadata, "NPY", 4096)
    # The packed buffer is the one queue the record does not carry a shape for: its size is the
    # recorded float region plus the camera's own frame copy size.
    self.assertEqual(sorted(queues), ["big_img_q", "img_q", "packed_npy_inputs"])
    self.assertEqual(queues["packed_npy_inputs"].shape, (metadata["packed_npy_size"] + 2 * 4096,))
    self.assertEqual(list(npy), ["tfm", "big_tfm", "prev_feat"])
    self.assertEqual(npy["prev_feat"].shape, (1, 512))
    self.assertEqual(frame_views["img"].shape, (4096,))
    self.assertIs(frame_views["img"].base, frame_views["big_img"].base)


class TestSplitBuild(TempStoreMixin, unittest.TestCase):
  """The split compile, with stand-in ONNX runners and warp: what is under test is the fork's own
  queues, wrapper and `compile_jit` plumbing, which no other test reaches."""

  FRAME_COPY = 96
  VISION = {"img": [1, 12, 4, 4], "big_img": [1, 12, 4, 4]}
  POLICY = {"desire_pulse": [1, 3, 2], "features_buffer": [1, 3, 4], "traffic_convention": [1, 2], "action_t": [1, 2]}

  def compile(self, real_jit: bool):
    from types import SimpleNamespace

    from tinygrad.dtype import dtypes
    from tinygrad.tensor import Tensor

    from moonpilot import modelbuild

    class FakeRunner:
      def __init__(self, path):
        self.is_vision = path == "vision"
        self.graph_inputs = {} if self.is_vision else {name: SimpleNamespace(dtype=dtypes.float32) for name in TestSplitBuild.POLICY}

      def __call__(self, inputs):
        # every queue has to reach an output, or the JIT prunes its update
        if self.is_vision:  # the newest warped pixels stand in for the hidden state
          return {"out": (inputs["img"].flatten()[:4].cast(dtypes.float32) + inputs["big_img"].flatten()[:4].cast(dtypes.float32)).reshape(1, 4)}
        return {"out": inputs["features_buffer"][:, -1, :].cat(inputs["desire_pulse"].flatten(1)[:, -1:], dim=1)}  # newest feature, newest desire

    def fake_warp(tfm, big_tfm, frame, big_frame):
      return Tensor.cat(frame[:96].reshape(1, 6, 4, 4), big_frame[:96].reshape(1, 6, 4, 4))

    proto = modelprotocols.SPLIT_VISION_POLICY
    interfaces = {
      "vision": {"input_shapes": self.VISION, "slices": {"hidden_state": [0, 4]}},
      "on_policy": {"input_shapes": self.POLICY, "slices": {"plan": [0, 4]}},
    }
    payload: dict = {"run": {}}
    recorded: dict = {}
    real_compile_jit = modelbuild.compile_jit

    def record(jit, keys, make_queues):
      recorded.update(jit=jit, keys=keys, make_queues=make_queues)
      return real_compile_jit(jit, keys, make_queues) if real_jit else jit

    with (
      mock.patch("tinygrad.nn.onnx.OnnxRunner", FakeRunner),
      mock.patch.object(modelbuild, "make_warp", lambda *args: fake_warp),
      mock.patch.object(modelbuild, "get_nv12_info", lambda w, h: (1, 1, 1, 1)),
      mock.patch.object(models, "nv12_copy_size", lambda *args: self.FRAME_COPY),
      mock.patch.object(modelbuild, "compile_jit", record),
    ):
      modelbuild._compile_split(proto, {"vision": "vision", "on_policy": "policy"}, interfaces, {"frame_skip": 2}, [(8, 8)], payload)
    return payload, recorded

  def test_the_queue_factory_returns_queues_and_views(self):
    from tinygrad.device import Device

    payload, recorded = self.compile(real_jit=False)
    queues, npy, frame_views = recorded["make_queues"](Device.DEFAULT)
    self.assertEqual(sorted(queues), sorted(recorded["keys"]))
    self.assertEqual(sum(view.size for view in npy.values()), payload["metadata"]["packed_npy_size"] // 4)
    self.assertEqual(frame_views["img"].shape, (self.FRAME_COPY,))
    self.assertEqual(queues["packed_npy_inputs"].shape, (payload["metadata"]["packed_npy_size"] + 2 * self.FRAME_COPY,))

  def test_the_wrapper_takes_named_queues_and_samples_up_to_the_current_feature(self):
    from tinygrad.device import Device

    _, recorded = self.compile(real_jit=False)
    queues, _npy, frame_views = recorded["make_queues"](Device.DEFAULT)
    # `fn` is the TinyJit; its wrapped function is the run_policy under test, called by keyword
    # exactly as `compile_jit` and the runtime call the jit.
    run_policy = recorded["jit"].fxn
    rng = np.random.default_rng(0)
    for _ in range(8):
      for view in frame_views.values():
        view[:] = rng.integers(1, 256, size=view.shape, dtype=np.uint8)
      vision_out, policy_out = (out.numpy() for out in run_policy(**{key: queues[key] for key in recorded["keys"]}))
      self.assertTrue(np.array_equal(policy_out[:, :4], vision_out))  # the policy's newest feature is this frame's

  def test_a_split_compile_reaches_the_jit_run(self):
    payload, recorded = self.compile(real_jit=True)
    self.assertEqual(list(payload["run"]), ["8x8"])
    self.assertEqual(recorded["keys"], ["img_q", "big_img_q", "feat_q_0", "desire_q_0", "packed_npy_inputs"])

  def test_the_saved_build_runs_in_the_runtimes_model(self):
    from types import SimpleNamespace

    from tinygrad.device import Device

    from moonpilot import modelbuild, modelruntime

    payload, recorded = self.compile(real_jit=True)
    build = os.path.join(self.tmp.name, "build")
    os.makedirs(build)
    modelbuild.save_artifact(os.path.join(build, models.MODEL_FILE), **payload, input_devices={"model": Device.DEFAULT})
    with (
      mock.patch.object(modelruntime, "get_nv12_info", lambda w, h: (1, 1, 1, 1)),
      mock.patch.object(models, "nv12_copy_size", lambda *args: self.FRAME_COPY),
      mock.patch.object(modelruntime, "Parser", lambda: SimpleNamespace(parse_outputs=dict)),
    ):
      model = modelruntime.DriverModel({"build": build}, 8, 8)
    model.prev_desire = np.zeros(2, dtype=np.float32)

    queues, _npy, frame_views = recorded["make_queues"](Device.DEFAULT)
    rng = np.random.default_rng(0)
    for _ in range(6):
      frames = {name: SimpleNamespace(data=rng.integers(0, 256, self.FRAME_COPY, dtype=np.uint8)) for name in ("img", "big_img")}
      out = model.run(frames, {name: np.eye(3, dtype=np.float32) for name in frames},
                      {"desire_pulse": np.zeros(2, dtype=np.float32), "traffic_convention": np.zeros(2), "action_t": np.zeros(2)})
      for name, buf in frames.items():
        frame_views[name][:] = buf.data
      vision_out, policy_out = (value.numpy() for value in recorded["jit"].fxn(**{key: queues[key] for key in recorded["keys"]}))
      np.testing.assert_array_equal(out["hidden_state"], vision_out)
      np.testing.assert_array_equal(out["plan"], policy_out[:, :4])

  def test_the_feature_queue_ends_on_the_newest_feature(self):
    from moonpilot import modelbuild

    queues = modelbuild._split_queue_shapes({"img": [1, 12, 128, 256]}, [{"features_buffer": [1, 25, 512], "desire_pulse": [1, 25, 8]}], 4)
    feat_q = {name: shape for name, shape, _dtype in queues}["feat_q_0"]
    self.assertEqual(feat_q, [97, 1, 512])
    # push-then-sample, as `run_policy` does: the sampled slots are 0, 4, ..., 96 of 97
    buf = np.zeros(97)
    for value in range(1, 200):
      buf = np.append(buf[1:], value)
      sampled = buf[::4]
      self.assertEqual(len(sampled), 25)
      self.assertEqual(sampled[-1], value)

  def test_the_tinygrad_flags_are_set_before_tinygrad_is_imported(self):
    code = """
import platform
platform.machine = lambda: 'aarch64'
import moonpilot.modelbuild
from tinygrad.helpers import IMAGE, FLOAT16, OPENPILOT_HACKS
print(IMAGE.value, FLOAT16.value, OPENPILOT_HACKS.value)
"""
    env = {k: v for k, v in os.environ.items() if k not in ("DEV", "IMAGE", "FLOAT16", "OPENPILOT_HACKS", "NOLOCALS", "JIT_BATCH_SIZE")}
    env["PYTHONPATH"] = os.pathsep.join([str(ROOT), *(str(ROOT / sub) for sub in ("opendbc_repo", "msgq_repo", "tinygrad_repo", "rednose_repo"))])
    out = subprocess.run([sys.executable, "-c", code], env=env, cwd=ROOT, capture_output=True, text=True, check=True, timeout=120)
    self.assertEqual(out.stdout.split()[-3:], ["1", "1", "1"])


class TestSeamFallback(unittest.TestCase):
  """Both seams drop the runtime when a build will not load, and that is the whole safety argument
  for a failed load: `create_model` returns `None`, so a runtime left in place would drive the
  *bundled* model through the custom runtime's own smoothing constants and action decode -- a
  `curvature-100` build divides a head the bundled model does not have, which is a wrong steering
  request rather than a missing one. `moonpilot/modelruntime.py` cannot enforce this: the collapse
  is in the seam, and `main` needs visionipc and a camera to run, so the assertion here is on the
  seam's own lines -- the same shape `test_offroad.py` uses for `hardwared`, whose seam is likewise
  unreachable from a unit test.
  """

  SEAMS = {
    "openpilot/selfdrive/modeld/modeld.py": [
      # the load, the collapse, and the two consumers that must see the collapse
      "lat_smooth, long_smooth = runtime.smoothness if runtime is not None else (LAT_SMOOTH_SECONDS, LONG_SMOOTH_SECONDS)",
      "action = (runtime.get_action(model_output, prev_action, lat_action_t, long_action_t, v_ego) if runtime is not None",
    ],
    "openpilot/selfdrive/modeld/dmonitoringmodeld.py": [
      "model_output = runtime.parse(model_output, model) if runtime is not None else parse_model_output(model_output)",
    ],
  }

  def test_a_failed_load_collapses_the_runtime_in_both_seams(self):
    for path, fragments in self.SEAMS.items():
      with self.subTest(seam=path):
        text = (ROOT / path).read_text()
        for fragment in fragments:
          assert fragment in text, f"{path} no longer collapses the runtime on a failed load"
        assert re.search(r"(?m)^[ ]+if model is None:[^\n]*\n[ ]+runtime = None", text), f"{path} does not clear runtime after failed load"


class TestLogImport(unittest.TestCase):
  def test_the_runtime_builds_capnp_actions_not_dicts(self):
    # `get_action`'s return value is assigned straight onto `modelV2.action`, so it has to be the
    # capnp struct the loop publishes; a dict would be a capnp type error at 20 Hz.
    action = driver_runtime("curvature-100", long=0.0)._action_from_curvature_100({"action": np.array([[0.0, 0.0]])}, PrevAction(), 1.0)
    self.assertLessEqual({"desiredCurvature", "desiredAcceleration", "shouldStop"}, set(action.to_dict()))
    self.assertEqual(action.to_dict()["shouldStop"], False)


if __name__ == "__main__":
  unittest.main()
