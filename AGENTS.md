# moonpilot

Personal fork of [openpilot](https://github.com/commaai/openpilot). The name is lowercase everywhere, like `openpilot` and `comma`. `CLAUDE.md` is a symlink to this file.

## The rule

Fork code lives in `moonpilot/`. Upstream files carry **seams** only: the minimum lines that hook into `moonpilot/`, each marked with a literal `moonpilot` comment or identifier. The fork's whole surface on upstream is the table below — keep it that way and `git merge upstream/master` only ever conflicts on seam lines.

New fork behavior: write it under `moonpilot/`, hook it at the seam that already exists. A genuinely new seam means updating this table *and* `ALLOWED` in `moonpilot/tests/test_upstream_touches.py`, which fails on any other upstream edit.

## Seams

| Upstream file | Seam |
| --- | --- |
| `pyproject.toml` | `moonpilot` in the hatch wheel packages, so `import moonpilot` resolves; `moonpilot/vendor/openmodels/*` in the codespell `skip`, because that copy is third-party text with third-party spelling |
| `scripts/lint/lint.sh` | ruff / ty / `git ls-files` cover `moonpilot/` |
| `tools/test_runner.py` | `moonpilot` in the default test targets |
| `.gitmodules` | relative fork URLs for `panda` and `opendbc_repo` |
| `panda` (submodule) | `HEALTH_FLAG_CONTROLS_ALLOWED_LATERAL` in `board/health.h`, published in `board/main_comms.h` |
| `opendbc_repo` (submodule) | the fork's safety layer: `opendbc/safety/moonpilot/lateral_engage.h`, its state in `SafetyState` in `declarations.h`, `PCM_CRUISE_2` in `modes/toyota.h`, the 12 lateral reads in `lateral.h`; the engine-coast hold: `opendbc/car/moonpilot/engine_coast.py`, `ToyotaFlags.MOONPILOT_ENGINE_COAST` in `car/toyota/values.py`, and three `PERMIT_BRAKING` lines in `car/toyota/carcontroller.py` |
| `openpilot/common/params_keys.h` | `#include "moonpilot/params_keys.h"` — fork params, one row per key |
| `openpilot/system/hardware/hardwared.py` | `onroad_conditions["moonpilot_onroad"]` — offroad mode holds the device offroad while the ignition is on |
| `openpilot/system/manager/process_config.py` | `procs = moonpilot_procs(procs)` from `moonpilot/procs.py` — upstream's `lagd` row runs the fork's estimator (`moonpilot/lagd.py`) under the same name and predicate, and `MOONPILOT_PROCS` is appended |
| `openpilot/system/manager/manager.py` | `commit_boot_selection(params)` right after the default seeding — the one boot snapshot every model process reads; `moonpilot.boot`'s boot-health token and rollback report after the first `ensure_running` |
| `launch_chffrplus.sh` | `moonpilot/boot.sh recover` before anything else in `launch()`, and `moonpilot/boot.sh mark-swap` writing the swap record's boot token — the boot-success rollback, see **Boot rollback** |
| `openpilot/selfdrive/modeld/modeld.py` | `moonpilot_model_runtime()`, and the runtime's model, smoothing constants and action decode; the learned long-lag horizon (`applied_long_delay`, re-read in the loop); low-speed turn-desire hook after `DesireHelper.update()` |
| `openpilot/selfdrive/modeld/dmonitoringmodeld.py` | `moonpilot_dm_runtime()`, and the runtime's model and output parse |
| `openpilot/cereal/custom.capnp` | `MoonpilotState` (upstream's reserved struct; never change the `@0x…` id) |
| `openpilot/cereal/log.capnp` | `moonpilotState @107` event field; `PandaState.controlsAllowedLateral @38` and `controlsAllowedLongitudinal @39` — upstream's two slots reserved for forks, the first carrying this fork's lateral grant and the second named for the longitudinal half of the split, which this fork never populates; the fork's own `OnroadEvent.EventName` rows — `turnLeft @106`, `turnRight @107`, `pathOutside @108` and `lateralEngageOff @109`. Upstream claimed @105 for `startupCruiseCanceled`, so only the colliding fork row moved; the next fork event is @110 |
| `openpilot/cereal/services.py` | `moonpilotState` service row |
| `openpilot/common/version.h` | `COMMA_VERSION "<upstream>-moonpilot.<fork revision>"` |
| `openpilot/selfdrive/controls/plannerd.py` | `moonpilotState` subscription, kept out of `all_checks` (`ignore_alive`/`ignore_valid`) because `moonpilot_state()` gates every read on it and a dead `leadd` would otherwise mark every `longitudinalPlan` and `driverAssistance` invalid — `selfdrived`'s `commIssue` — until a reboot; and `vehicleParameters`, which upstream's planner stopped reading and the fork planner's in-curve term still does (`angleOffsetDeg`); `moonpilot_longitudinal_planner()` picks the longitudinal planner |
| `openpilot/selfdrive/controls/lib/longitudinal_planner.py` | lead danger factor from `moonpilot.lead` |
| `openpilot/selfdrive/controls/lib/longitudinal_mpc_lib/long_mpc.py` | `lead_danger_factor` kwarg on `LongitudinalMpc.update`; `run()` solves through `moonpilot/long_mpc.py`'s `MoonpilotSolve`, built in `__init__` — RTI steps until the plan settles, one cold-seeded retry, then a bounded hold of the last plan before upstream's reset |
| `openpilot/selfdrive/controls/controlsd.py` | `moonpilot_latcontrol()` picks the torque lateral controller, `moonpilot_longcontrol()` the acceleration controller, `moonpilot_curvature()` applies the plan-timed lead-in, smoothing lead and re-centering cap, `moonpilot_path_smooth()` the optional curvature request filter, `ActuatorGate()` both actuator permissions, `boot_configuration()` the committed model's smoothing constants, which both consumers of it time their command against; `pandaStates` in the subscription |
| `openpilot/selfdrive/car/card.py` | `moonpilot_engage_safety_param()` before `CarParams` is written — the lateral-engage safety param, and the engine-coast flag bit the Toyota carcontroller reads off the same CarParams object |
| `openpilot/selfdrive/pandad/pandad.cc` | `PandaState.controlsAllowedLateral` from the panda health flag |
| `openpilot/selfdrive/selfdrived/selfdrived.py` | `moonpilot_engage()`; `LateralEngage.update()` after every event source; the panda cross-check; `is_fork_build()` picks the startup banner; transient `deviceMotion.inputsOK` dropouts ride through `moonpilot_locationd_ok()` before `locationdTemporaryError`; the turn-desire banner, raised from `moonpilot/turn_desire.py`'s `turn_desire_alert` — the fed desire is never published, so the banner recomputes the same predicate modeld feeds the model, and requires `carControl.latActive` so it appears only while openpilot is the thing steering; the path-outside banner from `moonpilot/corridor.py`'s `path_outside_alert` |
| `openpilot/selfdrive/selfdrived/events.py` | `EventName.lateralEngageOff` — the half-engagement banner; the turn-desire banner; the path-outside banner |
| `openpilot/selfdrive/test/process_replay/process_replay.py` | `vehicleParameters` and `moonpilotState` in plannerd's `pubs` |
| `openpilot/selfdrive/ui/ui.py` | `ui_priority()` keeps rendering below radar and planning in the realtime priority order, without changing upstream's CPU affinity or raising an already lower UI priority |
| `openpilot/selfdrive/ui/ui_state.py` | `moonpilotState` subscription |
| `openpilot/selfdrive/ui/soundd.py` | `moonpilot_alert_volume()` holds warning volume at its cabin-derived opening level; the upstream critical-sound escalation remains |
| `openpilot/selfdrive/ui/onroad/augmented_road_view.py` | half-engaged border color from `moonpilot/ui/onroad.py`; the disengaged border color moves off blue; the offroad-mode hold gesture |
| `openpilot/selfdrive/ui/onroad/model_renderer.py` | shared lead path draw (tizi and mici) |
| `openpilot/selfdrive/ui/mici/onroad/augmented_road_view.py` | the offroad-mode hold gesture (mici) |
| `openpilot/selfdrive/ui/mici/onroad/model_renderer.py` | lead-path update/draw calls into the shared base; half-engaged lane-line color |
| `openpilot/selfdrive/ui/mici/onroad/alert_renderer.py` | turn-desire banner icon and height (mici) |
| `openpilot/selfdrive/ui/layouts/home.py` | brand string (tizi) |
| `openpilot/selfdrive/ui/mici/layouts/home.py` | brand label (mici) |
| `openpilot/selfdrive/ui/layouts/settings/settings.py` | `PanelType.MOONPILOT` + panel from `moonpilot/ui/settings.py` |
| `openpilot/selfdrive/ui/mici/layouts/settings/settings.py` | settings entry + panel from `moonpilot/ui/settings_mici.py` |

Pick by need — reuse a seam, never invent one:

- Setting or small persisted value → a row in `moonpilot/params_keys.h`, named `Moonpilot*`. Anything bigger goes to a root from `moonpilot/paths.py` — see **Storage** below.
- Long-running work → `MOONPILOT_PROCS` in `moonpilot/procs.py`. The name must be unique (`test_manager.test_duplicate_procs`).
- State other components observe → fill in `MoonpilotState`, then publish `moonpilotState`. Add a row to `openpilot/cereal/services.py` only once a publisher exists — that file then joins the table above and `ALLOWED`.
- Native binary → no seam yet: add a `SConscript([...])` line to `SConstruct`, with its row in the table above and in `ALLOWED`.
- UI → a panel under `moonpilot/ui/`, registered in **both** UI trees.

## Features

A feature is code under `moonpilot/` reached through an existing seam. Whether it also gets a user-facing toggle is a separate call:

- **Shape every seam to delegate, not replace.** `brand = moonpilot_brand() or "openpilot"  # moonpilot` leaves upstream's value in the line, so stock behavior still exists to fall back to. `brand = "moonpilot"` deletes it, and there is nothing left to toggle back to. Both are one line; only one keeps the option.
- **Add a toggle only for behavior you would actually flip.** Every toggle is a second code path you now have to keep working. A feature that is always on costs nothing to leave always on — most should be.
- **Fork identity takes no toggle either.** `brand()`, `version()` and `is_fork_build()` in `moonpilot/features.py` are always-on fork facts the seams read directly. `is_fork_build()` is the one of them that gates behavior: comma tests comma's branches, so upstream's "WARNING: This branch is not tested" startup banner would otherwise sit on the road at the top of every drive, and the seam swaps in upstream's normal startup alert instead.

UI scheduling takes no toggle: `ui_priority()` in `moonpilot/features.py` caps the display's realtime priority below `Priority.CTRL_LOW`. The UI moves itself onto CPU 5 after startup, where `radard` and `plannerd` also run; a slow frame must give way to lead processing rather than turn healthy radar inputs into a missing `radarState` and invalid planner outputs. Only the UI's priority changes, at process startup: the driving processes, their affinities and all communication checks stay upstream's. Under overload this trades display frames for control deadlines. `test_features.py` pins the priority ordering and that an upstream UI priority already below it is never raised.

When a feature does get one, it is a param plus a control, all inside `moonpilot/`:

1. A row in `moonpilot/params_keys.h` — `{"Moonpilot<Feature>", {PERSISTENT, BOOL, "1"}}`. The third element is the default; `"1"` means on.
2. A control in the moonpilot panel: tizi (`moonpilot/ui/settings.py`) uses `toggle_item(...)` with a callback doing `params.put_bool(key, state, block=True)`; mici (`moonpilot/ui/settings_mici.py`) uses `BigParamControl(text, key, description=...)`, which writes the param itself.

   The two panels refresh by different mechanisms, and it is the opposite of the obvious guess. tizi's `title`, `description` and `enabled` take callables that `list_view` re-resolves on every render, so a tizi row needs no refresh loop at all. mici's `set_value` and `set_checked` are pushed rather than resolved, so a mici row's state is refreshed by `_update_rows()` from the page's `_update_state()`, which `Widget.render()` runs every frame — no `show_event()` or offroad-transition callback needed — with the car gate re-resolved on the same pass, since `ui_state` re-parses `CarParams` on its own parameter thread.
3. A read in fork code, with `params.get(key, return_default=True)` — **not** `get_bool`.

That read is the trap: `get_bool` ignores the declared default and reports off for an unset param. The declaration only becomes true because `openpilot/system/manager/manager.py` seeds every unset param from its default at boot. On device both work; in a bare script or a test outside the manager, only `return_default=True` does.

Gate anything that changes driving behavior on `ui_state.is_offroad()` — the `enabled=` argument — and if it needs a restart to take effect, say so in the description the way the alpha-longitudinal toggle does.

Feature toggles go in the **moonpilot panel**, never as new sidebar entries: the tizi sidebar already reaches y 1070 of 1080 with 7 entries, so an 8th clips. The panel body scrolls and takes as many rows as you like — upstream's Developer panel carries 8 in the same widget.

### Storage

`/data/openpilot` is git state — the updater runs `git reset --hard` in the finalized overlay and the installer moves a fresh clone over the directory — so **nothing fork-owned is ever written inside the checkout**. `moonpilot/paths.py` holds the roots, and no upstream seam is involved in using them:

- **A scalar or small JSON value** → a `Moonpilot*` param row. Persistent, atomic, readable by every process. This is the answer for almost everything.
- **Anything bigger or unbounded** → `data_dir(feature)`: `/data/moonpilot/<feature>` on device, `~/.comma/moonpilot/<feature>` on PC, created on demand. Survives updates; a factory reset wipes it.
- **Must survive a factory reset** — a license, an identity, a calibration → `persist_root()`, `/persist/moonpilot`, on the partition a reset leaves alone. Keep it small; the dongle id and RSA key live there too.
- **Per-drive artifacts** → inside the route directory under `Paths.log_root()`, the only tree the drive deleter reclaims when space runs low.

Two traps: loose files in the params directory are unlinked by `Params::clearAll`, which deletes everything there that is not in the key list; and the drive deleter only frees space under `realdata`, so a store in `data_dir()` shares the partition with driver footage and needs its own bound — a size cap, a ring buffer, or retention.

### Dependencies

The device runs the system `python3` straight out of the read-only AGNOS image with `PYTHONPATH` pointed at the checkout: no venv, no `pip`, no `uv`, and nothing in the boot path that would ever read `uv.lock`. `tools/setup_dependencies.sh` — the script that curls uv and runs `uv sync --frozen` into `.venv` — is called only from `tools/op.sh`, so it is the dev-PC and CI flow and it never runs on a car. `uv.lock` therefore describes the PC environment, not the device's, and a module the device needs is not merely slow to arrive: it is absent, and importing it fails where the import is.

That makes the fork's dependency surface the **init path**: whatever is reachable at import time from the modules a seam pulls in — `moonpilot.procs` from the manager at boot, `moonpilot/ui/settings*.py` from the UI at start, `moonpilot.lead` from `longitudinal_planner` (plannerd) and the renderers, `moonpilot.engage` from `card` and `selfdrived`. Under those, import only the standard library, `numpy`, and `openpilot`'s own modules.

Anything else is a runtime import, in one of two shapes:

- **A `PythonProcess` under `MOONPILOT_PROCS`.** The manager imports the process table and nothing behind it, and its `launcher` imports the module inside the child, so a module that fails to import costs that process and no more. The shape for code that a given device may simply never be able to run.
- **An import at the point of use**, inside the function or the `main()` that needs it, with the failure turning the feature off instead of propagating. The shape for an optional capability inside code that must keep running.

The fork side of a seam still has to return upstream's value when the module is missing — see **delegate, not replace** above. Never an import on the init path, and never a row in upstream's `dependencies`: that list only goes down (`scripts/lint/check_dependencies.py` fails against a fixed budget), `uv.lock` is not in `ALLOWED` so the edit would be rejected anyway, and — the reason that actually matters — the device never installs from `uv.lock` at all. A dependency the fork genuinely needs goes through `requires` and the fork's own lock, in the two sections below.

### The gate

A feature that needs a module the lock does not carry declares it: `Feature(..., requires=("PIL",))` in `moonpilot/features.py`. `requires` holds **importable module names**, not install specs. `missing_modules(feature)` is `deps.available()` over each of them, `wanted(feature, params)` is the param read, and `enabled(feature, params)` is the two ANDed — so the seam keeps calling `enabled()` unchanged, and a feature whose dependency is missing is off everywhere at once without the planner or the UI needing to know why.

Three consequences:

- An unavailable feature's row is **disabled with the reason where the driver will see it**: in the description for tizi (`moonpilot/ui/settings.py`), in the value line for mici (`moonpilot/ui/settings_mici.py`) — a disabled mici widget cannot open its long-press dialog, so its description is unreachable.
- A feature's `PythonProcess` is gated on the same predicate. `ensure_running` never restarts a child that exited while `should_run` was still True — `start()` no-ops while `self.proc` is set (`openpilot/system/manager/process.py:142-147,166-171`) — so a proc that dies is gone until the next boot. Gating it on the same availability check is what gives it a lifetime that tracks the feature's: started when there is work, stopped the moment there is not, and long-lived processes loop internally rather than exiting.
- Availability is `importlib.util.find_spec`, never a real `import`. The check runs on the init path — `moonpilot.procs`, both panels, `moonpilot.lead` — where importing the module is exactly the thing that must not happen.
- **A feature can also be blocked by the car, and that gate is a second one** because it cannot live in the same place: availability is a property of the device, and the seams that call it are running precisely when the car's answer is needed. So a car requirement is a field on the row, `Feature(..., car=_torque_steered)`, holding a `CP -> reason | None` function beside the requirement it belongs to; `car_reason(feature, CP)` reads it (and answers `None` for a `CarParams` that has not landed, which is "say nothing" rather than a verdict on the car), and `in_force(feature, params, CP)` is `enabled()` and no car reason — the predicate every factory and seam reads, so the panel row and the behavior cannot disagree (`test_engage.py` asserts exactly that over every out-of-scope car). The functions live in `moonpilot/features.py` rather than as a per-feature branch inside both panels, which keeps the panels generic over `GROUPS`. `LATERAL_ENGAGE`'s is the safety gate itself: `moonpilot.engage.unsupported_reason`, imported lazily inside its function because that module reads this one. A dashcam car, or a car whose PCM does not own its ACC, sees *not in dashcam mode* or *stock ACC only* instead of a row that reads on and does nothing, and the same function is what card reads before it flags the car's safety param. `TORQUE_LATERAL` (*torque-steered cars only*), `LONGITUDINAL` and `CRAWL_RELEASE` (*openpilot-longitudinal cars only*) and `ENGINE_COAST` (*Toyota openpilot-longitudinal only*) are the other four, and each is also the gate its own factory reads, so a car outside a seam's dispatch gets upstream's code instead of a fork feature that cannot run. The two gates say the same kind of thing to the driver — tizi puts either in the bold description, mici in the value line — so a feature with both (none today) would report the dependency first, the device being the thing that can change.

### How a dependency reaches the device

There is no venv, no `pip` and no `uv` on device: third-party packages come from the read-only AGNOS image, and `tools/setup_dependencies.sh` only ever runs where there is a network. `/data` is the only writable tree, and it is not on `sys.path`. Nothing inside the checkout survives an update either — the updater runs `git clean -xdff` and `git reset --hard`, then swaps the whole directory.

So `moonpilot/deps.py` builds the environment beside the checkout, not in it: it bootstraps a pinned static `uv` into `/data/moonpilot/deps/bin`, installs `moonpilot/deps.lock` into a release directory named for the lock's own fingerprint (`/data/moonpilot/deps/releases/<sha256 of the lock, first 16 hex>`), points `/data/moonpilot/deps/current` at that release with **one** `os.replace`d symlink once the install has succeeded, and **appends** `current` to `sys.path`. Promotion is that single atomic step and a failed install removes only the release it was writing, so a half-populated package tree is never what a feature imports. Append, never insert: the fork supplies what is absent and never shadows what the OS ships.

That append cannot only happen at import, because the timing is wrong: the UI, plannerd and the manager all import `deps.py` early in the boot, when the tree may not exist yet, and then run for hours. So `activate()` also runs inside `deps.available()` — a package `depsd` installs mid-boot becomes visible to processes that were already running, instead of staying invisible until a restart. A feature module that imports its package at the top level is covered by the same two mechanisms: it must import `moonpilot.features` or `moonpilot.deps` above the third-party import, and a manager-spawned process is forked from a manager that has already called `deps.available()` in its `should_run` evaluation, so the child inherits the wired-up path.

`moonpilot/depsd.py` is the process that does it — registered in `MOONPILOT_PROCS`, it waits on `deviceState.networkType`, skips while `networkMetered`, and backs off exponentially so a device that cannot succeed is not retrying in a tight loop. It publishes one `CLEAR_ON_MANAGER_START` string, `MoonpilotDepsStatus` (`ready` / `waiting-network` / `waiting-metered` / `installing` / `error`, the detail naming the missing modules), and the moonpilot panel's `dependencies` row in both trees reads it through `deps.status_text()`; that row's action writes a one-shot `MoonpilotDepsRequest`, which authorises **one** attempt over a metered connection — the driver's own escape from the ceiling below rather than the fork's decision, consumed only by the attempt that uses it.

Adding a dependency is three things, and they must agree: a `Requirement(module, spec)` row in `moonpilot/deps.py`, the matching hash-pinned line in `moonpilot/deps.lock`, and the module name in the consuming feature's `requires`. `moonpilot/tests/test_deps.py` fails if any of the three disagree. **The lock is generated for the device, not for the PC**: a host-resolved lock carries only x86_64 wheel hashes, and `--require-hashes` on the device then cannot select an aarch64 wheel — so the command recorded in `moonpilot/deps.lock`'s header pins `--python-platform aarch64-unknown-linux-gnu --python-version 3.12` and is the one to re-run. Its first row is `cryptography`, for the catalog signature check (`moonpilot/docs/models.md`), which is what turns the mechanism on: the device fetches it on the first unmetered network, and until then `CATALOG_SIGNATURES` reads as unavailable-with-reason.

Two ceilings, named rather than hidden: a device that only ever sees a metered connection installs nothing until the driver asks for the retry above, and a factory reset wipes `/data/moonpilot`, so the packages are fetched again on the next unmetered network.

### A binary the device doesn't ship

Some capabilities are a native binary rather than a Python package — tailscale is the one so far, `moonpilot/tailscale.py`. The shape is a download through `moonpilot/fetch.py` (sha256 verified before anything runs, `os.replace` for `ETXTBSY`), installed under `data_root()` never the checkout, supervised offroad-only with `sudo -n`, and reported through the one `MoonpilotTailscaleStatus` param. The supervisor must kill its own child on exit and both trees' QR dialogs are fork-owned on purpose. Read `moonpilot/docs/tailscale.md` before touching any of it.

### The lateral controller

`moonpilot/latcontrol.py` is the fork's own torque lateral controller, and the seam in `openpilot/selfdrive/controls/controlsd.py` is a factory call that returns `None` when the toggle is off, so upstream's controller stays on the line as the fallback. Three things about it are not obvious:

- **It is chosen once, at construction.** controlsd builds one `LatControl` in `__init__` and never revisits it, so the toggle takes a restart — the feature description says so, and the row is offroad-only.
- **It only exists for torque-steered cars.** The seam sits in the `lateralTuning == 'torque'` branch, so angle- and curvature-steered cars never reach it and the toggle is a no-op there.
- **It logs into upstream's `LateralTorqueState`**, with `version` in a fork band (1000 and above: 1001 is this law, 1002 the same law with the output hysteresis on; damping and the friction ramp change the gains without changing the version) so a log says which controller produced it. No new cereal struct, so the plotjuggler and jotpluggler torque-controller layouts keep working.

The control law is upstream's family — feedforward in lateral acceleration, PI on a response-aligned error, friction compensation — because that is the part real miles paid for; the gains and every other number are fork-owned, in that file's header block. The PI setpoint stays delay-matched while the request tightens or holds, but reads at the existing jerk-lookahead sample when its magnitude is unwinding. (That delay is `lateralDelay`, from the fork's estimator — see **The lateral delay**.) A sign change releases the old turn to zero without applying opposite-sign feedback before the plant delay. That asymmetry starts releasing torque before the downstream car-specific rate limiter can add another measured ~0.3 s of unwind lag, without anticipating a new tightening request. `moonpilot/tests/test_latcontrol.py` pins both sides, the roll and friction terms in the feedforward, the saturation timer, and an integrator that does not survive a disengagement.

Friction compensation is a continuous soft deadband, not an on/off latch: `error + 0.3 * desired_jerk` gets no compensation inside the larger of the car's acceleration-domain steering deadzone and `MOONPILOT_FRICTION_DEADBAND` (0.05 m/s²), then ramps over 0.15 m/s² to the existing learned maximum. The 8 Hz measurement filter and jerk tuning stay in place; no additional lag or actuator authority is introduced. `test_latcontrol.py` covers both signs, continuity, quiet-band and saturation boundaries, and car deadzones larger than the ramp. Recorded-input replay proves the command change, not continuous wheel motion; see `moonpilot/docs/curvature.md`.

`MoonpilotSteerHysteresis` (off by default, a choice row: off / 0.3 / 0.7 / 1.3 % of max torque, chosen in `moonpilot_latcontrol()` at construction, inert unless `MoonpilotTorqueLateral` is on) puts a backlash on the controller's output: the command moves only once the controller's torque leaves ±h around it, so it never differs from the unheld torque by more than h and frame-to-frame reversals inside 2h never reach the car. It is the authority modulation that targets the zigzag: on 40d/40e replays, lowering P authority (KP ×0.5 or ×0.25 below 5 m/s, or a soft low-gain zone around zero error) left torque reversals at 12–17/s while removing 100–770 units of low-speed turn command, whereas 0.7% (10.5 units on a RAV4) cut them from 14.2/15.9 per s to 4.3/5.6 — `python -m moonpilot.lab torque` replays both routes in their own configuration. Saturation is judged on the unheld torque; `reset()` drops the hold; the log's `version` is 1002 while it is on. Backlash inside a loop can limit-cycle at about its own width, which only a drive can rule out. `test_latcontrol.py` pins the bound, the reversal reduction, reset, the version and the choice table.

`MoonpilotSteerDamping` (off by default, a choice row: off / light / medium / strong = 0.05 / 0.10 / 0.15 s, chosen in `moonpilot_latcontrol()` at construction, inert unless `MoonpilotTorqueLateral` is on) gives the PID a D term: `KP(v) * T` times the rate at which the wheel departs from the plan, `desired_jerk - (lateral-acceleration rate from carState.steeringRateDeg)`, so a weave is resisted and a turn the plan asks for is not. It is faded in over 3–5 m/s and out over 15–20 m/s, where it was measured: in hands-off curves at 3–17 m/s, matched by speed and turn size against the same driver's manual curves (154 min manual, 101 min engaged, routes 3f8–410), 22–24% of the wheel's motion was above 1 Hz in every matched cell with n ≥ 20 (12% in the one n = 6 cell) against the driver's 4–10%, 81% of it at 1–2 Hz, and P carried it (its 1–5 Hz content equalled its turn-scale correction and tracked the wheel at r = 0.9). P cannot simply be lowered there: below 1 Hz it does 46–109% of the plan feedforward's work. The rate sensor trails the angle's derivative by ~26 ms (r = 0.98) and is used instead of differentiating the angle. Replayed on the recorded curve windows of routes 3f8–410 (96 windows, `python -m moonpilot.lab damping`), light/medium/strong put 42 / 83 / 125% of P's 1–2 Hz action into D and raise the command's >5 Hz content by 14 / 37 / 67% (before Toyota's rate limiter). Whether the weave falls is a drive's answer: two free-run models of the wheel's response to the applied command failed held-out validation below 17 m/s — a per-band ARX (R² ≈ 0), and a physical one (Coulomb plus Dahl presliding friction, aligning torque from the vehicle model's lateral acceleration) whose median 6 s angle R² on 13 unseen drives (450–4b9) was 0.57 at 3–10 m/s and 0.70 at 10–17 m/s against a 0.7 bar. It predicted turns of 15° or more at 0.88 but 2–5° motions, the weave's own scale, at 0.25 below 10 m/s. Adding 125 min of manual driving to the fit, with driver plus EPS torque as the input, did not lift it, and even the measured EPS torque in place of the command reached at most 0.68 at 3–10 m/s. A two-mass variant (the steering wheel on the torsion bar, EPS assist fitted to torsion-bar torque and wheel rate, R² 0.979 for the EPS torque) scored 0.65 / 0.68 on 12 further unseen drives, and 0.68 / 0.72 on the 42% of their windows with no resting-hand torque (driver torque below 1 Hz under 10 units RMS), so nothing offline predicts closed-loop behavior. `test_latcontrol.py` pins the sign and size, the plan-matched turn, the speed schedule and the choice table.

Damping does not make turn-ins late, but it does slow releases. Replayed over openpilot's recorded turns, D's net push during the build-up (10% point to peak) was −1.3 / −2.6 / −3.9% of the plan feedforward's (median, 36 turns; worst tenth −10.0% at strong); during the release it held the turn by +1.9 / +3.8 / +5.8% (34 of 42 exits) — the release direction is the doc's, the magnitude is not: it held +11 / +21 / +32% on the 8 exits the original note picked by hand. That is toward the driver's gentler release (steepest release / peak 0.89 manual vs 1.69 openpilot at 3–10 m/s) and also toward a stickier unwind.

`MoonpilotSteerFrictionRamp` (off by default, a toggle, chosen in `moonpilot_latcontrol()` at construction, inert unless `MoonpilotTorqueLateral` is on) ramps the friction compensation: it may rise no faster than `MOONPILOT_FRICTION_RISE` (0.3 m/s² per second), while a fall, a reversal and a zero request take effect at once, so releasing never waits on it. The term is what stores the torque that breaks a stuck wheel loose, and that stored torque overshoots when the wheel lets go. On route `0000046b` (segment 10) the compensation rose 0.13 m/s² in 0.1 s through the build-up and the wheel then snapped 5.3° → 10.4° at 35°/s, peaking 25% above the request; the ramp lowers the command's peak 0.613 → 0.539 and its swing 1.117 → 0.953 (12% / 15%). Over 30 engaged drives (113 min above 10 m/s, `python -m moonpilot.lab stick`) it changes the command by more than 0.05 on 7.3% of frames, against the whole-command stall ramp that needed 25% of curve frames to do less. It is command-path evidence only: the replay holds the recorded wheel, so whether the snap itself shrinks is a drive's answer. `test_latcontrol.py` pins the rise bound, the free fall and reversal, and the factory.

### Plan-timed path steering

`moonpilot/curvature.py` time-shifts `modelV2.action.desiredCurvature` along the model's own path, read at the horizon steering responds on (`capture age + lateralDelay`), and caps how fast the plan may move the car sideways within its lane; the seam is `moonpilot_curvature()` in controlsd, a factory that returns `None` when all three rows below are off, chosen once at construction, so the offroad-only rows take a restart. Stale, future-dated, malformed, slow (≤ 5 m/s) or out-of-grid input returns `desiredCurvature` bit-for-bit. The response horizon runs on `lateralDelay` — see **The lateral delay**. There is no correction without one of the rows: modeld already samples the plan at `lateralDelay + 75 ms`, and the former 0.3-gain re-sample at the live capture age moved the request by 0.007 m/s² at p99 on routes 413–418, so it and its `MoonpilotPathPreview` row were folded away.

The same file holds `moonpilot_path_smooth()`, the optional request filter (`MoonpilotPathSmooth`, off by default, a choice row: off / 0.05 / 0.10 / 0.15 s): a control-rate IIR on `new_desired_curvature` before `clip_curvature`, also chosen at construction, which tracks the actual curvature while not steering so a re-engage starts from the car's path. Its τ is bound as the reference's `lead`: the planned curvature's change over the next τ (`orientationRate.z / v` at `horizon + τ` minus at `horizon`), added in full ahead of the filter, which cancels a first-order filter's lag exactly on a curvature ramp. It is **not** added to the torque controller's `lat_delay`: the controller's request buffer already holds the filtered request, so adding τ there counted the filter twice. Replayed on 413/414/417/418 (29 steering runs above 5 m/s), the command's lag behind the unfiltered action fell from 34 / 75 / 117 ms to 18 / 25 / 26 ms at 0.05 / 0.10 / 0.15 s, with per-frame step RMS still 54–66 % below unfiltered; the remainder is the model re-planning faster than its own path predicts, and a lead scaled past τ to chase it tracked the action worse at every scale tried. Below 5 m/s the lead is off and the filter lags by its full τ. `moonpilot/tests/test_curvature.py` pins it. Full details: `moonpilot/docs/curvature.md`.

`MoonpilotPathLookahead` (off by default, a choice row: off / light / medium / strong, whose `(window, gain, cap)` values are the row's own `choices` — (1.0 s, 0.3, 0.8) / (1.0 s, 0.6, 1.5) / (1.5 s, 0.6, 1.5)) adds a lead-in from the mean planned curvature (`orientationRate.z / v`) over `[horizon + lead, horizon + lead + window]`, with two guards. **It may only add turn to today's request, never take any away** (`today if (ahead - today) * today < 0 else ahead`, today being the action plus any smoothing lead): unrestricted — the pre-guard variant, which this checkout can no longer run — the same averages cut the apex of recorded turns to 82–96% and let turns out early, which runs wide; restricted, every recorded apex stayed at 100% of today's (p10 included) and outward drift was zero at the median. **It fades in over 8–12 m/s** (`MOONPILOT_LOOKAHEAD_SPEEDS`): below ~36 km/h an early turn-in is a cut toward the inside — the curb on a right turn — for up to ~0.1 s of median lead there unfaded, and faded the median open-loop inside drift at 5–10 m/s fell from 0.2–0.5 m to 0.00 m. `moonpilot_curvature()` binds it and the smoothing lead with `functools.partial`. Replayed on openpilot's recorded turns (routes 3f8–410, today's request reconstructed to 2.3×10⁻⁶ m/s² median and 3.9×10⁻⁷ on the frames the look-ahead altered — float32 rounding; `python -m moonpilot.lab lookahead`), the levels start turns 0.10 / 0.20 / 0.35 s earlier at 10–17 m/s and 0.12 / 0.20 / 0.24 s above 17 m/s, do not make highway builds lighter — the controller, not the request, adds that abruptness — and cost a turn-in that begins inside the lane: 0.4–0.6 / 0.8–1.2 / 1.1–1.5 m and 0.4 / 0.8 / 1.1 m median open-loop, before the model's own re-planning. Curb clearance itself could not be measured: in tight turns the model's road-edge std is 2.7 m at the median. The driver's highway lead (~0.8 s, from manual drives) needed (1.5 s, 1.0, 1.5), whose open-loop drift was meters; it is not offered. `test_curvature.py` pins off's exactness, the ordered lead-in, that an easing or ending turn keeps today's request, the low-speed fade, the caps and the path's end.

`MoonpilotPathRecenter` (off by default, a toggle) caps the part of the request beyond the ego lane's own bend at `MOONPILOT_RECENTER_LAT_ACCEL` (0.3 m/s²), applied last: the plan may follow the road at any pace, but move the car sideways within its lane only gently. The bend is `lane_bend`: laneLines 1 and 2 fitted as quadratics over their first 20 m (`x` is `X_IDXS`, so the least-squares weights are cached), weighted by `laneLineProbs` across 0.4–0.6. Four guards, each because the cap would otherwise do harm: **it only ever takes turn away** (clipped into `[min(0, request), max(0, request)]`, never adding or reversing); **it fades out as the lane bends** (full under 0.3 m/s² of bend, none past 0.6), because taking turn away in a curve whose bend the fit under-reads runs wide; **it only touches a move whose recovery side is cleared by a seen lane line** — the side the car is leaving, and a move away from a line that is, or would come, closer than 1.3 m, or from a side whose line is not seen, passes untouched, because that move may be the correction. "Would come" is that line's own fitted slope at the car times speed, the approach carried on through the response horizon (`capture age + lateralDelay`, plus any smoothing lead) and then stopped by the cap alone; a road edge cannot stand in for the line, being the road's boundary rather than the lane's; and it is off below 8 m/s, during a lane change, and where neither line is seen. It does not depend on what is in the next lane. Measured on 32 drives (`python -m moonpilot.lab recenter`, horizon replayed from each frame's capture age and logged `lateralDelay`): on well-seen lanes above 12 m/s the request goes beyond the bend by p99 0.40 m/s² against the driver's own 0.38, and the cap lowers it by > 0.05 m/s² on 0.17% of straight-ish frames and 0.03% in curves; the approach term passes 59 of the 259 frames a distance-only guard lowered and lowers none harder. It does **not** act on route `0000046b`'s leftward lurch past an intersection: the car moves left, so the side it is leaving is the right one, and that lane line is unseen there (confidence below 0.3) for the whole episode, so the guard passes the request. A lane boundary the model has not seen cannot be certified by the road edge, which is the road's limit rather than the lane's. That is request-path evidence only; whether the car stops lurching is a drive's answer, and on this event the cap is not the mechanism that will show it. `test_curvature.py` pins the bend read, the cap, the recovery-side guard (including an approach the response horizon makes too close, each line's own slope, and the mirrored fixture where the near line is unseen and the move away from it must pass) and the fades.

### The lateral delay

`moonpilot/lagd.py` replaces upstream `lagd` as the `lateralDelay` publisher — same process name, same message, same `LiveDelay` cache key — so modeld's action horizon, controlsd's controller and path reference, torqued's sample alignment and both calibration rows read it with no seam of their own. The identification is upstream's `LateralLagEstimator` unchanged; three measured defects are not: the 50 mph speed gate (now 10 m/s — the delay was flat at 0.36–0.40 s across 10–22 m/s on this car), a 50-block ring whose new blocks weigh 1/50 (now 10, nine valid once wrapped), and a cache that saves one number and tiles it into every slot at boot (now the completed blocks themselves, partial block excluded — `moonpilot/learned.py` holds the ring helpers both lag estimators share). The cache `version` is 1000, so a stock cache is discarded on first boot and the stock `steerActuatorDelay + 0.2` applies until five blocks exist. **The applied `lateralDelay` is capped at `MOONPILOT_LAT_LAG_MAX_APPLIED` (0.25 s); the blocks and `lateralDelayEstimate` are not.** The estimate is closed-loop: the torque controller holds the wheel to the request from `lat_delay` ago, so wheel lag behind the request tracks the applied delay — 224 ms at 0.228 s and 298 / 312 ms at 0.320 s on routes 408/40e/40d (`python -m moonpilot.lab lagd-loop`; the latter two drove `7427526fb`, before the cap, with PathSmooth's τ still folded into the controller delay) — and the estimate reads that plus the vehicle's response (40e's first partial block: 0.469 at 0.32 applied). Uncapped, it ratchets toward `MAX_LAG`. No toggle; reset calibration (either tree) clears `LiveDelay` and restarts it. The loop is a copy of upstream's `main()`, so a change there does not reach it by itself. `moonpilot/tests/test_lagd.py` pins the speed gate, the cap, the round trip, ring retirement and cache rejection. Full details: the module docstring and `moonpilot/docs/curvature.md`.

### The longitudinal strategy

`moonpilot/longitudinal.py` is the fork's own planner and `moonpilot/longcontrol.py` its own acceleration controller; the seams are `moonpilot_longitudinal_planner()` in plannerd and `moonpilot_longcontrol()` in controlsd, both factory calls returning `None` when the toggle is off or the car is not openpilot-longitudinal, so upstream's MPC and PI loop stay on the line. Both are chosen once at construction, so the row takes a restart.

In `lead_accel` the near-edge recovery stands down for a car at rest behind a lead that is opening (`recover_share`): a parked car cannot back up, and the gap behind a departing lead opens by itself, so without the stand-down the recovery cancels the far edge's ask for the whole launch.

The policy is a `min` over candidates, and the cruise slot remains the set-speed authority — an oversized gap never raises it above the ordinary speed-error request. The lead law is intent rather than an imitation of pedal inputs: where to be is a band behind the lead's predicted speed, and when is a deadline that arrives there speed-matched; a kinematic stopping floor bounds it, and the lead's lateral prediction biases the time gap as a two-state claim rather than a continuous scale. Curve, corridor, grade and model-braking candidates ride inside that slot, so they can only ever add braking. Delay compensation predicts the state at `action_t` (the learned actuator delay plus one model period) and evaluates the policy there, and the lead's acceleration is the fork's own least-squares estimate rather than radard's Kalman filter.

**Every number, and the drive or replay that justifies it, is in `moonpilot/docs/longitudinal.md`** — do not restate the measurements here. The constants live in that file's header block with a one-line reason each, and `python -m moonpilot.lab` replays the claims. `moonpilot/tests/test_longitudinal.py`, `test_longitudinal_follow.py`, `test_longitudinal_features.py`, `test_brake_band.py`, `test_longcontrol.py` and `test_jerk.py` pin the policy, the controller and the learned values; the suite ends with upstream's own maneuver tests flown against this planner.

"Experimental mode" in the fork planner is the fork's own `MoonpilotExperimentalMode` (off by default, read every frame): upstream removed the chill/experimental split and its `ExperimentalMode` param (#39097) and moved `selfdriveState.experimentalMode` into the deprecated group, where reading it raises. On, the model's raw accel is a direct candidate and the brake band, the model-braking deadband, grade coasting and the cornering cap stand aside; off is the path this car drives. Upstream's own planner, with the fork planner off, is always experimental now. `moonpilot/tests/fakes.py`'s `params()` answers this key off unless a test asks, since on-for-every-key would put every planner test in experimental mode; every other BOOL row answers its `on`, and every non-BOOL row its declared default. An undeclared key raises there, as the real `Params` does, so a mistyped row fails a test.

`MoonpilotEngineCoast` (off by default, a test toggle, restart) is the fork's one longitudinal change below the planner. On this car the lamp-free command is the brake band's −0.10: any deeper request lets the PCM choose the friction brakes (`PERMIT_BRAKING`, set by upstream for every request under +0.2), while the driver's own lift-off is −0.33 at speed with no brakes. With the toggle on a Toyota openpilot-longitudinal car, card sets `ToyotaFlags.MOONPILOT_ENGINE_COAST` (2**20, never detected), the forked carcontroller holds `PERMIT_BRAKING` off while the request stays at the engine's coast (`opendbc/car/moonpilot/engine_coast.py`, hysteresis 0.05 / 0.15 m/s², not below 5 m/s, not stopping), and the planner's brake band shifts every threshold down by the coast's depth, so a lead-law ask down to it is coasted on the engine (`moonpilot/engine_coast.py` holds only `engine_floor`; the planner-side budget and far-arrival hold went with the old comfort stack). The safety layer does not check `PERMIT_BRAKING` (`modes/toyota.h` 0x343), so no safety change. The planner only checks the bit on `brand == "toyota"`: bit 20 means something else in other brands' flags. Off, the planner is bit-identical. Whether the PCM meets −0.3 without brakes is a drive's answer; `moonpilot/tests/test_engine_coast.py` pins the hold, the card gate and the planner. Full details: `moonpilot/docs/longitudinal.md`.

The brake-band hook runs only when the planner's `reset_state` is false. Clearing it at the top of `update()` alone is insufficient: an inactive deep request would re-arm it later in that same call and carry an unapplied press into re-engagement. `test_brake_band.py` covers longitudinal-off and unset-cruise transitions.

### The stock MPC's solve

The fork planner replaces upstream's acados MPC on openpilot-longitudinal cars, but the MPC still runs with `MoonpilotLongitudinal` off and on every stock-ACC car, where its `crash_cnt` is the planner's FCW. `run()` solves through `moonpilot/long_mpc.py`'s `MoonpilotSolve`: RTI steps until the plan settles (at most 10; 2.03 per frame over upstream's maneuver suite, since settling is judged step against step) instead of upstream's one, which on the frame a stopped lead appears still planned acceleration. A failed solve is retried once from a cold seed, and a retry that fails too holds the last plan, shifted a frame, for up to `MOONPILOT_MPC_HOLD_T` (0.5 s) by writing it back into the solver, since upstream's code reads the plan and derives `a_prev` from there. Upstream's own `reset()` zeroes the plan and `a_prev`, so a single failed solve read as 0 m/s² that frame and a weakened brake for the next half second; it now runs only once a failure outlasts the hold. Codegen'd SQP is not the route to more iterations: the prebuilt libacados prints to stdout on every capped frame. `moonpilot/tests/test_long_mpc.py` pins all three. `python -m moonpilot.lab mpc-solve` replays both solves on recorded radar and car state: over 87 drives (1.8 M frames) neither solver failed once, so the retry and hold have no recorded case and the 0.5 s is unsized; the fork took 2.09 steps per frame (10 on 26 frames), and the two agreed on the planner's accel within 0.2 m/s² on 99.93% of frames, with identical FCW frames (50). Every one of those drives ran the fork planner, so the replay has no logged MPC plan to check itself against.

### The rolling-window ego correction

`moonpilot/slam.py` blends the wheel-speed prior against camera odometry's forward translation over a 5 s window and publishes the disagreement as `moonpilotState.egoCorrection`, which the longitudinal planner adds to `v_ego` — one added number, so the pass-through case (off, invalid, stale, dead publisher) is the stock planner exactly. One process publishes `moonpilotState` and it is `leadd`; a second publisher would take the leads down with it. The correction is `smoothed minus the raw prior` (sign load-bearing), the gate is live not restart-gated, and a standstill gets nothing. The same publisher also fills `moonpilotState.egoPose`, whose first control-path consumer is the pose-stitched corridor history above: without a valid pose that consumer is the single-frame squeeze it had before. `moonpilot/tests/test_slam.py` pins the sign, clamps, staleness and calibration ingest. Full details: `moonpilot/docs/slam.md`.

**Every reader goes through `moonpilot/state.py`.** `moonpilot_state(sm)` returns the published message or `None` unless it is both `valid` and `alive` — `alive` is what covers a daemon that died with a fresh-looking message left in the socket — and it is what the leads, the correction, the pose and both renderer seams read, so the rule lives once. The planner's own `egoPose` reader is `pose.read_ego_pose`, beside the writer that fills it.

### Lateral-only engagement

`moonpilot/engage.py` is the fork's half-engaged state: openpilot steers from the cruise main switch, the car's ACC takes speed only once the driver sets it. It is the fork's one feature that reaches into `opendbc` and `panda`: a second safety flag `controls_allowed_lateral` that only ever gates steering, armed on the main switch (ARM_SWITCH) or openpilot's own heartbeat (ARM_HOST), with `pcmDisable`/`pedalPressed`/`buttonCancel` suppressed and an authoritative disable latched until a re-arm gesture. `ActuatorGate` gates `CC.latActive`/`CC.longActive` on the panda's grants, so half-engagement on an openpilot-longitudinal car is steer-only. Ceiling: every brand whose interface reports `CP.pcmCruise`, minus `ToyotaFlags.UNSUPPORTED_DSU`. Read the whole chain before changing any part of it: `moonpilot/docs/engage.md`.

The lateral grant and its arming history live inside upstream's dual-computed `SafetyState`, not in globals shared by the two runs. Both safety copies therefore compute and compare the same fork state, while panda health publishes `safety.controls_allowed_lateral`. Direct safety-test helpers update both copies through test-only wrappers; production still goes through upstream's redundant hooks.

On supported Toyota torque cars with the feature enabled, the same gate also pauses steering once `abs(carState.steeringRateDeg) >= 100°/s` has held for more than 17 consecutive permitted control cycles — the frame Toyota's own carcontroller would cut the request for one frame — and resumes after ten permitted cycles below the threshold (100 ms at 100 Hz). Pausing at the first hot frame ended EPS lockouts (9 on route 408, 0 on 40d/40e) but cut assist in moving high-angle turns from 87% to ~60%; waiting out stock's exposure recovers about 30% of that, because tight turns stay above 100°/s most of the way. `python -m moonpilot.lab rate-pause` replays the current gate over the recorded rates on 408 / 40d / 40e: it releases 67,278 / 33,683 / 31,688 of 69,594 / 35,035 / 32,816 reconstructed requests while stock's own 17-frame cut takes 107 / 0 / 0 frames, and the pause it leaves is 27–29% shorter than the first-hot gate's on 40d/40e (13.5 s / 11.3 s against 18.5 s / 15.8 s). The 87%→~60% assist figures came from that deleted first-hot gate and are not reproducible from current code; the same replay gives 47.2% / 44.8% gate assist against 67.7% / 60.9% stock on reconstructed requests. The existing inactive path sends zero torque with `STEER_REQUEST=0`; no request pulses or CAN silence. Other cars and feature-off behavior are unchanged, as are longitudinal permissions, EPS warnings and safety limits. `moonpilot/tests/test_engage.py` pins the threshold, the exposure count, recovery and scope; recorded-rate replay proves request release, not physical fault prevention.

### Offroad mode

`moonpilot/offroad.py` holds the device offroad while the ignition stays on, so offroad-only work (settings rows, uploads, SSH, tailscale) is reachable without turning the car off. The seam is one dict member, `onroad_conditions["moonpilot_onroad"]`, plus the refresh above `ign_edge`; the mode is the `MoonpilotOffroad` param with `CLEAR_ON_MANAGER_START | CLEAR_ON_IGNITION_ON` (deliberately not `CLEAR_ON_OFFROAD_TRANSITION`). Two entries share one `parked()` gate; leaving is never gated; the row is not in `FEATURES`. Cost: while set, no assist and no camera logging, and the car moving does not end it. `moonpilot/tests/test_offroad.py` pins the flags and the two literals in `hardwared.py`. Full details: `moonpilot/docs/offroad.md`.

### Boot rollback

`launch_chffrplus.sh` swaps the checkout for a finalized update by moving the live tree to
`/data/safe_staging/old_openpilot` and the finalized tree into its place, then `exec`s itself — and
upstream's own `# TODO: restore backup?` is what happens when the swapped tree cannot start its
manager. `moonpilot/boot.sh` closes that gap; `moonpilot/boot.py` is the manager's half.

- **The decision is a per-boot token, not a clock.** `/proc/sys/kernel/random/boot_id` is written
  into `moonpilot_swap` at swap time by `boot.sh mark-swap` and `moonpilot_boot_ok` by the manager
  after the first `ensure_running` (`boot.on_manager_ready`, which owns its own error handling). Same token on re-entry means “this boot just swapped; do nothing”; matching
  health token on a later boot proves success and clears only the swap record; missing/mismatched
  evidence restores the backup and keeps the failed tree as `failed_openpilot`. Missing/empty
  evidence is otherwise a no-op. `MoonpilotRollback` carries the sentence to both settings trees.
- **PC proof has a limit.** `moonpilot/tests/test_boot.py` drives all branches and the marker
  contract in a temporary root; only a device can prove the real updater swap, manager startup and
  reboot transition.

### The model marketplace

A driver may replace the model this car drives: panes in `moonpilot/ui/models.py`/`models_mici.py`, the tizi picker in `moonpilot/ui/model_picker.py`, the store and boot commit in `moonpilot/models.py`, the protocol table and its admission rules in `moonpilot/modelprotocols.py`, the panels' wording and chooser policy in `moonpilot/modelview.py`, the worker's request/status protocol in `moonpilot/modelstatus.py`, catalog in `moonpilot/modelcatalog.py`, worker in `moonpilot/modelsd.py`, compiler in `moonpilot/modelbuild.py`, runtime in `moonpilot/modelruntime.py`. A selection is a string (`""` bundled, else a 64-hex digest), committed once at boot by `commit_boot_selection` into `MoonpilotModelsBoot`, which the model processes read and nothing else — the row takes a restart. A load failure falls back to the bundled model and takes the whole runtime with it, action decode included. Only four protocols are selectable; the worker never exits on its own and never compiles onroad; nothing on the boot path touches the network. Three ceilings: 300 MB per artifact, 8 GB store, 2 GB free space left alone. `moonpilot/tests/test_models.py`, `test_modelcatalog.py` and `test_modelruntime.py` check it without a car. Full details: `moonpilot/docs/models.md`.

The picker is a tree, shaped like sunnypilot's: the model in effect pinned at the top, `+`/`-` group headers, a star per row into `MoonpilotModelsFavs` (`;`-joined digests, stale ones free), a search box, and a footer sentence saying what choosing the highlighted row does — tizi gets a dialog, mici a two-level drill-down because a card column has no room for a tree. **Groups and names are the catalog's**: `browse_index` copies openmodels' own `folder`/`short_name`/`name_kind` claims and the picker prints them verbatim, and a row without them falls back to the group the fork owns — the protocol the recipe needs, then the model class. Do not add a fork-side name or folder table: it would rot against every catalog refresh, and openmodels' reviewed naming records are where a name is earned. The one line in `moonpilot/vendor/openmodels/contracts.py` that admits those two keys is load-bearing rather than a fork extension — the catalog's `model` object is closed, so without it a refreshed catalog is rejected whole.

### Forked opendbc and panda

`panda` and `opendbc_repo` point at `jjolano/moonpilot-panda` and `jjolano/moonpilot-opendbc` (relative URLs in `.gitmodules`), each with `upstream` still on comma and fork work committed on `master`. The safety code compiles into the panda firmware, so a fork-owned safety layer means fork-owned submodules, and nothing else reaches them. They sync the same way the superproject does — merge, never rebase, no force-push — with their own `master`:

    cd panda && git fetch upstream && git merge upstream/master
    cd ../opendbc_repo && git fetch upstream && git merge upstream/master

Then record the merge with an ordinary `git add panda opendbc_repo` in the superproject. `git submodule update` on the device fetches the default refspec, so the recorded SHA must be reachable from the fork's default branch — a fork commit left on a side branch does not reach a device. That makes the order matter at the other end too: **push each submodule before the superproject.** A device updates by fetching the superproject and then the submodules, so a pointer pushed ahead of the commit it names is a device that cannot check its tree out; submodules are independent repositories with their own `origin`, and no superproject push ever carries them. Both are forks of commaai's repos in the same fork network as every other account, so `gh repo fork` will refuse once one exists; creating a plain public repo and pushing to it is the equivalent, and the only requirement is that `master` carries the commits.

One consequence of the fork owning the safety layer lands in panda rather than here: **panda's own `./test.sh` cannot build the firmware.** Its `setup.sh` creates a venv whose `pyproject.toml` pins `opendbc @ git+https://github.com/commaai/opendbc.git@master`, so that venv holds *upstream* opendbc with no `opendbc/safety/moonpilot/` and no fork lateral grant in `SafetyState`, and panda's standalone `scons` cannot compile the fork health publication. Build from here — `tools/op.sh build`, which puts `opendbc_repo` on the include path — and run panda's suite from here on the superproject venv with the fork's opendbc: `CPPCHECK_DIR=$(opendbc_repo/.venv/bin/python -c "import cppcheck; print(cppcheck.DIR)") PYTHONPATH=opendbc_repo .venv/bin/python -m unittest discover -s panda/tests`. The `CPPCHECK_DIR` is load-bearing: the superproject venv has no `cppcheck` module, `panda/tests/misra/test_misra.sh` reads that variable before importing one, and without it all three MISRA mutation cases die on `ModuleNotFoundError` — the no-mutation case fails, and the two mutant cases *pass*, because they only assert a non-zero exit. Never repoint panda's `pyproject.toml` at the fork; that line is upstream's, and `panda/AGENTS.md` records this too.

`docs/SAFETY.md` (the checkout root) states four things about forks. Two are unconditional and bind every fork — **do not disable or nerf driver monitoring**, and **do not disable or nerf the excessive-actuation checks**; two attach to editing `opendbc/safety/`, which this fork does:

- **the fork cannot use the openpilot trademark**, which is what makes `moonpilot`'s own brand load-bearing rather than cosmetic.
- **the full safety test suite must be preserved and pass, including any new coverage the fork's changes require.** `opendbc/safety/tests/test.sh` enforces the second half mechanically — 100% line coverage of every non-libsafety safety file — so new C in that tree that no test reaches is a failing gate, not a warning. `moonpilot/tests/test_engage.py` holds the openpilot half of the same feature; the safety half is `opendbc/safety/tests/lateral_engage_common.py` — the mixin both arming modes are tested through, with `LATERAL_ENGAGE_ARM` naming the one a class drives — the mixin-derived count is twenty-six classes across twenty test modules — one or more per brand in `LATERAL_ENGAGE_FLAGS`, across that brand's platforms. `opendbc/safety/tests/mutation.py` is the second half of that gate: it mutates the safety C and fails if the suite leaves a mutant alive, so a new branch in the rule needs a test that fails when the branch is broken, not merely one that passes. **"Preserved" is a statement about the run, not about the diff**: the suite is the evidence, and the one upstream test file whose existing lines the fork changes is `opendbc/safety/tests/common.py`, +28/−2: the new classes are additions; the existing upstream Volkswagen-PQ and GM `issubset({...})` sets are extended to cover their new classes, and `lateral_engage_pairs` is an additional explicit exclusion mechanism for lateral-engage classes whose tx lists overlap their platforms' by construction. Every other test file gains classes and changes nothing.

If you touched the safety layer, the superproject's own loop proves nothing about it: the gates live in `opendbc_repo` (`opendbc/safety/tests/test.sh`, `mutation.py`, and the MISRA pair) and in panda (the suite command above, `CPPCHECK_DIR` included). `opendbc_repo/AGENTS.md` has the details: use the script's clean `gcda`/`gcno` build, and remember that `gcovr -d` consumes the coverage data it reads.

The two unconditional prohibitions are held by absence, and the one place that is a judgment call is named here rather than left to be discovered. `openpilot/selfdrive/monitoring/` and `openpilot/selfdrive/selfdrived/helpers.py` carry no fork edits at all — no fork commit has touched them, they are not in `ALLOWED`, and `moonpilot/tests/test_upstream_touches.py` refuses both an edit and the row that would sanction one (`NEVER_ALLOWED` and `test_the_unconditional_safety_paths_stay_unreachable`, which also fails if upstream renames either path out from under the guard). The exception is the monitoring **model**: `openpilot/selfdrive/modeld/dmonitoringmodeld.py` is a seam, and the model marketplace can put a different network behind it. That is a driver choosing a model rather than the fork weakening the check — admission requires the heads `openpilot/selfdrive/monitoring/policy.py` actually reads, stock is the default, and the catalog's own `semantics_unverified` rides into the panel verbatim — but nothing in this tree verifies a substituted network's *accuracy*: the gate is structural, so a driver who picks a worse DM model has picked a worse DM model. Read that before loosening how DM models are admitted.

### The forks' own context files

`panda/AGENTS.md` and `opendbc_repo/AGENTS.md`, each with a `CLAUDE.md` symlink beside it, are the two places the fork's rules are restated — and they restate nothing: each is one screen that ends in a heading whose body is the line `@../AGENTS.md`. The harness expands an `@path` import inline before injection, so a session started inside a submodule gets this file whole.

They exist because discovery walks up only as far as the **repository root**, and a submodule is one: `panda/.git` and `opendbc_repo/.git` are `gitdir:` pointers, so a session whose cwd is inside either one finds that repo's own root and stops, never reaching this file. From the superproject the same files are the opposite of hidden — a deeper `AGENTS.md` is listed in the `<dir-context>` block that tells an agent to read it before editing that directory.

What belongs in them is the repo-local delta: what the fork changed there, the invariants that must not break, and the gate commands. What must never go in them is a copy of anything here — a second copy of a claim is a second thing to keep true, and the two drift.

### When moonpilot and upstream converge

- Upstream implements something moonpilot already has → delete moonpilot's version and its toggle row. A switch between two identical behaviors is rot, and it is how a fork accumulates dead weight.
- Moonpilot's version is the one to keep → keep it, and let the seam carry the choice.
- Upstream claims a reserved struct or param name → upstream's wins; the fork moves.

### The registry

`moonpilot/features.py` drives the panel. Adding a feature is three things: a `Feature(...)`, a row in `moonpilot/params_keys.h`, and the code behind it — plus, when it needs a module the device does not ship, `requires=(...)` on the `Feature` and the matching rows in `moonpilot/deps.py` and `moonpilot/deps.lock` that **The gate** and **How a dependency reaches the device** describe. That fourth one is the easy one to forget, because the feature works on your PC without it: the module is already importable there.

```python
LEAD_LATERAL = Feature(
  key="MoonpilotLeadLateral",     # the params_keys.h row, which carries the default
  title="lead lateral prediction",  # what the panel shows
  description="...",                # shown as the item's description / long-press help
)
STEER_DAMPING = Feature(
  key="MoonpilotSteerDamping",
  title="curve damping",
  description="...",
  choices=(("off", 0.0), ("light", 0.05), ("medium", 0.10), ("strong", 0.15)),  # label, and the value it names
)
GROUPS: tuple[Group, ...] = (STEERING, SPEED, DEVICE)  # one page each, `Group(features=..., parked_only=...)`
FEATURES: tuple[Feature, ...] = tuple(f for group in GROUPS for f in group.features)
```

Both panels build their rows by iterating `GROUPS`, so a new row appears in tizi and mici without touching either panel file. Read a feature's state with `enabled(feature, params)` — or `in_force(feature, params, CP)` where a car gate applies — never `get_bool`, for the reason above. `Group.parked_only` is what the panels gate on `ui_state.is_offroad()`: the row changes driving behavior, so it only flips while parked.

A feature with `choices=(...)` is a choice row instead of a toggle: `(label, value)` pairs, an `INT` param indexing them, `0` the off choice, rendered as tizi's `multiple_button_item` and mici's `BigMultiParamToggle`. `feature.labels` and `feature.values` are the two columns of that table and `feature.at(index)` its lookup (out of range reads as off), so the numbers live on the row beside the labels that name them and no consumer keeps a second table; `value(feature, params)` is the selected value, off when a dependency is missing. A mici choice row's value line shows the selected option, so an unavailable reason takes that slot instead.

When a feature's decision is more than a boolean, add a function next to `enabled` — the seam calls it and no param is needed: `brand()` and `version()` are the pattern, fork identity with nothing to flip.

## Editing upstream

- Seam lines only. Never reformat, reorder, or tidy adjacent upstream code — an incidental whitespace fix turns a one-line merge conflict into a whole-file one.
- **The same rule holds inside `opendbc_repo` and `panda`, where nothing catches a violation.** `test_upstream_touches.py` reads the superproject's diff, so a formatter run over a submodule's upstream file lands as a whole-file delta against comma that no check sees and every future merge pays for. Stage what you touched, not what a tool rewrote.
- When upstream's types or signatures clash with a seam, adapt the fork side. `moonpilot_procs` and `MOONPILOT_PROCS` are annotated with upstream's process union rather than widening upstream's `procs` list, so `procs = moonpilot_procs(procs)` type-checks with no upstream edit.

### Seam markers

Every fork region inside an upstream file carries the marker `moonpilot seam, see AGENTS.md`, in that file's comment syntax (`#`, `//`, or capnp's trailing `#`) — or, where that line's syntax has no room for a comment, the fork's name in the value. The marker is what tells anyone — human or agent — that the region is fork-owned and why it is there.

    brand = moonpilot_brand() or "openpilot"  # moonpilot seam, see AGENTS.md

**One marker per region, not one per line.** Where it sits inside the region is dictated by syntax, and the check is region-level: `moonpilot/tests/test_upstream_touches.py` runs `git diff -U0` against the merge base, splits the fork's work into contiguous runs of added lines, and requires every run in an allowed upstream file to carry the prose marker — or, in the one path `VALUE_MARKED` names, the value form below. Three shapes that rule takes:

- **New code carries it at the head** — the `def`, the struct, the new statement:

      def _draw_lead_path(self):  # moonpilot seam, see AGENTS.md

- **A rewritten multi-line statement carries it at the end of that statement**, because `#` cannot sit inside a call's parentheses — which is the shape most of the fork's seams in upstream Python take:

      sm = messaging.SubMaster(['carControl', 'carState', 'controlsState', ..., 'radarState',
                                'moonpilotState'],  # moonpilot seam, see AGENTS.md

- **A line whose syntax has no room for a comment carries the fork's name in the value**, with the prose marker on its own line beside it — git-config's `.gitmodules`:

      # moonpilot seam, see AGENTS.md
      url = ../moonpilot-panda.git

That last shape is run by `-U0`: git-config only takes `#` on a line of its own, and `-U0` gives that line its own region, so the value it explains stands alone and `.gitmodules` is the **one** path the test accepts a value form for (`VALUE_MARKED`, matched on `moonpilot-`, the fork's repo URLs).

The test matches the full prose marker `moonpilot seam`, and deliberately not the bare fork name. `'moonpilotState'` is a service name in plannerd's subscription list: a region whose real marker was dropped — by a formatter, or by a hand edit that moved the line — would still contain it, and matching the bare name would report that region as marked. `opendbc/safety`'s `MOONPILOT_*` identifiers are the same trap in C. So a region passes on the prose marker, or on the value form only where `VALUE_MARKED` lists its path; `MOONPILOT_PROCS` in `process_config.py` is not an exception, because that line carries the prose marker like any other.

Two things follow. A region with no marker in it is either a region needing its marker or an upstream edit that should not be there. And because this check reads lines rather than file names, a formatter run over an already-allowed upstream file fails it — the one guard in the tree that sees an edit *inside* a file the seam table has already approved.

A region that only *removes* upstream code is the same question with no line to answer it on — no addition, so no marker can be carried. That direction has its own assertion in the same test class, and it separates the two shapes: a removal-only region inside a file that survives is refused, while a whole-file deletion is excused — git labels it `deleted file mode`, and the file check is what sanctions it, since the deleted path still has to be an `ALLOWED` one. So deleting an upstream file the fork never hooked fails, and retiring a seam it owns passes.

A fork's *own* deletion keeps its row, and keeps it for good. `base` is `merge-base(HEAD, upstream/master)`, which by construction contains no fork commit, so the deleted path never leaves the diff and dropping the row would fail the file check. The sync table's "deletes a file the fork hooked" row is upstream's deletion instead: that commit lands in `base` once the merge is made, the path leaves the diff, and the row goes with it.

Capnp seams carry the invariant they must not break, since a wrong edit there corrupts recorded data:

    moonpilotState @107 :Custom.MoonpilotState;  # moonpilot seam: do not change @107 or which struct it points to. See AGENTS.md before editing.

### Seams carry intent you cannot infer — ask

A seam is one line, but the decision behind it — why the fork diverged, and whether that divergence is still wanted — is not in the code. Before you delete, restructure, or "clean up" a seam, or fold a fork behavior back into upstream's:

- If the intent is legible from `moonpilot/` and the docs, proceed.
- If it is **not** — the fork changed behavior and you cannot tell whether that was deliberate and still wanted, or which side should win after an upstream rework — **ask the developer** with the question tool. Name the file and line, quote the seam, and give the concrete options (keep fork / take upstream / keep both behind a toggle).

Never silently drop a seam to make a merge or a lint error go away. Deleting fork behavior is the developer's call, not an inference to be made from a clean-looking diff.

## Sync with upstream

Fork work lives on `master`. Merge, never rebase; no force-push.

    git fetch upstream
    git merge upstream/master    # conflicts land on seam lines; `grep -n moonpilot <file>` shows the fork's side
    tools/op.sh build
    SCALE=1 .venv/bin/python3 -c "import moonpilot.engage, moonpilot.procs, moonpilot.ui.settings, moonpilot.ui.settings_mici"
    tools/op.sh lint
    SCALE=1 tools/op.sh test moonpilot

Push with LFS upload skipped: upstream's `lfs.py` installs the Git filter and pre-push hook and stores objects in the `commaai/openpilot-lfs` Hugging Face bucket, which this fork cannot write to. The fork adds no LFS objects of its own — new files arrive from upstream merges and their contents already live in that bucket — so the skip is always correct here. The custom client still honors `GIT_LFS_SKIP_PUSH=1`:

    GIT_LFS_SKIP_PUSH=1 git push origin master

Then bump `COMMA_VERSION`'s upstream part to the new upstream version, leaving the `-moonpilot.<n>` suffix alone. See **Versioning** below. The two forked submodules sync on their own schedule — see **Forked opendbc and panda** — and `git submodule update --init --recursive` after a merge is what puts their recorded commits in place. Push each submodule to its `origin` first (they have no LFS, a plain `git push origin master` is fine), then the superproject with the skip above: a pin whose commit is not on the submodule's default branch is a device that cannot check its tree out.

Build before the import smoke: upstream can add params or replace native bindings without a Python merge conflict, and the old binaries then fail imports. `SCALE=1` skips the PC UI's monitor probe, which otherwise creates a window at import and crashes without a display; actual rendering still needs a display.

### Versioning

`COMMA_VERSION` in `openpilot/common/version.h` carries upstream's version and the fork's own, and the two bump separately:

    #define COMMA_VERSION "0.11.2-moonpilot.1"
    #                          ^        ^        ^
    #                          |        |        └ fork revision: count up per fork release
    #                          |        └ fork marker: never dropped
    #                          └ upstream's version: taken verbatim on merge

- **Merging upstream** moves the upstream part to upstream's new version and leaves the fork revision alone. Upstream's release edits this same line, so the merge conflicts — that conflict is the reminder to do it.
- **Releasing the fork** bumps only the fork revision (`.2`, `.3`, …). It is a plain counter, not semver: it answers "which fork state is this?" and nothing orders by it — the updater works on git commits, not version strings.
- **Keep the shape** `<upstream>-moonpilot.<n>`, with no spaces. `updated.py` composes `"version / branch / commit / date"` and mici's `_split_description` requires exactly four parts split on `" / "`, so a version containing `" / "` silently renders as blank in that panel. `moonpilot/tests/test_version.py` fails if the shape drifts.
- Nothing else has to change when the suffix moves. Upstream already ships the accessor for reading the upstream part alone — `OpenpilotMetadata.short_version` is `version.split('-')[0]` (`openpilot/common/version.py:75`) — and `loggerd`'s own test asserts the logged version equals `get_version()`, so the fork string flows through unchanged.

The fork marker also does **not** exist to disguise the fork as upstream. `OpenpilotMetadata.comma_remote` and the git origin feed upstream's release metrics, and upstream asks forks not to touch them (`openpilot/common/version.py:79`). The suffix is moonpilot's own identity, not a way to look like comma.

### A clean merge is not a working seam

The `import` line is not decoration. Upstream renaming a symbol the fork imports merges without a single conflict and passes lint:

| Check | What it can see |
| --- | --- |
| `git merge` | upstream editing the same lines as a seam — nothing else |
| `moonpilot/tests/test_upstream_touches.py` | **only fork edits.** After a merge, upstream's changes are inside the merge-base, so the guard is blind to them by construction |
| `tools/op.sh lint` (ty) | fork-side mistakes, not upstream renames: renaming `text_item` in `openpilot/system/ui/widgets/list_view.py` still reports *All checks passed* |
| the `import moonpilot…` line | upstream renames/removals the fork depends on — it raises `ImportError` on that same rename |
| `tools/op.sh build` | the params and capnp seams (compiles `params.cc`, regenerates cereal) |
| UI boot test | a panel or brand seam that no longer constructs |

### Scenarios

| Upstream does | Merge | Action |
| --- | --- | --- |
| Rewrites a line a seam sits on — the brand string, `COMMA_VERSION`, the wheel `packages` list, a `PanelType` entry | conflict | take upstream's version on their line, keep the fork's intent on ours, re-add the `# moonpilot` marker |
| Adds rows/lines near a seam — a param, a proc, a settings panel | usually clean | rebuild and re-check. A new settings panel is clean to merge but shifts the fork panel down the tizi sidebar (it sits at y 960–1070 of 1080); re-verify it is not clipped. The mici scroller scrolls, so it absorbs the extra entry |
| Renames or removes a symbol the fork imports | clean | the `import moonpilot…` line fails. Fix `moonpilot/`, never upstream |
| Deletes a file the fork hooked | modify/delete conflict | re-attach the seam at the nearest equivalent point, then drop the dead row from the table above and from `ALLOWED` — upstream's commit reaches the merge base with the merge, so the path leaves the diff then and the row goes with it |
| Renames or restructures the safety layer the fork forked | clean in the superproject | the fork's `opendbc_repo` merge is where it lands, and `moonpilot/engage.py` is what breaks if a symbol it imports is gone. Merge the submodule first, then the superproject |
| Adds its own `AGENTS.md` | add/add conflict | this file stays fork-owned; fold in anything useful from upstream's |
| Wants a reserved struct or param name the fork also uses | conflict | upstream's ids and names win — move the fork to the next free `CustomReservedN`, never the reverse |

Last 2000 upstream commits, per seam file: `pyproject.toml` (391) moves almost weekly, so it conflicts most; `cereal/log.capnp` (31), `common/params_keys.h` (18) and `scripts/lint/lint.sh` (16) are moderate; `process_config.py`, the UI settings panels, `home.py`, `version.h`, `custom.capnp` and `controlsd.py` have moved 2–7 times. A new seam is a permanent recurring conflict surface — add one only when no existing seam reaches; `SConstruct` (320) would be as bad as `pyproject.toml`.

## Working here

- `tools/op.sh build | lint | test [target]` — build, lint, test. `tools/op.sh --help` lists the rest.
- Offline replay claims go through `moonpilot/lab/` — `python -m moonpilot.lab <subcommand>`, `-h` lists them; each submodule registers its own subcommands, and the route sets and CLI argument helpers they share live in `moonpilot/lab/routes.py`. It extracts rlogs from `.cache/moonpilot-logs` into a derived cache, replays them through the fork code as it is now, and prints the metric beside a replay-vs-logged error. Every route is first replayed in the configuration its own `initData` recorded — its `Moonpilot*` params and commit — because a drive that ran older code does not replay as itself under today's settings: before `d8b15bd1b` controlsd counted `MoonpilotPathSmooth`'s τ into the controller delay, so 40d matches only at a delay offset of 0.10 s and 40e at 0.05. Read that error before the metric; a large one is the drive, not the replay. Add a claim as a subcommand in the matching submodule, plus its route set in `moonpilot/lab/routes.py`. The flight harness the replays fly — the planner builder, the fake `SubMaster`, the lead and `CarParams` builders, the maneuver plant's defaults and the point-mass flight — is `moonpilot/tests/harness.py`, shared with the planner tests so neither grows its own. The extracts hold only what the replays read, so keep the rlogs.
- A dev PC without AVX2 (e.g. Celeron N5105) dies with `SIGILL` in the longitudinal MPC: comma's x86 `comma-deps-acados` wheel ships a Haswell-only `libblasfeo.so`. `moonpilot/blasfeo_portable.sh` rebuilds it as portable C from the blasfeo revision the wheel pins and swaps it into the venv and `c_generated_code/`; rerun after any reinstall of that wheel. Device builds (aarch64) are unaffected.
- UI is Python + raylib's `raylib_nb` bindings; tizi (`openpilot/selfdrive/ui/layouts/`) and mici (`openpilot/selfdrive/ui/mici/layouts/`) are separate trees — a fork panel is registered in both. Their model renderer shares the tizi base's fork lead-path implementation, but each render loop still calls its update/draw hooks. Native calls require `rl.Vector2`, not tuples or `MousePos`; stars use `draw_triangle_fan` with perimeter points wound for the renderer.
- Tests run through a unittest loader (`tools/test_runner.py`), so fork tests subclass `unittest.TestCase`.
- Style is enforced by `scripts/lint/lint.sh` and `pyproject.toml` (ruff, ty, codespell); fork code mirrors the conventions of the upstream file it hooks into.
- `scripts/lint/lint.sh` builds its `${ALL_FILES[@]}` checks — codespell, `check_added_large_files`, the shebang checks — from `git ls-files -z openpilot moonpilot`, so **an untracked file escapes them until it is `git add`ed**. `ruff` and `ty` are handed those two directories instead and do see untracked files. A green run therefore means less than it looks like: stage first, then trust it.
- That list stops at `openpilot/` and `moonpilot/`, so `AGENTS.md` — the file every agent obeys — is linted by nothing. `moonpilot/tests/test_agents_md.py` is its only mechanical check, which is the argument for putting anything here that can be checked by a machine into that test rather than trusting the prose.

## Keeping this file true

Every claim here is a statement about code — a mechanism, an ordering, a ceiling — and the next agent acts on it without checking. So this file is part of the change, not documentation written after it: when a change alters a claim, the claim moves in the same commit, and when you add a mechanism you document the part that is surprising, because that is the only part anyone needs.

The failure mode is writing from memory. An earlier revision of this file stated that the manager restarts a process that dies. It does not: `ensure_running` reaps only on the `should_run`-false path, and `start()` no-ops while `self.proc` is set, so a child that exits is gone until the next boot (`openpilot/system/manager/process.py:142-147,166-171,223-238`). The sentence read as an obvious truth and was wrong, and it was wrong in the direction that breaks things — an agent would have built a self-terminating process and watched it die once, silently. Re-read the sentence you are invalidating against the file it describes.

Where a claim is mechanically checkable, pin it with a test rather than trusting the prose. That is already how much of this file is held up — `test_version.py` (the version shape), `test_paths.py` (the fork state roots), `test_upstream_touches.py` (the seam table against `ALLOWED`), `test_deps.py` (the registry agreeing with the lock) — and `test_agents_md.py` extends the same pattern to the fork paths named here — and to the two submodule context files, which must exist, must import this file, and must stay short enough to be pointers rather than a second copy — so a rename, a deletion, or a paste that misses this file fails the suite instead of misleading the next reader.
