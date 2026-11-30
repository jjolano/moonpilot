---
name: moonpilot-device-deploy
description: Gets moonpilot onto the comma 3X and proves it landed — reaching the device, pushing the superproject and the forked submodules, updating or replacing /data/openpilot, and verifying tree, params, processes and remote access afterwards. Use when the user says deploy, push to the device, update the car, put this on the 3X, switch the device off another fork, or reinstall a wedged checkout; when ssh to the device stopped working after an IP or hostname change; or when they want the deployed state checked. Not for diagnosing a device that boots but misbehaves (moonpilot-device-debug), the PC build/test loop (moonpilot-develop), or drive logs and routes (moonpilot-log-analysis).
---

# Deploying to the device

## Reach it

```bash
ssh moonpilot            # tailnet 100.94.10.12 — verified, use this first
ssh moonpilot-home       # 10.0.1.205   } private LAN, DHCP: both are examples,
ssh moonpilot-hotspot    # 172.20.10.10 } not facts about where it is now
ssh moonpilot-mdns       # comma-487ad0.local, same LAN only
tailscale status | grep moonpilot   # shows the node's current direct path, i.e. its live LAN IP
```

The tailnet node is **`moonpilot`**; the device's own `hostname` is still `comma-487ad0`, so
anything addressing the tailnet as `comma-487ad0` is stale — the fork's tailscaled renamed it.
Only `ssh moonpilot` is verified from this container, which is on neither private LAN and has no
mDNS resolver: `moonpilot-hotspot` times out and `moonpilot-mdns` fails to resolve *here*, which
says nothing about a host that is on the LAN. Out of band: `docs/how-to/connect-to-comma.md` and
`tools/op.sh som-debug` both point at `panda/scripts/som_debug.sh`, which does not exist at this
panda pin (upstream deleted it in panda `8b5d328f`, "remove UART"). Treat the OBD-C serial console
as gone. With no network, what is left is ADB (enabled in device settings) or re-provisioning.

## Push the submodules too

The device resolves `.gitmodules`' relative URLs against its own origin and fetches the default
refspec, so a superproject pin whose commit was never pushed to the fork submodule's remote — or
sits on a side branch (AGENTS.md, *Forked opendbc and panda*) — makes `git submodule update` fail
on the device. This has bitten `opendbc_repo` once already.

```bash
for s in panda opendbc_repo; do
  git -C $s merge-base --is-ancestor "$(git -C $s rev-parse HEAD)" origin/master \
    && echo "$s pushed" || echo "$s UNPUSHED"
done
git -C opendbc_repo push origin master   # fix, then push the superproject
GIT_LFS_SKIP_PUSH=1 git push origin master  # LFS points at comma's HF, auth-walled; see AGENTS.md
```

Submodules have no LFS, so their pushes need no skip. The superproject does: `.lfsconfig` sends
`pushurl` to `https://huggingface.co/commaai/openpilot-lfs.git/info/lfs`, and `tools/op.sh setup`
reinstalls the pre-push hook that calls it on every setup — a bare `git push` fails asking for HF
credentials that this PC does not have. The fork contributes no LFS objects (new large files arrive
from upstream merges and already live on that store), so `GIT_LFS_SKIP_PUSH=1` — what upstream's
release scripts use — is always the right answer, not a workaround.

## Update an already-deployed device

Only offroad. Require `IsOffroad` to read `1` first — manager writes it (`manager.py`); this tree has
no `IsOnroad` param, so a missing or empty value is not evidence of anything:

```bash
ssh moonpilot 'test "$(cat /data/params/d/IsOffroad 2>/dev/null)" = 1' && echo offroad || echo "NOT offroad: stop"
```

Then, in this order: fetch, flash AGNOS if it moves, check out, gate, reboot.

```bash
SHA=$(git rev-parse HEAD)
ssh moonpilot "cd /data/openpilot && git fetch origin && git cat-file -e $SHA^{commit}" || echo "sha not on the device: push first"
```

**1. AGNOS, only if it moves** — compare `git show $SHA:launch_env.sh | grep AGNOS_VERSION=` with
`ssh moonpilot cat /VERSION`:

```bash
ssh moonpilot "cd /data/openpilot || exit 1
  git show $SHA:openpilot/common/hardware/comma/agnos.py > /tmp/agnos.py
  git show $SHA:openpilot/common/hardware/comma/agnos.json > /tmp/agnos.json
  setsid nohup python3 /tmp/agnos.py /tmp/agnos.json > /tmp/moonpilot-agnos.log 2>&1 < /dev/null &"
ssh moonpilot 'tail -2 /tmp/moonpilot-agnos.log'   # repeat until `AGNOS ready on slot N`
```

**2. Check out:**

```bash
ssh moonpilot "cd /data/openpilot || exit 1
  setsid nohup sh -c 'git reset --hard $SHA && git submodule sync --recursive \
    && git submodule update --init --recursive && rm -f .overlay_init && echo deployed' \
    > /tmp/moonpilot-deploy.log 2>&1 < /dev/null &"
ssh moonpilot 'tail -2 /tmp/moonpilot-deploy.log'   # repeat until it reads `deployed`
```

**3. Gate, then reboot.** `device-status.sh` (see **Verify**) must show `head` at `$SHA`, `dirty 0`
and `lfs pointers 0`; check `IsOffroad` again, then `ssh moonpilot 'sudo reboot'`.

Each remote command keeps `cd … || exit 1` on its own line: in `cd … && setsid … &` the `&`
backgrounds the whole list, the subshell holds the session's output, and ssh waits for it.

Run the checkout detached, never inside the ssh session. `reset --hard` downloads every changed LFS
object through `.git/lfs.py` while it writes the tree and moves `HEAD` last; an upstream model is
hundreds of MB over the car's link, and a session that drops mid-download kills git with `HEAD` still
old and the working tree half new. The manager runs that mix on the next drive: on route `000004ec`
`modeld`, `controlsd`, `plannerd` and `soundd` died on start and the car showed *LKAS Fault*. The
state reads as an unchanged `HEAD` with `git status --porcelain --untracked-files=no` non-empty;
`git reset --hard HEAD`, detached the same way, puts the old tree back. The tree is mixed for the
whole download either way, so the car stays parked until the reboot.

`deployed` does not mean the models arrived. When a download fails, `lfs.py` leaves the pointer in
the file, prints `leaving the pointer`, and exits 0, and `git status` reads clean over it — the
restore after `000004ec` did exactly that to the 767 MB driving model on a DNS drop. Hence the
`lfs pointers 0` gate; anything else is `python3 .git/lfs.py pull` in `/data/openpilot`, detached
the same way.

Step 1 reads the `common/` manifest: `openpilot/system/hardware/comma/agnos.json` is a symlink, and
`git show` on it prints the link target. An empty `$SHA` is the other trap — `git show :path` reads
the device's index, the old tree's manifest, and flashes the AGNOS it already runs. With no flag,
`agnos.py` only writes the inactive slot and marks it unbootable (`agnos.py:226-252`); boot's
`--verify` is what swaps it in, so an abandoned deploy leaves the running AGNOS alone. The
20.5 → 20.6 flash on `69ceaf1be` went this way and booted with no touch.

Step 2 is `op_switch` (`tools/op.sh:373-402`) minus the branch checkout and the `clean -df`, which
would delete `/data/openpilot` scratch you may still want. Three boot-time facts make it work:

- `.overlay_init` absent means the launcher skips overlay-update activation
  (`launch_chffrplus.sh:48`), so the updater cannot swap a staged tree over a hand-deployed one.
- `prebuilt` absent means the launcher runs `build.py` itself (`launch_chffrplus.sh:97`). Let it.
  A hand-run `build.py` dies `No module named 'opendbc'` without the package symlinks the launcher
  makes first (`launch_chffrplus.sh:81-85`).
- If the tree's `launch_env.sh` `AGNOS_VERSION` differs from `/VERSION`, launch runs
  `agnos.py --verify` (`launch_chffrplus.sh:16-24`). A spare slot that already holds that AGNOS is
  swapped in and rebooted with no interaction — step 1's job. Otherwise launch loops the on-screen
  updater, which waits on its **Install** button (`openpilot/system/ui/tici_updater.py:39,50`), and
  since the manager has not started, neither has `tailscaled`: the car is off the tailnet until
  someone taps.

## Replace the checkout (other fork, or wedged tree)

```bash
ssh moonpilot 'rm -rf /data/openpilot && git clone https://github.com/jjolano/moonpilot.git /data/openpilot \
  && cd /data/openpilot && git submodule update --init --recursive'
ssh moonpilot 'sudo reboot'
```

Clone over **https**, never the `git@github.com:` URL this PC pushes with: the device has no GitHub
SSH key, and the relative submodule URLs inherit the origin's scheme. Budget the space — the
checkout plus its build is 2.4 G today against 8.9 G free on `/data` (89 G total), and a fork whose
`launch_env.sh` pins a newer AGNOS than `/VERSION` spends the first boot flashing it.

## Verify

```bash
bash .agents/skills/moonpilot-device-deploy/scripts/device-status.sh [ssh-target]
```

Pass: `head` is the sha you deployed, tracking `origin/master`, `dirty 0`, `lfs pointers 0`; every submodule at its
recorded pin with 0 dirty files; `agnos` equal to what `launch_env` wants; the process block present
at all (it needs a live `managerState`, so it proves the manager is up) with `ui` in the running
list. Read that block carefully: manager fills `running` and `shouldBeRunning` only for a process it
has already spawned (`openpilot/system/manager/process.py:121-129`), so a never-started row — every
`DaemonProcess`, e.g. `manage_athenad` — reports both false and is not a fault. `shouldBeRunning but
stopped` means the manager holds a process object that is not alive and will not be restarted before
a reboot (`start()` returns early while `self.proc` is set) — but that is also what a **deliberate**
exit looks like, and this device has one: `DisableUpdates=1` makes `updated` log and `exit(0)`
(`openpilot/system/updated/updated.py:418`), so its row sits there permanently and is not a
regression. Anything failing these is `moonpilot-device-debug`'s problem, not a redeploy.

## Keep remote access across the deploy

`MoonpilotTailscale` defaults **off** (`moonpilot/params_keys.h:16`), so deploying over an install
whose tailscale came from anywhere else silently ends remote access at the reboot. Before rebooting,
turn the param on and copy the outgoing daemon's state file to
`/data/moonpilot/tailscale/tailscaled.state` (root-owned, mode 600) — that file carries the node
identity, so the tailnet name and IP survive. The fork's supervisor installs its own pinned client
and restarts the daemon from there; the mechanism is `moonpilot/tailscale.py` and AGENTS.md,
`moonpilot/docs/tailscale.md`. `device-status.sh` prints the state file and
`MoonpilotTailscaleStatus`, which is how you confirm it reconnected.
