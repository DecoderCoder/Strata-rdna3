# Dual RX 7900 XTX bus losses, 2026-12-28

The driver selected the first board's VBIOS data for both GPUs. This is a
confirmed initialization problem. Its role in the later PCI failures remains
unproven, especially for PowerColor, which lost contact more often.

## Evidence

The host ran a Threadripper 3970X on a TRX40 AORUS PRO WIFI (F7g).
The operator reports a be quiet! 1200 W PSU. No rail or transient measurements
were available. Both GPUs reported PCI ID `1002:744c`. Use the PCI subsystem
ID to track the board across slot changes. DRM card numbers changed across boots.

| PCI address on Dec 28 | Subsystem | Board | First losses by boot |
| --- | --- | --- | ---: |
| `0000:23:00.0` | `148c:2422` | PowerColor | 11 |
| `0000:4a:00.0` | `1da2:e471` | Sapphire NITRO+ Vapor-X | 5 |

Of 61 retained kernel journals from Dec 2–28 through 17:30 UTC, 57 showed
both boards. Sixteen of those recorded a bus loss. Count only the first
`device lost from bus` per boot because subsequent polling repeats the error.
Three short boots on Dec 24 showed Sapphire alone, possibly due to manual
removal. One other boot lacked the pair. Neither group is a stability test.

| First loss (UTC) | Board | First SDMA timeout (UTC, same day) |
| --- | --- | --- |
| Dec 27 17:44:59 | PowerColor | 19:33:49 |
| Dec 27 19:44:02 | Sapphire | 19:47:36 |
| Dec 27 21:58:16 | PowerColor | 21:59:20 |
| Dec 28 12:22:25 | PowerColor | 16:52:01 |

The latest loss predates the first SDMA timeout by 4 h 29 min 36 s.
The SMU returned all ones at first detection. The installed driver's
`amdgpu.h` lines 1370–1373 log the loss when a PCI configuration read fails
or returns an error value. Recovery then failed with `-19` (ENODEV).
This sequence cannot identify which component caused the loss. No preceding
PCIe AER or thermal shutdown messages were found for these four events.
There was no continuous power and temperature trace at the time of failure.

The previous journal ended during shutdown at 17:09:52 UTC. The next started
at 17:23:46 UTC. Both links then reported 16 GT/s x16, with zero AER counts
on their separate root ports. The new counters do not cover the previous boot.
Both voltage offsets were 0 mV and the caps matched defaults (303 and 339 W).

## Why check the driver first

On kernel `7.0.0-48-generic`, the loaded AMDGPU DKMS module reported
`7.2.3.31700000`. Its source in `amd/amdgpu/amdgpu_bios.c` lines 446–519
accepts a mismatched bus if the PCI vendor, device, slot and function match,
then stops at the first valid image. Both devices are at slot 00, function 0.

All 57 dual-board boots logged a VFCT bus mismatch for Sapphire. The table
bus was 35 (0x23) and the runtime bus was 74 (0x4a) on the latest boot.
Both boards reported `113-APM6238-100` on 38 boots and `113-EXT84765-001`
on 19. Sapphire alone reported `113-4E4710U-T96` on all three Dec 24 boots.
This describes the driver's in-memory image selection. There is no evidence
that the card ROM was overwritten. See the [AMD driver's proposed VFCT fix](https://lists.openwall.net/linux-kernel/2026/10/20/166).

## Next controlled checks

1. Test a driver with verified PCI bus matching in a maintenance window.
   DKMS installed the same version on both available kernels (-44 and -48).
   Verify the loaded module, distinct board images and correct bus selection
   before resuming long runs. No GPU flashing is needed for this check.
2. Keep clocks and power limits at defaults. Record hotspot, memory temperature,
   fan speed, power and PCIe errors with UTC timestamps through idle, load and
   return to idle. Stop on the first loss. Keep the kernel journal.
3. If failures persist, compare each board in the same known-good slot, then
   compare slots and power feeds separately. Track subsystem IDs. Failure
   following a board implicates that board, while failure staying with a slot
   points to the PCIe path. Test Gen3 separately to check link sensitivity.
   Failure only with both boards warrants checking shared power and cooling.

Use these read-only checks after each boot.

```sh
lspci -Dnnv | grep -EA2 'VGA compatible|Display controller'
modinfo -n amdgpu
cat /sys/module/amdgpu/version 2>/dev/null || uname -r
journalctl -k -b --utc -o short-iso --no-pager \
  -g 'VFCT|ATOM BIOS|device lost from bus|ring .*timeout|GPU Recovery Failed|PCIe Bus Error|DPC: containment event' | head -40
```

## Uptime and Ubuntu package follow-up

For the same 61 journals, the kernel monotonic timestamp of the first loss
was below eight hours in 12 of 16 affected boots. Four first losses occurred
later, at 09:17:49 and 09:12:32 on Sapphire (Dec 7 and 12), then 33:52:32
and 14:18:57 on PowerColor (Dec 27 and 28). Five other journals spanned over
eight hours without a recorded loss. On Dec 27 the 33-hour case was followed
by failures at 00:08:36 and 02:07:19 in subsequent boots. This clock measures
kernel uptime. It cannot establish time since a cold power cycle, GPU load
duration or Strata runtime. Log these separately during validation.

Ubuntu 26.04.1 offered linux-generic 7.0.0-56.56 on Dec 28. The installed
AMDGPU DKMS source sets `AUTOINSTALL="yes"`, so a new kernel can pick up
the same driver. The stock amd64 amdgpu.ko.zst in linux-modules-7.0.0-56-generic
still contains the VFCT bus mismatch and identity matching message. The
package SHA-256 matched the server's APT metadata
(`2434e3476eb8f77d37905fd3faddf87026507e4a66aa3e04d12ddccf2e3d34ae`).
This was a static string check only. Verify the [upstream fix 678d0b30f9](https://upd.dev/kernel/linux/commit/678d0b30f930b4870a2a36eb358fab67f1f1bffc)
or equivalent logic in the driver that will actually load before relying on
an upgrade. The candidate kernel was never installed or booted in this check.

## Trial prepared on Dec 28, 2026

The active Ubuntu 7.0.0-48 headers lack the PCI bridge history needed by
the full upstream change. The trial uses [strict bus matching](https://www.mail-archive.com/amd-gfx@lists.freedesktop.org/msg153542.html)
on this host. It rejects a VFCT entry from the other GPU. The search can
continue to a later entry or use the existing VBIOS fallback. PCI bus
renumbering could prevent a valid VFCT match. No card ROM is written.

The server bundle is in `Z:\AI\vfct-20261228`. It targets only AMDGPU
7.2.3-2428518.26.04 on 7.0.0-48-generic. Keep 7.0.0-44 as the fallback.
Do not reuse this binary with other kernels. DKMS rebuilds can replace it.
The candidate is unsigned. Secure Boot and mandatory module signature
enforcement were off at preparation time.

| File | SHA-256 |
| --- | --- |
| vfct.patch | `db5ad8fb3e7ad6b18ac224026471f6b6b2731cd55fb2d7d2b0fa9adca07c59a5` |
| amdgpu.ko.zst | `a5a31315d9c073c1e9df59658037080a856bb6bb4cd84c27969b0e09d3ec43df` |
| trial.sh | `8112e7194348f7c4ac44357e4c3c2f4e33a4d213b2aa1d1325d9c9982006c3e1` |

A temporary unprivileged build passed all eight matcher cases. Version,
vermagic, dependencies, all 1,197 imported symbol versions and exports
matched the installed driver. The warning list matched the earlier DKMS
build. The installer preflight passed. A temporary file simulation tested
replacement, rollback and recovery after a simulated mkinitramfs error.
Real initramfs creation, boot and sustained GPU use still require validation.

In the bundle directory on the Linux host, verify the script hash before
administrative use. `bash trial.sh check` is read-only. During maintenance,
`sudo bash trial.sh install` saves the old driver and initramfs under
`/var/backups/amdgpu-vfct-7.0.0-48-generic` and stages the change for reboot.
Reboot only after successful installation, with console access available.
The script does not restart the host. If boot fails, select the -44 kernel
from GRUB. To restore the saved -48 files, verify the script again, run
`sudo bash trial.sh rollback` and reboot after success.

After boot check `/sys/module/amdgpu/srcversion` for
`F7075501F3E1157C040AC50`, both PCI devices, their VBIOS strings and ROCm
enumeration. The original source version is `E2D5B1AADC9CCDF8C90B651`.
Stop if either board is missing or the images still match. Verify sustained
operation through idle and load transitions before attributing the losses
to VFCT.

## First reboot check, Dec 28 at 18:54 UTC

The sudo journal shows an install attempt at 18:38:40 UTC. Its session
closed after 0.58 seconds, before the reboot command at 18:38:46. No
trial backup directory exists. The module and initramfs metadata still
date to Dec 9 and 11. The installer did not reach the replacement step.
The journal did not capture the script's terminal output.

The boot starting at 18:39:44 used the original driver. Both the installed
and running modules reported `E2D5B1AADC9CCDF8C90B651`. Sapphire logged the
same VFCT mismatch and both cards reported `113-APM6238-100`. The two
render nodes were open in the same compute process. No new bus loss,
SDMA timeout or GPU recovery failure appeared during the first 14 minutes.
This boot provides no evidence about the effectiveness of the candidate.

The bundle hashes and the nonprivileged check passed. At the next planned
maintenance window, capture the full installation output and exit status.
Before rebooting, verify that `modinfo -F srcversion amdgpu` on disk reports
`F7075501F3E1157C040AC50`. The running module should change only after reboot.

## Dec 29 recurrence on the original driver

The same boot (2512a8de) first logged a PowerColor bus loss at 14:11:15 UTC
(15:11:15 Berlin), 70,302.85 seconds into the boot. The original AMDGPU
source version was still loaded. The first reset returned -19 at 14:15:54,
followed by an SDMA timeout at 14:17:01 and failed recovery at 14:17:02.
At 15:42 UTC 16 TTM workers were in uninterruptible sleep. A blocked worker
trace showed a DMA fence wait in buffer deletion.

PCI configuration reads after the failed recovery gave the following
vendor and device IDs. A second read confirmed the split. These are live
configuration bytes, distinct from the identifiers cached at discovery.

| Level | PowerColor path | Sapphire path |
| --- | --- | --- |
| Root port | 20:03.1 1022:1483 | 40:03.1 1022:1483 |
| Upstream bridge | 21:00.0 ffff:ffff | 48:00.0 1002:1478 |
| Downstream bridge | 22:00.0 ffff:ffff | 49:00.0 1002:1479 |
| GPU | 23:00.0 ffff:ffff | 4a:00.0 1002:744c |

Both root ports still reported 16 GT/s x16, zero AER counts, bridge control
0x0012 and their expected bus ranges. [Linux PCI recovery documentation](https://docs.kernel.org/PCI/pci-error-recovery.html)
describes all-ones reads on inaccessible devices. The first inaccessible
device on the PowerColor branch was its upstream bridge. There is no
configuration snapshot from before the failed reset. The observations
cannot establish what first went wrong or exclude power, signaling,
platform or driver faults. No temperature or supply trace covered the loss.

Prioritize isolating the board and its PCIe path. With power disconnected,
check seating and power feeds. Compare one board at a time in the same slot
and track subsystem IDs. If the problem follows the slot, test a lower link
generation independently. A short run is insufficient given this delay.
Keep the VFCT change a separate experiment.

## Dec 29 trial installation, 16:24 UTC

After the power cycle, both cards returned at 16 GT/s x16. The boot at
16:14 UTC still showed the VFCT mismatch. At 16:22 the trial installer
completed on kernel 7.0.0-48-generic. A fresh extraction of its initramfs
contained exactly one amdgpu module, byte-identical to the installed
candidate. The original module and initramfs backup passed their checksum
checks. Kernel 7.0.0-44-generic retained the original AMDGPU version.

The installer used at 16:22 had SHA-256
`ab81b484b862a1e7b4c636f6be3b2296344142c2f80751a14bad4a28ea01253f`.
Its restrictive umask made the host depmod indexes readable only by root.
Rebuilding these indexes with umask 022 restored unprivileged lookups.
The bundle hash table and Windows launcher now refer to the corrected
script, which sets that mask locally for depmod on both install and rollback.
The backup directory remains private.

The journal recorded `VFCT-STAGED-OK` and `VFCT-BACKUP-INDEX-OK`.
At the last check, the running source version was still the original
`E2D5B1AADC9CCDF8C90B651`. On the next boot verify the candidate
`F7075501F3E1157C040AC50`, both boards' VBIOS images, and ROCm operation.
Long-run stability remains untested.
