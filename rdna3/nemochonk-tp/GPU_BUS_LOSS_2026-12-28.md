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
