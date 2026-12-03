# Test rig

The test rig (hostname `ai`) is the machine deepnado is developed and trained on. It is a consumer
desktop board carrying six Pascal GPUs. It can train the full 2013–2022 configuration in about two
hours, but only with the GPU power caps below: at stock power limits it hard-locked in the middle of
a full run.

## Inventory

| Component | Detail |
| --- | --- |
| Motherboard | MSI Z270-A PRO (MS-7A71) |
| CPU | Intel Core i7-7700K: 4 cores, 8 threads, 4.2 GHz (4.5 GHz turbo) |
| RAM | 64 GB |
| Swap | 8 GB swap file (`/swap.img`) |
| Storage | 1 TB Crucial P3 NVMe SSD (`nvme0n1`); the root filesystem holds the TorNet data, the sample cache and checkpoints |
| GPUs | 4 × NVIDIA GeForce GTX 1080 (8 GB) and 2 × GTX 1070 (8 GB), Pascal, compute capability 6.1 |
| GPU links | PCIe gen 3, **x1** per GPU (the cards support x16) |
| Power supply | 1300 W (model not recorded) |
| OS | Ubuntu 24.04.5 LTS, kernel 7.0.0-44-generic |
| NVIDIA driver | 580.178.04 (supports CUDA 13.0) |
| PyTorch | 2.7.1 + CUDA 12.6, cuDNN 9.5. Pinned: newer builds drop compute capability 6.1 |

| GPU index | Model | PCI bus | Default power limit | Capped limit |
| --- | --- | --- | --- | --- |
| 0 | GTX 1080 | 01:00.0 | 180 W | 150 W |
| 1 | GTX 1080 | 03:00.0 | 180 W | 150 W |
| 2 | GTX 1080 | 06:00.0 | 180 W | 150 W |
| 3 | GTX 1080 | 07:00.0 | 180 W | 150 W |
| 4 | GTX 1070 | 08:00.0 | 151 W | 130 W |
| 5 | GTX 1070 | 09:00.0 | 151 W | 130 W |

The x1 links mean each GPU is attached through a riser, which is typical when a desktop board carries
this many cards. Training is unaffected in practice: one batch is ~25 MB, and DDP's per-step gradient
exchange (~32 MB of float32 weights) is small next to the compute time.

```mermaid
flowchart TB
    PSU["1300 W power supply"]
    subgraph board["MSI Z270-A PRO"]
        CPU["i7-7700K<br/>8 threads<br/>DataLoader workers"]
        RAM["64 GB RAM<br/>+ 8 GB swap"]
        NVME[("1 TB NVMe<br/>data, cache, checkpoints")]
    end
    subgraph gpus["6 GPUs, each on a PCIe gen3 x1 link"]
        G0["0: GTX 1080"]
        G1["1: GTX 1080"]
        G2["2: GTX 1080"]
        G3["3: GTX 1080"]
        G4["4: GTX 1070"]
        G5["5: GTX 1070"]
    end
    PSU --> board
    PSU --> gpus
    CPU --- RAM
    CPU --- NVME
    CPU -- "PCIe x1 each" --- gpus
```

## Power

### Why the GPUs are capped

Six GPUs at stock limits can together ask for more than the power supply delivers in short bursts.

- **Budget at stock limits.** 4 × 180 W + 2 × 151 W = 1,022 W for the GPUs, plus about 150–250 W for
  the CPU, board, drives and fans. That is roughly 1.2–1.3 kW against a 1,300 W supply.
- **Average draw is low; peaks are not.** During a full run the GPUs average about 500 W in total,
  but each card briefly overshoots its limit (up to 249 W on a 180 W card). When several spike at
  once, the total jumps. A power supply's over-current and over-power protection reacts to
  millisecond spikes, not averages, and when it trips the machine switches off instantly.
- **What happened.** On 2026-11-30 the first full run (15 epochs, all 6 GPUs) hard-locked during
  epoch 14, after 1 h 45 min at full load. The system log just stops at 14:20 with no error, panic,
  out-of-memory kill or GPU fault, and SSH froze. That is the signature of a power cut, not a software
  crash. GPU and CPU temperatures were normal.

Measured total GPU power on the rerun (2-second readings from `scripts/gpu_telemetry.sh`, which
average over each interval, so the true spikes are higher):

| | Stock limits (first 29 min) | Capped (remaining 88 min) |
| --- | --- | --- |
| Average | 485 W | 445 W |
| Highest 2-second reading | 1,099 W | 985 W |
| Readings above 900 W | 68 | 18 |
| Training speed | 1.96 it/s, ~7.4 min/epoch | same |

With the caps, the rerun completed all 15 epochs and the test pass (15:17 to 17:10). The cap cut
the peaks sharply at no measurable cost in speed, because the cards average well below
it and it only bites during spikes. If the rig still locks up under the cap, lower it further (for
example 130 W on the 1080s and 115 W on the 1070s).

The 30-epoch run that followed (2026-11-30, 19:46 to 23:31, caps on the whole time) also finished
without a lock-up. Its 10-second readings averaged 513 W of total GPU power, with a highest reading
of 973 W and 14 readings above 900 W. Single cards still read up to 213 W (1080, 150 W cap) and
179 W (1070, 130 W cap), and GPU temperatures peaked at 66 °C.

### Applying the caps

```bash
sudo nvidia-smi -i 0,1,2,3 -pl 150 && sudo nvidia-smi -i 4,5 -pl 130
nvidia-smi --query-gpu=index,power.limit --format=csv     # check
```

- **Apply them before any multi-GPU run.** Single-GPU and short runs don't need them.
- **They reset on reboot.** Check `power.limit` after every boot. They are not yet applied
  automatically.
- **"Persistence mode is disabled" warnings can be ignored.** The `nvidia-persistenced` service is
  running and keeps the driver loaded, so the limits hold until reboot.
- Changing the cap during a run is safe. It changes clock speeds, not results.

### Hardware checks

Things that make power spikes more likely to trip the supply, not yet inspected on this rig:

- Each GPU should have its own PCIe power cable from the supply, not one daisy-chained cable feeding
  two plugs.
- Riser boards powered from SATA or Molex connectors carry up to 75 W each through connectors not
  rated for it. Six-pin PCIe power to the risers is safer.
- If the supply has a single-/multi-rail switch, single-rail avoids tripping one rail's lower
  current limit.

## Thermals

During a full run with the caps:

| Sensor | Typical | Peak seen |
| --- | --- | --- |
| GPUs | 63–66 °C | 68 °C |
| CPU package | 75–80 °C | 81 °C |
| NVMe | 31–35 °C | 35 °C |

All are within limits. Heat was ruled out as the cause of the crash.

## Memory and swap

The sample cache for all years is 142 GB, more than twice the RAM. Every epoch streams it through
the Linux page cache, which fills RAM. The kernel then moves the training processes' own memory
(about 1.1 GB per GPU process) to swap, and swap stays 100% full for the whole run, with several
hundred page faults per second that must read from disk.

Training survives this (it did for 13 epochs before the crash), but it can make the machine slow to
respond, for example over SSH. Lowering the kernel's preference for swapping helps:

```bash
sudo sysctl vm.swappiness=10     # default 60; resets on reboot
```

This is not applied yet.

## Disk

On 2026-12-03, 511 GB of 915 GB is free. The sample cache uses 142 GB and the extracted TorNet
data (`/opt/tornet_data`) 153 GB. The original download tarballs (142 GB) were removed that day to
make room for the temporal cache; a copy is kept on another machine. Each checkpoint is ~97 MB. Direct reads from the cache run at
3.0 GB/s. The network link to mnemosyne is 1 GbE (~110 MB/s).

The temporal model needs more space and loads the CPU harder; what this rig can and can't do for
it is in [Temporal model: hardware fit](../temporal_model/05-hardware-fit.md).

## Monitoring a run

Start the telemetry before a long run, so if the rig goes down the last readings survive on disk:

```bash
scripts/gpu_telemetry.sh 2           # every 2 s → logs/telemetry/gpu-*.csv and system-*.csv
scripts/run_detached.sh v1 deepnado -v -c config/versions/v1_48filters_lr3e-4_12ep.json
scripts/gpu_telemetry.sh stop        # afterwards
```

After an unexpected reboot, compare the last rows of the telemetry files with the end of the
previous boot's system log (`journalctl -b -1 -n 50`) and with sysstat's 10-minute history
(`sar -S -f /var/log/sysstat/saDD` for swap, `sar -B` for paging). See also
[Operations](../06-operations.md#long-runs).

## Open items

| Item | Status |
| --- | --- |
| Apply the power caps automatically at boot (systemd service) | Not done; apply by hand after each boot |
| Lower `vm.swappiness` permanently (`/etc/sysctl.d/`) | Not done |
| Inspect GPU power cabling and riser power | Not done |
| Record the power supply's make and model | Not recorded |
