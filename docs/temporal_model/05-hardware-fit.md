# 5. Hardware fit

Can the [test rig](../hardware/test-rig.md) (i7-7700K, 64 GB RAM, 4 × GTX 1080 + 2 × GTX 1070 on
PCIe x1 risers, 1 TB NVMe, 1 GbE) train the temporal model **without buying anything**? Short
answer: yes, with three no-cost changes: free disk by removing the redundant download tarballs
(done 2026-12-03), do the input preprocessing on the GPUs, and use gradient accumulation for the heavier arms.
Expect early fusion to take about as long as v4, the other convolutional arms 2–2.5× as long, and
the CNN + transformer ~4×.

Measured 2026-12-03 unless marked as an estimate.

## Where today's time goes

v4 (1 frame) runs 811 steps per epoch at 2.28 steps/s, **438 ms per step**, across 6 GPUs with 32
samples each. Its model alone takes **189 ms** per step on a GTX 1070 (the slower card; DDP waits for
the slowest). So about **250 ms of every step is not model compute**: the gradient exchange between
GPUs over x1 links, copying the batch to each GPU over its x1 link, and waiting for the loader. GPU
telemetry shows ~90–97% "utilization", but that counter also counts communication kernels.

That fixed overhead is good news for temporal models: it doesn't grow with T, so a model that does
more compute per step is slowed by less than its compute ratio.

## GPUs: compute

Measured on one GPU with random inputs (forward + backward + AdamW, `cudnn.benchmark` on), per GPU:

| Model | GTX 1080 ms/step | GTX 1070 ms/step | Peak GPU memory |
| --- | --- | --- | --- |
| Baseline, 1 frame, batch 32 | 159 | 189 | 3.05 GiB |
| Early fusion, 2 frames, batch 32 | — | 197 | 2.0 GiB |
| Early fusion, 4 frames, batch 32 | 180 | 208 | 3.06 GiB |
| Late fusion after block 2, 4 frames, batch 32 | — | 538 | 7.56 GiB |
| Late fusion after block 3, 4 frames, batch 32 | 596 | — | 7.56 GiB |
| Late fusion after block 3, 4 frames, batch 16 | 283 | 323 | 5.02 GiB |
| CNN + transformer (full attention), 4 frames, batch 16 | — | 749 | 5.29 GiB |
| CNN + transformer (divided attention), 4 frames, batch 16 | — | 645 | 4.95 GiB |

- Early fusion costs ~10% more compute. Late fusion ~3–3.4×. (2+1)D and ConvLSTM are estimated at
  2.7–3× from operation counts (not yet measured). The CNN + transformer arm is ~2.3× late fusion,
  ~8× the baseline: Pascal has no tensor cores, so its attention and transformer layers are slow
  here (measured 2026-12-03).
- **Mixed precision won't help.** Pascal cards run float16 *math* at a fraction of float32 speed
  (1/64 on the GTX 1080), so automatic mixed precision would slow training down. float16 *storage*
  (cache, loader, PCIe transfer) is fine and is used.

## GPU memory

Late fusion runs block 1 on four times as many images, and block 1's full-resolution activations
dominate memory, so batch 32 peaks at 7.56 GiB of the cards' 8 GiB. That leaves no room for DDP's
gradient buffers, the CUDA context and fragmentation: it will run out of memory or come close.

Two no-cost options:

1. **Gradient accumulation (chosen):** `batch_size: 16`, `accumulate_grad_batches: 2`. Peak 5.02 GiB,
   the same 32 samples per GPU per update, ~8% slower than batch 32 would be.
2. **Activation checkpointing** of block 1: recompute its activations during backpropagation
   instead of storing them. Keeps batch 32, costs ~20% more compute. Fallback if accumulation
   misbehaves with BatchNorm.

(2+1)D, ConvLSTM and the CNN + transformer run block 1 per frame too and need the same treatment
(the transformer adds little memory at 1,800 tokens: 5.29 vs. 5.02 GiB at batch 16). Early fusion's memory
doesn't change.

## Run-time estimates

Per-step time ≈ 250 ms fixed overhead + ~50 ms of extra input transfer at 4 frames + the model's
compute on a GTX 1070. Full run = 12 epochs + validation + test, scaled from v4's 1 h 25.
Estimates are ±25% until Phase 0 measures a real epoch.

| Arm | Est. ms/step | × v4 | Est. full run |
| --- | --- | --- | --- |
| v4 baseline (measured) | 438 | 1.0 | 1 h 25 |
| Early fusion, 2 frames | ~470 | 1.07 | ~1 h 30 |
| Early fusion, 4 frames (± difference channels) | ~510–550 | 1.15–1.25 | ~1 h 40 – 1 h 50 |
| Late fusion after block 2 (batch 16 × 2) | ~860 | ~2.0 | ~2 h 50 |
| Late fusion after block 3 (batch 16 × 2) | ~950 | ~2.2 | ~3 h 05 |
| (2+1)D / ConvLSTM (estimated compute) | ~900–1,100 | 2.0–2.5 | ~3 h – 3 h 30 |
| CNN + transformer, full attention (batch 16 × 2) | ~1,800 | ~4.1 | ~5 h 50 |

**The whole [experiment plan](06-experiment-plan.md)** (~30 runs including seeds): about 55–100
rig-hours, so 3–4 days of back-to-back running, or one to two weeks alongside other use. The upper
end is the case where the CNN + transformer wins and its 5 seeds (~29 h) are run. At ~0.7 kW for
the machine that is roughly 40–70 kWh of electricity.

These estimates assume the CPU and disk keep up, which the next sections check.

## CPU: the likeliest bottleneck

The i7-7700K has 4 cores, 8 threads. During v4 it averaged a load of **16 (95th percentile 21)**:
6 training processes plus 24 loader workers (`nworkers: 4` per GPU) on 8 threads, and the CPU
reached 85 °C. It is already oversubscribed.

Today's loader does per-sample work proportional to the number of frames: float16→float32
conversion, the azimuth shift's copies, the coordinate channels, stacking tensors. At 4 frames
that is ~4× the work per sample, and the rig needs ~420 samples/s. Without changes, data loading
would very likely become the limit, and the time estimates above would not hold.

**No-cost fix: `gpu_preprocess`.** Workers only read the float16 radar and uint8 mask from the
memory-mapped cache and hand them over untouched; the cast, coordinates and shift run on the GPU
(trivial work for it). CPU work per sample then stays near today's 1-frame level, since reading a
memory-mapped array is cheap compared with converting it. Phase 0 measures loader-only throughput;
the target is **≥ 450 samples/s at 4 frames**. If it falls short: fewer workers (2–3 per GPU,
since they mostly wait on I/O now) and larger reads.

## PCIe x1 links

Each GPU has a PCIe gen 3 x1 link, about 0.8 GB/s in practice.

| Per GPU per step (batch 32) | Bytes | Time at ~0.8 GB/s |
| --- | --- | --- |
| Today: 1 frame, float32 + coordinates | ~59 MB | ~74 ms |
| 4 frames, float32 + coordinates (today's loader) | ~214 MB | ~270 ms (too slow) |
| 4 frames, float16 radar + uint8 mask, coordinates made on GPU | ~96 MB | ~120 ms |

So `gpu_preprocess` is also what keeps the x1 links from becoming the bottleneck. The +~50 ms in
the time estimates is this difference.

The GPUs (on risers) and the NVMe drive probably share the chipset's DMI link to the CPU, about
3.9 GB/s. At 4 frames: 6 GPUs × 96 MB every ~0.5 s ≈ 1.2 GB/s, plus ~1.3 GB/s from disk ≈ 2.5 GB/s.
Under the limit, but close enough to watch in Phase 0.

## Disk throughput

Direct reads from the cache measured **3.0 GB/s** (Crucial P3). Early fusion at ~420 samples/s ×
3 MB per 4-frame sample needs ~1.3 GB/s: fine. The 4-frame cache (~568 GB) can't fit in RAM, so
every epoch is a cold read from disk; today's 142 GB cache doesn't fit either, so that's not new.

## Disk space, without buying a disk

| | Size |
| --- | --- |
| Disk | 915 GB, **511 GB free** (2026-12-03, after step 1) |
| Existing cache, frame 4 only | 142 GB |
| Extracted TorNet (`/opt/tornet_data`) | 153 GB, needed to build caches |
| Original download tarballs | Removed (were 142 GB) |

**Step 1 (done 2026-12-03): removed the local tarballs.** They were a redundant copy of the
extracted data; a copy is kept on another machine (mnemosyne doesn't have the space for them),
and TorNet can also be re-downloaded publicly. Free space went from 370 GB to 511 GB.

**Step 2: add frames 1–3 beside the existing cache** (the existing frame-4 files stay as they are):

| Option | Extra space | Free after | Notes |
| --- | --- | --- | --- |
| float16 (recommended) | 426 GB | ~85 GB | Exact copy of the data; same precision as the baseline's frame |
| uint8 (quantized) | 213 GB | ~298 GB | Frame 4 stays exact; frames 1–3 rounded to 256 levels per variable. Fallback if space gets tight |
| 2 frames only (frame 3) | 142 GB | ~369 GB | Enough for Phase 1; build it first |

**Keep the `.nc` files.** Once all four frames are cached, training reads only `catalog.csv` from
`/opt/tornet_data`, so deleting the `.nc` files would free another 153 GB. They stay (decided
2026-12-03) because they hold fields the cache leaves out (radar site and location, Nyquist
velocity, elevation angles, storm IDs) and are needed to rebuild the cache, which recovery from the
off-machine tarball copy would make slow. (Precision is not a reason: float16 storage reproduces
every TorNet radar value exactly, checked on 40 samples, all frames and variables.) If space runs short, try uint8 frames 1–3 first; delete
the `.nc` files only after that, and keep `catalog.csv` either way.

**Checkpoints are not the space problem.** Each run keeps two (~97 MB each) under `logs/`, and
`train()` also uploads both to MLflow (MinIO) when it ends, so the local copies are spares. The
whole plan adds ~6 GB (`logs/` holds 4.3 GB today). To keep the disk tidy, delete a run's local
`checkpoints/` folder once its upload and test pass have finished, or add a
`keep_local_checkpoints: false` option that does it automatically. `scripts/compare_tornet.py`
would then fetch checkpoints from MLflow instead of local paths.

At ~91% full, the drive's writes slow down (less fast write cache); reads, which is what
training does, are unaffected.

**Rejected: a compressed cache.** Cached samples compress 3.8× with fast zlib (34% of values are
"no data"), which would make the 4-frame cache ~150 GB. But decompression runs on the CPU, the part
that's already short. Worth a benchmark with lz4 (faster to decompress) only if the disk plan above
fails.

## Network and cloud storage

### MinIO on mnemosyne (local network)

The link to mnemosyne is **1 GbE, about 110 MB/s**. Streaming ~470 GB of 4-frame training data per
epoch would take ~70 minutes of transfer per epoch, against ~7–15 minutes of training. So the MinIO
store (already the MLflow artifact store) works for **archive and backup**, not as the place
training reads from. Changing that would need 10 GbE on both ends, a purchase. It costs nothing to
use, but mnemosyne doesn't have room for the tarballs; they are kept on another machine.

### AWS S3 as a storage backbone

S3 is Amazon's object store: files ("objects") in a "bucket", paid per GB stored per month, per GB
downloaded to the internet ("egress"), and per request. Uploading is free. It would be the
**off-site** copy that MinIO isn't: MinIO sits in the same house as the rig.

**What it would hold:**

| Prefix | Contents | Size | Storage class | Why that class |
| --- | --- | --- | --- | --- |
| `raw/` | The 10 TorNet download tarballs + `catalog.csv` | 142 GB | Glacier Deep Archive | Written once, read only after a disaster; cheapest class, 12–48 h to restore |
| `results/` | Final checkpoints of paper runs, the PDF reports, config snapshots | < 5 GB | S3 Standard | Small, and worth having off-site and quickly readable |
| `cache/` | The built sample caches | (568 GB) | **Not stored** | Rebuildable from the raw data in a few hours, for free; backing it up costs more than rebuilding |

**Set-up spec:**

- One private bucket (for example `deepnado-<random suffix>`) in `us-east-1` or `us-east-2` (the
  cheapest regions), with Block Public Access on and default encryption (SSE-S3, free).
- Versioning off for `raw/` (it never changes); on for `results/`, so an overwrite can be undone.
- A lifecycle rule that writes `raw/` straight to Glacier Deep Archive (upload with
  `--storage-class DEEP_ARCHIVE`).
- An IAM user (or role) whose policy allows only this bucket, with an access key stored in
  `~/.aws/credentials` under a **named profile** (for example `[deepnado-s3]`), never in a config
  or in git. A named profile keeps it apart from the MinIO credentials MLflow already uses there.
- Tools already present: `boto3` (a dependency) and the AWS CLI (`aws s3 sync ... --profile
  deepnado-s3`). No code changes to training.
- An AWS Budgets alert at, say, $5/month, so a mistake (such as a training run reading from S3)
  shows up in days, not on the bill.

**Upload time** depends on the home internet *upload* speed, which hasn't been measured:

| Upload speed | 142 GB (tarballs) | 568 GB (full 4-frame cache, for comparison) |
| --- | --- | --- |
| 50 Mb/s | ~6.5 h | ~25 h |
| 100 Mb/s | ~3.2 h | ~12.5 h |
| 500 Mb/s | ~40 min | ~2.5 h |
| 1 Gb/s | ~20 min | ~1.3 h |

**Cost** (us-east-1 list prices as found 2026-12-03: Standard $0.023/GB-month, Glacier Deep
Archive ~$0.001/GB-month with a 180-day minimum, egress to the internet $0.09/GB after the first
100 GB a month free. The Standard-IA and retrieval rates marked ≈ are typical published rates that
couldn't be confirmed against AWS's own page; check the
[AWS pricing calculator](https://calculator.aws/) before acting):

| Scenario | Monthly | Per year | One-time costs |
| --- | --- | --- | --- |
| **Recommended:** tarballs in Deep Archive + results in Standard | ~$0.25 | **~$3** | Restore once: ≈$3 retrieval + ~$4–13 egress, 12–48 h wait |
| Tarballs in S3 Standard instead (instant access) | ~$3.30 | ~$40 | Restore: ~$4–13 egress |
| Also back up the full 4-frame cache, S3 Standard | ~$13 | ~$157 | Restore: ~$43–51 egress |
| Same cache in Standard-IA | ≈$7 | ≈$85 | Restore: ~$43–51 egress + ≈$6 retrieval |
| **Train directly from S3** (stream the cache every epoch) | — | — | ~470 GB × $0.09 ≈ **$42 per epoch, ~$500 per run, ~$15,000 for the program** |

Request charges (PUT/GET) round to cents in every scenario: these are a few large files, not
millions of small ones.

**Verdict.** S3 is a cheap off-site insurance policy, not a training backbone. Training from it
fails on both speed (home internet is at best the same 1 Gb/s as the MinIO link) and cost (egress).
Keeping the raw data and final results there costs about $3 a year. TorNet is also publicly
downloadable, so even this is insurance against the public copy disappearing, not a necessity.
Training *inside* AWS (GPU instances next to the bucket, where egress is free) would avoid both
problems, but that is buying compute, outside this plan.

## RAM and swap

64 GB RAM. During v4, available memory never dropped below ~40 GB, but the page cache churns
through the 142 GB cache every epoch and swap sat 100% full. At 4 frames:

- Loader prefetch with float16: 24 workers × 2 batches × ~96 MB ≈ 4.6 GB of pinned memory (it
  would be ~10 GB at float32). Fine.
- The training processes don't grow (the model lives on the GPU).
- Page cache churn grows 4× in volume but not in kind.

Free fix, already an open item on the test rig: `sudo sysctl vm.swappiness=10` (and make it
permanent), so the kernel stops pushing training processes to swap in favour of page cache.

## Power and thermals

The late-fusion arms keep the GPUs computing for a larger share of each step (~70% vs. ~45% today)
and run 2–2.5× longer, so average power rises and the rig spends longer exposed to the power spikes
that caused the 2026-11-30 lock-up.

- Keep the caps (`-pl 150` on the 1080s, `-pl 130` on the 1070s) for every run.
- Run `scripts/gpu_telemetry.sh` for every temporal run, and start with `scripts/run_detached.sh`.
- If the rig locks up, drop the caps to 130 / 115 W before anything else. Lower caps slow compute
  only slightly, because the cards average well below the cap.
- The CPU reached 85 °C during v4. `gpu_preprocess` should lower CPU load; if it rises instead,
  watch the CPU temperature.

## Building the cache

The build reads every `.nc` file again (zlib decompression, CPU-bound, 8 processes) and writes
~426 GB. Notes:

- Time it on one year first and extrapolate. Reading 4 frames instead of 1 may cost more
  decompression, depending on how the files are chunked.
- The drive is QLC: writes slow down once its fast cache fills, but 426 GB is ~0.2% of its rated
  write endurance.
- Run it when the GPUs are idle; it takes the whole CPU.

## Phase 0 benchmarks

`scripts/bench_temporal.py` (new) repeats today's single-GPU measurements for all five arms on a
1080 and a 1070, then:

1. Loader-only throughput (no model) for 1, 2 and 4 frames, with and without `gpu_preprocess`.
   Target ≥ 450 samples/s.
2. One full epoch on 6 GPUs per arm, with `gpu_telemetry.sh` running: ms/step, CPU load, GPU power.
3. Cache build time for one year at 4 frames.

Then update the tables on this page with measured numbers and the dates they were taken.

## Summary

| Resource | Verdict | Action (no spend) |
| --- | --- | --- |
| GPU compute | Enough. Early fusion ~same speed as v4; others 2–2.5× slower | None |
| GPU memory | Late / (2+1)D / ConvLSTM / CNN + transformer too tight at batch 32 | Batch 16 × accumulate 2 |
| CPU | Likely bottleneck at 4 frames | `gpu_preprocess` |
| PCIe x1 | Too slow for float32 4-frame batches | `gpu_preprocess` (float16 transfer) |
| Disk speed | Enough (3.0 GB/s vs. ~1.3 GB/s needed) | None |
| Disk space | Enough for float16 frames since the tarballs were removed (~85 GB left) | Clean up checkpoints between runs |
| Network (MinIO) | Too slow to train from | Archive only |
| Cloud (AWS S3) | Too slow and too costly to train from (~$500 of egress per run) | Optional off-site archive, ~$3/year |
| RAM / swap | Enough; swap churn already present | `vm.swappiness=10` |
| Power | Higher average, longer runs | Keep caps, telemetry on |

See also [Appendix A](appendix-a-macbook-m5-max.md) for what a MacBook Pro M5 Max would change.
