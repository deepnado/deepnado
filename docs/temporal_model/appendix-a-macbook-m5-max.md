# Appendix A: what if we trained on a MacBook Pro M5 Max?

**Decision (2026-12-04): not used.** The benchmark below showed the Mac ~1.5–1.8× slower than the
test rig on the CNN + transformer, so the user ruled it out; every temporal run, and the v4
baseline it is compared with, stays on the rig. The rest of this page is kept as the record.

A curiosity, not part of the plan: a MacBook Pro with an M5 Max and 64 GB of unified memory is
available. Could it take some of the temporal runs? Written 2026-12-03 from Apple's published specs
and the rig's measurements; **measured on the Mac on 2026-12-04** (next section).

## Measured, 2026-12-04

The Mac: M5 Max, 40-core GPU, 18 CPU cores, 64 GB, on AC power. PyTorch 2.8.0 with MPS, in a
throwaway venv (`~/deepnado-bench` on the Mac), timing the repo's own models (commit `c152f0a`)
with random inputs: forward + backward + AdamW, like the rig's numbers in
[Hardware fit](05-hardware-fit.md#gpus-compute). Every operation ran on MPS with CPU fallback off.

| Model | Batch | ms/step | Samples/s |
| --- | --- | --- | --- |
| Baseline, 1 frame, train | 32 | 90 | 355 |
| Baseline, 1 frame, eval | 64 | 53 | 1,207 |
| CNN + transformer, 4 frames, train | 16 | 299 | 54 |
| CNN + transformer, 4 frames, train | 32 | 625 | 51 |
| CNN + transformer, 4 frames, train | 64 | 7,689 | 8 (memory cliff: keep batches ≤ 32) |
| CNN + transformer, 4 frames, train, `autocast` float16 | 32 | 545 | 59 |
| CNN + transformer, 4 frames, eval | 64 | 309 | 207 |

Against the rig, whose `t1` run measured 90 samples/s on 6 GPUs (0.94 batches of 16 per second on
each), for 155,569 training, 16,097 validation and 31,467 test samples:

| Run | Test rig | Mac, float32 | Mac, float16 autocast |
| --- | --- | --- | --- |
| `t1` attention, 10 epochs | ~4 h 55 (measured rate) | ~8 h 20 – 8 h 40 | ~7 h 35 |
| Attention, 12 epochs | ~5 h 50 | ~10 h – 10 h 25 | ~9 h 05 |
| v4 baseline, 12 epochs | 1 h 25 (measured) | ~1 h 30 | not measured |

So the Mac is **~1.5–1.8× slower than the rig on the attention arm** and about level on the
baseline: one M5 Max is worth ~2.5 GTX 1070s on attention, and the rig's 6 cards still win.
Caveats: no data loading (18 cores and the internal SSD should keep up, unmeasured), short runs
(a laptop may throttle over 8 hours), and float16 would change the numerics against the rig's
float32. To match the rig's 192 samples per update the Mac would run batch 32 ×
`accumulate_grad_batches` 6, at the batch-32 rate above. Moving the program would also mean
re-running v4's 5 seeds there (~7 h 30).

## The machine

From Apple's March 2026 announcement and press coverage:

- **CPU:** up to 18 cores.
- **GPU:** 32 or 40 cores, with a "Neural Accelerator" (matrix-multiply hardware) in each core.
  Apple claims over 4× the previous generation's peak *AI* compute, but publishes no float32
  figure.
- **Memory:** 64 GB of unified memory, shared by CPU and GPU, at up to 614 GB/s (40-core GPU).
- **SSD:** internal, about twice as fast as the previous generation's. Capacity depends on how it
  was bought.

## What changes compared with the rig

| | Test rig | M5 Max MacBook Pro |
| --- | --- | --- |
| GPUs | 6 Pascal cards, 8 GB each, DDP | 1 GPU, up to 64 GB shared with the system |
| How training is split | DDP across 6 GPUs, gradient exchange over PCIe x1 | Single device, no exchange |
| CPU for data loading | 4 cores / 8 threads, already oversubscribed | 18 cores |
| Host → GPU copies | PCIe x1 per card (~0.8 GB/s) | None: unified memory |
| float16 / bfloat16 math | Very slow on Pascal, so no mixed precision | Supported, so mixed precision may help |
| Disk | 1 TB NVMe, 511 GB free | Internal SSD, size unknown |
| PyTorch | 2.7.1 + CUDA (pinned for Pascal) | Current PyTorch with the MPS (Metal) backend |
| Power | Capped GPUs on a 1300 W supply | Laptop: sustained-load thermals are the limit |

What that means for the temporal model:

- **Memory stops being a problem.** Late fusion's 7.56 GiB at batch 32 (more at the batch sizes
  below) fits comfortably in 64 GB; no accumulation or checkpointing needed.
- **The CPU and PCIe bottlenecks go away.** 18 cores can feed the loader, and unified memory
  means no copies over x1 links. The rig's ~250 ms of per-step overhead has no equivalent.
- **It is one GPU against six.** Whether that's faster depends entirely on how fast PyTorch runs
  this CNN on the M5 Max, which is the unknown.

## How fast would it be?

There's no published PyTorch *training* benchmark for the M5 Max. Apple's own M5 numbers are for
large-model *inference* in its MLX framework. Users report PyTorch's MPS backend still lags CUDA in
optimizations, and one forum post found a small M5 laptop training a custom CNN well below a
laptop RTX 4050. Whether PyTorch's convolutions use the new Neural Accelerators at all is unclear.

The useful way to frame it is **"how many GTX 1080s is the Mac worth?"**, because the rig's
throughput is known:

| Workload | Rig throughput (6 GPUs, measured / estimated) | One GTX 1080 alone | Mac must be this many × a GTX 1080 to match the rig |
| --- | --- | --- | --- |
| v4, 1 frame | ~440 samples/s | ~200 samples/s (32 per 159 ms) | **~2.2×** |
| Early fusion, 4 frames | ~350–380 samples/s | ~180 samples/s (32 per 180 ms) | **~2×** |
| Late fusion after block 3 | ~200 samples/s | ~57 samples/s (16 per 283 ms) | **~3.6×** |

The rig loses much of its six GPUs to communication on the light models, so a single fast GPU has
a real chance there. On the heavy arms the rig's GPUs are busier, so the Mac has to be much
faster per GPU to match. A guess, until measured: somewhere between ~0.5× and ~1.5× the rig on
early fusion, and slower than the rig on late fusion and ConvLSTM. Mixed precision (float16 or
bfloat16) is the wildcard: Pascal can't use it, the Mac can.

**To find out:** run the same single-GPU benchmark on the Mac (`scripts/bench_temporal.py` from
Phase 0, with the device set to `mps`; or the scratch version used for
[Hardware fit](05-hardware-fit.md#gpus-compute)), in float32 and with `torch.autocast("mps",
dtype=torch.float16)`. Divide its ms/step into the GTX 1080's and compare with the table. About
10 minutes of work.

## Things that would differ, and need care

- **Batch size.** On the rig, `batch_size: 32` means 32 *per GPU*, so each weight update sees
  **192** samples. On one Mac GPU the same config would see 32, a different training process with
  6× more, noisier updates. To match the rig, the Mac must run `batch_size: 192` (or 96 ×
  accumulate 2). Memory allows it, but this needs its own config.
- **One machine or the other, never both.** MPS and CUDA compute convolutions differently in the
  last decimal places, and the PyTorch versions differ (the rig is pinned at 2.7.1 for Pascal), so
  a score from the Mac and a score from the rig aren't a like-for-like comparison. The whole
  temporal program, and the baseline it is compared against, runs on a single machine. If that is
  the Mac, v4's 5 seeds are re-run on the Mac first (`config/baseline/v4_dropout0.1.json` with
  the Mac's batch-size change as a new config), and the paper states the hardware.
- **PyTorch MPS gaps.** Some operations are missing or slow on MPS and fall back to the CPU (with
  `PYTORCH_ENABLE_MPS_FALLBACK=1`) or fail. Check the custom pieces: CoordConv's padding, the
  TF-style "same" max pooling, the azimuth shift and the ConvLSTM's convolutions. Lightning runs
  with `accelerator="mps", devices=1`; DDP, NCCL and `sync_batchnorm` don't apply (one device, so
  BatchNorm sees the whole batch anyway).
- **Data loader on macOS** starts workers with "spawn", not "fork". The transforms are already
  picklable classes for this reason, and `pin_memory` does nothing on unified memory.
- **Getting the data there.** Build the cache on the Mac from the extracted TorNet (153 GB, ~25 min
  over 1 GbE, slower over Wi-Fi); 18 cores build it faster than the rig. The 4-frame float16 cache
  needs ~568 GB of internal SSD (uint8 frames 1–3: ~355 GB; 2 frames: ~284 GB). External USB/
  Thunderbolt SSDs work but are slower than the internal one.
- **Laptop thermals.** A 3-hour run at full GPU load is a lot to ask of a laptop: plug it in, use
  High Power mode where available, keep it on a hard surface, and expect some throttling (more on
  the 14-inch than the 16-inch). Training time on a laptop also ties up the laptop.
- **MLflow** works unchanged on the same network (mnemosyne's server and MinIO), with the same
  credentials in `~/.aws/credentials` on the Mac. Never in a config.

## Rig or Mac: how to decide

The project uses one machine for the whole temporal program, so this is a one-time choice, made
after the 10-minute benchmark above:

| If the benchmark shows the Mac at... | Then |
| --- | --- |
| Under ~2× a GTX 1080 (float32 or mixed precision) | Stay on the rig. It is at least as fast, already has the data, and v4 was run on it. |
| ~2–3.5× a GTX 1080 | Roughly a tie on early fusion, slower on late fusion. Stay on the rig unless the laptop is otherwise idle for days. |
| Over ~3.5× a GTX 1080 | The Mac is faster on every arm. Moving is worth it if it can be dedicated for the ~3 days of runs plus the v4 re-run (~7 h at the rig's pace), and its SSD has ~570 GB free for the 4-frame cache. |

Moving costs: re-running v4's 5 seeds on the Mac, a separate Python environment with a current
PyTorch, the batch-size config change, checking the MPS gaps above, and tying up the laptop. Staying
costs nothing beyond the no-spend changes in [Hardware fit](05-hardware-fit.md).

Sources: [Apple newsroom: M5 Pro and M5 Max (March 2026)](https://www.apple.com/newsroom/2026/03/apple-debuts-m5-pro-and-m5-max-to-supercharge-the-most-demanding-pro-workflows/),
[MacRumors](https://www.macrumors.com/2026/03/03/apple-debuts-m5-pro-and-m5-max-chips/),
[Tom's Hardware](https://www.tomshardware.com/laptops/apple-launches-new-macbook-pros-powered-by-m5-pro-m5-max-and-2x-faster-ssds-new-super-cores-help-deliver-up-to-30-percent-performance-boost),
[Apple ML research: LLMs with MLX on M5](https://machinelearning.apple.com/research/exploring-llms-mlx-m5),
[PyTorch forum: slow training on an M5 Mac](https://discuss.pytorch.org/t/super-slow-training-in-m5-mac-compared-to-4050-nvidia-gpu-why/224311),
[Profiling Apple Silicon performance for ML training (arXiv 2501.14925)](https://arxiv.org/pdf/2501.14925).
