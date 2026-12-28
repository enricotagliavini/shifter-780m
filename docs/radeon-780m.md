# Profiling Vulkan inference on the Radeon 780M

Start with the model's [reference measurements](../PERFORMANCE.md). Use this
guide when your result changes after a driver update, a longer prompt, or
a shader change. The examples below use a Minisforum UM890 Pro, Ryzen 9
8945HS, Radeon 780M (gfx1103, 12 CUs), 96 GiB DDR5-5600 and Mesa RADV
26.2.4. They are observations from one system. The example kernels were
tested in development builds based on `39d3646`.

## Establish a baseline

Record the build and the **loaded** driver. The library search path
can pick up a different Vulkan ICD, LLVM or libdrm from the system default.
On Linux these read-only checks help identify the stack.

```sh
git rev-parse HEAD
uname -r
vulkaninfo --summary
vulkaninfo | grep -E 'maxBufferSize|maxMemoryAllocationSize|maxComputeSharedMemorySize'
glslc --version
```

Match the limits to the device the engine selected. For a running worker,
check the mapped libraries in `/proc/$PID/maps` locally. Paths may contain
private information. Share versions rather than a full process dump.

For a quick compute check from the repository root, run `make` and then
`build/bench_fa`. This uses synthetic queries and KV. Time the complete
model separately. On Qwen3.6, compare `build/engine --timing` GPU intervals
with elapsed prefill time on identical token IDs. Keep verbose timings off
for final throughput measurements.

| Symptom | First comparison |
|---|---|
| GPU time increases even in the synthetic attention test | Check the ICD, clocks under load and shader compiler. See the [driver comparison](https://github.com/busterwood/shifter-780m/issues/2#issuecomment-7857110179). |
| GPU time looks good but wall time grows | Check CPU submission gaps, sampling, page faults and engram reads. Compare a warm repeat with a cold run. See the [storage example](https://github.com/busterwood/shifter-780m/issues/2#issuecomment-7777021827). |
| Speed falls over several minutes | Log GPU clock, utilization, APU power and temperatures during both prefill and generation. Record the power profile and memory configuration. |
| A long context fails to allocate although RAM is free | Check the size of each Vulkan buffer and each allocation independently of total free memory. |

On this integrated GPU, CPU work and GPU reads compete for the same memory
bandwidth and power budget. Alternate control and candidate, reverse the
order, and repeat after cooling. A power profile sets a policy. Record
actual frequencies over the measured phase. Even a constant clock ceiling
can leave short kernels at different clocks.

## Count the bytes before tuning attention

For dense FP16 KV with two KV heads of dimension 256, one layer at capacity
262144 needs `2 × 2 × 256 × 2 × 262144 = 536870912` bytes. Ten layers are
5 GiB and an extra MTP layer makes 5.5 GiB. Our device reported
`maxBufferSize = 4294967292` bytes. Eight whole layers exceed that limit by
four bytes. A buffer holding at most seven of these layers fits this
particular limit. Also check the allocation limit and memory budget.

Splitting storage between layers preserves the row representation.
Quantizing KV changes the row representation. Reducing the partial-result
scratch space affects a different allocation. See the measurements for
[Q4 KV](https://github.com/busterwood/shifter-780m/pull/57#issuecomment-8061921683)
and [attention scratch](https://github.com/busterwood/shifter-780m/pull/63#issuecomment-8061920783).
Report the precision, path and capacity for every comparison.

## Bound work without shrinking the projection batch

In [attn_fa.comp](../src/shaders/attn_fa.comp) the shared KV and probability
arrays use 34816 + 20480 bytes per workgroup. The shader handles 16 query
rows per workgroup per KV head. For two KV heads, 96 rows supply 12 groups.
On the 780M this makes 96 a useful candidate for a slice boundary. Treat
this estimate as a scheduling hypothesis. Confirm it with device timings.

We compared two ways to divide a 4096-row Qwen3.6 prompt block. Both cap
work at 2²⁷ query-key pairs per head, advance Q, gate, output and absolute
position together, and keep K and V at their original base addresses.
The control rounds the row budget down to a multiple of 16. The candidate
tries 96-row boundaries when this saves a scheduling round without making
the last submission larger. The GPU clock ceiling was 1400 MHz.

| End position | Rows per slice | Mean elapsed ms, control → candidate | Speedup |
|---:|---:|---:|---:|
| 131072 | 1024 → 960 | 1476.5 → 1439.1 | 1.026× |
| 135168 | 992 → 672 | 1593.1 → 1485.5 | 1.072× |
| 147456 | 896 → 768 | 1732.7 → 1621.8 | 1.068× |
| 167936 | 784 → 672 | 2018.2 → 1848.8 | 1.092× |
| 262144 | 512 → 480 | 3232.7 → 2893.5 | 1.117× |

These are four runs per shape, including preparation and submission.
On the last shape, nine submissions beat eight. Check the maximum single
dispatch too. Never use an unbounded long dispatch as a control after a
watchdog timeout. Check short tails with padded query storage and guard
regions, then compare bounded variants at longer lengths.

On a full SQ4 model with MTP, a single paired run gave 148.05 → 154.66 tok/s
for the last 131072 input tokens and 205.44 → 211.86 tok/s over the full
261824-token prefix. All four greedy continuations of 192 tokens matched.
This run used layer-split KV and the same submission strategy on both
sides. It measures the extra benefit of alignment in that configuration.

## Verify the numerical path

* **Inspect intermediate values.** In an experimental tiled Q layout on
  RADV 26.2.4, 67 of 4284416 prepared FP16 Q values differed from the
  control. All 67 were rotary components. The same test matched on 26.0.8.
  Keeping an FP32 output branch reachable during compilation restored
  agreement in the test. The exact compiler cause remains unknown.
  On the full model the corrected layout gave 154.64 versus 154.66 tok/s
  for the same last input segment. We kept the simpler layout.
* **Check the order of selected indices.** For Qwen4 sparse attention, use
  the corrected [top-k implementation](https://github.com/busterwood/shifter-780m/pull/30)
  as a baseline and compare all 512 indices against an independent CPU
  reference. Include ties and values on the selection boundary. A windowed
  selector matched 168 test rows. At 262144 positions with 12 rows, median
  selector time fell from 584.08 to 168.10 µs. Scoring and attention still
  have to run.
* **Keep a sequential reference.** Compare generated token IDs with MTP off
  and with MTP on. If they differ, locate the first divergence and compare
  logits on the same prefix before drawing conclusions about quality.

## Compare the workload a user actually sees

Record the checkpoint and quantization, exact input IDs, warm-up, cache
hits, accepted draft tokens, output length and sampling settings. Separate
time to first token, input throughput and decode throughput. In server
timings, use the number of uncached tokens for prefill. The first output
token comes from the prefill logits. For a 192-token reply there are 191
timed decode steps. For a progressively extended prefix, also report the
last increment separately from total tokens divided by total prefill time.

Include free text, code editing and actual tool calls. [Prompt lookup](https://github.com/busterwood/shifter-780m/pull/60#issuecomment-8061922093)
can help a copy-heavy edit and lose on free text. The [wider lookup
experiment](https://github.com/busterwood/shifter-780m/pull/68) also reports
numerical checks. A higher acceptance rate may cost more time in drafting,
verification and rollback than it saves in decode.

Test a single flag at a time. In particular, compare layers per submission
on your own APU before changing the default. A [780M comparison](https://github.com/busterwood/shifter-780m/pull/62#issuecomment-8027915149)
found little difference between two and four. A [Zen 4 sampler test](https://github.com/busterwood/shifter-780m/pull/64#issuecomment-8061921242)
is another example where the end-to-end change was small.
