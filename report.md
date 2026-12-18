# GPU arena packing

On the recorded `eth_geometry/rv64im/T26` layout, the packed arena uses
28,938,479,872 bytes (26.95 GiB), down 3,923,931,904 bytes (3.65 GiB)
from start-order first-fit. The trace WHIR codeword stays resident through
opening. The 31 GiB arena cap leaves 4.05 GiB of headroom.

`PlanBuilder::finish` tries start order, largest first, and longest-lived
first with larger requests first on ties. It keeps the smallest aligned arena
and prefers start order on equal sizes. Each pass checks the inclusive stage
lifetimes of all already placed requests before reusing an address range.
Retained and regenerating WHIR plans both use this packing.

## T26 layout replay

The three inputs are the recorded arena declarations from
`quang/rf-gpu-arena-layout` (`0a2347411e`), before #1066's estimate cleanup.
The planner at `363f2189dc` reproduced every recorded offset. For the updated
plans, I checked every table and reservation pair for overlap and verified
table sharing, committed-row offsets, and WHIR readback ranges. I repeated
those checks with the codeword lifetime ending at commit and the
retained-codeword sample reservation removed.

The macpro `gpu_stage_audit` budget test estimates 29.733 GiB for its
Ethereum reference fixture, which uses a separate set of declarations.

| Workload | First-fit bytes | Packed bytes | First-fit GiB | Packed GiB |
| --- | ---: | ---: | ---: | ---: |
| `counting_loop/rv64i/T26` | 19,557,377,536 | 19,421,644,800 | 18.21 | 18.09 |
| `eth_geometry/rv64im/T26` | 32,862,411,776 | 28,938,479,872 | 30.61 | 26.95 |
| `mixed_rv64im/rv64im/T26` | 20,495,791,104 | 20,137,724,416 | 19.09 | 18.75 |

```python check-math
import os
from pathlib import Path

report = Path(os.environ["REPORT_PATH"]).read_text()
for workload in ("counting_loop", "eth_geometry", "mixed_rv64im"):
    row = next(line for line in report.splitlines() if line.startswith(f"| `{workload}/"))
    _, before, after, before_gib, after_gib = row.strip("|").split("|")
    before, after = (int(cell.replace(",", "")) for cell in (before, after))
    assert after <= before <= 31 << 30
    assert f"{before / (1 << 30):.2f}" == before_gib.strip()
    assert f"{after / (1 << 30):.2f}" == after_gib.strip()
    if workload == "eth_geometry":
        assert before - after == 3_923_931_904
        assert after <= 27.5 * (1 << 30)
```

## RTX 5090 Vast Run #1

At `523c3d8bf48bf3fbf58f584444f2f38f81629949`, the stage audit passed
(`audit.rc=0`). All 46 proof comparisons matched CPU proof bytes, and no
T26 span ended in `.cpu`. The native CUDA gate returned 1 after 302 of 303
tests passed. The sole failure was the overlap assertion in
`arena_reuse_orders_pinned_uploads_and_compute`. The run stopped before
Compute Sanitizer. Artifacts are under
`runs/gpu/rf-gpu-arena-packing-native-523c3d8bf4-run1/`.

| Timed workload | Planned bytes | Planned MiB | Planned GiB | Run peak MiB | Run peak GiB |
| --- | ---: | ---: | ---: | ---: | ---: |
| `eth_geometry/rv64im/T26` | 29,509,135,360 | 28,142.1 | 27.48 | 28,898 | 28.22 |

The planned bytes come from the timed proof. The peak is the maximum
`nvidia-smi memory.used` sample across the run. The packed layout replay
above uses earlier declarations.

```python check-math
import os
from pathlib import Path

report = Path(os.environ["REPORT_PATH"]).read_text()
row = next(line for line in report.splitlines() if line.startswith("| `eth_geometry/rv64im/T26` | 29,"))
_, planned, planned_mib, planned_gib, peak_mib, peak_gib = row.strip("|").split("|")
planned = int(planned.replace(",", ""))
peak_mib = int(peak_mib.replace(",", ""))
assert f"{planned / (1 << 20):.1f}" == planned_mib.strip().replace(",", "")
assert f"{planned / (1 << 30):.2f}" == planned_gib.strip()
assert f"{peak_mib / 1024:.2f}" == peak_gib.strip()
assert planned <= 27.5 * (1 << 30)
```

The macpro replay of the failing fixture checked the live address ranges
and found two disjoint upload tables in the smallest arena. Each upload
table is 2,097,152 bytes, and each output is 16 bytes. Offsets are in bytes.

| First-fit order | Arena bytes | First upload | Reused upload | First output | Second output | Third output |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `by_start` | 454,493,440 | 197,120 | 197,120 | 2,294,272 | 2,294,528 | 2,294,784 |
| `by_size` | 413,598,208 | 134,414,848 | 210,960,896 | 213,058,048 | 213,058,304 | 213,058,560 |
| `by_lifetime` | 410,452,480 | 196,542,976 | 267,846,912 | 267,846,144 | 267,846,400 | 267,846,656 |

The fixture now gives the second upload a single-stage lifetime at stage 1.
Its reservation conflicts match those of the first upload at stage 0,
which lets both tables reuse one address range. The native gate still needs
a run on the fixed commit, including all four Compute Sanitizer tools.

## Arena packing verification before the sync

macpro passed the planner, budget, and direct WHIR opening tests. The three
selected `gpu_stage_audit` tests, all-targets Clippy, and preflight also
passed. Target pruning reclaimed 2.6 GB. The report arithmetic check passed.

On Boat, `cuda` library Clippy and `cuda,test-utils` all-targets Clippy
both passed with warnings denied. The box stopped after the checks.

# T26 router cycle rounds

The native producer now contracts a constant trace suffix to one representative
per round and one representative in its terminal scan. The hosted producer
searches a sparse column once per pair, computes fewer field products, and
computes cached coverage without a device table of ones. RTX 5090 timings,
device proof-byte parity, fallback counters, and peak VRAM await Vast.

## Baseline

| Warm T26 workload | Router stage | Graph run | Graph nodes | Stage H2D |
| --- | ---: | ---: | ---: | ---: |
| `counting_loop/rv64i` | 127.66 ms | 126.91 ms | 143 | 0.68 MiB |
| `mixed_rv64im/rv64im` | 198.57 ms | 194.56 ms | 253 | 22.20 MiB |
| `eth_geometry/rv64im` | 347.80 ms | 294.35 ms | 253 | 880.72 MiB |

The branch starts at `8a11afb573`. The supplied #1061 Run #1 manifest records
`cd2eec36165ae0037b915bdcfedfb4c99febd1b5`, whose router cycle kernels and
schedule match the starting branch. The table uses that run's
`stage-timings.jsonl` and `real-workloads/stage-timings.jsonl`. #1059
`real_sha2/rv64im/T26` took 149.06 ms overall and 144.27 ms in the graph.

Each run submits one graph. The routed CUDA path runs
`cuda/device/router_cycles.cu` and, for the occupied M member, its
`router_cycles/hosted.cuh` kernels. The `cuda.router_cycles.round` span
records enqueue time. The graph timer includes the device round, terminal,
and transcript work. Ethereum's 792.03 MiB hosted upload takes 32.26 ms before
the graph timer. Native preparation uploads another 88.67 MiB in that case.
The stage reads back 9,088 bytes for counting loop and 10,224 bytes
for each of the RV64IM workloads.

## Traffic and operation floor

Let `T = 2^26`, `r` be the zero-based round, `P_r = T / 2^(r+1)`,
and `C = 13` be the native column count for these layouts. A configuration
with the additive selector uses one additional column. The table counts
logical load and store payload for valid rows. Dividing streamed payload by
1.79 TB/s gives the ideal HBM time for a modeled stream. Exact DRAM
transactions require hardware counters because repeated reads, cache reuse,
32-byte sectors, and spills change the bytes that reach DRAM.

| Native work | Bank payload for round `r` | Field work before block reduction |
| --- | ---: | --- |
| Decode and lift, `r = 0, 1, 2` | `0, 0, 16 C T/4` bytes written | `T` trace visits each round and `0, C T/2, 3 C T/4` bind multiplications |
| Bind from bank, `r >= 3` | `16 C (4 P_r + 2 P_r)` bytes read and written | `2 C P_r` bind multiplications |
| Native reply, every `r` | `80 B_r` bytes written by the round and read by finish, per direction, for `B_r` blocks | `36 P_r` multiplications with all five roles active and nonsingular equality |
| Terminal scan | `52 T` bytes for six raw words and the row index, plus bytecode and equality gathers | Up to `11 T` multiplications and `48 T` byte-table lookups |

The native reply uses three sets of nine role products, four leading-term
products, one equality product, and four weighted accumulations per pair.
A singular reply adds ten products per pair. The baseline therefore issues
2,415,919,068 field multiplications for nonsingular replies, 1,308,622,822 for
binds, and up to 738,197,504 for the scan. Each full field product uses six
`clmad` instructions plus Karatsuba assembly and polynomial reduction.
Each decoded cycle additionally performs eight 16-byte table lookups and
eight XORs per used trace word, five row-source field reads, one scaled
factor lookup per valid factor, and one field multiply per general source-word
coefficient. The RV64I and RV64IM shapes use six trace words and nine general
coefficient products per decoded cycle at a generic source point.

The baseline banks request exactly 13 GiB minus 1,248 bytes, or **7.80 ms**
at peak bandwidth. Three raw decode streams and one raw terminal stream
add 13 GiB. A dynamic selector read reaches the 32-byte sector of its
committed row even when the useful word is eight bytes. For one selector
sheet the three decode rounds cover another 6 GiB of sectors. This native
streaming model comes to roughly **32 GiB, or 19.20 ms**, before row-image,
equality, and reduction traffic. The byte and scaled factor tables are small.
The native round still issues the gathers and arithmetic on cache hits.

In each warp, decoded raw 64-bit loads have lane strides of 16, 32, or
64 bytes in rounds 0, 1, and 2. Later bank reads have a 64-byte lane stride
and writes a 32-byte stride, with separate instructions accessing the
complementary fields. Round 2 uses 42 KiB of shared space for the pair
and intermediate bind, which limits the number of resident 64-thread
blocks. Serial finish reductions used one lane for up to 4,096 block
partials. These are observable properties of the code. The baseline trace
contains no per-kernel counters to quantify occupancy, register spills,
or the time attributed to each source of work.

For each hosted column, round 5 writes both folded input columns. Each
later round reads four and writes two fields per input column per pair.
The exact bank payload through round 25 is `4 T - 192` bytes per
hosted column, or **0.150 ms per column** at peak bandwidth. Early
rounds add dependent indexed gathers. For one sparse descriptor used in
all six decoded rounds, the baseline issues `T (2 - 1/32)` binary searches
and loads each supported 16-byte weight once per complete round traversal
plus the index probes. The search depth depends on the descriptor's
support size. The message uses `4 P_r` products per hosted column per
round even when the weight pair is zero. Terminal projections make their
own scans over the record support or trace, depending on the descriptor.
The larger bytecode image, sparse searching and projection, hosted banks,
and terminal scans all contribute work on Ethereum.

## Changes and byte impact

- The Rust schedule uses the expander's admitted power-of-two repeat
  boundary `S`. The native round visits
  `W_r = min(P_r, ceil(S / 2^(r+1)) + 1)` pairs. One pair accounts for
  the repeated suffix with its summed equality mass. A bank read outside
  the materialized entries uses the last representative. The scan
  visits `min(T, S+1)` cycles. For example, at `S=16` there are 62
  native pairs across all rounds, 62 decoded cells across rounds 0–2,
  17 scanned cells, and exactly 48,464 bytes of native bank reads and
  writes through round 25. The captured counting-loop expansion upload
  of 472 bytes holds eight 24-byte static rows, one 272-byte checkpoint,
  and one 8-byte cycle bitmap. That bounds `S` by 64. At that upper bound,
  there are 108 pairs,
  206 decoded cells, 65 scanned cells, and 56,368 bank bytes. Ethereum's
  dense native path retains the full bank and trace payload.
- The native round reduces its weighted product sums once per thread and
  reply lane. The finish sums block partials across 64 lanes, then
  interpolates the same transcript message on lane zero. The amount
  of finish partial data is the same for a given block count. The
  large read-only CUDA arguments use grid-constant parameters.
- Hosted decoding makes at most one lower-bound search per sparse pair,
  halving the search count where both halves were previously queried.
  The last-index check skips the search beyond the support. Index probes
  read a packed 32-bit lane directly. Round 0 uses unit equality weights
  directly. Each supported pair now needs three polynomial products.
  An identically zero weight pair uses zero polynomial products, and
  bank-writing rounds still store the source pair for future binds.
- Cached coverage uses the existing packed cycle map and supplies weight
  one implicitly. For Ethereum's 3,145,725 records this removes exactly
  50,331,600 bytes (48.00 MiB) from the hosted image upload and from the
  endpoint's logical payload reads, plus one field multiply per record.
  With the same workload, the hosted upload should drop from 792.03
  to 744.03 MiB and total stage H2D from 880.72 to 832.72 MiB. At
  the baseline upload rate this saves about 1.95 ms outside the graph.
- The launch and transcript structure stays at 143 graph nodes for
  counting loop and 253 for Ethereum and mixed, with one host graph
  submission each. Receipt sizes and native bank allocations are
  identical. The hosted input reservation decreases by the removed
  payload before allocator rounding. The baseline planned Ethereum
  allocation is 29.47 GiB and the change adds zero arena bytes.

The 70 ms stage ceiling and 50 ms RV64I target depend on the Vast run.
At the baseline PCIe rate, the remaining Ethereum hosted transfer alone
would take about 30.30 ms. Verify the stage with the separate graph
and upload spans, peak VRAM, proof-byte equality, and CPU fallback counters.

## macpro verification

- `cargo test -p binary-jolt-cuda --lib --no-run --locked` passed.
- `cargo test -p binary-jolt-cuda --locked router` passed. The
  contracted suffix test compares the full fake-driver receipt with the
  dense CPU reference, including rounds, openings, and transcript.
- `cargo clippy -p binary-jolt-cuda --all-targets --locked -- -D warnings`
  passed.
- `preflight_lib.py cuda-tests` passed.
- The clean-tree gate runs `preflight.sh` against
  `private/feat/binary-jolt` with `PREFLIGHT_NO_CARGO=1` and
  `PREFLIGHT_SKIP_CUDA_LINUX=1`.

## Vast Run #1 results

RTX 5090 Vast Run #1 at tested commit `3c638cbde83d1dff32ba7ab9b9554a745cb02851` (`rc=0`, `audit.rc=0`; artifacts in `runs/gpu/rf-gpu-router-cycles-run-floor-native-3c638cbde8-run1/{native-run.log,smi.csv,stage-timings.jsonl,real-workloads/stage-timings.jsonl}`) passed 296/296 native CUDA tests, 2/2 diagnostics smoke tests, and all four Compute Sanitizer modes (`memcheck`, `racecheck`, `initcheck`, `synccheck`, `skipped: none`). Peak `nvidia-smi` `memory.used` was 30,936 MiB (30.21 GiB, under the 31 GiB cap), and all six T26 workloads matched CPU proof bytes (`proof_bytes_equal=True`).

| Warm T26 workload | `rv64i.router.cycles` GPU | CPU | `cuda.router_cycles.run` | Stage H2D |
| --- | ---: | ---: | ---: | ---: |
| `counting_loop/rv64i` | 3.14 ms | 1,223.02 ms | 2.14 ms | 0.68 MiB |
| `mixed_rv64im/rv64im` | 49.29 ms | 1,637.12 ms | 45.80 ms | 20.95 MiB |
| `real_btreemap/rv64im` | 142.51 ms | 1,462.18 ms | 140.86 ms | 2.06 MiB |
| `real_sha2/rv64im` | 144.17 ms | 1,386.21 ms | 142.49 ms | 2.06 MiB |
| `real_dense_m/rv64im` | 283.88 ms | 2,075.38 ms | 252.80 ms | 610.81 MiB |
| `eth_geometry/rv64im` | 327.52 ms | 1,994.26 ms | 281.19 ms | 832.72 MiB |

Cycle contraction eliminated almost all runtime on stall-padded `counting_loop/rv64i` (3.14 ms) and reduced `mixed_rv64im` (49.29 ms), whereas non-repeating workloads (`eth_geometry` 327.52 ms with `hosted_upload` 744.03 MiB, `real_sha2` 144.17 ms, `real_btreemap` 142.51 ms, `real_dense_m` 283.88 ms) missed the <= 70 ms target and are queued in follow-up lane `rf-gpu-router-cycles-follow`. Pre-existing `bitz_aux` (`log_t=16`) ran `cuda.memory.bytecode.cpu` (11.64 ms warm) under the `gpu_stage_audit.rs` rule expecting `(0, 1)` on hosted-record cases without `record_host`; warm T26 `eth_geometry` had zero `*.cpu` spans alongside pre-existing `launches=0` BitZ and M-extension host setup spans (`bitz.witness`, `mext.witness.committed_rows`, `rv64i.family.router_cycles`) tracked in `rf-gpu-bitz-setup-floor`.

# GPU cycle reduction

## Warm T26 baseline

PR #1069 Run #1 tested `84c1470e97`, which landed on `feat/binary-jolt` at `de795ebc0c`. The measurements come from `rf-gpu-memory-bytecode-floor-native-84c1470e97-run1/real-workloads/stage-timings.jsonl`. All four workloads use RV64IM. GPU times are in milliseconds.

| Workload | CPU stage | GPU stage | GPU composite | H2D (MiB) | Host launches | Graph nodes |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `eth_geometry` | 1,591.58 | 181.87 | 179.47 | 2.39 | 1 | 216 |
| `real_btreemap` | 927.25 | 113.97 | 112.97 | 0.82 | 1 | 99 |
| `real_sha2` | 852.44 | 98.26 | 97.27 | 0.82 | 1 | 99 |
| `real_dense_m` | 819.39 | 63.38 | 60.70 | 2.93 | 1 | 216 |

The composite accounts for 96–99% of the stage. SHA-2 and B-tree run only the native members, despite their 97–113 ms composite times. Ethereum and dense M also run family and hosted-record members. The family program takes 0.23 ms and 0.28 ms to prepare on the host, respectively. The per-round spans count 91 family graph nodes and record host enqueue time. The baseline has no per-kernel GPU timings.

The native kernel reconstructs chunk and Bits values from committed rows for the first three rounds, then reads and writes dense factor banks. Ethereum has 7 bytecode chunks, 8 RAM chunks, and 2 position chunks. The 17 mirror chunks and 6 leading factors give 40 bank slots. Four leading equality slots are idle until the analytic equality tail ends. The larger products cost more than the layout's bank size alone suggests. Multiplying a product of `d` chunk lines into its linear weight costs `d(d+3)` field multiplications per pair. The old loop does that work when chunk slopes vanish too. It also multiplies each mirror chunk three times per pair and uses the maximum-width coefficient kernel for every degree above three. Historical SM120 builds of that kernel used 238–255 registers per thread in the decoded rounds, with one 256-thread block per SM and local spills in round 2. That is a compiled resource limit from the earlier cycle-reduction report, independent of the current workload timings.

## Changes

The native schedule decodes one more round and reuses bank B for compact row projection until folding starts. The weighted lookup table packs each chunk to its actual digit width. When binding a group of rows, the kernel reads the unweighted value of the first mask and adds weighted indicator changes from the other rows. The equality weights sum to one, which makes this exact for arbitrary indicator masks. The initial decode runs in the setup block and the next three decodes use their own nodes. A and B still alternate after decode. Each round's challenge comes from the preceding transcript step, and each fold already binds and evaluates a round in one kernel. The graph retains one host launch and 99 native nodes at T26. The composite retains 216 nodes when the same family and hosted-record members run.

The host rescales each chunk with a nonzero digit-zero value so the GPU sees one at digit zero. It compensates in the product's weight and in the flipped factor. The kernel omits unit factors, accumulates other constant factors as one scale, and multiplies coefficient vectors only by varying factors. A one-hot digit has a constant round-zero mirror endpoint, including the implicit zero digit. The kernel computes the sum of these endpoints in setup and corrects it for any multi-indicator masks. It also skips multiplication by zero differences in the folded banks. Degree buckets limit the registers and shared memory allocated to intermediate coefficients for smaller products.

Family contraction writes a narrow group once because its power-of-two size divides each 256-row strip and 1,024-row job tile. Wider groups continue to clear their destinations and combine partials with atomic XOR. For dense M, direct stores remove 119 clear jobs, 209.00 MiB of clear traffic, and 9,043,974 64-bit atomic operations. The smaller job program removes 15,232 H2D bytes. The family work table and graph node count are unchanged.

## Traffic, field work and VRAM

The model counts native payload bytes. It charges two reads of the committed sheet, one write of the projection and one read in each later decoded round. It uses 32 projected bytes per cycle, the largest possible projection. It counts reads and writes of the active factor slots and the four analytic equality slots once they are materialized. It excludes cache-sector amplification, lookup tables, family and hosted records, and transcript scratch. The time column divides this payload by the RTX 5090's rated 1,792 GB/s. The required bandwidth divides the new payload by the stage target less the baseline time outside the composite. [NVIDIA memory bandwidth specifications](https://www.nvidia.com/en-us/geforce/graphics-cards/compare/?section=compare-16)

| Workload | Factor bank traffic (old → new, GB) | Native payload (old → new, GB) | New payload at peak bandwidth (ms) | Required native payload bandwidth (TB/s) | Target (ms) |
| --- | ---: | ---: | ---: | ---: | ---: |
| `eth_geometry` | 38.66 → 19.34 | 49.40 → 32.22 | 17.98 | 0.99 | 35 |
| `real_btreemap` | 21.48 → 10.75 | 32.22 → 23.63 | 13.19 | 0.98 | 25 |
| `real_sha2` | 19.34 → 9.67 | 30.07 → 22.56 | 12.59 | 0.94 | 25 |
| `real_dense_m` | 15.04 → 7.52 | 25.78 → 20.41 | 11.39 | 0.91 | 25 |

The extra decode saves 19.33 GB of bank traffic on Ethereum and adds up to 2.15 GB of projection reads. At 65% of peak bandwidth the new native payload alone would take about 27.7 ms on Ethereum and 17.5–20.3 ms on the other workloads. At that bandwidth the available time for cache stalls, arithmetic that cannot overlap the transfers, and additional family and hosted-record work is limited. Keeping ping-pong buffers avoids races between blocks during compaction. Threads still traverse adjacent pairs within a factor, and the aligned field type supports 16-byte loads and stores. The branch on a repeated mask or zero slope benefits from neighboring threads taking the same path. Achieved bandwidth, branch uniformity, register spills, and the terminal tensor-column fold's share of elapsed time require hardware counters or GPU kernel timings.

For Ethereum, the modeled loops use 16.31 billion F128 multiplications in the baseline and at most 14.87 billion after the savings on canonical round-zero endpoints and one deferred bank fold. The corresponding post-change counts are 5.32 billion for SHA-2, 6.14 billion for B-tree, and 3.94 billion for dense M. Each F128 multiplication compiles to six carry-less multiply-add instructions plus XOR and reduction. The dense counts would require 456, 222, 256, and 177 billion F128 multiplications per second, respectively, even with the entire target composite time available for native arithmetic. The timings depend on how often the traces repeat chunk masks and keep product slopes zero. For example, a side of width eight with one varying factor and two non-unit constants uses at most nine multiplications instead of 88. The other constant factors are units in that example. Run #1 did not measure these frequencies.

Ethereum's native allocations fall from 10,240 + 5,120 MiB to 5,120 + 2,560 MiB. Bank B has room for the 2,048 MiB worst-case projection. The packed decode layout also removes 9,232 scratch bytes. The T26 Ethereum reference plan from `gpu_stage_audit --budget-only` fell from 30,306,896,128 to 25,498,972,672 bytes (28.23 to 23.75 GiB). The arena shares space across stages. Run #1's actual Ethereum arena plan was 31,646,268,416 bytes, and its measured peak was 30,936 MiB. The `DEVICE_BYTES` cap stays at 31 GiB.

```python check-math
T = 1 << 26
tail = (T >> 12) - 1
equality_products = 14 * (T - 1 - tail) + 12 * ((1 << 13) - 1) + 8 * tail
equality_bytes = 64 * (2 * (T >> 12) + 6 * tail)

for bc, ram, target, outside, expected in [
    (7, 8, 35, 2.400470, (49400508672, 32220639488, 14866906824, 17.98, 0.99, 456)),
    (3, 4, 25, 1.004632, (32220641024, 23630706432, 6142754672, 13.19, 0.98, 256)),
    (3, 3, 25, 0.992043, (30073157568, 22556964800, 5320671105, 12.59, 0.94, 222)),
    (2, 2, 25, 2.673509, (25778190656, 20409481536, 3944939423, 11.39, 0.91, 177)),
]:
    chunks = bc + ram + 2
    active_factors = 2 + 2 * chunks

    def payload(decoded):
        first_fold_pairs = (T >> decoded) - 1
        banks = 16 * active_factors * ((T >> (decoded - 1)) + 6 * first_fold_pairs)
        return 64 * T + decoded * 32 * T + banks + equality_bytes

    products_per_pair = 11 + 3 * chunks + bc * (bc + 3) + ram * (ram + 3)
    products = (products_per_pair * (T - 1) + equality_products
                + 2 * active_factors * ((T >> 4) - 1) + (256 + 24) * (1 << 13)
                - chunks * T)
    ms = target - outside
    assert (payload(3), payload(4), products, round(payload(4) / 1.792e9, 2),
            round(payload(4) / (ms * 1e9), 2), round(products / (ms * 1e6))) == expected

assert tuple(16 * 40 * (T >> shift) // (1 << 20) for shift in (2, 3, 3, 4)) == (
    10240, 5120, 5120, 2560
)
old_scratch = 4 * (2048 + 2 * 26 * 64) + 10
new_scratch = 8 * (2048 + 2 * (256 + 26)) + 14 + 26 + 1
assert 16 * (old_scratch - new_scratch) == 9232
assert round(30_306_896_128 / (1 << 30), 2) == 28.23
assert round(25_498_972_672 / (1 << 30), 2) == 23.75
assert 25_498_972_672 < 31 << 30
assert 119 * 8 * 16 == 15232
assert round(13697028 * 16 / (1 << 20), 2) == 209.00
assert 2 * 4521987 == 9043974
```

## Verification

On macpro, the `reduce` filter passed 45 tests, the `budget` filter passed 25, and the `gpu_stage_audit` example passed 13 with `test-utils`. The reduction tests include CPU proof-byte parity against the host schedule model. The budget-only audit, all-target Clippy with warnings denied, and preflight with `PREFLIGHT_NO_CARGO=1` passed. The report arithmetic checks passed.

On Boat `rf-x86-2` (`bx_u9gj8z6p`), both Clippy checks passed on Linux x86_64 with CUDA 13.4.92 and `-D warnings`. The `cuda --lib` check took 8m 51s and the `cuda,test-utils --all-targets` check took 3m 57s. I verified that all changed code matched the archive sent to Boat. The exit trap stopped the sandbox and Boat confirmed that the snapshot completed.

RTX 5090 Vast Run #1 at `a8bf60457b` passed: `rc=0`, `audit.rc=0`, 303/303 native CUDA tests, 2/2 smoke tests, and all 4 Compute Sanitizers (`memcheck` 130, `racecheck` 127, `initcheck` 127, `synccheck` 126, `skipped: none`) passed, with 46/46 `proof_bytes_equal=True` and 0 T26 host fallback spans (pre-existing `bitz_aux` T16 `cuda.memory.bytecode.cpu` 25.48/29.26 ms remains). Measured peak VRAM was 27,982 MiB (27.33 GiB), and warm `eth_geometry/rv64im/T26` planned VRAM dropped to 24,036.26 MiB (23.47 GiB). Warm T26 `rv64i.reduce.cycles` missed the stage targets (`<= 35 ms` Ethereum, `<= 25 ms` others; follow-up queued): `eth_geometry` 154.90 ms (2,396.42 ms CPU; `prove_total` 3,203.77 ms), `real_btreemap` 109.37 ms, `real_sha2` 93.61 ms, `real_dense_m` 69.26 ms, `counting_loop` 57.54 ms, and `mixed_rv64im` 54.30 ms.

# WHIR opening floor

Official RTX 5090 Vast Run #1 at tested commit `141be83c2d580176ea6944ad6c63e4acd54ac253` (`rf-gpu-whir-regen-floor-native-141be83c2d-run1`) measured warm `eth_geometry/rv64im/T26` top-level `rv64i.open` at **62.38 ms** (62.381831 ms; missed the <= 60 ms brief target by 2.38 ms) with **31,280 MiB (30.55 GiB)** peak VRAM (464 MiB below the 31 GiB cap) and bit-exact CPU proof parity. The earlier source-verified candidate measurement (`instance 65183126`) reported **46.19 ms** warm (49.14 ms cold) and **31,280 MiB** peak VRAM. In both runs the arena retained the 4 GiB trace codeword, reported 0.000 MiB of bulk intermediate D2H and 0.323 MiB of opening D2H, and matched the raw Run #2 baseline layout accounting. Follow-up lane `rf-gpu-whir-open-floor` targets `rv64i.open <= 35 ms`.

| Warm run | `rv64i.open` | Regeneration | Grinding | Arena | Peak VRAM |
| --- | ---: | ---: | ---: | ---: | ---: |
| #1057 Run #2, original timing | 293.40 ms | 0.04 ms | 232.94 ms | 30,180.2 MiB | 30,936 MiB |
| Timing-only baseline, instance 65179837 | 291.51 ms | 228.46 ms | 2.74 ms | 30,180.2 MiB | 30,936 MiB |
| Earlier candidate measurement, instance 65183126 | 46.19 ms | Retained codeword | 5.95 ms | 30,525.4 MiB | 31,280 MiB |
| Official PR #1066 Run #1 (`141be83c2d`) | 62.38 ms | Retained codeword | see `stage-timings.jsonl` | 30,525.4 MiB | 31,280 MiB |

The timing-only build synchronized the deferred gather before closing its span. The 228.46 ms regeneration measurement isolates the source of the old grind attribution. Grind totals cover 67 calls. The measured grind total on the final host was higher than the baseline on its host. The runs do not isolate the change in grind kernel performance from differences between hosts.

## Changes

- `device/budget.rs` uses the checked opening layout for declared WHIR commits and ends BitZ front scratch before the outer stage. Typed expansion and memory-read tables replace four duplicate estimates and save 848 MiB at T26. The auxiliary oracle stays resident for its reduction and opening. Pinned host upload capacity stays unchanged.
- `device/whir/resident.rs` fences regeneration inside the enabled timing span and drains prior compute before the grind span. Deferred replies still go to the proof assembler.
- `cuda/whir/grind.cu` lets each warp claim 256 nonces in production. Each lane searches its part in ascending order. A warp can skip work at or above a verified hit, and an atomic minimum preserves the lowest passing nonce. The Rust launchers check the resulting cursor against the claim geometry.
- `gpu_stage_audit.rs` reports codeword retention for the allocated arena and tests the native BitZ Ethereum T26 layout.

## WHIR verification

The macpro library build, Clippy, 33 targeted host tests, two audit fixtures, and CUDA test registration passed. The CUDA-enabled Linux build and native BitZ T26 fixture passed. The source-verified GPU run matched CPU proof bytes on both openings and passed CUDA WHIR conformance, including least-nonce grinding.

The first candidate peaked at 32,128 MiB. After removing the duplicate estimates, the source-verified run had 464 MiB of margin under 31 GiB. The Linux builder checked the complete CUDA crate against local checksums before building. The Vast job verified the executable checksums and released its instance after the run.

Official RTX 5090 Run #1 at tested commit `141be83c2d580176ea6944ad6c63e4acd54ac253` (`runs/gpu/rf-gpu-whir-regen-floor-native-141be83c2d-run1/{real-workloads/stage-timings.jsonl,smi.csv,job.log}`) passed **296/296** native CUDA tests, **2/2** diagnostics smoke tests, and **4/4** Compute Sanitizer modes (`memcheck`, `racecheck`, `initcheck`, `synccheck`, `skipped: none`). Whole-run peak `nvidia-smi` VRAM was **31,280 MiB (30.55 GiB)** (with `planned_vram_mib = 30,525.4 MiB` on warm opening), warm `eth_geometry/rv64im/T26` `rv64i.open` was **62.381831 ms (62.38 ms)** with retained trace codeword and zero CPU fallbacks, and all proof bytes matched CPU. Under Rule 19 / Rule 31 authorization (`private/feat/binary-jolt` `363f2189dc` mechanical sync), commit `17d25ab91e` passed `macpro` budget/WHIR tests (post-sync host budget fixture: `29,417,703,680` bytes / `28,054.9 MiB`), preflight, and Boat 2-command `--features cuda` Clippy, with the conflict resolutions preserving #1066's WHIR kernel, arena lifetimes, and grinding arithmetic unchanged vs `141be83c2d` (upstream `363f2189dc` brings in #1067's final-RAM reconstruction kernel), skipping a second Vast run while queuing `rf-gpu-whir-open-floor` (`<= 35 ms` target).

Raw timing, memory and test output for the earlier candidate and Run #1 are in `target/rf-gpu-whir-regen-floor/{vast-baseline,vast-exact}/` and `runs/gpu/rf-gpu-whir-regen-floor-native-141be83c2d-run1/`.

## Phase 4 T26 opening

The launch plan removes 12 launches and 5,003,805,952 modeled logical bytes
from the warm `eth_geometry/rv64im/T26` trace opening. The static bridge
prepares its first-round coefficients in parallel with the resident trace
prefix. RTX 5090 Vast Run #1 at `10f0ff5ffe` passed: `rc=0`, `audit.rc=0`, 303/303 native CUDA tests, 2/2 smoke tests, and all 4 Compute Sanitizers (`skipped: none`) passed with 46/46 `proof_bytes_equal=True`, 0 T26 host fallback spans (pre-existing `bitz_aux` T16 `cuda.memory.bytecode.cpu` 12.59/12.82 ms remains), and 31,280 MiB (30.55 GiB) measured peak VRAM. Warm T26 `rv64i.open` dropped from 62.38 ms to 53.45 ms on `eth_geometry` (`prove_total` 2,282.84 ms), `real_dense_m` 45.40 ms, `real_btreemap` 46.18 ms, `real_sha2` 46.29 ms, `mixed_rv64im` 44.85 ms, and `counting_loop` 44.20 ms, missing the 35 ms target (residual `regen_ntt` 16.43 ms and `fold` 15.23 ms remain).

### Baseline

The `#1066` Run #1 manifest records `141be83c2d580176ea6944ad6c63e4acd54ac253`.
The candidate starts from `99f2225c44`. The warm T26 row for `rv64i.open` in
`real-workloads/stage-timings.jsonl` reports 62.381831 ms on GPU and 1605.975112
ms on CPU, with 143 launches, 5,758,776 H2D bytes, and 338,600 D2H bytes.
The run reported bit-exact CPU proof bytes, zero bulk intermediate D2H,
zero CPU fallbacks, and a whole-run peak of 31,280 MiB (30.55 GiB).

| Baseline span, warm T26 | ms | Launches |
| --- | ---: | ---: |
| `rv64i.open` | 62.38 | 143 |
| `rv64i.integer.open` | 4.22 | 87 |
| `cuda.whir.open.regen_ntt` | 17.43 | 60 |
| `cuda.whir.open.fold` | 15.30 | 16 |
| `cuda.whir.open.fold_levels` | 3.94 | 80 |
| `cuda.whir.open.grind` | 5.77 | 67 |
| `whir.bridge_first_pass` | 3.82 | 0 |
| `whir.bridge_first_fold` | 1.70 | 0 |
| `whir.bridge_tables` | 0.51 | 0 |

The CUDA spans aggregate across the trace and auxiliary openings.
`regen_ntt` includes forward transforms, tree hashing, uploads, and root
reads. `whir.later_rounds` measures folding and reports 18.24 ms and 83
launches across the proof. The per-name times include nested work and span
boundaries, and the JSONL does not isolate individual kernel times.

The warm T26 `rv64i.open` comparison rows were 47.91 ms for `real_sha2`,
48.00 ms for `real_btreemap`, 46.55 ms for `real_dense_m`, 45.05 ms for
`counting_loop`, and 45.87 ms for `mixed_rv64im`. The real workloads use
the Run #1 `real-workloads` JSONL. The synthetic workloads use the JSONL at
the run root. The 37.39 ms `continuation.certificate.open` reference uses
chunk 1 from `rf-gpu-continuation-device-native-9db9f899ee-run7`.

The one host bridge pass belongs to the static face. The transcript draws
its bridge challenges before the trace rounds. The candidate uses those
slots to prepare the same static tables and first-round coefficients while
CUDA advances the trace. It joins the worker before absorbing the record.
The first fold still needs the challenge drawn after the record. There is
one extra CPU thread for a resident join with at least `2^18` static rows
when the caller is outside Rayon. At T26 the lifetime of the existing
64 MiB coefficient buffers starts earlier. The audit reports worker and
wait spans and excludes concurrent CUDA activity from worker spans.

### Launch and bandwidth model

The kept encodes use the schedule's `(k, c, d)` for log lanes, message log,
and domain log. Let `L = 2^d`, `C = 16 * 2^(d+k)` bytes, `M = 16 * 2^(c+k)`
bytes, and `p` be the forward pass count. The transform requests `2pC` bytes.
The first pass revisits the same `M` input bytes across the cosets. With
perfect input reuse, replace `C` by `M` for that read. The Merkle bottom
reads `C`, all launches together write `32(2L-1)` bytes of digests, and the
bands read `32 * sum(children)` bytes. Before fusion, the band input widths
were `L/2, L/8, L/32, ...` down to 2 or 4. The candidate ends the sequence
at the first width at most 64 and computes the remaining layers in one warp.
It writes each digest at the same offset used by the query gathers.

| Kept encode | `(k,c,d)` | Forward passes before → after | Launches before → after | Logical bytes removed |
| --- | --- | --- | --- | ---: |
| Trace level 1 | `(5,17,22)` | `6+6+5` → `9+8` | 15 → 12 | 4,294,967,616 |
| Joined oracle | `(5,13,17)` | `7+6` → `7+6` | 12 → 10 | 640 |
| Join tail level 1 | `(4,9,16)` | `5+4` → `9` | 11 → 8 | 33,554,752 |

The joined row includes one interleave reading two 2 MiB messages and
writing one 4 MiB message. The nine-layer tile uses 512 threads and
`16(512*4+511) = 40,944` bytes of shared memory. It groups four inner fields
per position and uses the original butterfly in the original layer order.
The standalone and arena commit forward plans still use at most eight
layers per tile. Merkle tail fusion also applies to the commit plans.

The adjoint plan still handles the first three layers in the sparse scatter.
Each subsequent pass handles up to four layers. For an adjoint domain of
`D = 16 * 2^d` bytes, a removed pass saves `2D` logical bytes.

| Adjoint source `(c,d)` | Launches including scatter before → after | Logical bytes removed |
| --- | ---: | ---: |
| `(22,23)` | 8 → 6 | 536,870,912 |
| `(17,22)` | 6 → 5 | 134,217,728 |
| `(13,17)` | 5 → 4 | 4,194,304 |

The trace opens with eight level-zero fold launches, 38 encodes, 52 later
fold and sample launches, 41 grind launches, and four gathers. The candidate
plan reduces the encode count to 30 and the later fold and sample count to
48, for 131 total. The plan retains the same device banks and varies no
proof fields, query sizes, or host-device transfers.

For the level-zero streaming model, let `P = 16 * 2^27` bytes. The bridge
writes `P` bytes of weights, the first coefficient pass reads `2P`, and
bind `r` reads `2P/2^r` and writes `P/2^r` for `r = 0..4`. This gives
18,924,699,648 bytes before counting halo and parameter reads. Later
inductions use `2pD+2W` logical bytes for zeroing, full adjoint passes, and
merging into a weight of `W = 16 * 2^c` bytes. Here `p` includes the sparse
scatter, whose accesses are omitted. The zero writes and merge reads of the
domain account for the scatter's missing full pass in this formula. The
three later affine folds have message sizes 64 MiB, 4 MiB, and 128 KiB.
Each contributes `2P + 3P * sum(2^-r)` for its coefficient pass and `k`
binds, plus `P` for sample answers and `2P` for sample weights. The join
weight interleave adds 8 MiB.

The modeled kernels total 38,652,777,632 logical bytes before and
33,648,971,680 after. At the RTX 5090's 1,792 GB/s peak, streaming those
bytes from device memory would take 21.57 ms and 18.78 ms, respectively.
The ratio subtracts 2.79 ms of idealized bandwidth time. Cache reuse can
lower the bytes required from DRAM. Kernel arithmetic, halo and table reads,
launches, and transcript waits also affect wall time. The three encodes
still evaluate 1,172,832,256 butterflies and 21,823,485 Keccak permutations.
The traffic model alone cannot establish the 35 ms target. [NVIDIA bandwidth specifications](https://www.nvidia.com/en-us/geforce/graphics-cards/compare/?section=compare-16)

### Verification

On macpro, `cargo test -p binary-jolt-cuda --locked whir` passed 69 tests
across the library and integration targets. All-targets Clippy passed with
warnings denied, and `PREFLIGHT_NO_CARGO=1` preflight passed.

On Boat `rf-x86-2`, CUDA 13.4 passed both Clippy commands with `--locked`
and `-D warnings`. The first checked `--features cuda --lib`. The second
checked `--features cuda,test-utils --all-targets`. The job used a 1,800-second
lease, and the EXIT trap stopped the sandbox. The disk reclaimer emitted
working-directory warnings after both checks passed because cleanup had
already removed the temporary checkout.

# T26 router cycle rounds

The CUDA router now skips source lifts for roles whose folded selector
polynomial is zero, reads the folded banks in contiguous stripes, and visits
sparse hosted weight support directly before the first hosted bank write.
The hosted image shares identical support maps and carries field weights derived
from the transcript.

## RTX 5090 baseline

These warm T26 results come from #1070 Vast Run #1 at
`3c638cbde83d1dff32ba7ab9b9554a745cb02851`. This lane starts from its merge
commit `d73d33615e868345b811fa278b78a0b1729741fa`.

| Workload | Router stage | Graph run | Hosted H2D | Stage target |
| --- | ---: | ---: | ---: | ---: |
| `counting_loop/rv64i` | 3.14 ms | 2.14 ms | 0 MiB | Preserve gain |
| `mixed_rv64im/rv64im` | 49.29 ms | 45.80 ms | 20.27 MiB | Preserve gain |
| `real_sha2/rv64im` | 144.17 ms | 142.49 ms | 0 MiB | 45 ms |
| `real_btreemap/rv64im` | 142.51 ms | 140.86 ms | 0 MiB | 45 ms |
| `real_dense_m/rv64im` | 283.88 ms | 252.80 ms | 610.04 MiB | 60 ms |
| `eth_geometry/rv64im` | 327.52 ms | 281.19 ms | 744.03 MiB | 70 ms |

The baseline matched CPU proof bytes for all six workloads and reached
30.21 GiB of measured peak VRAM. The measurements are in
`runs/gpu/rf-gpu-router-cycles-run-floor-native-3c638cbde8-run1/` under the
refactor workspace. The two real workloads with no M records each have about
67.1 million active cycles. Each uploads about 2.06 MiB for this stage. In
contrast, Ethereum and dense M upload their hosted images in 30.85 ms and
24.93 ms respectively, before the graph starts.

## Native graph work

The baseline decodes, lifts, and combines the same trace words in rounds 0,
1, and 2. A T26 run without a repeated suffix visits all 67,108,864 cycles
in each decode round, then streams the folded banks and scans the expanded
trace again for terminal openings. In the first three rounds, lanes reading
one trace word have 16-, 32-, and 64-byte strides. Round 2 reserves 42 KiB
for its two halves and temporary bind values in each 64-thread block,
plus block-reduction scratch. The baseline has no per-kernel counters for
register spills, occupancy, or DRAM transactions.

- In rounds 0 and 1 before the first bank write, the native kernel folds
  selectors first. A linear selector with both endpoints zero vanishes at
  every evaluation node. The kernel can skip all trace-word lifts, row terms,
  and digit terms used only by the affected roles. Bank-writing rounds
  still produce all columns for later binds. The branch role remains active
  whenever either its multiplicative selector or its additive term is present.
- The reply factors out the selector shared by the two quartic roles and
  the memory role. At full support this saves one field multiplication at
  each of the three ordinary evaluation nodes, or 201,326,589 products
  across a nonsingular T26 run. The bound excludes additional savings from
  inactive selectors, zero raw words, and equal bind endpoints. Their rates
  depend on the trace.
- Later rounds stripe each 128-field bank tile by index modulo four.
  A full warp can read 32 consecutive fields per bind-input instruction
  in 16 aligned 32-byte sectors. The previous stride touched 32 sectors
  per instruction. The same total fields are read and written. Cache reuse
  between loads affects the improvement in actual DRAM traffic.
- The native row image packs the two endpoint flags into the upper limb of
  the field that already holds the selector digits. This saves 16 bytes
  per bytecode row, or 8 MiB for Ethereum's 524,288 rows. Its native prepare
  H2D drops from 88.67 MiB to a modeled 80.67 MiB. SHA-2 and B-tree each save
  128 KiB. Dense M saves 8 KiB.

The bank plan still reserves 14 columns including capacity for the additive
selector. At T26 it reserves 5.25 GiB across both banks. The 13 columns
actually present in these cases request 13 GiB minus 1,248 bytes of logical
bank traffic over the whole native run. An ideal stream at 1.79 TB/s takes
7.80 ms for that payload. The three raw decode traversals and endpoint
scan request a further 13 GiB for six trace words and the row index if all
inputs are read. This describes the native arithmetic and memory workload
independently of the hosted upload. It does not predict kernel duration.

## Hosted graph and transfer

The early hosted kernels used to walk every pair for every column and
binary-search each sparse weight stream. Before the first bank write,
the kernel can instead visit each sorted sparse support record and let the
first record in a pair evaluate the entire pair. It uses dense iteration
when a column has fewer pairs than support records. At T26, for a column
with 3,145,725 records, the first five rounds drop from 65,011,712 pair
visits to at most 14,680,052 record or pair visits. The kernel still folds
both halves of each occupied pair before multiplying their polynomials.
Later rounds use an independent bank-reading kernel.

Large sparse streams use a table of packed offsets into 256-cycle buckets.
That bounds the search at the first bank write and in the dense-iteration
path to at most 256 records per bucket. At T26, each eligible directory
takes 1,048,592 bytes. The rule requires at least 1,048,576 sparse entries,
which avoids a directory allocation for small or stall-padded proofs.
The allocation plan uses the compiled image size. The two M cases each
have at most five eligible streams. Five distinct directories would add a
total of 5,242,960 bytes. Ethereum still saves about 3 MiB across native
prepare and hosted upload in that case.

The image builder shares packed indices and the directory whenever sparse
weight columns have identical support, including across different segment
layouts. Each column still has its own field values. If five columns share
the full record support, sharing saves 47.00 MiB for Ethereum and 39.00 MiB
for dense M after the charge for one directory. These are conditional
byte counts. The measured run predates the new image and cannot confirm
the degree of sharing.

The large H2D streams hold per-record endpoint weights and alpha-scaled
weights aggregated by cycle. The expanded trace already supplies raw words
and committed reads to the GPU. The weights also depend on the hosted
slot transcript. In both measured M workloads, the live records have
distinct cycles, and record order groups opcodes while cycle order
interleaves them. Reusing the endpoint payload as a cycle-weight stream
requires the record-rank permutation and the gather coefficient. A compact
device recipe can also evaluate the folded Omega windows in the first
place. Neither follows from a committed row or checkpoint alone.

## Model checked on macpro

```python check-math
T = 1 << 26
field = 16
mib = 1 << 20
gib = 1 << 30
pairs = [T >> (r + 1) for r in range(26)]
assert sum(pairs) * 3 == 201_326_589
assert 3 * 14 * 64 * field == 42 * 1024
assert (T // 4 + T // 8) * 14 * field == 5.25 * gib
bank_bytes = 13 * field * (T // 4 + sum(6 * n for n in pairs[3:]))
assert bank_bytes == 13 * gib - 1_248
assert round(1000 * bank_bytes / 1.79e12, 2) == 7.80
assert 4 * T * (6 * 8 + 4) == 13 * gib
assert 524_288 * field == 8 * mib
assert 8_192 * field == 128 * 1024
assert 512 * field == 8 * 1024
assert (T // 256 + 4) // 4 * field == 1_048_592
assert T // 64 == 1_048_576
assert sum(pairs[:5]) == 65_011_712
assert sum(min(p, 3_145_725) for p in pairs[:5]) == 14_680_052
directory = (T // 256 + 4) // 4 * field
assert 5 * directory == 5_242_960
assert round((8 * mib - 5 * directory) / mib, 3) == 3.000
cases = [(3_145_725, 49_283_056, 47.00), (2_621_435, 40_894_384, 39.00)]
for records, saved_bytes, saved_mib in cases:
    assert 4 * ((records + 3) // 4) * field - directory == saved_bytes
    assert round(saved_bytes / mib, 2) == saved_mib
```

## Verification

- macpro Nextest passed all 99 targeted CUDA-crate tests with `test-utils`.
- macpro Clippy passed for all CUDA-crate targets with `-D warnings`.
- macpro preflight passed with `PREFLIGHT_NO_CARGO=1`. The separate report
  checker passed the arithmetic block above.
- Boat `rf-x86-2` passed both CUDA-feature Clippy checks with `-D warnings`
  under CUDA 13.4.92. The library check took 6m 19s and the all-targets
  check took 4m 07s. The sandbox stopped and saved its snapshot.

The host model uses the same bank stripes and row metadata packing, and
compares the schedule receipt with the CPU round and opening reference.
RTX 5090 timing, epoch-3 proof-byte equality on hardware, peak VRAM,
fallback counters, and preservation of the two stall-padded gains still
need a run of the new build.

# Router slots on dense T26 traces

## RTX 5090 baseline

These warm T26 measurements are from #1071 at `ddff5407c51432547f227e92d7b4764437b729ce`, Vast Run #1. Both `stage-timings.jsonl` files are under `refactor/runs/gpu/rf-gpu-router-slots-floor-native-ddff5407c5-run1`. The remainder subtracts `cuda.router.slots.upload` from `cuda.router.slots` and includes graph submission, device work, and receipt. The run matched CPU proof bytes and peaked at 30,936 MiB of device memory.

| Workload | CPU stage (ms) | GPU stage (ms) | Upload (ms) | Remainder (ms) | H2D (MiB) |
| --- | ---: | ---: | ---: | ---: | ---: |
| `counting_loop` | 323.85 | 7.965 | 0.475 | 7.297 | 4.02 |
| `mixed_rv64im` | 331.25 | 8.114 | 0.590 | 7.306 | 4.35 |
| `real_btreemap` | 449.68 | 37.547 | 0.501 | 36.826 | 4.40 |
| `real_dense_m` | 353.26 | 51.848 | 0.682 | 50.855 | 4.52 |
| `eth_geometry` | 450.20 | 56.409 | 1.674 | 54.464 | 28.39 |
| `real_sha2` | 387.29 | 60.569 | 0.500 | 59.855 | 4.40 |

SHA-2 has 67,106,689 active cycles and zero M records. Its 13-bit bytecode and 14-bit RAM address domains fit the narrower trace layout. Ethereum's 2^19 bytecode rows account for 24 MiB of its upload at 48 bytes per row. SHA-2 still spends 5.391 ms more than Ethereum inside the stage after upload. All workloads run 2,097,152 warp tiles. The synthetic cases have repeated stall rows and fewer nonzero source words and selector groups. The stage timers include all kernels and do not resolve atomic stalls.

## Cycle fold

- The host compiles aligned indicator sources to masked reads of the resident committed words. The trace stores one bit per committed indicator. `SourceParts::from_checked_bits` checks the one-hot encoding of digit chunks during witness replay. The fold only decodes committed digits that the remaining selectors or general `Bits` readers need. Row digits already occupy eight bytes of the bytecode row, and the fold uses that word directly. General `Bits` readers retain the digit lookup tables. The launcher uses a smaller packed-digit reader when at most eight committed columns need decoding.
- For NextPC under a row-determined selector, the row pass folds the bytecode fall-through PC and the cycle pass folds `next_pc XOR fall_through_pc`. Each receives the same equality weight. The residual is zero on fall-through cycles and includes the full correction for taken or indirect branches. Out-of-range bytecode rows use a zero predictor. The two terms sum to the original source at every folded bit.
- The scatter stores source bit 32 and stores each higher bit XORed with bit 32. A source and selector group whose words are zero- or sign-extended at bit 32 needs at most one nonzero field in the upper half. A nonzero sign-extended group needs two 64-bit atomics for that half, down from 64. The shard merge broadcasts the XOR of bit-32 partials within the high-half warp and restores the original bits before short rounds read the fold. The low six slots hold source bits in every supported shape, so the merge loads each partial once. The program also uploads one base index per source word using that slot order.
- The row histogram uses warp XOR reduction for equal row indices. One lane issues the pair of atomic XORs for each nonzero row contribution. The cycle fold builds its shared subset tables only when a source has a selector group with at least five contributing lanes. Separate 32-bit limb arrays give consecutive masks distinct banks within each limb. A selector's fold offset is computed before the source loop and shared by the lanes in that group.

## Traffic and budget

The dense single-sheet streaming reference is 84 bytes per cycle for six 8-byte trace words, one 4-byte bytecode index, and one 32-byte committed row. These are 5.25 GiB, or 3.15 ms at 1.792 TB/s. Trace words and indices are cycle-contiguous and coalesce across a warp. Committed-word reads step by the 32-byte row stride unless cached sectors are reused. Bytecode addresses follow the executed instruction sequence, with possible duplicate lanes and scattered sectors. The reference omits those bytecode gathers, equality reads, cache effects, and atomic traffic. The split equality table occupies 256 KiB at T26. The cycle fold still performs 67,108,864 F128 multiplications, with six `clmad` instructions per multiplication. The reference throughput of 136.3 billion reduced F128 products per second gives 0.49 ms at full utilization.

At T26 the 2,048 blocks have eight warps each and run 128 grid-stride iterations. The old kernel constructed 128 subset entries per tile, or 4 GiB of logical shared stores for T26. The current kernel has that worst case, with zero subset entries for tiles whose groups all have at most four contributing lanes. The dynamic fold declares 21,280 shared bytes per block. The compiled SM120 cubin uses 22,304 shared bytes per block and 64 registers per thread. Under a 100 KiB shared-memory and 65,536-register budget, both allocations allow up to four blocks, or 32 warps, per SM. Achieved occupancy depends on the workload. Each nonzero encoded `(tile, pass, word, selector, bit)` contributes two 64-bit atomics, plus two per nonzero histogram bucket in a tile. Warps contend when they update the same field in a shard. Increasing the shard count would trade fewer collisions for more clear and merge traffic.

The layout reserves the same scratch as #1071, `16 × shards × (fold_fields + bytecode_rows + 1)` bytes. With 245,888 fold fields and 16 shards this gives 60.156 MiB at 512 bytecode rows, 62.031 MiB at 8,192 rows, and 188.031 MiB at 524,288 rows. Clearing and reading the Ethereum partials and writing the merged fold has an ideal streaming cost of 0.22 ms. The fold adds no trace-sized allocation, trace preprocessing pass, or captured launch. Its upper-half reconstruction uses four 32-bit shuffle operations per high-half warp. Source-base compression saves 6,300 upload bytes for the five canonical RV64IM shapes, before counting changes to the bit readers.

```python check-math
T = 1 << 26
sm_blocks = 2048
warps_per_block = 8
assert T // (sm_blocks * warps_per_block * 32) == 128
assert T // 32 == 2_097_152
assert (T // 32) * 128 * 16 == 4 * 2**30
assert 6 * T == 402_653_184
assert round(T / 136.3e9 * 1000, 2) == 0.49
assert (2**13 + 2**13) * 16 == 256 * 1024
assert T * (6 * 8 + 4 + 32) / 2**30 == 5.25
assert round(T * 84 / 1.792e12 * 1000, 2) == 3.15
fold = 64 * (16 * 64 + 1 * 512 + 2 * 128 + 4 * 512 + 2)
assert fold == 245_888
scratch = [16 * 16 * (fold + rows + 1) for rows in (512, 8192, 524288)]
assert [round(n / 2**20, 3) for n in scratch] == [60.156, 62.031, 188.031]
assert round((scratch[-1] * 2 + fold * 16) / 1.792e12 * 1000, 2) == 0.22
assert 6 * 112 + 32 * 4 + 8 * (32 + 128) * 16 == 21_280
assert 100 * 1024 // 22_304 == 65_536 // (64 * 8 * 32) == 4
assert 4 * 63 * (16 + 1 + 2 + 4 + 2) == 6300
assert 524288 * 48 == 24 * 2**20
assert 30_936 < 31 * 1024
assert abs((60.355 - 0.500) - (56.138 - 1.674) - 5.391) < 1e-9
```

## Validation

Mac Pro passed the 93 targeted tests, strict Clippy, and preflight. The CPU/device model compares all five reconstructed fold buffers and the short-round receipt on RV64I and configuration mask 63. Boat `rf-x86-2` passed both CUDA Clippy commands, for the library and all targets. The stop trap shut down the box. The SM120 resource counts above come from `cuobjdump` on that build.

The warm RTX 5090 timing, proof-byte parity, peak VRAM, and CPU fallback count remain unmeasured for this revision.

# BitZ setup and host bridge at T26

The changes remove a second serial gather of the M records, reduce the number
of CUDA submissions for the exponent forests, and cut host work in committed
row placement and cycle registration. The prime grind fits within the existing
arena alignment. The targets require warm RTX 5090 measurements.

## Baseline

The worktree starts at `ed8ee63044914e8889d0aaac56003d7907414153`. The
reference timings come from PR #1066 Run #1 at `141be83c2d580176ea6944ad6c63e4acd54ac253`
in `real-workloads/stage-timings.jsonl`. That build also retained the trace
codeword through opening. These values describe that run.

| Warm RV64IM T26 span | `eth_geometry` | `real_dense_m` | Target |
| --- | ---: | ---: | ---: |
| `rv64i.family.setup` | 630.07 ms | 557.11 ms | 150 ms |
| `bitz.witness` | 341.44 ms | 277.87 ms | Included in setup |
| `bitz.exponent` | 69.34 ms | 67.19 ms | Included in setup |
| `bitz.native_columns` | 73.79 ms | 53.04 ms | Included in setup |
| `bitz.sparse.comparison.aggregate` | 50.52 ms | 51.34 ms | Included in setup |
| `mext.witness.committed_rows` | 222.45 ms | 291.89 ms | 60 ms |
| `rv64i.family.router_cycles` | 150.23 ms | 140.40 ms | 40 ms |

## Changes and cost model

- **BitZ ingress.** The first witness pass takes about 13 ms on both
  workloads and builds the packed logical witness used by the split
  evaluator. The old CUDA path then gathered the native records again,
  built a temporary vector per opcode, consolidated the vectors and cycle
  pointers in a second payload allocation, and copied that payload into the
  pinned slots. The new path reads the prepared logical bits in class-local
  rank order and writes them and the retained cycles directly into the
  existing pinned slots. It preserves the old alignment and zero padding.
  The compact payload remains 109.00 MiB on Ethereum and 94.50 MiB on dense M.
  At 14 GiB/s the bulk transfer alone takes 7.60 ms and 6.59 ms. The measured
  341.44 ms and 277.87 ms include the original witness pass. The modeled
  transfer time excludes host traversal, the first pass, and synchronization.
- **Exponent and late proof.** The root graph replaces 44 kernel submissions
  and 11 root readbacks with one graph submission and one readback. Each
  existing layer graph now includes its forest preparation before the first
  scheduled producer. With six layers the exponent stage should use seven
  host submissions, down from 205. The estimate counts the same numerical
  kernels as graph nodes and assumes the same transcript schedule. The late
  stage fills its 24 MiB record table in parallel directly in the pinned
  slots, preserving all members and leading dummy rows. The late transfer
  alone takes 1.67 ms at 14 GiB/s. Both changes retain the existing field
  operation counts. At 1.79 TB/s, the HBM write lower bounds for ingress and
  late staging total 0.078 ms on Ethereum and 0.069 ms on dense M. Those
  bounds cover writes by the transfers only. They do not price the unchanged
  BitZ arithmetic or predict the whole stage.
- **Committed rows.** Both cases use one sheet of `2^26` 32-byte rows
  (2 GiB). The baseline allocates and populates that sheet in 100.98 ms on
  Ethereum and 193.51 ms on dense M. The binary writer takes under 2 µs on
  each workload. The remaining 121.47 ms and 98.38 ms include the M placement
  pass. The same-layout case now bulk-copies directly into the first-touch
  allocation. Layout changes still recode the trace rows. Advice and packed
  pointers are written by disjoint parallel row slices using the admitted
  placement and retained cycles. Copying a full sheet requires at least
  66.67 GiB/s to read and write 4 GiB in 60 ms, before page faults, recoding,
  and M placement. The two cases require a 3.71× and 4.86× total speedup.
- **Cycle registration.** The bridge writes segmented supports directly,
  shares its sorted traversal across sources with the same support, and
  expands contiguous equality weights in blocks. It eliminates a temporary
  32-byte entry per supported record per source, up to 96.00 MiB on Ethereum
  and 80.00 MiB on dense M for one source with full support. The bridge also
  reuses fetch validation for canonical replayed trace rows during native
  column registration. Supplied rows still go through the fetch checks.
  The router target requires a 3.76× speedup on Ethereum and 3.51× on dense M.

The reference arena was 32,008,198,400 bytes (29.81 GiB) on Ethereum and
20,700,366,592 bytes (19.28 GiB) on dense M. The new root result reuses the
existing layer slot table before layer zero. The payload and late row uploads
reuse the existing pinned slots and device buffers. The arena delta from
these changes is zero bytes. The reference arena has about 0.69 GiB of
headroom under the stricter 30.5 GiB arena cap. Measured peak device usage
also includes runtime allocations and needs a hardware measurement.

The reference family setup has about 95.0 ms (Ethereum) and 107.7 ms
(dense M) outside the four affected spans shown in the table. With the
rest unchanged, the new ingress, exponent, native-column registration, and
late aggregate would together need to fit in 55.0 ms and 42.3 ms,
respectively. Saved host submissions do not establish those wall times.

```python check-math
from math import isclose

GiB = 1 << 30
MiB = 1 << 20

def align(value, unit):
    return (value + unit - 1) // unit * unit

def compact(records, bits):
    end = 0
    for width in bits:
        end = align(end, 16) + records * ((width + 7) // 8)
        end = align(end, 4) + 4 * records
    return align(end, 16)

eth = compact((1 << 20) - 1, [256, 256, 258])
dense = compact((1 << 19) - 1, [256, 256, 256, 258, 320])
late = 24 * MiB
assert (eth, dense) == (114_294_688, 99_090_272)
assert round(eth / (14 * GiB) * 1000, 2) == 7.60
assert round(dense / (14 * GiB) * 1000, 2) == 6.59
assert round(late / (14 * GiB) * 1000, 2) == 1.67
assert round((eth + late) / 1.79e9, 3) == 0.078
assert round((dense + late) / 1.79e9, 3) == 0.069
assert round(4 / 0.060, 2) == 66.67
assert [round(value / bound, 2) for value, bound in
        [(222.454589, 60), (291.886163, 60), (150.228129, 40), (140.403283, 40)]] == [
            3.71, 4.86, 3.76, 3.51,
        ]
assert isclose(32 * 3_145_725 / MiB, 96, abs_tol=0.001)
assert isclose(32 * 2_621_435 / MiB, 80, abs_tol=0.001)
assert round(32_008_198_400 / GiB, 2) == 29.81
assert round(20_700_366_592 / GiB, 2) == 19.28
assert round(30.5 - 32_008_198_400 / GiB, 2) == 0.69
assert 32_008_198_400 < 30.5 * GiB < 31 * GiB
assert 1 + 6 == 7
for baseline, affected, residual_budget in [
    (630.066523, (341.436272, 69.338569, 73.793411, 50.519210), 55.0),
    (557.109466, (277.870954, 67.193013, 53.039875, 51.341015), 42.3),
]:
    assert round(150 - (baseline - sum(affected)), 1) == residual_budget
```

## Verification

| Check on macpro | Result |
| --- | --- |
| `cargo nextest run --cargo-quiet --locked --features test-utils -p binary-jolt-prover -E 'test(/bitz\|mext\|family\|relayout/)'` | 257 passed, 953 filtered out |
| `cargo nextest run --cargo-quiet --locked --features test-utils -p binary-jolt-cuda -E 'test(/bitz\|budget/)'` | 69 passed, including one nextest leaky-process warning, and 1,148 filtered out |
| `cargo nextest run --cargo-quiet --locked -p binary-jolt-pcs -E 'test(parallel)'` | 3 passed, 128 filtered out |
| `cargo clippy --locked -p binary-jolt-prover -p binary-jolt-cuda --features test-utils --all-targets -- -D warnings` | Passed |
| `python3 "$RF/tools/check_gpu_report_math.py" report.md` | 3 blocks passed |
| `PREFLIGHT_NO_CARGO=1 "$RF/tools/preflight.sh" "$PWD"` | 12 checks passed, including 73 inventory tests with 6 skips |

The prover suite covered the epoch-3 proof-byte fixtures, the retained-record
placement against canonical cells, and the compact copy across both logical
layouts. The CUDA crate tests on macpro exercised the host and mock-device
paths. `cargo fmt --all --check` and `git diff HEAD --check` passed. The
prune script rejected the absent `target` argument supplied in the brief.
The following command reclaimed 3.4 GB and 676 stale units.

```bash
RF=/Users/quangdao/Documents/SNARKs/jolt-binary-research/refactor
CARGO_TARGET_DIR=/Users/quangdao/Documents/SNARKs/rf-wt/.target-rf-gpu-bitz-setup-floor
python3 "$RF/tools/prune-units.py" --keep 1 --min-age-min 0 "$CARGO_TARGET_DIR"
```

The Linux CUDA Clippy run uses Boat `bx_nuzfuxwe` with CUDA 13.4 and a
30-minute TTL. The sandbox has no NVIDIA device. The audit binary built
successfully on `personal-dev.exe.xyz` with
`cargo build --locked --jobs 4 --profile gpu-bench --features cuda,test-utils -p binary-jolt-cuda --example gpu_stage_audit`.
Its SHA-256 is `aa9b2cae284283a44697354cf32bcc46b862b8ce7c93a67a85197a5739ec5ab4`.
The detached RTX 5090 audit runs `gpu_stage_audit --out <dir> --max-log-t 26 --real-workloads --filter <workload>/rv64im/T26`
for both workloads and records every span and a device-memory sample every
100 ms. Both workloads completed successfully.


## First RTX 5090 run

The four proofs matched CPU proof bytes, and all device-route and fallback
checks passed. The table lists warm wall times in milliseconds.

| Span | Ethereum | Dense M | Target |
| --- | ---: | ---: | ---: |
| `rv64i.family.setup` | 191.15 | 293.35 | 150 |
| `bitz.witness` | 19.41 | 25.44 | Included in setup |
| `bitz.exponent` | 62.07 | 68.61 | Included in setup |
| `bitz.native_columns` | 0.01 | 0.03 | Included in setup |
| `bitz.sparse.comparison.aggregate` | 3.41 | 15.52 | Included in setup |
| `mext.witness.committed_rows` | 296.92 | 324.93 | 60 |
| `mext.witness.committed_rows.allocate` | 284.19 | 311.08 | Included in committed rows |
| `rv64i.family.router_cycles` | 147.28 | 133.88 | 40 |

The exponent stage used 7 CUDA submissions on each workload. BitZ arithmetic
used 46. Both runs fit the device budget. Ethereum planned 30,180.26 MiB
(29.47 GiB) and peaked at 30,935 MiB (30.21 GiB). Dense M planned
23,452.58 MiB (22.90 GiB) and peaked at 24,207 MiB (23.64 GiB). The RTX 5090
instance was `65207969` with a 60 GB disk at the reported running rate of
$0.817/hour. The runner destroyed it after copying both receipts. The balance
was $12.29 on release. The baseline was a separate run with a different WHIR
codeword policy, so the timings are cross-run comparisons.

Both CUDA 13.4 lint commands completed successfully on `bx_nuzfuxwe`.
The stop trap submitted a stop request.

- `cargo clippy --locked -p binary-jolt-cuda --features cuda --lib -- -D warnings`
- `cargo clippy --locked -p binary-jolt-cuda --features cuda,test-utils --all-targets -- -D warnings`

## Follow-up based on measured costs

The second pass adds Linux large-page advice for fresh committed rows,
searches active router windows directly, uses the known ordering of canonical M
cycle tiles, and runs the public prime nonce search on the device. The prime
search reuses the WHIR grind kernel and increases the BitZ guard by 208 payload
bytes. The prover still checks and absorbs each returned nonce through its
existing transcript and performs the same sampler retries. The large-page
request is best-effort. Allocation still reads and writes the same 2 GiB table
when it copies native rows. macpro passed with 253 prover, 69 CUDA crate,
and 3 PCS tests. Both Boat CUDA Clippy commands passed on retry. The first
follow-up RTX 5090 rental timed out during startup and the runner released it.

## Second RTX 5090 run

The runner completed both workloads on instance `65216530`, an RTX 5090 on
an EPYC 7B13 host with transparent huge pages set to `madvise`. Both cold
and warm proofs matched CPU bytes for each workload. The device-route and
fallback checks passed. The runner destroyed the instance after copying the
receipts. The actual running rate was $0.813/hour and the balance was $11.18
on release. The audit binary SHA-256 is
`f970b4af939602f7e2ba2d71194b30cbb90c87a4c38da3a6b8d9c2ac902529b2`.

| Warm span in ms | Ethereum | Dense M | Target |
| --- | ---: | ---: | ---: |
| `rv64i.family.setup` | 193.44 | 210.76 | 150 |
| `bitz.witness` | 29.02 | 27.38 | |
| `bitz.prime` | 0.21 | 0.29 | |
| `bitz.bridge_splits` | 33.26 | 31.99 | |
| `mext.witness.committed_rows` | 131.52 | 119.67 | 60 |
| `mext.witness.committed_rows.allocate` | 109.74 | 94.82 | |
| `rv64i.family.router_cycles` | 283.99 | 265.01 | 40 |
| `bitz.bridge.cycle_record_weights` | 226.12 | 214.35 | |
| `bitz.bridge.cycle_source_supports` | 44.99 | 37.80 | |

The allocation span contains Ethereum relayout and dense M's same-layout
copy. The second host differs from the first in CPU model and socket count,
and the two audit runs lack an isolated A/B comparison. The second run
locates the router cost in record weights. Cycle order took 2.74 ms on both
workloads. The arena plans were unchanged at 30,180.26 and 23,452.58 MiB.
Sampled peaks were 30,936 and 24,208 MiB.

## Same-host comparison

The third audit ran both binaries on the same EPYC 7B13 and RTX 5090 instance
`65221306`. All eight cold and warm proofs matched CPU bytes. The device-route
and fallback checks passed. The runner destroyed the instance after copying
the receipts. The balance was $10.49 on release. The third audit binary
SHA-256 is `acb06fa9a5cc461951b81693da5fd8b4d191ca333babdd5b6b6ebb9052a3d78e`.

| Warm span in ms | Ethereum pass 2 | Ethereum pass 3 | Dense M pass 2 | Dense M pass 3 |
| --- | ---: | ---: | ---: | ---: |
| `rv64i.family.setup` | 187.97 | 185.45 | 206.64 | 200.74 |
| `bitz.bridge_splits` | 28.99 | 26.43 | 31.95 | 26.80 |
| `mext.witness.committed_rows` | 125.38 | 128.95 | 119.34 | 119.22 |
| `rv64i.family.router_cycles` | 278.30 | 436.81 | 273.37 | 384.89 |
| `bitz.bridge.cycle_record_weights` | 219.96 | 378.13 | 227.80 | 342.31 |

Pass 3 moved the original split scan alongside auxiliary CUDA evaluation.
The CUDA comparison reuses equality factors and combines same-bin warp
contributions before updating the histogram. A full 256-record block with
20 equality coordinates uses 576 equality field multiplications, down from
5,120. The record rounds reuse factors shared by their interpolation nodes.
Pass 3 used the same arena sizes and peaked at 30,930 MiB on Ethereum and
24,202 MiB on dense M.

The router regression was concentrated in the new large-job weight evaluator.
The next build restores per-tile accumulation and reuses one scratch vector
per worker. It also restores direct recoding after the lookup-based recoder
left Ethereum allocation time essentially unchanged. The same-layout bulk
copy and Linux huge-page advice for committed rows remain in use.

## Fourth RTX 5090 run

The audit ran on instance `65224904`, an EPYC 7C13 host with an RTX 5090.
Both binaries matched CPU proof bytes for all eight cold and warm proofs.
No fallbacks occurred. The pass 4 binary SHA-256 is
`be2d9e184251347188315189e4092ee24184e69544a74f3f0329c2c608d93859`.

| Warm span in ms | Ethereum pass 2 | Ethereum pass 4 | Dense M pass 2 | Dense M pass 4 |
| --- | ---: | ---: | ---: | ---: |
| `rv64i.family.setup` | 278.72 | 281.94 | 270.20 | 302.74 |
| `mext.witness.committed_rows` | 1,328.50 | 2,281.98 | 395.66 | 434.95 |
| `rv64i.family.router_cycles` | 218.19 | 1,199.20 | 216.28 | 229.62 |

The arena sizes matched the earlier runs, but the GPU-wide sampler saw
32,063 MiB for pass 2 and 31,829 MiB for pass 4 on Ethereum. The same samples
showed background device use around 1 GiB outside the audit process's
lifetime. The device-wide measurements alone do not establish the audit
process peak. The runner destroyed the instance after collecting the
receipts. The balance was $10.04 on release.

Mac Pro verification passed on the final source. The Boat overlay left a
previous copy of `projection.rs` on the box, which caused its first Clippy
command to fail. The second command lost its SSH connection while waiting
for Cargo's build lock. A full source sync corrected the stale copy. Its
SSH command lost the sandbox during compilation. The Boat API runner then
passed library Clippy. The all-targets command passed in 3m 31s with a
separate build directory after the shared Cargo build lock held up the first
attempt. Both commands exited zero on `bx_nuzfuxwe` with the final source.
The stop operation completed.

```python check-math
threads = 256
coordinates = 20
assert threads * coordinates == 5120
assert 16 * 4 + 16 * (coordinates - 4) + threads == 576
assert 31 * 1024 > max(30936, 24208)
assert 30.5 * 1024 > max(30180.2607421875, 23452.5830078125)
```

## Process-level VRAM check

The same final binary ran on instance `65227185`, an RTX 5090 with a Ryzen 9
9950X host. All four cold and warm proofs matched CPU bytes and recorded
zero fallbacks. The device route ran all seven audited operations in each
proof. Unaccounted wall time was below 0.002% in all four GPU proofs. The
runner destroyed the rental after collecting the receipts. The balance
was $9.94 on release at an actual running rate of $0.822/hour.

| Warm span in ms | Ethereum | Dense M | Ceiling |
| --- | ---: | ---: | ---: |
| `rv64i.family.setup` | 1,044.40 | 1,303.76 | 150 |
| `bitz.witness` | 67.47 | 56.50 | Included in setup |
| `bitz.exponent` | 601.69 | 614.63 | Included in setup |
| `mext.witness.committed_rows` | 277.04 | 275.04 | 60 |
| `rv64i.family.router_cycles` | 117.27 | 92.96 | 40 |

Setup used 47 host CUDA submissions, and the exponent stage used seven.
The exponent interval took about 66 ms in the previous run. The reason for
the longer device interval on this host is unverified. Neither final run
met any of the three timing ceilings. Router registration was shorter than
the reference in the process-level check, with 68.78 and 52.18 ms in weight
materialization alone. The committed-row allocation took 232.18 and 229.86 ms.
The full proofs used 193 and 199 host CUDA submissions, above the contract's
100-submission target for a complete chunk.

At 100 ms sampling intervals, Ethereum's benchmark process used up to
30,920 MiB, and the device-wide peak was 30,930 MiB (30.21 GiB). Dense M's
process used up to 24,192 MiB, and the device-wide peak was 24,202 MiB
(23.63 GiB). The arena plans were 30,180.26 and 23,452.58 MiB.

```python check-math
MiB_per_GiB = 1024
for planned, process, device in [(30180.2607421875, 30920, 30930),
                                 (23452.5830078125, 24192, 24202)]:
    assert planned < 30.5 * MiB_per_GiB
    assert planned <= process <= device <= 31 * MiB_per_GiB
assert [round(peak / MiB_per_GiB, 2) for peak in [30930, 24202]] == [30.21, 23.63]
assert (1044.4021 > 150 and 277.0393 > 60 and 117.2694 > 40)
assert (1303.7638 > 150 and 275.0387 > 60 and 92.9584 > 40)
```

## RTX 5090 Vast Run #1 (`88a779f002`)

Clean RTX 5090 verification passed (`rc=0`, `audit.rc=0`, `303/303` native CUDA tests, `2/2` smoke tests, and `4/4` Compute Sanitizers with `skipped: none`, `46/46` `proof_bytes_equal=True`, peak VRAM `30,930 MiB`, zero T26 host fallbacks, pre-existing `bitz_aux` T16 `cuda.memory.bytecode.cpu` `17.07/16.64 ms`). Warm T26 timings (`missed target` vs `<= 150 / <= 60 / <= 40 ms` ceilings): `eth_geometry` `rv64i.family.setup` `187.55 ms` (`bitz.witness` `34.48 ms`, `bitz.exponent` `65.56 ms`), `mext.witness.committed_rows` `167.14 ms`, `rv64i.family.router_cycles` `74.22 ms`, `prove_total` `2,297.10 ms`; `real_dense_m` `rv64i.family.setup` `178.26 ms`, `mext.witness.committed_rows` `85.47 ms`, `rv64i.family.router_cycles` `65.26 ms`, `prove_total` `1,276.45 ms`.

After syncing with `feat/binary-jolt`, `search_suffix` in `grind.rs` now uses
the launcher's `GRIND_BATCH` to validate the cursor returned by CUDA. The
updated branch awaits clean RTX 5090 verification in Vast Run #2.

## RTX 5090 Vast Run #2 (`858ddd00f9`)

Clean RTX 5090 verification passed (`rc=0`, `audit.rc=0`, `307/307` native CUDA tests, `2/2` smoke tests, and `4/4` Compute Sanitizers `skipped: none`, `46/46` `proof_bytes_equal=True`, `0` T26 `*.cpu` spans alongside pre-existing `bitz_aux` T16 `cuda.memory.bytecode.cpu` `12.01/12.13 ms`, peak `smi.csv` VRAM `27,982 MiB` / `27.33 GiB`, `eth_geometry/rv64im/T26` planned `20,733.42 MiB`). Warm `eth_geometry/rv64im/T26` timings (`missed target` vs `<= 150 / <= 60 / <= 40 ms` ceilings): `rv64i.family.setup` `155.59 ms` (`bitz.witness` `18.53 ms`, `bitz.arithmetic` `153.63 ms`), `mext.witness.committed_rows` `96.77 ms` (`real_dense_m` `36.14 ms`), `rv64i.family.router_cycles` `49.29 ms`, `prove_total` `1,383.75 ms` GPU vs `14,049.58 ms` CPU (`10.15x`).

## PR #1046 Pure Module Split Verification

- The split moves the CUDA stage audit example and device budget into submodules. The split preserves kernel behavior, math, budget and schedule logic, CLI behavior, and output formats.
- On macpro, all 13 stage audit tests passed. The `budget` filter passed 25 tests across the CUDA library (21), integration tests (2), and audit example (2). Host Clippy passed with `--all-targets --locked -- -D warnings`.
- Verification follows Rule 31, which exempts this structural split from a Vast run.

# Native continuation R3

Vast Run #1 tested `4c92244740`. The native suite passed 306 of 308 tests.
The full-native advised fixture missed expansion at cut 0, and the
heterogeneous RV64IM fixture missed expansion at cut 2. Both cuts use a
store loop that records more than one explicit RAM read per four cycles.
The native fixtures now reserve one tape word per cycle. The host
regression exercises the old tape refusal and checks the expanded words
and bytecode indices. The sampled RV64IM fixture checks snapshot and wire
parity without reserving expansion.

The separate T26 continuation audit ran both cuts on CUDA with zero memory
fallbacks. Both proof wires and the snapshot certificate matched the CPU.
Measured peak VRAM was 26,376 MiB (25.76 GiB).

| Cut | CPU proof | GPU proof | Speedup | Total submissions | BitZ | Outside BitZ |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 12,868.41 ms | 1,792.78 ms | 7.18× | 234 | 153 | 81 |
| 1 | 12,528.73 ms | 1,478.03 ms | 8.48× | 146 | 75 | 71 |

Both cuts satisfy the revised launch bounds. The audit requires fewer
than 100 submissions outside BitZ and fewer than 180 inside BitZ until
#1079 collapses BitZ setup launches.

The warm Ethereum T26 audit recorded 2,705.77 ms for `prove_total`.
Its top-level spans covered 2,547.98 ms, leaving 157.79 ms (5.83%)
unaccounted for. The spans counted every CUDA submission and transfer.
The prover now measures the release of the fresh witness admission in
`rv64i.admission_drop`, inside the proof timer. The admission can hold
the last reference to the committed trace rows. Run #1 did not record
the release duration. The remaining gap needs a fresh GPU measurement.

```python check-math
cuts = [
    (12868.408113, 1792.783119, 234, 153, 81, 7.18),
    (12528.729665, 1478.028569, 146, 75, 71, 8.48),
]
for cpu_ms, gpu_ms, total, bitz, other, speedup in cuts:
    assert round(cpu_ms / gpu_ms, 2) == speedup
    assert total - bitz == other < 100
    assert bitz < 180
assert round(26376 / 1024, 2) == 25.76
prove_total_ms = 2705.768536
top_level_ms = 2547.981909
gap_ms = prove_total_ms - top_level_ms
assert round(gap_ms, 2) == 157.79
assert round(100 * gap_ms / prove_total_ms, 2) == 5.83
```

## Phase 4 trace expansion and Spartan outer

The #1079 Run #2 receipt at `858ddd00f9` gives these warm RV64IM T26 times.
Each outer graph used one host submission and 167 graph nodes. The Ethereum
proof took 1,383.75 ms overall, and its outer stage uploaded 138.09 MiB.

| Workload | Expand build (ms) | Expand upload (ms) | Expand run (ms) | Outer resident (ms) | Outer graph (ms) | Spartan outer total (ms) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `eth_geometry` | 102.20 | 6.44 | 8.37 | 13.56 | 26.60 | 166.72 |
| `real_btreemap` | 79.13 | 4.46 | 5.96 | 6.62 | 26.51 | 128.37 |
| `real_sha2` | 94.38 | 3.60 | 5.50 | 7.29 | 26.69 | 143.58 |
| `real_dense_m` | 69.02 | 1.48 | 5.15 | 6.01 | 26.38 | 109.64 |

The builder now reads the six base trace columns in place. It still validates
the CPU fetches and compares its committed-row replay against the CPU words,
including when it must emit patches. Each segment records its register entry
values from the first read of each register. The replay always reads the
destination before a write, which also makes the initial value of an unread
register irrelevant. The builder carries the last RAM index-zero read between
segments, counts the explicit reads before each segment's first index-zero
read in parallel, and initializes the final tape in place. The tape order,
patch order, and capacity checks are preserved. The new
`cuda.trace.expand.build.{statics,replay,assemble}` spans time the static
table, the parallel replay, and tape assembly. The last two spans record
the number of cycles before the constant suffix.

The CUDA expansion selects the six-word or delayed-word variant once per
launch. The six-word variant skips two position chunks and the shuffles for
the delayed words. Both variants shuffle the fetched PC from the adjacent
lane. Only the last valid lane in each warp step decodes a successor from
the committed rows when the successor lies inside the trace.

### Trace expansion traffic and operations

Let `T` be the trace length, `P` the prefix length, `S = ceil(P / 1024)`
the checkpoint count at T26, `Q` the tape words, `M` the patches, and `N`
the static bytecode rows. Expansion uploads
`24N + 272S + 8*ceil(P/64) + 8Q + 16M` bytes. It writes `52T` bytes
for six trace words and the bytecode index. The optional RAM trace adds
`8T` bytes. At T26 the two output footprints are 3.25 and 3.75 GiB,
with write-only times of 1.95 and 2.25 ms at 1.79 TB/s.

For an RV64IM prefix, let `D_bc` and `D_ram` count 64-bit committed-row
loads for one bytecode and RAM index decode, counting a chunk that crosses
a word boundary twice. In addition to the output writes, the prefix reads
`8P*(1 + D_bc + D_ram)` bytes for increments and index indicators, up to
`16P` bytes for the two static fields, and at most
`8*ceil(P/32)*(1 + D_bc)` bytes for the successor lookup at warp-step
boundaries. Checkpoints, the bitmap and tape contribute the same logical
input payload as their uploads. Each patch reads 16 bytes and writes 8.
The suffix kernel can read its constant packed RAM input once per block.
These counts model load and store payload. Cache hits and repeated or
partially used memory sectors affect the HBM traffic.

Expansion uses no field multiplications. Each prefix index decode uses one
population count per index bit. The RV64IM variant removes six population
counts and five delayed-word shuffles per prefix cycle, plus the delayed
word setup at segment boundaries. The prefix requires one expansion grid,
and the suffix and patch grids each run if present. All three use the same
host expansion submission, with five compact tables uploaded beforehand.

```python check-math
T = 1 << 26
bw = 1.79e12
assert 52*T == 3_489_660_928
assert 60*T == 4_026_531_840
assert (52*T / 2**30, 60*T / 2**30) == (3.25, 3.75)
assert [round(b * T / bw * 1000, 2) for b in (52, 60)] == [1.95, 2.25]
assert 8 * (32 + 2) == 272
assert 2 * 3 == 6
assert round(856.78 / 166.72, 2) == 5.14
assert round(166.72 / 12, 2) == 13.89
assert 856.78 / 45 > 18
```

### Spartan outer traffic and operations

The resident producer verifies the regular-row relation `C = A & B` and
stores `(A, B)` in one aligned 16-byte entry. The graph reconstructs the
third word on read. The uploaded fallback keeps three words, and irregular
cycles still supply their exact field rows through the patch path. A zero
flag lets the graph skip packed reads and arithmetic for all-zero rows.
The decode kernel still initializes the corresponding dense bank entries.
The resident producer also uses direct comparisons for recognized static PC
forms, elides identity residuals, and skips the irregular-index read when the
status reports zero entries. It evaluates the irregular cycles in parallel
and stages their field rows in cycle order. The
`cuda.outer.resident.patches` span records the index read and evaluation time.

In the dense T26 model, six row rounds and two decode passes read
`8 * 17T` packed bytes, down from `8 * 25T`, including one flag byte per
cycle in each pass. The two decode passes write `24T` bytes of dense banks.
The 24 fused rounds each read four and write two 48-byte triples per
output pair. They process `T/4 - 1` pairs in total. The terminal reads 96
bytes, for `96T - 192` bank bytes overall. These packed and bank streams
have a combined 8.70 ms bandwidth floor at 1.79 TB/s, down from 11.10 ms.
The producer writes 1,140,850,688 bytes including flags, down from
1,677,721,600 bytes. The graph model excludes cached equality tables,
the sparse patches and partial replies, and skips no zero cycles.

For checked regular rows, the first row round needs one weighted moment
where it used to compute three. The packed decode derives the product
correction from the existing pair tables in rounds 1–3. Together these
changes remove eight 16-byte shared lookup reads per regular nonzero
cycle in each of four rounds, up to 32 GiB of shared-memory payload at
T26. Shared traffic is separate from the HBM model. The dense main loops
use `34T - 12` field products or accumulated products, down from
`36T - 12`, excluding high equality weights, the direct small-window
weight evaluation, reductions and the terminal.
The resident producer uses integer bit operations and no field products.

The outer path retains the resident producer submission and a single graph
submission. It keeps the existing arena reservation for the fallback.
The baseline planned 20,733.42 MiB for the Ethereum proof, with a
27,982 MiB device-wide peak across the full run. Neither change requests
an additional arena region. The lane targets 20 ms for expansion build,
5 ms for the resident producer, 14 ms for the outer graph, and 45 ms total.
The contract's 12 ms floor and 24 ms ceiling for Spartan outer still apply.

```python check-math
T = 1 << 26
bw = 1.79e12
pairs = sum(T >> (k+1) for k in range(2, 26))
assert pairs == T // 4 - 1
banks = 24*T + pairs*6*48 + 96
assert banks == 96*T - 192 == 6_442_450_752
before, after = [8*w*T + banks for w in (25, 17)]
assert (before, after) == (19_864_223_552, 15_569_256_256)
assert [round(bytes_ / bw * 1e3, 2) for bytes_ in (before, after)] == [11.10, 8.70]
assert (25*T, 17*T) == (1_677_721_600, 1_140_850_688)
assert 4 * 8 * 16 * T == 32 * 2**30
assert 27*T + 6*T + 12*pairs == 36*T - 12
assert 25*T + 6*T + 12*pairs == 34*T - 12
assert 20_733.42 < 27_982 < 31 * 1024
```

### RTX 5090 Vast Run #1 (`81fc3e0253`)

The native CUDA gate passed 307/307 tests, 2/2 smoke tests, and all four
Compute Sanitizer checks (memcheck, racecheck, initcheck, synccheck), with
`skipped: none` in the sanitizer receipt. The workload audit matched CPU
proof bytes in 46/46 comparisons. Peak device VRAM was 27,984.0 MiB
(27.33 GiB). The audit recorded zero T26 `.cpu` spans and four pre-existing
`bitz_aux` T16 `.cpu` spans.

The warm `eth_geometry` RV64IM T26 proof took 1,361.99 ms (`prove_total`).
All four stage timings missed the brief's targets.

| Stage | Measured (ms) | Target (ms) |
| --- | ---: | ---: |
| `rv64i.spartan.outer` | 148.35 | ≤ 45 |
| `cuda.trace.expand.build` | 86.45 | ≤ 20 |
| `cuda.outer.run` | 25.26 | ≤ 14 |
| `cuda.outer.resident` | 14.64 | ≤ 5 |

The replay step (`cuda.trace.expand.build.replay`) took 74.68 ms of the
86.45 ms expansion build.

### §3.6 Trace expansion and Spartan outer follow-up

The #1092 `81fc3e0253` warm RV64IM T26 timings come from
`rf-gpu-spartan-expand-follow-native-81fc3e0253-run1/timings.md` and
`real-workloads/stage-timings.jsonl` under the same run. All durations
are in milliseconds. The expansion build contains the replay, assembly,
and statics spans.

| Workload | Outer total | Build | Replay | Assemble | Statics | Upload | Expand run | Resident | Outer run |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `eth_geometry` | 148.355 | 86.454 | 74.676 | 4.712 | 3.120 | 7.568 | 7.643 | 14.643 | 25.264 |
| `real_btreemap` | 106.239 | 60.057 | 50.459 | 5.130 | 0.046 | 5.692 | 5.322 | 6.230 | 25.535 |
| `real_sha2` | 97.903 | 54.002 | 46.668 | 3.264 | 0.050 | 3.692 | 4.893 | 7.140 | 25.410 |
| `real_dense_m` | 85.420 | 46.582 | 41.522 | 3.326 | 0.005 | 1.590 | 4.681 | 5.758 | 25.139 |

The earlier `rf-gpu-continuation-full-native-cont-d73e86122e-run2` receipt
reports two cold RV64IM T26 chunks. It predates the replay, assembly and
statics spans. The continuation and single-chunk paths use the same
expansion builder and resident outer graph.

| Chunk | Outer total | Build | Upload | Expand run | Resident | Outer run |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 0 | 110.856 | 68.429 | 1.825 | 6.055 | 5.224 | 27.824 |
| 1 | 106.717 | 67.419 | 1.733 | 5.678 | 3.759 | 26.550 |

**Host expansion.** Replay occupied 86.38% of the Ethereum build.
Dense M spent 41.522 ms in replay across all T26 cycles with zero tape
entries and zero patches. Before this change, each worker decoded the
bytecode and RAM indicators from the committed rows, validated the CPU's
fetches in a separate scan, and compared the two replays. The canonical
reader now borrows the packed indices and increments the witness producer
already emitted. It checks that the canonical rows are the exact native
slice passed to expansion. For supplied or independently staged rows, the
worker decodes the committed indicators with parity. Both paths still
compare the replayed words and emit any required patches, including at a
continuation cut. Device expansion uses a bit-length decode for zero and
one-hot indicators and retains the parity calculation for other inputs.

For a full narrow T26 prefix the host still uses six 8-byte word columns
and one 8-byte digit column, or 3.5 GiB before static lookups, worker
scratch and compact outputs. At 20 ms that payload alone requires
187.90 GB/s. Tape assembly now propagates carries and offsets serially
between blocks. Workers resolve the eight segment checkpoints inside
each block and write the corresponding tape slice in parallel. The tape
layout and capacity checks use the same carry and offset rules. Static
packing processes the padded bytecode table in parallel. Within the upload
span the host fills large pinned slots in parallel and submits the largest
transfer first. The upload stage and drain spans separate host staging and
submission from the final stream synchronization. On Ethereum the payload
was 117.00 MiB, including 80.00 MiB of tape, and the original upload span
implies 15.10 GiB/s including staging and synchronization.

**Resident producer and outer graph.** Ethereum uploaded 20.013 MiB of
resident descriptors, of which 20 MiB came from the padded bytecode table.
The resident pass returned a 16-byte status and found zero patches. The
other real workloads uploaded at most 0.326 MiB of descriptors. The producer
reads the fetched descriptor and trace words and can read position
indicators. The host packs bytecode descriptors in parallel and times
descriptor construction, upload, submission, and the producer wait with
status readback separately. The producer handles empty and single full-word forms directly and
loads position indicators only for decode lines that use them. The producer
writes only the flag for zero and irregular cycles. The graph checks these
flags before reading words and uses the exact patch rows for irregular cycles.

Let `P` be the evaluated prefix, `R` the number of nonzero regular cycles,
and `N` the number of those regular cycles with two nonconstant operands.
When the resident checks establish that one operand is constant and
`C = A * B`, the row-round moments vanish through all six row bindings.
The two decode passes lift the other operand and recover `C` by selection.
The packed scans now read `8P + 16*(6N + 2R)` bytes, compared with
`8P + 128R` bytes before this change, excluding patch reads. The producer
writes `P + 16R` packed bytes, compared with `17P` before. For rounds 4 and
5, both endpoints share the scaled row weights and all groups share the
unscaled weights. The byte tables halve shared reads in each round from
48 to 24 field elements per nonconstant cycle. The tables occupy 24 and
32 KiB of shared memory per block respectively. In the full dense case
`N = R = P = T`, these changes save up to 48 GiB of shared lookup payload
across the two rounds. The dense HBM traffic model still gives 8.70 ms at
1.79 TB/s, compared with the measured 25.264 ms graph. The gap also covers
field arithmetic, reductions, cache behavior and 167 graph nodes. The
receipt lacks the hardware counters needed to split that gap. The larger
shared tables can limit occupancy.

The expansion and outer changes add zero bytes to the arena plan. #1092
planned 20,624.523 MiB for warm Ethereum at T26 and measured a device-wide
peak of 27,984 MiB (27.33 GiB) across its full run. The earlier #1089
34-chunk full-block proof had a separate peak of 28.55 GiB planned and
29.29 GiB measured. This follow-up has no new RTX 5090 timings, parity
receipt or device-wide peak measurement. Holding the #1092 upload,
expansion kernel and grind times fixed while meeting the three component
targets gives 59.46 ms before other work, above the 45 ms stage target.

```python check-math
T = 1 << 26
MiB, GiB = 1 << 20, 1 << 30
replay, build = 74.676, 86.454
assert round(100 * replay / build, 2) == 86.38
assert round(build - replay - 4.712 - 3.120, 2) == 3.95
assert 56*T / GiB == 3.5
assert round(56*T / 0.020 / 1e9, 2) == 187.90
tape = 8 * 10_485_747
expansion_h2d = 24*(1 << 19) + 272*(T//1024) + 8*(T//64) + tape
assert expansion_h2d == 122_683_288
assert (round(tape / MiB, 2), round(expansion_h2d / MiB, 2)) == (80.00, 117.00)
assert round(expansion_h2d / GiB / 0.007567516, 2) == 15.10
assert 40 * (1 << 19) == 20 * MiB
P = R = N = T
packed = 8*P + 16*(6*N + 2*R)
banks = 96*T - 192
assert packed + banks == 15_569_256_256
assert round(1e3 * (packed + banks) / 1.79e12, 2) == 8.70
assert 2 * (48 - 24) * 16 * N == 48 * GiB
assert 16 * (4 * 256 + 2 * 256) == 24 * 1024
assert 16 * (4 * 256 + 4 * 256) == 32 * 1024
assert round(27_984 / 1024, 2) == 27.33
assert round(30_654_595_584 / GiB, 2) == 28.55
assert round(29_988 / 1024, 2) == 29.29
assert round(20 + 5 + 14 + 7.568 + 7.643 + 5.250, 2) == 59.46
```

## CPU fallback accounting

Each cold and warm native GPU proof reports its CPU fallback spans in
`prove_total.cpu_fallbacks`, along with memory fallback calls and enabled
`device_work` fields that stayed at zero. The audit counts explicit `.cpu`
spans and monitored GPU-eligible spans that take at least 10 ms with neither
a CUDA submission nor a captured launcher call. Real workloads and synthetic
T20 and larger cases fail on unexpected fallback evidence. The last stderr
line lists span counts by stage. The report includes host preparation span
counts and timings for `bitz.witness`, `mext.witness.committed_rows`,
`rv64i.family.router_prefix`, and `rv64i.family.router_cycles`. The fallback
gate checks launch-free auxiliary WHIR openings at the same 10 ms cutoff
and checks the expansion counter for every paired run, including synthetic
fixtures.

The `bitz_aux/rv64im/T16` fixture reports one expected bytecode fallback call
and the CPU spans it emits. Only this fixture uses the hosted-record bytecode
exception. The legacy `mixed_eth/mask63` fixtures report their expected CPU
cycle-reduction span because that configuration lacks a CUDA cycle reducer.
The T20 and T22 mask-63 fixtures also report their expected RAM read and
value CPU spans and one fallback call per batch. The CUDA read and value
schedules decline the RAM ports those fixtures exercise. Continuation
audits use the checks in the continuation lane.

### Initial verification

Host regression tests cover explicit CPU spans, the inclusive 10 ms cutoff,
captured work, memory fallback calls, zero enabled work counters, and the
fixture exceptions. Macpro passed all 16 audit tests, all 25 budget-filtered
tests, all-targets Clippy with warnings denied, and preflight. The requested
cache prune completed. Boat `rf-x86-2` passed library Clippy with `cuda` and
all-targets Clippy with `cuda,test-utils`, both with warnings denied. The
sandbox stopped after the checks. Timed GPU verification was pending at
that point.

### R2 verification

The audit tests also cover host preparation reporting, the scope of the
mask-63 RAM exceptions, the auxiliary WHIR opening cutoff, and missing
device trace expansion in synthetic cases. macpro passed all 18 audit tests,
all 25 budget-filtered tests, all-targets Clippy with warnings denied, and
preflight.

### PR #1087 Vast Run #1

The RTX 5090 run at `d07b2217b0` passed with `rc=0` and `audit.rc=0`.
It passed 307/307 native CUDA tests, 2/2 smoke tests, and 4/4 Compute
Sanitizer modes (`skipped: none`). Peak VRAM was 27,984 MiB (27.33 GiB).
All 46/46 proof comparisons reported `proof_bytes_equal=True`, and T26
workloads recorded zero `.cpu` spans.

# Phase 4 router cycles follow-up

This lane starts at `8383fb73292cca92e26da1e9929ae147aede8568`.
The brief reports a warm T26 router stage of 259.99–313.21 ms on
`eth_geometry/rv64im`, including 212.23–280.10 ms in the graph and
16.51–25.39 ms for hosted upload. The older 744.03 MiB receipt precedes
#1078. The archived #1084 Run #2 receipt for `eth_geometry/rv64im/T26`
reports 681.03 MiB in 25.39 ms, 212.23 ms in the graph, and 259.99 ms
for the stage. It also records 561.04 MiB for `real_dense_m/rv64im/T26`.
The targets are 55 ms for the Ethereum graph, 70 ms for the Ethereum
stage, and 31 GiB for peak device memory.

## Analytical model

The native banks reserve 5.25 GiB at T26. With 13 active columns and a
full trace, the fold reads and writes `13 * 16 * (T/4 + 6 * (T/8 - 1))`
bytes. The 13 GiB payload takes 7.80 ms at 1.79 TB/s. The decoded rounds
also visit each cycle three times. At full selector support with the ordinary
three message nodes, the native round evaluates at most 33 products per
pair, excluding binds and the source and factor decoders. The bound is
2,214,592,479 products at T26. The trace-ingress reference throughput
of 136.3 billion F128 products/s gives 16.25 ms for those products.
Sparse selectors and equal endpoints reduce that count. Singular
messages can require the fourth ordinary node.

The terminal scan reads six trace words and a row index per RV64IM cycle,
plus 80 bytes of cacheable fetched-row data. The 3.49 GB trace and index
payload takes 1.95 ms at peak bandwidth. Including all requested row
bytes gives 8.86 GB and 4.95 ms, before cache reuse. Previously the scan
formed a split equality product for each cycle, then multiplied each of
ten lifted values by that product. With the low equality index fixed
within each thread, a thread can sum high-weighted values and multiply by
the low equality once per field. The repeated suffix uses its own equality
mass. At T26 the split launches 4,096 blocks of 64 threads per group.
Across the three groups, each block/lane coordinate uses 13 field
products for the final low factors, including the advice bit. The final
loop multiplies the zero accumulators for the two unused trace-word slots.
The regular scan removes at least 63,700,992 products from the full-support
reference. The scan uses the same partial region, and the graph still
contains one equality node, one scan node, and one final reduction node.

```python check-math
T = 1 << 26
bandwidth = 1.79e12
products_per_second = 136.3e9
bank = 13 * 16 * (T // 4 + 6 * (T // 8 - 1))
assert bank == 13 * (1 << 30) - 1248
assert round(bank / bandwidth * 1000, 2) == 7.80
assert 14 * 16 * (T // 4 + T // 8) == 5.25 * (1 << 30)
assert 33 * (T - 1) == 2_214_592_479
assert round(33 * (T - 1) / products_per_second * 1000, 2) == 16.25
assert round(T * 52 / bandwidth * 1000, 2) == 1.95
assert round(T * 132 / bandwidth * 1000, 2) == 4.95
assert T - 4096 * 64 * 13 == 63_700_992
```

Round 2 can retain just the five temporary source columns in shared
memory. Each selector stays in registers while the same kernel folds
its four inputs. For a 64-thread block this removes `9 * 64 * 16`, or 9,216
bytes of shared memory, with the same reads, writes and at most three
bind products per column per output. A 100 KiB shared-memory limit can
then fit three CTAs instead of two, subject to the compiled resource use.

```python check-math
assert (14 - 5) * 64 * 16 == 9_216
assert (100 << 10) // 43_168 == 2
assert (100 << 10) // (43_168 - 9_216) == 3
```

The hosted fold uses the native four-stripe bank ordering. For 32
neighboring pairs, the four field-load instructions for each projection
address 16 sectors apiece in steady-state full warps. The pair-major
layout addressed 32 sectors apiece. The change preserves the byte count
of unique fields and removes no graph nodes. For `C` link columns, the
T26 hosted bank reserves `(T/32 + T/64) * 2C * 16` bytes and streams
`2C * 16 * (T/32 + 6 * (T/64 - 1))` bytes. Embedded bits contribute
zero or the equality factor directly, removing one field multiplication
per decoded cell with a binary projection.

```python check-math
T = 1 << 26
assert (T // 32 + T // 64) * 2 * 16 == 96 * (1 << 20)
assert 2 * 16 * (T // 32 + 6 * (T // 64 - 1)) == 256 * (1 << 20) - 192
```

For an unjoined committed M group with nonzero coefficient `α`, a
source's folded weight at the terminal point is
`α * Σ_i ω(i) eq(r_cycle, σ(i))`. The hosted endpoint divides that value by
`α` using an uploaded reciprocal. The identity holds for repeated cycle
pointers, heterogeneous per-chunk record exponents, and any record order.
The endpoint keeps its wire slot. Coverage, joined attachments, and zero-coefficient
endpoints use their original evaluation. For `E` records across the
aliased endpoints, `I` fields of removed packed index runs, and `A`
aliases, the hosted upload and exact-size input reservation drop by
`16 * (E + I - A)` bytes. The size model counts each omitted index run
once and excludes the retained coverage map. Each old endpoint requests
up to 52 bytes and two field products per record. An alias reads four
fields and uses two field products in total. The bank plan and graph
launch count stay fixed.

## SM120 compiler results

CUDA 13.4.92 compiled the base and candidate on personal-dev with `-O3`,
`-gencode=arch=compute_120,code=sm_120`, and `--ptxas-options=-v`.

| Kernel | Registers per thread, base → candidate | Static shared bytes, base → candidate | Spill bytes, base → candidate |
| --- | ---: | ---: | ---: |
| Native round 2 | 154 → 198 | 43,168 → 33,952 | 0 → 0 |
| Native terminal scan | 124 → 86 | 416 → 288 | 0 → 0 |
| Hosted decoded fallback | 128 → 128 | 608 → 608 | 36 stores + 36 loads → 0 |
| Hosted first bank write, column CTA | 128 → 128 | 608 → 608 | 36 stores + 36 loads → 0 |

The round 2 static allocation drops by 9,216 bytes. Three CTAs remain
an upper bound because shared-memory allocation overhead can consume the
544-byte margin per SM. The figures are compiler resources and do not
measure achieved occupancy or bandwidth.

## RTX 5090 results

The four real workloads use `rv64im/T26` and report the warm repetition.
The continuation audit reports one proof per chunk and exercises
heterogeneous M-record domains. Each row issued one router-cycle graph
launch. The hosted-upload columns count only the hosted router input.

| Workload | Router stage (ms) | Stage target (ms) | Graph (ms) | Hosted upload (MiB) | Hosted upload (ms) |
| --- | ---: | ---: | ---: | ---: | ---: |
| `eth_geometry` | 241.87 | 70 | 194.53 | 357.03 | 27.50 |
| `real_dense_m` | 193.18 | 60 | 166.91 | 291.04 | 22.43 |
| `real_btreemap` | 131.51 | 45 | 130.31 | 0 | 0 |
| `real_sha2` | 126.23 | 45 | 125.28 | 0 | 0 |
| `continuations/chunk-0` | 421.89 | | 163.07 | 75.28 | 5.28 |
| `continuations/chunk-1` | 355.59 | | 131.04 | 69.53 | 4.58 |

Compared with the archived #1084 Run #2 receipts, the candidate uploads
324.00 MiB less for Ethereum (47.57%) and 270.00 MiB less for dense M
(48.12%). Ethereum's hosted upload took 27.50 ms, up from 25.39 ms on
the archived host. Its stage and graph took 241.87 and 194.53 ms, down
from 259.99 and 212.23 ms. The continuation chunk-1 stage took 355.59 ms,
up from 338.94 ms, while its graph took 131.04 ms, down from 139.50 ms.
The archived measurements came from a different host, so the time
differences combine code and host effects. All four stage timings and
the Ethereum graph timing exceed their targets.

A separate warm Ethereum run used CUDA graph events. Rounds 0, 1, and 2
took 40.24, 41.76, and 59.29 ms, or 141.29 ms in a 193.70 ms device
graph. The rest of the rounds took 32.60 ms, and the terminal intervals
took 18.96 ms. The first three rounds consumed 72.94% of device graph
time. Their combined time alone exceeds the 55 ms graph target.

```python check-math
eth_base = 681.0314331054688
eth_upload = 357.0318908691406
dense_base = 561.038818359375
dense_upload = 291.0394744873047
assert round(eth_base - eth_upload, 2) == 324.00
assert round(100 * (eth_base - eth_upload) / eth_base, 2) == 47.57
assert round(dense_base - dense_upload, 2) == 270.00
assert round(100 * (dense_base - dense_upload) / dense_base, 2) == 48.12
early_rounds = 40.24147033691406 + 41.762847900390625 + 59.28550338745117
assert round(early_rounds, 2) == 141.29
assert round(100 * early_rounds / 193.70098876953125, 2) == 72.94
assert round(173.8904936797917 - early_rounds, 2) == 32.60
assert round(18.955359677085653, 2) == 18.96
assert round(26_378 / 1024, 2) == 25.76
assert 26_378 < 31 * 1024
```

## Verification

All 14 CPU–GPU proof comparisons matched byte for byte. These cover the
eight real workload runs, two continuation chunks, two full-Ethereum
mask-63 T22 runs, and two instrumented Ethereum runs. The T26 real and
continuation runs used device router cycles and reported zero memory
fallbacks. Both full-Ethereum T22 runs used the existing host router
route and reported memory fallbacks for bytecode, read, and value.
Peak sampled device memory across the audit was 26,378 MiB (25.76 GiB).
The native CUDA round and terminal parity test and the native CUDA
session proof-byte test also passed on the RTX 5090.

On macpro, all three test filters passed with 118 CUDA router tests,
21 CUDA continuation tests, and 24 prover router tests. Clippy and the
repository preflight passed. The CUDA binaries built on personal-dev
and their SHA-256 checksums matched after transfer to the RTX 5090.

## PR #1093 RTX 5090 Vast Run #1

Vast Run #1 tested `b5c8b4abc9` and returned `rc=0` and `audit.rc=0`.
The native CUDA gate passed 308/308 tests, 2/2 smoke tests, and 4/4
Compute Sanitizer checks (memcheck, racecheck, initcheck, synccheck),
with `skipped: none`. Peak device VRAM was 27,984 MiB (27.33 GiB).
All 46 proof comparisons reported `proof_bytes_equal=True`. The audit
recorded zero T26 `.cpu` spans.

On warm `eth_geometry/T26`, `prove_total` was 1,248.80 ms and
`rv64i.router.cycles` was 223.84 ms.

# Phase 4 cycle reduction floor

The warm Ethereum T26 composite graph took 150.71 ms in the supplied
baseline. The cited B-tree and SHA-2 baselines for the full stage took
109.37 ms and 93.61 ms. The composites in that run took 107.54 ms and
91.91 ms. The Ethereum composite target is 35 ms. B-tree, SHA-2, and the
counting loop target 25 ms.

## Five-round prototype traffic and arithmetic

The native graph decodes a fifth round and then folds factors through
alternating banks. Decoded rounds contract each live 16-bit word against
the unweighted anchor and the weighted XOR differences of subsequent rows.
They skip zero nibbles. A repeated zero or one-hot chunk mask also keeps
its constant mirror endpoint through binding. Varying and multi-indicator
masks use the explicit field products. The mirror and the Bits term at
`r_3` use one cubic product with their shared equality factor.

Let T be the number of cycles, C the number of mirror chunks, F = 2 + 2C
the number of early bank factors, and D the number of decoded rounds.
For p projected bytes per row, the model counts 64T bytes for the
initial and terminal committed-row reads, DpT for the projection write and
reads, and 16F(T/2^(D−1) + 6(T/2^D−1)) for the active factor banks.
The late equality banks add 64(2T/4096 + 6(T/4096−1)) bytes.
The new graph reads the committed rows directly if all 16 words are live,
giving (D+1)32T row bytes in that case. The largest row payload is now
the 30-byte projection. The memory column divides payload bytes by
1.79 TB/s. The model excludes lookup tables, scratch, sector
amplification, family work, and hosted records.

| T26 geometry (bytecode/RAM chunks) | Native payload, base → new (GB) | Native memory time, base → new (ms) | Native banks, base → new (GiB) | New dense round and terminal bound (billions of F128 products) |
| --- | ---: | ---: | ---: | ---: |
| Ethereum (7/8) | 32.22 → 24.03 | 18.00 → 13.43 | 7.50 → 4.50 | 14.51 |
| B-tree (3/4) | 23.63 → 19.74 | 13.20 → 11.03 | 5.00 → 3.50 | 5.86 |
| SHA-2 (3/3) | 22.56 → 19.20 | 12.60 → 10.73 | 4.75 → 3.38 | 5.04 |
| Dense M (2/2) | 20.41 → 18.13 | 11.40 → 10.13 | 4.25 → 3.12 | 3.68 |
| Counting loop (1/1) | 18.26 → 17.05 | 10.20 → 9.53 | 3.75 → 2.88 | 2.59 |

The dense bounds cover round and terminal F128 products. They assume
canonical masks at round zero and charge
up to 3C mirror products per later pair. A product side with d chunk
factors uses at most d(d+3) products. Early equality costs 14 products per
pair plus shifted-bytecode carries. The banks use up to two bind products
per factor and pair. Fusing the shared equality factor saves three F128
products per pair, or 201.33 million at T26, and the extra decode removes
up to 150.99 million bank bind products on Ethereum. Each F128 multiply
uses six carry-less multiply-add instructions plus XOR and reduction
work. These are integer operations. The 35 ms Ethereum composite
budget requires about 0.69 TB/s of modeled native payload and up to
415 billion F128 products/s if all inputs reach the dense arithmetic bound.
The two native banks share the same arena lifetimes as before. At T26
the native scratch table grows by 334,336 bytes. The graph uses one host
submission. The weighted lookup and equality preparation share a kernel
after round zero, removing three graph nodes overall (96 native nodes,
or 213 with the same Ethereum family and hosted-record programs).

```python check-math
T = 1 << 26
tail = T // 4096 - 1
equality = 14 * (T - 1 - tail) + 12 * ((1 << 13) - 1) + 8 * tail
equality_bytes = 64 * (2 * (T >> 12) + 6 * tail)

def payload(factors, decoded, projection):
    folds = (T >> decoded) - 1
    bank = 16 * factors * ((T >> (decoded - 1)) + 6 * folds)
    return 64 * T + decoded * projection * T + bank + equality_bytes

for bc, ram, before, after, floor, muls in [
    (7, 8, 32_220_639_488, 24_033_358_080, 13.43, 14_514_585_291),
    (3, 4, 23_630_706_432, 19_738_392_320, 11.03, 5_857_542_003),
    (3, 3, 22_556_964_800, 19_201_521_600, 10.73, 5_043_847_044),
    (2, 2, 20_409_481_536, 18_127_780_160, 10.13, 3_684_892_578),
    (1, 1, 18_261_998_272, 17_054_038_720, 9.53, 2_594_373_564),
]:
    chunks = bc + ram + 2
    factors = 2 + 2 * chunks
    assert payload(factors, 4, 32) == before
    assert payload(factors, 5, 30) == after
    assert round(after / 1.79e9, 2) == floor
    pair_muls = 8 + 3 * chunks + bc * (bc + 3) + ram * (ram + 3)
    round_zero_endpoints = 2 * chunks * (T // 2)
    bind_muls = 2 * factors * ((T >> 5) - 1)
    terminal = (256 + 24) * (1 << 13)
    assert pair_muls * (T - 1) - round_zero_endpoints + equality + bind_muls + terminal == muls

assert 3 * (T - 1) == 201_326_589
assert round(2 * 36 * (T // 32) / 1e6, 2) == 150.99
assert round(24_033_358_080 / 35e9, 2) == 0.69
assert round(14_514_585_291 / 35e6) == 415
assert 16 * 8 * (2 * 1024 + 2 * (256 + 26)) == 334_336
for decoded, expected in [(4, 7.5), (5, 4.5)]:
    fields = 40 * (T >> (decoded - 1)) + max(40 * (T >> decoded), 2 * T)
    assert fields * 16 / (1 << 30) == expected
```

## Five-round prototype SM120 compiler resources

I compiled both reduction translation units on personal-dev with CUDA 13.4,
`-O3 -arch=sm_120 --ptxas-options=-v`. The following are compiler
limits for 256-thread CTAs and a 65,536-register SM. They describe resource
occupancy. The stage telemetry measures elapsed device time.

| Kernel | Registers/thread, base → new | Spill stores/loads, base → new (bytes) | New CTAs/warps per SM |
| --- | ---: | ---: | ---: |
| Native degree-three bucket | 128 → 126–128 | 0/0 → 0/0 | 2/16 |
| Native degree-five bucket, decoded rounds 2–4 | 128 → 128 | 224/160 → 176/128 | 2/16 |
| Native degree-five bucket, folded rounds | 128 → 128 | 76/52 → 108/76 | 2/16 |
| Native degree-nine bucket | 218–254 → 216–252 | 0/0 → 0/0 | 1/8 |
| Native degree-thirteen bucket | 236–254 → 234–255 | 0/0 → 0/0 | 1/8 |
| Decoded preparation | 37 → 80 | 0/0 → 0/0 | 3/24 |
| Terminal columns | 64 → 64 | 0/0 → 0/0 | 4/32 |
| Family rows | 80 → 80 | 0/0 → 0/0 | 3/24 |

The peak-bandwidth native time is 13.43 ms on Ethereum. The ratio to the
35 ms target includes family and hosted-record graph nodes. The
degree-nine kernel's one resident CTA leaves eight of the SM's 48 warp
slots active at its resource limit.

## Five-round prototype RTX 5090 audit

I ran `gpu_stage_audit` on Vast instance 65286735 with an RTX 5090 and an
AMD EPYC 9655. The executable SHA-256 was
`d99ee752ef1725aab04c8c2f19b5e723e1bb7c416a2ea39d7ed6ad1eb8def2f3`.
The table uses warm T26 timings for the ordinary cases and the recorded
timing for each continuation chunk. Each composite ran in one host
submission. The effective payload rate uses modeled native bytes divided
by the elapsed composite time, which includes any family and hosted-record
work.

| Workload | Composite (ms) | GPU stage (ms) | CPU stage (ms) | Graph nodes | Effective payload (GB/s) | Target (ms) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `eth_geometry/rv64im` | 162.00 | 163.45 | 1,106.85 | 213 | 148.4 | 35 |
| `real_btreemap/rv64im` | 111.50 | 111.95 | 635.44 | 96 | 177.0 | 25 |
| `real_sha2/rv64im` | 103.40 | 103.84 | 586.22 | 96 | 185.7 | 25 |
| `real_dense_m/rv64im` | 71.89 | 73.56 | 610.12 | 213 | 252.2 | |
| `counting_loop/rv64i` | 39.22 | 39.63 | 336.42 | 96 | 434.8 | 25 |
| `continuations/rv64im/chunk-0` | 69.38 | 70.03 | 839.96 | 213 | | |
| `continuations/rv64im/chunk-1` | 64.22 | 65.12 | 539.22 | 213 | | |

The audit matched CPU and GPU proof bytes in all twelve ordinary runs,
including cold and warm runs of the T18 mask-63 fixture. Both continuation
chunks matched proof bytes, and chunk 1 matched certificate bytes. The
100 ms sampler recorded a device-wide peak of 26,378 MiB (25.76 GiB) and
a prover-process peak of 26,368 MiB (25.75 GiB). Both fit under the
31 GiB limit. Each workload with an explicit composite target remains
above that target.

```python check-math
for payload, ms, rate in [
    (24_033_358_080, 161.996064, 148.4),
    (19_738_392_320, 111.496880, 177.0),
    (19_201_521_600, 103.403673, 185.7),
    (18_127_780_160, 71.889508, 252.2),
    (17_054_038_720, 39.218540, 434.8),
]:
    assert round(payload / ms / 1e6, 1) == rate
assert round(26_378 / 1024, 2) == 25.76
assert round(26_368 / 1024, 2) == 25.75
```

## Same-GPU comparisons

I ran the base commit and the five-round prototype on RTX 5090 instance
65289383. A separate RTX 5090 instance, 65291304, ran the same prototype
and a version with the tiled projection. Both comparisons used distinct
checksummed executables. The timings are for warm T26 composites and the
recorded continuation chunks. Each composite ran in one host submission.

| Workload | Base (ms), 65289383 | Five rounds (ms), 65289383 | Five rounds (ms), 65291304 | Five tiled rounds (ms), 65291304 |
| --- | ---: | ---: | ---: | ---: |
| `eth_geometry` | 150.95 | 161.03 | 160.28 | 167.01 |
| `real_btreemap` | 109.18 | 110.92 | 109.64 | 110.49 |
| `real_sha2` | 92.30 | 103.13 | 101.03 | 75.54 |
| `real_dense_m` | 65.26 | 71.88 | 70.16 | 65.22 |
| `counting_loop` | 54.89 | 39.10 | 38.36 | 32.97 |
| `continuations/chunk-0` | 87.23 | 68.93 | 68.90 | 74.23 |
| `continuations/chunk-1` | 84.63 | 63.59 | 63.35 | 68.72 |

The five-round prototype improved counting and continuation times, and
increased the Ethereum and SHA-2 times. Tiling improved counting and SHA-2
while adding time on Ethereum and both continuation chunks. Both variants
matched the CPU proof bytes on every tested case. Each comparison sampled
the same 25.76 GiB maximum device-wide peak.

### Projection tiling

A projected sheet with 15 live words stores 30 bytes per cycle. A
1,024-cycle tile can store the same words in 15 contiguous planes, with
consecutive threads writing adjacent cycle pairs within each plane. This
keeps the 24.03 GB modeled Ethereum payload, 13.43 ms peak-bandwidth
time, and dense round and terminal bound of 14.51 billion F128 products. It also keeps the
4.50 GiB bank reservation and the 213-node Ethereum graph launched once
on the host.

### Decode depth by product width

The layout selects four decoded rounds when either native product has
more than three chunks, and five tiled rounds otherwise.
The graph still uses 96 native nodes at T26 and one host submission.
At 30 projected bytes per cycle, four rounds give Ethereum 31.68 GB of
modeled native traffic (17.70 ms at peak bandwidth). B-tree reads all 16
words directly, for 21.48 GB under the same model (12.00 ms). Ethereum's
native banks use 7.50 GiB and B-tree's use 5.00 GiB, the base reservations. The earlier measured device peak with those
reservations was within 31 GiB. The extra fold adds at most 150.99
million Ethereum F128 products and 83.89 million B-tree products to
the five-round bounds above. The narrower layouts retain the
five-round payload and bank model.

```python check-math
T = 1 << 26
folds = (T >> 4) - 1
equality_bytes = 64 * (2 * (T >> 12) + 6 * ((T >> 12) - 1))
for factors, row_bytes, expected, floor, bank_gib, prototype_ops, ops in [
    (36, 64 + 4 * 30, 31_683_768_576, 17.70, 7.50, 14_514_585_291, 14_665_580_235),
    (20, 5 * 32, 21_483_222_784, 12.00, 5.00, 5_857_542_003, 5_941_428_083),
]:
    payload = row_bytes * T + 16 * factors * ((T >> 3) + 6 * folds) + equality_bytes
    assert payload == expected
    assert round(payload / 1.79e9, 2) == floor
    fields = (factors + 4) * (T >> 3) + max((factors + 4) * (T >> 4), 2 * T)
    assert fields * 16 / (1 << 30) == bank_gib
    assert prototype_ops + 2 * factors * (T >> 5) == ops
```

## Adaptive implementation on RTX 5090

I used CUDA 13.4 with `-O3 -arch=sm_120 --ptxas-options=-v` on
personal-dev. The 256-thread degree-three bucket used 126–128 registers
per thread and had no spills (two CTAs and 16 warps per SM). The
degree-five bucket used 128 registers (two CTAs and 16 warps). Decoded
rounds 2–4 used 176/128 bytes of local spill stores/loads, and the folded
kernel used 108/76 bytes. The degree-nine and degree-thirteen buckets
used 216–237 and 237–254 registers, respectively, with zero spills
(one CTA and eight warps per SM). The fused decoded preparation used 80
registers with no spills and permits three CTAs per SM. The family rows
and terminal columns stayed at 80 and 64 registers with no spills.

I ran the base and adaptive builds on RTX 5090 instance 65293933 with
an AMD EPYC 9555 and 32 Rayon threads. The adaptive executable SHA-256
was `2fb27aee4b4ff423acf6de5d576b3cd422902a2705ab1a66e332388e5799402b`.
Ordinary T26 results are warm. Each composite ran in one host submission.

| Workload | Base composite (ms) | Adaptive composite (ms) | Adaptive stage (ms) | CPU stage (ms) | Native payload per elapsed composite (GB/s) | Target (ms) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `eth_geometry/rv64im` | 154.18 | 154.28 | 155.65 | 1,364.88 | 205.4 | 35 |
| `real_btreemap/rv64im` | 110.35 | 95.92 | 96.36 | 649.54 | 224.0 | 25 |
| `real_sha2/rv64im` | 92.43 | 73.47 | 73.91 | 616.61 | 261.4 | 25 |
| `real_dense_m/rv64im` | 65.18 | 63.76 | 65.21 | 632.12 | 284.3 | |
| `counting_loop/rv64i` | 55.60 | 31.72 | 32.13 | 358.72 | 537.7 | 25 |
| `continuations/rv64im/chunk-0` | 88.61 | 67.03 | 67.67 | 849.35 | | |
| `continuations/rv64im/chunk-1` | 86.29 | 62.28 | 63.45 | 691.39 | | |

The adaptive graph had 96 nodes for the native-only batches and 213
with the measured family and hosted-record members. The device-wide
peak was 26,378 MiB (25.76 GiB) and the prover-process peak was 26,368
MiB (25.75 GiB), sampled every 100 ms. The audit matched CPU and GPU
proof bytes in twelve ordinary runs and both continuation chunks.
Chunk 1 matched certificate bytes. The T18 mask-63 fixture used the CPU
route for cycle reduction and tests overall proof parity.

The same-GPU composite timings fell by 43.0% on counting, 20.5% on
SHA-2, 13.1% on B-tree, and 27.8% on continuation chunk 1. The Ethereum
comparison differed by 0.10 ms. All four explicit timing targets
remain open. The byte model accounts for 17.70 ms of ideal native
memory time on Ethereum, while the whole graph took 154.28 ms. The
dense arithmetic bound and low degree-nine occupancy leave substantial
headroom, and the graph timings alone do not apportion it by kernel.

```python check-math
for base, elapsed, bytes_read_written, change_pct, rate in [
    (154.183993, 154.281168, 31_683_768_576, -0.06, 205.4),
    (110.352243, 95.917668, 21_483_222_784, 13.08, 224.0),
    (92.432206, 73.465227, 19_201_521_600, 20.52, 261.4),
    (65.179985, 63.758817, 18_127_780_160, 2.18, 284.3),
    (55.604199, 31.716691, 17_054_038_720, 42.96, 537.7),
]:
    assert round(100 * (1 - elapsed / base), 2) == change_pct
    assert round(bytes_read_written / elapsed / 1e6, 1) == rate
assert round(100 * (1 - 62.277769 / 86.288763), 1) == 27.8
```

## PR #1094 Vast Run #1 (`7671f9107a`)

The native CUDA gate and workload audit exited successfully (`rc=0`,
`audit.rc=0`). The gate passed 308/308 native tests, 2/2 smoke tests,
and 4/4 Compute Sanitizer checks (memcheck, racecheck, initcheck, and
synccheck), with `skipped: none`. The audit matched CPU proof bytes in
46/46 comparisons and recorded zero T26 `.cpu` spans. Peak device VRAM
was 27,984 MiB (27.33 GiB).

| Workload | Warm T26 `rv64i.reduce.cycles` stage (ms) |
| --- | ---: |
| `counting_loop` | 33.52 |
| `real_dense_m` | 67.46 |
| `real_sha2` | 75.03 |
| `real_btreemap` | 97.16 |
| `eth_geometry` | 154.58 |

# BitZ setup follow-up

The reference is PR #1079 Run #2 at `858ddd00f9`, warm
`eth_geometry/rv64im/T26`. The proof took 1,383.75 ms.
Family setup took 155.59 ms, exponent layers took 63.05 ms, split
evaluation took 17.83 ms across 20 submissions, and committed rows took
96.77 ms. Cycle registration took 49.21 ms, including 22.95 ms for source
supports and 20.64 ms for record weights. Fq PIOP took 22.92 ms, of which
17.50 ms was on the Fq schedule. The 15.22 ms bit query is part of Fq PIOP.

## Exponent traffic and field work

For a four-child leaf forest with `B = rows × columns` logical bits and
four packed column rounds, the stripe transposition writes `B/8` bytes.
It visits `B/64` input windows and exchanges four bit-plane quadrants per
window. The three stripe-based packed rounds read one 8-byte word per
pair, or `B/2 + B/4 + B/8` bytes of load payload. A stripe is shared by
several pairs, so the distinct stripe footprint per round is `B/8`.
The materializing round reads two words per pair, or another `B/8`.
A cold streaming estimate reads `B/8` input bits and reads and writes the
stripe table once per pass. This gives `6 × B/8` streamed bytes before the
bound-field and equality traffic, or 0.112 ms for `B = 2^28` at 1.79 TB/s.
The compact input's actual bytes depend on rectangle coverage and sector
reuse. The stage target is at most twice the combined bandwidth and
arithmetic floor, with a 28 ms target for the measured layer span.

With `D = B/16` materialized fields, the dense bank writes `16D` bytes.
The later in-place binds read and write less than `48D` bytes in total and
perform fewer than `D` bind multiplications. An active materializing pair
needs eight binds, ten general products and ten multiplies by the polynomial
basis element for the product recipe, one equality product, and four
unreduced products accumulated into the reply. The baseline does that work
on every pair. A zero pattern yields the field unit. The
materializer skips the eight binds and product evaluation on an all-zero
pair, writes the same eight fields, and accounts for the constant in the
round's equality sum. The half-bucket round skips four field multiplies
and sixteen shared atomic XORs on each all-zero visit. Its zero-pattern
weight still contributes to all four nodes.

The arena reserves a stripe table for each eligible forest through the BitZ
front stage. The packed rounds read this table while the second pattern bind
and materializing bind write their outputs to the forest's bind banks. The
forest checks that the stripe range is disjoint from both banks and the node
buffer. Transposition adds one internal graph node per eligible forest and
keeps the seven exponent submissions.

The `gpu_stage_audit --budget-only` Ethereum T26 reference now includes native
BitZ tables. It planned 23,773,825,280 bytes (22.14 GiB) with both the old and
new stripe layouts, leaving 8.86 GiB under the 31 GiB cap.

For a contiguous rank-one cycle window over factored equality, let `N`
be the number of rows and `H` the number of high factors visited.
Multiplying the window's scalar into each high factor cuts the work from
`2N` to `N + H` field multiplications and eliminates the temporary
equality vector. The CPU path uses this shortcut for a single rank-one
window per record interval and retains the shared equality expansion
when several windows overlap.

## Split evaluation, Fq query and sparse comparison

- Native split evaluation reuses packed word and flag views. It reads
  records through the general decoder when the view cannot supply the
  source bits. The auxiliary path batches all terms in one tile kernel
  and one reduction kernel. For a term with widened dimensions `R × C`,
  let `L = 2^floor(log2(C)/2)` and
  `J = (R/8) × min(ceil(C/256), 64, max(1, floor(524288/R)))`.
  A full packed source pass and the coefficient, descriptor, scratch and
  reply payload total `RC/8 + 16(R + L + C/L) + 32J + 80` bytes. Overlapping
  source ranges can reuse cache lines. Dividing the sum of these bytes by
  1.79 TB/s gives the streaming floor. The field multiplication bound is
  `RC/8 + 8J` per term, omitting the first term when `C = 1`. Scratch
  stores one field per tile across all terms. The planner reserves the
  larger of this scratch and the existing reduction scratch.
- The Fq query weight kernel shares low equality factors within each warp
  and computes each high factor once per 32 records. For three classes of
  `2^20 - 1` records the modeled live weight cost drops from 72,351,675
  to at most 4,967,421 Montgomery multiplications. The 50,331,696-byte
  weight output takes 0.0281 ms at peak HBM throughput. The graph still
  submits once and uses the same arena.
- The sparse comparison record rounds share equality factors within each
  block. For one signed DIV comparison member with `2^20 - 1` records
  the modeled equality cost drops from 20,971,500 to 3,285,375 F128
  multiplications, excluding the tail case and the unchanged gap and
  polynomial arithmetic. The modeled raw row, bank and reduction traffic
  is 428,868,736 bytes, or 0.240 ms at peak HBM throughput. The kernel uses
  528 additional shared bytes per block and the same device tables and
  submissions.

## Committed rows

The Ethereum relayout uses a 13.5 KiB set of tables to encode contiguous
groups of address chunks. The tables group the 15 chunks of its 19-bit
bytecode index and 25-bit RAM index into seven fragments. A row now uses
up to three bytecode and four RAM table reads. The zero RAM index bypasses
the RAM tables. The compulsory host stream remains 32 source bytes, eight
digit bytes and 32 destination bytes per row, or 4.5 GiB at T26. That
stream would take 2.699 ms at
1.79 TB/s. The relayout uses host memory bandwidth and would require at
least 81.8 GiB/s for the compulsory stream alone to fit in 55 ms.
The relayout adds no device tables, transfers, or launches.

```python check-math
bandwidth = 1.79e12
B = 1 << 28
assert round((6 * B / 8) / bandwidth * 1000, 3) == 0.112
assert (3 * ((1 << 20) - 1)) * 23 == 72_351_675
assert 3 * (512 * (32 * 5 + 2) + (1 << 15) * 16 + (1 << 20) - 1) == 4_967_421
assert (3 * ((1 << 20) + 1)) * 16 == 50_331_696
assert round(50_331_696 / bandwidth * 1000, 4) == 0.0281
assert round(428_868_736 / bandwidth * 1000, 3) == 0.240
assert sum(24 * (1 << width) for width in (6, 6, 7, 7, 6, 6, 6)) == 13_824
assert round((72 * (1 << 26)) / bandwidth * 1000, 3) == 2.699
assert round(4.5 / 0.055, 1) == 81.8
```

## Compiler measurements

I compiled the base and changed kernel units on personal-dev with CUDA
13.4, `-O3 -arch=sm_120 --ptxas-options=-v`, and the production late-kernel
flags. The register limits below use 65,536 registers per SM and the
kernels' block sizes. They describe bounds on resident blocks and exclude
runtime scheduling and other resource limits.

| Kernel | Registers/thread, base → follow-up | Shared bytes/block, follow-up | Spill stores/loads, base → follow-up | Register bound, blocks/SM |
| --- | ---: | ---: | ---: | ---: |
| Mixed tree steps, 256 threads | 128 → 128 | 41,536 | 20/20 → 4/4 | 2 |
| Dense tree steps, 256 threads | 128 → 128 | 1,008 | 8/8 → 8/8 | 2 |
| Tree stripes, 256 threads | 46 → 46 | 8,192 | 0/0 → 0/0 | 5 |
| Fq query weights, 128 threads | New specialization, 56 | 0 | 0/0 | 9 |
| Auxiliary split tiles, 256 threads | New specialization, 96 | 1,152 | 0/0 | 2 |
| Sparse accumulate, 256 threads | 255 → 255 | 1,568 | 508/508 → 488/536 | 1 |

## RTX 5090 Vast Run #1 (`8de55c9809`)

The native CUDA gate passed 307/307 native tests, 2/2 smoke tests, and
4/4 Compute Sanitizer tools (`skipped: none`). All 46 proof-byte comparisons
matched, and peak device VRAM was 27,984.0 MiB (27.33 GiB). The trace recorded
zero T26 `.cpu` spans and four pre-existing `.cpu` spans for `bitz_aux/T16`.
Warm `eth_geometry/rv64im/T26` took 1,282.13 ms for `prove_total` and
37.79 ms for `mext.witness.committed_rows`. Four spans exceeded their targets.
`rv64i.family.setup` took 148.14 ms (target ≤ 90 ms), `bitz.exponent_layer`
took 56.30 ms (≤ 28 ms), `bitz.bridge_splits` took 16.49 ms over two launches
(≤ 5 ms), and `rv64i.family.router_cycles` took 42.64 ms (≤ 35 ms).
Warm T26 proofs took 684.38 ms for `real_btreemap` and 685.97 ms for
`real_sha2`.

# Single-chunk T26 WHIR opening on #1084

The candidate fuses weight construction with the first affine coefficient
pass, uses aligned 128-bit loads and stores in the affine streaming passes,
and fuses the static bridge's first scalar fold with the next coefficient
scan. The forward NTT keeps the same two passes for the largest opening
encode and moves three butterfly layers at a time through registers. The
changes use the existing arena banks and their lifetimes.

### Baseline and traffic

The warm `eth_geometry/rv64im/T26` RTX 5090 run at #1077 measured
53.45 ms in `rv64i.open`. The #1079 run measured 60.40 ms at
`858ddd00f9`, which predates the #1077 opening optimizations. Its per-name
timings include the integer auxiliary opening. The #1077 source layout is
the comparator for the #1084 trace opening. #1084 also includes #1079's
grinder.

| Trace operation | #1084 modeled logical device bytes | Candidate modeled logical device bytes | Kernel invocations before → after |
| --- | ---: | ---: | ---: |
| `regen_ntt` | 11,506,372,512 | 11,506,372,512 | 30 → 30 |
| `open.fold` | 18,924,699,648 | 16,777,216,000 | 8 → 7 |
| `open.fold_levels` | 3,217,899,520 | 3,146,465,280 | 48 → 45 |
| `open.grind` | See transfers below | Same transfer model | 41 → 41 |
| Retained query gathers | Outside streaming model | Same gather model | 4 → 4 |
| **Streamed banks and total kernels** | **33,648,971,680** | **31,430,053,792** | **131 → 127** |

The model counts the streamed message, weight, transform, and Merkle
payloads. Halo loads, sparse scatter, cached tables, coefficient records,
and query output are outside those sums. The HBM figures are ideal transfer
times for this payload. Actual off-chip traffic depends on caching and
transaction efficiency.

For each encode, the schedule supplies lane, message, and domain logs
`(k,c,d)`. The transform requests `2pC` bytes over `p` passes with
`C = 16·2^(d+k)` and Merkle reads another `C`. Its digest stores total
`32(2L−1)` for `L = 2^d` leaves. The Merkle bands read
`32(L/2 + L/8 + …)` through the first band of at most 64 children. The
three encodes use `(k,c,d,p) = (5,17,22,2), (5,13,17,2), (4,9,16,1)`,
and the joined encode interleaves 8 MiB of input and output. The largest
encode's `9+8` layers now exchange four shared-memory tiles across the
two passes, down from seven. Each eliminated exchange removes a shared
read and write of the 2 GiB codeword payload, for 12 GiB fewer shared
bytes. With ideal first-pass cache reuse, the first input read in each
encode is `16·2^(c+k)` bytes.

The trace bridge creates `P = 16·2^27` bytes of weights. The old first
coefficient pass read those weights and the `P`-byte message. The fused
pass computes the same weight, stores it for the first challenge, and
immediately uses it for the record. Each of the five binds streams
`3P/2^r` bytes for `r = 0…4`. Later affine levels use the same fusion
for sample additions. Their removed weight rereads total
`64 MiB + 4 MiB + 128 KiB`. Each induction's zero, transpose and merge
stream `2pD+2W` bytes with `D=16·2^d` and `W=16·2^c`. The sparse
scatter counts as the first of the `p` passes and its sparse requests
sit outside this bulk model.

Each trace grind launches one kernel and transfers 224 bytes H2D and
24 bytes D2H, for 9,184 bytes H2D and 984 bytes D2H across 41 sites.
A search reads a 192-byte seed per hash. The 24-byte control block holds
the cursor, best nonce and hash counter. The amount of device compute
and the number of control accesses depend on the first accepted nonce
and the concurrent warp claims. The seed and control fit in cache.

The maximum streaming budgets by kernel family are below. Each cell
adds the ideal device streaming time to the kernel count at 2 µs per
kernel. The grinder has 0.082 ms of launch time plus its small control
transfers and the nonce-dependent hash work.

| Kernel family | #1084 HBM + launch (ms) | First candidate HBM + launch (ms) |
| --- | ---: | ---: |
| `regen_ntt` | 6.48 | 6.48 |
| `open.fold` | 10.58 | 9.38 |
| `open.fold_levels` | 1.89 | 1.85 |

The #1077 run measured 4.586 ms for the overlapped static bridge worker
and 0.0027 ms waiting for it. That worker streams 134,217,728 logical
host bytes over `S=2^21` rows, plus its table lookups. The static first
fold reads and writes 201,326,592 host bytes. Combining it with the next
record removes a separate 67,108,864-byte host read. The static bridge
has zero CUDA launches and zero direct device bytes in those spans.

At 1,792 GB/s the modeled candidate payload takes 17.54 ms. At 2 µs
per device kernel the launch budget is 0.254 ms, giving 17.79 ms with
the two budgets added. The launch term is a model input. Hardware
timing, host submission, transcript dependencies, and computation
costs determine the observed latency.
[NVIDIA bandwidth specifications](https://www.nvidia.com/en-us/geforce/graphics-cards/compare/?section=compare-16)

```python check-math
def transform_and_merkle(k, c, d, passes, perfect_first_read=False):
    leaves = 1 << d
    codeword = 16 * (leaves << k)
    message = 16 << (c + k)
    width = leaves // 2
    children = width
    while width > 64:
        width //= 4
        children += width
    reuse = codeword - message if perfect_first_read else 0
    return (2 * passes + 1) * codeword - reuse + 32 * (2 * leaves - 1 + children)

shapes = [(5, 17, 22, 2), (5, 13, 17, 2), (4, 9, 16, 1)]
regen = sum(transform_and_merkle(*shape) for shape in shapes) + (8 << 20)
perfect_regen = sum(transform_and_merkle(*shape, True) for shape in shapes) + (8 << 20)
assert regen == 11_506_372_512
assert perfect_regen == 9_346_437_024
P = 16 << 27
fold = 3 * P + sum((3 * P) >> r for r in range(5))
assert fold == 18_924_699_648
assert fold - P == 16_777_216_000

later_shapes = [(64 << 20, 5), (4 << 20, 5), (128 << 10, 4)]
inductions = [(22, 23, 6), (17, 22, 5), (13, 17, 4)]
induction = sum(2 * p * (16 << d) + 2 * (16 << c) for c, d, p in inductions)
later = induction + (8 << 20) + sum(
    5 * size + sum((3 * size) >> r for r in range(k))
    for size, k in later_shapes
)
later_removed = sum(size for size, _ in later_shapes)
assert later == 3_217_899_520
assert later - later_removed == 3_146_465_280
before = regen + fold + later
after = before - P - later_removed
assert before == 33_648_971_680 and after == 31_430_053_792
assert round(after / 1_792_000_000, 2) == 17.54
assert [round(bytes_ / 1_792_000_000 + launches * 0.002, 2)
        for bytes_, launches in [(regen, 30), (fold, 8), (later, 48)]] == [6.48, 10.58, 1.89]
assert [round(bytes_ / 1_792_000_000 + launches * 0.002, 2)
        for bytes_, launches in [(regen, 30), (fold - P, 7), (later - later_removed, 45)]] == [6.48, 9.38, 1.85]
assert 30 + 8 + 48 + 41 + 4 == 131
assert 30 + 7 + 45 + 41 + 4 == 127
assert round(after / 1_792_000_000 + 127 * 0.002, 2) == 17.79
assert 3 * 2 * (2 << 30) == 12 << 30
assert (41 * 224, 41 * 24) == (9_184, 984)
assert tuple((1 << 21) * x for x in [64, 96, 32]) == (
    134_217_728, 201_326_592, 67_108_864,
)
```

### Measured first candidate

A single RTX 5090 ran the #1084 and `4f31589712ee` binaries
with the same audit settings. Times are for warm `rv64i.open`.

| T26 workload | #1084 (ms) | First candidate (ms) |
| --- | ---: | ---: |
| `eth_geometry` | 59.45 | 59.92 |
| `real_sha2` | 47.06 | 46.57 |
| `real_btreemap` | 47.95 | 46.93 |
| `real_dense_m` | 45.62 | 46.26 |

The candidate missed the 35 ms target. Both binaries produced all eight
cold and warm proof instances with exact CPU proof parity. The audit
reported zero `.cpu` fallbacks and zero intermediate host fold transfers.
For warm Ethereum, both transferred 338,600 bytes D2H during opening
for transcript and proof output. The candidate recorded 75 submissions
with 61 graph nodes, down from 66 nodes at the same submission count.
Whole-run measured VRAM peaked at 20.88 GiB. The planned Ethereum
device arena used 20,624.52 MiB.

On Ethereum, the overlapped bridge worker took 5.97 ms and the prover
waited 0.00268 ms for its result. The fused host first fold now includes
the second coefficient scan. Its span grew from 1.12 to 2.08 ms while
`whir.later_rounds` fell from 20.05 to 16.75 ms. The latter aggregates
both the trace and the integer opening. The first audit did not measure
the static entrance's CPU transpose separately. The separate archived
CUDA tests stopped before execution because nextest required a workspace
manifest.

### Static join and kernel refinements

The second candidate sends the static entrance's sparse query corrections
to CUDA when they fit beside the trace induction tables. It scales the
existing static weights on the host before upload. The same setup batch
merges the trace correction, reuses the trace domain for the static
transpose, then interleaves the two weights. The backend checks the
schedule's domain, weight length, query bound, and table capacity before
selecting this path.

The Ethereum T26 static entrance has `(c,d) = (17,20)`. The device adds
seven kernels to the existing setup batch. The zero, sparse scatter, four
transpose kernels, and merge add 171,966,464 logical streamed bytes. The
new table upload adds `2,992 + 24q` bytes for `q` query positions. The static
weights still use their 2 MiB upload. The transpose reuses the same arena
and adds zero result traffic. The grinder combines its two H2D writes
into one submission per site, keeping the same transfer size and kernel
count. The wide Merkle leaf uses a compact Keccak loop, and the first
bridge kernel places the nibble table's entries in distinct shared-memory
banks. Both changes keep the modeled device payload.

| Trace model | #1084 | First candidate | Second candidate |
| --- | ---: | ---: | ---: |
| Logical streamed device bytes | 33,648,971,680 | 31,430,053,792 | 31,602,020,256 |
| Device kernels | 131 | 127 | 134 |
| Ideal HBM + launch (ms) | 19.04 | 17.79 | 17.90 |

```python check-math
static_domain = 16 << 20
static_weight = 16 << 17
added = 2 * 5 * static_domain + 2 * static_weight
assert added == 171_966_464
assert 16 * sum(19 - layer for layer in range(17)) == 2_992
assert 1 + 1 + 4 + 1 == 7
revisions = [(33_648_971_680, 131), (31_430_053_792, 127), (31_430_053_792 + added, 127 + 7)]
assert revisions[-1] == (31_602_020_256, 134)
assert [round(b / 1_792_000_000 + n * 0.002, 2) for b, n in revisions] == [19.04, 17.79, 17.90]
```

### Measured second candidate and verification

The second same-card A/B compared #1084 with `e008ebeb1f`. The GPU
completed all eight cold and warm proofs in each arm with exact CPU byte
parity. Warm T26 opening improved in all four audited workloads.

| Workload | #1084 (ms) | Second candidate (ms) | Saved (ms) |
| --- | ---: | ---: | ---: |
| `eth_geometry` | 47.22 | 43.05 | 4.17 |
| `real_sha2` | 44.45 | 41.71 | 2.74 |
| `real_btreemap` | 44.57 | 41.77 | 2.80 |
| `real_dense_m` | 44.09 | 41.34 | 2.76 |

The Ethereum opening remains 8.05 ms above the target. On this card,
`regen_ntt` fell from 16.22 to 14.24 ms, `open.fold` from 15.20 to
15.02 ms, and `open.grind` from 5.57 to 5.48 ms. `open.fold_levels`
increased from 3.88 to 3.97 ms. Those four named spans aggregate the trace
and integer openings. The Ethereum trace opening recorded 75 submissions
in both arms and 66 → 68 graph nodes. Its static weight scaling cost
0.339 ms on the host. The first static bridge worker took 3.60 ms and
the prover waited 0.0015 ms for it.

The measured trace opening transferred the same 338,600 bytes D2H in
both arms, for transcript and proof output. It uploaded 4,048 additional
bytes for the 44 static join positions and transform constants. It made
zero bulk intermediate readbacks and recorded zero `.cpu` fallback
spans. Peak device use over the audit was 20.88 GiB. The planned device
arena for the measured Ethereum case was 20,624.52 MiB.

Macpro ran both requested test filters, Clippy, the report math checker,
and the no-Cargo preflight on `e008ebeb1f`. Boat `rf-x86-4` ran both
CUDA Clippy commands with `-D warnings` and built the CUDA tests without
running them. Both verification markers recorded `0`. Cargo printed the
existing duplicate-target manifest warning for `real_programs.rs`.
The second candidate passed all 23 native WHIR conformance tests on an
RTX 5090. The GPU image lacked `zstd`, so the builder unpacked the
checksummed test binaries before the successful run.

```python check-math
warm = [(47.218881, 43.045288), (44.448727, 41.709339),
        (44.565912, 41.766184), (44.094209, 41.337305)]
assert [round(before - after, 2) for before, after in warm] == [4.17, 2.74, 2.80, 2.76]
assert round(warm[0][1] - 35, 2) == 8.05
assert 2_992 + 24 * 44 == 4_048
assert 0.32291412353515625 * (1 << 20) == 338_600
```

### L2-sized encode slices and wider affine transfers

The third candidate encodes and hashes each original message-domain
coset before moving to the next on sm_120. The T26 `(k,c,d)=(5,17,22)`
encode uses 32 slices of 64 MiB. Each slice runs the two forward NTT
passes and the Merkle bottom pass. The upper Merkle bands start after
all 32 slices. The codeword, tree, and query layouts stay canonical.

This schedule adds 93 nodes to the existing graph. The conservative
logical traffic model stays at 31,602,020,256 bytes and 227 kernels, for
an 18.09 ms HBM and launch budget. With ideal L2 retention of the
intermediate stores, second-pass reads and leaf reads, the shape can
avoid up to 6 GiB of off-chip traffic. If the first pass rereads all
64 MiB of input from HBM in each slice, the maximum net saving versus an
ideal baseline input read is 4.0625 GiB. Device counters would be needed
to distinguish those cache effects.

The affine kernels issue one 32-byte instruction for each aligned lane
pair on Blackwell. For a full warp of aligned pairs, this requests 32
sectors in one instruction instead of 32 sectors in each of two
instructions. The logical streamed bytes and distinct sectors are the
same. The compact grind loop retains the same least-nonce search. In a
standalone sm_120 compile, the fused fold and coefficient kernel used
101 registers, down from 109, with zero spills. The counted grinder
used 96 registers, up from 80, with zero spills.

```python check-math
bandwidth = 1_792_000_000
message = 16 << (17 + 5)
codeword = 16 << (22 + 5)
slices = codeword // message
assert (message, slices) == (64 << 20, 32)
extra_nodes = 3 * (slices - 1)
assert extra_nodes == 93
assert 134 + extra_nodes == 227
assert round(31_602_020_256 / bandwidth + 227 * 0.002, 2) == 18.09
assert 3 * codeword == 6 << 30
assert 3 * codeword - (codeword - message) == (4 << 30) + (64 << 20)
```

### Measured third candidate

Two same-card warm Ethereum T26 comparisons used `89943d9ae2` and
#1084. The second comparison reversed the order of the two binaries.

| Ethereum T26 | #1084 (ms) | Third candidate (ms) |
| --- | ---: | ---: |
| All-workload pass | 47.44 | 44.82 |
| Reverse-order pass | 47.80 | 44.57 |

Both binaries matched all ten T26 CPU proof instances in their two runs.
The candidate passed all 23 native WHIR tests. Peak VRAM was 20.88 GiB.
The candidate kept the 338,600-byte opening D2H total with zero bulk
intermediate readbacks and zero `.cpu` fallback spans.

The candidate added 93 encode graph nodes and both comparisons showed
a slower `regen_ntt` span. On the all-workload pass, that span went
from 16.37 to 16.71 ms, and the trace opening submitted 75 launches with
161 graph nodes. The widened affine transfers improved the aggregate
fold span from 15.12 to 14.90 ms. The grinder improved from 5.99 to
4.90 ms. In the repeat, the grinder improved from 5.66 to 4.94 ms.
These spans include the auxiliary opening.

The three other warm openings measured 45.16, 44.76, and 44.42 ms
for `real_sha2`, `real_btreemap`, and `real_dense_m`, respectively.
Their #1084 times were 44.63, 44.78, and 44.40 ms. Their graphs also
grew. I removed the coset-sliced encode so the normal graph again runs
the full NTT passes before hashing. The aligned affine transfers and
compact grinder stay in the candidate. This returns the model to
31,602,020,256 logical bytes, 134 device kernels, and a 17.90 ms HBM
and launch budget.

```python check-math
reference = [47.444088, 47.803436]
candidate = [44.824105, 44.565670]
assert [round(a - b, 2) for a, b in zip(reference, candidate)] == [2.62, 3.24]
assert round(min(candidate) - 35, 2) == 9.57
assert 227 - 93 == 134
assert round(31_602_020_256 / 1_792_000_000 + 134 * 0.002, 2) == 17.90
```

### Final RTX 5090 comparison

Commit `f1f525418f` ran against #1084 on the same RTX 5090
with driver 610.57.04. The Ethereum repeat reversed the binary order.
The GPU benchmark exited `0`.

| Warm T26 `rv64i.open` | #1084 (ms) | Final candidate (ms) |
| --- | ---: | ---: |
| `eth_geometry` | 49.553329 | 45.098478 |
| `eth_geometry`, reverse order | 49.536605 | 44.714856 |
| `real_sha2` | 44.392607 | 41.531636 |
| `real_btreemap` | 44.562691 | 41.670765 |
| `real_dense_m` | 44.001674 | 40.891986 |

The candidate saved 4.45–4.82 ms for Ethereum on this card. Its fastest
Ethereum opening was 9.71 ms above the 35 ms target. The trace opening
made 75 submissions in each arm. Captured graph nodes went from 66 to 68.
The analytical model for the trace opening went from 33,648,971,680 to
31,602,020,256 streamed bytes and from 131 to 134 device kernels, with a
17.90 ms HBM and launch floor for the candidate.

| Warm Ethereum span (ms) | #1084 | Final candidate | #1084 repeat | Candidate repeat |
| --- | ---: | ---: | ---: | ---: |
| `cuda.whir.open.regen_ntt` | 16.693700 | 14.326428 | 16.284762 | 14.203497 |
| `cuda.whir.open.fold` | 15.059378 | 14.881064 | 15.107796 | 14.874926 |
| `cuda.whir.open.fold_levels` | 3.823713 | 3.934485 | 3.925158 | 3.880947 |
| `cuda.whir.open.grind` | 5.564192 | 5.427364 | 5.740635 | 4.837383 |
| `cuda.whir.open.retained_level_zero` | 0.022473 | 0.022583 | 0.022714 | 0.022414 |
| `whir.bridge_first_pass` | 5.800995 | 5.988955 | 5.792627 | 5.976380 |
| `whir.bridge_first_fold` | 1.046508 | 2.555664 | 1.102542 | 2.268058 |
| `whir.bridge_tables` | 0.435019 | 0.436219 | 0.450641 | 0.450462 |

The CUDA spans include the integer opening. The candidate waited
1.58–2.09 µs for the overlapped static bridge worker. Both binaries
produced bit-exact CPU proof matches in all ten T26 runs per arm.
The candidate passed 14 integration and nine library WHIR tests on CUDA.
Ethereum moved 338,600 bytes D2H for transcript and proof output in
each arm, with zero bulk intermediate D2H and zero `.cpu` fallback spans.
Peak VRAM over the run was 21,376 MiB (20.88 GiB). The planned Ethereum
arena was 20,624.52 MiB. Every budget fixture fit `DEVICE_BYTES = 31 GiB`.

MacPro and Boat `rf-x86-4` verified `f1f525418f`. Both
`target/verify.macpro.done` and `target/verify.boat.done` recorded `0`.
MacPro ran the two opening test filters, Clippy, report math and
preflight. Boat ran the CUDA library and all-targets Clippy commands with
`-D warnings` and compiled the CUDA tests. The report-only commit repeats
those checks.

```python check-math
warm_ms = [(49.553329, 45.098478), (49.536605, 44.714856),
           (44.392607, 41.531636), (44.562691, 41.670765),
           (44.001674, 40.891986)]
assert [round(before - after, 2) for before, after in warm_ms] == [4.45, 4.82, 2.86, 2.89, 3.11]
assert round(min(ms for _, ms in warm_ms[:2]) - 35, 2) == 9.71
before_bytes, after_bytes = 33_648_971_680, 31_602_020_256
assert before_bytes - after_bytes == 2_046_951_424
assert round(before_bytes / 1_792_000_000 + 131 * 0.002, 2) == 19.04
assert round(after_bytes / 1_792_000_000 + 134 * 0.002, 2) == 17.90
assert round(21_376 / 1024, 2) == 20.88
assert 21_376 << 20 < 33_285_996_544 == 31 << 30
assert 0.32291412353515625 * (1 << 20) == 338_600
```
