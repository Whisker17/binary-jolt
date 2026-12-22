# Streaming continuation measurements

`continuations_cpu --stream` runs portable software guests with bounded
source/fact staging and one continuation witness at a time. It installs the
explicitly uncertified benchmark profile; production admission is unchanged.
Completed runs retain the proof bundle under the accepted 256-chunk cap.
Prefix runs verify chunk receipts and report `complete:false, verified:false`. Every serialized chunk is decoded with its program and statement before
whole-run verification. The [portable Ethereum block](#portable-ethereum-block)
uses an external guest build and committed block input.

Build on the measurement host before any timed run:

```sh
export CARGO_INCREMENTAL=0
export CARGO_TARGET_DIR="$PWD/target/continuations"
runs=$PWD/benchmark-runs/continuations
bash crates/binary-jolt-prover/benches/guests/continuations/build.sh "$runs/elf"
cargo build --locked --release -p binary-jolt-prover --features test-utils --bench continuations_cpu --message-format=json > "$runs/build.jsonl"
bench=$(jq -r 'select(.reason=="compiler-artifact" and .target.name=="continuations_cpu") | .executable // empty' "$runs/build.jsonl" | tail -1)
```

The timed commands below run under `"$lock"`, a benchmark lock that this
repository does not provide. Set `lock` to a command that waits until the host
is idle, holds an exclusive lock, and then runs the command after `--`. Its
`--wait-quiet` option also waits for running compilations to finish, and
`BENCHLOCK_NEED_GIB` states the memory a run needs. The Python runners in this
directory take the same command as `--lock-command` (default `$BENCHLOCK`). A compilation on the same
host skews timing, so build before acquiring the lock.

For count/seed workloads, pair each `--guest` with its ELF from the
[long-run matrix](#sized-inputs-for-the-long-run-matrix). To exercise misaligned
loads and stores, run [straddle-mix on the CPU](#straddle-mix-on-the-cpu).
The CUDA benchmark does not yet support Zicclsm.

Without a scale option, the bench uses the original two-word ELF interface:
count and seed in a 16-byte input region. `--chunks N` stops after N full
chunks and reports a prefix; omit it to finish the execution and verify its join.
`--complete --chunks N` instead requires a completed execution of exactly N
chunks. These options use the same tracer, prover, codec and output loop.

`--count` sets the workload size; `--scale` (alias `--input-scale`) selects the
scaled ELF interface and requires a complete execution. It repeats the workload, varying
the seed after the first repetition and folding all four output words. Scale 1
preserves the original workload output. Repetition bounds heap use for map and
allocation workloads. Inputs are three little-endian u64 words: count, seed,
scale. Rebuild the ELFs when changing the runtime. The build command above produces
scaled ELFs, which require an explicit scale option, including `--scale 1`.
Use the original two-word ELFs for unscaled prefix comparisons.

Size the input first with `--command census`. This checks native output and
retains no fact trace. Choose a scale with real cycles between `(chunks-1)*2^L`
and `chunks*2^L`, leaving room for cuts at complete expanded-instruction blocks.
Scaled and `--complete` runs reject a different chunk count.

```sh
"$lock" --wait-quiet -- "$bench" --stream --command census --guest sha2-chain \
  --elf "$runs/elf/software-sha2-chain.elf" --count 128 --input-scale 16 \
  --configuration rv64im_zicclsm --log-t 22 --chunks 16 --threads 16
"$lock" --wait-quiet -- "$bench" --stream --guest sha2-chain \
  --elf "$runs/elf/software-sha2-chain.elf" --count 128 --input-scale 143 \
  --configuration rv64im_zicclsm --log-t 22 --chunks 16 --threads 16 \
  > "$runs/sha2-chain-t22-n16.jsonl"
```

Use the second command for the six guests in the matrix at `--log-t 22 --chunks 16`,
then SHA-2 and ECDSA at `--log-t 22 --chunks 64`. Size each input separately. For
SHA-2, the final two requested shapes are `--log-t 25 --chunks 32` and
`--log-t 26 --chunks 1`. The first shape proves 1,073,741,824 padded cycles;
JSON reports actual guest cycles separately.

`--baseline FILE` reads a single-proof JSON line at the same log_T. No target
in this repository produces that line.
The final `single_proof_ratio` divides mean per-chunk prove time by that
single-proof time; it is null without a baseline. Both intervals include witness
construction and witness teardown. The bench also reports `core_prove_s`, measured
from entry into `rv64i.admit` through exit from `rv64i.kernels_finish`. This
interval excludes witness construction and witness teardown; kernel cleanup may
continue in the background. Allocation counters run during streaming measurements.
Add `--memory-spans` to a streaming run to emit `allocation_peak` rows when a
`continuation.*`, `rv64i.*` or `mext.*` span raises the requested-byte peak. This attribution
adds instrumentation overhead. The harness checks guest, configuration and log_T.

Each chunk JSON line reports real cycles, trace/prove/receipt-verify seconds,
process peak RSS in bytes, proof plus incoming-certificate bytes, and glue time
(snapshot construction/commit plus the incoming certificate opening). Each chunk
also reports core time, all `rv64i.*` and continuation spans, and RAM/family
dimensions. `before_commit` times admission exit to commit entry, including any
trace relayout and transcript preamble. The final row includes total and mean per-chunk core time. Prove time
includes witness construction and glue, and excludes receipt verification. Trace
time is elapsed time between chunk outputs less synchronous build/prove time.
Completed runs add whole-run join verification and confirm `verified:true`.
Every chunk reports `proof_sha3`, live requested bytes and the requested-byte
peak. The total includes peak and final requested bytes and `sha256`, a SHA-256
chain of each proof and incoming certificate, each prefixed by its u64
little-endian byte length. Live bytes include the retained proof bundle and
certificates. `--output DIR` writes chunk proofs, statements and certificates to
a new directory. RSS measures the process high-water mark; requested-byte
counters exclude allocator metadata.
Earlier chunk lines remain provisional until that final line succeeds. Global
stall padding is discarded after the first terminal fact; each proof pads locally.

## Portable Ethereum block

Build the portable jeth guest from the pinned public source with
[`scripts/build-jeth-guest.sh`](../../../scripts/build-jeth-guest.sh):

```sh
bash scripts/build-jeth-guest.sh "$runs/jeth.elf"
```

The script accepts `[--keccak] [--source REPOSITORY | --worktree WORKTREE --expected-sha256 HASH] OUTPUT_ELF`.
Every mode except `--block`, described below, builds jeth commit
[`453ba68ee98c78e88f3d7b243487ac518ab3e154`](https://github.com/a16z/jeth/tree/453ba68ee98c78e88f3d7b243487ac518ab3e154/crates/rv64-guest)
from [`a16z/jeth`](https://github.com/a16z/jeth). Without `--worktree`, the
script shallow-fetches that commit into the dedicated checkout
`/tmp/jeth-rv64-guest`; with it, the script builds the given worktree, whose
tree must equal that commit. The script runs `crates/rv64-guest/build.sh`
with Rust 1.99.1 and the Ethereum block memory map that
[the block profile](../../binary-jolt-recursion/src/ethblock_memory.rs) prints.
The guest build compiles C code, so `clang`, `llvm-ar`, `llvm-nm` and
`llvm-objcopy` must be on `PATH`.
The guest ELF depends on the absolute source path, so the fixed checkout
location forms part of this artifact's build contract. The script rejects a dirty checkout or an
ELF whose SHA-256 differs from
`673203f7f619fd2e6bd9fe094d8a433c09e0802ba38dd59d3eae346de7d455d0`.

Select the custom-0 Keccak guest with `--keccak`. It builds the same commit
with `--custom0-keccak` and requires SHA-256
`a4384f733c2bfd4ab2a86b078c468b1eff9a2bf0356cacd3a74ac29d8394d666`.
Both digests were validated on aarch64-apple-darwin with Rust 1.99.1 and
LLVM 23.1.1; another host or toolchain gives other digests.
`--source REPOSITORY` fetches the pinned commit from a local checkout
instead of GitHub; the revision and checksum checks still apply.

```sh
bash scripts/build-jeth-guest.sh --keccak "$runs/jeth-keccak.elf"
```

`--xbigint` builds the custom-0 Keccak guest with secp256k1 recovery and
verification on the Xbigint `MULMOD` and `INVMOD` words. It requires
`--worktree WORKTREE --expected-sha256 HASH`, where the worktree's tree equals
jeth commit `453ba68ee98c78e88f3d7b243487ac518ab3e154`. The script pins no
hash for this guest: Cargo hashes the absolute path of the guest's `[patch]`
vendor crates into their symbol names, so one commit built at two paths gives
two ELFs. Pass the hash of a reference build made at the same path.

`--block --worktree LOCAL_JETH --checkout BUILD_CHECKOUT`
builds the block guest pinned by
[`scripts/jeth-guest/block.lock.json`](../../../scripts/jeth-guest/block.lock.json).
The lock records the jeth commit and the SHA-256 of the block memory layout, of
the ELF and of the absolute build path. The script requires `LOCAL_JETH` to be
a clean checkout at that commit and checks the layout that
[the block profile](../../binary-jolt-recursion/src/ethblock_memory.rs) prints
against the lock. It then clones `LOCAL_JETH` to `BUILD_CHECKOUT` and runs that
commit's own `scripts/build-jeth-guest.sh --layout` there. `BUILD_CHECKOUT`
must be an absolute path that does not exist yet, its parent must exist, and
the path must match the pinned hash.

In every mode Cargo builds the guest in a temporary directory beside the output ELF, not
in the caller's `CARGO_TARGET_DIR` or Cargo build directory, and the script
deletes it on exit. The staging path must not contain `{` or `}`, which Cargo
expands as templates. The script replaces the output ELF only after the new ELF
matches the expected SHA-256, so a mismatch leaves an earlier ELF in place. The
output path must not be a directory or a symlink to one.

### Changing the Ethereum block memory profile

Edit [the block profile](../../binary-jolt-recursion/src/ethblock_memory.rs), then
run `bash scripts/build-jeth-guest.sh --xbigint --worktree "$jeth" --expected-sha256 "$reference_sha256" "$runs/jeth-xbigint.elf"`.
The helper passes the profile to the guest compiler and linker. To build the
reference at the same checkout path, export `JETH_GUEST_LAYOUT` from
`cargo run --locked -q -p binary-jolt-recursion --bin ethblock_memory` before running the guest's `build.sh`.
Regenerate the CPU vectors with the change, along with the keys, frames and
census pins that depend on the guest ELF.

Supply the JEF payload and an independent expected-output file separately.
Set `input_bin` to the payload path and `expected_output` to a 72-byte file:
32 state-root bytes, 32 block-hash bytes, then gas used as a little-endian u64.
The bench adds postcard framing to the payload and requires eight zero phase
bytes after the expected output. The Xbigint guest reads framed input from the
32 MiB advice region at
`0x7c000000` and writes its output at `0x7e000000`. The block configuration
reserves a 32 MiB stack and a 1.5 GiB heap. DataHoles decoding
permits unreached compiler abort encodings; reaching a hole fails execution.

The pinned guest executes `jolt.success` after writing the validated output
and clearing the phase word. A panic or an unexpected return from `guest_main`
executes `ebreak`. Run the CPU continuation census on the guest built above:

```sh
"$bench" --stream --command census --guest jeth --keccak --xbigint --untrusted-advice \
  --complete --family-protocol staged --log-t 26 --threads 4 \
  --elf "$runs/jeth-xbigint.elf" --input-bin "$input_bin" --expected-output "$expected_output"
```

### Scoped block census

Build `continuations_cpu` with `test-utils,trace-timing`. Use the qualified
release ELF and provide a private output directory for the serialized program
key. The census JSON includes the terminal PC and word, all 80 output bytes,
and the populations and memory observed in each cut. The scoped row requires
certificate coverage, including when you set a continuation cap.

```sh
"$lock" --wait-quiet -- "$bench" --stream --command census --guest jeth \
  --keccak --xbigint --xgf128 --zbc --scoped-row --untrusted-advice \
  --complete --family-protocol staged --log-t 26 --threads 4 \
  --elf "$release_elf" --input-bin "$input_bin" --expected-output "$expected_output" \
  --output "$private_census_dir"
```

The command above uses release admission and the generated profile for the
descriptor and trace size. To measure a capped run, add `--continuation-cap 128`
or `--continuation-cap 256`. Check that the `admission` and `census` lines agree
on `continuation_cap` and `capacity_policy`. Both must show `certificate_coverage`
set to true, positive `advice_bytes`, and a positive `cutter.edge_checks` count.

Use `--run-profile PATH` to supply a JSON object with `trace_bits` equal to
`--log-t` and `capacities` containing 68 unsigned integers in record ID order.
Zero marks an absent type. Use an explicit profile for trace sizes without
a generated entry. The default `--declaration trial` tries the capacity ladder
at each cut and falls back to the profile. Use `--declaration profile` to
declare the same capacities throughout.

To capture the initial corpus before generating profiles, add
`--seed-cuts "$reference_jsonl"` and `--continuation-cap 256` to the census.
Omit `--run-profile` and `--declaration`. Each reference line supplies
`block`, `trace_bits`, `input_sha256` of the unframed input, and a `cuts` array
of live row counts (`rows`) and RAM exponents (`ram`). The benchmark selects
one matching line, observes those fixed boundaries, and checks the terminal
instruction and output. Run each case with `--hash-suite sha3` and
`--hash-suite keccak` in separate output directories. Pass their
`capacity-capture.jsonl` files to `scripts/binary_jolt_capacity_corpus.py`.

Use `--command sample` with the same guest, input, and profile to prove the
cuts and verify the join. Omit `--output` to retain only the JSON receipts.
The proof receipts carry exact M and Xbigint populations, the domain
exponents, and the SHA-256 of each verified proof.

Provide the resulting case census, an independent execution receipt, and the
arithmetic ranges for the same release ELF to `real_programs`.

```sh
"$lock" --wait-quiet -- "$real_programs" --ethblock-observed-calls \
  "$release_elf" "$input_bin" "$expected_output" "$case_id" \
  "$case_census_json" "$independent_calls_json" --release-ranges "$release_ranges_json"
```

The caller receipt records source-cycle spans, adapted-row intersections
with the admitted cuts, and guest call inputs and results checked against the
independent execution.

### Other block censuses

For block 25698070, execute the whole guest and check its output without proving:

```sh
"$lock" --wait-quiet -- "$bench" --stream --command census --guest jeth \
  --elf "$runs/jeth.elf" --input-bin "$input_bin" \
  --expected-output "$expected_output" --chunks 249 --log-t 24 --threads 16
```

Add `--symbol-census` to a software-guest census to report raw source cycles,
software Keccak permutation entries and body cycles, and inclusive signature
recovery cycles. This requires an ELF with the Rust function symbols present.
The recovery census tracks x1 and counts each selected outermost call through
its return PC, including all callees. Its cycles can overlap the separately
reported Keccak body cycles. Require `signature_call_unfinished:false` before
using a recovery total. These counters do not measure proving time; `cycles`
outside `symbol_census` still counts expanded proving rows.

The `real_programs` bench also provides a streaming trace census.
Pass `--trusted-advice` to map the framed payload into trusted advice, with an
empty public-input stream. The portable guest keeps its existing addresses.
For the block 26437503 fixture, set `saved_elf` to the saved binary whose
SHA-256 begins with `5a55c8cd`, and use that block’s payload and expected output.

```sh
census=$(cargo bench --locked -p binary-jolt-prover --bench real_programs \
  --features test-utils,trace-timing --no-run --message-format=json | \
  jq -r 'select(.target.name == "real_programs" and .executable != null) | .executable')
"$census" --ethblock-census --threads 4 --trusted-advice --fixture-diagnostics \
  "$saved_elf" "$input_bin" "$expected_output"
```

The optional `--fixture-diagnostics` checks the ELF, framed input and expected
output against the [trusted fixture manifest](../tests/fixtures/real/rv64im-zicclsm-xkeccak-trusted.json).
It checks the entry PC, layout, complete instruction inventory and all T22 cuts.
For the public control, omit both flags and supply the same files.
The trusted run’s `fixture_diagnostics` JSON object reports physical source instruction counts
and each cut's real rows, live M records, Keccak calls and greatest RAM word
index. The simulation consumes observed facts through the adapter. Ordinary
census runs retain their existing counters and skip these diagnostics.

Use `--ethblock-precompile-census` with the same public-input files to measure
cycles in Ethereum precompiles and transaction sender verification. The mode
requires the symbol table of the portable RV64IM + Zicclsm + custom-0 Keccak
guest, with or without Xbigint secp256k1.

```sh
export CARGO_TARGET_DIR="$PWD/target/eth-precomp" CARGO_BUILD_JOBS=4
census=$(cargo bench --locked -p binary-jolt-prover --bench real_programs \
  --features test-utils --profile ci --no-run --message-format=json | \
  jq -r 'select(.target.kind == ["bench"] and .target.name == "real_programs" and .executable != null) | .executable')
BENCHLOCK_NEED_GIB=12 "$lock" --wait-quiet -- "$census" \
  --ethblock-precompile-census "$saved_elf" "$input_bin" "$expected_output"
```

Check `output_checked` and require `stack_mismatches == 0` before using the
attribution. The JSON reports each selected entry's inclusive counts and
cycles per call, including explicit zero-call entries. One source cycle
counts one guest instruction. A custom Keccak call counts as one source cycle
and one permutation. The census also counts expanded source rows at block
level. `source_m` counts executed M instructions. `live_m` counts rows that
produce M records after lowering. `inside` counts the union of selected
scopes, even if two scopes nest. Terminal calls to the runtime can leave
frames on the stack when the guest halts.

The sender row measures verification with the public key supplied in the
witness. The authorization rows measure EIP-7702 key recovery. The
`details` object counts visible field and helper entries. Its
`outer_work` excludes nested field scopes from separate cycle totals to
support arithmetic replacement estimates. Helper spans can overlap one
another and field spans. The ELF cannot identify inlined field operations
from function entries alone.

The census traces `rv64im_zicclsm_xkeccak_xbigint`, which decodes a guest
without Xbigint words to the same rows. The `bigint` object counts Xbigint
calls per class, named by prime slot and operation (`slot0_mulmod`), with the
expanded rows they occupy. `innermost_targets` attributes each call to the
innermost selected entry that is open when it runs, so the counts of all
entries and `outside_targets` sum to `calls`. `windows` counts calls in fixed
windows of `2^t` expanded rows for `t` from 23 to 26 and compares each window
with `record_domain_max`, the production bigint record domain. The prover's
cuts move whole calls and count adapted rows, so these windows only estimate
its chunks.

Append `--function-profile` to attribute cycles outside ECRECOVER, sender
verification and EIP-7702 recovery. The JSON lists the top 30 ELF symbols by
exclusive and inclusive source cycles, along with the exclusive totals by
group. Each group share uses all block source cycles as the denominator.
Inclusive totals can overlap across symbols. `memcmp_callers` breaks down
the exclusive `memcmp` cycles by the ELF symbol containing the direct call or
tail jump. Transfers from an uncovered address have a null caller. Cycles
without a witnessed entry appear under `unresolved`.

Append `--allocator-profile` for a block guest built with allocator telemetry.
The first 72 output bytes must still match the expected state root, block hash
and gas. The final 8-byte little-endian word holds the peak arena bytes in bits
0–31 and sets bit 63. Bits 32–61 are reserved and bit 62 records an
allocator out-of-memory event. The census includes `allocator_telemetry` with
the peak and configured capacity on success. If the guest reports a panic or
out-of-memory event, the census returns an error with any valid telemetry.
Ordinary block and function censuses require a final phase word of zero.

For a standalone arithmetic guest with a 72-byte expected output, use
`--additive-profile` to profile all guest functions without requiring the block
symbols. Unresolved block targets are reported separately from calls. This
mode excludes no signature cycles: a recognized signature entry counts as an
ordinary function, and `excluded_signature_cycles` is zero. To count
libsecp256k1 arithmetic entries, supply an ELF compiled with C inlining
disabled and use the ordinary optimized ELF for cycle comparisons.

For the Keccak variant, build this bench with `test-utils,trace-timing`, add
`--keccak` and supply the variant ELF. The flag adds xkeccak to the
configuration, `rv64im_zicclsm` by default. Its census reports physical source instructions, source rows including
call blocks, adapted proving rows, complete call counts in flavour order,
exact chunk cuts, and checked output. Run census with `--chunks 256` as an upper
bound, then use its returned `chunks` value with `--complete` for the CPU proof.
The adapter retains bounded source batches and delivers each batch's complete
records before its facts. Keccak runs use the retained family protocol on the CPU
under an explicit scope for provisional benchmark rows.
Keccak streaming accepts `--parallel-trace`; the parallel tracer ends each
chunk after a whole call, so a batch never splits one.

Use `--sample-chunks 92,93,106` with the census's exact `--chunks` value to
profile up to three selected CPU chunks. Omit `--complete`, `--output` and
`--baseline`. The bench reconstructs and checks the full source execution,
proves only the selected chunks, and reports no whole-run join. Proof clocks
exclude source tracing and chunk construction. Stage wall times count the
union of concurrent spans; raw inclusive span totals remain diagnostic data.
Each sample records host load before and after proving. The default counting
allocator changes allocation-heavy latency; report the allocator used when
comparing these samples with system-allocator latency benchmarks.

Use `--window-chunks 100-105` instead to prove 2 to 16 consecutive chunks while
a producer thread traces and builds the next one, as the streaming pipeline
does. Window chunks are proved in isolation, without the certificate link
between them. Each sample reports `pipelined`, and `received_s` and
`proved_s` measured from the run's start. Build with the `nvtx` feature to
mirror every span as an NVTX range for Nsight Systems.

Replace `--command census` with `--complete` to prove and join all 249 chunks.
Use `--chunks 2` without either option to prove a two-chunk prefix. Jeth requires
`rv64im_zicclsm` (the default) and does not accept scale options. Prefixes verify
decoded chunk proofs, certificate links and PC/register seams. They report
`complete:false`, `verified:false` and `output_checked:false`; only a complete
execution checks the terminal root/hash/gas and runs the whole-run join.
`decoded_verify_s` times decoded-proof and incoming-link verification. Total
`cycles` counts proved rows; `traced_cycles` also includes any prefix lookahead.

## Sized inputs for the long-run matrix

All rows use seed 5 and 16 threads. Census confirms the actual cycle counts;
only runs with a final `verified:true` line count as completed proof runs.

| Guest | ELF name | Count | log_T | Chunks | Input scale | Actual cycles |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| fibonacci | fibonacci | 65536 | 22 | 16 | 67 | 65,866,601 |
| sha2-chain | software-sha2-chain | 128 | 22 | 16 | 143 | 66,133,107 |
| sha2-chain | software-sha2-chain | 128 | 22 | 64 | 578 | 267,307,122 |
| sha2-chain | software-sha2-chain | 128 | 25 | 32 | 2303 | 1,065,066,147 |
| sha2-chain | software-sha2-chain | 128 | 26 | 1 | 143 | 66,133,107 |
| secp256k1-ecdsa | software-secp256k1-ecdsa-verify | 1 | 22 | 16 | 47 | 65,310,723 |
| secp256k1-ecdsa | software-secp256k1-ecdsa-verify | 1 | 22 | 64 | 192 | 266,801,128 |
| btreemap | btreemap | 1024 | 22 | 16 | 50 | 65,489,518 |
| merkle-tree | software-merkle-tree | 1 | 22 | 16 | 1638 | 66,425,854 |
| large-alloc | portable-large-alloc | 65536 | 22 | 16 | 84 | 66,070,072 |

For each row, use the measured-run command above with its ELF, guest, count,
scale, log-t and chunks values. Completed run arguments are also recorded in
the measurement metadata beside the JSON output. The two codec entry points
retain the existing proof format; no benchmark-specific wire format is used.

### Straddle-mix on the CPU

Each `straddle-mix` iteration combines RV64M multiplication with three loads
(`ld`, `lwu`, `lhu`) and three stores (`sd`, `sw`, `sh`). Each access crosses an
eight-byte boundary. Run this two-chunk check with `continuations_cpu`.

```sh
"$lock" --wait-quiet -- "$bench" --stream --device cpu --guest straddle-mix \
  --elf "$runs/elf/straddle-mix.elf" --configuration rv64im_zicclsm \
  --count 8500 --input-scale 1 --log-t 18 --chunks 2
```

The parser requires `rv64im_zicclsm` for `--guest straddle-mix`. It does not
check that `--elf` matches `--guest`. If you omit `--guest` or select another
guest with this ELF, the tracer rejects the first misaligned access under
plain `rv64im`.

For 16 chunks at `--log-t 22`, start with `--count 16384`. Use `--command census`
without `--stream` or `--chunks` to choose the input scale before proving.

## Controls matched to full chunks at log_T 22

These controls use seed 5, 16 threads, and `rv64im_zicclsm`. Census checks actual
cycles against 4,194,304 rows; each occupancy is within one percentage point of a
full chunk. Use the long-run matrix above for the corresponding 16-chunk inputs.

| Guest | Count | Input scale | Actual cycles | Occupancy |
| --- | ---: | ---: | ---: | ---: |
| sha2-chain | 128 | 9 | 4,162,261 | 99.236% |
| large-alloc | 69,700 | 5 | 4,182,620 | 99.721% |
| merkle-tree | 1 | 103 | 4,176,999 | 99.587% |
| fibonacci | 69,700 | 4 | 4,182,212 | 99.712% |

Take three samples per shape from the same release build, alternating chunk and
single order. Report the median and min–max across samples. For chunk runs, each
sample is the mean of all 16 chunks, including the partially occupied final chunk.
Report both full-chunk and whole-run occupancy.

## Original input-loop and prefix runs

The original public input-loop fixture remains available without `--elf`:

```sh
"$lock" --wait-quiet -- "$bench" --stream --input 128 --log-t 7 --output "$runs/input-loop"
```

The fixture uses its test profile with at most eight chunks. Original two-word
real-guest ELFs support prefix measurements, including memory attribution:

```sh
"$lock" --wait-quiet -- "$bench" --stream --guest sha2-chain \
  --elf "$runs/original-elf/software-sha2-chain.elf" --count 10000 \
  --configuration rv64im --log-t 20 --chunks 4 --threads 4 --memory-spans
```

## Streaming pipeline

`continuations_cpu` measures the CPU prover only and accepts only `--device cpu`.
The CUDA prover runs native and continuation proofs on the device, from trace
ingress through the opening, in a `CudaSession`; `continuations_cpu` does not use
`CudaSession`. For GPU runs, use `continuations_cuda` in `binary-jolt-recursion`
below.

The trace producer constructs the next witness while the ordered proof consumer
proves the preceding chunk. A rendezvous channel limits the pipeline to two
complete continuation witnesses, plus the tracer's bounded source staging.

Add `--parallel-trace` to use the existing ordered parallel source tracer.
The default uses serial source streaming with 16,384-row staging. Use
`--command census` to measure tracing without witness construction or proving,
and `--command witness` to measure tracing and host witness construction without
proving. These commands accept the same guest arguments. Census checks the
complete output. A witness prefix reports `output_checked:false`.

The JSON log separates `host_setup` and per-chunk costs. Each chunk reports
`host_build_s`, `trace_s`, proof spans, and start/finish times relative to the
pipeline start. `device_times` is null on the CPU route and holds device
telemetry on the CUDA route.

### CUDA continuation runs

`continuations_cuda` in `binary-jolt-recursion` runs streaming continuation
workloads on a GPU. Use the CPU for `straddle-mix` because the CUDA benchmark
does not yet support Zicclsm. To build `continuations_cuda`, use
`test-utils,cuda-plan` to compile and `cuda,test-utils` to link the device kernels.

```sh
cargo build --locked --profile gpu-bench -p binary-jolt-recursion --features cuda,test-utils --bench continuations_cuda --message-format=json > "$runs/build-cuda.jsonl"
bench_cuda=$(jq -r 'select(.reason=="compiler-artifact" and .target.name=="continuations_cuda") | .executable // empty' "$runs/build-cuda.jsonl" | tail -1)
```

`continuations_cuda` shares the streaming CLI, witness assembly, per-chunk
verification, seam verification and whole-run join with `continuations_cpu`, and
accepts both `--device cpu` and `--device cuda`. Pass `--proof-digests PATH` to
write per-chunk proof and incoming-certificate lengths and SHA-256 digests plus
the chained whole-run SHA-256 without device or timing fields, so CPU and CUDA
runs on the same input compare directly:

```sh
"$lock" --wait-quiet -- "$bench_cuda" --stream --device cuda --guest fibonacci \
  --elf "$runs/elf/fibonacci.elf" --count 25000 --input-scale 1 \
  --configuration rv64im --log-t 18 --chunks 2 --threads 16 \
  --proof-digests "$runs/fib-cuda.digests" > "$runs/fib-cuda.jsonl"
"$lock" --wait-quiet -- "$bench" --stream --device cpu --guest fibonacci \
  --elf "$runs/elf/fibonacci.elf" --count 25000 --input-scale 1 \
  --configuration rv64im --log-t 18 --chunks 2 --threads 16 \
  --proof-digests "$runs/fib-cpu.digests" > "$runs/fib-cpu.jsonl"
diff -u "$runs/fib-cpu.digests" "$runs/fib-cuda.digests"
```

Pass `--configuration rv64im` on both devices when comparing proofs. The
default configuration, `rv64im_zicclsm`, requires the CPU. For staged RV64IM
without advice, both devices select the same committed fixture with
`rows::fixture(options.configuration, 2)`.

Before opening a CUDA device, `--device cuda` refuses `--command` values other
than `sample`, `Zicclsm` (`CapabilityMiss::ZicclsmControl`), other extensions
(`Zbc`, `Xgf128`, `Xkeccak`, `Xbigint`, as `CapabilityMiss::Configuration`),
public runs without `--elf` (`CapabilityMiss::Continuation`),
`--untrusted-advice`, `--scoped-row`, `--sample-chunks`, `--window-chunks`,
`JOLT_CONTINUATION_PROVE_CUTS`, and runs without `--stream`.

The scout runs once, overlapping CUDA warmup. The benchmark plans each cut
as the witness is assembled and grows the arena when needed. A zero
`scout_s` means there is no separate scouting pass. The `host_setup` row
reports `cuda_setup_s` and the first cut's `planned_arena_bytes`. The
`total` row reports the maximum in `cuda.planned_arena_bytes` along with
`cuda.replans` and `cuda.arena_grows`. Each chunk records `device_times`.
Any CPU memory fallback fails the CUDA run.

Compare `process_s` for whole requests. CUDA includes setup in `wall_s`
and chunk timestamps. CPU starts those clocks after prover and builder setup.

Use the `real_programs` benchmark target below for replay measurements.

## Saved default integer proof replay

Build `real_programs` with `--release --features test-utils` and
`RUSTFLAGS="-C target-cpu=native"`. Use `make` and `replay` for benchmark admission, or
`make-release` and `replay-release` for release admission. Both pairs use the
same committed RV64IM descriptor. Use a separate directory for each pair.

```sh
RAYON_NUM_THREADS=4 "$bench" --prepared-context make "$runs/empty" empty 0
RAYON_NUM_THREADS=4 "$bench" --prepared-context make "$runs/live" live 0
printf 'sample\n' | RAYON_NUM_THREADS=4 "$bench" --prepared-context replay "$runs/live"
```

Here `$bench` names the built `real_programs` executable. Each cell uses the same
small committed program at log T 22. The live input produces 609,358 integer
records; the empty input produces none. Set the last make argument to `431947`
for the block-sized bytecode table. Each directory contains the canonical
`proof`, committed `key`, `elf`, and statement metadata in `fixture.json`.

Replay loads the key and proof bytes, verifies the proof once and records
the reads before printing `ready`. Each stdin line starts two measurements.
`cold_ns` measures verification from proof bytes through acceptance.
`decode_ns` measures a separate replay of the checked reads, including
header admission, without transcript work. Each JSON record includes the
admission policy, proof length and digests of the fixture, key and descriptor.

Build the benchmark and generate proofs before acquiring the measurement
lock. Run paired replays under `"$lock" --wait-quiet`.
