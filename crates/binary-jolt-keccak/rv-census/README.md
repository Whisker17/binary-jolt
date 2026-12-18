# RV verifier census

One reusable guest executes either `binary_jolt_keccak::verify` on an authentic
full padded native proof (k9, k14 or k18), or the canonical complete WhirBits
verifier on a complete proof (n9, n14 or n18, public or committed program).
The n9 case uses mixed K+M+GF; n14/n18 execute the compiled K5 permutation guest.
The host tool verifies the same input before observing guest execution. Native
verification returns opening obligations; complete verification authenticates the whole proof.
Neither path substitutes a source operation model for executed instructions.

## Maintained single-proof guest

Run the committed-program conformance corpus from the repository root. The
guest requires Rust 1.99.1 with `rust-src` and `llvm-tools`.

```sh
bash crates/binary-jolt-keccak/rv-census/run-corpus.sh target/recursion-corpus
```

The host verifies the generated KeccakF proof and replays the checked reads
on the same bytes. The guest build embeds the protocol tag, program key, trace
size, memory layout and public statement from `corpus/context.bin`. The request
carries that context and a length-framed proof.

The guest compares the context before decoding the committed key. It passes
the proof bytes to `verify` through `VerifyRequest::bytes` with
`ByteAdmission::Execution` and the default `Single` role.
The guest writes one little-endian word, `0x4b52564f50415353`, on acceptance.
The maintained ELF exposes `__census_supplied_length_bytes` to identify its input
binding. The outer consumer forms the public input by prepending the supplied
request's byte length as a little-endian u64. It checks the entire encoded
input against the outer proof statement under the pinned guest key and resource
policy. The guest rejects a declared length beyond the supplied length and
checks only the supplied suffix for nonzero bytes. The outer consumer requires
the declared length to equal the supplied length, normal termination,
`panic = false`, and the eight-byte success receipt.

`check-guest.sh CONTEXT AUDIT-DIRECTORY` builds the profiling guest first and
the maintained RV64IM+Xgf128+Xkeccak guest last. It compares each guest's
compiler trap counts by function and instruction word against its reviewed
inventory. The maintained guest's closure audit checks the RISC-V ELF header and
the root package name. It rejects forbidden dependencies and features in the
target-resolved tree, rejects forbidden symbols and thread thunks in the linked
ELF, and checks that every required symbol is present.
The host corpus driver checks instruction admission against the maintained ELF
and its exact trap manifest. Reaching a trap fails execution.
The corpus also checks that the build rejects a companion
with the same layout and a different branch route table. A separate test guest
combines a single-iteration RV64IM proof with the KeccakF request. The driver
compares both receipts with native verification so the mixed schedule exercises
the integer and fallback paths.

The run saves the audited outer program at `guest.elf`, its SHA256 in
`audit/closure.json` and per-case counts in `cycles.jsonl`. The counts report
expanded source rows and, for ordinary corpus cases, physical instructions.
The allocation refusal check relinks the same guest with a 64 KiB heap in
`oom.elf`. The default guest retains the fixed 2 MiB stack and 1536 MiB heap.
Both use the single-hart std runtime. The maintained guest accepts the
committed inner context and supplies no entropy tape.

## Recursion node

The node verifies up to 12 adjacent base chunks or two to four adjacent node
proofs.
It exports one interval receipt. The receipt
binds the base program key, node key, and execution. The native root verifier
derives this context from the trusted chunk request and node key before
accepting a complete interval.

The driver builds one ELF and uses one registration row for the entire tree.
The guest plans base children from their admitted statements. For node proofs
the parent also derives each child's arithmetic schedule from that child, with
the verifier's online BitZ planner (`binary_jolt_verifier::bitz::plan::plan`),
instead of embedding schedules at build time.

The node takes one kind of child per request. A block with up to 12 chunks
fits in one leaf. For 13 chunks, mixing a 12-chunk leaf with the last raw
chunk would save a singleton proof while keeping the same depth of two.
The scheduler can also carry an unmatched proved leaf to the next level
without a unary merge. Supporting mixed children would add an admission
rule that combines both kinds' row and arithmetic budgets.

After building the host tool as shown below, export three chunks and prove
the tree on CPU.

```sh
host="$CARGO_TARGET_DIR/release/examples/keccak_native_verifier_census"
"$host" generate-continuation-chunks target/chunks 3
cargo run --locked --release -p binary-jolt-recursion --features test-utils,scoped-eth --example prove_block -- \
  --export target/chunks target/node-guest /usr/bin/env \
  "$(rustc +1.99.1 --print target-libdir)/../bin/llvm-objdump" target/node-proofs
```

To build and inspect a node independently, use the same guest and key for
both base and recursive advice. The row budget determines how many children a
node can admit.

```sh
rv=crates/binary-jolt-keccak/rv-census
bash "$rv/build-guest.sh" --no-default-features --features node --bin node-rv-verifier-guest
elf="$CARGO_TARGET_DIR/rv64im-census/release/node-rv-verifier-guest"
llvm="$(rustc +1.99.1 --print target-libdir)/../bin"
python3 -B crates/binary-jolt-trace/tests/gf128/inventory-runtime.py "$elf" \
  --objdump "$llvm/llvm-objdump" --write-manifest target/node-traps.json
"$host" export-node-key "$elf" target/node-traps.json target/node.key
"$host" assemble-node target/node.key target/leaf.input target/leaf.advice \
  base:target/chunks/chunk-0/accepted.bin base:target/chunks/chunk-1/accepted.bin
"$host" check-node "$elf" target/node-traps.json target/leaf.input target/leaf.advice
```

The guest reads each child frame from word-aligned advice. Each proof
contains its opening data in verifier order.
The host validates the node receipt and records instructions, expanded
rows, padded rows, and RAM exponent. The prover uses the padded trace
for node proof generation.

## Build and run

Use the workspace's serialized build runner with Rust 1.99.1 and its matching
`rust-src` and `llvm-tools`. The guest script pins that toolchain, clears host
CPU/linker flags, and builds the standard library for the local target. Its nested
lockfile must include the complete verifier closure with the workspace's pinned
Git and registry versions before the locked build.

Use the trusted context from the maintained corpus to check both trap baselines.
The audit leaves the maintained ELF at the guest build path. Rebuild the
default guest there before running the profiling census.

```sh
CARGO_TARGET_DIR=target cargo +1.99.1 build --locked --release \
  -p binary-jolt-prover --features test-utils,trace-timing \
  --example keccak_native_verifier_census
CARGO_TARGET_DIR=target/keccak-rv-guest \
  bash crates/binary-jolt-keccak/rv-census/check-guest.sh \
    target/recursion-corpus/corpus/context.bin target/keccak-rv-guest/audit
env -u BINARY_JOLT_CENSUS_TRUSTED_CONTEXT -u BINARY_JOLT_RECURSION_TEST_OOM \
  CARGO_TARGET_DIR=target/keccak-rv-guest \
  bash crates/binary-jolt-keccak/rv-census/build-guest.sh
```

The default guest artifact is
`target/keccak-rv-guest/rv64im-census/release/keccak-rv-verifier-guest`.
`CARGO_TARGET_DIR` can select another isolated directory. Reserve memory and set
`RAYON_NUM_THREADS` outside the process. Mac-local measurements take the external
benchmark lock for each round. Builder generation and execution use builder-side
slot locks and resource limits; remote-result controllers must not acquire the
Mac benchmark lock.

```sh
target/release/examples/keccak_native_verifier_census generate input-k9.bin 9 1
target/release/examples/keccak_native_verifier_census census \
  target/keccak-rv-guest/rv64im-census/release/keccak-rv-verifier-guest \
  input-k9.bin data-holes target/keccak-rv-guest/audit/profiling-traps.json
```

`generate` accepts k9, k14 and k18 and an optional seed, defaulting to 1. It
proves the full padded native batch, checks the verifier, transcript EOF and
every returned opening, then writes the input envelope and a JSON inventory.
Generating k18 builds the entire native witness: the source memory subtotal is
about 1.5 GiB before scratch and allocator overhead. An initial reservation of
6 GiB is an estimate, not a measured peak bound.

`generate-outer <input.bin> <public|committed> <entropy.bin> [9|14|18]` defaults
to the existing mixed n9 integration guest. The n14/n18 cases use the committed
K5 `keccak-permutations.elf` fixture with 8193/131073 actual PCALLs, respectively,
under RV64I+Xkeccak. All sizes use the existing WhirBits preparation path with
strict inner-guest decoding, canonical admitted trace sizing and full proof
verification. The generator checks the observed call count and requires the
resulting descriptor to match the requested n. Supply a frozen host OS entropy
tape for standard-library HashMap seed initialization during input preparation,
separately from all protocol proof data. Canonical committed-key reconstruction
and proof verification do not request entropy:

```sh
python3 -c 'import os,pathlib; pathlib.Path("entropy.bin").write_bytes(os.urandom(256))'
target/release/examples/keccak_native_verifier_census \
  generate-outer outer-public.bin public entropy.bin
target/release/examples/keccak_native_verifier_census \
  generate-outer outer-committed.bin committed entropy.bin
# Larger genuine complete proofs, one size and mode per reserved run:
target/release/examples/keccak_native_verifier_census \
  generate-outer outer-n14-public.bin public entropy.bin 14
target/release/examples/keccak_native_verifier_census \
  generate-outer outer-n18-committed.bin committed entropy.bin 18
```

Larger complete proofs allocate the actual VM trace, family witness and PCS
state in addition to the native witness; the native-only 6 GiB reservation is
not a complete-proof memory estimate. Reserve for the complete workload before
generation. Allocation refusal or failure to fit the bounded profiling guest
heap remains a failed run. Rebuilding the guest after changing its accepted
sizes also requires inspection and regeneration of its frozen compiler-trap
manifest.

Execute each complete input with the same `census` command. The tape is bounded
to 4096 bytes; exhaustion fails. JSON records its digest, length and actual bytes
consumed. The custom getrandom backend and the standard-library OS interface
consume one byte-granular tape. Canonical committed-key reconstruction and proof
verification both use entropy-free VerifierState, including when proving features
are also enabled. The tape remains a bounded runtime input; it generates no proof
and changes no verifier challenges. Reuse the same frozen tape when comparing
executions.

## Instruction admission

For a failed `prove-node` preflight, set
`JOLT_BACKTRACE=1` and capture stderr. The host reports guest failure-handler
symbols and their `a0`–`a2` arguments, plus termination, panic and status fields.
This byte-backed executor does not provide the tracer's symbolized call stack.

Compact guest builds may set `BINARY_JOLT_CENSUS_REQUEST_LIMIT` to a request
capacity in bytes, aligned to eight bytes and including the request's own length word. The supplied-length
prefix is additional. This setting can only narrow the mode's default region;
the runtime and host both enforce the linked limit. A smaller public I/O region
can leave more heap within the same RAM domain. Rebuild the ELF, inventory and
node key together, and assemble inputs against that key before proving.

`census <guest.elf> <input.bin> [strict|data-holes [manifest.json]]` defaults
to `strict`. The profiling guest contains compiler `UNIMP` trap words
(`0xc0001073`) in abort and unreachable paths. Strict decoding rejects them
as unsupported CSR instructions.

The explicit `data-holes` option uses the existing architectural decode mode:
image bytes remain present, unsupported text words become holes, and execution
fails if a hole is reached. Preprocessing, decoded instruction inventory and the
source backend use the same selected mode. The tool additionally requires one
complete aligned text section. Its whole ELF hash and every omitted 4-byte
location must match the selected exact manifest; each omitted word must equal
`0xc0001073`. The commands above compare the Rust 1.99.1 ELF against the reviewed
`guest/profiling-traps.json` baseline, then write its exact hash, trap addresses
and function-relative trap offsets to the manifest passed to `census`.
Unexpected bytes, trap locations or fragments fail provenance validation.
A rebuild requires another baseline check and exact manifest generation.
The guest must also execute successfully before its census is accepted.

The version 2 maintained and profiling baselines store one count for each
normalized function and trap word, sorted by function then word. Normalizing
drops the `::h<hash>` suffix and the ` (.N)` suffix LLVM adds to internalized
local symbols, since both change between builds of the same source. A trap can
move within its function without changing the baseline. To prepare an update,
run the inventory command with `--write-baseline CANDIDATE` in place of
`--check-baseline` and review the diff before replacing the committed file.

The historical `census <guest.elf> <input.bin> data-holes` invocation uses the
embedded `guest/compiler-traps.json`. It binds the historical Rust 1.95 ELF
and its 29 trap words. Supply the explicit manifest from the matching baseline
check when running the Rust 1.99.1 profiling build.

## Measurement contract

The envelope is a profiling input format. Native inputs bind the production
messages, nonce stream, output claim and all expected returned points and values.
Complete inputs contain the genuine proof, statement and public ELF or committed
program key; the guest calls the existing complete verifier once. JSON labels
which scope ran, and reports the complete proof's canonical front-end, native and
opening nonce inventory, encoded nonce bytes, difficulties and calibrated budget.
Larger or sharded outer geometries remain separate source models unless actually
executed.

The target enables RV64M and disables A, C and their independently enabled
subextensions. Existing transcript permutation lowering uses Xkeccak. Polynomial
basis F128 uses its existing software implementation: actual Xgf128 calls are
zero. Static F128 product counts are labeled source models. Standard-library
atomic ABI calls use local volatile operations in one hart with no interrupts or
threads; this runtime does not implement concurrent atomics. Unavailable OS
services fail.

Long executions report their absolute source-row count, phase and guest PC on
stderr every `2^30` rows. These progress messages are host diagnostics and do
not change guest instruction counts. Successful results remain JSON on stdout.

The bounded production observer distinguishes physical instructions from expanded
expansion rows. Per-phase counters cover input preparation, the canonical verifier
call, result export and termination. Ordinary load/store bytes use the canonical
instruction width. Actual lane memory reads and writes, including the read side
of read/write lanes, must match the completed call inventory. Phase rows,
physical and virtual rows, calls and lane traffic satisfy conservation checks.
Parsing, allocator instrumentation and phase markers contribute to physical
counts and are not subtracted as an estimate.

Allocation counters report requested live bytes, their peak, allocation,
reallocation and deallocation calls. The bounded bump allocator resizes the
last allocation in place and reclaims consecutive freed blocks at the arena's
end. The retained bump span reports the current arena extent, including block
headers and alignment. The touched heap span reports the highest observed RAM access.
These counters do not measure host RSS, guest stack peak or cache traffic.
The observed stack word-address span covers actual RAM
accesses below the exported stack top, excluding untouched stack space.

The host checks shared MMIO addresses against `MemoryLayout` and actual linker
stack/heap bounds against decoded program size and configured RAM. The guest has
a 2 MiB stack, a 1536 MiB bounded bump heap, a 4 MiB public input region and a
136-byte result region. A bounded allocation refusal is a failed execution,
not a completed measurement.

The runtime borrows the request from the immutable public input region after
checking the length and the applicable padding rule.

The shared `memory.rs` reserve feeds both linker bounds and host admission.
It allows cumulative bump storage to exceed the peak live allocation while
keeping both counters visible. Exhausting the reserve still fails execution;
the reserve is not a claimed verifier live-memory requirement.

### Pinned verifier ledger and CPU outer proof

Use the context, request and ELF from the pinned corpus. Build the host example
with `--release --features test-utils,trace-timing`. Run measured commands
through the benchmark lock and a supervisor that stops the process above
48 GiB RSS.

```text
keccak_native_verifier_census ledger-recursion ELF TRAPS CONTEXT REQUEST [PC_COUNTS_TSV [STAGE_SITES_TSV]]
keccak_native_verifier_census prove-recursion ELF TRAPS CONTEXT REQUEST [OUTER_PROOF]
```

Generate the context and accepted request together. The pinned guest build
embeds the exact bytes of each context listed in
`BINARY_JOLT_CENSUS_TRUSTED_CONTEXT`. The guest authenticates the request
context against them before verifying. Every
verifier substitutes the checked layout into the lane route templates that the
verifier crate embeds, so the build emits no per-request route tables.

The guest constructs the requested planning frontiers from protocol constants.


Set `BINARY_JOLT_CENSUS_TRUSTED_CONTEXT` to the absolute path of the context
for every pinned build; separate several contexts as in `PATH`. For the
ledger, pass `--no-default-features --features ledger` for software F128 and
Keccak, and `--no-default-features --features maintained,ledger`
for Xgf128 and Xkeccak.
Save both ELFs before running the pair. The ledger builds export phase
boundaries and allocator counters through the existing output region.
The frozen maintained ELF reports whole-run counts and stack use.
`PC_COUNTS_TSV` records counts at the source instruction's PC, including
its expanded rows. Build with `CARGO_PROFILE_RELEASE_DEBUG=line-tables-only`
to resolve the PCs to source and inlined calls.

When `PC_COUNTS_TSV` is set, the ledger also counts calls, bytes, and rows for
`memcpy`, `memmove`, and `memset` by return address. Resolve the return address
minus four to find the calling instruction and its inlined source frames.
The ledger also reports the bytes each call can handle with aligned 64-bit
accesses.

Generate `STAGE_SITES_TSV` from the same ELF and checkout with
`python3 crates/binary-jolt-keccak/rv-census/ledger-sites.py ELF STAGE_SITES_TSV`.
The script requires `llvm-objdump` and `llvm-symbolizer`. The ledger uses
the stage of each instruction's inlined source location and passes that stage
to callees without a source label. It reports unassigned verification rows
under `unattributed`.

Every `ledger-recursion` result includes `opcode_histogram.total` and
`opcode_histogram.phases`. These maps count source instructions and expanded
rows by mnemonic, including each RV64M, Xgf128, and Xkeccak opcode. Each row of
an expansion counts toward its source mnemonic. An omitted mnemonic has zero
instructions and rows. A guest without phase markers uses the phase `all`.
When the stage site map is supplied, `opcode_histogram.verifier_stages` and
`opcode_histogram.planning_stages` group the same counts by stage and phase.
The planning breakdown requires a map that includes planning labels.
`runtime_routine_rows` counts rows executed in the memory and allocator
symbols for each verification stage and phase. Copies and fills called by
the allocator count in their own routines.

The `planning_stages` counts cover the whole guest execution, including proof
decoding. They distinguish BitZ plan setup, frontier construction, and
candidate scoring. Add those categories to `unattributed` to recover the
total expanded rows. `verifier_stages` continues to cover the verification
phase alone. A site map produced before the planning categories were added
returns `planning_stages: null`. A map with some planning labels must contain
each planning category or explicitly mark it absent. When symbolizing an ELF
from another checkout, pass its source directory to `ledger-sites.py` with
`--source-root`. The line numbers in the ELF refer to that checkout.

#### RV64IM census fixtures

Run `generate-rv64im-recursion DIRECTORY LOG_T` with the same host example.
The measured inputs use log T 20, 24 and 26. The command writes
`context.bin` and `accepted.bin` for the compiled RV64IM
modular multiplication program. The driver checks the padded inner trace
size and verifies the encoded SHA3-256 proof with the benchmark descriptor.

Set the pinned context variable for each request and build the guest with
`--no-default-features --features test-utils` and line tables.
Generate the exact trap manifest for that ELF with `inventory-runtime.py`.
Generate a stage site map for the same ELF with `ledger-sites.py`. Pass the
ELF, trap manifest, context, request, PC counts output path and stage site map
to `ledger-recursion` in that order.
This research build uses the caller-scoped benchmark descriptor for the
pinned committed statement. The maintained guest and its closure audit
require the ordinary admission policy.

#### CPU outer proof

For an outer proof, build with `--no-default-features --features maintained,compact`.
This keeps the same request and receipt contract and reserves 256 KiB for the
request plus eight bytes for its supplied length. Use the trap inventory tool
to generate an exact manifest for
each ELF. The `prove-recursion` command streams the execution to check its
trace and RAM dimensions. Passing a proof path enables trace collection and
CPU proving under a scoped benchmark descriptor. The driver checks the
canonical proof against the exact public request and receipt, and checks
that changed input, receipt, program key and inner proof bytes fail.

This experiment uses the pinned M-free SHA3-256 inner fixture. The CPU proof
path requires the existing test-only descriptor, normal termination and at
most 2^26 padded rows. The compact accelerated guest accepts in 40,606,571
rows with RAM exponent 20. The CPU prover rejects this execution at the
descriptor's calibrated Keccak budget.

The compact build also supports software SHA3. Use
`--no-default-features --features compact,binary-jolt-verifier/xgf128` to keep
field acceleration. This build uses ordinary RV64 instructions for hashing
and has its own ELF, trap manifest and committed outer key. With the default
unroll threshold, the measured software SHA3 builds pad to 2^27 rows on the
accepting request.

Optimization level 3 and an LLVM unroll threshold of 600 reduce the software
SHA3 execution to 61,693,824 rows, which pad to 2^26. To build this variant
from the repository root, set the same pinned context and request variables
and use the guest manifest and target directly:

```sh
guest=crates/binary-jolt-keccak/rv-census/guest
RUSTC_BOOTSTRAP=1 CARGO_INCREMENTAL=0 CARGO_PROFILE_RELEASE_OPT_LEVEL=3 \
  CARGO_BUILD_JOBS=4 CARGO_PROFILE_RELEASE_DEBUG=line-tables-only \
  CARGO_TARGET_RV64IM_CENSUS_LINKER=rust-lld \
  RUSTFLAGS='--cfg getrandom_backend="custom" -C target-feature=-a,-c,-zca,-zaamo,-zalrsc -C llvm-args=-unroll-threshold=600' \
  cargo +1.99.1 -Zjson-target-spec -Zbuild-std=std,panic_abort build \
  --release --locked --manifest-path "$guest/Cargo.toml" \
  --target "$guest/rv64im-census.json" \
  --no-default-features --features compact,binary-jolt-verifier/xgf128
```
