These scalable CPU benchmark guests use the startup, linker and RV64I build
command from `README.md`. Cargo discovers all twelve `binperf-*` binaries.
Each takes one public `u64`: bits 0–62 are the iteration count, and bit 63
selects a lower family density by doing 32 integer stream updates per iteration
instead of one. Native and software twins must receive the same input; equal trace lengths
alone do not mean equal work. Equal-input controls check the non-family
computation. Timing controls retain that same input and repeat only their checked terminal
`JAL x0, 0` stall to match the native padded trace size, as described below.

| Prefix | Work per iteration | Native records per iteration |
| --- | --- | --- |
| `binperf-carryless` | Polynomial-basis GF128 message authentication recurrence `acc = (acc XOR message) * H` | 6 Zbc |
| `binperf-horner` | Polynomial evaluation `acc = acc * H XOR message` | 1 FHORNER128 |
| `binperf-inner` | Inner product `acc = acc XOR message * coefficient` | 1 FMACC128 |
| `binperf-mixed` | Carryless recurrence, inner-product accumulation, Horner step, integer MUL and DIVU | 6 Zbc, 2 F128, 2 M |

Every prefix has a `-software` twin and a `-control` baseline. The twins use
only RV64I, including bitwise integer multiplication and restoring integer
division in the mixed guest. Controls retain exactly the stream updates,
checksum and integer work, while omitting the binary field operations. The
mixed control retains native MUL/DIVU, so it needs `m` but no binary families.
The other controls need no add-ons. Native carryless needs `zbc`, Horner and
inner need `xgf128`, and mixed needs `m,zbc,xgf128`.

The deterministic message stream is generated in registers, requiring no large
guest input allocation. The final output is the XOR of both accumulator limbs
and the stream checksum. Controls output only the checksum. The coefficient
stream is deterministic and varies with both message limbs. The integer work
does not depend on the field accumulator, so controls perform identical
non-family work. Both zero iterations and either density are supported.

Field elements use the repository's polynomial basis with modulus
`x^128+x^7+x^2+x+1` (`0x87` reduction), and `H` is a fixed nonzero field
element. The carryless guest uses three 64-by-64 Karatsuba products, each
requiring two instructions, followed by RV64I reduction. It exercises CLMUL,
CLMULH and CLMULR. These are polynomial-basis field workloads, without the
byte/bit reversal convention of wire-format GHASH or POLYVAL.

The F128 operands always occupy nonzero even register pairs `a0/a1`, `a2/a3`
and `a4/a5`. Software code has no inline multiplication instructions. All
guests must still be compiled with the RV64I target-feature flags from
`README.md`, so the compiler cannot introduce M instructions into the twins.

The shared module also compiles directly as a host reference test:

```sh
rustc --edition 2021 --test crates/binary-jolt-trace/tests/fixtures/src/binperf.rs -o target/binperf-reference-tests
target/binperf-reference-tests
```

Its frozen output vectors were computed with full unreduced polynomial
convolution and polynomial long division, independently of the guests'
shift/reduce software multiplier. They cover seven iterations in each density,
all four workload outputs, and the controls. When compiled for a host, inline
assembly is replaced with the software operations; host tests validate the
reference computation. Native guest validation must compare complete traced
outputs to the corresponding software twins.

The archived `binperf-*.elf` files in the prover's `tests/fixtures/real`
directory are rebuilt with the command in `README.md`, then copied with their
`.comment` sections removed using `llvm-objcopy --remove-section=.comment`.
The integration test `scaled_binary_guests_match_frozen_vectors_and_family_free_controls_prove`
checks both densities against these frozen values, checks the software twins,
and proves the controls under the enabled-family configurations.

Build the host profiler separately:

```sh
CARGO_INCREMENTAL=0 cargo build --release -p binary-jolt-prover --features test-utils --example binary_multiply_profile
```

For component attribution using the round-1 hooks, run the profiler with
`--details`. Inclusive component spans overlap their parent stage, so do not
add them to the stage totals. For latency comparisons, omit `--details` and
use the runner in `crates/binary-jolt-prover/benches/binary_multiply_cpu.py`.
Each acquisition of the benchmark lock contains one interleaved round;
compilation runs separately. The runner checks load and compilation again inside
the lock before starting a proof. The runner targets software padded log T at
20/22/24, keeping native and software work identical, and reports every arm's
actual log T. Controls retain the same iteration count and extend only the terminal
fixed-point stall to the native padded trace size. The mixed benchmark also
samples a pure RV64I stream control at that padded size for the cycle unit;
its other two controls retain exactly the native M record count.

```sh
target/release/examples/binary_multiply_profile crates/binary-jolt-prover/tests/fixtures/real carryless 512 --details
python3 crates/binary-jolt-prover/benches/binary_multiply_cpu.py run --binary target/release/examples/binary_multiply_profile --guests crates/binary-jolt-prover/tests/fixtures/real --lock-command /path/to/lock --output benchmark-runs/binperf-final --sizes 20,22,24 --rounds 7
```

Local build/measurement wrappers and host admission rules still apply.
`binary_multiply_profile . compatibility 0` prints verified proof digests for
all twelve binary configurations and RV64I, Zicclsm, and RV64M with/without
records, each in public and committed mode. Capture these before and after
prover performance changes; the frozen `proof_golden` suite is a separate gate.
