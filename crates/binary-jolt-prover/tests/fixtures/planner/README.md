# Mixed-family planner program

`source.rs` is the committed executable instruction source. The tests wrap its
words in the shared real RISC-V ELF builder; no cross compiler is required.
The eight-byte public input is an iteration count. The `filler` argument inserts
ordinary ADDIs in each iteration to vary family density without changing output.

Each mixed iteration executes MUL, MULH, DIV, REM, CLMUL and one F128 pair multiply.
This gives one direct-M, three general-M, one carry-less and one F128 record.
The F128 product crosses bit 128 and requires polynomial reduction. The RV64I
twin computes the same checksum with shift/add, subtraction and XOR loops.
Both return `266 * iterations` modulo 2^64. The execution test checks zero, one
and three iterations, and a proof test proves both guests at one iteration.

The program tests prove the mixed guest with the WHIR backend and its RV64I twin
with the transparent backend, and check the proof's nonce bytes against the
planned grinding sites. With three iterations, the mixed proof decodes three
records each for MUL, MULH, DIV and REM. Other tests prove RV64IM without M
records, which has no integer section, and MUL and DIV populations alone and
skewed, and check that the log T 20 and 22 workload declarations place each
integer class independently. Tests that use an M or binary-family fixture row
admit it with `Admission::admit(DescriptorPolicy::experimental(), ..)`. The wire
matrix proves RV64I, RV64I_ZICCLSM, RV64IM with and without M records,
carry-less, F128, the mixed configuration and mixed with Zicclsm, in both
program modes, and checks that each proof round-trips.

`pending-cases.json` lists the remaining release cases. It contains no passing
placeholder, ignored test or skipped proof. K6 must add Keccak to both computation
paths, verify source-call counts and extend the complete admission certificate
before that case can be promoted to an acceptance test.
