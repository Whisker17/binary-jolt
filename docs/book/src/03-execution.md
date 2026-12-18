# Execution

This chapter fixes what an accepted proof says about a program run. It defines the machine that
Binary Jolt proves, the configurations that extend RV64I, how a program becomes bytecode rows and a
key, what the verifier checks in a statement before it reads the proof, and which mechanism proves
each part of a step. Paper §3 ("Preliminaries", subsection "The RISC-V execution relation") defines
the relation, and [PIOP relations and constraint system](protocol/piop.md) gives the polynomial
relations that prove it.

## The machine

A machine state is a program counter, 32 registers `x0`–`x31` of 64 bits, and a RAM of
\\(K = 2^{\log K_{\mathrm{ram}}}\\) doublewords from a base address \\(L\\). Byte address \\(A\\)
lies in word \\(\lfloor (A - L)/8 \rfloor\\), and all words are little-endian.

- **Writes are XOR increments.** A cycle that writes register `rd` or a RAM word adds an increment
  `Inc` to it in \\(\mathbb{F}\_2^{64}\\). The protocol commits the increment, not the new value,
  and registers and RAM share one native increment per cycle.
- **Accesses.** A load or store touches the doubleword that contains its effective address. Without
  Zicclsm every access must be naturally aligned. With Zicclsm an access may cross into the next
  doubleword.
- **No traps.** There are no traps, interrupts, privilege levels, virtual memory, compressed
  instructions or atomics. `FENCE` lowers to a no-op.
- **Halts.** A run ends at a halt, a row whose successor is itself and which changes no state.

Every configuration has exactly 32 registers. Register addresses take 5 bits, and each extra
address bit would add a sum-check round and widen the register selectors on every cycle of every
proof. No instruction needs a hidden scratch register, since every instruction runs in one cycle
(below).

## The relation

The verifier's preprocessing fixes the program. A `Statement` fixes the memory layout, the public
inputs and outputs and the panic flag, and the proof header declares the trace length \\(T\\), the
RAM size and the final PC. An accepted proof establishes that some run of the program, from the
canonical initial state at the entry PC, reaches within \\(T\\) cycles the halt that the panic flag
names, at the final PC and with the stated outputs in RAM. The paper's definition "RV64 execution
relation" makes this precise with five obligations on each cycle:

- **Fetch:** the cycle executes the bytecode row at its PC;
- **Register reads:** the operands are the register contents before the cycle;
- **Register write:** `rd` receives the result;
- **RAM update:** the accessed word changes exactly by the store;
- **Successor:** the next cycle's PC is the one the instruction prescribes;

and three bindings to the statement: the first cycle starts at the entry PC, the run ends at the
final PC, and the final RAM holds the stated outputs. A chunk of a continuation replaces the entry
and halt conditions with its boundary states ([Continuations and recursion](06-continuations.md)).

## Encoded states

If any pointer chunk fails its one-hot check, the table encodes no execution. Otherwise the
verifier's relations describe a sequence of states. A single execution starts with zero registers
and the RAM image from the statement and advice. A continuation chunk resumes from its incoming
state. At cycle \\(j\\) the PC is that of the fetched bytecode row. After the last cycle it is
the declared final PC.

Every operand comes from the state before the cycle. A store adds the native `Inc` to RAM word
\\(k_j\\). Every other row adds it to register `rd`. Each record with cycle pointer \\(j\\) also
contributes its updates.

- A writing port adds each increment to the RAM word at its base plus the word offset.
  A straddling store has zero native increment.
- An Xgf128 record adds `IncHi` to the register at `rd XOR 1`, the high half of the pair.

Increments at the same address combine by XOR, even when ports alias. Other words retain their
values. The updates first affect reads at cycle \\(j+1\\).

## Configurations

A configuration is RV64I plus a subset of six add-ons. The base protocol is the same in every
configuration, and a configuration that omits an add-on carries none of its bytecode fields or
record types, so a program pays only for the extensions it enables.

| Add-on | Adds |
| --- | --- |
| M | The RV64M multiply and divide instructions |
| Zicclsm | Misaligned loads and stores, including those that cross a doubleword |
| Zbc | Carry-less multiplication |
| Xgf128 | Multiplication in \\(\mathbb{F}\_{2^{128}}\\) on register pairs |
| Xkeccak | The Keccak-f[1600] permutation and 64-byte SHA3-256 and Keccak-256 |
| Xbigint | Modular multiplication and inversion of 256-bit integers |

The production configuration, which proves Ethereum blocks, enables all six. The configuration
enters every session identifier, so a proof under one configuration never verifies under another.
[Precompile families](04-families.md) specifies each add-on.

**One cycle per instruction.** Every guest instruction executes in one bytecode row and one cycle,
including multiplications, misaligned accesses, field arithmetic and Keccak calls. Each cycle is
then one step of the configured ISA, which the paper calls the projection property. The constraint
system needs no expansion rows, no hidden state between rows and no rule for where a continuation
may cut a multi-row instruction. A straddling access reads its two doublewords through a two-word
RAM port recorded only for straddles, and register-pair field arithmetic reads the high halves of
its pairs through extra read terms that a bytecode flag switches off on every other row. Neither
adds a committed column to every cycle.

## Bytecode rows

Preprocessing lowers each decoded instruction to one row of the bytecode table. Row \\(k\\) sits at
PC \\(\mathit{pc}\_{\mathrm{base}} + 4k\\), so the PC and the fall-through PC of a row are public
functions of its index, and the verifier never needs them stored. An unsupported instruction
becomes an invalid row, zero in every field.

Preprocessing assigns operands by one rule in every configuration:

- the base of a load, store or `JALR`, and the source of a shift, go into `rs2`;
- the data of a store goes into `rd`;
- the register shift amount goes into `rs1`;
- every other instruction keeps its RISC-V fields.

A store reads its data as the old value of `rd` and writes it back unchanged, since its register
increment is zero. Loads and stores store their displacement minus \\(L\\), so the constraint rows
compute the RAM word index directly. A register form and its immediate form, such as `ADD` and
`ADDI`, share one variant, and a row whose destination is `x0` takes a variant that writes no
register. These normalizations let every router read each operand from a fixed slot.

A row's stored form holds one-hot selectors for its variant and its three registers, the low 32
bits of its immediate and of `PC + Imm`, and a few flags from which the verifier rebuilds the high
words. A committed program commits these rows as the bytecode face of its static table.

## Halts and padding

Two rows halt: `jolt.success`, for a run that succeeds, and `EBREAK`, for a run that panics. The
panic flag of the statement selects which one must end the run. `ECALL` is a valid self-loop but not
a halt, and the tracer rejects an executed `ECALL`. A row is the claimed halt when it has that
halt's variant, a zero low immediate word and equal source registers. `jal x0, 0` and zero-offset
branches loop in place, but they are not halts.

A run of \\(n\\) real cycles is proved at \\(T = \max(2, n)\\) rounded up to a power of two. The
remaining cycles are stall cycles: each executes the halt at the final PC, in the state that the
last real cycle left, with a zero increment. A halt touches no register or RAM word and is its own
successor, so every stall cycle satisfies the constraint rows. Bytecode read checking binds the
final PC to the successor of the last cycle. For a single proof or the last chunk, the verifier then
requires the row at the final PC to be the claimed halt. A public program's verifier checks the row
itself. For a committed program, bytecode read checking proves it through an extra term.

## Memory layout

The verifier admits only the canonical memory layout, which the layout's size fields determine:

- The I/O window ends at address `0x8000_0000` and holds, from its start upward, the advice region,
  the inputs and the outputs. Its start is the RAM base \\(L\\).
- Above `0x8000_0000` lie the program, a stack canary, the stack and the heap.
- The bytes between the end of the outputs and `0x8000_0000` form the I/O gap: ordinary memory that
  starts at zero, which a guest may read and write and whose final contents are not public.

**Initial RAM.** The canonical initial RAM holds the public inputs at the input region and the
program image above `0x8000_0000`, and zero elsewhere. The first chunk of an advised execution also
holds the advice words. Registers start at zero. A public program's verifier evaluates the initial
RAM itself. A committed program's verifier evaluates the input words and takes the image term from
the static table.

**Protected words.** Every proof write-protects the code, the stack canary, the inputs and the
advice region. A store may change a protected word only by a zero increment. Read checking adds a
random multiple of the protected stores to the RAM read table, so a store that changes a protected
word breaks the read identity (paper §7, "Trusted and untrusted advice and protected memory").

## Advice

Advice is data that the prover supplies and the program checks. Only untrusted advice ships: the
prover commits the advice region in its own session, at rate 1/8, and the first chunk opens it to
reduce the advice term of the initial RAM. Later chunks read the advice from their incoming RAM
snapshot. Advice requires a committed program and a registered descriptor that admits it. An
advised execution binds one common statement for all of its chunks, including the identity of the
advice commitment.

## Programs, digests and keys

A program has two digests, and both use SHA3-256 under either hash suite. The source digest covers
the decoded text rows, each with its PC, opcode, registers and immediate, and the image words.
Its domain is `binary-jolt-program-v1` for base RV64I, `binary-jolt-program-v1-pair` for any
configuration with Xgf128 and `binary-jolt-program-v1-configured` for the other configurations. The
public program digest adds the metadata, the family list and any continuation padding row, and binds
a public program into the transcript.

A committed program is bound by its `ProgramKey`, which holds, in order:

1. the digest of its registration descriptor;
2. the source program digest;
3. the metadata: the configuration, the PC base, the bytecode size and extent, the RAM base, the
   image start and size, and the entry PC;
4. the family entries;
5. the root of the static table that commits the bytecode and the image;
6. for a program built for continuations, the index of its padding row.

The key digest hashes the format and envelope versions (both 1), the registration digest and
the key body under the registration's hash suite. The transcript binds a committed program
through this digest. Since the key digest covers the descriptor digest, a verifier that pins
the key digest fixes every field of the descriptor.

## Statement checks

Before it reads the first proof message after the header, the verifier checks the statement. It
reads every later size and public value from the checked copy, never from the statement directly.
It requires:

1. **Dimensions:** \\(1 \le \log T \le 31\\) within the admitted bound, a RAM large enough for the
   configuration, and a bytecode, RAM and placement that fit the layout and the committed table;
2. **Memory layout:** the canonical layout, the program's RAM base, a RAM inside the layout's
   maximum, and inputs and outputs within their capacities;
3. **I/O, image and code:** the I/O window, the image and the code inside the RAM;
4. **Continuation boundary:** a chunk's boundary consistent with its sizes;
5. **Final PC:** a PC of the program text inside the bytecode table;
6. **Halt:** for a single proof or a last chunk, the claimed halt at the final PC;
7. **Proof shape:** one column value per committed column at the end of the cycle reduction.

The statement's advice fields must be empty: advice reaches the proof only through its commitment.

## How a step is proved

Binary Jolt proves instruction semantics with constraint rows over committed bits, and memory with
read checking over virtual tables. It has no instruction lookup tables.

| Part of a step | Mechanism |
| --- | --- |
| Instruction semantics | The 64 constraint rows of the cycle, on the adder, AND or compare rail, with three residual words that must vanish |
| Operands and row fields | The routers, which express every value the rows read as a combination of words, row fields and committed bits |
| Register reads and writes | Twist read and value checking over the virtual register table, with three reads per cycle: `rs1`, `rs2` and the old `rd` |
| RAM reads, writes and outputs | Twist over the virtual RAM table, the output check, and the protected-word term |
| Fetch, entry and successor | Shout-style read checking of the bytecode table, with entry, successor and halt claims |
| Selectors | One-hot chunks of the bytecode and RAM indices, checked by the mirror test |
| Precompiles | Records linked to the cycles that issue them ([Precompile families](04-families.md)) |

## The source trace

The prover's witness comes from a source trace that the verifier never sees. The tracer guarantees
that:

- it emits one row per executed instruction, and the instruction executed at a PC is the decoded
  instruction there;
- replaying the rows from the canonical initial state reproduces every recorded value;
- every access stays inside the I/O window or the allocated RAM, and the inputs, advice and program
  text are never changed;
- the trace stops before the first halt, and `EBREAK` sets the panic flag.

The decoder reads the program text in one of two modes. Strict mode rejects any word in the text
that is not an instruction. Data-hole mode treats such a word as data that a load may read but no
fetch may reach. The tracer and preprocessing must use the same mode. The adapter then turns each
row into the facts of one cycle under the normalized operands above, takes the final PC from the
last row's successor and pads to \\(T\\) with stall cycles.

## In the code

`binary-jolt-arith` defines `Configuration`, the bytecode rows and the layout.
`binary-jolt-isa` decodes instructions and ELF files, and `binary-jolt-tracer` and
`binary-jolt-trace` produce the execution through `binary_jolt_trace::trace_adapt`.
`binary-jolt-verifier` holds the statement checks in
`binary_jolt_verifier::statement::CheckedInputs` and the key in
`binary_jolt_verifier::key::ProgramKey`.
