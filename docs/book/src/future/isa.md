# Atomic, compressed and system instructions

Binary Jolt proves RV64IM with Zicclsm and its custom extensions, one instruction per cycle.
Stock RISC-V toolchains and the upstream Jolt guest runtime also emit atomic memory operations
(RV64A), compressed instructions (Zca), accesses to machine-mode control and status registers
(Zicsr), and the ECALL and MRET instructions of a trap path. Binary Jolt guests must avoid all of
these, so stock binaries, the upstream SDK runtime and std guests on ZeroOS cannot be proved.

This chapter proposes support for them that keeps one cycle per instruction. Atomic, CSR and trap
instructions reach memory through the single-cycle ports that the precompile families use, and
the machine-mode registers live in a page of RAM below the guest's memory. Compressed
instructions run on a halfword bytecode grid that only programs with compressed code use. None of
the design is implemented.

| Instructions | Row | Proof object |
|---|---|---|
| Atomic memory operations, LR and SC (Zaamo, Zalrsc) | one ADVICE row | one record of a read-modify-write family, Rmw |
| CSR instructions on six machine-mode CSRs | one ADVICE row | one Rmw record |
| ECALL, MRET | one native trap row | one record of a Trap family |
| Compressed instructions (Zca) | one native row at a halfword PC | none |

## Why the instruction set must grow

The standard bare-metal Rust target enables M, A and C. The compiler emits a compressed encoding
wherever one exists, and Rust atomics compile to AMO or LR/SC instructions. The upstream SDK
runtime installs its trap vector with a CSR write at boot and serves system calls through an
ECALL handler that returns with MRET, and ZeroOS, which provides std, reads and writes all six
CSRs. Binary Jolt rejects all of these instructions ([Execution](../03-execution.md)).

Upstream Jolt proves RV64IMAC with the trap path by expanding each instruction into virtual
instructions. This design adopts upstream's machine-mode semantics, with the divergences listed
at the end, but not its expansions, which cost 3 to 21 cycles per atomic instruction, up to 6
per CSR instruction, 6 for ECALL and 3 for MRET.

The design keeps one cycle per instruction, adds no column to every cycle, follows the RISC-V
specifications for one hart with Machine mode only, costs nothing for programs without compressed
code, and keeps every new error term far below \\(2^{-120}\\).

## Design decisions

### Memory effects through ports

An atomic or CSR instruction reads a memory word, writes it and writes a register in one step. A
native row has one RAM access and one increment column, which carries either the register write
or the RAM write. The design therefore lowers each such instruction to an ADVICE row that writes
the destination register, and moves the memory read and write into the record of a port family.
The paper's lemma "Atomic projection of vectorized port calls" proves that a read-write port call
is atomic in its cycle ([Precompile families](../04-families.md)). A second increment column
would instead make every program commit 64 more bits per cycle for rare instructions.

### Machine state in a system page

The six CSRs and the LR reservation live in eight RAM words directly below guest RAM. Every word
starts at zero, so the initial-memory evaluation does not change. Write protection covers the
page, only two system ports write it, and snapshots carry it as ordinary RAM. A separate CSR
memory would duplicate RAM's memory-checking sum-checks for eight words.

### Two families with tiled classes

All atomic and CSR instructions share the family Rmw, and ECALL and MRET form the family Trap. A
class fixes everything that is not data: operation, width, lane offset, register or immediate
form, whether the result is discarded, and the outcome where an instruction branches. Each class
has fixed equations. Classes are selected by dyadic tiles: the binary
decomposition of each class's public live count gives public tile columns. An unused class has no
tile and no port activity, so the classes cost only what the occupied ones cost. One record table
per class, as Xbigint uses, would exceed the admission limit on record domains.

### Old words and bit-level equations

A port that must know the pre-call word commits it, and read checking compares it with RAM at the
port's address. The atomic and CSR operations are single-word
carry, borrow, AND and prefix-OR chains, with no multiplication. A new record relation,
BitwiseCheck, states them as degree-3 identities on the record's bits. BitZ's integer machinery is
not needed for bitwise chains.

### The trap model

The machine has one hart, Machine mode only, no interrupts and one exception, ECALL. EBREAK stays
the failure halt, and a run that would raise any other exception has no witness. ECALL and MRET
jump to addresses stored in RAM. An ADVICE row falls through, but a native row can jump: each trap
row reads mtvec or mepc with an ordinary read-checked load and takes the masked value as its next
PC. The Trap family then writes the CSRs that the trap changes.

### Compressed code on a per-program halfword grid

The verifier evaluates each bytecode row's PC and fall-through without committing them, because
row \\(k\\) has PC \\(p_0 + 4k\\). A program with compressed code keeps this geometric form with
stride 2, and the second halfword of each 32-bit instruction becomes a hole, an invalid row. Key
derivation computes the stride from the program, so a program built without C keeps stride 4 and
its table under any configuration.

A stride fixed by the configuration would double the table of every program without compressed
code. A table indexed by instruction would lose the geometric PC, and every statement check that
maps a PC to a row would need a prover-supplied index. One fall-through lane at degree 3 would
save static lanes but add a field element to every bytecode round: static lanes are free and
proof bytes are not.

### Every key carries the new families

Every guest built with the upstream runtime needs Zicsr at boot, the families add no per-cycle
column, and an empty family adds no header bytes. The design therefore gives every key the Rmw and
Trap families, unless a measurement shows that the empty families cost RV64I proofs more than a
negligible amount. Zca gets its own add-on bit, because it changes the lane layout.

## Proposed design

### The system page

Page words 0 to 7 hold mtvec, mepc, mstatus XOR its reset value, mcause, mtval, mscratch, the LR
reservation and a reserved word. The XOR makes every word start at zero, and words 1 to 4 are
contiguous, so one four-lane port covers everything ECALL writes. Layouts reserve 64 bytes below
guest RAM, and admission requires every chunk's RAM domain to contain the page. Existing
protection keeps the page fixed: native stores to it have no witness, and only port writers at
public page words are exempt.

Write \\(L\\) for the start of the I/O window, a multiple of 8. LR at address \\(a\\) stores
\\(a - L\\), with the low bit marking a doubleword, which keeps the value linear in the record's
address digits. An SC succeeds exactly when the reservation names its address with at least its
width, as in upstream, and every SC clears the reservation.

### The Rmw family

An Rmw row keeps the source registers and carries the class code in its immediate. A record holds
four words: Old, the accessed word before the call; Resv, the old reservation; Src, the source
value; and a chain \\(c\\). The guest port addresses guest word \\(A\\), with a lower bound that
keeps \\(A\\) in guest RAM, and the system port addresses the class's page word. A link binds the
record to its cycle by a random combination of the row's rs1 value (the byte address
\\(L + 8A + o\\) for lane offset \\(o\\)), rs2 value, result and class code. Because
\\(L \equiv 0 \bmod 8\\), the link fixes the low address bits, so a misaligned access has no
witness.

| AMO | Chain \\(c\\) | Delta written to the guest lane |
|---|---|---|
| SWAP / XOR | none | old ⊕ src / src |
| AND / OR | old ∧ src | old ⊕ c / src ⊕ c |
| ADD | carries of old + src | src ⊕ (c ≪ 1) |
| MIN, MAX, MINU, MAXU | borrows of old − src | old ⊕ src to take src, 0 to keep old |

The final borrow \\(c_h\\) at the top bit \\(h\\) is the unsigned comparison, and XORing in
the two sign bits gives the signed one. Each outcome class fixes the comparison by one equation.

For SC, \\(\delta\\) is the reservation XOR the expected value, which is linear in the record and
zero exactly when the reservation covers the access. The chain is the prefix-OR of \\(\delta\\),
so \\(c_{63} = [\delta \ne 0]\\), and the class equation \\(c_{63} = t\\) selects success or
failure. A CSR instruction writes Src, \\(\mathrm{Old} \vee \mathrm{Src}\\) or
\\(\mathrm{Old} \wedge \neg\mathrm{Src}\\), computed through \\(c = \mathrm{Old} \wedge
\mathrm{Src}\\) and masked by the CSR's WARL rule. An immediate form forces source bits 5 to 63
to zero. Every result is a linear form in the record plus a class constant.

BitwiseCheck states each chain bit by bit as

\\[
c_z + F(u_z, v_z) + c_{z-1} \cdot G(u_z, v_z) = 0, \qquad c_{-1} = 0,
\\]

with \\((F, G)\\) equal to \\((uv, 0)\\) for AND, \\((uv, u + v)\\) for carry,
\\(((1 + u)v, 1 + u + v)\\) for borrow and \\((u, 1 + u)\\) for prefix-OR. Over
\\(\mathbb F_2\\) the carry form is the majority function. The chains are committed bit columns,
and the relation runs over \\(6 + m\\) rounds at degree 3 for \\(m\\) record bits.

Rmw rows are ADVICE rows, so the Rmw count joins the advice coverage equation. Parity coverage is
safe: the class, the cycle's registers and the pre-call state fix every record field, so all
records at one cycle are identical, and an odd number of them adds up to one write in
characteristic 2.

### The Trap family

Each trap row clears the low bits of mtvec or mepc to form its next PC, so a trap successor is
never the odd PAD PC. The Trap port covers mepc, mstatus, mcause and mtval.

| Class | mepc | mstatus | mcause | mtval |
|---|---|---|---|---|
| ECALL | the trap PC | MPIE ← MIE, MIE ← 0 | 11 | 0 |
| MRET | unchanged | MIE ← MPIE, MPIE ← 1 | unchanged | unchanged |

A link binds the record's trap PC to the row's PC, and the Trap count equals the sum of the two
trap selector lanes at the cycle point.

### Port extensions and proof structure

The families need ports at fixed public words, per-port protection under which a public-word
writer is a system writer, the lower bound, a link for tiled records, and a check that the
writing ports of each class name distinct words. Every current port writer is guest-addressed, so
the current families keep their bytes. Each class gets its own header record type with a capacity and
a public live count ([Formats and epochs](../08-formats.md)), so an empty family costs nothing.
Proofs gain link outputs, port entries and one BitwiseCheck sum-check when Rmw is occupied. The
formats change, so the design ships in a new format version.

### Compressed instructions

Key derivation chooses stride 2 if the configuration has Zca and some instruction is compressed or
starts at a PC that is 2 mod 4, and stride 4 otherwise. The key binds the stride.

On the stride-2 grid write \\(h = p_0/2 + k\\), so row \\(k\\) has PC \\(2h\\). A 32-bit row falls
through to \\(P = 2(h + 2)\\), a geometric word the verifier already evaluates. A compressed row falls
through to \\(2(h + 1) = 2(h + 2) \oplus M(k)\\), with \\(M(k) = 2^{t+2} - 2\\) for
\\(t = \mathrm{tz}(h + 2)\\), where \\(\mathrm{tz}\\) counts trailing zeros. Over \\(2^b\\)
consecutive rows every \\(t < b\\) occurs and at most one row has \\(t \ge b\\). With at most
\\(2^{24}\\) bytecode rows, 25 Boolean static lanes \\(C_j\\) suffice, and

\\[
\mathrm{FT}(a) = P(a) + \sum_j \mathrm{lift}(M_j) C_j(a).
\\]

In characteristic 2 an XOR with a mask is the addition of its lift, and both sides are
multilinear, so the identity holds at every point. The verifier folds the lifts into the static
lane weights, and the bytecode sum-check keeps degree 2 with no new draw or claim.

PAD's PC stays odd and every text PC even, so PAD still has no honest predecessor. A stride-2
program's digest adds a length byte to each row, because a compressed instruction and its 32-bit
form would otherwise hash alike with different fall-throughs.

## Soundness

Read checking makes every old word and trap read authentic, protection and the lower bound keep
the page apart from guest words, and scalar equations force every outcome, so the proved
execution is unique. Atomic projection then gives one-cycle atomicity. The layout check already
rejects a RAM range whose start \\(L\\) is not a multiple of 8. Two requirements have no proof or
check yet: the lower bound on every class with a guest access, SC failure included, and the zero
high bits of immediate sources.

Each new error term is of order \\((m + \log T)/2^{128}\\), far below \\(2^{-120}\\) for
\\(\log T \le 26\\). Tiles and public words add none, and Zca adds no challenge or degree. The
paper's proofs of the link, ports and atomic projection must be extended to these mechanisms and
to the halfword grid.

## Costs

None of these costs is measured. An executed atomic, CSR or trap instruction adds one record of
256 or 320 bits, one or two port accesses and, for a chained class, 64 rows of BitwiseCheck.

A program with \\(n\\) instructions, a fraction \\(f\\) of them compressed, has \\((2 - f)n\\)
halfword slots. Three upstream-built guests have \\(f\\) near 0.45, at which a C build needs one
more bytecode bit than a non-C build for about 63% of program sizes. That bit doubles the static
table and may add a one-hot read-address column over the trace, the only cost proportional to
\\(T\\).

## Divergences from upstream

Each divergence removes a witness and never accepts a wrong state.

| Case | Upstream | This design |
|---|---|---|
| AMO below guest RAM | executes | no witness |
| Guest store to a page word | plain memory | no witness |
| Misaligned AMO, LR or SC | rejected by the expansion | no witness |
| mepc write without Zca | clears bit 0 | clears bits 1 and 0 (IALIGN 32) |

## Open questions

- Whether the empty families are cheap enough for every key.
- Per-class header record types, or one type per family with a list of counts.
- The 25 mask lanes, or one lane at degree 3 if the bytecode batch is already degree 3.
- Whether the Ethereum block and verifier guests should move to C builds.
