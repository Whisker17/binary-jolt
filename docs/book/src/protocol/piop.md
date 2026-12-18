# PIOP relations and constraint system

Binary Jolt's polynomial IOP proves the execution relation of [Execution](../03-execution.md) for
the table `Bits` that the prover commits. It checks each cycle with 64 constraint rows, defines
every other value of the cycle through five routers, checks registers, RAM and bytecode with read
checking, and reduces every claim on committed data to one row of `Bits`. Paper §4 ("The RV64I
PIOP") gives the construction in full. [Precompile families](../04-families.md) and
[BitZ integer arithmetic](bitz.md) add members to several batches.

## Conventions

All arithmetic is in \\(\mathbb{F} = \mathbb{F}\_{2^{128}}\\), where addition is XOR. Indices and
points are least-significant-bit first, and every sum-check binds its variables from low to high.
The trace has \\(T = 2^t\\) cycles. The verifier evaluates the extensions of \\([x = y]\\) and
\\([x < y]\\),

\\[
\mathrm{eq}(x, y) = \prod_i (1+x_i+y_i), \qquad
\mathrm{lt}(x, y) = \sum_i (1+x_i)\\, y_i \prod_{k > i} (1+x_k+y_k),
\\]

and the extension \\(\mathrm{next}\\) of \\([y = x + 1]\\), which has no wraparound, in \\(O(t)\\)
field operations each.

\\(\mathrm{lift}(v, r)\\) is the extension of a 64-bit word \\(v\\) at a bit point
\\(r \in \mathbb{F}^6\\). Each batch ends at a fresh random point: \\((\rho_1, r_1)\\) for the
constraints, \\(x\\) for slot routing, whose first six coordinates form the bit point
\\(r_{\mathrm{bit}}\\) of every word claim, \\(r_3\\) for cycle routing, \\((a_{\mathrm{ram}}, r_4)\\)
for read checking, \\(r_5\\) for value evaluation, \\(a_{\mathrm{bc}}\\) for the bytecode and
\\(r_6\\) for the reduction.

## The committed row

Row \\(j\\) of `Bits` holds what no public table determines about cycle \\(j\\):

- the 64-bit increment \\(\mathsf{Inc}\_j\\), shared by registers and RAM;
- the branch outcome \\(\mathsf{SB}\_j\\) and bit 0 of the sum that `JALR` computes;
- the two 3-bit digits of a 6-bit index \\(\mathsf{Pos}\\): the shift amount, the byte offset of an
  access, or the highest bit at which two compared keys differ;
- the bit \\(\mathsf{KeysDiffer}\\);
- the digits of the RAM index and the bytecode index.

A digit of width \\(k\\) is stored as a chunk of the \\(2^k - 1\\) indicators of its nonzero values,
and the verifier recovers the indicator of zero as \\(1 + \sum_i e_i\\). The fixed part takes 81
entries. With 20-bit RAM and bytecode indices, each split into five 4-bit digits, a row uses 231 of
its 256 entries, and precompile records fill the rest. A public rule picks the digit counts and
favors few digits, which keep the degree of the reduction low. Everything else is virtual: register
and RAM values, operands, carries and every field of the fetched row.

## Constraint rows

Each cycle is one instance of a relation of 64 rows over \\(\mathbb{F}\\), with no matrices. Every
variant uses one rail or none, and the three product words \\(\mathsf{A}, \mathsf{B}, \mathsf{C}\\)
of the cycle carry that rail:

- **Adder.** For operands \\(L, R\\) and a claimed sum \\(S\\), let \\(c = L \oplus R \oplus S\\).
  Row \\(i\\) enforces \\((L_i + c_i)(R_i + c_i) = c_i + c_{i+1}\\), so \\(c_{i+1}\\) is the
  majority of \\(L_i, R_i, c_i\\), and row 63 forces \\(c_0 = 0\\). Then \\(c\\) is the carry vector
  and \\(S = L + R \bmod 2^{64}\\). The carries are derived, never committed.
- **AND.** The rows enforce \\(\mathsf{AndOut} = \mathsf{AndLeft} \wedge \mathsf{AndRight}\\)
  bitwise.
- **Compare.** With keys \\(\ell, r\\) and \\(K = \mathsf{KeysDiffer}\\), the rows enforce
  \\(K\\,(\mathsf{KeyDiffBelow}\_i + [i = \mathsf{Pos}]) = (\ell \oplus r)\_i\\) and
  \\(K\\, r_{\mathsf{Pos}} = \mathsf{LessThan}\\). Together these give \\(K = [\ell \ne r]\\) and
  \\(\mathsf{LessThan} = [\ell < r]\\).

Three residual words compare the cycle's result with the register write, the RAM write and the
successor PC. Eleven control bits carry the remaining conditions: a valid fetched row, the outcome
of an equality branch, alignment and the shift amount. All of them must be zero. Powers of
\\(\theta = x\\) pack the five components into one equation per row:

\\[
A\\, B'+C'' = 0, \qquad
B' = \mathsf{B}+\theta^4 [i = 0]\\, \mathsf{KeyBit}, \qquad
C'' = \mathsf{C}+\theta\\, \mathsf{RdResidual}+\theta^2\\, \mathsf{RamResidual} +
\theta^3\\, \mathsf{NextPCResidual}+\theta^4 \sigma,
\\]

where \\(\sigma\\) is \\(\mathsf{LessThan}\\) on row 0 and the control bits on rows 1 to 11. Every
component is a bit and \\(1, \theta, \ldots, \theta^4\\) are independent over \\(\mathbb{F}\_2\\), so
a row holds exactly when all five components hold (paper Lemma "Per-cycle relation"). The packing
adds no soundness error. The components are bits even when a chunk is not one-hot, because the
routers define each one as an \\(\mathbb{F}\_2\\)-sum of products of committed bits, row fields and
public bits.

Batch `spartan.outer` proves all rows by one zero-check,
\\(0 = \sum_{i, j} \mathrm{eq}(\tau, (i, j))\\,(A B' + C'')[i, j]\\), over \\(6 + t\\) rounds of
degree 3. It leaves claims \\(v_A, v_B, v_C\\) on virtual columns at \\((\rho_1, r_1)\\). The rows of
a cycle read only that cycle, and bytecode read checking links consecutive cycles.

## Routers

The routed columns \\(Z\\), the bits that the rows read, are never committed. Five routers define
them: Variant, Shift, Memory, Compare and Branch. A router has source bits
\\(\mathrm{Source}\_r[s, j]\\) drawn from the cycle's words, row fields and committed bits, a selector
\\(\mathrm{Select}\_r[h, j]\\) that is a product of one-hot factors, and a public 0/1 table
\\(\mathrm{Route}\_r\\):

\\[
Z[c, j]+[c = \mathsf{ctl}\_0] = \sum_r \sum_{s, h} \mathrm{Route}\_r[c, s, h]\\,
\mathrm{Source}\_r[s, j]\\, \mathrm{Select}\_r[h, j].
\\]

The term \\([c = \mathsf{ctl}\_0]\\) makes the first control bit \\(1 + \mathsf{Valid}\\), so the rows
force every fetched row to be valid. A routed bit can be any \\(\mathbb{F}\_2\\)-linear form in the
sources, so the routers express shifts, sub-word loads and stores, and branch targets without extra
committed columns.

Two sum-checks reduce the routers. The verifier combines \\(v_A, v_B, v_C\\) into one claim with
public column weights. Batch `router.slots` then sums over the 17 bits of the source and selector
indices with degree 2 and leaves one fold per router at \\(x\\). The five routers form one member,
since a residual word is the sum of several routers' outputs and only the sum is defined. The
verifier evaluates each \\(\mathrm{Route}\_r\\) at \\(x\\) from its compact public form. Batch
`router.cycles` reduces each fold to a sum over the cycles, with degrees 3, 5, 4, 5 and 4, and leaves
claims at \\(r_3\\) on the cycle's words, on fields of the fetched row and on committed bits. The bits
of a word sit in the same six slots for every router, so every word claim lies at the one bit point
\\(r_{\mathrm{bit}}\\).

## Registers and RAM

Memory checking follows Twist as Magnetar uses it. A state is a sum of earlier increments, and a
read is the inner product of a one-hot address with the state:

\\[
\mathsf{RegVal}[k, j] = \sum_{j'} \mathrm{lt}(j', j)\\, \mathsf{RdWa}[k, j']\\,(1+\mathsf{Store}\_{j'})\\, \mathsf{Inc}\_{j'},
\qquad
\mathsf{RamVal}[k, j] = M_0[k]+\sum_{j'} \mathrm{lt}(j', j)\\, \mathsf{RamRa}[k, j']\\, \mathsf{Store}\_{j'}\\, \mathsf{Inc}\_{j'},
\\]
\\[
\mathsf{Rs1}\_j = \sum_{k < 32} \mathsf{Rs1Ra}[k, j]\\, \mathsf{RegVal}[k, j], \qquad
\mathsf{RamRead}\_j = \sum_k \mathsf{RamRa}[k, j]\\, \mathsf{RamVal}[k, j].
\\]

The old value of `rd` is a third register read, \\(\mathsf{RdPre}\\). The register write is
\\(\mathsf{RdPre} + (1 + \mathsf{Store})\\,\mathsf{Inc}\\) and the RAM write is
\\(\mathsf{Store}\cdot\mathsf{Inc}\\), so one increment serves both memories.

**Read checking.** Batch `memory.read` runs over \\(\log K_{\mathrm{ram}} + t\\) rounds of degree 3,
address rounds first, with three instances. The three register reads, batched by challenges,
occupy the last \\(5 + t\\) rounds. The RAM read occupies all of them. The output check occupies the
address rounds:

\\[
0 = \sum_k \mathrm{eq}(\tau_{\mathrm{out}}, k)\\, \mathrm{IoMask}(k)\\,
\big(\mathsf{RamFinal}+\mathsf{ValIo}\big)(k, r_{\mathrm{bit}}).
\\]

It holds exactly when the final RAM equals the public inputs and outputs on the I/O range. The I/O
gap lies outside the mask, so its final contents stay free. The RAM read and the output check end at the
same address point \\(a_{\mathrm{ram}}\\), as value evaluation needs, and the register address point
is its last five coordinates. To protect words, the verifier adds
\\(\gamma\\, \mathsf{Prot}[k]\\, \mathsf{Store}\_j\\, \mathsf{Inc}\_j\\) to the RAM read table for a random
\\(\gamma\\), so a store that changes a protected word breaks the read identity.

**Value evaluation.** Batch `memory.value` evaluates the state claims from their definitions, over
\\(t\\) rounds of degree 4. For RAM one sum proves the identity for the state before cycle \\(r_4\\)
and the identity for the final state:

\\[
\gamma_V\\, \mathsf{RamVal}(a_{\mathrm{ram}}, r_{\mathrm{bit}}, r_4) +
\gamma_F\\, \mathsf{RamFinal}(a_{\mathrm{ram}}, r_{\mathrm{bit}}) +
(\gamma_V+\gamma_F)\\, \tilde M_0
= \sum_j \big(\gamma_V\\, \mathrm{lt}(j, r_4)+\gamma_F\big)\\, \mathsf{RamRa}(a_{\mathrm{ram}}, j)\\,
\mathsf{Store}\_j\\, \mathsf{Inc}(r_{\mathrm{bit}}, j).
\\]

The verifier evaluates the initial RAM \\(\tilde M_0\\) from the inputs and, for a public program,
the image. For a committed program, batch `memory.image` reduces the image term to the static table
over \\(\log M\\) rounds of degree 2. With advice, the advice opening supplies one more term. A chunk
of a continuation takes its boundary states from its snapshots, and only a single proof or a last
chunk runs the output check.

## Bytecode

Bytecode read checking proves every claim on the fetched row, in the style of Shout. Each claim has
the form

\\[
v_u = \sum_j E_{e(u)}(j) \sum_k \mathsf{BcRa}[k, j]\\, f_u(k),
\\]

with a public function \\(f_u\\) of the row and one of five cycle weights:
\\(\mathrm{eq}(r_3, \cdot)\\) for the row fields that the routers read, \\(\mathrm{eq}(r_4, \cdot)\\)
for the register addresses of read checking, \\(\mathrm{eq}(r_5, \cdot)\\) for the claims of value
evaluation, \\(\mathrm{eq}(0, \cdot)\\) for the entry claim, and \\(\mathrm{next}(r_3, \cdot)\\) for
the successor claim. Since \\(\mathrm{next}\\) has no wraparound,

\\[
\sum_j \mathrm{next}(r_3, j)\\, \mathsf{PC}\_j = \mathsf{NextPC}(r_{\mathrm{bit}}, r_3) +
\mathrm{eq}(r_3, T - 1)\\, \mathrm{lift}(\mathsf{pc}\_{\mathrm{final}}, r_{\mathrm{bit}}),
\\]

so the routers' claim on \\(\mathsf{NextPC}\\) becomes a claim on the fetched PCs, and it binds the
final PC. The entry claim states that cycle 0 fetches the entry PC.

Batch `memory.bytecode` sums \\(\sum_k \sum_e H_e[k]\\, R_e[k]\\) over the
\\(\log K_{\mathrm{bytecode}}\\) row variables with degree 2. Here \\(H_e\\) combines the functions of
weight \\(e\\), and \\(R_e[k]\\) is the total weight of the cycles that fetch row \\(k\\). A further
term \\(\kappa\\, \mathrm{eq}(f, k)\\, \mathcal{M}[k]\\) claims \\(\mathcal{M}[f] = 1\\) at the row
\\(f\\) of the final PC. \\(\mathcal{M}\\) is the valid-row indicator, or the halt predicate for a
committed program's single proof or last chunk. The verifier computes \\(H_e(a_{\mathrm{bc}})\\) from
the 256 bytecode column values at \\(a_{\mathrm{bc}}\\). It computes these from the rows for a public
program, and the static opening proves them for a committed one.

## One-hot chunks

The relations read the chunks as selectors, so each chunk must be one-hot on every cycle. The test
rests on Hotwire's identity: for \\(e \in \mathbb{F}^{2^k}\\) with extension \\(f_e\\),

\\[
f_e(X)\\, f_e(1+X) = \prod_{h < k} X_h (1+X_h)
\\]

as polynomials exactly when \\(e\\) is the indicator of one index (paper Lemma "Hotwire's one-hot
identity"). The verifier tests all chunks at once, weighted by \\(\mathrm{eq}(r_3, \cdot)\\) over the
cycles and by random coefficients over the chunks (Lemma "Mirror test over cycles"). Each chunk's
test point is a challenge that an earlier batch already drew: its digit of \\(a_{\mathrm{bc}}\\) or
\\(a_{\mathrm{ram}}\\), or a \\(\mathsf{Pos}\\) point of \\(x\\). A one-bit chunk stores one bit
\\(b\\) and has the table \\((1 + b, b)\\), which is one-hot for every \\(b\\), so it needs no test.

## Reduction to one opening

Batch `reduce.cycles` runs four instances over the \\(t\\) cycle variables, where \\(d_a\\) and
\\(d_b\\) count the digits of the RAM and bytecode indices:

| Instance | Reduces | Degree |
| --- | --- | --- |
| Bytecode by cycle | the bytecode claim, as a product of its chunks | \\(d_b + 1\\) |
| RAM address product | the two \\(\mathsf{RamRa}\\) claims, as a product of chunks | \\(d_a + 1\\) |
| Committed claims | the claims linear in `Bits`, such as \\(\mathsf{SB}\\), \\(\mathsf{Pos}\\) and \\(\mathsf{Inc}\\) | 2 |
| Mirror test | the one-hot test of every chunk wider than one bit | 3 |

At \\(r_6\\) every remaining factor is an affine function of the row
\\(C = \mathsf{Bits}(\cdot, r_6)\\). The prover sends only \\(C\\), and the verifier computes the
final claim from it. The verifier then draws a column point whose high coordinate \\(\rho_7\\)
merges \\(C\\) into 128 claims on the packed table, one for each assignment \\(b\\) of the seven low
column coordinates:

\\[
\widetilde{\mathsf{Bits}}(b, \rho_7, r_6) = (1+\rho_7)\\, C[b]+\rho_7\\, C[b+128].
\\]

If \\(C\\) is not the row, some claim is false except with probability \\(2^{-128}\\). These are the
only claims on the trace commitment, and [Commitment](../02-commitment.md) proves them with one
opening. When precompile records need extra sheets of 256 columns, a column continuation (paper
Lemma "Column continuation") replaces the merge and reduces \\(C\\) together with the families'
claims to one opening point.

## Batching

Every batch is one sum-check whose members share its rounds. A member with fewer variables than its
batch occupies a window of the rounds and, in each round outside it, multiplies its summand by
\\(1 + X\\). The usual rule extends a short member by a constant and scales its claim by
\\(2^{n - m}\\), which fails in characteristic 2, where \\(2 = 0\\). The final claim of a batch at its
point \\(z\\) is therefore

\\[
\sum_i c_i\\, e_i \prod_{j \notin W_i} (1+z_j),
\\]

where \\(c_i\\) is the coefficient of member \\(i\\) and \\(e_i\\) its final claim at its window
\\(W_i\\). Every native batch sends ordinary rounds that omit the linear coefficient
([Transcript](../01-transcript.md)). For a public program at \\((t, b, a) = (22, 20, 20)\\), with
\\(b\\) and \\(a\\) the widths of the bytecode and RAM indices, the PIOP sends 908 field elements,
or 14,528 bytes, before the opening:

| Batch | Rounds | Degree | Values sent |
| --- | --- | --- | --- |
| `spartan.outer` | \\(6 + t\\) | 3 | \\(v_A, v_B, v_C\\) |
| `router.slots` | 17 | 2 | one fold per router |
| `router.cycles` | \\(t\\) | up to 5 | words, row fields and bit claims at \\(r_3\\) |
| `memory.read` | \\(a + t\\) | 3 | addresses and states at \\((a_{\mathrm{ram}}, r_4)\\) |
| `memory.image` | \\(\log M\\) | 2 | image term and static columns (committed programs) |
| `memory.value` | \\(t\\) | 4 | addresses, \\(\mathsf{Store}\\) and \\(\mathsf{Inc}\\) at \\(r_5\\) |
| `memory.bytecode` | \\(b\\) | 2 | bytecode claim, and static columns (committed programs) |
| `reduce.cycles` | \\(t\\) | \\(\max(3, d_a + 1, d_b + 1)\\) | the row \\(C\\) |

## Soundness

Paper §10 ("Security Analysis and Formal Verification") proves the PIOP perfectly complete and
round-by-round knowledge sound (Theorem "The PIOP" in §10.2, "The interactive protocol"). A
sum-check round of degree \\(D\\) errs with probability at most \\(D/2^{128}\\), and [Soundness
parameters](../07-soundness.md) lists every term. The Lean development formalizes this theorem, with
an ideal opening, for RV64I, RV64IM and their Zicclsm variants ([Formal
verification](../security/formal-verification.md)). The module
`BinaryJoltQed.Piop.Composition.Configured.Proofs.Statements` holds the headline theorems,
`BinaryJoltQed.Lane.Relation` the per-cycle lemma and `BinaryJoltQed.Protocol.Tables.OneHotMirror`
the mirror identity.

## In the code

`binary-jolt-arith` defines the constraint rows (`binary_jolt_arith::rows::LaneValues`) and the
router forms. `binary-jolt-verifier` checks each batch in a module under
`binary_jolt_verifier::stages` and evaluates the public tables under
`binary_jolt_verifier::public`. `binary-jolt-kernels` and `binary-jolt-prover` implement the
prover's side.
