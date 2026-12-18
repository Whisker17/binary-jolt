# Zero knowledge

Binary Jolt proofs are not zero knowledge (ZK). Every sum-check message, every claimed evaluation,
every opened Merkle leaf and several header fields are functions of the execution. This chapter
proposes a ZK mode whose proofs reveal only the public statement and the proof's shape, at an
estimated 1.5% to 4% more proof bytes than a non-ZK proof of the same row. None of it is
implemented.

The design combines the ZK sum-check and ZK WHIR of Chiesa, Fenzi and Weissenberg
([ePrint 2026/391](https://eprint.iacr.org/2026/391), called ZOOK below), the trace-based ZK bit
packing of Frigo and shelat ([ePrint 2026/2770](https://eprint.iacr.org/2026/2770)), and the pads
of [MORPS](https://github.com/idealgroup/MORPS). It adds integer pads and a committed quotient
for BitZ's prime-field arithmetic.

## What a ZK proof reveals

A ZK proof reveals the program (or its digest), the inputs and outputs, the descriptor row, the
configuration, \\(\log T\\), the RAM size, every record capacity, the proof length and, for
recursion, the chunk count and tree shape. It hides the trace, the
contents and length of untrusted advice, and every live count, including the number of Keccak
calls.

Capacities stay public, so the guarantee is relative to them. The default capacity rule reveals a
count of at least eight to within 25%. A prover that needs more hiding declares a fixed capacity
profile. Program privacy is out of scope.

## Design decisions

1. **Every check runs in the clear or becomes a linear constraint.** Masked sum-checks, covers and
   pads make every sent value uniform given the verifier's checks. Each check then runs in the
   clear on masked values or becomes a linear constraint on committed cells with a public target.
   No check multiplies two hidden values, so the design needs no proof of products.
2. **One ZK opening proves every deferred constraint,** together with the native opening claims.
   ZOOK's ZK WHIR is ZK at every level.
3. **The bridge uses the field trace.** Frigo and shelat's packing replaces the bit transpose and
   needs only linear constraints.
4. **BitZ commits its masks as integers.** The prime \\(q\\) is drawn after the witness
   commitment, so prime-field masks are committed as integers 128 bits longer than \\(q\\), and a
   committed quotient replaces the disclosed partial sums.
5. **Capacities are public and live counts are hidden.** Every public weight, plan and placement
   derives from capacities.
6. **Only a recursion root is ZK.** A flat multi-chunk proof reveals its chunk boundaries, so ZK
   rows refuse it.
7. **ZK rows are separate admission rows** with their own certified schedules, so non-ZK proofs
   and keys keep every byte.

## Proposed design

Write \\(\mathbb F = \mathrm{GF}(2^{128})\\). The prover commits all mask material (mask
coefficients, cover cells and pads) in a mask region before the first challenge. The region uses
cells of the main commitment that no native claim reads, or a separate small commitment.

### Three tools

**Masked sum-checks.** For a sum-check over \\(k\\) variables whose summand \\(G\\) has degree at
most \\(d\\) in each variable, the prover commits \\((k + 1)d\\) mask coefficients
\\(\sigma_{i,e}\\) and forms ZOOK's mask polynomial

\\[
\hat s_e(X) = \sum_{i=0}^{k} \sigma_{i,e} X_{i+1} \cdots X_k, \qquad
U(X) = \hat s_0(X) + \sum_{e=1}^{d-1} \hat s_e(X) \left(X_1^e + \cdots + X_k^e\right).
\\]

The prover sends \\(\tilde\mu = \sum_x U(x)\\) over the Boolean cube, the verifier draws
\\(\varepsilon\\), and the two run the ordinary sum-check on \\(U + \varepsilon G\\), whose round
messages are uniform given the verifier's checks (ZOOK, Lemma 6.2). At the final point, \\(U\\) is
a public linear function of the mask coefficients, so the final check becomes a linear constraint.
Libra's separable mask \\(\sum_i g_i(X_i)\\) fails in characteristic 2: summing it over the cube
multiplies each term by a power of two, which is zero.

**Covers.** A sent evaluation \\(P(\gamma)\\) is replaced by

\\[
P'(\gamma) = P(\gamma) + \xi \left(\gamma_j^2 + \gamma_j\right),
\\]

where \\(\xi\\) is a committed uniform cell and \\(j\\) is one of \\(P\\)'s variables. The factor
\\(X_j^2 + X_j\\) vanishes on \\(\\{0, 1\\}\\), so every sum over the cube is unchanged, and
\\(P'(\gamma)\\) is uniform. A terminal check that multiplies evaluations runs in the clear on
covered values, with the factors covered on distinct variables, so each covered round rises by one
degree. The hidden offset becomes a linear constraint on the commitment, or, for a virtual
\\(P\\), on the mask of the sum-check that consumes \\(P(\gamma)\\).

**Pads.** A message that the verifier uses only in affine checks is sent as \\(m + \pi\\), with a
committed uniform pad \\(\pi\\). Each affine check becomes a linear constraint on the pads.

| Component | ZK route |
|---|---|
| Front-end sum-checks and Twist/Shout | Masked rounds; covered terminal and hand-off evaluations |
| Keccak GKR | Masked rounds; padded RMFE coefficients; covered layer terminals; a seeded randomness source for the prover |
| Bridge from bit columns to packed elements | Covered column values, then trace-based ZK packing |
| Opening and Merkle leaves | ZOOK's ZK WHIR at every level; unsalted hiding leaves |
| BitZ over \\(\mathbb F_q\\) | Integer pads committed before \\(q\\); masked and covered sum-checks and exponent GKR; a committed quotient |
| Live counts | Committed activity bits; plans and placements derived from capacities |
| Continuations | Flat multi-chunk proofs refused; recursion root only |

### The bridge

The committed table packs bit columns into field elements, and the prover sends each column's
value at a common point. The verifier transposes the bits of these values and batches the result
([Commitment](../02-commitment.md)). If the column values carry covers, the transpose turns them
into an offset that no linear constraint can remove.

Frigo and shelat's packing avoids the transpose. Let \\(X_i\\) be the packed elements,
\\(d_j(X)\\) the bits of \\(X\\) in a basis with dual basis \\(\alpha\\), and \\(\mathrm{Tr}\\) the
trace from \\(\mathbb F\\) to \\(\mathbb F_2\\), so that \\(d_j(X) = \mathrm{Tr}(\alpha_j X)\\). A
batched claim \\(Y = \sum_{i,j} R_{i,j} d_j(X_i)\\) holds if and only if each of the 128 elements

\\[
Z_k = \sum_i Q_{i,k} X_i + \rho \cdot d_k(Y), \qquad Q_{i,k} = \sum_j d_k(R_{i,j}) \alpha_j, \qquad \mathrm{Tr}(\rho) = 1,
\\]

has trace zero. The verifier checks each trace and batches the \\(Z_k\\) into one linear claim on
the \\(X_i\\), with soundness error \\(2^{-128}\\).

For zero knowledge the prover sends \\(U_k = Z_k + t_k^2 + t_k\\) instead. Every
\\(t^2 + t\\) has trace zero, so a committed pad cannot shift a trace check, and the \\(U_k\\) are
uniform on trace-zero elements. The verifier batches with squared challenges
\\(\gamma_k = \delta_k^2\\), so \\(\sum_k \gamma_k t_k^2 = (\sum_k \delta_k t_k)^2\\), and one
committed pair \\((r, r^2)\\) with one sent element \\(r + \sum_k \delta_k t_k\\) turns the squares
into linear constraints. The pads are 129 cells, and the prover sends 128 elements, about 2 KB.
The protocol needs no quadratic constraint and no structure on the batching weights.

Kochergin's note
([ePrint 2026/2754](https://eprint.iacr.org/2026/2754)) keeps the transpose but needs 127
quadratic constraints. MORPS's orbit-form ring switch would save the 2 KB of trace messages, but
the bridge would have to be restructured around orbit weights.

### The opening

ZK mode makes the Johnson-regime WHIR zero knowledge with ZOOK's construction:

- **ZK encoding.** Each committed row encodes its message \\(\hat f\\) of length \\(M\\) with a
  random seed \\(r\\) of \\(t + 1\\) coordinates as \\(\hat f(x) + x^M r(x)\\), where \\(t\\) is
  the number of symbols queried at that level.
- **Code switching.** Each later level commits a new oracle that encodes the folded message, the
  folded old seed and an out-of-domain pad, with a linear consistency check.
- **Private zero-evaders.** Out-of-domain answers come from an encoding with its own pad.
- **Base case.** The last level adds a mask oracle \\(g\\), and the prover sends \\(g + \gamma f\\)
  in place of the final message.
- **Hiding leaves without salts.** The extra seed coordinate leaves every unopened column with full
  entropy (ZOOK, Appendix B), so plain leaf hashing hides.

The encoding changes the message length at every level, and with it the Johnson-regime errors,
so ZK rows need their own certified schedules.

### BitZ over a sampled prime

BitZ proves integer arithmetic over a prime field \\(\mathbb F_q\\) whose modulus is drawn after
the witness commitment ([BitZ integer arithmetic](../protocol/bitz.md)). Its sum-checks reduce to
one tensor query on the record bits, which a recursive reduction proves with integer partial sums
\\(T_j = \sum_i \mathrm{lift}(a_i) x_{i,j}\\). An exponent GKR over \\(\mathbb F\\) proves each
partial sum modulo \\(2^{128} - 1\\), and a parity equation proves it modulo 2. The terminal level
discloses its partial sums. The ZK route changes four things.

1. **Masks committed as integers.** Prime-field masks cannot be field elements when the witness
   is committed, because \\(q\\) does not exist yet. The prover commits each as a uniform integer
   of \\(b + 128\\) bits, where \\(q < 2^b\\), whose residue is within \\(2^{-128}\\) of uniform.
2. **Masked and covered prime-field sum-checks.** The zero-check is masked and its terminals are
   covered, so two rounds rise from degree 3 to 4. The inner sum-check gets its own mask.
3. **A committed quotient at the terminal.** The recursion runs until the terminal level has one
   column, with partial sum \\(T < Rq\\) over \\(R\\) rows and public target \\(\hat u\\). The
   prover commits the bits of \\(k = (T - \mathrm{lift}(\hat u))/q\\), and the terminal forest and
   parity equation become

   \\[
   \prod_i \left(1 + (g^{\mathrm{lift}(a_i)} + 1) y_i\right) \prod_b \left(1 + (g^{-2^b q} + 1) k_b\right) = g^{\mathrm{lift}(\hat u)}, \qquad
   \sum_i \mathrm{lift}(a_i) y_i + k_0 \equiv \mathrm{lift}(\hat u) \pmod 2,
   \\]

   where \\(g\\) generates the multiplicative group of \\(\mathbb F\\). Since \\(q\\) is odd, the
   two give \\(T - kq \equiv \mathrm{lift}(\hat u)\\) modulo \\(2(2^{128} - 1)\\). The existing
   bound \\(Rq < 2^{128}\\) makes this an exact equality, so \\(T \equiv \hat u \pmod q\\) and no
   partial sum is disclosed.
4. **A masked and covered exponent GKR.** Every layer is masked, and its child evaluations, the
   level roots and the leaf values are covered.

### Live counts, continuations and recursion

ZK headers send capacities only. Each integer slot gets a committed activity bit \\(z_i\\), and a
prefix weight over live records becomes the linear claim \\(\sum_i \mathrm{eq}(r, i) z_i\\). Hidden activity brings one more obligation: parity
coverage lets two equal duplicate calls cancel, so each integer class needs a duplicate argument.
The activity bits add about 0.4% to 0.8% of the integer cells (computed, not measured).

A flat multi-chunk proof reveals its cut positions, boundary states and memory snapshots, and
hiding them would need a private hand-off between chunks. Recursion avoids this: the child proofs
are witness of the recursion root, and only the root needs to be ZK
([Recursion and signature aggregation](recursion.md)).

## Alternatives

| Approach | Proof bytes at \\(\log T = 22\\) | Proofs owed |
|---|---|---|
| The combination above | +1.6% to +3.7% | Listed under open questions |
| ZOOK alone, with the existing bridge | About the same | Incomplete: covers break the bit transpose, and prime-field masks must exist before \\(q\\) is drawn |
| MORPS alone: pads on every sent element, the verifier compiled into one degree-2 hidden system | Up to a few KB less | The compiler's faithfulness for the whole verifier |

The combination keeps the verifier's checks as they are and composes its simulator per
sum-check. MORPS gives one theorem for the whole verifier, but its compiled system must match the
verifier exactly. It remains the fallback for a future check that multiplies hidden values that
cannot be covered.

## Costs

The non-ZK baseline is the proof size of the production benchmark profile (RV64IM with Keccak, Zbc
and GF(2^128) extensions, committed program). Proof bytes are deterministic, so they need no timing
method; [Benchmarks](../guide/benchmarks.md) describes how to measure proving and verification
time. The ZK figures are estimates.

| \\(\log T\\) | Non-ZK proof bytes | ZK proof bytes (estimate) |
|--:|--:|--:|
| 20 | 309,112 | +1.6% to +3.9% |
| 22 | 335,016 | +1.6% to +3.7% |
| 24 | 363,272 | +1.5% to +3.5% |
| 25 | 375,976 | +1.5% to +3.5% |

At \\(\log T = 22\\) the estimate adds about 5 to 12 KB: 0.2 to 0.5 KB for the mask sums, 1 to
2 KB for 60 to 120 covered rounds, 2 to 4 KB for the trace-based packing, 2.0 to 5.4 KB for the
ZK opening (ZOOK's measured 0.6% to 1.6% overhead), and under 0.5 KB for BitZ. The low ends
assume that the mask region fits in spare cells. Otherwise one more committed variable adds up to
about 14 KB, the measured growth per doubling of \\(T\\).

Prover time grows by a few percent, unless an extra committed variable doubles the commitment
work. Verifier time grows by under 10%.

## Rules for current work

Work that lands before ZK mode should follow these rules, so that the mode stays an addition.

1. Every sent value is a sum-check round message, a message used only in affine checks, or an
   evaluation of a committed or virtual polynomial.
2. A check multiplies two sent values only if both are evaluations at the final point of its own
   sum-check, and never applies a bit-level map, comparison or lookup to a sent value. The
   bridge's transpose is the one existing exception.
3. Each sum-check's degree is a parameter of its round schedule.
4. Public weights, schedules, placements, plans and message counts derive from capacities,
   \\(\log T\\) and challenges, never from live counts.

## Open questions

Proofs owed before ZK rows are released:

- A chain argument for masked sum-checks across stages that pass covered evaluations.
- ZOOK's ZK WHIR in Binary Jolt's opening: the commit session, the bit-packed table, grinding and
  the unsalted hiding leaves.
- The trace-based packing for Binary Jolt's packed rows.
- Masks and covers over \\(\mathbb F_q\\) from integer pads, and the committed-quotient bound.
- The activity bits and the duplicate argument.
- Fiat–Shamir with grinding for the masked protocol with hiding commitments.
- Zero knowledge of a recursion root over private child proofs.

Design questions remain on whether the production rows have spare cells for the mask region and
whether the advice length should be hidden, as this chapter assumes, or public.
