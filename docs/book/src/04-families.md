# Precompile families

A precompile family adds operations to RV64I and proves them in a table of records outside the
trace. Each call still takes one cycle. The trace row of a call fetches the instruction and moves
operands and results through registers or RAM, and the family's record holds what the row cannot
prove cheaply: an advice word for a division, the middle state of a Keccak permutation, the high
word of a register pair’s XOR increment. A link ties every record to the cycle that made the call, and an inner proof
checks that the record computes its operation. Because family tables sit in the same committed
`Bits` table as the trace, every family claim ends on the single opening that the base protocol
already has.

| Add-on | Operations | How records reach the trace | Inner proof |
| --- | --- | --- | --- |
| M | The 13 RV64M multiply, divide and remainder instructions | Register operands and result of the call cycle | BitZ integer equations over a random prime field |
| Zicclsm | Loads and stores that cross an 8-byte word boundary | A two-word memory port in the access's own row | Linear forms in the two old words |
| Zbc | `CLMUL`, `CLMULH`, `CLMULR` | Register operands and result | One product identity in `F` |
| Xgf128 | Multiply, multiply-accumulate and Horner step in GF(2^128) | Six register words of a register-pair row | One product identity in `F` |
| Xkeccak | Keccak-f[1600], absorb-and-permute, 64-byte SHA3-256 and Keccak-256 | Memory ports on blocks of RAM words | A GKR over the 24 rounds |
| Xbigint | Modular multiplication and inversion for five moduli of secp256k1, P-256 and BN254 | Memory ports on 256-bit operands | BitZ integer equations |

## Why records instead of trace columns

Every cycle pays for every trace column. A Keccak record commits a 1,600-bit middle state and 25
increment words, and storing them in the trace would charge that width to every cycle of every
program. A family table charges committed cells only to the records that a proof declares. Indexing
records by cycle would cost `T` rows of the record's width. Each record instead carries a pointer to
its cycle, and the table needs only a declared capacity `B`, usually far below `T`.

Every call runs in one cycle at its own bytecode row. Each cycle is therefore one step of the
configured ISA. The constraint system then needs no expansion rows and no hidden state between rows,
and a continuation may cut the trace at any cycle.

## The family contract

**Epoch 1 implementation.** The [execution header](08-formats.md#execution-header) binds
capacities and public live counts. For M, Xgf128, Zbc and straddling loads and stores, the
verifier uses public tiles to determine the class of each live record. The gather checks
that each record points to a call or access of that class. A class with zero live records
has no tile and cannot account for a call or access.

A family declares its operations, a record layout and a capacity `B` for each record type. The
proof header carries the capacities, and the verifier places every table in `Bits` from them alone
([Layout and stage order](05-layout.md)). A table has \\(2^m\\) records \\(g\\),
\\(m = \lceil \log_2 B \rceil\\). The records \\(g \ge B\\) are dead: their values are public, and
the prover does not commit them. Each record has a usage bit \\(\mathsf{used}(g)\\), a cycle pointer
\\(\sigma(g) \in \\{0,1\\}^t\\) and a payload. A payload bit is either committed or virtual, that is,
read from the trace at cycle \\(\sigma(g)\\) without a copy.

A call row of M, Zbc, Xgf128, Xkeccak or Xbigint is an ADVICE row: the bytecode sets the call bit
`Advice` (the paper's `Call`) and stores the operation's code in `Imm`. Operation codes are
distinct across these families.

### Public tiles for virtual operands

Each shared table has capacity \\(B = \sum_f B_f\\) and live count \\(L = \sum_f c_f\\).
The verifier splits each class's live count into one power-of-two tile per set bit. It places
the tiles consecutively from rank zero, largest first, breaking ties by class ID. Each tile
starts at a multiple of its size. The public tiles determine both the operation at each rank
and the live mask \\(s(g) = [g < L]\\).

The operation selector \\(s_f(g)\\) is the indicator of the tiles for class \\(f\\). On a dedicated
Xbigint table it equals the live mask of the single operation. For Keccak, the prover commits
the operation bits. The table shows the layouts for Xgf128, Zbc and straddling accesses.

| Family | Classes | Committed fields | Virtual operands |
| --- | --- | --- | --- |
| Xgf128 | 3 | Cycle pointer, `IncHi` | `Rs1`, `Rs2`, `RdPre`, `RdOut`, `Rs1Hi`, `Rs2Hi`, `RdPreHi` |
| Zbc | 3 | Cycle pointer, complementary word `H` | `Rs1`, `Rs2`, `RdOut` |
| Straddling load | 26 | Cycle and base pointers | `RdOut`, two RAM words |
| Straddling store | 11 | Cycle and base pointers, increments \\(D_0,D_1\\) | `RdPre`, two RAM words |

Here `RdPre` is the old value of `rd` and `O = RdOut = RdPre XOR Inc` is the written word.
Xgf128 and Zbc check membership with `Advice` and `Imm`. Straddling accesses use the kind
and address instead.

### The link relation

A family pairs record expressions \\(\mathrm{Rec}\_k(g)\\) with trace expressions
\\(\mathrm{Tr}\_k(j)\\) under public applicability masks \\(a_k(g)\\). Every trace expression is a
public linear combination of `Inc` and of words that the routing batches already claim at
\\((r_{\mathrm{bit}}, r_3)\\), such as `Rs1`, `Rs2`, `RdPre`, `RamRead` and `Imm`. The link
therefore adds no trace column. The records satisfy the link relation when:

1. **Agreement.** Every used record agrees with its cycle: \\(\mathrm{Rec}\_k(g) =
   \mathrm{Tr}\_k(\sigma(g))\\) for every applicable field `k`.
2. **Coverage.** At every cycle `j`, \\(\sum_g \mathsf{used}(g)\\,[\sigma(g) = j] =
   \mathsf{Advice}(j)\\) in \\(\mathbb F_2\\), summed over all families of ADVICE rows.
3. **Operations and padding.** Each record sets at most one operation bit, and every unused record
   has \\(\sigma(g) = 0\\).

With distinct codes, each executed call of operation `f` then has an odd, hence nonzero, number of
used records of operation `f`, and all of them agree with the trace (paper §5, "The link"). Parity
is enough because the trace is already ordered by time: extra copies point to the same cycle, are
bound to the same inputs and are each checked by the inner proof. Binary Jolt therefore needs no
exactly-once chain and no bus. A fingerprint bus would cost soundness, and a GKR bus would add
sequential layers that cannot share rounds with the existing sum-checks.

### One-hot pointers

A pointer committed as `t` raw bits would leave a factor \\(\mathrm{eq}(r, \sigma(g))\\) of degree
`t`. Following Hotwire, each record instead commits its pointer as `d` balanced one-hot chunks.
The retained binary layout stores the indicator for digit zero explicitly. Affine layouts recover
it from the other indicators, as in the trace. In either layout the pointer indicator has degree `d`.

\\[ \mathsf{ra}(g, j) = \prod_{i=1}^{d} e_i(g, j_i). \\]

The record side applies Hotwire's one-hot identity (the mirror test) to every pointer chunk at the
cycle point \\(r_3\\). The pointer is evaluated there anyway, and the test adds only one linear
claim per chunk. An unused record must have \\(e_i(g, 0) = 1\\) in every chunk.

### The link reduction

For coefficients \\(\gamma_k\\) and a random record point \\(\tau\\), let
\\(P_R(g) = \sum_k \gamma_k a_k(g) \mathrm{Rec}\_k(g, r_{\mathrm{bit}})\\), and write
\\(\mathrm{Tr}\_k = \sum_X c_{k,X} X\\) over the trace words `X`. Agreement implies

\\[ z = \sum_g \mathrm{eq}(\tau, g)\\, P_R(g) = \sum_{j} \sum_X W_X(j)\\, X(j), \qquad
W_X(j) = \sum_g \mathrm{eq}(\tau, g)\\, V_X(g)\\, \mathsf{ra}(g, j), \\]

with \\(V_X(g) = \sum_k \gamma_k a_k(g) c_{k,X}\\). With the count
\\(C(j) = \sum_g \mathsf{used}(g)\\, \mathsf{ra}(g, j)\\), the verifier checks coverage once for all
families of ADVICE rows: \\(\sum_{\mathcal F} C_{\mathcal F}(r_3) = \mathsf{Advice}(r_3)\\), where a
family without records contributes zero.

The trace side is a degree-2 member of `router.cycles`, which ends at \\(r_3\\) with the prover's
values \\(W_X(r_3)\\) and \\(C(r_3)\\). The record side is one sum-check over `g` that proves these
values from the committed pointers. It also runs the mirror test and padding check. When the prover
commits flags, it must prove operation exclusivity, which requires
\\(\mathsf{Fl}\_f\\, p_f = 0\\) for the prefix sums \\(p_f = \sum_{f' < f}
\mathsf{Fl}\_{f'}\\). It joins `memory.bytecode`, the first batch after \\(r_4\\) and \\(r_5\\) are
fixed, because the port and register-pair identities need those points, and its record rounds have
degree \\(d + 2\\) for committed flags. At its endpoint the verifier needs only affine forms in
the committed record cells, which join the reduction to the single opening.

The paper's lemma "Link identities" shows that if the pointers are one-hot and the relation fails,
one of these identities is a nonzero polynomial. Each identity takes one linear combination and a
point over the family's \\(m\\) record bits, so the draw of the link challenges has error at most
\\((m + 1)/2^{128}\\). Including the cycle point gives the
[family link bound](07-soundness.md#how-the-error-terms-combine) of \\(\max(m+1,t)/2^{128}\\).

### Record check for virtual operands

M, Xgf128, Zbc, straddling loads and straddling stores each run this check on their own table.
Let \\(\Phi_r(g) = \prod_u e_u(g,r_u)\\) be the pointer indicator. The verifier
draws independent coefficients for each source and for coverage. It folds the live mask into the
public [gather weights](05-layout.md#virtual-operands-and-memory-ports) before the sum-check.

\\[
F(g) = s(g)\left(\sum_S \beta_S \omega_S(g,r_{\mathrm{bit}}) + \beta_{\mathrm{cov}}\right),
\\]

\\[
\sum_S \beta_S W_S(r_3,r_{\mathrm{bit}}) + \beta_{\mathrm{cov}} C(r_3)
= \sum_g F(g)\Phi_{r_3}(g).
\\]

Here \\(W_S\\) is the weight pushed to trace source \\(S\\) and \\(C\\) counts live pointers
at the cycle point. The bytecode sum-check batches this identity with the mirror test on every
pointer chunk and the check that \\(\sigma(g) = 0\\) on every unused rank \\(L \le g < 2^m\\).
With \\(d\\) chunks the degree is \\(\max(3,d+1)\\).

For Xgf128, once register value evaluation fixes \\(r_5\\), the record check also proves

\\[
\mathrm{IncHi}(r_{\mathrm{bit}},r_5)
= \sum_g \Phi_{r_5}(g)\\,\mathrm{IncHi}(g,r_{\mathrm{bit}})
\\]

over all ranks. This authenticates the reflected register write, separately from the
[product claim](#xgf128).

## Port calls

A memory port lets a record read or write a block of consecutive RAM words in the cycle of its call.
Xkeccak and Xbigint pass their operands through ports, and Zicclsm uses a two-word port. For
Xkeccak and Xbigint, the call row has `Store = 0` and the link binds `Inc` to zero. These calls
therefore change no register. For each port, the record commits a base word index \\(A_\pi(g)\\)
as one-hot chunks of the RAM address.

The verifier checks each input as a virtual read of the RAM state before the call.
A writing port commits the XOR increment \\(\Delta\\). A claim on its output splits into
a read of the same pre-call word and a claim on \\(\Delta\\). For example, if a sponge
operation reads and overwrites a word, both the input and output weights contribute to
the read. Only the output weight contributes to the increment. Each operation has at
most one writing port, and ports may alias.

Three tools connect a port to RAM checking:

- **Shifted block equality.** Carry matrices evaluate the indicator of word \\(A_\pi(g) + \ell\\) by
  passing the carry of the sum from chunk to chunk. The paper's lemma "Carry matrices" proves the
  identity for any indicator values, one-hot or not.
- **Byte addresses and bounds.** A carry-lookahead recurrence over the chunks gives the bits of the
  byte address \\(L + 8A_\pi(g)\\) at \\(r_{\mathrm{bit}}\\), where `L` is the lowest RAM address.
  The same carry gives an indicator of \\(A_\pi(g) + n - 1 \ge K\\), which must vanish to keep the
  block of `n` words in RAM. Since address bits 0 to 2 have zero coefficients, equating the address
  with the base register also enforces 8-byte alignment.
- **RAM integration.** Each port family adds a read-access table \\(\mathrm{RA}\_P\\) to read
  checking and a write table \\(\mathrm{WA}\_P\\) to value evaluation:

\\[ M_j[k] = M_0[k] + \sum_{j' < j} \Big( \mathrm{RamRa}[k, j']\\, \mathsf{Store}(j')\\,
\mathrm{Inc}(j') + \sum_P \mathrm{WA}\_P[k, j'] \Big). \\]

Because the history sum is strict in \\(j' < j\\), every port reads the state before its call even
when ports alias, and its writes take effect from the next cycle. Read checking keeps degree 3 and
value evaluation keeps degree 4. The paper's lemma "Atomic projection of vectorized port calls"
concludes that every port call executes atomically in its cycle: an odd number of copies of a
record write the same increment, and in characteristic 2 they sum to one.

## Zbc

Each Zbc record commits a cycle pointer and one word `H`. The public tile identifies
the instruction. The prover gathers `Rs1` and `Rs2` from the state before that cycle
and the result `O = RdPre XOR Inc` from the same row. This works even when the
destination aliases a source. Zbc reads and writes no register pairs.

Write \\(\mathrm{pack}(y)=\sum_{i=0}^{63}y_i x^i\\). The product of two packed words
has degree at most 126, so field multiplication gives the exact carry-less product.
The instruction writes a window of that product to `rd`. The word `H` supplies the
remaining coefficients.

| Instruction | Bits written | Virtual term \\(P_v\\) | Committed term \\(P_H\\) |
| --- | --- | --- | --- |
| `CLMUL` | 0–63 | \\(\mathrm{pack}(O)\\) | \\(x^{64}\mathrm{pack}(H)\\) |
| `CLMULH` | 64–127 | \\(x^{64}\mathrm{pack}(O)\\) | \\(\mathrm{pack}(H)\\) |
| `CLMULR` | 63–126 | \\(x^{63}\mathrm{pack}(O)\\) | \\(\sum_{i=0}^{62}H_i x^i\\) |

For `CLMULR` the prover clears bit 63 of `H` and the verifier ignores it.
The live mask gates both packed inputs \\(A,B\\) and both terms in the table.
The constraint sum-check includes a degree-three check at a fresh record point \\(\tau\\),

\\[
\sum_g \mathrm{eq}(\tau,g)\bigl(A(g) B(g) + P_v(g) + P_H(g)\bigr) = 0.
\\]

At the endpoint \\(\rho\\), the prover sends the four evaluations separately. The verifier
gathers \\(A(\rho), B(\rho), P_v(\rho)\\) with independent coefficients. The reduction
sum-check proves the fourth value \\(c_H = \sum_g \mathrm{eq}(\rho,g) P_H(g)\\) against
the committed words. An unused record must point to cycle zero, but its masked terms
vanish for every value of `H`.

## Xgf128

Xgf128 serves recursion, whose work outside hashing is mostly multiplications, dot products and
Horner steps in `F`. It operates on elements in even register pairs, low word first, and sets \\(d
\leftarrow a b\\), \\(d \leftarrow d + a b\\) or \\(d \leftarrow d a + b\\) for the pairs `a`, `b`
and `d` at `rs1`, `rs2` and `rd`. Operands may alias, because every read sees the state before the
cycle.

The row reads and writes the low words as usual. A one-bit bytecode lane `Pair` marks it, and under
`Pair` register read checking also evaluates the read and write indicators at the register address
with bit 0 flipped. This gives the high words of the three register pairs and raises the
degree of the cycle rounds of register read checking from 3 to 4. A second increment word
in every trace row would cost 64 committed bits per cycle. Instead each Xgf128 record
commits just its cycle pointer and the high word’s XOR increment, `IncHi`.

Let \\(d'\\) be the pair with low word `O` and high word `RdPreHi XOR IncHi`. The product
check enforces \\(A B = P\\).

| Class | Instruction | A | B | P |
| --- | --- | --- | --- | --- |
| 0 | `Fmul128` | a | b | d′ |
| 1 | `Fmacc128` | a | b | d′ + d |
| 2 | `Fhorner128` | d | a | d′ + b |

The verifier draws a record point \\(\tau\\) before the constraint sum-check. The product
check uses its last \\(m\\) rounds to check

\\[
\sum_g \mathrm{eq}(\tau,g)
\bigl(A(g)B(g)+P_v(g)+x^{64}\mathrm{pack}(\mathrm{IncHi}(g))\bigr)=0.
\\]

The tile selectors set \\(A,B,P_v\\) to zero outside the live records. The summand has
degree 3, so the check adds rounds only when \\(m>6+\log T\\).

At the product endpoint \\(\rho\\), the verifier gathers \\(A\\), \\(B\\) and the virtual
part \\(P_v\\) with the live mask. It reconstructs \\(P = P_v + c_{\mathrm{hi}}\\), where the
reduction sum-check proves

\\[
c_{\mathrm{hi}} = \sum_g \mathrm{eq}(\rho,g)\\, x^{64}\mathrm{pack}(\mathrm{IncHi}(g)).
\\]

The sum includes **all** ranks. The product identity therefore forces `IncHi` to zero on unused
ranks.

## Xkeccak

Xkeccak runs Keccak-f[1600] in one cycle per call. Magnetar needs about 8,250 cycles per
permutation, and Nullstar's default inline sequence takes 3,098.

| Instruction | Ports |
| --- | --- |
| Permutation | Read-write on the 25-word state |
| Absorb-and-permute | Read-write on the state, read on a 17-word message block |
| SHA3-256 or Keccak-256 of 64 bytes | Read on each half of the message, write on the 4-word digest |

Because the written-word check assumes one written width per table, the records form two tables. A
record commits the state \\(S_{12}\\) after round 12, the increments of its written words, its
operation bits and its pointers. The input state \\(S_0\\), the output and the message are virtual:
\\(S_0\\) is a public function of the words before the call, the operation bits and the hash
padding. On an unused record \\(S_0 = 0\\), and the GKR forces its states to the public states of
the zero input.

One GKR per proof covers both tables. It is leanVM's Keccak GKR, after Hashcaster 2:

- A reverse multiplication-friendly embedding packs 16 instances into one binary polynomial. One
  polynomial product then computes 16 ANDs of the χ step.
- The 24 rounds form two segments of 12 with inputs \\(S_0\\) and \\(S_{12}\\), which run side by
  side in 12 layers.
- The verifier draws the product point outside every proper subfield of `F`, with a few redraws. The
  honest prover then fails with probability at most \\(12 \cdot 2^{-256}\\).

The GKR ends in claims on \\(S_0\\), which become claims on RAM words and operation bits, and on the
committed \\(S_{12}\\). It runs before `spartan.outer`, and `router.slots` reduces its word claims to
\\(r_{\mathrm{bit}}\\) as it does for BitZ. Over an instance domain of size \\(2^{m_K}\\), the GKR sends
\\(1{,}022 + 24 m_K\\) elements of `F`, fewer when it shares rounds with the BitZ product circuit.
Unlike leanVM, Binary Jolt uses the single field GF(2^128), commits only \\(S_{12}\\) and draws its
own instance point after the commitment (paper §5, "The Keccak GKR").

The output is checked against RAM directly. The prover sends the evaluations of each table's output
lanes, and the verifier checks them against the words that the written port holds after the call,
weighted by the record's operation bits. An unused record computes the public permutation of the
zero state, and the verifier removes that public output, so an unused record writes nothing. Leaving
the input and output uncommitted is sound because the trace commitment fixes \\(S_{12}\\), every
RAM word and every operation bit before the verifier draws the instance point.

## Zicclsm

Zicclsm proves misaligned loads and stores in one cycle at their own bytecode row. An access inside one
8-byte word needs nothing new: the native row drops its alignment condition, and the memory router
already defines every byte offset. An access straddles when its offset \\(\alpha\\) and width `n`
give \\(\alpha + n > 8\\), and then needs one record of the load family, with a two-word read port,
or of the store family, with a two-word read-write port.

A load record commits the cycle pointer and the base word index \\(A\\). The native memory
router writes `RdPre` XOR `Inc` into the destination residual. The value check binds that
result to the bytes read from RAM. A store record also commits the two XOR increments.
The native store row forces `Inc = 0`, leaving the port increments as the whole change to RAM.

Coverage differs from ADVICE rows, because the row itself decides whether it straddles. The
Variant router writes \\(\mathrm{Str}(j) + \sum_P \mathrm{Cnt}\_P(j)\\) into a control bit that the
constraints force to zero, where \\(\mathrm{Str}(j) = 1\\) exactly on a straddling access.

The layer adds no trace column, bytecode row or register, and a proof without straddles has the
sum-checks of an RV64I proof. The alternatives charged every program: a second RAM port on every
cycle needs 64 more trace columns, expansion rows grow the bytecode, and a handler routine would
take 5 to 20 cycles per straddle. The paper's lemma "Misaligned accesses" (§7.1) proves that each
access cycle executes in one step.

### Virtual straddle operands

The class index \\(h\\) selects a pair of kind \\(k\\) and byte offset
\\(o\\). Load kinds, in order, are `LH`, `LHU`, `LW`, `LWU`, `LD` and loads to `x0` of
widths 2, 4 and 8. Store kinds are `SH`, `SW` and `SD`. Their codes \\(c_k\\) run from
1 to 8 for loads and 9 to 11 for stores. Within each kind of width \\(w\\), offsets run
from \\(9-w\\) through 7 in ascending order.

Both pointers use one-hot chunks. The port reads words \\(M_0,M_1\\) at \\(A,A+1\\) before
cycle \\(\sigma\\), with \\(A+1 < K\\). A store gathers its source \\(S\\) from `RdPre` at
that cycle. Only stores commit increments, one for each word.

Let \\(B(i) = M_{\lfloor i/64\rfloor}[i \bmod 64]\\), counting bits from the low end.
A load takes result bit \\(R_h[z] = B(8o+z)\\) for \\(z < 8w\\). Above that range `LH` and
`LW` repeat the sign bit \\(B(8o+8w-1)\\) and the others return zero. A load to `x0` returns
zero throughout. Discarding the result leaves the two-word bounds check in force, so a
load that starts in the last RAM word and crosses its end fails even with destination `x0`.
A store changes bit \\(z\\) of word \\(\ell\\) by
\\(D_h[\ell,z] = M_\ell[z] + S[v]\\) when \\(0 \le v = 64\ell+z-8o < 8w\\) and by zero
otherwise.

**Value checks.** Before slot routing, the verifier draws a record point \\(\upsilon\\) for
each occupied family and a point \\(\theta\\) of six bit coordinates for loads or seven word
and bit coordinates for stores. With \\(E(g) = \mathrm{eq}(\upsilon,g)\\), it checks the
load and store identities respectively.

\\[
\sum_g E(g)s(g) \sum_z \mathrm{eq}(\theta,z)
\big(O(\sigma(g),z)+R_h[z]\big) = 0,
\\]

\\[
\sum_g E(g) \sum_{\ell,z} \mathrm{eq}(\theta,(\ell,z))
\big(D_\ell(g)[z]+s(g)D_h[\ell,z]\big) = 0.
\\]

The prover sends the terms separately. The verifier checks that they sum to zero, gathers
the trace term and checks each old word through a virtual port read. To weight an input bit,
the verifier adds the weights of all output bits that copy it. For example, the sign bit of
`LW` contributes to result bits 31 through 63. The load needs only a RAM read target.
The reduction sum-check proves the committed term in \\(D\\) without a live mask. Unused store records must therefore
have zero increments.

**Cycle link.** For each occupied family \\(P\\) the verifier draws \\(\alpha_K,\alpha_A\\)
and a record point \\(u_P\\). Write \\(e(g) = \mathrm{eq}(u_P,g)s(g)\\),
\\(\mathrm{lift}\_b(V) = \sum_z \mathrm{eq}(b,z)V[z]\\) and
\\(W_P(j) = \sum_g e(g)[\sigma(g)=j]\\). The verifier checks

\\[
\sum_j W_P(j)\big(\alpha_K C(j) + \alpha_A \mathrm{RamAddress}(b,j)\big)
= \sum_g e(g)\big(\alpha_K c_k + \alpha_A(\mathrm{lift}\_b(8A)+\mathrm{lift}\_b(o))\big).
\\]

Here \\(C(j)\\) gives the catalogue code of the scalar access kind, or zero for other rows.
Coverage equates the sum of both families' live pointer counts at \\(r_3\\) to the straddle
selector at that point. An empty family contributes zero. If both are empty, every access
must fit within one word.

## M

M proves the thirteen RV64M instructions with BitZ ([BitZ integer arithmetic](protocol/bitz.md)).
A record commits one advice word `W`, of 64 bits or 32 for the word instructions, and a pointer.
The operands `Rs1`, `Rs2` and the result `RdPre + Inc` are virtual, and the few flags that the
equations need sit in trace columns that a call cycle does not otherwise use. All thirteen classes
share one table, one set of pointers and one gather per trace source. Thirteen tables would each
round up to a power of two and each need a link.

BitZ shapes the M link. It leaves linear claims on virtual sources, which a bridge gathers by trace
source, and a membership check ties each record to a cycle with `Advice = 1` and the class code in
`Imm`. The M count joins the shared coverage equation at \\(r_3\\).

## Xbigint

Xbigint proves modular multiplication and inversion of 256-bit operands for five moduli `p`. Each
operation has a main equation and a guard:

\\[ A B = Q p + C, \quad C + S = p - 1 \qquad \text{and} \qquad C B = Q p + 1, \quad C + S = p - 1. \\]

The guard with a committed \\(S \ge 0\\) makes the output canonical, and the inverse of a multiple
of `p` has no witness. The operands `A` and `B` are read through ports and stay virtual. A record
therefore commits only `Q`, `S`, the output increment and its pointers. Each pair of operation and
modulus has its own table, because the advice widths differ. When both are present, M and Xbigint
share one prime `q`, one pair of sum-checks over \\(\mathbb F_q\\) and one product circuit. A new
modulus or operation would add its equations and residual bound and leave the base protocol
unchanged.

## Where the results are proved

Paper §5 ("Precompile Design and Native Binary-Field Precompiles") proves the link, the ports, the
layout, Zbc, Xgf128 and Xkeccak, §6 ("Integer Arithmetic") proves M and Xbigint, and §7.1
("Misaligned memory access") proves Zicclsm. The Lean statements cover configurations up to
RV64IM_Zicclsm. For Zicclsm they cover a variant that commits the straddle words
([Formal verification](security/formal-verification.md)).

## In the code

`binary-jolt-arith` holds the family catalogue, record layouts and capacities, with
`binary_jolt_arith::FamilyKind` naming each family. The verifier's link, pointer and port checks
are in `binary_jolt_verifier::stages::link`, and its hosting module places family members in the
core batches. `binary-jolt-keccak-gkr` implements the Keccak GKR, with
`binary_jolt_keccak_gkr::verify` as the verifier entry point, and `binary-jolt-xbigint` lists the
Xbigint moduli and instruction encodings.
