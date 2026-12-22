# Layout and stage order

Binary Jolt commits one table of bits per proof, `Bits`, and proves the execution, the memory
checks and every precompile family against that one commitment. The verifier computes where every
record lives from the statement alone, before it reads the proof body, and then runs a fixed
sequence of batched sum-checks that ends in a single opening of `Bits`. The layout and the order
are part of the proof format: the prover and the verifier derive both from the statement, and the
transcript depends on both.

## Committed layout

`Bits` is split into **sheets** of 256 columns, and each sheet has one 256-bit row per cycle. The
cell at column `y` of sheet `p` and cycle `j` has index \\(y + 2^8 (j + T p)\\). Points are
least-significant bit first: the eight low coordinates of a point select the column, the next
\\(\log T\\) select the cycle and the top coordinates select the sheet.

The trace uses \\(P_T\\) sheets, one or two. The committed table has \\(P_C \ge P_T\\) sheets, both
powers of two. The sheets beyond the trace are **growth sheets** and hold only records, and
\\(P_C = P_T\\) when every record fits in the spare columns of the trace sheets.

A trace row begins with 81 fixed columns: the 64 bits of `Inc`, `ShouldBranch`, `JalrLowBit`, the
two 3-bit chunks of `Pos` and `KeysDiffer` ([Execution](03-execution.md)). The RAM read address and
then the bytecode read address follow as one-hot chunks, and the rest of the sheet is spare.

A chunk of width `k` stores \\(2^k - 1\\) indicators \\(e(1), \dots, e(2^k - 1)\\), one per nonzero
digit. Digit zero has no column, and its indicator is affine in the stored ones:

\\[ e(0) = 1 + \sum_{v=1}^{2^k - 1} e(v). \\]

The commitment does not force a chunk to be one-hot. The reduction batch proves it for every chunk
of two or more bits with Hotwire's one-hot identity, as the paper's lemma "Mirror test over cycles"
states. A one-bit chunk needs no test, because its digit pair \\((1 + b, b)\\) is one-hot for either
value of `b`. An address of `b` bits split into `d` chunks uses balanced widths of
\\(\lfloor b/d \rfloor\\) or \\(\lceil b/d \rceil\\) bits. Chunk width is a cost choice: the mirror
test is sound at any width, and the layout trades indicator columns against the degree of the chunk
products.

## Records and capacities

Each precompile family stores its records in `Bits`, outside the columns the trace uses ([Precompile
families](04-families.md)). The prover declares a **capacity** `B` for every record type in the
proof header, and the verifier derives the placement from the capacities, never from the live
counts. Because every reserved record costs one cycle, the capacities must sum to at most `T`.

Capacities, not counts, fix the layout for three reasons:

- A proof cannot steer where its records live, because the verifier knows every rectangle before it
  reads the proof body.
- A continuation chunk with new live counts under the same capacities keeps the same layout and
  schedule. The honest prover rounds each count up to a capacity with at most three set bits, less
  than 25% above the count. One capacity profile then covers many runs.
- The recursion node program runs the same placement instead of storing a layout per statement.

The alternatives cost more. On a corpus of continuation runs, rounding each class to a power of two
added about half again to the integer records. Indexing records by cycle removes the pointer but
costs `T` rows of the record's width. A shared pool with a committed class selector makes every
record as wide as the widest class. Capacities are public, which is acceptable because Binary Jolt
is not zero knowledge.

**Span rule.** A capacity splits at its set bits into aligned power-of-two spans, largest first: a
table of 13 records occupies spans of 8, 4 and 1. Nothing is padded to a power of two. The table's
sum-check still runs over \\(2^{\lceil \log_2 B \rceil}\\) records. The records beyond `B` form a
virtual suffix with no committed cells: each column takes a public dead value there, and the
verifier adds their contribution itself. When several classes share one table, as the thirteen RV64M
classes do, each class's records split the same way into dyadic tiles. Every tile is aligned both in
its class and in the shared table, which keeps carries from unaligned offsets out of every
multilinear evaluation.

## Placement

Every piece of the layout has a power-of-two size and starts at a multiple of its size. A record
rectangle is therefore a subcube of `Bits`, and its multilinear extension is the extension of
`Bits` with some coordinates fixed to the bits of its offset.

A deterministic buddy allocator places the rectangles largest first. It starts from the spare
columns of the trace sheets, split into aligned power-of-two strips `T` rows tall. Each rectangle
takes a free rectangle that holds it, chosen by a fixed public rule, and the remainder returns to
the free list as aligned pieces. When no free rectangle holds the next piece, the table doubles its
sheets, and the new sheets form one free rectangle.

Since every remainder is at least as large as the piece just placed, the allocator has no external
fragmentation. The paper's proposition "Exact offline buddy packing" turns placement into one area
inequality. With the trace in columns \\([0, \mathsf{used})\\) of the base sheet and rectangles of
areas \\(2^{s_1} \ge \dots \ge 2^{s_r}\\), largest-first allocation fits all of them in \\(2^g\\)
sheets if and only if

\\[ \sum_{i=1}^{r} 2^{s_i} \le (256 \cdot 2^g - \mathsf{used}) \cdot 2^t. \\]

The committed sheet count therefore follows from the total area alone.

## Layout selection

The verifier selects the layout deterministically from the trace exponent, the admitted native
layout and the declared capacities. The prover sends no layout data, because the selector reads only
the statement. It first places the records of Zbc, Xgf128, Xkeccak and Zicclsm. Among the candidate
address chunk counts and record pointer chunk counts, it keeps the layout with the fewest committed
sheets and breaks ties by the address chunk counts, the indicator columns and the pointer chunk
count, in a fixed order. It then places the M and Xbigint records after those rectangles, choosing
the native chunk widths and the integer pointer jointly at the least committed sheet count.

## Isolation

Each owner's relations read only its own region: the trace relations read the fixed and chunk
columns, and a family's weights vanish outside its rectangles. The final reduction and the opening
read whole columns, but there every cell is a true evaluation of the one committed table and enters
no relation of another owner.

Soundness does not depend on the rectangles being disjoint. Every claim is a claim about the one
committed table, and the opening proves all of them. Disjointness is a completeness property: an
honest prover could not satisfy two owners that shared a bit. In the trace's column reduction a
spare column has weight zero. Record contents therefore change no trace claim.

## Stage order

The verifier checks a proof in one fixed order and skips the steps that do not apply:

1. Admit the header, and bind the statement, the placement and any advice.
2. Absorb the commitment to `Bits` ([Commitment](02-commitment.md)).
3. With M or Xbigint, run the integer front: fix the prime, run the sum-checks over
   \\(\mathbb F_q\\), absorb the auxiliary commitment and run the product circuit
   ([BitZ integer arithmetic](protocol/bitz.md)).
4. With Xkeccak, check the Keccak GKR.
5. Run the eight core batches below.
6. Close the table: fold the trace sheets, or run `open.columns` when growth sheets exist.
7. Check the main opening of `Bits`, then the auxiliary opening and any advice opening, and seal a
   continuation chunk ([Continuations](06-continuations.md)).

| Batch | Rounds | Proves | Hosts | Ends at |
| --- | --- | --- | --- | --- |
| `spartan.outer` | \\(6 + \log T\\) | The per-cycle constraints | BitZ comparisons and decoding, auxiliary reduction, Xgf128 and Zbc products | \\(\rho_1, r_1\\) |
| `router.slots` | 17 | Routes the constraint claims to five routers | Word-bit rounds of the gathers | `x`, with \\(r_{\mathrm{bit}}\\) its first six coordinates |
| `router.cycles` | \\(\log T\\) | The router folds match the trace | Port and straddle links, gathers, coverage | \\(r_3\\) |
| `memory.read` | \\(\log K + \log T\\) | Register and RAM read checking, RAM output | Port reads, Xgf128 pair reads | \\(a_{\mathrm{ram}}, r_4\\) |
| `memory.image` | \\(\log\\) of the image size | The initial RAM is the committed program image | | Image point |
| `memory.value` | \\(\log T\\) | Register and RAM value evaluation | Port writes, Xgf128 high increment | \\(r_5\\) |
| `memory.bytecode` | \\(\log K_{\mathrm{bc}}\\) | The fetched row and PC of every cycle | Record sides of every family | \\(a_{\mathrm{bc}}\\) |
| `reduce.cycles` | \\(\log T\\) | One-hot chunks, and all column claims reduce to one row | One family reduction member | \\(r_6\\) |

`memory.image` runs only for a committed program in a chunk without an input snapshot. Read
checking has degree 3, or 4 when Xgf128 adds the reflected pair reads, and value evaluation has
degree 4.

## Batching and hosting

A batch is one sum-check over its largest member. A member with fewer rounds is right-aligned: it
sits idle in the first rounds, each of which contributes the factor \\(1 + r_j\\). The verifier draws
one coefficient per member.

No family runs a batch of its own. A family's members join core batches, and each batch widens its
rounds and degree to cover them. Every family therefore shares the points \\(r_{\mathrm{bit}}\\),
\\(r_3\\), \\(a_{\mathrm{ram}}\\), \\(r_4\\), \\(r_5\\) and \\(r_6\\), and a new family adds members, not
stages.

Some challenge groups sit behind proof-of-work grinding. Each such site with a positive difficulty
carries one little-endian `u64` nonce, which the verifier reads just before the draw.
[Soundness parameters](07-soundness.md) gives the grinding of every site.

## Virtual operands and memory ports

To gather virtual operands, the prover fixes all claims before the six word-bit rounds of
`router.slots`. The verifier draws one independent coefficient \\(\lambda_c\\) per claim.
For source \\(S\\), record \\(g\\) and bit \\(b\\), it combines the weights as

\\[
\omega_S(g,b) = \sum_c \lambda_c\\,\omega_{c,S}(g,b).
\\]

All sources of one claim use the same coefficient. Two claims on one source still use
independent coefficients. The cycle pointers map these weights to the trace. The verifier checks
both the trace evaluations and the [pushed weights](04-families.md#record-check-for-virtual-operands).
A mixed claim splits into a gathered trace contribution and committed linear terms for
`reduce.cycles`. The verifier checks their sum against the claim. The
[family relations](04-families.md) determine which terms use a live mask.

The verifier draws an independent zero-check test point for each of Xgf128 and Zbc.
The product sum-checks end in the last round of the outer batch. Each endpoint therefore
uses the last \\(m\\) outer challenges for its table, and the two endpoints share a suffix.
When both families execute, the prover adds the weights that their pointers assign to
each shared trace source before evaluating the cycle sum.
Each table proves its own pushed weights and coverage count in the bytecode batch.

The word-bit rounds reduce the RAM contributions of Keccak, Xbigint and straddling
accesses to one target. A virtual read claim \\(c\\) assigns a public weight to each
port lane and claims the weighted sum \\(z_c\\) of the pre-call words. Read checking
combines these claims with the native read at the common bit point \\(b\\). Its read
terms satisfy

\\[
\mathrm{RamRead}(b,r_3) + \sum_c \gamma_c z_c =
\sum_{k,j} \left(\mathrm{eq}(r_3,j)\\,\mathrm{RamRa}[k,j] +
\sum_P \mathrm{RA}\_P[k,j]\right) M_j(k,b).
\\]

Here \\(M_j(k)\\) is word \\(k\\) before cycle \\(j\\). Each \\(\mathrm{RA}\_P[k,j]\\) sums the
weights of all lanes of family \\(P\\) that read that word in that cycle, using the same
coefficients \\(\gamma_c\\) as the target. The record check reconstructs
\\(\mathrm{RA}\_P(a_{\mathrm{ram}},r_4)\\) from the cycle pointers and shifted base
addresses. A load needs this check even when it discards its result.

For each family with writing ports, the verifier combines the write claims in one identity.
Let \\(W\\) be the increment, \\(H\\) the address indicator, \\(\Phi_r\\) the cycle indicator,
and \\(u\\) the public weights of an accumulating write claim \\(c_\Delta\\). At the common
address and bit points the verifier checks

\\[
\mathrm{WA}(r_5)+\mu\\,\mathrm{WA}(r_4)+\mu' c_\Delta =
\sum_{g,\pi,\ell} W\big[(\Phi_{r_5}+\mu\Phi_{r_4})H+\mu' u\big].
\\]

The sum ranges over records, ports and offsets. The verifier draws fresh coefficients for the
applicable terms. It omits the \\(r_4\\) term without memory protection and the \\(c_\Delta\\)
term without accumulation. Under protection the read check also weights each protected
word by equality at a fresh address point. Two equal increments at distinct protected
addresses would cancel in an unweighted sum over the binary field. Their address
weights separate them.

## Closure

`reduce.cycles` ends at \\(r_6\\), where every native claim is a function of the trace column vector

\\[ C[y] = \widetilde{\mathrm{Bits}}(r_6, y), \qquad y < 256 \cdot P_T, \\]

which the prover sends. All family claims join the batch as one member of degree 2, with weights
lifted to `Bits` through the selectors of their rectangle offsets.

- **Without growth sheets**, `C` covers every rectangle, because every rectangle lies in a trace
  sheet. The verifier evaluates the family member from `C`, folds the trace sheets and draws the
  column coordinates.
- **With growth sheets**, `C` does not cover the records in them. The verifier derives the family
  member's residual from the final claim, and `open.columns` proves it with a sum-check of \\(8 +
  \log P_C\\) rounds of degree 2 over the committed columns, which ends in 128 partial evaluations.
  The paper's lemma "Column continuation" bounds its error.

Either way the opening receives one claim on `Bits`.

## Size limits

The format admits traces of up to \\(2^{31}\\) cycles and committed tables of up to \\(2^{32}\\) rows of
256 bits, which is the paper's \\(t + w_C \le 40\\). The shipped rows admit traces of up to
\\(2^{28}\\) cycles and committed tables up to the format ceiling, because the record segments of a
full trace can double the committed sheets more than once. A static table uses one extra
coordinate to select the bytecode or image face. The largest scheduled static table has
\\(2^{29}\\) rows, which allows up to \\(2^{28}\\) bytecode rows.

The M opcodes share a budget of \\(2^{27}\\) reserved records. A remainder record takes 320
logical bits, and a full trace of them would exceed the BitZ limit of \\(2^{36}\\) bits.
When the configuration enables Xbigint, the verifier checks the joint integer plan before
accepting the header.

## Where the results are proved

The paper's section "The RV64I PIOP" proves the native batches and the mirror test, the subsection
"Unified committed layout and buddy packing" proves placement, and "Column reduction on the
committed table" proves the closure. [PIOP relations](protocol/piop.md) states the native relations.

## In the code

`binary-jolt-arith` holds the committed layout, `binary_jolt_arith::Layout`, together with the
capacity spans and the buddy allocator. `binary-jolt-verifier` selects the layout from the
statement, runs the batches in its `stages` module and places family members in core batches in
`binary_jolt_verifier::hosting`.
