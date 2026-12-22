# Continuations and recursion

A single Binary Jolt proof covers one execution of \\(T = 2^{\log T}\\) cycles, and the prover's
memory grows with \\(T\\). The production rows admit \\(\log T \le 26\\), while executions such as
an Ethereum block run for longer. Continuations split one execution into \\(N\\) consecutive
*chunks* of \\(T\\) rows. The prover proves each chunk on its own, and the verifier links
neighbouring chunks through public boundary state and a committed snapshot of RAM at each cut.

The flat verifier checks \\(N\\) chunk proofs and \\(N - 1\\) snapshot certificates, and it is
certified at the level of a single proof. Recursive aggregation
compresses them into one proof by proving the verifier inside Binary Jolt. It is experimental and
certifies no level.

A chunk proof differs from a single proof only at its two boundaries. No constraint, degree, trace
column or precompile relation changes. The paper's section "Continuations and Recursion" gives the
construction.

## Chunks and cuts

Each chunk has a role. A `Single` chunk is the whole execution, and its proof is the ordinary proof.
Otherwise the execution has one `First` chunk, which starts at genesis, any number of `Middle`
chunks, and one `Last` chunk, which ends at the halt and runs the output check. All chunks share the
program key, configuration, program mode, \\(\log T\\), trace parameter set and device (memory
layout, public inputs and outputs, panic flag). Each chunk chooses its own RAM size \\(2^{a_c}\\)
and record capacities. The prover rounds each opcode's capacity before checking that the M
opcodes together reserve at most \\(2^{27}\\) records per chunk.

**The cut rule.** A cut falls after a complete instruction and before a text row. Every instruction,
including a precompile call, executes in one cycle, and every family record belongs to the cycle
that issued it. No record therefore crosses a cut, and neighbouring chunks share only the PC, the
register file and RAM. A cut after a straddling store includes both port updates in the RAM
snapshot. A cut after an Xgf128 call includes the native write and the reflected write of
`IncHi` in the outgoing registers ([Encoded states](03-execution.md#encoded-states)).

**Padding.** Chunk \\(c\\) has \\(t_c\\) real rows, \\(1 \le t_c \le T\\). Its exit PC
\\(\mathsf{pc}\_{\mathrm{out}}\\) is the successor of row \\(t_c - 1\\) and must equal the next
chunk's entry PC \\(\mathsf{pc}\_{\mathrm{in}}\\). A nonterminal chunk with \\(t_c < T\\) fills its
remaining rows with the PAD row: a no-op with the Exit flag set, its own successor, at an odd PC
that no text row has. Key derivation rejects a program in which another row has PAD as a static
successor, so no real row can reach it. Enabling continuations appends PAD to the bytecode and so
changes the key digest. A configuration without the Exit lane (none of Xgf128, Xkeccak and Xbigint)
has no PAD row and can cut only full chunks. The terminal chunk pads by repeating the halt row, as a
single proof does.

## Capacity profiles and placement

The prover can choose cuts under a fixed capacity vector \\(P\\). A caller can supply this
vector to `continuations_cpu` with `--run-profile PATH`. The JSON reader requires `trace_bits`
to match `--log-t` and `capacities` to contain exactly 68 unsigned 32-bit values in
[record ID order](08-formats.md#execution-header), with zero for each absent type.

Without a caller-supplied vector, a profiled run requires a production block row and an exact
match on descriptor digest and trace exponent. The prover supplies four profiles, for each
combination of SHA3-256 or Keccak-256 and \\(\log T\\) of 25 or 26. A missing profile gives
`NoRunProfile`. The prover cannot substitute a verifier certificate or switch to unprofiled cuts.

Fixed-window captures with 29 counters per cut measure family totals but lack individual class
peaks. For these captures the generator keeps each total at its original ID and reserves one
record for each of the other 39 IDs. A second occurrence of one of those classes can force an
earlier cut.

The prover checks candidate cuts against \\(P\\). Once it fixes the cut, role and RAM exponent,
it can try the usual [rounded capacities](05-layout.md#records-and-capacities) once. It uses
them only if every entry fits \\(P\\) and the chunk passes admission. Otherwise, or if it skips
the trial, it declares all of \\(P\\). The declaration never changes the cut.

The header binds the chosen capacities and the public live counts, including those for each
Xgf128 and Zbc instruction and each straddling kind and offset. An omitted class has zero
capacity and zero live records in that chunk. Adjacent chunks can declare different capacities.
The verifier checks each declaration independently against the registered row.

## The boundary block

Every chunk statement other than `Single` carries a *boundary block* with everything that crosses a
cut except the snapshot contents: the role and index \\(c\\); \\(\mathsf{pc}\_{\mathrm{in}}\\);
\\(t_c\\) and \\(\mathsf{pc}\_{\mathrm{out}}\\) when the chunk has an outgoing boundary; the register
files \\(R_{\mathrm{in}}\\) and \\(R_{\mathrm{out}}\\) that the role has; and the identity of each
snapshot, which is its size exponent \\(n\\), its Merkle root and, for a large snapshot, its two
commit samples.

**Endpoints are bound before any challenge.** The verifier absorbs the block in the statement
preamble. Suppose that the prover could choose \\(R_{\mathrm{out}}\\) after the verifier draws the
point at which it evaluates \\(\tilde R_{\mathrm{out}}\\). The evaluation is
\\(\mathbb F_2\\)-linear in the bits of \\(R_{\mathrm{out}}\\), and any 129 bits map into
\\(\mathbb F_{2^{128}}\\), which has dimension 128 over \\(\mathbb F_2\\), so some nonzero set of
bits could flip without changing the evaluation. The same argument applies to
\\(\mathsf{pc}\_{\mathrm{out}}\\), \\(t_c\\) and the snapshot identities.

## Snapshots

At the cut before chunk \\(c\\), the prover commits to RAM as a table \\(S_c\\) of \\(2^{n_c}\\)
64-bit words, through the bit-table interface of [Commitment](02-commitment.md): 256 columns, four
words per row, \\(s = n_c - 2\\) row variables. Level 0 is exact for \\(s \le 11\\), with no
samples, and a Johnson level with two out-of-domain samples from \\(s = 12\\) on. The outgoing
snapshot has the smallest admitted size that holds every nonzero word, so snapshots need not grow
along an execution.

**One commitment for both neighbours.** The snapshot domain is `binary-jolt/snapshot/v1`, its
only instance is \\(n\\), and its Merkle tree hashes with SHA3-256 under either outer hash suite.
Every chunk that commits the same table therefore derives the same root, sample points and samples,
whatever its suite, parameter set, configuration or mode.

**Zero extension.** A chunk with \\(2^a\\) words of RAM accepts a snapshot only when
\\(5 \le n \le a\\), so at cut \\(c\\) the snapshot must fit both neighbours:
\\(5 \le n_c \le \min(a_{c-1}, a_c)\\). The chunk reads it through its zero extension. In
characteristic 2, \\(\mathrm{eq}(x_i, 0) = 1 + x_i\\), so

\\[
\tilde S^{(a)}(x, r) = \Big(\prod_{i = n}^{a - 1} (1 + x_i)\Big)\\, \tilde S(x_0, \dots, x_{n-1}, r).
\\]

**Requests.** A chunk proves nothing about its snapshots itself. For each one it exports a
*request*: the verifier absorbs the 256 column values \\(C_0, \dots, C_{255}\\) at a row point taken
from the RAM address point \\(x\\), draws column coordinates, and computes

\\[
\tilde S(x_0, \dots, x_{n-1}, r) = \sum_{k < 4} \sum_{i < 64}
\mathrm{eq}\big((x_0, x_1), k\big)\\, \mathrm{eq}(r, i)\\, C_{64 k + i}.
\\]

A chunk exports an incoming request unless it is `First` and an outgoing request unless it is
`Last`. A request is authenticated only when the certificate at its cut passes.

## Boundary relations

Inside a chunk proof the boundary state enters only value evaluation and the bytecode successor
claim. Fix the address point \\(a\\), bit point \\(r\\) and cycle point \\(r_4\\) of read-checking.

**Registers.** The verifier evaluates a public register file directly:

\\[
\tilde R(a_{\mathrm{reg}}, r) = \sum_{k < 32} \mathrm{eq}(a_{\mathrm{reg}}, k)\\, \mathrm{lift}(R_k, r),
\\]

with \\(\tilde R_{\mathrm{in}} = 0\\) when there is no input. The value relation starts from
\\(\tilde R_{\mathrm{in}}\\), and a `First` or `Middle` chunk also proves that
\\(\tilde R_{\mathrm{out}} + \tilde R_{\mathrm{in}}\\) is the sum of the register increments.

**RAM.** Write \\(D_j\\) for the change to RAM at \\((a, r)\\) in cycle \\(j\\), including the word
deltas of port records. Value evaluation checks

\\[
\tilde M(a, r, r_4) + \mathrm{Init} = \sum_j \mathrm{lt}(j, r_4)\\, D_j, \qquad
\mathrm{Fin} + \mathrm{Init} = \sum_j D_j ,
\\]

and the role selects the boundary terms:

| Role | \\(\mathrm{Init}\\) | \\(\mathrm{Fin}\\) |
| --- | --- | --- |
| `Single` | genesis image, public inputs and advice | output check |
| `First` | genesis image, public inputs and advice | outgoing snapshot, zero-extended |
| `Middle` | incoming snapshot, zero-extended | outgoing snapshot, zero-extended |
| `Last` | incoming snapshot, zero-extended | output check |

**Successor at a short cut.** The successor claim binds the successor of row \\(T - 1\\) to
\\(\mathsf{pc}\_{\mathrm{final}}\\). In a short nonterminal chunk, row \\(t_c\\) fetches PAD,
\\(\mathsf{pc}\_{\mathrm{final}}\\) is PAD's PC, and the successor of row \\(t_c - 1\\) is
\\(\mathsf{pc}\_{\mathrm{out}}\\). When \\(t_c < T\\) the verifier adds

\\[
\mathrm{eq}(r_3, t_c - 1)\\,\big(\mathrm{lift}(\mathsf{pc}\_{\mathrm{out}}, r) + \mathrm{lift}(\mathsf{pc}\_{\mathrm{final}}, r)\big)
\\]

to the public side, where \\(r_3\\) is the cycle point of the bytecode sum-check. In characteristic
2 this replaces \\(\mathrm{NextPC}\_{t_c - 1} = \mathsf{pc}\_{t_c}\\) with
\\(\mathrm{NextPC}\_{t_c - 1} = \mathsf{pc}\_{\mathrm{out}}\\) and leaves every other row unchanged,
at a cost of \\(\log T\\) multiplications.

A chunk with an outgoing snapshot omits the output check, and one with an incoming snapshot omits
the genesis image, public inputs and advice.

## Certificates and seals

At each cut, one *certificate* proves both requests with a two-request WHIR opening (paper,
"Multi-table and two-request openings"). It carries only the opening, and the verifier recomputes
everything else from the two verified chunks. Before its first challenge, the certificate transcript
absorbs a key digest that binds the program and the registration row, the cut index, the snapshot
identity, both requests and then both seals, the predecessor's first in each pair. The opening
proves

\\[
\sigma = \tau_{\mathrm{out}}(\alpha_{\mathrm{out}}) + \lambda\\, \tau_{\mathrm{in}}(\alpha_{\mathrm{in}}),
\\]

where \\(\tau\\) folds a request's 128 partial claims at its bridge challenge \\(\alpha\\). The
verifier replays the commit session from \\(n\\) and the root instead of reading sample points.

**The seal.** After a chunk's last verifier step, including every grinding site, the verifier
squeezes two field elements from the chunk transcript: the 32-byte *seal*. Nothing is sent. Without
seals, a prover could prepare one certificate and reuse it across several completions of a chunk
transcript, and the error would grow with the number of sessions. With seals, reusing a prepared
certificate means guessing a 256-bit value.

## Flat verification

The flat verifier takes the genesis statement, the horizon \\(N_{\max}\\), the chunk proofs and the
certificates, and runs these steps in order:

1. **Shape.** \\(1 \le N \le N_{\max} \le 2^{20}\\), all chunks have one proof kind, and the
   admitted row allows the horizon.
2. **Census.** Before it verifies any body, the verifier reads every header. Each chunk must have
   the role and index of its position, pass admission, and share \\(\log T\\), device, parameter set
   and advice binding with chunk 0, which must enter at the program's entry PC. At every cut the
   PCs, register files and snapshot identities must match.
3. **Byte bound.** The verifier rejects a package longer than the sum of its parts' length bounds.
4. **Proofs.** It verifies the chunks in order and, after each chunk past the first, the certificate
   at the preceding cut.
5. **Halt.** The last final PC must equal the caller's halt PC, when one is supplied.

Untrusted advice is committed once: the `First` chunk opens it, and later chunks import its
identity, which the census compares. The join adds no execution nonce, so a chunk proof is valid in
any execution with the same boundary.

## Certified profiles

A *continuation profile* is the verifier's evidence that every chunk and certificate meets the
security target. The certified profiles cover the advised continuation row of every configuration
with Zicclsm, including the production block rows, under both Merkle hashes (SHA3-256 and
Keccak-256): committed mode, trace parameter set 5, \\(\log T\\) from 1 to 28, RAM and snapshot
exponents up to 31, and at most \\(2^{20}\\) chunks. The planner certifies each profile offline by composing the sealed bound over every role,
certificate and snapshot size, and keeps it only if the level reaches that of a single committed
proof.

The release admission policy requires a certified profile for every chunk. The capped continuation
opt-in keeps every other check but replaces profile membership by a caller-chosen chunk cap, so it
supplies no soundness level. It serves experiments and recursive chunk children.

## Recursive aggregation

Recursion compresses the chunk proofs and certificates into one proof whose size and verification
time do not depend on \\(N\\), by proof-carrying data over a tree (paper, "Recursive aggregation").
Every node proves one execution of a single *node program*.

**Receipts.** All nodes share an *execution context* \\(\Gamma\\), which names the program key, the
node program's key \\(k_{\mathrm{node}}\\), the device, the halt, \\(N\\), \\(N_{\max}\\), the
registration row and the shared chunk parameters. A *receipt*
\\((\Gamma, [i, j], \beta_{\mathrm L}, \beta_{\mathrm R})\\) claims that chunks \\(i\\) to \\(j\\)
pass the flat verifier's checks inside the interval. The left port \\(\beta_{\mathrm L}\\) is
genesis if \\(i = 0\\), and otherwise holds the PC, registers and snapshot identity at cut \\(i\\)
with the outgoing request and seal of chunk \\(i - 1\\). The right port is the halt if
\\(j = N - 1\\), and otherwise the exit of chunk \\(j\\) with its request and seal.

**The node program.** A leaf verifies consecutive chunks and their certificates. A join verifies its
children under \\(k_{\mathrm{node}}\\) with public input \\(\Gamma\\), requires adjacent intervals
and equal ports at each seam, and keeps the outer ports. It does not recheck the certificate between
its children: the right child checked it against the request and seal in its left port, and equal
ports make these the left chunk's. A program cannot contain its own key, so the node program reads
\\(k_{\mathrm{node}}\\) from \\(\Gamma\\). The root verifier rebuilds \\(\Gamma\\) from trusted keys
and public data and requires the root receipt to cover \\([0, N - 1]\\) from genesis to the halt.

The prover chooses the tree, such as a balanced tree or a left fold. A leaf verifies 1 to 12 chunks
and a join has 2 to 4 children. These fan-in caps come from estimates of the cost of verifying a
chunk and a node, and keep every node within the \\(2^{26}\\)-row trace bound. With at least two children per join, a tree has
at most \\(2N - 1\\) nodes.

**The verifier as a guest.** The cost of recursion is the node program's cycle count (paper, "The
verifier as a guest program"). The transcript and Merkle paths run on the Keccak-f precompile, and
sum-check rounds and opening folds run on the \\(\mathbb F_{2^{128}}\\) register-pair instructions
([Precompile families](04-families.md)). The node program derives each chunk's layout and BitZ
schedules from public parameters, so one node key verifies every admitted statement without
worst-case padding. In place of Miller–Rabin tests on the BitZ prime, it checks a Pocklington–Lehmer
certificate from advice. It still draws every candidate and base from the transcript, so it accepts
only if the native verifier accepts, with the same prime. Node proofs are ordinary Binary Jolt
proofs within the \\(2^{26}\\)-row trace bound.

**Status.** The root verifier runs only under an explicit experimental recursion policy. The default
node program refuses chunk children under the release policy, because flat certification does not
cover recursion, and the experimental one admits them under the capped opt-in.

## Soundness status

Flat verification is certified. The paper's theorem "Knowledge soundness of flat continuations"
proves flat continuations knowledge sound without recursion. It charges each adversary query once
and, because of the seals, adds the largest completion error of one session rather than their sum.
For every certified profile this gives the 127.133 bits of a single committed proof ([Soundness
parameters](07-soundness.md)).

Recursion certifies no level. The paper's theorem "Recursive aggregation" combines the exact lemma
"Receipts compose" with the assumption "Instantiated knowledge soundness", a form of the Fiat–Shamir
heuristic, and assumes that the node program implements the node algorithm, which only tests check.
[Soundness proofs](security/proofs.md) states both theorems, and [Recursion and signature
aggregation](future/recursion.md) lists the remaining work.

## In the code

The `continuation` module of `binary-jolt-prover` cuts executions and proves chunks and
certificates. In `binary-jolt-verifier`, the `continuation` and `snapshot` modules hold the boundary
block, seals, requests and certificates, and `join::compose` is the flat verifier.
`binary-jolt-recursion` holds the tree prover and the root verifier `verify_root`, and
`binary-jolt-keccak` builds the node program.
