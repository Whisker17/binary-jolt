# Commitment

Binary Jolt commits to the execution as a table of bits and proves claims about it with WHIR, a
hash-based polynomial commitment, over \\(H = \mathbb{F}\_{2^{128}}\\) itself, with no subfield tower
and no extension field. Every layer of the protocol uses the commitment through one interface:
commit to a table of bits, then prove 128 bit-plane evaluations at one point. This chapter explains
how the table is packed and encoded, how the bridge turns bit claims into one field claim, how the
opening works in the Johnson list-decoding regime, how the parameters were chosen, and how one
opening also covers a committed program. Paper §8 ("The Polynomial Commitment Scheme") gives the
construction and its proofs.

## The bit table and packing

The committed table has 256 columns and \\(2^t\\) rows. The scheme packs each row into two field
elements: bit \\(b\\) of symbol \\(g \in \\{0, 1\\}\\) of row \\(j\\) is column \\(128 g + b\\). The
packed table \\(p\\) is a multilinear table over \\(\mu = t + 1\\) variables, whose lowest variable
\\(g\\) is the top coordinate of the 8-bit column point. The low 7 column coordinates index the bit
inside a symbol. Packing is a bijection, so every vector of field elements is a table of bits, and
the encoder reads the rows in place, with no transposition.

The packing is the reason for the field. Committing 128 bits costs one symbol of the code, and
every challenge already has 128 bits, so the scheme needs no extension field.

## The code

The code is additive Reed–Solomon on an \\(\mathbb{F}\_2\\)-subspace. For \\(d \le 32\\), let
\\(S_d\\) be the span of \\(1, \theta, \ldots, \theta^{d-1}\\), with \\(\beta(x)\\) the point of
index \\(x\\). The subspace polynomials \\(s_0(X) = X\\) and
\\(s_{l+1}(X) = s_l(X)\\,(s_l(X) + s_l(\theta^l))\\), normalized as
\\(\hat W_l = s_l / s_l(\theta^l)\\), give the novel polynomial basis of Lin, Chung and Han,
\\(X_w = \prod_l \hat W_l^{w_l}\\), with \\(\deg X_w = w\\). The code of dimension \\(K = 2^c\\) on
\\(S_d\\) is

\\[
\mathrm{Enc}\_{c,d}(f)[x] = \sum_{w < K} f[w]\\, X_w(\beta(x)), \qquad x < 2^d,
\\]

at rate \\(2^{c-d}\\). The additive NTT encodes it in \\(O(n \log n)\\) field operations, and a
position's weight vector \\(W_x[w] = X_w(\beta(x))\\) has the product-form extension
\\(\tilde W_x(q) = \prod_{l < c} (1 + q_l + q_l\\, \hat W_l(\beta(x)))\\). The same formula at a point
outside the domain gives the weight of an out-of-domain sample.

**Levels and leaves.** Level \\(i\\) commits a function \\(f_i\\) of \\(k_i + c_i\\) variables as an
interleaved codeword: the low \\(k_i\\) variables index \\(2^{k_i}\\) lanes, and each lane's message
is encoded on \\(S_{d_i}\\). Leaf \\(x\\) of the level's Merkle tree is the row of all lanes at
position \\(x\\), so one query opens \\(2^{k_i}\\) symbols at once and the verifier folds them
through the level's \\(k_i\\) rounds itself.

## The Merkle layer

A trace commitment and a program key hash with the proof's suite, SHA3-256 or Keccak-256
([Transcript](01-transcript.md)). Advice, snapshot and auxiliary tables always hash with SHA3-256,
so that any proof can open them without knowing the outer suite. A leaf is hashed as its 64-bit
words, and an internal node hashes its two children in one permutation, with no prefix or key. A
multiproof sends the opened leaves in position order and then only the sibling digests that the
verifier cannot compute. A level that opens every position sends every leaf and no siblings, and the
verifier rebuilds the whole tree.

## The bridge

The PIOP reduces its claims to 128 bit-plane claims on the packed table at one point. In the
common case it ends with 256 column values \\(C\\) at a row point, and the verifier draws a column
point \\(\rho\\) whose top coordinate \\(\rho_7\\) merges the two halves
([PIOP relations and constraint system](protocol/piop.md) covers tables with extra sheets):

\\[
r = (\rho_7, \mathit{row}) \in H^{\mu}, \qquad
s_b = (1 + \rho_7)\\, C[b] + \rho_7\\, C[b + 128] = \sum_z \mathrm{eq}(r, z)\\, \mathrm{bit}\_b(p[z]),
\quad b < 128.
\\]

These are claims on the bit planes of \\(p\\), and bit extraction is linear over \\(\mathbb{F}\_2\\)
but not over \\(H\\). The bridge, an analog of the ring-switching reduction of Diamond and Posen,
turns them into one \\(H\\)-linear claim on \\(p\\). The verifier transposes the 128 claims as a
\\(128 \times 128\\) matrix of bits into elements \\(t_h\\) and batches them by powers of a challenge
\\(\alpha\\):

\\[
\tau(\alpha) = \sum_{h < 128} t_h\\, \alpha^h = \sum_z p[z]\\, w[z], \qquad
w[z] = \Phi_\alpha(\mathrm{eq}(r, z)), \quad \Phi_\alpha(e) = \sum_h \mathrm{bit}\_h(e)\\, \alpha^h.
\\]

If some \\(s_b\\) is false, the two sides differ by a nonzero polynomial of degree at most 127 in
\\(\alpha\\), so the bridge errs with probability at most \\(127/2^{128}\\) (paper §8, Lemma
"Bridge").

The final check needs the extension \\(\tilde w\\) at the opening point, and \\(\Phi_\alpha\\) does
not preserve products. The verifier therefore forms the product in \\(H \otimes_{\mathbb{F}\_2} H\\)
and applies the map after. The modulus \\(m(Y) = Y^{128} + Y^7 + Y^2 + Y + 1\\) splits over \\(H\\)
with roots \\(\theta_i = x^{2^i}\\), so \\(H \otimes H \cong H^{128}\\) and the product is taken
componentwise:

\\[
\tilde w(q) = \sum_{i < 128} P_i \prod_{k \ne i} (\alpha + \theta_k)\\, m'(\theta_k), \qquad
P_i = \prod_{l < \mu} \big(1 + q_l + r_l^{2^i}\big).
\\]

This is Lagrange interpolation at the \\(\theta_i\\). The product of all \\(m'(\theta_k)\\) is 1, so
the formula needs neither an inversion nor a branch on \\(\alpha\\).

## The opening

The opening proves \\(\sigma = \sum_z f_0(z)\\, \omega(z)\\) for \\(f_0 = p\\) by one sum-check of
\\(\mu\\) degree-2 rounds, grouped into levels of \\(k_i\\) fold rounds. The weight \\(\omega\\)
starts as the bridge weight and gains a term for every sample and query claim. Each level commits
the folded message and the verifier checks the fold at random positions.

**The affine fold.** At a Johnson level a round sends the coefficients \\(u_0, u_2\\) of the round
polynomial, the linear one being implied, and two extra values \\(e_0, e_1\\). After the round's
grinding site the verifier draws two challenges \\(a, b\\) and updates

\\[
\sigma \leftarrow u_0 + (\sigma + u_2)\\, a + u_2\\, a^2 + b\\, \big((1 + a)\\, e_0 + a\\, e_1\big).
\\]

The next message is \\(m' = (1 + a)\\, m_e + a\\, m_o + b\\, N(m_o)\\), where \\(N\\) multiplies by
\\(X\\) and projects back onto the first \\(K\\) basis polynomials. On codewords this is the affine
combiner of Chiesa, Weissenberg, Yogev and Zheng with no premixing term, as in leanVM. Its mutual
correlated agreement holds up to the Johnson bound, where the committed word may lie close to
several codewords, and the analysis works in this list-decoding regime at every Johnson level
(paper §8, Lemmas "Mutual correlated agreement", "Projection" and "Johnson fold round").

**Overflow and samples.** Multiplying by \\(X\\) raises the degree, so after \\(k\\) rounds the folded
polynomial has \\(k\\) coefficients past the message. The prover sends them after the next root, and
the verifier uses them to correct query claims. After each root whose level is a Johnson level, the
verifier draws two out-of-domain points and the prover answers them. Two distinct candidate
messages of \\(\mu_g\\) variables agree at both points with probability at most
\\(((2^{\mu_g} - 1)/2^{128})^2\\), so the samples separate the list without grinding (Lemma
"Samples").

**Queries.** After a level's folds and the next root, the verifier draws positions in the level's
domain, authenticates the leaves against the level's root, and folds each leaf through the level's
rounds at \\(v' = (1 + a)\\, v_e + (a + b\\, \beta(x))\\, v_o\\). With the overflow correction, each result is a
linear claim on the next message with weight \\(W_x\\).

**Batching.** At the start of each later level the verifier draws \\(\lambda_i\\) (and
\\(\gamma_i\\) for the samples) and adds the query and sample claims to the running claim:

\\[
\sigma \leftarrow \sigma + \sum_{j} \lambda_i^j\\, c_{x_j} + \gamma_i\\, y_{i,1} + \gamma_i^2\\, y_{i,2}.
\\]

**Final check.** The last level sends its message in the clear. The verifier checks the last
queries against it directly, runs scalar closing rounds over its remaining variables, and finally
checks \\(\sigma = \tilde f_R(\xi_{\mathrm{tail}})\\, \Omega(\xi)\\). Here \\(\xi\\) collects the fold
and closing challenges, and \\(\Omega\\) is the accumulated weight: the bridge weight, the sample
weights and the query weights of every level, each evaluated on the variables still free when it
entered. The opened leaves are never absorbed, since the root fixed them before the positions were
drawn.

## Level kinds

A schedule gives each level one of three kinds:

| Kind | Fold | Positions | Samples | Used for |
| --- | --- | --- | --- | --- |
| Johnson | affine, with overflow | sampled | 2 per new message | every level of a large table |
| Exact | scalar | every position | none | level 0 of a small table |
| Static level 0 | scalar | every position, or sampled | none | level 0 of a committed program's static table |

An exact level opens every position, so it needs no proximity argument and no samples. Small
tables use it, since opening every leaf of a small level costs little. A static level 0 is a
codeword that trusted preprocessing produced, so its list has one member, and it folds
with the scalar fold.

## Parameters

A parameter set fixes the rate \\(2^{-r_0}\\) of level 0 and the shrink \\(s\\): each later level's
domain is \\(2^s\\) times smaller. A level that folds \\(k_i\\) variables shrinks its message by
\\(2^{k_i}\\), so the inverse rate grows by \\(2^{k_i - s}\\) per level, and later levels need fewer
queries. The six trace sets have rates 1/2 to 1/16 with shrink 1, and rates 1/2 and 1/4 with
shrink 2. Release proofs use rate 1/2 and shrink 2, which keeps the encoding of the largest table,
the trace, at twice its size. Advice
tables use rate 1/8. Four further sets, with rates 1/32 to 1/256, serve only the auxiliary table of
the integer arithmetic, and the verifier rejects them for a trace.

For each table size and parameter set, a public deterministic rule fixes the schedule: the kind and
geometry of every level, the number of positions, and the grinding bits of every site. The schedule
is therefore a public function of the statement. An offline planner generates the schedules and
certifies every phase error in exact rational arithmetic ([Planners](implementation/planners.md)).

**Grinding.** Every phase whose error exceeds \\(2^{-128}\\) has a grinding site that makes up the
difference ([Transcript](01-transcript.md)). An opening has sites before the bridge challenges,
before the challenges of each fold round and each closing round, and before each level's positions
and batching challenges. The sample phases are never ground: the planner requires their error to
be at most \\(2^{-128}\\) without help. Every site has at most 20 bits. A closing round has a 1-bit
site, since its error is \\(2/2^{128}\\), and the last closing round of a proof has a 4-bit terminal
site, which divides the verifier's completion error by 16.

## Committed programs

In committed mode the verifier does not see the program. Its key holds the root of a static table
whose two faces, distinguished by the high row variable, are the encoded bytecode rows and the
program image. Preprocessing commits it once, at rate 1/8, with a static level 0. The PIOP leaves
claims on both faces next to the trace claim, and the main opening proves all of them.

**Joint bridge.** One grinding site precedes all bridge challenges. The verifier draws
\\(\alpha_T\\) for the trace, \\(\alpha_B\\) for the bytecode face and, when the image face is
present, \\(\alpha_I\\) and a batching challenge \\(\lambda_S\\). The static table starts from

\\[
\sigma_S = \tau_B(\alpha_B) + \lambda_S\\, \tau_I(\alpha_I).
\\]

**Two forms.** The opening then takes one of two forms, which a public function of the geometry
selects before any opening challenge:

- **Two recursions.** The verifier opens the trace and then the static table, each with its own
  levels and final check.
- **Slice join.** Each table runs only up to an entrance level. The prover then commits one joined
  table whose selector coordinate chooses between the two remaining messages, and one shared WHIR
  recursion opens it. The verifier draws one set of positions for both entrances, authenticates each
  table's leaves against its old root and lifts the query claims onto the joined table. A join saves
  the later levels of one table.

The planner picks the form with fewer proof bytes, then fewer total grinding bits, for each trace
set and pair of sizes (paper §8, "Multi-table and two-request openings", Proposition "Extraction
from a slice join").

## Other tables

The same procedure opens every committed table.

- **RAM snapshots.** A continuation cut commits the RAM state at the cut once. A two-request
  opening certificate proves the outgoing request of one chunk and the incoming request of the next
  against the same root, batching the two bridges with one challenge
  ([Continuations and recursion](06-continuations.md)).
- **Advice.** The untrusted advice region is committed at rate 1/8 in its own session and opened
  after the main opening ([Execution](03-execution.md)).
- **Auxiliary tables.** The integer arithmetic may commit an auxiliary table at a rate that its plan
  chooses and open it after the main opening ([BitZ integer arithmetic](protocol/bitz.md)).

## Soundness

Paper §8 proves the opening round-by-round sound (Theorem "Round-by-round soundness of the opening")
and gives an extractor (Proposition "Extraction from an opening"). The extractor never computes a
list: given a tuple of the next round, it treats every position where that tuple disagrees with the
folded word as an erasure and decodes, as in the extractors of Arnon, Boneh and Fenzi. Lemma "Column
continuation" covers tables with more than one sheet. Every phase of every generated schedule has
error at most \\(2^{-128}\\) once its grinding is counted. [Soundness parameters](07-soundness.md)
shows how the phase errors combine, and [Soundness proofs](security/proofs.md) gives the arguments.

## In the code

`binary-jolt-pcs` implements the prover: encoding, the additive NTT, Merkle trees and the opening.
`binary-jolt-verifier` holds the verifier in `binary_jolt_verifier::whir::WhirBits`, the bridge in
`binary_jolt_verifier::whir::bridge`, and the parameter sets and schedules in
`binary_jolt_verifier::whir::params`. `binary-jolt-planner` generates and certifies the schedules.
