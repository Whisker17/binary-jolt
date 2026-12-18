# Transcript

Binary Jolt makes its interactive protocol non-interactive with the Fiat–Shamir transform. The
prover and the verifier run the same duplex sponge over Keccak-f[1600]: each absorbs every prover
message in protocol order and squeezes every verifier challenge from the sponge state. This chapter
describes the sponge, how challenges are read from it, how a session binds the statement, how the
protocol keeps its sessions and hashes apart, and the proof of work that guards selected
challenges. [Formats and epochs](08-formats.md) gives the bytes that carry the messages.

## The duplex sponge

The transcript is an overwrite duplex over Keccak-f[1600] with a rate of 128 bytes and a capacity
of 72 bytes, the construction that Chiesa and Orrù analyze. An absorb overwrites successive rate
bytes, a squeeze reads them, and the sponge permutes only when the next byte needs a fresh block. It
matches spongefish's `DuplexSponge<KeccakF1600, 200, 128>` byte for byte, but not spongefish's
stock Keccak suite, whose rate is 136 bytes.

Two properties follow from this design. The state after a run of absorbs depends only on the
concatenation of the absorbed bytes, so how a value splits into messages does not matter. Also,
only the permutation writes the capacity, so an adversary who controls every absorbed byte still
never touches it.

The proof carries no separate byte string of prover messages for the sponge to parse. The verifier
reads each message from the proof stream at the point where it absorbs it, and the proof is exactly
the sequence of absorbed messages, with nonces and Merkle paths in between.

## Positional messages

The transcript is positional: no message carries a label, a length prefix or a count. The admitted
descriptor, the statement and the earlier challenges fix the presence, order and width of every
message, so the verifier always knows what it reads next. The knowledge-soundness proof needs
exactly this: it parses every chain of sponge queries into protocol rounds, and the parse is unique
because the verifier derives every length from the statement and the transcript before it, and
rejects a proof with nonzero padding, missing bytes or trailing bytes. Labels would add bytes and
work without adding soundness.

Every absorbed value is a whole number of 8-byte words: a field element is 16 bytes, a digest 32
bytes, a word 8 bytes, and a byte string is length-prefixed and padded to a word boundary. The proof
of work below relies on this alignment.

**Challenges.** An element of \\(\mathbb{F}\_{2^{128}}\\) is one 16-byte squeeze window, read as the
128 coefficients of the polynomial basis. The map is a bijection, so a challenge needs no rejection
sampling and is exactly uniform. A WHIR query position in a domain of \\(2^d\\) points is the low
\\(d\\) bits of a fresh 32-bit word. Only the integer arithmetic's sampled prime is drawn by
rejection, and a public cap on the draws makes the verifier reject, never accept, when the draws run
out. Its elements of the prime field \\(\mathbb{F}\_q\\) are 40-byte windows reduced modulo \\(q\\),
which are within statistical distance \\(q/2^{320}\\) of uniform.

**Sum-check rounds.** A round of degree \\(D\\) sends \\(D\\) of the \\(D + 1\\) coefficients of its
polynomial \\(g\\). It omits the linear coefficient, which the verifier recovers from the running
claim \\(s\\): in characteristic 2, \\(g(0) + g(1) = c_0 + c_0 + c_1 + \cdots + c_D\\), so

\\[
c_1 = s + \sum_{i \ge 2} c_i.
\\]

Every native batch sends rounds in this form. Some precompile sub-protocols, such as the GKR layers
of the integer arithmetic, instead factor \\(\mathrm{eq}(\rho_i, X)\\) out of the round polynomial and
send its quotient.

## Hash suites

Binary Jolt supports two 256-bit hashes, SHA3-256 and Keccak-256, the hash that Ethereum uses. Both
are sponges over the same Keccak-f[1600] with a 136-byte rate and differ only in the padding byte,
so one build serves both. A registration descriptor names its suite, and that suite hashes the
proof's Merkle trees and the digests that bind the program key and the statement.

Three kinds of digest use SHA3-256 under either suite, so that their meaning never depends on the
outer proof: registration descriptor digests, program digests, and the commitments of
sub-protocols (advice regions, RAM snapshots and the auxiliary tables of the integer arithmetic).

**Separation by rate.** The duplex and the digests share one permutation, and the protocol keeps
their inputs apart by rate. A digest pads its message to a multiple of 136 bytes, and its final
block always carries the bit `0x80` in byte 135. The duplex writes only bytes 0 to 127 and never
touches byte 135. A permutation input of the duplex therefore never parses as the final block of a
digest. A duplex with a 136-byte rate could overwrite the marker and lose this property, which is
why the transcript rate is 128 bytes and not the 136 bytes of the digests.

## Sessions

A session starts from a fresh sponge, absorbs a 32-byte session identifier, and then absorbs a
public instance. The identifier is the first 32 bytes of SHAKE128 over:

- the ASCII domain string without a length prefix,
- the format epoch (1) as a four-byte little-endian integer,
- four eight-byte little-endian words giving the hash suite (0 for SHA3-256 or 1 for Keccak-256),
  the configuration (one plus the add-on mask), the program mode (0 for public or 1 for committed)
  and the parameter set.

The identifier binds the parameters that select the protocol's rules before any message. Two
proofs under different configurations, suites, modes or parameter sets start from different
states even when their statements agree. No configuration digest enters the identifier: the
configuration is six add-on bits, and the identifier takes them directly.

Binary Jolt runs five kinds of session. Each uses a distinct Epoch 1 domain.

| Session | Domain | Instance it binds | Draws |
| --- | --- | --- | --- |
| Execution proof | `binary-jolt/transcript/v1` | The statement (below) | Every challenge of the proof |
| Static key commitment | `binary-jolt/static-key/v1` | The envelope version (1), the registration digest, the program metadata and the program digest | None because the static table's first level samples nothing |
| Snapshot commitment | `binary-jolt/snapshot/v1` | The snapshot size | Two commit samples when its first level is a Johnson level |
| Snapshot certificate | `binary-jolt/snapshot-cert/v1` | The key digest, the cut, the snapshot root, the two requests it serves and the chunk seals | The opening of both requests |
| Advice commitment | `binary-jolt/advice-commit/v1` | The advice region's metadata | Two commit samples when its first level is a Johnson level |

The proof and snapshot certificate use the execution parameters. A static key uses the registered
suite and configuration, committed mode and parameter set 1. Snapshot and advice commitments
use fixed words `(0, 1, 1, 1)` and `(0, 1, 1, 3)` respectively, independent of the execution.

Each kind of session has its own domain string, so the first phase of every session names its
kind. Before any challenge, a chunk of a continuation binds its chunk index (below), and a
certificate binds its cut index, the index of the successor chunk. A certificate absorbs both
requests and then both seals, the predecessor's first in each pair. The soundness proof of flat
continuations relies on both facts: the kind and the index give the sessions of a run distinct
prefixes, so each adversary query is a move in at most one round of one session, and with the
order of the seals a prepared certificate fixes at most one guess for the seal of any chunk.

The commitment sessions let a root be checked in isolation from any proof that uses it. A snapshot
or advice commitment is opened later inside other sessions, and its own session proves that the
root and its commit samples were fixed before any challenge of those sessions.

## Statement binding

The execution session absorbs the whole statement before the first commitment, so every challenge
depends on it. A transcript that let the prover choose part of the statement after seeing a
challenge would lose adaptive soundness. The instance holds, in order:

1. the dimensions \\(\log T\\), \\(\log K_{\mathrm{bytecode}}\\) and \\(\log K_{\mathrm{ram}}\\), the
   RAM base address and the entry PC;
2. the memory layout;
3. the public inputs and outputs, each a length-prefixed byte string within its declared capacity;
4. the panic flag;
5. the program's binding digest: the public program digest, or the key digest of a committed
   program;
6. the final PC;
7. for a chunk of a continuation, its role, index and cut, the boundary registers and PC, and the
   snapshot roots with their commit samples;
8. the registration digest, for configurations without integer arithmetic;
9. the number of present record types and their [declarations](08-formats.md#execution-header)
   in increasing ID order. Each declaration packs the ID and capacity `B` into one word as
   `id | (B << 8)`. A second word gives the public live count for every class except the two
   Keccak partitions.

Configurations with M or Xbigint bind the registration digest at the start of the commitment phase
instead, together with the digest of the family placement. An advised execution then absorbs the
digest of the statement common to all its chunks and the identity of its advice commitment.
After these the transcript absorbs the trace root and, when the trace's first WHIR level is a
Johnson level, draws two commit samples and absorbs their answers.

## Domain separation

Every layer of separation comes from the session identifier, from position, or from rate:

- **Between protocols:** the domain string of the session identifier.
- **Between formats, suites, configurations, modes and parameter sets:** the remaining fields of
  the identifier.
- **Between statements:** the instance, absorbed before any challenge.
- **Between messages of one session:** position. The proof session has no stage separators.
- **Between the transcript and the digests:** the 128-byte rate.
- **Inside a payload:** the tag `binary-jolt/continuation/v1` opens the continuation payload and
  `binary-jolt/advised-exec/v1` opens the preimage of the advised execution digest.

The verifier checks the trace parameter set against the descriptor, and a trace commitment against
the schedule of that set, before the first challenge. The schedule is a public function of the
statement, so a prover cannot pick a weaker schedule after the fact.

## Proof of work

Selected challenges are guarded by grinding. A site of \\(g\\) bits forces the prover to spend about
\\(2^g\\) permutations before the challenge it guards, which lowers the error that an adversary can
reach with one query by a factor of \\(2^g\\). The check lives in the sponge, with no separate hash
or seed:

1. The prover sends a nonce, a little-endian 64-bit word below \\(2^{g+7}\\), with
   \\(1 \le g \le 25\\). A site of zero bits sends nothing.
2. The verifier absorbs the nonce, squeezes an 8-byte check word and accepts when its low \\(g\\)
   bits are zero.
3. The guarded challenge is squeezed after the check word, from the same squeeze phase. The check
   word is never a challenge.

One successful grind guards every challenge of its squeeze phase, up to the next absorb. The prover
takes the least passing nonce, so the proof bytes do not depend on the number of threads. Because
every payload is word-aligned, the nonce overwrites one rate word, and each candidate costs one
Keccak-f call. The bound \\(2^{g+7}\\) makes a failed search less likely than \\(e^{-128}\\).

The difficulty of each site is a protocol constant that the admitted descriptor and the generated
WHIR schedules fix. One rule prices every site. A phase draws its challenges in groups, each with a
Schwartz–Zippel loss and the relations it enters. The loss of the phase is the largest summed loss
over its relations, and the phase grinds \\(\lceil \log_2 \mathrm{loss} \rceil\\) bits, which brings
its error to at most \\(2^{-128}\\). Taking the largest sum over relations, not the sum over all
groups, never prices a site higher and can save a bit when a sum crosses a power of two.
[Soundness parameters](07-soundness.md) describes the kinds of sites and the pricing rule.

## Security

Paper §10 ("Security Analysis and Formal Verification"), Theorem "Knowledge soundness", proves the
non-interactive proof knowledge sound with a straight-line extractor. It models Keccak-f[1600] as a
random permutation that the adversary can query in both directions, and the Merkle hash as an
independent random function. Since both hashes are sponges over the same permutation, the
independence is an assumption. For an adversary that makes \\(Q\\) queries to the permutation and
the tree hash, the error is

\\[
\varepsilon(Q) \le 2^{-128}\\, Q + F_V + \delta(Q),
\\]

where \\(F_V \le 2^{-130}\\) bounds the verifier's own completion of a transcript and \\(\delta\\)
collects the collision events of the sponge and the tree hash. Every phase meets the
\\(2^{-128}\\) bound after grinding. The last closing round of every proof carries a 4-bit site that
divides every term of \\(F_V\\) by 16. Under the definition of Kudinov, Wagner and Wambsgans, this
gives 127.13 bits of security, set by the collision term of the 256-bit hash. The Lean
development models the interactive protocol and leaves the Fiat–Shamir step to the paper
([Formal verification](security/formal-verification.md)).

## In the code

`binary-jolt-transcript` implements the sponge as `binary_jolt_transcript::LaneKeccak`.
`binary-jolt-verifier` builds sessions and their identifiers with
`binary_jolt_verifier::transcript::Session`, selects digests with
`binary_jolt_verifier::hash_suite::HashSuite`, and prices grinding sites in
`binary_jolt_verifier::grinding`. `binary-jolt-keccak` bounds the nonce with
`binary_jolt_keccak::nonce::GrindBits`.
