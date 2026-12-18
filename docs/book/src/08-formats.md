# Formats and epochs

Binary Jolt exchanges four kinds of objects: a statement, which the caller supplies, and a proof, a
program key and a registration descriptor, which travel as bytes. This chapter describes the
structure of each, the order of its sections and what each section binds. The byte encodings live in
the code. Every object belongs to one *format epoch*, and a verifier build reads exactly one epoch.
This book describes Epoch 1. Public numbering starts at 1 for the format, placement rule,
descriptor schema, key envelope, advice metadata and BitZ protocol. Object kinds, family codes
and parameter set IDs have their own numbering.

## Common frame

Every standalone proof and program key starts with a short prefix: a magic value that names the
object (`BJPF` or `BJKY`), the four-byte little-endian epoch (1) and a one-byte kind. The
verifier checks the three in that order before it
reads any payload byte, and it rejects a kind that exists but that the trusted context does not
allow. The verifier derives the expected proof kind from the trusted configuration, never from the
proof:

| Proof kind | Carries |
| --- | --- |
| Registered native | an execution proof for a configuration without M or Xbigint |
| Integer | an execution proof for a configuration with M but without Xbigint |
| Bigint | an execution proof for a configuration with Xbigint |
| Staged native and arithmetic | the native and BitZ halves of an M or Xbigint proof, sent separately |
| Advised | an envelope around an execution proof, for rows with untrusted advice or chunks |

## Statement

A statement holds the device and, for a continuation chunk, the boundary block ([Continuations and
recursion](06-continuations.md)). The device is the memory layout, the public inputs, the public
outputs and the panic flag, and its advice fields must be empty: an advised proof commits to its
untrusted advice in the envelope instead. The program is not part of the statement. The verifier
takes it from its trusted preprocessing, which holds a public program or a program key.

The verifier absorbs the statement before its first challenge, together with the values the proof
header declares ([Transcript](01-transcript.md)). In order, the preamble binds the trace, bytecode
and RAM sizes, the lowest address and the entry PC; the memory layout; the inputs, outputs and panic
flag; the program digest or key digest; the final PC; the boundary block; the registration digest
of the admitted row, for a configuration without M or Xbigint; and the record declarations. A
configuration with M or Xbigint absorbs the registration digest right after the preamble instead,
together with the digest of the family placement and before the trace commitment. Everything that
the proof must not choose is therefore fixed before any challenge depends on it.

## Proof

A proof has up to four parts, in this order.

1. **Prefix.**
2. **Advised envelope**, for the advised kind only. It declares the horizon \\(N_{\max}\\), the
   execution digest, the length of the untrusted advice and the advice commitment. In a
   continuation, the first chunk proves the advice, and later chunks import its identity.
3. **Execution header.** The registration digest of the admitted row, \\(\log T\\), the RAM size,
   the record declarations and the final PC. A record declaration gives a capacity for each present
   record type and a public live count for every type except the two Keccak partitions.
   The verifier compares the registration digest with the admitted row before it uses any
   dimension.
4. **Body.** One stream of messages in the order the verifier consumes them.

The body has no section directory, no length prefixes and no list of nonces. The admitted row, the
header and the earlier messages fix the length and presence of every message, and each grinding
site's nonce sits where the verifier checks it. Before it reads the body, the verifier computes an
upper bound on the proof length from the admitted shape and rejects a longer proof. It also rejects
truncation, nonzero padding and trailing bytes. A proof therefore parses in exactly one way, which
the knowledge-soundness argument needs (paper, "Non-interactive knowledge soundness").

The body follows the stage order of [Layout and stage order](05-layout.md):

1. the trace commitment;
2. the family front sections: BitZ arithmetic and Keccak;
3. the outer Spartan sum-check, the [straddle value checks](04-families.md#virtual-straddle-operands)
   and routing through slots and cycles. Before slot routing the prover sends three field elements
   for an occupied load family and four for an occupied store family, in that order.
4. read checking. The slot rounds already supplied the joint virtual RAM target. For ports,
   the prover sends one read-access evaluation per reading family and, under memory protection,
   one write evaluation per writing family.
5. the genesis image and advice reductions, when the proof starts at genesis and needs them;
6. the snapshot columns of a continuation chunk;
7. value evaluation and the bytecode sum-check, with the family records they host;
8. the cycle reduction;
9. the openings: the main WHIR opening, then any BitZ auxiliary and advice openings.

The continuation seal comes from the transcript and takes no proof bytes.

### Execution header

The verifier checks the trace exponent against the admitted row before deriving dimensions.
One byte counts the present record types. Their declarations follow in strictly increasing order
of global ID. Each starts with a one-byte ID and a four-byte little-endian capacity. Except for
Keccak partitions, each also includes a four-byte little-endian live count. A present type must
belong to the configuration and have positive capacity \\(B\\). A public count \\(c\\) must
satisfy \\(0 \le c \le B\\). Even when \\(c = 0\\), the type reserves \\(B\\) records.
An omitted type has zero capacity and zero live records.

| Global IDs | Record types in order | Descriptor slot | Classes within slot |
| --- | --- | --- | --- |
| 0, 29–30 | Xgf128 instructions | 6 | 0–2 |
| 1, 2 | Keccak short and sponge | 4 | 0 (shared) |
| 3, 31–32 | Zbc instructions | 7 | 0–2 |
| 4, 33–57 | Straddling loads by kind and offset | 5 | 0–25 |
| 5, 58–67 | Straddling stores by kind and offset | 5 | 26–36 |
| 6–18 | M instructions | 3 | 0–12 |
| 19–28 | Xbigint flavours | 3 | 13–22 |

The 68 record types therefore use up to 67 descriptor domains. [Precompile families](04-families.md)
defines the classes. A staged native proof sends only the non-integer declarations. The verifier
compares them, the trace and RAM exponents and the final PC with the checked context, which also
supplies the integer declarations. The arithmetic half has no record block. The
[transcript](01-transcript.md#statement-binding) binds the complete list in either case.

## Program key

A program key lets the verifier check a committed program without holding its bytecode. Its
sections, in order:

1. the registration digest of the row it was derived under;
2. the program digest;
3. the program metadata: the configuration's profile word, PC base, bytecode size and extent,
   lowest address, image start and size, and entry PC;
4. the family list of the configuration;
5. the static key: the commitment to the static table whose two faces hold the bytecode and the
   program image ([Commitment](02-commitment.md));
6. an optional continuation extension, which records the PAD row.

Every key is registered. The reader replays the static-key session and checks the static commitment
before it computes the *key digest*. It hashes the format and envelope versions, registration
digest and key body under the row's hash suite. A committed statement binds the key digest.
Since it covers the registration digest, a caller that pins one key digest also fixes every
descriptor field.

Each family entry sets a maximum exponent \\(n_{\max}\\). Each class capacity must fit within
\\(2^{n_{\max}}\\). For Xgf128, Zbc, straddling loads and straddling stores the verifier also
checks this bound on the sum of capacities within each family. It checks the two Keccak
partitions separately against a shared limit, independently of the GKR minimum batch size.

## Registration descriptor

A registration descriptor fixes everything that admission decides about a program. Its fields, in
order:

- schema version and format epoch;
- hash suite (SHA3-256 or Keccak-256);
- commitment backend and WHIR parameter set;
- configuration, as a profile word, and program mode (public or committed);
- size masks for the trace, RAM, bytecode, image, static rows and committed rows;
- record domains: for each record type, the allowed capacities and whether it may be absent;
- the native placement policy and resource caps;
- statement caps: chunk count, advice size, public I/O and snapshot size;
- the continuation scope, which says whether the row admits chunks and advice.

The registration digest is SHA3-256 of the canonical encoding, under either hash suite. The
descriptor carries no name, catalogue tag or route byte. One function of the decoded fields selects
the route, which says whether the row proves single executions or continuation chunks and how it
treats advice, and every consumer reads its result. The function is partial: admission rejects a
descriptor whose fields select no route.

Admission is the only way to admit a descriptor. The release admission policy requires WHIR trace
parameter set 5 and accepts a descriptor only when every declaration the descriptor allows lies
inside the soundness certificate that the planner generates. An advised multi-chunk row must also
lie in a certified continuation profile. [Soundness parameters](07-soundness.md) gives the checks
and the reasons for a subset test.

## Versions and the epoch rule

**One format per build.** A verifier build reads exactly the format that its format epoch names.
Any change to the bytes of a proof, a program key, a descriptor or a transcript increments the epoch
and replaces the reader, and no build keeps a reader for an earlier epoch. Within one epoch, a code
change must keep every proof and key byte.

The epoch enters every identity layer: the object prefix, the descriptor, the key digest, the
transcript session identity and the recursion context. An object from another epoch therefore fails
at its first check. The manifest of generated artifacts, such as verifier tables, fixtures and guest
programs, also records the epoch, and regeneration rejects a mismatch.

The alternatives were readers for older formats behind version gates, and a descriptor with a
version number per component. A build cannot hold two versions of one component, so a per-component
version would add no information. The format epoch and the configuration mask together name every
rule that a proof follows, and each object has one wire form for every configuration. The cost is
that a format change invalidates every proof and program key of the previous format, and their
holders must regenerate them. In return the verifier has one decoding path per object, and a review
of a release covers one format.

A few finer version numbers name parts of a format: the placement rule, which fixes how declared
capacities map to table slots; the descriptor schema; the key envelope, which enters the key digest
and the static-key session; the advice region metadata; and the BitZ version of an M or Xbigint row.

## In the code

All formats are in `binary-jolt-verifier`. The `format` module holds the prefix, the object kinds
and `FORMAT_EPOCH`; the `statement` module holds `Statement`; the `key` module holds `ProgramKey`;
the `proof` module reads the execution header and body; and the `admission` module holds `Admission`
and `DescriptorPolicy`.
