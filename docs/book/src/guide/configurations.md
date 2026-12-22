# Configurations and proof profiles

Before it proves anything, a host chooses a *proof profile* that its verifier must share: an ISA
configuration, a program mode, and a registration row admitted under a descriptor policy. The
profile decides which guests can run, how long a run one proof covers, what the verifier holds and
which soundness analysis applies.

| Choice | Options | What it decides |
| --- | --- | --- |
| ISA configuration | RV64I plus any subset of six add-ons | Which instructions and precompile calls the guest may use |
| Program mode | Public or committed | What the verifier holds and how much work it does on the program |
| Registration row | A shipped row, or a row the deployment builds | The hash suite, the allowed sizes, and whether advice and continuations are allowed |
| Descriptor policy | `release`, `with_continuations`, or the test-only `experimental` | Which rows a verifier admits |

## ISA configuration

The configuration must contain every add-on whose instructions appear in the guest's text, even in
code that never runs, because strict decoding rejects an instruction of a disabled add-on ([Guests
and the ISA](guests.md)). The soundness certificate covers different configurations up to different
trace lengths. Check that the configuration is certified at the sizes that the workload needs
([Soundness parameters](../07-soundness.md)).

Turn on an add-on when the workload spends many cycles on what it accelerates. A precompile call
replaces a long instruction sequence with one cycle plus one record in its family's table. Each
family's table is padded to a power of two. A run that makes slightly more calls than a power of two
therefore pays for almost twice as many records ([Benchmarks](benchmarks.md)).

## Public or committed program

The program mode decides what the verifier holds. The relation that a proof establishes is the same
in both modes.

| | Public program | Committed program |
| --- | --- | --- |
| Verifier holds | The bytecode and initial memory image, decoded from the ELF | A short `ProgramKey`: the program's digest, metadata and the Merkle root of its static table |
| Verifier work on the program | Linear in the program's size | Polylogarithmic: an extra sum-check over the image and one opening |
| Extra prover work | None | Commits the static table once, in preprocessing, and runs the extra sum-check in every proof |
| Trust | None beyond the ELF | The key must come from the verifier or a pipeline it trusts |
| Untrusted advice | Not available | Available on rows that admit it |

Choose a public program when the program is small and the verifier can afford to read it. Choose a
committed program when the verifier must be small or fast, as inside the recursion node program, or
when the run uses untrusted advice. A key binds a program only if it was derived from that program,
and a verifier must therefore never accept a key from the prover.

## Registration rows

A *registration row* is a canonical byte string that fixes the shape of every proof: the hash suite
of the Merkle digests (SHA3-256 or Keccak-256), the commitment parameters, the configuration, the
program mode, the allowed trace, RAM and program sizes, the capacity of each precompile table,
limits on the statement, and whether advice and continuations are allowed. Its digest, the
*registration digest*, is bound into every program key and proof ([Formats and
epochs](../08-formats.md)).

Every shipped row except the node row follows one size law. It admits traces of up to \\(2^{28}\\)
cycles, up to \\(2^{28}\\) bytecode rows and up to \\(2^{31}\\) RAM words. Each precompile table
holds at most one record per cycle. The M opcodes share a limit of \\(2^{27}\\) reserved records
per proof, including unused slots. The verifier crate ships these rows, under either hash suite unless the table says otherwise:

| Rows | Profile | Use |
| --- | --- | --- |
| Fixture rows | Every configuration, public or committed | Single proofs |
| Advice rows | Every configuration, committed | Single proofs with untrusted advice |
| Advised continuation rows | Every configuration with Zicclsm, committed | Continuations with untrusted advice, up to \\(2^{28}\\) cycles per chunk |
| Production block rows | The advised continuation row with all six add-ons | Ethereum blocks |
| Node row | All six add-ons, committed, SHA3-256, up to \\(2^{26}\\) cycles | The node program of recursive aggregation |

A deployment that needs another shape can build its own row from the public row fields. Start from a
shipped row and change only what you need. The release policy admits the result only if the
soundness certificate covers it.

## Descriptor policies

`Admission` is the only way to admit a row. It takes a `DescriptorPolicy` and the row's bytes, and
every prover and verifier object built afterwards carries the admitted row.

| Policy | Soundness certificate | Continuations without a certified profile | Available |
| --- | --- | --- | --- |
| `release` | Required | Refused | Every build |
| `with_continuations(chunk_cap)` | Required | Admitted, up to `chunk_cap` chunks | Every build |
| `experimental` | Not required | Admitted | Builds with `test-utils` only |

The soundness certificate lists the sizes and table capacities for which the analysis holds, per
configuration, hash suite, program mode and kind of row ([Soundness
parameters](../07-soundness.md)).

Use `release` in a production verifier. Use `with_continuations` only to verify continuations that
no certified profile covers, including the chunk proofs that a recursion tree verifies. Never ship
`experimental`.

## Advice and continuations

Use **untrusted advice** when the guest needs a large private input that the verifier should not
read, such as the signatures in an aggregation proof. Because the prover commits to the advice, the
verifier's work does not grow with it. The guest must check the advice that it relies on.

Use **continuations** when a run is longer than one proof of the row can cover, or when the prover
cannot hold the whole run's witness in memory. The prover cuts the run into chunks and commits a RAM
snapshot at each cut. The verifier checks every chunk proof and the joins, or one proof of a
recursion tree that aggregated them ([Continuations and recursion](../06-continuations.md)). Under
`release`, the certified continuation profiles cover the two production block rows.

## What the verifier needs

A verifier builds three inputs from data it trusts and treats the fourth as hostile.

1. **An `Admission`** of the row that the deployment expects, under the policy that the deployment
   chooses. The verifier takes the row bytes from its own build, never from the prover.
2. **A `VerifierPreprocessing`.** For a public program, the verifier decodes the same ELF with the
   same memory configuration, decode mode and ISA configuration as the prover. For a committed
   program, it reads a `ProgramKey` that it trusts.
3. **A `Statement`**, built from what the caller expects the run to show: the memory layout, the
   inputs, the outputs and the panic flag, and for a chunk, its continuation data.
4. **The proof bytes**, which come from the prover.

It then calls `verify`. The request also names the kind of proof it expects, which follows from the
configuration, and whether the proof must, may or must not carry advice.

When `verify` accepts, the verifier may trust, up to the soundness error of the row, that the
program it holds, started at its entry point on the statement's inputs and some advice, halts within
the proof's trace length with the statement's panic flag and outputs. It may not trust anything
about the advice beyond what the guest checked, a program key that came from an untrusted source, or
a row that it did not choose.

## In the code

`binary-jolt-verifier` holds the whole user-facing contract. Its `admission` module defines
`Admission`, `DescriptorPolicy` and the shipped rows, and the crate also defines `ProgramKey`,
`Statement` and the `verify` entry point.
