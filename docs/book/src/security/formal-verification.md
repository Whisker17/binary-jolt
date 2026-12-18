# Formal verification

A Lean development in this repository proves that the Binary Jolt PIOP is complete and
round-by-round knowledge sound against the Sail model of RISC-V, for RV64I, RV64IM, RV64I_Zicclsm
and RV64IM_Zicclsm over ideal commitments. No owed proofs remain, and the precompile families of
the production configuration lie outside the scope. The paper's subsection "Formal verification"
summarizes the same development.

The PIOP's soundness argument is mostly case analysis over instructions, lanes and verifier stages.
Lean checks it down to the official RISC-V semantics, so the extracted witness is an execution of
RISC-V as Sail defines it, not only of the paper's step function.

## Scope and structure

The development has two layers.

- **The semantic layer** relates the committed table to Sail. The Sail compiler translates the
  official model, at a pinned commit and configured for Jolt's hart with Zicclsm and Zbc, into Lean.
  A Lean machine refines Sail's fetch, decode, execute and retire path. A cycle whose words satisfy
  the lane relation and the memory obligations is one machine step. Extraction turns a table that
  satisfies every constraint equation into a halting Sail run, and the honest table of every run
  satisfies every equation. The mirror lemma, which characterizes one-hot tables, is proved for
  every chunk width over any field of characteristic 2.
- **The protocol layer** writes each batch of sum-checks as an ArkLib oracle reduction, close to the
  paper's description, and composes them with ArkLib's composition lemmas. The first message sends
  the Bits table as an oracle, so the extractor returns the table that the prover sent.

An executable Lean verifier connects the protocol layer to real proof bytes. It verifies public,
single-sheet RV64I proofs in the current format on one duplex sponge, with a transparent opening of
the Bits table in place of WHIR, and a theorem shows that its acceptance gives every batch's replay
conclusion. Lean also proves parts of a WHIR verifier: its arithmetic kernels compute their
reference formulas, its Merkle check accepts exactly the multiproofs that open their leaves, and
its wire-format readers and writers invert each other on well-shaped values. The executable
verifier does not yet run a WHIR opening.

The production configuration, mask 63, adds Zbc, Xgf128, Xkeccak and Xbigint, which lie outside the
scope. The development defines the Zbc instructions on machine words and proves that Sail decodes
and executes them as defined, but does not yet link them to the proof records. It also defines the
Xgf128, Xkeccak and Xbigint instructions on machine words but does not yet link them to Sail, to
the machine step or to the proof records. It also proves the Keccak GKR reduction complete and
sound over any field of characteristic 2 for general parameters, but does not yet instantiate it
with the Rust parameters or compose it with the PIOP.

The Lean model of Zicclsm differs from the Rust protocol. Its straddle records commit the two RAM
words that a misaligned access touches, and its verifier compares them with RAM. The Rust verifier
reads those words virtually instead ([Precompile
families](../04-families.md#virtual-straddle-operands)). The theorems for the two Zicclsm
configurations therefore cover the Lean variant.

## Headline theorems

Each theorem quantifies over every proof shape whose configuration is one of the four in scope
(masks 0 to 3). Together they formalize the paper's theorem "The PIOP".

| Theorem | Statement |
| --- | --- |
| `binaryJolt_complete` | Perfect completeness: for every challenge oracle, the verifier accepts every honest encoding of a Sail run with its matching header |
| `binaryJolt_rbrKnowledgeSound` | Round-by-round knowledge soundness in ArkLib's definition, with an error for each challenge and an extractor that returns a halting Sail run |
| `binaryJolt_pathError_le` | On every path through the protocol, even for adaptive prover messages, the challenge errors sum to at most the total of the error table from which the verifier sets its grinding |

The soundness relation requires a Sail run within the trace bound, from the initial state that the
statement fixes, whose every step fetches a listed instruction, retires successfully and stays
inside the RAM window. The run must fit the declared record capacities, end at the halt that the
panic flag selects with the claimed outputs in RAM, and reach the header's final PC.

## Assumptions

The theorems hold in this model:

- **Ideal commitments.** The Bits table is an ideal oracle, and the model has no WHIR opening. The
  paper proves the opening ([Soundness proofs](proofs.md)).
- **Interactive protocol.** The verifier draws each challenge uniformly. The Fiat–Shamir
  transformation lies outside the model.
- **No grinding.** The protocols carry no nonces. `binaryJolt_pathError_le` bounds the error table
  from which the verifier sets the grinding.
- **Prime counts.** The soundness theorem assumes that each published floor on the number of primes
  in a sampling interval of the M extension is at most the true count. The floors come from an
  explicit prime-counting bound that Lean does not prove. Lean proves smaller floors for every
  interval without this assumption.
- **Ideal prime sampler.** Completeness uses an ideal sampler. The completeness error of the Rust
  sampler, which caps its draws, lies outside the statement.

The fixed Proth moduli of the integer argument are not assumed prime. Lean proves each one prime
from the Proth witness that Rust stores for it, and the kernel checks the computation.

## Status

The development lists every declaration whose proof still uses `sorry`, and the list is empty.
Every declaration is proved, including the soundness of the batches after the commitment for the
base family and for the M family, on which the three headline theorems depend. An axiom audit
checks that every retained declaration depends only on Lean's three standard axioms (`propext`,
`Classical.choice` and `Quot.sound`), apart from the listed owed proofs, and fails when the list
goes stale in either direction.

## Trusted base

A reader who accepts the headline theorems trusts the following:

- **Lean's kernel and its three standard axioms.** The development excludes tactics and axioms that
  trust the compiler, such as `native_decide` and `bv_decide`, and the audit rejects declarations
  that the compiler implements.
- **The Sail model.** A provenance record names the upstream commit and configuration, and a patch
  list names every departure. One patch removes the floating-point axioms and the opaque entropy
  source of Sail's support file, so the generated model declares no axiom. Agreement of the patched
  model with the RISC-V specification is a separate review question.
- **The statements.** The relation, the protocol of each batch and the error table must say what the
  reader intends. This includes the initial Sail state, which the relation defines from the admitted
  statement: the entry PC that the program digest binds, zero integer registers, and RAM that holds
  exactly the program image and public inputs. Because Lean proves that this state represents the
  machine's initial state, the headline theorems take no initial state as a hypothesis. The
  definition sets the hart's registers directly instead of running Sail's own initialization, which
  fails an assertion under the pinned selection of model modules.
- **Pinned dependencies.** The build pins Lean, Mathlib, lean-sail, ArkLib, CompPoly, VCVio and
  PolyFun.

## Relation to the Rust verifier

No theorem relates the Rust verifier to the Lean definitions. The Lean protocol is a model written
from the paper, and these checks keep it aligned with the Rust code:

- **Generated files.** `binary-jolt-lean-gen` renders the bytecode and lane tables, the verifier's
  identifiers and the base path's wire order from the Rust crates as Lean source, with tests that
  compare Lean functions with Rust values. A check fails when a committed file is stale.
- **Fixtures.** JSON fixtures generated from the Rust crates carry Rust values into the Lean tests.
- **Proofs from the Rust prover.** The executable Lean verifier must accept every Rust proof in the
  fixtures and reject its tampers and wire mutations.
- **Route tensors.** The lane route tensors of the Lean protocol are compared with Rust's entry by
  entry.
- **Citations.** A `-- CHECK:` comment above a Lean definition names the Rust item it models, and a
  script checks that each citation resolves.
- **Format epoch.** The Lean encoder must use the same format epoch as the Rust verifier.

These checks show that Lean and Rust agree on the selected inputs, not that the two verifiers are
equivalent.

## In the code

The development lives in the `BinaryJoltQed` directory and builds with Lake. Its headline theorems
are in the `Piop.Composition.Configured` namespace, and `CheckAxioms` runs the axiom audit.
