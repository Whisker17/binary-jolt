import BinaryJoltQed.Verifier.Dims

/-!
# Core Sum-check batches at every configuration

The seven core Sum-check batches (the constraint check, the two router reductions, the three
memory checks and the final cycle reduction) run in every proof. Lean models their messages on
the *base path*: a single proof of a public program without advice in the base RV64I
configuration, with no instruction extensions and a committed table of one sheet. Elsewhere the
batches change shape: an instruction extension adds members to some batches and values to their
messages, and a continuation role or a committed program changes some values. This module gives
the type of a core batch's message at any configuration and dimensions: the modeled message on the base path, a placeholder elsewhere.

## Main definitions

* `onBasePath`: whether a configuration and dimensions lie on the base path.
* `UnshapedRounds`: placeholder for Sum-check rounds whose number and degree Lean does not fix
  yet.
* `ExtendedBatchPlaceholder`: placeholder for a core batch off the base path.
* `CoreBatch`: the message type of a core batch, with `CoreBatch.ofBase` and `CoreBatch.base`.

## Main results

This module states no theorems.
-/

namespace BinaryJoltQed.Verifier.Stages

open Bytecode Transcript

/-- Whether `configuration` and `dimensions` lie on the base path that Lean's stage messages
model: the base RV64I configuration with no instruction extensions, a single proof (no
continuation snapshots), a public program, no advice and a committed table of one sheet. -/
def onBasePath (configuration : Configuration) (dimensions : Dims) : Bool :=
  configuration == Configuration.rv64i && dimensions.role == .single &&
    dimensions.program == .publicProgram && dimensions.advice == .none &&
    dimensions.logCommittedSheets == 0

/-- Placeholder for Sum-check rounds whose number and degree Lean does not fix yet: per round the
coefficients of the round polynomial other than the linear one, which the verifier recovers
from the claimed sum, and the proof-of-work nonces of the rounds. The lists' lengths are not
checked. Rust field `rounds` of `crates/binary-jolt-verifier/src/proof.rs::BatchProof` -/
structure UnshapedRounds where
  /-- The round polynomials, one list of coefficients per round, constant coefficient first and
  the linear coefficient omitted. -/
  roundPolynomials : List (List F128)
  /-- The proof-of-work nonces of the rounds, none when the batch's degree needs no proof of
  work. -/
  roundNonces : List UInt64

/-- Placeholder for the message of a core batch off the base path, where Lean does not yet fix
the batch's members, rounds and values. It holds Rust's batch message as lists: the
proof-of-work nonces of the extension draw sites that gate this batch's verifier challenges, the
rounds, and the transmitted values in Rust's wire order, which at an extension configuration
include the values that the extension members hosted in the batch send. A message or nonce that
the decoded proof holds in a named field elsewhere is not in these lists; each field of
`DecodedProof` that has this type lists the extension values it holds. The shapes are not
checked. `crates/binary-jolt-verifier/src/proof.rs::BatchProof` -/
structure ExtendedBatchPlaceholder where
  /-- The proof-of-work nonces of the extension draw sites that Rust's verifier places at this
  batch, in Rust's order: one per site whose draw has a positive proof-of-work difficulty. A site
  that Rust prices at zero bits takes no nonce
  (`crates/binary-jolt-verifier/src/grinding/phase.rs::price`,
  `crates/binary-jolt-verifier/src/grinding/phase.rs::PhaseSite`). -/
  drawNonces : List UInt64
  /-- The batch's rounds. -/
  rounds : UnshapedRounds
  /-- The batch's transmitted values, in Rust's wire order. -/
  values : List F128

/-- The message type of a core batch at `configuration` and `dimensions`: `baseMessage`, the
stage's modeled message, on the base path, and `extendedMessage` elsewhere. The default
`extendedMessage` is `ExtendedBatchPlaceholder`; the program-table batch, which also hosts
family record checks, uses a larger type. -/
def CoreBatch (configuration : Configuration) (dimensions : Dims) (baseMessage : Type)
    (extendedMessage : Type := ExtendedBatchPlaceholder) : Type :=
  if onBasePath configuration dimensions then baseMessage else extendedMessage

namespace CoreBatch

variable {configuration : Configuration} {dimensions : Dims} {baseMessage extendedMessage : Type}

/-- A modeled message, as the core batch's message on the base path. -/
def ofBase (onBase : onBasePath configuration dimensions = true) (message : baseMessage) :
    CoreBatch configuration dimensions baseMessage extendedMessage :=
  cast (ite_eq_left onBase).symm message

/-- The modeled message, on the base path. -/
def base (onBase : onBasePath configuration dimensions = true)
    (message : CoreBatch configuration dimensions baseMessage extendedMessage) : baseMessage :=
  cast (ite_eq_left onBase) message

end CoreBatch

end BinaryJoltQed.Verifier.Stages
