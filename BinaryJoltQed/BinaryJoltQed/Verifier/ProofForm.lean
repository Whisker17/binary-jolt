
/-!
# The form of a proof: continuation role, program form and advice

Besides its sizes, three facts fix which messages a proof contains. The
*continuation role* says whether the proof covers a whole execution or one chunk of a longer
execution split into consecutive proofs, and so whether the proof receives and hands on a
snapshot of the machine state. The *program form* says whether the verifier knows the program
(a public program) or holds only a commitment to it (a committed program). The *advice form*
says whether the execution reads untrusted advice and, if so, whether the proof or the
verifier's request carries the advised execution's header.

This module also gives `When`, the type of a message that the protocol sends exactly when a
condition holds.

## Main definitions

* `ContinuationRole`: the role of a proof in a chain of continuation proofs, with
  `ContinuationRole.hasInput` and `ContinuationRole.hasOutput`.
* `ProgramForm`: a public or a committed program.
* `AdviceForm`: no advice, a standalone advised proof or a chunk of an advised execution.
* `When condition messageType`: `messageType` when `condition` holds, the one-element type otherwise, with
  `When.some`, `When.none`, `When.get`, `When.toOption` and `When.satisfies`.

## Main results

This module states no theorems.
-/

namespace BinaryJoltQed.Verifier


/-- The role of a proof in a chain of continuation proofs. A long execution may be proved as
consecutive chunks, one proof each; a chunk proof receives the machine state at its start as an
*incoming snapshot* and hands on the state at its end as an *outgoing snapshot*. A single proof
covers a whole execution and has neither.
`crates/binary-jolt-verifier/src/continuation.rs::Role` -/
inductive ContinuationRole where
  /-- A proof of a whole execution, with no snapshot. -/
  | single
  /-- The first chunk of a chain: an outgoing snapshot only. -/
  | first
  /-- A chunk inside a chain: both snapshots. -/
  | middle
  /-- The last chunk of a chain: an incoming snapshot only. -/
  | last
  deriving DecidableEq, Repr

/-- Whether a proof in this role receives an incoming snapshot: the middle and last chunks.
`crates/binary-jolt-verifier/src/continuation.rs::Role::has_input` -/
def ContinuationRole.hasInput : ContinuationRole → Bool
  | .middle | .last => true
  | .single | .first => false

/-- Whether a proof in this role hands on an outgoing snapshot: the first and middle chunks.
`crates/binary-jolt-verifier/src/continuation.rs::Role::has_output` -/
def ContinuationRole.hasOutput : ContinuationRole → Bool
  | .first | .middle => true
  | .single | .last => false

/-- How the verifier knows the program. For a public program the verifier evaluates the
program table and the initial memory image itself. For a committed program it holds only a
commitment to them, so the proof also reduces claims about the image and opens the committed
program. `crates/binary-jolt-verifier/src/verifier/openings.rs::verify_stream` -/
inductive ProgramForm where
  /-- The verifier holds the whole program. -/
  | publicProgram
  /-- The verifier holds a commitment to the program. -/
  | committedProgram
  deriving DecidableEq, Repr

/-- Whether the program is committed. -/
def ProgramForm.isCommitted : ProgramForm → Bool
  | .committedProgram => true
  | .publicProgram => false

/-- How an execution uses advice, a region of RAM that the prover fills with untrusted data and
commits to separately with WHIR.

* `none`: the execution reads no advice.
* `standalone`: the execution is advised and this proof is its only proof, so the proof itself
  carries the advised execution's header (the advice length, the WHIR commitment and the chunk
  cap). The verifier uses these values and the trace commitment's parameter set to check
  the execution binding.
* `chained`: the execution is advised and this proof is one chunk of it; the verifier's request
  supplies the checked advised execution, and the proof's copies of its header are only
  compared with it.

For a single proof the request can forbid advice, require it or permit either form. The program
key and admitted row further restrict that choice. An advised proof requires a scoped committed
program, and a row that requires an advice envelope excludes a bare proof even under a
permissive policy. For a chunk the request supplies the checked advised execution exactly when
advice is required.
`crates/binary-jolt-verifier/src/proof/execution_header.rs::check_kind`,
`crates/binary-jolt-verifier/src/verifier/entry.rs::Single`, `crates/binary-jolt-verifier/src/verifier/entry.rs::Chunk` -/
inductive AdviceForm where
  /-- The execution reads no advice. -/
  | none
  /-- An advised execution proved by this proof alone, which carries the execution's header. -/
  | standalone
  /-- One chunk of an advised execution whose header the verifier's request supplies. -/
  | chained
  deriving DecidableEq, Repr

/-- Whether the execution reads advice. -/
def AdviceForm.isAdvised : AdviceForm → Bool
  | .standalone | .chained => true
  | .none => false

/-- A message of type `messageType` when `condition` holds, and the unique empty value otherwise. -/
def When (condition : Bool) (messageType : Type) : Type :=
  if condition then messageType else Unit

namespace When

variable {condition : Bool} {messageType : Type}

/-- Supply the message. The equality proves that the protocol requires it at this site. -/
def some (holds : condition = true) (message : messageType) : When condition messageType :=
  cast (ite_eq_left holds).symm message

/-- Omit the message. The equality proves that the protocol excludes it at this site. -/
def none (fails : condition = false) : When condition messageType :=
  cast (ite_eq_right (by simp [fails])).symm ()

/-- Recover the message. The equality proves that the protocol requires it at this site. -/
def get (holds : condition = true) (message : When condition messageType) : messageType :=
  cast (ite_eq_left holds) message

/-- Return the message as an option, with `some` exactly when the condition holds. -/
def toOption (message : When condition messageType) : Option messageType :=
  if holds : condition = true then Option.some (message.get holds) else Option.none

/-- Whether the message is present and satisfies `property`. An absent message gives `false`. -/
def satisfies (property : messageType → Bool) (message : When condition messageType) : Bool :=
  if holds : condition = true then property (message.get holds) else false

end When

end BinaryJoltQed.Verifier
