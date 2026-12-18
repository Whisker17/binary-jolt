import ArkLib.Interactive.Choreo.Lift
import BinaryJoltQed.Piop.Integer.Defs.Protocol

/-!
# The prime-field prefix inside the verifier’s stages

The front runs between other stages of the verifier. Its outer input statement is the stage data
that the earlier stages produced, and its oracles are the whole configured bundle, of which the
committed bits are one part. The front reads the bits through a projection of the bundle, passes
every oracle through, and adds its bit query to the stage data. The claims that earlier stages
left for later ones (the unconsumed identities) ride along unchanged.

`FrontContext` packages this interface: the stage data before and after the front, the configured
bundle with its projection to the bits, the update that adds the bit query, its inverses, and the
carried claims. `FrontContext.lift` supplies the protocol maps to `Choreo.liftContext`.
Direct soundness transfer requires a projection that sends every false outer input to a
false inner input. A carried identity can fail even when all the equations hold. In that
case the preservation statements show that this same identity still fails at the output
(`docs/reader-path.md`). The two intermediate languages retain these identities
for `Choreo.rbrSoundnessUsing_bind`.

After the prime-field prefix, Rust absorbs the commitment to an optional auxiliary table
(`crates/binary-jolt-verifier/src/bitz/front.rs::verify_arithmetic`, `auxiliary::commit_session`).
`auxiliarySend` is that move: the prover sends the table as an oracle, and every earlier oracle
and the statement pass through.

## Main definitions

* `FrontContext`: the stage interface of the front.
* `FrontContext.lift`: its ArkLib context lift.
* `FrontContext.bitzFront`, `FrontContext.idealBitzFront`: the fronts in the context.
* `FrontContext.inputLanguage`, `FrontContext.outputLanguage`: the intermediate languages, with
  the carried claims and the pending bit query.
* `auxiliaryProtocolSpec`, `auxiliarySend`: the optional auxiliary table.

## Main statements

This file states no theorems. The statements are in `Piop/Integer/Statements.lean`.
-/

namespace BinaryJoltQed.Piop.Integer

open scoped Interactive.Choreo.ProtocolNotation
open Interactive Interaction OracleComp

variable (system : IntegerSystem)

/-- **The stage interface of the front.**
* `Stage`, `StageOut`: the primitive stage data before and after the front;
* `bundle`: the configured oracle bundle, and `bitsOf` its projection to the committed bits;
* `updateOutput`: the stage data after the front, from the data before it and the bit query;
* `restOf`, `pendingQuery`: the stage data before the front and the bit query, read back from
  the data after it;
* `carried`: the claims that earlier stages left for later ones, on the stage data and the
  configured oracles. -/
structure FrontContext where
  /-- The stage data before the front. -/
  Stage : Type
  /-- The stage data after the front. -/
  StageOut : Type
  /-- The configured oracle bundle. -/
  bundle : OracleBundle
  /-- The committed bits, read from the configured oracles. -/
  bitsOf : bundle.Data → system.Bits
  /-- Add the bit query to the stage data. -/
  updateOutput : Stage → BitQuery system → StageOut
  /-- The stage data before the front, read back. -/
  restOf : StageOut → Stage
  /-- The pending bit query, read back. -/
  pendingQuery : StageOut → BitQuery system
  restOf_updateOutput : ∀ stage query, restOf (updateOutput stage query) = stage
  pendingQuery_updateOutput : ∀ stage query, pendingQuery (updateOutput stage query) = query
  /-- The carried claims: every identity of the earlier stages that a later stage consumes. -/
  carried : Set (Stage × bundle.Data)

namespace FrontContext

variable {system} (context : FrontContext system)

/-- **The context lift of the front**: the front's input statement is `()`, its output bit query
updates the stage data with `updateOutput`, and the oracles are the configured bundle. -/
def lift :
    Choreo.ContextLift context.Stage Unit context.StageOut (BitQuery system) context.bundle
      context.bundle Unit Unit Unit Unit where
  proj _ := ()
  lift := context.updateOutput
  get _ _ := ()
  put _ _ _ := ()

/-- **The front with Rust's prime source in the stage context.** -/
def bitzFront (source : PrimeSource) :
    Choreo.OracleScript context.Stage context.bundle context.StageOut context.bundle
      (bitzFrontProtocolSpec source system) :=
  Choreo.liftContext (bitzFrontOn system context.bundle context.bitsOf source) context.lift

/-- **The front with the ideal sampler in the stage context.** -/
def idealBitzFront (interval : SamplingInterval) :
    Choreo.OracleScript context.Stage context.bundle context.StageOut context.bundle
      (idealBitzFrontProtocolSpec interval system) :=
  Choreo.liftContext (idealBitzFrontOn system context.bundle context.bitsOf interval) context.lift

/-- **The input language of the front in the context**: the carried claims hold, and the
integer equations hold on the bits of the configured oracles. -/
def inputLanguage : Set (context.Stage × context.bundle.Data) :=
  {input | input ∈ context.carried ∧ IntegerEquationsHold system (context.bitsOf input.2)}

/-- **The output language of the front in the context**: the carried claims still hold on the
stage data before the front, and the pending bit query is true on the bits of the configured
oracles. -/
def outputLanguage : Set (context.StageOut × context.bundle.Data) :=
  {output | (context.restOf output.1, output.2) ∈ context.carried ∧
    (context.pendingQuery output.1, context.bitsOf output.2) ∈ bitQueryLanguage system}

end FrontContext

/-- The protocol of the auxiliary table: one oracle message of the table. -/
abbrev auxiliaryProtocolSpec (Table : Type) (interface : OracleInterface Table) :
    OracleProtocolSpec :=
  OracleProtocolSpec.oracle Table interface OracleProtocolSpec.done

/-- **The optional auxiliary table.** The prover sends the table that `table` computes from the
configured oracles, as an oracle the verifier may query through `interface`. The statement and the
earlier oracles pass through. Rust commits to the table only when the plan has one
(`FrontExtensions.commitsAuxiliaryTable`); a proof without it runs `emptyFront` instead.
`crates/binary-jolt-verifier/src/bitz/front.rs::verify_arithmetic` (`auxiliary::commit_session`) -/
def auxiliarySend (Stmt : Type) (bundle : OracleBundle) (Table : Type)
    (interface : OracleInterface Table) (table : bundle.Data → Table) :
    Choreo.OracleScript Stmt bundle Stmt (bundle.sum (OracleBundle.of Table interface))
      (auxiliaryProtocolSpec Table interface) :=
  protocol
    input statement, oracles tables
    prover sends oracle auxiliary : Table using interface := table tables
    output statement, oracles (tables, auxiliary)

end BinaryJoltQed.Piop.Integer
