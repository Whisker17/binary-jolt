import BinaryJoltQed.Piop.VirtualOperands.Weight
import BinaryJoltQed.Records.PublicTiles.Mass

/-!
# Mixed virtual-operand claims

A family splits one endpoint into a fixed trace part and committed functionals. The trace part
is a list of weighted sources on the records of one table, with one claimed total. Each
committed functional is an ordered list of linear reads of committed tables, which have their
own rank and column domain, and it keeps its own target for the reduction Sum-check. The
endpoint is the trace value plus the committed values.

The verifier validates every claim before it draws a coefficient: it rejects an empty trace,
then checks each term's tensors against the source shape and record dimension, then the term's
tensor budget. Each failure is a `StageClaimSumcheckFailed`.
-/

namespace BinaryJoltQed.Piop.VirtualOperands

open scoped BigOperators

variable {F : Type} [CommRing F]

variable (F) in
/-- One trace term: a source and its weight on the records of the claim's table. -/
structure Term where
  /-- The source that the weight reads. -/
  source : SourceId
  /-- The weight, as Rust sends it. -/
  weight : Omega F

variable (F) in
/-- Committed tables by view, rank and column. -/
abbrev Committed := ℕ → ℕ → ℕ → F

variable (F) in
/-- One linear read of a committed view: a weight on its first `ranks` ranks and `columns`
columns. `crates/binary-jolt-verifier/src/stages/reduce/cycles/family.rs::TensorRead` -/
structure TensorRead where
  /-- The committed view. -/
  view : ℕ
  /-- The ranks the read covers, including inactive ranks. -/
  ranks : ℕ
  /-- The columns the read covers. -/
  columns : ℕ
  /-- The coefficient of each rank and column. -/
  weight : Weight F

/-- The value of a read on the committed tables `C`. -/
def TensorRead.eval (r : TensorRead F) (C : Committed F) : F :=
  ∑ i ∈ Finset.range r.ranks, ∑ k ∈ Finset.range r.columns, r.weight i k * C r.view i k

variable (F) in
/-- A committed functional: its reads in order and its claimed value, sent to the family's
reduction. `crates/binary-jolt-verifier/src/stages/reduce/cycles/family.rs::TensorClaim` -/
structure CommittedClaim where
  /-- The linear reads, in order. -/
  reads : List (TensorRead F)
  /-- The claimed value. -/
  value : F

/-- The true value of a committed functional: the sum of its reads. -/
def CommittedClaim.trueValue (C : Committed F) (claim : CommittedClaim F) : F :=
  (claim.reads.map (·.eval C)).sum

/-- The reduction rejects a functional without reads.
`crates/binary-jolt-verifier/src/stages/reduce/cycles/family.rs::TensorClaim::check` -/
def CommittedClaim.valid (claim : CommittedClaim F) : Bool :=
  !claim.reads.isEmpty

/-- The lane weight of bit coordinate six: lane one reads $\theta_6$, lane zero $1 - \theta_6$. -/
def laneWeight (theta : Fin 7 → F) (lane : ℕ) : F :=
  if lane = 1 then theta 6 else 1 - theta 6

/-- The read of the committed store increment $\Delta$: a record weight on every allocated rank,
inactive ranks included, times the equality table of seven bit coordinates over the 128 bits of
both 64-bit lanes. `crates/binary-jolt-verifier/src/bitz/bridge/straddle.rs::delta_claim` -/
def deltaRead (view capacity : ℕ) (record : ℕ → F) (theta : Fin 7 → F) : TensorRead F :=
  ⟨view, capacity, 128, fun i k => record i * Records.PublicTiles.cubeWeight theta k⟩

variable (F) in
/-- One endpoint split before slot routing: the trace terms, their claimed total and the
committed functionals in order.
`crates/binary-jolt-verifier/src/bitz/bridge/claims.rs::MixedClaim` -/
structure MixedClaim where
  /-- The trace terms. -/
  trace : List (Term F)
  /-- The claimed total of the trace terms. -/
  traceValue : F
  /-- The committed functionals, in the order the reduction receives them. -/
  committed : List (CommittedClaim F)

/-- The endpoint that the family checks: the trace value plus every committed value.
`crates/binary-jolt-verifier/src/bitz/bridge/claims.rs::MixedClaim::value` -/
def MixedClaim.value (c : MixedClaim F) : F :=
  c.traceValue + (c.committed.map (·.value)).sum

/-- The true total of the trace terms: each record weight pushed through the table's pointers
and paired with its source on the trace domain. -/
def MixedClaim.traceSum (T : RecordTable) (logT : ℕ) (S : SourceId → Weight F)
    (c : MixedClaim F) : F :=
  (c.trace.map fun term => pair logT (T.push term.weight.eval) (S term.source)).sum

/-- The trace discrepancy: the true trace total minus the claimed one. -/
def MixedClaim.discrepancy (T : RecordTable) (logT : ℕ) (S : SourceId → Weight F)
    (c : MixedClaim F) : F :=
  c.traceSum T logT S - c.traceValue

/-- Why the bridge rejects a family's mixed claims. Rust reports each as
`StageClaimSumcheckFailed`. `crates/binary-jolt-verifier/src/bitz/bridge/mod.rs::failure` -/
inductive Failure
  /-- A claim has no trace term. -/
  | noTrace
  /-- A tensor disagrees with its source's shape or the record dimension. -/
  | shape
  /-- A term has more than `maxTerms` tensors. -/
  | budget
  /-- The transcript fails to supply a coefficient. -/
  | draw
  deriving DecidableEq, Repr

/-- The check of one term against a record table of $2^d$ records: the shapes and windows first,
then the tensor budget.
`crates/binary-jolt-verifier/src/bitz/bridge/gather.rs::MixedClaim::register_with`,
`crates/binary-jolt-verifier/src/bitz/bridge/weights.rs::TermBudget::add` -/
def Term.check (d : ℕ) (term : Term F) : Except Failure Unit :=
  if !term.weight.fits term.source.shape d then .error .shape
  else if maxTerms < term.weight.length then .error .budget
  else .ok ()

/-- The check of one claim: a nonempty trace, then each term in order.
`crates/binary-jolt-verifier/src/bitz/bridge/gather.rs::MixedClaim::register_with` -/
def MixedClaim.check (d : ℕ) (c : MixedClaim F) : Except Failure Unit :=
  if c.trace.isEmpty then .error .noTrace else c.trace.forM (Term.check d)

/-- A claim passes the checks on a table of $2^d$ records. -/
def MixedClaim.Valid (d : ℕ) (c : MixedClaim F) : Prop :=
  c.trace ≠ [] ∧
    ∀ term ∈ c.trace, term.weight.fits term.source.shape d = true ∧ term.weight.length ≤ maxTerms

end BinaryJoltQed.Piop.VirtualOperands
