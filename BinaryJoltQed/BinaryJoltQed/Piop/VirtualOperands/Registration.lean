import BinaryJoltQed.Piop.VirtualOperands.Claim

/-!
# Registering mixed claims

The verifier first validates every claim of a family on its record table, then draws one
coefficient $\lambda_c$ per claim, in claim order. It scales every trace term of a claim by
$\lambda_c$ and adds the scaled weight to the gather of the term's source. It adds $\lambda_c$
times the trace value once, to the gather of the claim's first source. The gathers follow the
source codes. The committed functionals pass to the reduction unscaled and in order.

Each table registers on its own. The verifier then concatenates the gathers of all tables, so
two gathers may name the same source on tables of different dimensions. The residual pushes
each gather's weight through the pointers of its own table.
-/

namespace BinaryJoltQed.Piop.VirtualOperands

open scoped BigOperators

variable {F : Type} [CommRing F]

variable (F) in
/-- One source's combined record weight and its share of the registered trace target.
`crates/binary-jolt-verifier/src/bitz/bridge/claims.rs::SourceGather` -/
structure Gather where
  /-- The source. -/
  source : SourceId
  /-- The combined weight on the records of the table. -/
  weight : Weight F
  /-- The share of the registered target. -/
  value : F

/-- The sources that some trace term reads, in code order. A term of empty weight still counts.
`crates/binary-jolt-verifier/src/bitz/bridge/weights.rs::SourceBudgets::entries` -/
def sources (scaled : List (MixedClaim F × F)) : List SourceId :=
  SourceId.all.filter fun s => scaled.any fun p => p.1.trace.any (·.source == s)

/-- The combined weight of a source: each claim's terms on it, scaled by the claim's coefficient.
`crates/binary-jolt-verifier/src/bitz/bridge/verify.rs::register_claim` -/
def gatherWeight (scaled : List (MixedClaim F × F)) (s : SourceId) : Weight F :=
  fun i b => (scaled.map fun p =>
    p.2 * ((p.1.trace.filter (·.source == s)).map (·.weight.eval i b)).sum).sum

/-- The share of a source: the scaled trace value of each claim whose first term reads it.
`crates/binary-jolt-verifier/src/bitz/bridge/verify.rs::register_claim` -/
def gatherValue (scaled : List (MixedClaim F × F)) (s : SourceId) : F :=
  (scaled.map fun p =>
    if p.1.trace.head?.map (·.source) = some s then p.2 * p.1.traceValue else 0).sum

/-- The gathers of claims paired with their coefficients, in source-code order. -/
def gathers (scaled : List (MixedClaim F × F)) : List (Gather F) :=
  (sources scaled).map fun s => ⟨s, gatherWeight scaled s, gatherValue scaled s⟩

/-- The validation of a family's claims on a table of $2^d$ records, claim by claim. The first
failure is the error.
`crates/binary-jolt-verifier/src/bitz/bridge/gather.rs::MixedClaim::register_with` -/
def validate (d : ℕ) (claims : List (MixedClaim F)) : Except Failure Unit :=
  claims.forM (MixedClaim.check d)

variable (F) in
/-- Claims that passed validation on a table of $2^d$ records. -/
abbrev Checked (d : ℕ) : Type :=
  {claims : List (MixedClaim F) // validate d claims = .ok ()}

/-- The registration of checked claims under exactly one coefficient per claim: the gathers in
code order and the committed functionals in claim order.
`crates/binary-jolt-verifier/src/bitz/bridge/gather.rs::MixedClaim::register_with` -/
def register {d : ℕ} (checked : Checked F d) (lambdas : Fin checked.1.length → F) :
    List (Gather F) × List (CommittedClaim F) :=
  (gathers (List.ofFn fun i => (checked.1.get i, lambdas i)), checked.1.flatMap (·.committed))

/-- The verifier's registration on a table: validate every claim, then take one coefficient per
claim from `draws`, in claim order. A failed validation reads no coefficient. Too few draws is a
transcript failure. The result keeps the unread draws.
`crates/binary-jolt-verifier/src/bitz/bridge/gather.rs::MixedClaim::register` -/
def registerWith (T : RecordTable) (claims : List (MixedClaim F)) (draws : List F) :
    Except Failure ((List (Gather F) × List (CommittedClaim F)) × List F) :=
  match h : validate T.logRecords claims with
  | .error e => .error e
  | .ok () =>
    if hn : claims.length ≤ draws.length then
      .ok (register (d := T.logRecords) ⟨claims, h⟩
          (fun i => draws[i.val]'(Nat.lt_of_lt_of_le i.isLt hn)),
        draws.drop claims.length)
    else .error .draw

/-- The residual of one gather on its table: its weight pushed to the trace and paired with its
source, minus its share. -/
def Gather.residual (T : RecordTable) (logT : ℕ) (S : SourceId → Weight F) (g : Gather F) : F :=
  pair logT (T.push g.weight) (S g.source) - g.value

/-- The residual that the gather member reduces to zero, over the concatenated gathers of all
tables. `crates/binary-jolt-verifier/src/bitz/bridge/gather.rs::CycleGather`,
`crates/binary-jolt-verifier/src/verifier/commitments/stream.rs::read_body` -/
def residual (logT : ℕ) (S : SourceId → Weight F) (gs : List (RecordTable × Gather F)) : F :=
  (gs.map fun p => p.2.residual p.1 logT S).sum

variable (F) in
/-- One table's registration: the table, its checked claims and one coefficient per claim. -/
structure Registered where
  /-- The record table. -/
  table : RecordTable
  /-- The claims, checked on this table's dimension. -/
  checked : Checked F table.logRecords
  /-- One coefficient per claim. -/
  lambdas : Fin checked.1.length → F

/-- The gathers of one registration, tagged with its table. -/
def Registered.gathers (r : Registered F) : List (RecordTable × Gather F) :=
  (register r.checked r.lambdas).1.map (r.table, ·)

/-- The combination $\sum_c \lambda_c d_c$ of one registration's trace discrepancies. -/
def Registered.combination (logT : ℕ) (S : SourceId → Weight F) (r : Registered F) : F :=
  ∑ i, r.lambdas i * (r.checked.1.get i).discrepancy r.table logT S

end BinaryJoltQed.Piop.VirtualOperands
