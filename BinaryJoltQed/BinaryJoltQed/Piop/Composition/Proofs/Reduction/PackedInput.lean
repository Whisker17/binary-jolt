import BinaryJoltQed.Piop.Composition.Proofs.Reduction.PackingAdapter
import BinaryJoltQed.Piop.Composition.Proofs.Reduction.ReaderHost
import BinaryJoltQed.Piop.Composition.Proofs.Reduction.SparseReport

/-!
# The selected arithmetic reader on the first sheet message

A positive M reservation determines a front even if every live count is zero.
The host uses the projections of that front's own arithmetic reader. Only the
multilevel branch adds a payload. The dimension witness is fixed before the
first message and the running data comes from that message.
-/

noncomputable section

namespace BinaryJoltQed.Piop.Composition.Epoch1.PackedInput

open Interactive Interaction
open Integer (IntegerStage)
open Integer.Bridge (packedPlan)
open Integer.Records (RecordPlacement recordInterface)
open Spec.Epoch1 (Shape Instance PlacedHeader)
open CrossingRegistration.IntegerHost
open Commitment (Bundle reader)

variable {s : Shape}

/-- Only the level count controls the bundle. Both prime sources on a branch
have the same projections, including the payload projection when present. -/
def Branch (stage : IntegerStage) (r : SparseReport.Reader stage) : Prop :=
  (r.bundle = stage.bundle ∧ ∃ one, HEq r.queries (FrontOracles.single stage one)) ∨
  (stage.levels.nonterminalCount ≠ 0 ∧ r.bundle = stage.extended ∧
    HEq r.queries (FrontOracles.multiple stage))

/-- Resolve the branch on the actual prefix, before choosing the host.
`crates/binary-jolt-verifier/src/bitz/front.rs::verify_arithmetic_stream` -/
theorem selectedBranch (u : FrontPacking) (v : u.ReaderValid) (a : u.Arithmetic) :
    Branch (u.front v a).stage (SparseReport.selected u v a) := by
  by_cases one : a.levels.nonterminalCount = 0
  · simp only [SparseReport.selected, dite_eq_left one]
    cases a.plan.prime <;> exact Or.inl ⟨rfl, one, HEq.rfl⟩
  · simp only [SparseReport.selected, dite_eq_right one]
    cases a.plan.prime <;> exact Or.inr ⟨one, rfl, HEq.rfl⟩

/-- A witness for schedule dimensions only. No payload is needed on a single level. -/
theorem seedExists (u : FrontPacking) (v : u.ReaderValid) (a : u.Arithmetic) :
    Nonempty (SparseReport.selected u v a).bundle.Data := by
  have sheets : (u.front v a).stage.bundle.Data := fun _ _ _ => false
  rcases selectedBranch u v a with ⟨same, _⟩ | ⟨_, same, _⟩
  · rw [same]
    exact ⟨sheets⟩
  · rw [same]
    exact ⟨(sheets, fun _ => false)⟩

/-- A single choice of placement, arithmetic and host for this public input
and supplied pointer. Registration retains the pointer for every coverage
result. Its agreement with the live ranks is a separate property. -/
structure Input (i : Instance s) (π : ℕ → ℕ) where
  u : FrontPacking
  v : u.ReaderValid
  a : u.Arithmetic
  frame : u.frame = i.frame
  pub : HEq u.layout.pub (reader i).program.pub
  plan : s.bitzPlan = some a.plan
  layout : u.layout.layout = a.plan.boundLayout s.integerCapacity i.header.integerCount
  registration : u.registration = PackingAdapter.registration s.registration
  records : u.records = PackingAdapter.entries s.records
  words : HEq u.layout.header.integer (Spec.Epoch1.integerWords s.configuration s.records)
  geometry : HEq u.layout.geometry (PackingAdapter.geometry i)
  capacities : u.layout.layout.capacities = (fun op => s.integerCapacity op.index)
  counts : u.layout.layout.counts = (fun op => i.header.integerCount op.index)
  reservation : s.placement.integer = some u.integer
  physical : u.physical = physicalAt i.frame u.integer (packedPlan u.packing)
  rectangles : u.packing.placement.rectangles =
    s.placement.rects.drop i.header.prefix.segments.length
  sparse : (u.sparse a.levels).Admitted
  uses : (u.sparse a.levels).UsesPlan a.plan s.integerCapacity i.header.integerCount
  read : s.Sheets ≃ u.packing.placement.Witness
  original : ∀ w, HEq (read w) w
  projection : ∀ w, (u.front v a).projection.f (read w) =
    (packedPlan u.packing).witnessBits (read w)
  host : u.Host v a (SparseReport.selected u v a).queries
  selected : FrontPacking.Selected i π host
  seed : (SparseReport.selected u v a).bundle.Data

/-- Admission and capacity suffice for both the decoder and its selected host.
No record has to be live.
`crates/binary-jolt-verifier/src/statement/integer.rs::FamilyDescriptor::with_integer_capacities`,
`crates/binary-jolt-verifier/src/bitz/prepared.rs::PreparedInteger::with_arithmetic` -/
theorem existsInput (i : Instance s) (pos : 0 < Full.Epoch1.familyCapacity s.records .integerM)
    (π : ℕ → ℕ) : Nonempty (Input i π) := by
  obtain ⟨u, v, a, frame, pub, plan, layout, registration, records, words, geometry,
    capacities, counts, reservation, physical, rectangles, _, sparse, uses, _, read, laws⟩ :=
    PackingAdapter.selectedPacking i pos
  obtain ⟨host, selected⟩ := u.selectedHost v a i frame pub
    (SparseReport.selected u v a).queries (selectedBranch u v a) π
  obtain ⟨seed⟩ := seedExists u v a
  exact ⟨⟨u, v, a, frame, pub, plan, layout, registration, records, words, geometry,
    capacities, counts, reservation, physical, rectangles, sparse, uses, read,
    fun w => (laws w).1, fun w => (laws w).2, host, selected, seed⟩⟩

/-- Fix all dependent choices together before receiving any prover message. -/
def input (i : Instance s) (pos : 0 < Full.Epoch1.familyCapacity s.records .integerM)
    (π : ℕ → ℕ) : Input i π :=
  Classical.choice (existsInput i pos π)

variable {i : Instance s} {π : ℕ → ℕ}

/-- Both query interfaces interpolate columns, cycles and sheets in that order.
The public trace and sheet exponents are the only indices of the interface. -/
private theorem sameBundle (s : Shape) (p : RecordPlacement)
    (time : p.logT = s.logT) (height : p.logSheets = s.placement.logSheets) :
    OracleBundle.of s.Sheets (SheetExtraction.sheetInterface s) =
      OracleBundle.of p.Witness (recordInterface p) := by
  rcases s with ⟨_, t, _, _, _, ⟨_, _, h, _, _⟩⟩
  change p.logT = t at time
  change p.logSheets = h at height
  subst t h
  rfl

/-- The stage reads the entire original commitment, including all growth sheets. -/
theorem Input.bundle_eq (k : Input i π) :
    OracleBundle.of s.Sheets (SheetExtraction.sheetInterface s) =
      (k.u.front k.v k.a).stage.bundle :=
  sameBundle s k.u.packing.placement
    (k.u.time.trans (congrArg PlacedHeader.logT k.frame))
    (k.u.sheets.trans (congrArg (fun f : PlacedHeader => f.placement.logSheets) k.frame))

private def retarget {A B C : OracleBundle} (eq : B = C) (q : OracleMap A B) :
    OracleMap A C :=
  cast (congrArg (fun target => OracleMap A target) eq) q

private theorem retarget_data {A B C : OracleBundle} (eq : B = C) (q : OracleMap A B)
    (d : A.Data) : HEq ((retarget eq q).f d) (q.f d) := by
  subst C
  exact HEq.rfl

/-- Transport the original query implementation along the bundle equality.
`crates/binary-jolt-verifier/src/verifier/commitments/stream.rs::read_body` -/
def Input.toStage (k : Input i π) :
    OracleMap (Bundle s) (k.u.front k.v k.a).stage.bundle :=
  retarget k.bundle_eq (Commitment.original s)

/-- The transported oracle uses precisely the supplied first message. -/
theorem firstSheets (k : Input i π) (d : (Bundle s).Data) :
    k.toStage.f d = k.read d.2 :=
  eq_of_heq ((retarget_data k.bundle_eq (Commitment.original s) d).trans (k.original d.2).symm)

/-- The stage projects the physical M vector of these sheets on every input. -/
theorem firstProjection (k : Input i π) (d : (Bundle s).Data) :
    (k.u.front k.v k.a).projection.f (k.toStage.f d) =
      (packedPlan k.u.packing).witnessBits (k.read d.2) :=
  (congrArg (k.u.front k.v k.a).projection.f (firstSheets k d)).trans (k.projection d.2)

/-- Changing the input oracle preserves the entire reserved play, including
failed checks. The supplied route and pointer are fixed on both sides. -/
theorem mapped_eval (k : Input i π) (route : Straddle.Family → ℕ → ℕ)
    (d : (Bundle s).Data) (tr : OracleTranscript (SparseReport.moves k.host).spec) :
    ((SparseReport.run k.host π route k.seed).mapBundle
      (c' := .base (Bundle s)) k.toStage).eval d tr =
      (SparseReport.run k.host π route k.seed).eval (k.read d.2) tr := by
  have step := Choreo.eval_mapBundle (c' := .base (Bundle s))
    (SparseReport.run k.host π route k.seed) k.toStage d tr
  rw [firstSheets] at step
  exact step

end BinaryJoltQed.Piop.Composition.Epoch1.PackedInput
