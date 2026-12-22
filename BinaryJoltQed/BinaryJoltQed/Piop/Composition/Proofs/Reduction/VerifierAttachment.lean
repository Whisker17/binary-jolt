import Batteries.Tactic.OpenPrivate
import BinaryJoltQed.Piop.Composition.Proofs.Reduction.CommonSchedule
import BinaryJoltQed.Piop.Composition.Proofs.Reduction.PrefixData
import BinaryJoltQed.Piop.Composition.Proofs.Reduction.UnreservedVerifier

/-!
# The public epoch-1 verifier with one original sheet message

Placement selects the remaining wire and its uniform draws before any
interaction. The local reader uses the actual instance, the supplied policies
and the sheets at the head of the transcript. The evaluation equations retain
the ordered checks and the entire return even when registration stops early.
-/

noncomputable section

namespace BinaryJoltQed.Piop.Composition.Epoch1.PublicVerifier

open Interactive Interaction PFunctor Verifier.Transcript
open Spec.Epoch1 (Shape Instance PlacedHeader)
open Commitment (Bundle reader)
open CrossingRegistration
open CrossingRegistration.IntegerHost
open UnreservedVerifier (Route)
open private UnreservedVerifier.attach_eval from
  BinaryJoltQed.Piop.Composition.Proofs.Reduction.UnreservedVerifier

variable {s : Shape}

/-- A reserved pointer gives positive capacity even for an idle table.
`crates/binary-jolt-verifier/src/statement/integer.rs::FamilyDescriptor::has_integer_records` -/
def input (on : s.placement.integer ≠ none) (i : Instance s) (π : ℕ → ℕ) :
    PackedInput.Input i π :=
  PackedInput.input i (Nat.pos_of_ne_zero fun h => on (i.placed.integer_none_iff.mpr h)) π

/-- Align the entire selected reader after mapping its input on the original bundle. -/
def reservedRemaining (on : s.placement.integer ≠ none) (π : ℕ → ℕ) (ρ : Route) :
    SheetExtraction.Remaining s (CommonSchedule.reservedSpec s on) :=
  fun i =>
    let k := input on i π
    CommonSchedule.align on k ((SparseReport.run k.host π ρ k.seed).mapBundle
      (c' := .base (Bundle s)) k.toStage)

theorem reserved_eval (on : s.placement.integer ≠ none) (π : ℕ → ℕ) (ρ : Route)
    (i : Instance s) (data : (Bundle s).Data)
    (t : OracleTranscript (CommonSchedule.reservedSpec s on)) :
    let k := input on i π
    (reservedRemaining on π ρ i).eval data t =
      (SparseReport.run k.host π ρ k.seed).eval (k.read data.2) (CommonSchedule.pull on k t) := by
  intro k
  exact (CommonSchedule.align_eval on k ((SparseReport.run k.host π ρ k.seed).mapBundle
    (c' := .base (Bundle s)) k.toStage) data t).trans
      (PackedInput.mapped_eval k ρ data (CommonSchedule.pull on k t))

private structure Branch (s : Shape) where
  wire : OracleProtocolSpec
  draws : Choreo.HasUniformChallenges wire
  scripts : (ℕ → ℕ) → Route → SheetExtraction.Remaining s wire

private def withoutM (off : s.placement.integer = none) : Branch s :=
  ⟨WireShape.spec s, WireShape.specUniform s, fun _ => UnreservedVerifier.remaining off⟩

private def withM (on : s.placement.integer ≠ none) : Branch s :=
  ⟨CommonSchedule.reservedSpec s on, CommonSchedule.reservedUniform s on, reservedRemaining on⟩

open Classical in
private def branch (s : Shape) : Branch s :=
  if off : s.placement.integer = none then withoutM off else withM off

private theorem branch_off (off : s.placement.integer = none) : branch s = withoutM off := by
  rw [branch, dite_eq_left off]

private theorem branch_on (on : s.placement.integer ≠ none) : branch s = withM on := by
  rw [branch, dite_eq_right on]

/-- The public schedule after the first message is independent of both policies. -/
def rest (s : Shape) : OracleProtocolSpec := (branch s).wire

@[reducible] instance restUniform (s : Shape) : Choreo.HasUniformChallenges (rest s) :=
  (branch s).draws

theorem rest_off (off : s.placement.integer = none) : rest s = WireShape.spec s :=
  congrArg Branch.wire (branch_off off)

theorem rest_on (on : s.placement.integer ≠ none) :
    rest s = CommonSchedule.reservedSpec s on :=
  congrArg Branch.wire (branch_on on)

theorem rest_empty (h : ¬ Nonempty (Instance s)) : rest s = OracleProtocolSpec.done := by
  by_cases off : s.placement.integer = none
  · exact (rest_off off).trans (WireShape.spec_empty h)
  · exact (rest_on off).trans (CommonSchedule.spec_empty off h)

abbrev spec (s : Shape) := SheetExtraction.withSheetsSpec s (rest s)

def remaining (π : ℕ → ℕ) (ρ : Route) : SheetExtraction.Remaining s (rest s) :=
  (branch s).scripts π ρ

/-- Attach all sheets once, before either the empty-front guard or the BitZ front.
`crates/binary-jolt-verifier/src/verifier/commitments/stream.rs::read_body` -/
def run (π : ℕ → ℕ) (ρ : Route) :
    Choreo.OracleScript (Instance s) .empty Unit .empty (spec s) s.Sheets Unit :=
  SheetExtraction.withSheets (remaining π ρ)

/-- The public defaults carry no assertion about the pointers of live records. -/
def defaultRun : Choreo.OracleScript (Instance s) .empty Unit .empty (spec s) s.Sheets Unit :=
  run (fun _ => 0) UnreservedVerifier.zeroRoute

/-- Transport only the unread transcript. The bundled datum is unchanged. -/
private theorem branch_eval {a b : Branch s} (e : a = b) (π : ℕ → ℕ) (ρ : Route)
    (i : Instance s) (data : (Bundle s).Data) (t : OracleTranscript a.wire) :
    (a.scripts π ρ i).eval data t =
      (b.scripts π ρ i).eval data (GroupedSlots.pull (congrArg Branch.wire e) t) := by
  cases e
  rfl

section Evaluation

variable (π : ℕ → ℕ) (ρ : Route) (i : Instance s) (d : OracleBundle.empty.Data)
    (tr : OracleTranscript (spec s))

theorem run_eval :
    (run π ρ i).eval d tr = (remaining π ρ i).eval (d, tr.1) tr.2 :=
  UnreservedVerifier.attach_eval (remaining π ρ) i d tr.1 tr.2

/-- With no reservation, keep the existing verifier, including its check for
an enabled but unreserved integer front. -/
theorem unreserved_eval (off : s.placement.integer = none) :
    (run π ρ i).eval d tr =
      (UnreservedVerifier.run off ρ i).eval d ⟨tr.1, GroupedSlots.pull (rest_off off) tr.2⟩ :=
  (run_eval π ρ i d tr).trans
    ((branch_eval (branch_off off) π ρ i (d, tr.1) tr.2).trans
      (UnreservedVerifier.attach_eval (UnreservedVerifier.remaining off ρ) i d tr.1
        (GroupedSlots.pull (rest_off off) tr.2)).symm)

/-- Every unreserved transcript reaches the same local evaluator on the exact
first pair, including a transcript ending at a rejected crossing reply. -/
theorem run_off_eval (off : s.placement.integer = none) :
    (run π ρ i).eval d tr =
      (RunSlots.run off i ρ).eval (d, tr.1)
        (WireShape.pull i (GroupedSlots.pull (rest_off off) tr.2)) :=
  (unreserved_eval π ρ i d tr off).trans
    (UnreservedVerifier.run_eval off ρ i d ⟨tr.1, GroupedSlots.pull (rest_off off) tr.2⟩)

/-- The reserved script consumes the original sheets at the selected packing.
Only the wire is transported, including any early stop. -/
theorem run_reserved_eval (on : s.placement.integer ≠ none) :
    let k := input on i π
    (run π ρ i).eval d tr =
      (SparseReport.run k.host π ρ k.seed).eval (k.read tr.1)
        (CommonSchedule.pull on k (GroupedSlots.pull (rest_on on) tr.2)) :=
  (run_eval π ρ i d tr).trans
    ((branch_eval (branch_on on) π ρ i (d, tr.1) tr.2).trans
      (reserved_eval on π ρ i (d, tr.1) (GroupedSlots.pull (rest_on on) tr.2)))

end Evaluation

section Original

variable {i : Instance s} {π : ℕ → ℕ} (k : PackedInput.Input i π)

private theorem reindex {l t m n : ℕ} (sheets : l = m) (time : t = n)
    (x : Fin (2 ^ l) → Fin (2 ^ t) → Fin 256 → Bool)
    (y : Fin (2 ^ m) → Fin (2 ^ n) → Fin 256 → Bool) (same : HEq x y) :
    (fun a b => x (Fin.cast (congrArg (2 ^ ·) sheets.symm) a)
      (Fin.cast (congrArg (2 ^ ·) time.symm) b)) = y := by
  subst m n
  exact eq_of_heq same

/-- Recover every sheet at the public indices from the actual arithmetic return.
This includes the case where the reader also returned a payload. -/
theorem first_sheets (w : s.Sheets)
    (t : OracleTranscript (SparseReport.selected k.u k.v k.a).moves.spec) :
    let start := SparseReport.selected k.u k.v k.a
    let q := start.first.eval (k.read w) t
    FrontPacking.originalSheets (u := k.u) (v := k.v) (a := k.a) i k.frame
      start.queries q.2.2 = w := by
  intro start q
  have back := SparseReport.first_original (input := k.u) (valid := k.v) (arithmetic := k.a)
    (k.read w) t
  exact reindex
    (k.u.sheets.trans (congrArg (fun f : PlacedHeader => f.placement.logSheets) k.frame))
    (k.u.time.trans (congrArg PlacedHeader.logT k.frame))
    (start.queries.original.f q.2.2) w ((heq_of_eq back).trans (k.original w))

/-- The native member of the joint batch uses sheet zero and both live lists
decoded from the first message, with the admitted program and widths. -/
def JointAt (data : (SparseReport.selected k.u k.v k.a).bundle.Data) (w : s.Sheets) : Prop :=
  let r := reader i
  let tab : BitTable r.admitted := fun j =>
    w ⟨0, Nat.two_pow_pos _⟩ (Fin.cast (congrArg (2 ^ ·) r.time.symm) j)
  let rows := (i.frame.decodeTable w .load).live ++ (i.frame.decodeTable w .store).live
  let routes := Router.Slots.canonicalRoutes r.program.configuration r.admitted.widths
    r.admitted.lowestAddress.toBitVec ((portGeometry i.frame).occupied .load)
  HEq (k.host.placed.witness data) w ∧ HEq (k.host.bridge.trace data) tab ∧
    Placed.rows k.host.placed data = rows ∧
    HEq (jointWitness (bridge := k.host.bridge) k.host.placed data)
      (Constraints.Run.Epoch1.routedWitness r.admitted.widths
        (fieldTable (admitted := r.admitted) tab) rows r.program.pub routes)

theorem first_joint (w : s.Sheets)
    (t : OracleTranscript (SparseReport.selected k.u k.v k.a).moves.spec) :
    let start := SparseReport.selected k.u k.v k.a
    let q := start.first.eval (k.read w) t
    JointAt k q.2.2 w := by
  intro start q
  exact (congrArg (JointAt k q.2.2) (first_sheets k w t)).mp (k.selected.joint q.2.2)

end Original

open private CrossingRegistration.IntegerHost.CoverageJoin.host_configuration from
  BinaryJoltQed.Piop.Composition.Proofs.Reduction.CoverageJoin

set_option maxRecDepth 8192 in
set_option maxHeartbeats 1000000 in
/-- Split the pulled transcript once at the selected arithmetic reader. The
remaining evaluation uses the returned split and datum. Its report records
the prepared source order, slot input and the stopped or continued exchange.
`crates/binary-jolt-verifier/src/bitz/front.rs::verify_arithmetic_stream`,
`crates/binary-jolt-verifier/src/verifier/commitments/stream.rs::register_integer` -/
theorem run_reserved_data (on : s.placement.integer ≠ none) (π : ℕ → ℕ) (ρ : Route)
    (i : Instance s) (d : OracleBundle.empty.Data) (tr : OracleTranscript (spec s)) :
    let k := input on i π
    let t := CommonSchedule.pull on k (GroupedSlots.pull (rest_on on) tr.2)
    let start := SparseReport.selected k.u k.v k.a
    let tail := SparseReport.splitMoves k.host.setup (k.u.sparse k.a.levels)
    let cut := Generic.Transcript.split start.moves.spec (fun _ => tail.spec) t
    let q := start.first.eval (k.read tr.1) cut.1
    let fit := CrossingRegistration.IntegerHost.CoverageJoin.host_configuration k.host
    let pinned := k.u.pinned k.v k.a
    let last := (SparseReport.afterSplit k.host.setup fit π ρ k.seed pinned q.2.1).eval
      q.2.2 cut.2
    FrontPacking.originalSheets (u := k.u) (v := k.v) (a := k.a) i k.frame
      start.queries q.2.2 = tr.1 ∧
      JointAt k q.2.2 tr.1 ∧
      (∀ many, (start.queries.payload many).f q.2.2 =
        SparseReport.payloadAt (input := k.u) (valid := k.v) (arithmetic := k.a) many cut.1) ∧
      (run π ρ i).eval d tr = (q.1 ++ last.1, last.2) ∧
      SparseReport.Evaluated k.host.setup fit π ρ k.seed pinned q.2.1 q.2.2 cut.2 last := by
  intro k t start tail cut q fit pinned last
  have facts := SparseReport.run_data k.host π ρ k.seed (k.read tr.1) t
  exact ⟨first_sheets k tr.1 cut.1, first_joint k tr.1 cut.1, facts.2.1,
    (run_reserved_eval π ρ i d tr on).trans facts.2.2.1, facts.2.2.2⟩

end BinaryJoltQed.Piop.Composition.Epoch1.PublicVerifier
