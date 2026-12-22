import BinaryJoltQed.Spec.Proofs.Straddle.Epoch1
import BinaryJoltQed.Spec.Proofs.Counts.Classes
import BinaryJoltQed.Constraints.Run.Proofs.Statements

/-!
# Physical projection of an honest epoch-1 encoding

The machine counts determine the live records of each class. Placement preserves
the used native columns, puts the crossing records in their public tiles, and
recovers the committed parts of the M records up to permutation. The remaining
crossing ranks are blank, including any implicit suffix beyond capacity.
-/

namespace BinaryJoltQed.Spec.Epoch1

open Rv64i Constraints.Run
open Protocol.Tables (PublicRows)
open Piop.Integer.Records (MOpcode)
open Piop.Straddle (classRecords familyRecords)

private theorem classRecords_filter (rs : List StraddleRecord) (a : Piop.Straddle.Family)
    (h : Fin a.flagCount) :
    classRecords a h (familyRecords a rs) = rs.filter (·.pair == a.pair h) := by
  unfold classRecords familyRecords
  rw [List.filter_filter]
  apply List.filter_congr
  intro r _
  have member : a.pair h ∈ a.pairs := List.get_mem _ _
  apply Bool.eq_iff_iff.mpr
  by_cases same : r.pair = a.pair h
  · simp [same, member]
  · simp [same]

/-- An honest encoding with the placed header's machine counts fits and projects
back through the same sheets. No ordering of the input lists is required.
`crates/binary-jolt-prover/src/stages/link/ports/straddle.rs::straddle_records`,
`crates/binary-jolt-prover/src/integer.rs::IntegerRecords::new` -/
theorem PlacedHeader.projectEncoding (f : PlacedHeader) {encode : IntegerEncoder}
    {pub : PublicRows (Protocol.Tables.logKRam f.widths) (Protocol.Tables.logKBytecode f.widths)}
    {prog : Program} {w : Window (2 ^ Protocol.Tables.logKRam f.widths)}
    {σ₀ σ : State (2 ^ Protocol.Tables.logKRam f.widths)}
    {tab : Fin (2 ^ f.logT) → Fin 256 → Bool}
    {rs : List StraddleRecord} {ms : List MRecord}
    (runs : run prog w (2 ^ f.logT) σ₀ = some σ)
    (enc : Constraints.Run.Epoch1.HonestEncoding f.registration.configuration encode
      f.widths pub prog w σ₀ (2 ^ f.logT) tab rs ms)
    (m : ∀ op, mCount prog w σ₀ (2 ^ f.logT) op =
      f.header.integerCount (MOpcode.index op))
    (x : ∀ (a : Piop.Straddle.Family) (h : Fin a.flagCount),
      crossingClassCount prog w σ₀ (2 ^ f.logT) (a.pair h) = (f.census a).count h) :
    f.witnessGeometry.Fits rs ms ∧
    RecordsRepresentable (2 ^ f.logT) (2 ^ f.logKRam) rs ms ∧
    f.witnessGeometry.Projects (f.placeRecords tab rs ms) tab rs ms := by
  have total : ∀ j < 2 ^ f.logT, (run prog w j σ₀).isSome := by
    intro j hj
    exact Option.isSome_iff_exists.mpr (Run.run_prefix prog w σ₀ σ runs hj.le)
  have counts := honest_record_counts f.registration.configuration encode f.widths pub
    prog w σ₀ σ (2 ^ f.logT) tab rs ms runs enc.toHonestEncoding
  have fits : f.witnessGeometry.Fits rs ms := by
    refine ⟨fun op => (counts.1 op).trans (m op), fun a => ⟨?_, ?_⟩⟩
    · intro r mem
      exact of_decide_eq_true (List.mem_filter.mp mem).2
    · intro h
      rw [classRecords_filter]
      exact (enc.classRecords total (a.pair h)).trans (x a h)
  have ram : Protocol.Tables.logKRam f.widths = f.logKRam := f.admitted.2.1.2.2.1
  have rep := honest_records_representable f.registration.configuration encode f.widths pub
    prog w σ₀ σ (2 ^ f.logT) tab rs ms runs enc.toHonestEncoding
  rw [ram] at rep
  exact ⟨fits, rep, f.witnessGeometry_projects tab rs ms fits rep⟩

end BinaryJoltQed.Spec.Epoch1
