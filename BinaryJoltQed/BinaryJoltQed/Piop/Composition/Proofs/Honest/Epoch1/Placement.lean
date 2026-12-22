import BinaryJoltQed.Piop.Composition.Proofs.Honest.Epoch1.Input
import BinaryJoltQed.Piop.Ports.Proofs.Run.Selected.HonestPrefix
import BinaryJoltQed.Spec.Proofs.Instance.Projection

/-!
# Honest execution and projection of the original epoch-1 sheets

The same Sail prefixes determine the machine census and the header's live counts.
These counts apply to every encoding at the selected widths. Each projection uses
the encoding's own witnesses. Decoding preserves used native columns, projects
crossings by public rank and recovers committed M fields up to permutation.
-/

namespace BinaryJoltQed.Piop.Composition.Epoch1

open Constraints.Run (HonestPremises MRecord RecordsRepresentable ValidInstance
  crossingClassCount mCount)
open Constraints.Run.Epoch1 (HonestEncoding honestPrefix selectedRowsOfFrame)
open Integer.Records (MOpcode)
open Rv64i (RunKeeps StraddleRecord)
open Spec.Epoch1 (CapacityPolicy HaltingSailRun Instance Shape)

variable {s : Shape} {i : Instance s} {p : CapacityPolicy} {sheets : s.Sheets}

/-- Machine facts at the selected placement, independent of the choice of encoding. -/
structure HonestExecution (i : Instance s) : Prop where
  /-- The public rows and RAM window use the selected address dimensions. -/
  valid : ValidInstance s.configuration s.logT i.frame.widths (rows i)
    (window i).lowestAddress i.source
  /-- The padded run reaches the declared halt with the public outputs. -/
  finalState : ∃ σ, HonestPremises (logT := s.logT) s.configuration i.frame.widths
    (rows i) i.source (window i) i.statement.panic σ
  /-- Protected words are preserved through the last padding cycle. -/
  keeps : RunKeeps i.source (window i) (2 ^ s.logT) (Run.initialState (rows i))
    (Protocol.ProtectedWord i.base.protectedWords)
  /-- Live M counts exclude writes to x0. -/
  integer : ∀ op, mCount i.source (window i) (Run.initialState (rows i)) (2 ^ s.logT) op =
    i.frame.header.integerCount (MOpcode.index op)
  /-- Live crossing counts distinguish access kind and offset, including discarded loads. -/
  crossing : ∀ (a : Straddle.Family) (h : Fin a.flagCount),
    crossingClassCount i.source (window i) (Run.initialState (rows i)) (2 ^ s.logT) (a.pair h) =
      (i.frame.census a).count h

/-- The matching declaration identifies live counts even for a reserved class
with no executions. The capacity inequalities alone would allow overcounting.
`crates/binary-jolt-prover/src/family/counts.rs::FamilyCallCounts::declarations` -/
theorem Policy.padded {n : ℕ} (run : HaltingSailRun i n)
    (matchH : Spec.Epoch1.IndexedHonest.header i n p = some i.header) :
    HonestExecution i := by
  obtain ⟨bound, st, _, sail, _, prefixes, _⟩ := (i.halting_iff n).mp run
  obtain ⟨⟨σ, premises, kept⟩, integer, crossing⟩ := honestPrefix i st bound sail
  obtain ⟨m, x⟩ := Policy.frame_counts i st prefixes matchH
  obtain ⟨_, _, _, _, valid⟩ := selectedRowsOfFrame i.frame i.base i.source i.sourceProgram
    rfl i.baseChecks.2.2.1 i.selectedLayout i.baseChecks.2.1
  exact ⟨valid, ⟨σ, premises⟩, kept, fun op => (integer op).trans (m op),
    fun a h => (crossing a h).trans (x a h)⟩

/-- Project any specified encoding of these sheets without changing the table
or reordering either list. Only the committed parts of M records are recovered.
`crates/binary-jolt-prover/src/stages/link/ports/straddle.rs::straddle_records`,
`crates/binary-jolt-prover/src/integer.rs::IntegerRecords::new` -/
theorem HonestExecution.projectEncoding (execution : HonestExecution i)
    {table : Fin (2 ^ s.logT) → Fin 256 → Bool} {rs : List StraddleRecord} {ms : List MRecord}
    (enc : HonestEncoding s.configuration Integer.encodeIntegerFields i.frame.widths
      (rows i) i.source (window i) (Run.initialState (rows i)) (2 ^ s.logT) table rs ms)
    (placed : sheets = i.frame.placeRecords table rs ms) :
    i.frame.witnessGeometry.Fits rs ms ∧
    RecordsRepresentable (2 ^ s.logT) (2 ^ i.frame.logKRam) rs ms ∧
    i.frame.witnessGeometry.Projects sheets table rs ms := by
  obtain ⟨σ, premises⟩ := execution.finalState
  subst sheets
  exact i.frame.projectEncoding premises.runs enc execution.integer execution.crossing

/-- The execution and the physical projection refer to the same admitted instance.
One set of witnesses supplies the encoding, placement equality and all three record facts. -/
structure PlacedExecution (i : Instance s) (sheets : s.Sheets) : Prop where
  /-- The padded machine run and exact census. -/
  execution : HonestExecution i
  /-- The original sheets project to the witnesses of their honest encoding. -/
  encoding : ∃ table rs ms,
    HonestEncoding s.configuration Integer.encodeIntegerFields i.frame.widths
      (rows i) i.source (window i) (Run.initialState (rows i)) (2 ^ s.logT) table rs ms ∧
    sheets = i.frame.placeRecords table rs ms ∧
    i.frame.witnessGeometry.Fits rs ms ∧
    RecordsRepresentable (2 ^ s.logT) (2 ^ i.frame.logKRam) rs ms ∧
    i.frame.witnessGeometry.Projects sheets table rs ms

/-- Every input under the specified capacity policy projects on its own sheets. -/
theorem Policy.Input.placement (input : Policy.Input p i sheets) : PlacedExecution i sheets := by
  obtain ⟨_, run, matchH, honest⟩ := input
  have execution := Policy.padded run matchH
  obtain ⟨table, rs, ms, enc, placed⟩ := honest.encoding
  exact ⟨execution, ⟨table, rs, ms, enc, placed, execution.projectEncoding enc placed⟩⟩

/-- The default prover uses the ladder declaration for these same sheets. -/
theorem HonestProverInput.placement (input : HonestProverInput i sheets) :
    PlacedExecution i sheets :=
  Policy.Input.placement (Policy.default_iff.mp ⟨input⟩)

end BinaryJoltQed.Piop.Composition.Epoch1
