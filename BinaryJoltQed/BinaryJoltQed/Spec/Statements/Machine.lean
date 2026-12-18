import BinaryJoltQed.Spec.Defs.Machine

/-!
# The public instance and the machine run

The machine theorems use the chunk widths of the selected placement. Their initial state,
code protection and I/O checks come from the public instance. Padding a run at its halt
preserves the counts used to place the honest records.

## Main definitions

* `ValidInstanceOfAdmission`, `SourceRowsAndCodeProtected` connect admission to the public rows.
* `RepresentsSailInit`, `AdmissibleRunIffMachine` connect the two views of a Sail run.
* `MachineHaltOfSailRelation` recovers the selected halt from the bounded run.
* `WitnessGeometryLawful`, `HonestEncodingTraceFields` state when decoding recovers the records.
* `CountsOfHonestHeader` gives the machine counts for the honest placement.

## Main results

The proofs are in `Spec/Proofs/Machine.lean`.
-/

open Sail Sail.ConcurrencyInterfaceV1 LeanRV64D LeanRV64D.Functions

noncomputable section

namespace BinaryJoltQed.Spec

open Rv64i Run Protocol
open Protocol.Tables (PublicRows logKRam logKBytecode)
open Constraints.Run (MRecord IntegerEncoder)
open Piop.Integer.Records (MOpcode)

/-- Admission and the source-program premise give a valid machine instance at the widths of
the selected placement. The width sums recover the original dimensions. The public rows,
including the entry, final PC and I/O values, are unchanged by this change of indices.
`crates/binary-jolt-verifier/src/statement.rs::CheckedInputs` -/
def ValidInstanceOfAdmission : Prop :=
  ∀ (shape : Shape) (inst : Instance shape),
    let widths := inst.admitted.widths
    logKRam widths = inst.base.logKRam ∧ logKBytecode widths = inst.base.logKBytecode ∧
      ∃ rows : PublicRows (logKRam widths) (logKBytecode widths),
        HEq rows inst.base.pub ∧ rows.final = inst.finalPc.toBitVec ∧
          Constraints.Run.ValidInstance shape.configuration shape.logT widths rows
            inst.base.lowestAddress.toBitVec inst.source

/-- Every listed instruction has its lowered row and every valid row comes from the source.
The protected intervals cover every byte of these rows and hence every code word the machine
must preserve. The first direction serves the honest witness, the converse serves extraction.
`common/src/protected_words.rs::ProtectedWords::new` -/
def SourceRowsAndCodeProtected : Prop :=
  ∀ (shape : Shape) (inst : Instance shape),
    let lowest := inst.base.lowestAddress.toBitVec
    let rows := inst.base.pub
    let window := ramWindow shape.configuration inst.base
    Constraints.Run.ProgramRows shape.configuration inst.source lowest rows ∧
      Constraints.Run.ListsProgram shape.configuration inst.source lowest rows ∧
      CodeProtected lowest rows inst.base.protectedWords ∧
      ∀ word, CodeWord inst.source window word → ProtectedWord inst.base.protectedWords word

/-- The concrete Sail initial state represents the machine at the public entry PC. This
includes the hart invariants, all RAM bytes and intact source code. The source-program premise
of the instance supplies the decoding of each listed instruction. -/
def RepresentsSailInit : Prop :=
  ∀ (shape : Shape) (inst : Instance shape),
    Represents inst.source (ramImage inst.base) (ramWindow shape.configuration inst.base)
      (initialState inst.base.pub) (sailInit inst)

/-- The two run predicates agree when the machine starts at the specified Sail state and
the run stops at the header's final PC. The machine predicate already requires that PC and
the public outputs, but allows any initial state representing the public data. -/
def AdmissibleRunIffMachine : Prop :=
  ∀ (shape : Shape) (inst : Instance shape) (n : ℕ) (states : Fin (n + 1) → SailState),
    (AdmissibleRun inst n states ∧ haltPc inst n = inst.finalPc) ↔
      states 0 = sailInit inst ∧
        Machine.Run.AdmissibleSailRun inst.source (ramImage inst.base)
          (ramWindow shape.configuration inst.base) inst.base.pub inst.statement.panic
          (ProtectedWord inst.base.protectedWords) n states

-- CHECK: crates/binary-jolt-arith/src/cycle.rs::CycleFacts::stall
/-- The executable machine reaches the halt selected by the statement at the Sail
run length. This justifies padding the trace without assuming a second execution. -/
def MachineHaltOfSailRelation : Prop :=
  ∀ (shape : Shape) (inst : Instance shape) (steps : ℕ), SailRelation inst steps →
    ∃ state, run inst.source (ramWindow shape.configuration inst.base) steps
      (initialState inst.base.pub) = some state ∧
      inst.source state.pc = some (haltInstr inst.statement.panic)

/-- The placement covers the native columns and has admissible live counts. Placing and
decoding any representable lists that fit recovers their committed parts if the M positions
and flags agree with the native cycles. Without live M records this gives the unqualified
`WitnessGeometry.Lawful` property.
`crates/binary-jolt-arith/src/integer/rv64m.rs::Record::write_trace_fields` -/
-- CHECK: `WitnessGeometry.Lawful` needs `TraceFieldsAgree` for live M records. Two single
-- MUL records differing only in `zeroDivisor` give the same rectangles and the same witness
-- for a fixed native table. `MRecord.committed` keeps that flag, so no decoder recovers both.
def WitnessGeometryLawful : Prop :=
  ∀ (shape : Shape) (inst : Instance shape),
    let widths := inst.admitted.widths
    let geometry := inst.witnessGeometry
    let memorySize := 2 ^ logKRam widths
    Layout.usedColumns widths ≤ geometry.nativeColumns ∧ geometry.Admitted ∧
      ((∀ opcode, geometry.integerLive opcode = 0) → geometry.Lawful memorySize) ∧
      ∀ (table : Fin (2 ^ shape.logT) → Fin 256 → Bool)
        (straddle : List StraddleRecord) (integer : List MRecord),
        geometry.Fits straddle integer →
        Constraints.Run.RecordsRepresentable (2 ^ shape.logT) memorySize straddle integer →
        TraceFieldsAgree widths table integer →
          geometry.Projects (geometry.place table straddle integer) table straddle integer

/-- An honest encoding supplies the M positions and flags at their native cycles. The run
must reach the trace bound because the encoding constrains a cycle only if its state exists.
The public rows use the selected widths. -/
def HonestEncodingTraceFields : Prop :=
  ∀ (shape : Shape) (inst : Instance shape) (encode : IntegerEncoder),
    let widths := inst.admitted.widths
    ∀ (rows : PublicRows (logKRam widths) (logKBytecode widths))
      (window : Window (2 ^ logKRam widths)) (finalState : State (2 ^ logKRam widths))
      (table : Fin (2 ^ shape.logT) → Fin 256 → Bool)
      (straddle : List StraddleRecord) (integer : List MRecord),
      run inst.source window (2 ^ shape.logT) (initialState rows) = some finalState →
      Constraints.Run.HonestEncoding shape.configuration encode widths rows inst.source window
        (initialState rows) (2 ^ shape.logT) table straddle integer →
        TraceFieldsAgree widths table integer

/-- Padding at the selected halt adds no M instruction or straddling access. If the header is
the honest one, the machine therefore has exactly the admitted live count of each M opcode
and at most the admitted capacity of each straddle family. The trace bound ensures that
padding never drops a step. -/
def CountsOfHonestHeader : Prop :=
  ∀ (shape : Shape) (inst : Instance shape) (n : ℕ) (states : Fin (n + 1) → SailState),
    n ≤ 2 ^ shape.logT → AdmissibleRun inst n states → honestHeader inst n = some inst.header →
    let window := ramWindow shape.configuration inst.base
    let initial := initialState inst.base.pub
    let geometry := inst.witnessGeometry
    (∀ opcode,
      let count := Constraints.Run.mCount inst.source window initial (2 ^ shape.logT) opcode
      count = integerCount inst.source states (MOpcode.index opcode) ∧
        count = geometry.integerLive opcode) ∧
    ∀ family,
      let count := Constraints.Run.crossingCount inst.source window initial (2 ^ shape.logT) family
      count = straddleCount inst.source states (headerFamily family) ∧
        count ≤ geometry.straddleCapacity family

end BinaryJoltQed.Spec
