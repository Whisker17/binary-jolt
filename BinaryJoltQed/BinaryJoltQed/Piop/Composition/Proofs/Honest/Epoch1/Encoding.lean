import BinaryJoltQed.Piop.Composition.Configured.Proofs.Base.EncodingCycles
import BinaryJoltQed.Piop.Composition.Proofs.Honest.Epoch1.Input
import BinaryJoltQed.Piop.Ports.Proofs.Run.MachineStart

/-!
# Constructing the honest epoch-1 sheets from a halting run

The machine runs on the original public rows and RAM window reindexed at the selected
widths. After the last retirement it repeats the halt, retaining the actual cycle number
for each row. The same cycle computation supplies the native bits and both record lists.

`honestTable_of_run` needs no policy match. `Policy.input_of_run` additionally checks
the declaration against the instance's header. The definitions are in a noncomputable
section, but construct the rows directly without choosing an encoding from an existence proof.
-/

noncomputable section

namespace BinaryJoltQed.Piop.Composition.Epoch1

open Rv64i
open Rv64i.StraddleRecord (recordsAt)
open Constraints.Run (CycleEncoding IntegerFields MRecord activeMOp mRecordsAt)
open Constraints.Run.Epoch1 (atSelectedDimensions selectedRowsOfFrame startAndCodeOfBase)
open Spec.Epoch1 (Shape Instance HaltingSailRun CapacityPolicy)
open Spec.Epoch1.IndexedHonest (header records header_eq_iff fits_of_match)
open private records_in_cycle_order from BinaryJoltQed.Piop.Composition.Proofs.Machine
open private written collectedAt collectedBound clipped straddleProduced from
  BinaryJoltQed.Piop.Composition.Proofs.Machine.Cycles
open private configuredProduced noStraddleAt from
  BinaryJoltQed.Piop.Composition.Configured.Proofs.Base.EncodingCycles

variable {s : Shape} (i : Instance s) (n : ℕ)

/-- Fetch and execute at the clipped clock. An active M instruction writes the native
fields of the same record whose advice is placed in the family rectangle.
`crates/binary-jolt-arith/src/cycle.rs::CycleFacts::stall`,
`crates/binary-jolt-arith/src/cycle.rs::sheet_row_with_parts` -/
def encodeCycle (j : ℕ) : Option (CycleWitness j) := do
  let state ← run i.source (window i) (min j n) (Run.initialState (rows i))
  let instr ← i.source state.pc
  let next ← step i.source (window i) state
  let row ← Rv64i.Configured.lower s.configuration (window i).lowestAddress state.pc instr
  let (base, raw) ← cycleWords (Nat.two_pow_pos _) (window i) state next instr row
  let integer := integerAt j instr base
  let parts := match integer with
    | some record => record.val.fields.writeTo raw
    | none => raw
  let index := (state.pc - (rows i).pcBase).toNat / 4
  return {
    native := Run.committedRow i.frame.widths index parts
    integer := integer
    straddle := straddleAt s.configuration j state row base parts }

/-- Native rows before placement. `encodeCycle_spec` excludes the fallback on every
cycle of a halting run. -/
def encodeNative (j : Fin (2 ^ s.logT)) : Fin 256 → Bool :=
  ((encodeCycle i n j.val).map CycleWitness.native).getD (fun _ => false)

/-- Crossing accesses in cycle order, including discarded loads.
`crates/binary-jolt-prover/src/stages/link/ports/straddle.rs::straddle_class` -/
def encodeStraddles : List StraddleRecord :=
  (List.range (2 ^ s.logT)).filterMap fun j =>
    ((encodeCycle i n j).bind CycleWitness.straddle).map Subtype.val

/-- Active M instructions in cycle order, before grouping by opcode.
`crates/binary-jolt-prover/src/integer.rs::IntegerRecords::new` -/
def encodeIntegers : List MRecord :=
  (List.range (2 ^ s.logT)).filterMap fun j =>
    ((encodeCycle i n j).bind CycleWitness.integer).map Subtype.val

/-- Place the native columns and both record streams at the instance's selected widths.
`crates/binary-jolt-prover/src/family.rs::FamilyWitness::write_committed_rows` -/
def encodeSheets : s.Sheets :=
  i.frame.placeRecords (encodeNative i n) (encodeStraddles i n) (encodeIntegers i n)

/-- The producer emits strictly increasing cycle pointers before classification.
This order is a property of the construction and imposes no restriction on other encodings.
`crates/binary-jolt-prover/src/integer.rs::IntegerRecords::new` -/
theorem encodeRecords_ordered :
    (encodeStraddles i n).Pairwise (fun a b => a.cycle < b.cycle) ∧
    (encodeIntegers i n).Pairwise (fun a b => a.cycle < b.cycle) :=
  ⟨records_in_cycle_order StraddleRecord.cycle
      (fun j => (encodeCycle i n j).bind CycleWitness.straddle) (2 ^ s.logT),
    records_in_cycle_order MRecord.cycle
      (fun j => (encodeCycle i n j).bind CycleWitness.integer) (2 ^ s.logT)⟩

/-- Transport the endpoint together with its state space. The source and the protected
code words are checked at the original dimensions. -/
private theorem selectedHalt (h : HaltingSailRun i n) (aligned : i.source.Aligned) :
    n ≤ 2 ^ s.logT ∧ ∃ state, run i.source (window i) n (Run.initialState (rows i)) = some state ∧
      i.source state.pc = some (Run.haltInstr i.statement.panic) := by
  obtain ⟨bound, st, _, sail, _⟩ := (i.halting_iff n).mp h
  refine ⟨bound, ?_⟩
  obtain ⟨same, _, _, ram, _, memory, _⟩ := i.baseChecks
  rw [← same, ← ram] at memory
  have cover := (startAndCodeOfBase i.base i.source i.sourceProgram memory).2
  obtain ⟨σ, trace, _, _⟩ := Machine.Run.machine_trace aligned cover sail
  have reached := Run.Sail.run_prefix trace (Fin.last n)
  rw [trace.initial, Fin.val_last] at reached
  exact (atSelectedDimensions i.base i.frame.widths i.selectedLayout (fun w pub =>
    ∃ state, run i.source w n (Run.initialState pub) = some state ∧
      i.source state.pc = some (Run.haltInstr i.statement.panic))).mpr
        ⟨_, reached, trace.halts⟩

/-- Every in-range cycle succeeds and encodes its actual pre-state. Filtering either
record stream by this cycle recovers precisely the optional record produced here. -/
theorem encodeCycle_spec (h : HaltingSailRun i n) (j : Fin (2 ^ s.logT)) :
    (encodeCycle i n j.val).isSome ∧
    ∃ state, run i.source (window i) j.val (Run.initialState (rows i)) = some state ∧
      CycleEncoding s.configuration Integer.encodeIntegerFields i.frame.widths (rows i)
        i.source (window i) state j.val (encodeNative i n j) (encodeStraddles i n)
        (encodeIntegers i n) := by
  obtain ⟨_, _, flag, _, valid⟩ := selectedRowsOfFrame i.frame i.base i.source i.sourceProgram
    rfl i.baseChecks.2.2.1 i.selectedLayout i.baseChecks.2.1
  have policy : (window i).zicclsm = s.configuration.zicclsm := flag
  have program : Constraints.Run.ProgramRows s.configuration i.source (window i).lowestAddress
      (rows i) := valid.rows
  obtain ⟨bound, final, reached, halt⟩ := selectedHalt i n h valid.programAligned
  have clip := clipped valid.programAligned reached halt
  have runs : run i.source (window i) (2 ^ s.logT) (Run.initialState (rows i)) = some final := by
    rw [← clip, min_eq_right bound, reached]
  obtain ⟨state, before⟩ := Run.run_prefix _ _ _ _ runs j.isLt.le
  obtain ⟨next, after⟩ := Run.run_prefix _ _ _ _ runs j.isLt
  have hs := Run.run_step _ _ _ _ _ before after
  obtain ⟨_, instr, fetch, executed, _⟩ := (step_eq_some_iff ..).mp hs
  obtain ⟨_, row, _, lowered, _⟩ := program _ _ fetch
  have normal := MachineProof.noExpansion i.scope
  obtain ⟨b, raw, rs, made, ob, lane, integer, checks⟩ :=
    configuredProduced normal policy (Nat.two_pow_pos _) j.val fetch hs lowered
  let p := written j.val instr b raw
  let index := (state.pc - (rows i).pcBase).toNat / 4
  have cycle : encodeCycle i n j.val = some
      ⟨Run.committedRow i.frame.widths index p, integerAt j.val instr b,
        straddleAt s.configuration j.val state row b p⟩ := by
    simp only [encodeCycle, clip, before, Option.bind_eq_bind, Option.bind_some, fetch, hs,
      lowered, made]
    rfl
  refine ⟨Option.isSome_of_eq_some cycle, state, before, instr, row, b, p, fetch, lowered,
    ob, lane, integer, ?_, ?_, ?_⟩
  · rw [encodeNative, cycle]
    rfl
  · have localRead := collectedAt MRecord.cycle
      (fun k => (encodeCycle i n k).bind CycleWitness.integer) j
    change mRecordsAt (encodeIntegers i n) j.val =
      (((encodeCycle i n j.val).bind CycleWitness.integer).map Subtype.val).toList at localRead
    rw [cycle] at localRead
    simp only [localRead, Option.bind_some, p, written, integerAt]
    cases activeMOp instr <;> simp [IntegerFields.writeTo]
  · have localRead := collectedAt StraddleRecord.cycle
      (fun k => (encodeCycle i n k).bind CycleWitness.straddle) j
    change recordsAt (encodeStraddles i n) j.val =
      (((encodeCycle i n j.val).bind CycleWitness.straddle).map Subtype.val).toList at localRead
    rw [cycle] at localRead
    cases enabled : s.configuration.zicclsm with
    | true => exact straddleProduced ⟨enabled, normal⟩ lowered ob lane executed checks localRead
    | false =>
      rw [MachineProof.noCrossingFamily (policy.trans enabled)]
      change recordsAt (encodeStraddles i n) j.val = []
      change recordsAt (encodeStraddles i n) j.val =
        ((straddleAt s.configuration j.val state row b p).map Subtype.val).toList at localRead
      rw [localRead, noStraddleAt ⟨enabled, normal⟩ _ lowered ob lane]
      rfl

/-- The actual lists have bounded pointers and the crossing class of each access is
fixed by its kind and offset. -/
theorem encodeSheets_encoding (h : HaltingSailRun i n) :
    Constraints.Run.Epoch1.HonestEncoding s.configuration Integer.encodeIntegerFields
      i.frame.widths (rows i) i.source (window i) (Run.initialState (rows i))
      (2 ^ s.logT) (encodeNative i n) (encodeStraddles i n) (encodeIntegers i n) := by
  apply encoding_of_cycles i
  refine ⟨?_, collectedBound StraddleRecord.cycle
    (fun j => (encodeCycle i n j).bind CycleWitness.straddle) (2 ^ s.logT),
    collectedBound MRecord.cycle
      (fun j => (encodeCycle i n j).bind CycleWitness.integer) (2 ^ s.logT)⟩
  intro j state before
  obtain ⟨actual, reached, enc⟩ := (encodeCycle_spec i n h j).2
  have same : actual = state := Option.some.inj (reached.symm.trans before)
  subst actual
  exact enc

/-- A halting run supplies a named honest table independently of header equality.
This asserts encoding and placement only. -/
theorem honestTable_of_run (h : HaltingSailRun i n) : HonestTable i n (encodeSheets i n) :=
  ⟨⟨encodeNative i n, encodeStraddles i n, encodeIntegers i n, encodeSheets_encoding i n h, rfl⟩⟩

/-- A fixed policy must produce the full admitted declaration for this run. -/
theorem Policy.input_of_run {p : CapacityPolicy} (h : HaltingSailRun i n)
    (matchH : header i n p = some i.header) : Policy.Input p i (encodeSheets i n) :=
  ⟨n, h, matchH, honestTable_of_run i n h⟩

open Sail Sail.ConcurrencyInterfaceV1 LeanRV64D LeanRV64D.Functions in
/-- Starting before capacity checks, the successful prefixes supply the PC and the
matching ordered block supplies the census and selected slot bounds.
`crates/binary-jolt-prover/src/prover/admission.rs::admit_typed_with_records` -/
theorem Policy.input_of_records {p : CapacityPolicy} (bound : n ≤ 2 ^ s.logT)
    (st : Fin (n + 1) → SailState) (start : st 0 = Spec.Epoch1.initial i.base)
    (sail : Machine.Run.AdmissibleSailRun i.source (Spec.ramImage i.base)
      (Spec.ramWindow s.configuration i.base) i.base.pub i.statement.panic
      (Protocol.ProtectedWord i.base.protectedWords) n st)
    (prefixes : ∀ j : Fin (n + 1),
      WholeRun.sailRun j.val (Spec.Epoch1.initial i.base) = .ok () (st j))
    (block : records i n p = some s.records) : Policy.Input p i (encodeSheets i n) := by
  have matchH := (header_eq_iff i st sail prefixes p).mpr block
  have fits := fits_of_match i st prefixes matchH
  exact Policy.input_of_run i n ((halting_iff_preHeader i n).mpr
    ⟨bound, st, start, sail, fits, prefixes⟩) matchH

/-- The default language uses the ladder declaration of this same execution. -/
theorem honestProverInput_of_run (h : HaltingSailRun i n)
    (matchH : header i n .ladder = some i.header) :
    Nonempty (HonestProverInput i (encodeSheets i n)) :=
  Policy.default_iff.mpr (Policy.input_of_run i n h matchH)

end BinaryJoltQed.Piop.Composition.Epoch1
