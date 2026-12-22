import BinaryJoltQed.Piop.Composition.Defs.Epoch1.Honest
import BinaryJoltQed.Piop.Ports.Proofs.Run.CrossingCensus
import BinaryJoltQed.Piop.Ports.Proofs.Run.SelectedRows
import BinaryJoltQed.Spec.Proofs.Instance.Declaration

/-!
# Reading back the indexed honest input

The last successful Sail prefix supplies the PC, even when it is zero. The matching
policy declaration supplies the exact census and the capacity bounds. The selected
cycle encoding already fixes the class of each crossing record.
-/

open Sail Sail.ConcurrencyInterfaceV1 LeanRV64D LeanRV64D.Functions

noncomputable section

namespace BinaryJoltQed.Piop.Composition.Epoch1

open Spec.Epoch1 (Shape Instance HaltingSailRun CapacityPolicy initial classCount classType)
open Spec.Epoch1.IndexedHonest (stateAt header records)

variable {s : Shape} {i : Instance s} {n : ℕ} {p : CapacityPolicy} {sheets : s.Sheets}

/-- The last prefix returns a state with a present PC, independently of the
fallback used in header serialization. -/
theorem final_readback (i : Instance s) (st : Fin (n + 1) → SailState)
    (sail : Machine.Run.AdmissibleSailRun i.source (Spec.ramImage i.base)
      (Spec.ramWindow s.configuration i.base) i.base.pub i.statement.panic
      (Protocol.ProtectedWord i.base.protectedWords) n st)
    (prefixes : ∀ j : Fin (n + 1), WholeRun.sailRun j.val (initial i.base) = .ok () (st j)) :
    stateAt i n = some (st (Fin.last n)) ∧
      Spec.sailPc (st (Fin.last n)) = some i.finalPc.toBitVec := by
  refine ⟨Spec.Epoch1.IndexedHonest.stateAt_eq i st prefixes (Fin.last n), ?_⟩
  have last : Spec.sailPc (st (Fin.last n)) = some i.base.finalPc.toBitVec := sail.halts.1
  rw [i.baseChecks.2.1] at last
  exact last

/-- Dropping the explicit PC conjunct loses no execution information. -/
theorem halting_iff_preHeader (i : Instance s) (n : ℕ) :
    HaltingSailRun i n ↔ PreHeaderRun i n := by
  rw [i.halting_iff n]
  constructor
  · rintro ⟨bound, st, start, sail, fits, prefixes, _⟩
    exact ⟨bound, st, start, sail, fits, prefixes⟩
  · rintro ⟨bound, st, start, sail, fits, prefixes⟩
    exact ⟨bound, st, start, sail, fits, prefixes, (final_readback i st sail prefixes).2⟩

/-- Read the PC directly from the execution used by the declaration. -/
theorem PreHeaderRun.final_pc (run : PreHeaderRun i n) :
    (stateAt i n).bind Spec.sailPc = some i.finalPc.toBitVec := by
  obtain ⟨_, st, _, sail, _, prefixes⟩ := run
  obtain ⟨last, pc⟩ := final_readback i st sail prefixes
  rw [last]
  exact pc

namespace Policy

/-- A matching declaration fixes the serialized PC and both exponents. The
stronger present-PC conclusion in `PreHeaderRun.final_pc` uses actual execution.
`crates/binary-jolt-prover/src/prover/admission.rs::admit_typed_with_records` -/
theorem trace (matchH : header i n p = some i.header) :
    UInt64.ofBitVec (((stateAt i n).bind Spec.sailPc).getD 0) = i.finalPc ∧
    i.header.logKRam = s.logKRam ∧
    ∀ bits : s.Sheets, Spec.honestTraceExponent (Spec.cycleCount bits) = some s.logT := by
  obtain ⟨_, _, same⟩ := Option.map_eq_some_iff.mp matchH
  exact ⟨congrArg Spec.Epoch1.Header.finalPc same, rfl, Spec.Epoch1.IndexedHonest.trace i⟩

/-- The default policy uses precisely the original sheets and their cycle dimension.
`crates/binary-jolt-prover/src/plane.rs::BinaryJoltWitness::trace_exponent` -/
theorem default_iff :
    Nonempty (HonestProverInput i sheets) ↔ Input .ladder i sheets := by
  constructor
  · rintro ⟨input⟩
    exact ⟨input.steps, input.run, input.header, input.table⟩
  · rintro ⟨n, run, matchH, table⟩
    exact ⟨⟨n, run, matchH, (trace matchH).2.2 sheets, table⟩⟩

/-- Rewrite the policy language pointwise when specializing to the ladder. -/
theorem input_ladder (i : Instance s) (sheets : s.Sheets) :
    Input .ladder i sheets = Nonempty (HonestProverInput i sheets) :=
  propext default_iff.symm

/-- The pre-header formulation retains the matching declaration at the same step count. -/
theorem input_iff_preHeader :
    Input p i sheets ↔ ∃ n, PreHeaderRun i n ∧ header i n p = some i.header ∧
      HonestTable i n sheets := by
  simp only [Input, halting_iff_preHeader]

/-- With successful prefixes it suffices to match the ordered record block.
The selected plan bounds the slots and the execution supplies the PC. -/
theorem input_iff_records :
    Input p i sheets ↔
      ∃ n, n ≤ 2 ^ s.logT ∧ ∃ st : Fin (n + 1) → SailState,
        st 0 = initial i.base ∧
        Machine.Run.AdmissibleSailRun i.source (Spec.ramImage i.base)
          (Spec.ramWindow s.configuration i.base) i.base.pub i.statement.panic
          (Protocol.ProtectedWord i.base.protectedWords) n st ∧
        (∀ j : Fin (n + 1), WholeRun.sailRun j.val (initial i.base) = .ok () (st j)) ∧
        records i n p = some s.records ∧ HonestTable i n sheets := by
  rw [input_iff_preHeader]
  constructor
  · rintro ⟨n, ⟨bound, st, start, sail, _, prefixes⟩, matchH, table⟩
    exact ⟨n, bound, st, start, sail, prefixes,
      Spec.Epoch1.IndexedHonest.records_of_match matchH, table⟩
  · rintro ⟨n, bound, st, start, sail, prefixes, block, table⟩
    have matchH := (Spec.Epoch1.IndexedHonest.header_eq_iff i st sail prefixes p).mpr block
    have fits := Spec.Epoch1.IndexedHonest.fits_of_match i st prefixes matchH
    exact ⟨n, ⟨bound, st, start, sail, fits, prefixes⟩, matchH, table⟩

/-- The exact counts to substitute in the selected machine census, including
every class with positive capacity but no live records. -/
theorem frame_counts (i : Instance s) (st : Fin (n + 1) → SailState)
    (prefixes : ∀ j : Fin (n + 1), WholeRun.sailRun j.val (initial i.base) = .ok () (st j))
    (matchH : header i n p = some i.header) :
    (∀ op, classCount i.source st (.m (Integer.Records.MOpcode.index op)) =
      i.frame.header.integerCount (Integer.Records.MOpcode.index op)) ∧
    (∀ (a : Straddle.Family) (h : Fin a.flagCount),
      classCount i.source st (classType a h) = (i.frame.census a).count h) := by
  have counts := (Spec.Epoch1.IndexedHonest.readback i st prefixes matchH).2.2
  exact ⟨fun op => (counts (.m (Integer.Records.MOpcode.index op))).2.1.symm,
    fun a h => (counts (classType a h)).2.1.symm⟩

end Policy

/-- The default language stated before the explicit final-PC check. -/
theorem honest_input_iff :
    Nonempty (HonestProverInput i sheets) ↔
      ∃ n, PreHeaderRun i n ∧ header i n .ladder = some i.header ∧ HonestTable i n sheets :=
  Policy.default_iff.trans Policy.input_iff_preHeader

section Classes

open Rv64i
open Constraints.Run (crossingPair crossingFamily_eq_map_crossingPair)
open Reduce.Ports (StraddlePair)
open private Machine.Run.honest_records from BinaryJoltQed.Machine.Run.Proofs.Replay
open private Constraints.Run.Epoch1.recordOfPair from
  BinaryJoltQed.Piop.Ports.Proofs.Run.CrossingCensus

/-- A crossing class witnesses a successful address lookup. This suffices to
execute the access itself, without assuming success of a subsequent fetch. -/
private theorem crossing_exec {K : ℕ} {w : Window K} {σ : State K} {instr : Instr}
    {pair : StraddlePair} (hit : crossingPair w σ instr = some pair) :
    ∃ τ, exec w instr σ = some τ := by
  cases instr with
  | load op rd a imm | store op rd a imm =>
    cases loc : w.locate (σ.read a + sext imm) op.width with
    | none => simp [crossingPair, loc] at hit
    | some pos =>
      obtain ⟨idx, off⟩ := pos
      simp only [exec, loc, Option.bind_eq_bind, Option.bind_some]
      first | exact ⟨_, rfl⟩ | split <;> exact ⟨_, rfl⟩
  | _ => simp [crossingPair] at hit

/-- A crossing cycle has a singleton record list. Its agreed kind and offset
determine the public class, including a load discarded by register zero.
`crates/binary-jolt-prover/src/stages/link/ports/straddle.rs::straddle_class` -/
theorem encoding_of_cycles (i : Instance s) {table : Fin (2 ^ s.logT) → Fin 256 → Bool}
    {rs : List StraddleRecord} {ms : List Constraints.Run.MRecord}
    (enc : Constraints.Run.HonestEncoding s.configuration Integer.encodeIntegerFields
      i.frame.widths (rows i) i.source (window i) (Run.initialState (rows i))
      (2 ^ s.logT) table rs ms) :
    Constraints.Run.Epoch1.HonestEncoding s.configuration Integer.encodeIntegerFields
      i.frame.widths (rows i) i.source (window i) (Run.initialState (rows i))
      (2 ^ s.logT) table rs ms := by
  refine ⟨enc, ?_⟩
  intro j σ instr pair before fetch hit record mem
  obtain ⟨ins, bc, base, parts, found, lower, ob, lane, _, _, _, ports⟩ :=
    enc.cycles j σ before
  have same : ins = instr := Option.some.inj (found.symm.trans fetch)
  subst ins
  have family := crossingFamily_eq_map_crossingPair (window i) σ instr
  rw [hit, Option.map_some] at family
  have enabled : (window i).zicclsm = true := by
    cases flag : (window i).zicclsm with
    | true => rfl
    | false =>
      rw [MachineProof.noCrossingFamily flag] at family
      contradiction
  have flag : (window i).zicclsm = s.configuration.zicclsm :=
    (Constraints.Run.Epoch1.selectedRowsOfFrame i.frame i.base i.source i.sourceProgram
      rfl i.baseChecks.2.2.1 i.selectedLayout i.baseChecks.2.1).2.2.1
  have lines : s.configuration.ZicclsmLines :=
    ⟨flag.symm.trans enabled, MachineProof.noExpansion i.scope⟩
  obtain ⟨τ, executed⟩ := crossing_exec hit
  have checked := (Machine.Run.honest_records lines lower ob lane executed ports).1
  obtain ⟨r, member, paired⟩ :=
    Constraints.Run.Epoch1.recordOfPair (w := window i) lines enabled lower ob lane checked hit
  rw [family] at ports
  obtain ⟨_, single, _, _⟩ := ports
  rw [single, List.mem_singleton] at mem member
  exact (congrArg StraddleRecord.pair (mem.trans member.symm)).trans paired

/-- The epoch-1 class field imposes no further restriction on the placed sheets.
Both lists retain the order of the supplied encoding. -/
theorem HonestTable.iff_encoding :
    HonestTable i n sheets ↔ ∃ table rs ms,
      Constraints.Run.HonestEncoding s.configuration Integer.encodeIntegerFields
        i.frame.widths (rows i) i.source (window i) (Run.initialState (rows i))
        (2 ^ s.logT) table rs ms ∧ sheets = i.frame.placeRecords table rs ms := by
  constructor
  · intro h
    obtain ⟨table, rs, ms, enc, placed⟩ := h.encoding
    exact ⟨table, rs, ms, enc.toHonestEncoding, placed⟩
  · rintro ⟨table, rs, ms, enc, placed⟩
    exact ⟨⟨table, rs, ms, encoding_of_cycles i enc, placed⟩⟩

end Classes

end BinaryJoltQed.Piop.Composition.Epoch1
