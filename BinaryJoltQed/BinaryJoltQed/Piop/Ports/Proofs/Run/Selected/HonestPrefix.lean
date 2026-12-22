import BinaryJoltQed.Piop.Ports.Proofs.Run.MachineStart
import BinaryJoltQed.Piop.Ports.Proofs.Run.SelectedRows
import BinaryJoltQed.Machine.Run.Proofs.Statements
import BinaryJoltQed.Spec.Proofs.Instance.Admission
import BinaryJoltQed.Spec.Proofs.Straddle.Epoch1
import BinaryJoltQed.Spec.Proofs.Counts.Epoch1

/-!
# Honest execution at the selected epoch-1 widths

One machine trace represents the retired Sail steps and reaches the declared halt.
Repeating that halt preserves the public outputs and protected words. The padded
trace has exactly the prefix's census for every M opcode and crossing class.
-/

open Sail Sail.ConcurrencyInterfaceV1 LeanRV64D LeanRV64D.Functions

namespace BinaryJoltQed.Constraints.Run.Epoch1

open BinaryJoltQed.Piop.Integer.Records (MOpcode)
open BinaryJoltQed.Protocol.Tables (PublicRows logKRam)
open BinaryJoltQed.Run (TraceRuns haltInstr initialState)
open BinaryJoltQed.Rv64i
open BinaryJoltQed.Spec (accessOf fetchedInstruction opcodeIndexInjective registerValue sailPc)
open BinaryJoltQed.Spec.Epoch1 (Shape Instance classCount classType straddleClassOf
  straddlePairOf straddleType_classType straddleType_eq_some_iff)
open private paddedCount classOf locatedOffset from BinaryJoltQed.Spec.Proofs.Counts
open private crossingCountOf from BinaryJoltQed.Spec.Proofs.Counts.Epoch1

/-- The checked register read fixes the address even for base register x0.
The aligned RAM origin makes the relative offset equal to the low three address bits. -/
private theorem pairOfAccess {K : ℕ} {prog : Program} {image : ℕ → Option (BitVec 8)}
    {w : Window K} {σ : State K} {s : SailState} {i : Instr}
    (rep : Represents prog image w σ s) (hf : prog σ.pc = some i)
    (inside : Machine.Run.AccessInWindow w s i) :
    straddlePairOf prog s = crossingPair w σ i := by
  have fetch : fetchedInstruction prog s = some i := by
    simp only [fetchedInstruction, sailPc, rep.pc, Option.bind_some, hf]
  simp only [straddlePairOf, fetch, Option.bind_eq_bind, Option.bind_some]
  cases i <;> try rfl
  all_goals
    obtain ⟨v, read, ok⟩ := inside
    rw [rep.read] at read
    cases read
    obtain ⟨_, loc, _⟩ := locatedOffset (by
      first | cases ‹LoadOp› <;> simp [LoadOp.width] | cases ‹StoreOp› <;> simp [StoreOp.width]) ok
    simp only [accessOf, registerValue rep, Option.bind_some, crossingPair, loc]
    cases Rv64i.Instr.accessKind _ <;> simp

/-- Only the represented pre-states contribute records. Both terminal instructions
are inactive in both counts, including when the halt is already at the entry PC.
`crates/binary-jolt-prover/src/integer.rs::IntegerRecords::new`,
`crates/binary-jolt-prover/src/stages/link/ports/straddle.rs::straddle_class` -/
private theorem paddedCensus {a b n T : ℕ} {prog : Program} {image : ℕ → Option (BitVec 8)}
    {w : Window (2 ^ a)} {pub : PublicRows a b} {panic : Bool}
    {keep : Fin (2 ^ a) → Prop} {st : Fin (n + 1) → SailState}
    {σ : Fin (n + 1) → State (2 ^ a)}
    (bound : n ≤ T) (sail : Machine.Run.AdmissibleSailRun prog image w pub panic keep n st)
    (trace : TraceRuns prog w pub panic σ) (reps : ∀ j, Represents prog image w (σ j) (st j))
    (tail : ∀ j, n ≤ j → run prog w j (initialState pub) = some (σ (Fin.last n))) :
    (∀ op, mCount prog w (initialState pub) T op =
      classCount prog st (.m (MOpcode.index op))) ∧
    (∀ (family : Piop.Straddle.Family) (h : Fin family.flagCount),
      crossingClassCount prog w (initialState pub) T (family.pair h) =
        classCount prog st (classType family h)) := by
  have reached (j : Fin n) :
      run prog w j.val (initialState pub) = some (σ j.castSucc) := by
    have before := Run.Sail.run_prefix trace j.castSucc
    rw [trace.initial, Fin.val_castSucc] at before
    exact before
  constructor
  · intro op
    change mCount prog w (initialState pub) T op = Spec.integerCount prog st (MOpcode.index op)
    refine paddedCount _ _ bound ?_ ?_
    · intro j
      have rep := reps j.castSucc
      simp only [reached j, Option.bind_some, fetchedInstruction, sailPc, rep.pc]
      cases prog (σ j.castSucc).pc with
      | none => simp
      | some i =>
        simp only [Option.bind_some, classOf]
        cases activeMOp i with
        | none => simp
        | some x =>
          exact ⟨fun e => congrArg (fun v => some (MOpcode.index v)) (Option.some.inj e),
            fun e => congrArg some (opcodeIndexInjective (Option.some.inj e))⟩
    · intro j hj
      rw [tail j hj, Option.bind_some, trace.halts, Option.bind_some]
      cases panic <;> simp [haltInstr, activeMOp]
  · intro family h
    have entry := (straddleType_eq_some_iff _ _).mp (straddleType_classType family h)
    rw [crossingCountOf (type := classType family h) (Option.isSome_of_eq_some entry)]
    refine paddedCount _ _ bound ?_ ?_
    · intro j
      have rep := reps j.castSucc
      obtain ⟨pc, i, hpc, _, hf, _, _, inside⟩ := sail.fetches j
      obtain rfl := Option.some.inj (rep.pc.symm.trans hpc)
      rw [reached j, Option.bind_some, hf, Option.bind_some, straddleClassOf,
        pairOfAccess rep hf inside, Option.bind_eq_some_iff]
      simp only [straddleType_eq_some_iff, entry, Option.some.injEq, exists_eq_right']
    · intro j hj
      rw [tail j hj, Option.bind_some, trace.halts, Option.bind_some]
      cases panic <;> simp [haltInstr, crossingPair]

/-- An admissible Sail prefix of length at most the trace size supplies the honest
machine premises, protection and exact class counts at the selected placement.
The base and selected layouts need only agree on the two address dimensions.
`crates/binary-jolt-trace/src/adapt.rs::adapt`,
`crates/binary-jolt-prover/src/family/counts.rs::FamilyCallCounts::declarations` -/
theorem honestPrefix {s : Shape} (i : Instance s) {n : ℕ}
    (st : Fin (n + 1) → SailState) (bound : n ≤ 2 ^ s.logT)
    (sail : Machine.Run.AdmissibleSailRun i.source (Spec.ramImage i.base)
      (Spec.ramWindow s.configuration i.base) i.base.pub i.statement.panic
      (Protocol.ProtectedWord i.base.protectedWords) n st) :
    let P := cast (congrArg₂ PublicRows i.selectedLayout.2.2.1.symm
      i.selectedLayout.2.2.2.symm) i.base.pub
    let W := cast (congrArg (fun a => Window (2 ^ a)) i.selectedLayout.2.2.1.symm)
      (Spec.ramWindow s.configuration i.base)
    let σ₀ := BinaryJoltQed.Run.initialState P
    (∃ σ, HonestPremises (logT := s.logT) s.configuration i.frame.widths
      P i.source W i.statement.panic σ ∧
      RunKeeps i.source W (2 ^ s.logT) σ₀ (Protocol.ProtectedWord i.base.protectedWords)) ∧
    (∀ op, mCount i.source W σ₀ (2 ^ s.logT) op =
      classCount i.source st (.m (MOpcode.index op))) ∧
    (∀ (a : Piop.Straddle.Family) (h : Fin a.flagCount),
      crossingClassCount i.source W σ₀ (2 ^ s.logT) (a.pair h) =
        classCount i.source st (classType a h)) := by
  intro P W σ₀
  obtain ⟨same, finish, time, ram, _, memory, _⟩ := i.baseChecks
  rw [← same, ← ram] at memory
  obtain ⟨_, _, flag, _, valid⟩ :=
    selectedRowsOfFrame i.frame i.base i.source i.sourceProgram rfl time i.selectedLayout finish
  obtain ⟨selected, cover⟩ := (atSelectedDimensions i.base i.frame.widths i.selectedLayout
    (fun window pub =>
      Machine.Run.AdmissibleSailRun i.source (Spec.ramImage i.base) window pub i.statement.panic
        (Protocol.ProtectedWord i.base.protectedWords) n st ∧
      ∀ k, CodeWord i.source window k → Protocol.ProtectedWord i.base.protectedWords k)).mpr
        ⟨sail, (startAndCodeOfBase i.base i.source i.sourceProgram memory).2⟩
  obtain ⟨σ, trace, reps, kept⟩ := Machine.Run.machine_trace valid.programAligned cover selected
  have pc := Option.some.inj ((reps (Fin.last n)).pc.symm.trans selected.halts.1)
  have aligned : (σ (Fin.last n)).pc.toNat % 4 = 0 := by
    rw [pc]
    exact selected.halts.2.1
  obtain ⟨runs, padded⟩ := Machine.Run.pad_trace trace aligned kept bound
  refine ⟨⟨σ (Fin.last n), ?_, padded⟩, paddedCensus bound selected trace reps
    (fun _ hj => (Machine.Run.pad_trace trace aligned kept hj).1)⟩
  have window : windowOf s.configuration (logKRam i.frame.widths) W.lowestAddress
      valid.windowAligned valid.windowFits = W := by
    unfold windowOf
    rw [← show W.zicclsm = s.configuration.zicclsm from flag]
  change run i.source W (2 ^ s.logT) σ₀ = some (σ (Fin.last n)) at runs
  rw [← window] at runs ⊢
  exact honestPremises_of_validInstance s.configuration s.logT i.frame.widths P W.lowestAddress
    i.source valid i.statement.panic _ runs trace.halts pc.symm trace.outputs

end BinaryJoltQed.Constraints.Run.Epoch1
