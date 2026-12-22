import BinaryJoltQed.Piop.Memory.Value.Defs.Epoch1
import BinaryJoltQed.Piop.Memory.Read.Proofs.Epoch1.Records

/-!
# The epoch-1 value tables from committed records

With port write tables from committed records, the RAM value and final tables of the value
evaluation are the native tables plus the bits of the summed port writes of the earlier cycles,
and each port opening at $(a_{\rm ram}, p, r_5)$ is the increment sum of its writer's records,
the claim that `reduce.ports` checks. The read batch opens the same history
(`Read.Epoch1.portRamVal_recordHooks`).

## Main results

* `portRamValTable_withRecords`, `portRamFinalTable_withRecords`: the value tables as word
  histories.
* `portValuesAt_withRecords`: each port opening is an increment sum.
-/

namespace BinaryJoltQed.Piop.Memory.Value.Epoch1

open BinaryJoltQed.Protocol BinaryJoltQed.Verifier BinaryJoltQed.Verifier.Transcript
open Ports.Epoch1 (CommittedRecord incrementSum portWrite prefixWrite IncrementsWritten)
open Read.Epoch1 (allWrites writeBits writeWeights)
open Straddle (wordBits)

/-- Summing the writers at one cycle counts every record, including aliased writes. -/
private theorem sum_writeBits {Data : Type} {writers : ℕ}
    (writes : Fin writers → Data → List CommittedRecord) (data : Data) (k z j : ℕ) :
    ∑ writer, writeBits (writes writer data) k z j =
      wordBits (portWrite (allWrites writes data) j k) z := by
  simp only [writeBits, Ports.Epoch1.wordBits_portWrite, allWrites]
  induction writers with
  | zero => simp
  | succ n ih =>
    rw [Fin.sum_univ_succ, List.ofFn_succ, List.flatten_cons, List.filter_append,
      List.map_append, List.sum_append]
    exact congrArg (_ + ·) (ih fun i => writes i.succ)

/-- The bit of the XOR through a cycle prefix is the sum over its cycles and writers. -/
private theorem sum_writeBits_prefix (two : ∀ x : F128, x + x = 0) {Data : Type} {writers : ℕ}
    (writes : Fin writers → Data → List CommittedRecord) (data : Data) (k z stop : ℕ) :
    ∑ j ∈ Finset.range stop, ∑ writer, writeBits (writes writer data) k z j =
      wordBits (prefixWrite (portWrite (allWrites writes data)) stop k) z := by
  induction stop with
  | zero => simp [prefixWrite, wordBits, Straddle.boolF]
  | succ n ih =>
    rw [Finset.sum_range_succ, ih, sum_writeBits]
    have xor (x y : Bool) : (Straddle.boolF x : F128) + Straddle.boolF y =
        Straddle.boolF (x ^^ y) := by
      cases x <;> cases y <;> simp [Straddle.boolF, two]
    simp only [prefixWrite, List.range_succ, List.foldl_append, List.foldl_cons, List.foldl_nil,
      wordBits, BitVec.getLsbD_xor, xor]

/-- **The protected RAM value table with committed port writes** is the native protected table
plus the bits of the summed port writes of the cycles before `cycle`.
`crates/binary-jolt-verifier/src/claims/val_evaluation.rs::RamValEvaluationSymbolic::with_port_writes` -/
theorem portRamValTable_withRecords (two : ∀ x : F128, x + x = 0) (config : ValueConfig)
    (writers : ℕ) (writes : Fin writers → config.Oracle.Data → List CommittedRecord)
    (γp : F128) (witness : config.Oracle.Data) (word : Fin (2 ^ config.logKRam))
    (bit : Fin 64) (cycle : Fin (2 ^ config.logT)) :
    portRamValTable (config.withRecords writers writes) γp witness word bit cycle =
      Tables.protectedRamVal config.widths (config.trace witness) config.pub
          config.protectedWords γp word bit cycle +
        wordBits (prefixWrite (portWrite (allWrites writes witness)) cycle.val word.val)
          bit.val := by
  unfold portRamValTable
  refine congrArg₂ (· + ·) rfl ?_
  exact (Exec.sum_lt_eq_range
    (fun j => ∑ writer, writeBits (writes writer witness) word.val bit.val j) cycle).trans
      (sum_writeBits_prefix two writes witness word.val bit.val cycle.val)

/-- **The final RAM table with committed port writes** is the native final table plus the bits
of the summed port writes of every cycle of the trace.
`crates/binary-jolt-verifier/src/claims/val_evaluation.rs::RamValEvaluationSymbolic::with_port_writes` -/
theorem portRamFinalTable_withRecords (two : ∀ x : F128, x + x = 0) (config : ValueConfig)
    (writers : ℕ) (writes : Fin writers → config.Oracle.Data → List CommittedRecord)
    (witness : config.Oracle.Data) (word : Fin (2 ^ config.logKRam)) (bit : Fin 64) :
    portRamFinalTable (config.withRecords writers writes) witness word bit =
      Tables.ramFinal config.widths (config.trace witness) config.pub word bit +
        wordBits (prefixWrite (portWrite (allWrites writes witness)) (2 ^ config.logT)
          word.val) bit.val := by
  unfold portRamFinalTable
  refine congrArg₂ (· + ·) rfl ?_
  exact (Fin.sum_univ_eq_sum_range
    (fun j => ∑ writer, writeBits (writes writer witness) word.val bit.val j) (2 ^ config.logT)).trans
      (sum_writeBits_prefix two writes witness word.val bit.val (2 ^ config.logT))

/-- **A port opening of the value evaluation is an increment sum**: when only written ports
carry increments, every record names a cycle of the trace and every port lies in RAM, the
opening $\mathrm{WA}_P(a_{\rm ram}, p, r_5)$ of a writer is the increment sum of its records
under `writeWeights`. This is the claim `written` that `reduce.ports` checks for the store.
`crates/binary-jolt-verifier/src/stages/reduce/ports/members.rs::PortFamily::plan_write` -/
theorem portValuesAt_withRecords (two : ∀ x : F128, x + x = 0) (config : ValueConfig)
    (writers : ℕ) (writes : Fin writers → config.Oracle.Data → List CommittedRecord)
    (aRam : Fin config.logKRam → F128) (p : Fin 6 → F128) (r₅ : Fin config.logT → F128)
    (witness : config.Oracle.Data) (writer : Fin writers)
    (written : IncrementsWritten (writes writer witness))
    (cycles : ∀ record ∈ writes writer witness, record.cycle < 2 ^ config.logT)
    (inRam : ∀ record ∈ writes writer witness, record.InRam (2 ^ config.logKRam)) :
    portValuesAt (config.withRecords writers writes) aRam p r₅ witness writer =
      incrementSum (writes writer witness) (writeWeights (writes writer witness) aRam p r₅) := by
  rw [← Read.Epoch1.writeOpening_eq_incrementSum two _ aRam p r₅ written cycles inRam]
  simp only [portValuesAt, portTable, ValueConfig.withRecords, EvalContext.mleAt,
    Read.threePartValue, Finset.mul_sum]
  conv_rhs => rw [Exec.sum_comm3]
  exact Finset.sum_congr rfl fun _ _ => Finset.sum_congr rfl fun _ _ =>
    Finset.sum_congr rfl fun _ _ => by ring

end BinaryJoltQed.Piop.Memory.Value.Epoch1
