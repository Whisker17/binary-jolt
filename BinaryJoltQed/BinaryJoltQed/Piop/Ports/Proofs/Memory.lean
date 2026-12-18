import BinaryJoltQed.Piop.Ports.Defs.Memory
import BinaryJoltQed.Piop.Ports.Proofs.Records
import BinaryJoltQed.Piop.Reduce.Ports.Proofs.Statements
import BinaryJoltQed.Piop.Straddle.Defs.Records
import BinaryJoltQed.Constraints.Run.Defs.Records
import BinaryJoltQed.Constraints.Run.Proofs.Basic

/-!
# The memory identities on straddle records

On a straddle record the memory identities of `Defs.Memory` are those that
`Piop/Reduce/Ports` and `Cycle/Straddle.lean` already state. The addressed increments are the
increments $D_0$ and $D_1$ at the base word and the next word. The committed comparison checks
$M_0$ and $M_1$, and the protected writes are `Rv64i.StraddleRecord.KeepsProtected`. Over a list
of straddle records, `portWrite` is `Piop.Straddle.portIncrement` and
`Constraints.Run.recordDelta`, and `RamHistory` is `Piop.Straddle.ramHistory`. Later slices use
these theorems to reuse the existing proofs for the straddle families.

The protection check bounds `portWrite`, the sum over all records at a cycle.
`PortRecord.keepsProtected_of_portsKeepProtected` gives the bound for each record under one
condition. At each cycle with records, the total number of records is odd and all their addressed
increments agree.

## Main results

* `PortRecord.writeAt_straddle`, `PortRecord.applyIncrements_eq`: the addressed increments.
* `portWrite_straddle`, `portWrite_straddle_eq_recordDelta`: the port increments of a cycle.
* `PortRecord.comparesRam_straddle_iff`, `PortRecord.comparesRam_of_agrees`: the comparison.
* `PortRecord.keepsProtected_straddle_iff`, `PortRecord.keepsProtected_of_writeShares`,
  `PortRecord.keepsProtected_of_portsKeepProtected`: the protected writes.
* `PortRecord.inRam_of_decodes`, `PortRecord.deltaForm_eq_writeAt`: the decoded rows of
  `Piop/Reduce/Ports`.
* `RamHistory.eq_initial_xor`, `RamHistory.eq_ramHistory`: the RAM history.
-/

namespace BinaryJoltQed.Piop.Ports

open Interactive BinaryJoltQed.Verifier BinaryJoltQed.Verifier.Transcript
open BinaryJoltQed.Ext
open Rv64i (Word StraddleRecord)
open Reduce.Ports (Decodes PortGeometry PointerReads RecordRow StraddleFamily)

/-! ## Addressed increments -/

/-- **The addressed increments of a straddle record** are its increment $D_0$ at the base word,
its increment $D_1$ at the next word, and zero elsewhere. A load has zero increments. This is the
Lean contract `Piop.Straddle.laneIncrementAt`.
`crates/binary-jolt-verifier/src/stages/reduce/ports/members.rs::PortFamily::plan_write` -/
theorem PortRecord.writeAt_straddle (record : StraddleRecord) (k : ℕ) :
    (PortRecord.straddle record).writeAt k =
      if k = record.baseWord then record.increment 0
      else if k = record.baseWord + 1 then record.increment 1
      else 0 := by
  simp only [writeAt, accesses_straddle, List.foldl_cons, List.foldl_nil, PortAccess.writeAt]
  cases store : record.kind.isStore with
  | false => simp [Direction.writes, StraddleRecord.increment, store]
  | true =>
    by_cases low : k = record.baseWord
    · simp [low, Direction.writes]
    by_cases high : k = record.baseWord + 1
    · simp [high, Direction.writes]
    have outside : ¬ (record.baseWord ≤ k ∧ k < record.baseWord + 2) := by omega
    simp [low, high, outside]

/-- At either lane of the two-word port the addressed write is that lane's increment. -/
private theorem PortRecord.writeAt_straddle_lane (record : StraddleRecord) (lane : Fin 2) :
    (PortRecord.straddle record).writeAt (record.baseWord + lane.val) = record.increment lane := by
  fin_cases lane <;> simp [writeAt_straddle]

/-- Adding the addressed increments of a straddle record to a RAM window is
`Rv64i.StraddleRecord.applyIncrements`.
`crates/binary-jolt-verifier/src/stages/reduce/ports/members.rs::PortFamily::plan_write` -/
theorem PortRecord.applyIncrements_eq {memorySize : ℕ} (record : StraddleRecord)
    (ram : Fin memorySize → Word) :
    record.applyIncrements ram =
      fun index => ram index ^^^ (PortRecord.straddle record).writeAt index.val := by
  funext index
  rw [writeAt_straddle]
  rfl

/-- With one record, the port increment at the record's cycle is the record's increment.
`crates/binary-jolt-verifier/src/claims/ram/read_checking.rs::RamReadCheckingSymbolic::port_output` -/
@[simp] theorem portWrite_singleton (record : PortRecord) (k : ℕ) :
    portWrite [record] record.cycle k = record.writeAt k := by
  simp [portWrite]

/-- **The port increments of straddle records** at a cycle are the Lean contract
`Piop.Straddle.portIncrement`. Duplicate records stay in both sums.
`crates/binary-jolt-verifier/src/claims/val_evaluation.rs::RamValEvaluationSymbolic::output_expression` -/
theorem portWrite_straddle (records : List StraddleRecord) (cycle k : ℕ) :
    portWrite (records.map PortRecord.straddle) cycle k =
      Straddle.portIncrement records cycle k := by
  simp only [portWrite, Straddle.portIncrement, List.filter_map, List.foldl_map,
    PortRecord.writeAt_straddle]
  rfl

/-- The port increments of straddle records at a cycle are the Lean contract
`Constraints.Run.recordDelta` on a RAM window.
`crates/binary-jolt-verifier/src/claims/val_evaluation.rs::RamValEvaluationSymbolic::output_expression` -/
theorem portWrite_straddle_eq_recordDelta {memorySize : ℕ} (records : List StraddleRecord)
    (cycle : ℕ) (index : Fin memorySize) :
    portWrite (records.map PortRecord.straddle) cycle index.val =
      Constraints.Run.recordDelta records cycle index := by
  rw [portWrite_straddle]
  simp [Straddle.portIncrement, Constraints.Run.recordDelta, StraddleRecord.delta,
    StraddleRecord.applyIncrements, Straddle.laneIncrementAt]

/-! ## Port reads -/

/-- **The committed comparison of a straddle record** checks its old words $M_0$ and $M_1$
against the base word and the next word of RAM.
`crates/binary-jolt-verifier/src/stages/memory/read/ports.rs::RamPortComparison` at `9780f8d31a` -/
theorem PortRecord.comparesRam_straddle_iff (ram : Ram) (record : StraddleRecord) :
    (PortRecord.straddle record).ComparesRam ram ↔
      record.oldLow = ram record.baseWord ∧ record.oldHigh = ram (record.baseWord + 1) := by
  simp [PortRecord.ComparesRam, PortRecord.committedOld]

/-- A straddle record that agrees with a cycle matches RAM before that cycle. This specializes
the Lean contract `Rv64i.StraddleRecord.Agrees`.
`crates/binary-jolt-verifier/src/stages/memory/read/ports.rs::RamPortComparison` at `9780f8d31a` -/
theorem PortRecord.comparesRam_of_agrees {memorySize : ℕ} {config} {state : Rv64i.State memorySize}
    {row} {base} {parts} {record : StraddleRecord}
    (h : record.Agrees config state row base parts) :
    (PortRecord.straddle record).ComparesRam (Ram.ofFin state.ram) := by
  rw [comparesRam_straddle_iff]
  have low : record.baseWord < memorySize := Nat.lt_trans (Nat.lt_succ_self _) h.inside
  simp [Ram.ofFin, low, h.inside, h.oldLow, h.oldHigh]

/-! ## Protected writes -/

/-- **The protected writes of a straddle record** are `Rv64i.StraddleRecord.KeepsProtected`:
each increment is zero when its word is protected.
`crates/binary-jolt-verifier/src/stages/memory/read/ports.rs::RamReadPorts::protect` -/
theorem PortRecord.keepsProtected_straddle_iff {memorySize : ℕ} (record : StraddleRecord)
    (isProtected : Fin memorySize → Prop) :
    (PortRecord.straddle record).KeepsProtected (wordsOfFin isProtected) ↔
      record.KeepsProtected isProtected := by
  constructor
  · intro keeps lane index address hProtected
    rw [← writeAt_straddle_lane, ← address]
    exact keeps index.val ⟨index.isLt, hProtected⟩
  · rintro keeps k ⟨bound, hProtected⟩
    rw [writeAt_straddle]
    split_ifs with low high
    · exact keeps 0 ⟨k, bound⟩ low hProtected
    · exact keeps 1 ⟨k, bound⟩ high hProtected
    · rfl

/-- **The protection check keeps every protected word of a decoded store record**. The premises
are those of `Reduce.Ports.WriteSharesKeepProtected`. The store table decodes, and the records at
one cycle are equal. At each cycle with records, the total number of records is odd. The read
residual vanishes.
`crates/binary-jolt-verifier/src/claims/ram/read_checking.rs::RamReadCheckingSymbolic::port_output` -/
theorem PortRecord.keepsProtected_of_writeShares {O : OracleBundle} {admitted : Admitted}
    {geometry : PortGeometry} {view : Reduce.Cycles.TableView admitted O}
    (placement : Reduce.Ports.PortPlacement geometry view) (data : O.Data)
    (decoded : Reduce.Ports.Vertex (geometry.recordBits .store) → Option StraddleRecord)
    (occupied : geometry.occupied .store = true)
    (decodes : Reduce.Ports.TableDecodes (Reduce.Ports.pointerReads geometry .store)
      (placement.tables data .store) decoded)
    (agree : ∀ slot other record otherRecord, decoded slot = some record →
      decoded other = some otherRecord → record.cycle = otherRecord.cycle → record = otherRecord)
    (odd : ∀ cycle, (Reduce.Ports.decodedAt decoded cycle).card = 0 ∨
      (Reduce.Ports.decodedAt decoded cycle).card % 2 = 1)
    (residual : ∀ bitPoint point index,
      Memory.Read.portWriteResidual (Memory.Read.ReadConfig.native admitted)
        (Reduce.Ports.memoryHooks placement) data bitPoint point index = 0)
    {slot : Reduce.Ports.Vertex (geometry.recordBits .store)} {record : StraddleRecord}
    (h : decoded slot = some record) :
    (PortRecord.straddle record).KeepsProtected
      (wordsOfFin (Protocol.ProtectedWord (n := admitted.logKRam) admitted.protectedWords)) := by
  rw [PortRecord.keepsProtected_straddle_iff]
  exact Reduce.Ports.write_shares_keep_protected placement data decoded occupied decodes agree odd
    residual slot record h

/-- **The aggregate protection check gives per-record protection.** The check bounds the summed
increments of all records at a cycle. At each cycle with records, the total number of records is
odd and all their addressed increments agree. The sum at the record's cycle is then the increment
of that record. Other fields of the records, such as the unused source of a load, may differ.
`crates/binary-jolt-verifier/src/claims/ram/read_checking.rs::RamReadCheckingSymbolic::port_output` -/
theorem PortRecord.keepsProtected_of_portsKeepProtected {isProtected : ℕ → Prop}
    {records : List PortRecord} (h : PortsKeepProtected isProtected records)
    (agree : ∀ record ∈ records, ∀ other ∈ records, record.cycle = other.cycle →
      record.writeAt = other.writeAt)
    (odd : ∀ record ∈ records,
      (records.filter fun other => other.cycle = record.cycle).length % 2 = 1)
    {record : PortRecord} (mem : record ∈ records) :
    record.KeepsProtected isProtected := by
  intro k hProtected
  let atCycle := records.filter fun other => other.cycle = record.cycle
  have same : ∀ other ∈ atCycle, other.writeAt k = record.writeAt k := by
    intro other member
    obtain ⟨otherMem, eq⟩ := List.mem_filter.mp member
    exact congrFun (agree other otherMem record mem (of_decide_eq_true eq)) k
  have total := Constraints.Run.xor_fold_constant (fun other : PortRecord => other.writeAt k)
    (record.writeAt k) atCycle same 0
  have count : atCycle.length % 2 = 1 := odd record mem
  rw [List.foldl_map, ite_eq_left count] at total
  simpa using total.symm.trans (h record.cycle k hProtected)

/-! ## Decoded rows of `Piop/Reduce/Ports` -/

/-- **A decoded straddle record lies in RAM.** Its two words are below $2^a$ for the RAM
exponent $a$ of the geometry. This specializes the Lean contract `Reduce.Ports.Decodes`.
`crates/binary-jolt-verifier/src/stages/reduce/ports/members.rs::PortFamily::plan_bounds` -/
theorem PortRecord.inRam_of_decodes {geometry : PortGeometry} {family : StraddleFamily}
    {reads : PointerReads geometry family} {row : RecordRow family (geometry.shape family)}
    {record : StraddleRecord} (h : Decodes reads row record) :
    (PortRecord.straddle record).InRam (2 ^ geometry.logRamWords) := by
  have := h.baseBound; simp only [PortRecord.InRam, PortRecord.accesses_straddle,
    List.mem_singleton, forall_eq, PortAccess.InRam]; omega

/-- **The increment form of a decoded store row is the addressed increment**. Take the set flag
and any word-bit point. The form $D_h[\ell]$ there is the lift of the record's increment at word
$A + \ell$. This specializes the Lean contract `Reduce.Ports.deltaForm`.
`crates/binary-jolt-verifier/src/stages/reduce/ports/members.rs::PortFamily::plan_write` -/
theorem PortRecord.deltaForm_eq_writeAt {geometry : PortGeometry}
    {reads : PointerReads geometry StraddleFamily.store}
    {row : RecordRow StraddleFamily.store (geometry.shape StraddleFamily.store)}
    {record : StraddleRecord} (h : Decodes reads row record)
    {flag : Fin StraddleFamily.store.flagCount} (set : row.flag flag = true) (lane : Fin 2)
    (bitPoint : Fin 6 → F128) :
    Reduce.Ports.deltaForm (StraddleFamily.store.pair flag) lane bitPoint row =
      Reduce.Ports.wordLift bitPoint
        ((PortRecord.straddle record).writeAt (record.baseWord + lane.val)) := by
  rw [writeAt_straddle_lane]
  exact Reduce.Ports.delta_form_eq_increment _ _ _ _ h flag set lane bitPoint

/-! ## RAM history -/

/-- **The RAM history as a sum**. RAM before cycle `j` is the initial RAM with the native and
port increments of every earlier cycle added.
The RAM value check writes $M_j$ in this form.
`crates/binary-jolt-verifier/src/claims/val_evaluation.rs::RamValEvaluationSymbolic::output_expression` -/
theorem RamHistory.eq_initial_xor {initial : Ram} {native : ℕ → Ram} {records : List PortRecord}
    {ram : ℕ → Ram} (h : RamHistory initial native records ram) (j k : ℕ) :
    ram j k = (List.range j).foldl
      (fun sum cycle => sum ^^^ native cycle k ^^^ portWrite records cycle k) (initial k) := by
  induction j with
  | zero => simp [h.start]
  | succ j ih => rw [h.step, ih, List.range_succ, List.foldl_append]; rfl

/-- **The RAM history of straddle records** is the Lean contract `Piop.Straddle.ramHistory` on a
window of $2^{\log K}$ words. Each cycle adds the increments of its records in cycle order.
`crates/binary-jolt-verifier/src/claims/val_evaluation.rs::RamValEvaluationSymbolic::output_expression` -/
theorem RamHistory.eq_ramHistory {logK : ℕ} {initial : Fin (2 ^ logK) → Word}
    {nativeWrite : ℕ → Fin (2 ^ logK) → Word} {records : List StraddleRecord} {ram : ℕ → Ram}
    (h : RamHistory (Ram.ofFin initial) (fun cycle => Ram.ofFin (nativeWrite cycle))
      (records.map PortRecord.straddle) ram) (cycle : ℕ) (word : Fin (2 ^ logK)) :
    ram cycle word.val = Straddle.ramHistory initial nativeWrite records cycle word := by
  induction cycle with
  | zero => simp [h.start, Ram.ofFin, Straddle.ramHistory]
  | succ cycle ih =>
    rw [h.step, ih, portWrite_straddle, Straddle.ramHistory]
    simp [Ram.ofFin]

end BinaryJoltQed.Piop.Ports
