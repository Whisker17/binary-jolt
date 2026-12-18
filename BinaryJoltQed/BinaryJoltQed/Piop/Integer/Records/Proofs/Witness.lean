import BinaryJoltQed.Piop.Integer.Records.Proofs.Witness.Admission
import BinaryJoltQed.Piop.Integer.Records.Proofs.Witness.Coverage
import BinaryJoltQed.Piop.Integer.Records.Proofs.Witness.Encoder
import BinaryJoltQed.Piop.Integer.Records.Proofs.Witness.Packing
import BinaryJoltQed.Piop.Integer.Records.Proofs.Witness.Ranks
import BinaryJoltQed.Piop.Integer.Records.Proofs.Witness.Trace
import BinaryJoltQed.Piop.Integer.Records.Statements

/-!
# Proofs about the configured M records

## Main definitions

The placement and reads are in `Defs/Admission.lean`, `Defs/Placement.lean` and `Defs/Witness.lean`.

## Main results

* `configured_encoder` supplies the whole-run integer argument.
* `selected_placement_admitted` relates the M rectangles to the joint placement.
* `rd_out_of_advice` identifies the destination word on an authenticated ADVICE row.
* `bridge_holds_of_coverage` transfers the field identities to the decoded pointers.
* `configured_sparse_sources` identifies the sources of the sparse members.
* `configured_integer_records` and `configured_honest_records` relate the checks to the run.
-/

namespace BinaryJoltQed.Piop.Integer.Records

/-- The honest encoder and the record checks instantiate the whole-run integer argument. -/
theorem configured_encoder : ConfiguredEncoder := by
  exact encoder_argument

/-- The chosen suffix satisfies the local checks and leaves every earlier family intact. -/
theorem selected_placement_admitted : SelectedPlacementAdmitted := by
  exact selected_checks

/-- The increment is unmasked on an ADVICE row fetched from the encoded program. -/
theorem rd_out_of_advice : RdOutOfAdvice := by
  exact advice_read

/-- The authenticated sources and coverage give the opcode and parity of the live pointers. -/
theorem bridge_holds_of_coverage : BridgeHoldsOfCoverage := by
  exact coverage_checks

/-- The members read the committed bits on live indices and the public dummy elsewhere. -/
theorem configured_sparse_sources : ConfiguredSparseSources := by
  exact sparse_reads

/-- The checks on the configured witness imply the integer obligation at every cycle. -/
theorem configured_integer_records : ConfiguredIntegerRecords := by
  exact integer_of_checks

open Constraints.Run (mRecordsAt)
open private rank_record rank_none opcode_mem from BinaryJoltQed.Piop.Integer.Records.Proofs.Bridge

/-- The operation-specific lists preserve the order of the records in the execution. -/
private abbrev byOpcode (integer : List Constraints.Run.MRecord) (op : MOpcode) :=
  integer.filter fun r => decide (r.op = op)

/-- Counting a predicate on local indices is the same as filtering the indexed list. -/
private theorem count_indices {α : Type} (xs : List α) (n : ℕ) (size : xs.length = n)
    (pred : ℕ → Bool) (test : α → Bool)
    (read : ∀ i : Fin xs.length, pred i.val = test xs[i]) :
    ((List.range n).filter pred).length = (xs.filter test).length := by
  have eq : (List.range n).map pred = xs.map test := by
    apply List.ext_getElem
    · simp [size]
    · intro i hi bound
      simp only [List.getElem_map, List.getElem_range]
      exact read ⟨i, by simpa using bound⟩
  have count {β : Type} (ys : List β) (f : β → Bool) :
      (ys.filter f).length = ((ys.map f).filter id).length := by
    simp [List.filter_map]
  rw [count _ pred, count _ test, eq]

/-- Summing the opcode counts of the records at one cycle gives its record count. -/
private theorem count_by_opcode (xs : List Constraints.Run.MRecord) :
    (MOpcode.all.map fun op => (byOpcode xs op).length).sum = xs.length := by
  induction xs with
  | nil => simp [byOpcode]
  | cons r xs ih =>
    have step (op : MOpcode) : (byOpcode (r :: xs) op).length =
        (byOpcode xs op).length + if r.op = op then 1 else 0 := by
      by_cases eq : r.op = op <;> simp [byOpcode, eq]
    have nd : MOpcode.all.Nodup := by decide
    simp only [step, List.length_cons]
    rw [← List.sum_toFinset _ nd, Finset.sum_add_distrib, List.sum_toFinset _ nd, ih,
      Finset.sum_ite_eq, ite_eq_left (List.mem_toFinset.mpr (opcode_mem r.op))]

/-- The pointers in a placed list count exactly the records of each cycle. -/
private theorem placed_count (p : RecordPlacement) (w : p.Witness)
    (integer : List Constraints.Run.MRecord) (placed : p.Places w integer)
    (cycle : Fin (2 ^ p.logT)) :
    (MOpcode.all.map fun op =>
      ((List.range (p.counts op)).filter fun i => p.pointer w op i == cycle).length).sum =
      (mRecordsAt integer cycle.val).length := by
  rw [← count_by_opcode]
  apply congrArg List.sum
  apply List.map_congr_left
  intro op _
  obtain ⟨size, reads⟩ := placed op
  rw [count_indices (byOpcode integer op) _ size _ (fun r => r.cycle == cycle.val) (by
    intro i
    rw [(reads i).1]
    rfl)]
  simp only [byOpcode, mRecordsAt, List.filter_filter, Bool.and_comm]

/-- The complete encoder checks the record with its native fields restored. -/
private theorem encoded_record (r : Constraints.Run.MRecord)
    (result : r.rd = Constraints.Run.MOp.eval r.op r.rs1 r.rs2)
    (fields : r.fields = encodeFields r.op r.rs1 r.rs2) : runRecordChecks r := by
  obtain ⟨argument, encoder, holds⟩ := configured_encoder
  have checked := argument.complete r.cycle r.op r.rs1 r.rs2
  rw [encoder, holds, ← result, ← fields] at checked
  exact checked

/-- The live counts fit even when the allocation rounds the total up to a power of two. -/
private theorem live_fit (p : RecordPlacement) (h : p.Admitted) :
    (MOpcode.all.map p.counts).sum ≤ p.ranks := by
  have bound : (MOpcode.all.map p.counts).sum ≤ (MOpcode.all.map p.capacity).sum :=
    List.sum_le_sum fun op _ => h.2.2.2.2.2.2.1.1 op
  dsimp only [RecordPlacement.ranks]
  split
  · exact bound.trans (Nat.le_pow_clog (by decide) _)
  · exact bound

/-- The honest execution has a placement satisfying the bridge, integer and sparse checks. -/
theorem configured_honest_records : ConfiguredHonestRecords := by
  intro f h p cfg initial cycles program window finalState table straddle integer valid runs honest
    counts template
  obtain ⟨admitted, encoded, preservePrefix, _⟩ :=
    selected_placement_admitted p f.admitted f.plan h.1
  have size (op : MOpcode) : (byOpcode integer op).length = p.counts op :=
    (honest_count (p := p) runs honest op).trans (counts op)
  let record := fun op (i : ℕ) => (byOpcode integer op)[i]?.getD
    (⟨0, op, 0, 0, 0, encodeFields op 0 0⟩ : Constraints.Run.MRecord)
  let target := fun op i => Fin.ofNat (2 ^ p.logT) (record op i).cycle
  let word := fun op i => (encodeFields op (record op i).rs1 (record op i).rs2).advice
  obtain ⟨w, preserves, reads, unused⟩ := packed_witness p admitted table template target word
    (fun op i _ => encoded_advice_lt op _ _) p.atRank (live_fit p admitted)
    (rank_record p) (rank_none p) (upper_lookup p admitted)
  obtain ⟨position, selected, trace⟩ :=
    honest_trace p admitted program window finalState table straddle integer valid runs honest
      w template preserves
  have live (op : MOpcode) (i : ℕ) (hi : i < p.counts op) :
      let r := record op i
      let j := p.pointer w op i
      r.cycle = j.val ∧
      p.liveRecord w op i = ⟨r.rs1, r.rs2, r.rd, r.fields.advice, r.fields.position,
        r.fields.zeroDivisor, r.fields.overflow, r.fields.keysDiffer⟩ ∧
      ((p.row w j).variant = some .ADVICE ∧ (p.row w j).imm.toNat = op.index.val) ∧
      MRecordChecks op (p.liveRecord w op i) := by
    intro r j
    have member : r ∈ byOpcode integer op := by
      have bound := hi.trans_eq (size op).symm
      simp only [r, record, List.getElem?_eq_getElem bound, Option.getD_some]
      exact List.getElem_mem ..
    obtain ⟨inList, opcode⟩ := List.mem_filter.mp member
    have same : r.op = op := of_decide_eq_true opcode
    have bound := honest.integerInTrace r inList
    obtain ⟨points, advice, _⟩ := reads op i hi
    have atCycle : r.cycle = j.val := by
      unfold j
      rw [points]
      exact (Nat.mod_eq_of_lt bound).symm
    have inCycle : r ∈ mRecordsAt integer j.val :=
      List.mem_filter.mpr ⟨inList, beq_iff_eq.mpr atCycle⟩
    obtain ⟨active, atRow⟩ := trace j
    have isAdvice := active.mpr (List.ne_nil_of_mem inCycle)
    obtain ⟨_, code, left, right, dest, pos, branch, low, differ, result, fields⟩ :=
      atRow r inCycle
    have write := (rd_out_of_advice p w _ encoded selected j isAdvice).2.trans dest
    have stored : p.advice w op i = r.fields.advice := by
      rw [advice, fields, same]
    have restored : p.liveRecord w op i = ⟨r.rs1, r.rs2, r.rd, r.fields.advice,
        r.fields.position, r.fields.zeroDivisor, r.fields.overflow, r.fields.keysDiffer⟩ := by
      unfold RecordPlacement.liveRecord
      dsimp only
      congr 1
    refine ⟨atCycle, restored, ⟨isAdvice, by rw [code, same]⟩, ?_⟩
    rw [restored, ← same]
    exact encoded_record r result fields
  have placed : p.Places w integer := by
    intro op
    refine ⟨size op, ?_⟩
    intro i
    have bound : i.val < (byOpcode integer op).length := i.isLt
    have step := live op i.val (bound.trans_eq (size op))
    simp only [record, List.getElem?_eq_getElem bound, Option.getD_some] at step
    exact ⟨step.1, step.2.1⟩
  have checks (aux : ℕ → Bool) := (front_checks f h w aux).mpr fun op i hi =>
    (live op i hi).2.2.2
  refine ⟨w, preserves, preservePrefix w template table preserves, placed,
    ⟨⟨position, fun op i hi => ⟨_, (reads op i hi).2.2⟩, unused⟩,
      fun op i hi => (live op i hi).2.2.1, ?_⟩, (checks (fun _ => false)).1,
    fun aux => (checks aux).2⟩
  intro j
  rw [placed_count p w integer placed, (trace j).1]
  by_cases empty : mRecordsAt integer j.val = []
  · simp [empty]
  · obtain ⟨r, mem⟩ := List.exists_mem_of_ne_nil _ empty
    rw [((trace j).2 r mem).1]
    simp

end BinaryJoltQed.Piop.Integer.Records
