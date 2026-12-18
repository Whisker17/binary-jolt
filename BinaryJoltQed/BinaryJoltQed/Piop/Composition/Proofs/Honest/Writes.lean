import BinaryJoltQed.Piop.Composition.Proofs.Honest.Links
import BinaryJoltQed.Piop.Integer.Proofs.Endpoint.Ranks
import BinaryJoltQed.Piop.Reduce.Ports.Proofs.MemoryProofs

/-!
# RAM writes from the honest store table

At a Boolean address and cycle each decoded row contributes precisely the selected
bit of its increment. Summing over the padded slots counts each store once.
-/

noncomputable section

namespace BinaryJoltQed.Piop.Composition

open Interactive Verifier.Transcript Rv64i Reduce.Ports Memory
open private Integer.Endpoints.sumLookup from BinaryJoltQed.Piop.Integer.Proofs.Endpoint.Ranks
open private selected_delta index_weight writer_count_one from
  BinaryJoltQed.Piop.Reduce.Ports.Proofs.MemoryProofs

variable {admitted : Verifier.Admitted} {geometry : PortGeometry}
  {bundle : OracleBundle} {view : Reduce.Cycles.TableView admitted bundle}

/-- The bit contributed by a single record at the queried cycle and RAM word. -/
private def storeBit {K T : ℕ} (word : Fin K) (bit : Fin 64) (cycle : Fin T)
    (record : StraddleRecord) : F128 :=
  if record.cycle = cycle.val then Protocol.Tables.ofBool ((record.delta word).getLsbD bit.val)
  else 0

/-- Filtering out loads preserves the increment because both of their lanes write zero. -/
private theorem store_bits (records : List StraddleRecord)
    (word : Fin (2 ^ admitted.logKRam)) (bit : Fin 64) (cycle : Fin (2 ^ admitted.logT)) :
    ((records.filter fun r => r.kind.isStore).map (storeBit word bit cycle)).sum =
      Constraints.Run.recordIncrement admitted.widths records word bit cycle := by
  unfold Constraints.Run.recordIncrement StraddleRecord.recordsAt
  induction records with
  | nil => rfl
  | cons r rest ih =>
    by_cases time : r.cycle = cycle.val <;> cases store : r.kind.isStore <;>
      simp only [List.filter_cons, beq_iff_eq, time, store, Bool.false_eq_true, ↓reduceIte,
        List.map_cons, List.sum_cons, ih]
    all_goals
      simp [storeBit, time, StraddleRecord.delta,
        StraddleRecord.applyIncrements, StraddleRecord.increment, store, Protocol.Tables.ofBool]

/-- At a Boolean address the two head masks select the two cases of the machine delta. -/
private theorem write_at_slot {row : RecordRow .store (geometry.shape .store)}
    {record : StraddleRecord} (decoded : Decodes (pointerReads geometry .store) row record)
    {a t : ℕ} (ram : geometry.logRamWords = a) (time : geometry.logCycles = t)
    (word : Fin (2 ^ a)) (bit : Fin 64) (cycle : Fin (2 ^ t)) :
    (∑ lane : Fin 2, ∑ flag, row.flagValue flag *
      deltaForm (StraddleFamily.store.pair flag) lane (Protocol.bits bit) row *
      cycleProduct (pointerReads geometry .store) (indexPoint geometry.logCycles cycle.val) row *
      headValue (pointerReads geometry .store) (indexPoint geometry.logRamWords word.val) lane row) =
      storeBit word bit cycle record := by
  subst a
  have mask (lane : Fin 2) :
      headValue (pointerReads geometry .store) (indexPoint geometry.logRamWords word.val) lane row =
        if word.val = record.baseWord + lane.val then 1 else 0 := by
    rw [(pointer_reads_of_decodes _ _ _ _ _ decoded).2.2]
    exact index_weight word.isLt (by have := decoded.baseBound; omega)
  simp only [← Finset.sum_mul, selected_delta delta_form_eq_increment selector_live decoded,
    cycle_product_at decoded time cycle, mask, wordLift, Protocol.lift_bits]
  rw [Fin.sum_univ_two]
  by_cases atCycle : cycle.val = record.cycle
  case neg => simp [storeBit, atCycle, Ne.symm atCycle]
  by_cases low : word.val = record.baseWord
  · simp [storeBit, StraddleRecord.delta, StraddleRecord.applyIncrements, Protocol.Tables.ofBool,
      low, atCycle]
  · by_cases high : word.val = record.baseWord + 1 <;>
      simp [storeBit, StraddleRecord.delta, StraddleRecord.applyIncrements, Protocol.Tables.ofBool,
        low, high, atCycle]

/-- Summing the active slots of the store table removes exactly the zero padding. -/
private theorem write_share_eq (tables : PortTables geometry) (stores : List StraddleRecord)
    (fits : stores.length ≤ 2 ^ geometry.recordBits .store)
    (decode : TableDecodes (pointerReads geometry .store) (tables .store)
      (fun slot => stores[vertexIndex slot]?))
    {a t : ℕ} (ram : geometry.logRamWords = a) (time : geometry.logCycles = t)
    (word : Fin (2 ^ a)) (bit : Fin 64) (cycle : Fin (2 ^ t)) :
    writeShare (pointerReads geometry .store) (tables .store)
      (indexPoint geometry.logRamWords word.val) (indexPoint 6 bit.val)
      (indexPoint geometry.logCycles cycle.val) = (stores.map (storeBit word bit cycle)).sum := by
  have bitPoint : indexPoint 6 bit.val = Protocol.bits bit := by
    simp only [indexPoint, Nat.mod_eq_of_lt (show bit.val < 2 ^ 6 from bit.isLt)]
    rfl
  rw [← Integer.Endpoints.sumLookup stores _ _ fits, ← Equiv.sum_comp finFunctionFinEquiv,
    writeShare, bitPoint]
  refine Finset.sum_congr rfl fun slot _ => ?_
  change _ = (stores[vertexIndex slot]?.map (storeBit word bit cycle)).getD 0
  have row := decode slot
  dsimp only at row
  cases hit : stores[vertexIndex slot]? with
  | none =>
    rw [hit] at row
    simp [RecordRow.flagValue, bitValue, row.1]
  | some record =>
    rw [hit] at row
    exact write_at_slot row ram time word bit cycle

/-- The configured port writes give the machine increment for any ordering of the stores. -/
theorem port_writes_eq (native : Memory.Bytecode.NativeConfiguration admitted)
    (placement : PortPlacement geometry view) (data : bundle.Data)
    (records stores : List StraddleRecord)
    (order : stores.Perm (records.filter fun r => r.kind.isStore))
    (absent : geometry.occupied .store = false → stores = [])
    (decode : geometry.occupied .store = true →
      stores.length ≤ 2 ^ geometry.recordBits .store ∧
      TableDecodes (pointerReads geometry .store) (placement.tables data .store)
        (fun slot => stores[vertexIndex slot]?)) :
    ∀ k bit j, Read.portWrites (readConfig native) (readHooks native placement) data k bit j =
      Constraints.Run.recordIncrement admitted.widths records k bit j := by
  intro k bit j
  have target := (order.map (storeBit k bit j)).sum_eq.trans
    (store_bits (admitted := admitted) records k bit j)
  refine Eq.trans ?_ target
  cases live : geometry.occupied .store with
  | false =>
    have none : Read.writerCount (memoryPlan geometry) = 0 := by
      cases he : geometry.occupied .load <;>
        simp [Read.writerCount, memoryPlan, occupiedFamilies, live, he,
          StraddleFamily.load, StraddleFamily.store]
    simp [Read.portWrites, readHooks, memoryHooks, Finset.sum_const, none, absent live]
  | true =>
    obtain ⟨fits, rows⟩ := decode live
    have time : geometry.logCycles = admitted.logT :=
      congrArg PortGeometry.logCycles placement.dimensions
    simp only [Read.portWrites, readHooks, memoryHooks, Finset.sum_const, Finset.card_univ,
      Fintype.card_fin, writer_count_one live, one_smul]
    exact write_share_eq (placement.tables data) stores fits rows placement.ram time k bit j

end BinaryJoltQed.Piop.Composition
