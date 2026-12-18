import BinaryJoltQed.Constraints.Run.Proofs.Statements
import BinaryJoltQed.Piop.Composition.Defs.Memory
import BinaryJoltQed.Piop.Composition.Proofs.Honest.Links
import BinaryJoltQed.Piop.Memory.Read.Defs.PortLanguages
import BinaryJoltQed.Piop.Reduce.Ports.Proofs.EndpointSums

/-!
# Honest comparisons with RAM

A live slot selects the cycle of its record and the address of one of its two old words.
The history at this point includes all earlier port increments. At cycles with nonzero
native increments every live slot has zero cycle weight.
-/

namespace BinaryJoltQed.Piop.Composition

open Interactive Protocol Rv64i Verifier.Transcript Reduce.Ports Memory
open private accessor_plan access_table from BinaryJoltQed.Piop.Reduce.Ports.Proofs.EndpointSums

variable {admitted : Verifier.Admitted} {geometry : PortGeometry} {bundle : OracleBundle}
  {view : Reduce.Cycles.TableView admitted bundle}
  (native : Memory.Bytecode.NativeConfiguration admitted) (placement : PortPlacement geometry view)
  (trace : BitTable admitted) (records : List StraddleRecord) (data : bundle.Data)

/-- Every accessor in the memory plan comes from an occupied family. -/
private theorem accessor_occupied (accessor : Fin (Read.accessorCount (memoryPlan geometry))) :
    ∃ family, (occupiedFamilies geometry)[accessor.val]? = some family := by
  have bound : accessor.val < (occupiedFamilies geometry).length := by
    refine accessor.isLt.trans_le ?_
    unfold Read.accessorCount Read.accessorFamilies
    exact (List.length_filter_le _ _).trans (by simp [memoryPlan])
  exact ⟨_, List.getElem?_eq_getElem bound⟩

/-- At a Boolean address the lane reads exactly the corresponding word of the pair. -/
private theorem head_at_word {family : StraddleFamily} {row : RecordRow family (geometry.shape family)}
    {r : StraddleRecord} (decoded : Decodes (pointerReads geometry family) row r)
    (lane : Fin 2) {n : ℕ} (ram : geometry.logRamWords = n) (k : Fin (2 ^ n)) :
    headValue (pointerReads geometry family) (indexPoint geometry.logRamWords k.val) lane row =
      if k.val = r.baseWord + lane.val then 1 else 0 := by
  subst n
  have bound : r.baseWord + lane.val < 2 ^ geometry.logRamWords := by
    have := decoded.baseBound
    omega
  rw [(pointer_reads_of_decodes _ _ _ _ _ decoded).2.2]
  simp only [equalityWeight, indexPoint, Protocol.eq_bits, Fin.ext_iff,
    Nat.mod_eq_of_lt k.isLt, Nat.mod_eq_of_lt bound]

/-- The bit embedding preserves the history including all earlier record increments. -/
private theorem history_bit (writes : ∀ k bit j,
    Read.portWrites (readConfig native) (readHooks native placement) data k bit j =
      Constraints.Run.recordIncrement admitted.widths records k bit j)
    (k : Fin (2 ^ admitted.logKRam)) (bit : Fin 64) (j : Fin (2 ^ admitted.logT)) :
    bitValue (((Constraints.Run.tableState records trace admitted.widths native.pub j).ram k).getLsbD
      bit.val) = Read.portRamVal (readConfig native) (readHooks native placement) trace data k bit j := by
  let f := fun i => Constraints.Run.ramVal admitted.widths (boolTable trace) records native.pub k i j
  have embed : fieldTable trace = Tables.mapTable Tables.bitHom (boolTable trace) :=
    Tables.embed_eq_mapTable _
  unfold Read.portRamVal
  have increments := funext (writes k bit)
  erw [increments]
  change (Tables.ofBool ((wordOf f).getLsbD bit.val) : F128) =
    Constraints.Run.ramVal admitted.widths (fieldTable trace) records native.pub k bit j
  rw [← Tables.map_ofBool (Tables.bitHom : ZMod 2 →+* F128), Routes.ofBool_getLsbD_wordOf]
  simp only [f, embed, Constraints.Run.ramVal, map_sum, map_add, map_mul, Tables.ramVal_map,
    Tables.map_indicator, Constraints.Run.recordIncrement_eq F128,
    Constraints.Run.recordIncrement_eq (ZMod 2), Tables.map_ofBool]

/-- A decoded slot contributes its selected old bit, and an unused slot contributes zero. -/
private theorem slot_compared (ports : PortRecords (placement.tables data) records)
    (valid : Constraints.Run.StraddleRecordsHold native.configuration admitted.widths
      (fieldTable trace) records native.pub)
    (writes : ∀ k bit j, Read.portWrites (readConfig native) (readHooks native placement)
      data k bit j = Constraints.Run.recordIncrement admitted.widths records k bit j)
    (family : StraddleFamily) (occupied : family ∈ occupiedFamilies geometry)
    (slot : Vertex (geometry.recordBits family)) (lane : Fin 2) (bit : Fin 64) :
    let row := placement.tables data family slot
    row.selectorSum * bitValue ((row.oldWord lane).getLsbD bit.val) =
      ∑ k : Fin (2 ^ admitted.logKRam), ∑ j : Fin (2 ^ admitted.logT),
        row.selectorSum * cycleProduct (pointerReads geometry family)
          (indexPoint geometry.logCycles j.val) row *
        headValue (pointerReads geometry family) (indexPoint geometry.logRamWords k.val) lane row *
        Read.portRamVal (readConfig native) (readHooks native placement) trace data k bit j := by
  dsimp only
  obtain ⟨decoded, table, present⟩ := ports family occupied
  specialize table slot
  cases atSlot : decoded slot with
  | none =>
    rw [atSlot] at table
    simp [RecordRow.selectorSum, RecordRow.flagValue, table.1, bitValue]
  | some r =>
    rw [atSlot] at table
    obtain ⟨bound, agree⟩ := record_agrees native trace records valid r (present slot r atSlot)
    dsimp only at agree
    have time : geometry.logCycles = admitted.logT :=
      congrArg PortGeometry.logCycles placement.dimensions
    let j : Fin (2 ^ admitted.logT) := ⟨r.cycle, bound⟩
    have inside : r.baseWord + lane.val < 2 ^ admitted.logKRam := by
      have high : r.baseWord + 1 < 2 ^ admitted.logKRam := agree.inside
      omega
    let k : Fin (2 ^ admitted.logKRam) := ⟨r.baseWord + lane.val, inside⟩
    have old : Straddle.oldWord r lane =
        (Constraints.Run.tableState records trace admitted.widths native.pub j).ram k := by
      dsimp only [k]
      fin_cases lane
      · exact agree.oldLow
      · exact agree.oldHigh
    rw [old_live table, old, selector_live table, Finset.sum_eq_single k]
    · rw [Finset.sum_eq_single j]
      · rw [cycle_product_at table time j, ite_eq_left (show j.val = r.cycle from rfl),
          head_at_word table lane placement.ram k,
          ite_eq_left (show k.val = r.baseWord + lane.val from rfl), mul_one, mul_one]
        exact congrArg ((1 : F128) * ·) (history_bit native placement trace records data writes k bit j)
      · intro cycle _ other
        have different : cycle.val ≠ r.cycle := fun h => other (Fin.ext h)
        rw [cycle_product_at table time cycle, ite_eq_right different, mul_zero, zero_mul, zero_mul]
      · simp
    · intro word _ other
      have different : word.val ≠ r.baseWord + lane.val := fun h => other (Fin.ext h)
      refine Finset.sum_eq_zero fun cycle _ => ?_
      rw [head_at_word table lane placement.ram word, ite_eq_right different, mul_zero, zero_mul]
    · simp

/-- The honest comparison target is the selected bit of the same RAM history. -/
theorem honest_comparisons (ports : PortRecords (placement.tables data) records)
    (valid : Constraints.Run.StraddleRecordsHold native.configuration admitted.widths
      (fieldTable trace) records native.pub)
    (writes : ∀ k bit j, Read.portWrites (readConfig native) (readHooks native placement)
      data k bit j = Constraints.Run.recordIncrement admitted.widths records k bit j) :
    Read.ComparisonsAgree (readConfig native) (readHooks native placement) trace data := by
  intro accessor shape _ index port bit
  obtain ⟨family, found⟩ := accessor_occupied accessor
  have position := (accessor_plan family accessor found).2.1
  have selected : (occupiedFamilies geometry).getD accessor.val .load = family := by
    simp [List.getD, found]
  dsimp only [Read.comparedHistoryBit, readHooks, memoryHooks]
  rw [position, selected]
  exact slot_compared native placement trace records data ports valid writes family
    (List.mem_of_getElem? found) (recordVertex _ (index.val / 2))
    (if index.val.testBit 0 then 1 else 0) bit

/-- Every live port read is supported on a cycle with zero native store increment. -/
theorem honest_disjoint (ports : PortRecords (placement.tables data) records)
    (disjoint : ∀ j : Fin (2 ^ admitted.logT), ∀ r ∈ records, r.cycle = j.val → ∀ bit,
      Tables.store admitted.widths (fieldTable trace) native.pub j *
        Tables.incTable (fieldTable trace) bit j = 0) :
    Read.PortReadsDisjoint (readConfig native) (readHooks native placement) trace data := by
  intro draws accessor
  obtain ⟨family, found⟩ := accessor_occupied accessor
  change ∀ (k : Fin (2 ^ admitted.logKRam)) (bit : Fin 64) (cycle : Fin (2 ^ admitted.logT)),
    (memoryHooks placement).readTable draws accessor data k cycle *
      (Tables.store admitted.widths (fieldTable trace) native.pub cycle *
        Tables.incTable (fieldTable trace) bit cycle) = 0
  intro k bit cycle
  by_cases zero : Tables.store admitted.widths (fieldTable trace) native.pub cycle *
      Tables.incTable (fieldTable trace) bit cycle = 0
  · rw [zero, mul_zero]
  apply mul_eq_zero_of_left
  rw [access_table placement data family draws accessor found]
  obtain ⟨decoded, table, present⟩ := ports family (List.mem_of_getElem? found)
  unfold accessTable
  refine Finset.sum_eq_zero fun slot _ => ?_
  specialize table slot
  cases atSlot : decoded slot with
  | none =>
    rw [atSlot] at table
    simp [RecordRow.selectorSum, RecordRow.flagValue, table.1, bitValue]
  | some r =>
    rw [atSlot] at table
    have different : cycle.val ≠ r.cycle := by
      intro same
      apply zero
      refine disjoint cycle r.committed (present slot r atSlot) ?_ bit
      unfold StraddleRecord.committed
      split <;> exact same.symm
    have time : geometry.logCycles = admitted.logT :=
      congrArg PortGeometry.logCycles placement.dimensions
    simp [cycle_product_at table time cycle, different]

end BinaryJoltQed.Piop.Composition
