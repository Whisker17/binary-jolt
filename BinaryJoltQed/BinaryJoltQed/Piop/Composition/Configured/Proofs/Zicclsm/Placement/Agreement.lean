import BinaryJoltQed.Piop.Composition.Configured.Proofs.Zicclsm.Placement
import BinaryJoltQed.Piop.Composition.Proofs.Honest.Comparison
import BinaryJoltQed.Piop.Composition.Proofs.Honest.Writes

/-!
# Interpreting the port checks on arbitrary commitments

Selecting a Boolean record point in the link identity identifies the cycle fields
of each live slot. The RAM comparisons then recover both old words using a history
that counts every store slot with its actual multiplicity.
-/

noncomputable section

namespace BinaryJoltQed.Piop.Composition.Configured.StraddlePlacement

open Interactive Protocol Rv64i Verifier.Transcript Reduce.Ports Memory
open private live_kind link_fields agrees_iff code_identifies from
  BinaryJoltQed.Piop.Reduce.Ports.Proofs.WordProofs
open private select_slot from BinaryJoltQed.Piop.Reduce.Ports.Proofs.DecodeChecks
open private destination_lift increment_lift relative_address from
  BinaryJoltQed.Piop.Composition.Proofs.Honest.Links
open private committed_agrees from BinaryJoltQed.Piop.Composition.Proofs.Honest.Trace
open private accessor_plan lane_slot_index from
  BinaryJoltQed.Piop.Reduce.Ports.Proofs.EndpointSums
open private history_bit head_at_word from
  BinaryJoltQed.Piop.Composition.Proofs.Honest.Comparison
open private storeBit store_bits write_at_slot from
  BinaryJoltQed.Piop.Composition.Proofs.Honest.Writes
open private writer_count_one from BinaryJoltQed.Piop.Reduce.Ports.Proofs.MemoryProofs

variable {geometry : PortGeometry} {family : StraddleFamily}
  {admitted : Verifier.Admitted} {bundle : OracleBundle}
  {view : Reduce.Cycles.TableView admitted bundle}

open Router.Cycles

private theorem linked_draws (phase : Option LinkPhase) (v : Fin (linkDrawCount phase) → F128) :
    ∃ x : LinkedStatement Unit phase, x.links.draws = v := by
  cases phase with
  | none => exact ⟨(), funext fun i => Fin.elim0 i⟩
  | some p => exact ⟨⟨(), v, 0⟩, rfl⟩

private theorem link_space (member : family ∈ occupiedFamilies geometry) :
    linkStart geometry family + 3 + geometry.recordBits family ≤
      linkDrawCount (linkPhase geometry) := by
  cases h : geometry.occupied .load <;> cases k : geometry.occupied .store <;>
    cases family <;>
    simp [linkStart, linkPhase, linkDrawCount, occupiedFamilies, h, k,
      StraddleFamily.load, StraddleFamily.store] at member ⊢
  omega

private theorem realize_link (member : family ∈ occupiedFamilies geometry)
    (s : Vertex (geometry.recordBits family)) (a : Straddle.LinkCoefficients) :
    ∃ x : LinkedStatement Unit (linkPhase geometry),
      coefficients geometry (List.ofFn x.links.draws) family = a ∧
      recordPoint geometry (List.ofFn x.links.draws) family = vertexPoint s := by
  let start := linkStart geometry family
  let draw (i : ℕ) := if i = start then a.kind else if i = start + 1 then a.address else
    if i = start + 2 then a.value else EvalContext.coord (vertexPoint s) (i - (start + 3))
  obtain ⟨x, hx⟩ := linked_draws (linkPhase geometry) (fun i => draw i.val)
  have fits : start + 3 + geometry.recordBits family ≤ linkDrawCount (linkPhase geometry) :=
    link_space member
  have get (i : ℕ) (hi : i < linkDrawCount (linkPhase geometry)) :
      (List.ofFn x.links.draws).getD i 0 = draw i := by
    simp [List.getD, hx, hi]
  refine ⟨x, ?_, ?_⟩
  · unfold coefficients Straddle.LinkCoefficients.ofVector
    change (⟨(List.ofFn x.links.draws).getD (start + 0) 0,
      (List.ofFn x.links.draws).getD (start + 1) 0,
      (List.ofFn x.links.draws).getD (start + 2) 0⟩ : Straddle.LinkCoefficients) = a
    rw [get _ (by omega), get _ (by omega), get _ (by omega)]
    simp [draw]
  · funext i
    change (List.ofFn x.links.draws).getD (start + 3 + i.val) 0 = _
    rw [get _ (by omega)]
    simp [draw, show start + 3 + i.val ≠ start by omega,
      show start + 3 + i.val ≠ start + 1 by omega, show start + 3 + i.val ≠ start + 2 by omega,
      EvalContext.coord]

private theorem realize_word (p : Fin 6 → F128) :
    ∃ x : Input admitted, EvalContext.slice x.slotPoint 0 6 = p := by
  refine ⟨⟨0, fun i => EvalContext.coord p i.val, 0⟩, ?_⟩
  funext i
  simp [EvalContext.slice, EvalContext.coord, show i.val < 17 by omega]

variable (native : Memory.Bytecode.NativeConfiguration admitted)
  (placement : PortPlacement geometry view) (trace : bundle.Data → BitTable admitted)
  (records : bundle.Data → List StraddleRecord) (data : bundle.Data)

private theorem trace_address (j : Fin (2 ^ admitted.logT)) (p : Fin 6 → F128)
    (bound : admitted.logKRam ≤ 61) :
    addressValue admitted.widths p (trace data j) =
      wordLift p (Straddle.linkCycleOf native.configuration
        (Constraints.Run.laneRow native.configuration (trace data) admitted.widths native.pub j)
        (Constraints.Run.laneBase (records data) (trace data) admitted.widths native.pub j)
        (laneParts (trace data) admitted.widths j)).address := by
  rw [relative_address]
  congr 1
  apply BitVec.eq_of_toNat_eq
  rw [BitVec.toNat_ofNat]
  have small := (laneParts_ramIndex_lt (trace data) admitted.widths j).trans_le
    (Nat.pow_le_pow_right (by decide : 0 < 2) bound)
  rw [Nat.mod_eq_of_lt (by omega)]
  exact (ramAddress_toNat
    (Constraints.Run.laneRow native.configuration (trace data) admitted.widths native.pub j)
    (Constraints.Run.laneBase (records data) (trace data) admitted.widths native.pub j) _ 0 small).symm

set_option maxHeartbeats 300000 in
/-- Choosing the slot and then its cycle isolates the linked fields of a single live row. -/
private theorem slot_link
    (selected : BytecodeRowSelected admitted.widths (fieldTable (trace data)))
    (linksOk : ∀ x : Input admitted,
      (nativeRouter (bundle := bundle) geometry native trace records placement.tables x false).familyHolds
        () data)
    (bound : admitted.logKRam ≤ 61)
    (member : family ∈ occupiedFamilies geometry)
    (s : Vertex (geometry.recordBits family)) (r : StraddleRecord)
    (row : Decodes (pointerReads geometry family) (placement.tables data family s) r)
    (j : Fin (2 ^ admitted.logT)) (time : j.val = r.cycle) :
    Straddle.LinkAgrees family (Straddle.linkCycleOf native.configuration
      (Constraints.Run.laneRow native.configuration (trace data) admitted.widths native.pub j)
      (Constraints.Run.laneBase (records data) (trace data) admitted.widths native.pub j)
      (laneParts (trace data) admitted.widths j)) r := by
  apply (link_fields _ _ _).mp
  intro a p
  obtain ⟨x, hx⟩ := realize_word (admitted := admitted) p
  obtain ⟨linked, ha, hs⟩ := realize_link member s a
  have h := linksOk x family member linked
  have kind : (if family = .load then Straddle.Family.load else .store) = family := by
    cases family <;> rfl
  have cycles : geometry.logCycles = admitted.logT :=
    congrArg PortGeometry.logCycles placement.dimensions
  simp only [linkTarget, kind, ha, hs, hx, select_slot] at h
  have tag := variant_fetch native (trace data) selected j
    (Memory.Bytecode.straddleTag native.configuration)
  simp only [mul_assoc, select_slot] at h
  rw [Finset.sum_eq_single_of_mem j (Finset.mem_univ _)] at h
  · rw [selector_live row, cycle_product_at row cycles, ite_eq_left time, one_mul, one_mul,
      record_key_of_decodes _ _ _ _ _ _ row] at h
    dsimp only [links] at h
    rw [hx, destination_lift native (trace data) (records data), increment_lift,
      trace_address native trace records data j p bound, lift_address] at h
    change Tables.fetch admitted.widths (fieldTable (trace data))
      (Memory.Bytecode.straddleRowTable native) j = _ at tag
    rw [tag] at h
    cases family <;> exact h.symm
  · intro k _ ne
    have different : k.val ≠ r.cycle := fun eq => ne (Fin.ext (eq.trans time.symm))
    rw [cycle_product_at row cycles, ite_eq_right different, zero_mul, mul_zero]

private abbrev Slots (g : PortGeometry) :=
  ∀ f, Vertex (g.recordBits f) → Option StraddleRecord

private def familyList (d : Slots geometry) (f : StraddleFamily) :=
  (List.range (2 ^ geometry.recordBits f)).filterMap fun j =>
    (d f (recordVertex (geometry.recordBits f) j)).map StraddleRecord.committed

private def Decoded (tables : PortTables geometry) (d : Slots geometry) :=
  ∀ f, geometry.occupied f = true → TableDecodes (pointerReads geometry f) (tables f) (d f)

private theorem family_store (tables : PortTables geometry) (d : Slots geometry)
    (decode : Decoded tables d) (hf : geometry.occupied family = true)
    (r : StraddleRecord) (hr : r ∈ familyList d family) :
    r.kind.isStore = (family == .store) := by
  obtain ⟨i, _, hi⟩ := List.mem_filterMap.mp hr
  obtain ⟨x, hit, rfl⟩ := Option.map_eq_some_iff.mp hi
  have h := decode family hf (recordVertex (geometry.recordBits family) i)
  rw [hit] at h
  have eq := live_kind h
  unfold StraddleRecord.committed
  split <;> exact eq

private theorem stores_eq (tables : PortTables geometry) (d : Slots geometry)
    (decode : Decoded tables d) :
    (((occupiedFamilies geometry).flatMap (familyList d)).filter fun r => r.kind.isStore) =
      if geometry.occupied .store then familyList d .store else [] := by
  have loads (h : geometry.occupied .load = true) :
      (familyList d .load).filter (fun r => r.kind.isStore) = [] := by
    apply List.filter_eq_nil_iff.mpr
    intro r hr
    rw [family_store tables d decode h r hr]
    decide
  have stores (h : geometry.occupied .store = true) :
      (familyList d .store).filter (fun r => r.kind.isStore) = familyList d .store := by
    apply List.filter_eq_self.mpr
    intro r hr
    exact family_store tables d decode h r hr
  cases l : geometry.occupied .load <;> cases s : geometry.occupied .store <;>
    simp [occupiedFamilies, l, s, loads, stores]

private theorem sum_filter {α : Type} (n : ℕ) (f : ℕ → Option α) (g : α → F128) :
    (((List.range n).filterMap f).map g).sum =
      ∑ i : Fin n, ((f i.val).map g).getD 0 := by
  rw [Fin.sum_univ_eq_sum_range (fun i => ((f i).map g).getD 0)]
  induction n with
  | zero => simp
  | succ n ih =>
    rw [List.range_succ, List.filterMap_append, List.map_append, List.sum_append, ih,
      Finset.sum_range_succ]
    cases h : f n <;> simp [h]

/-- Summing by slot permits gaps and counts repeated stores separately. -/
private theorem writes_eq (d : Slots geometry) (decode : Decoded (placement.tables data) d)
    (order : records data = (occupiedFamilies geometry).flatMap (familyList d)) :
    ∀ k bit j, Read.portWrites (readConfig native) (readHooks native placement) data k bit j =
      Constraints.Run.recordIncrement admitted.widths (records data) k bit j := by
  intro k bit j
  refine Eq.trans ?_ (store_bits (admitted := admitted) (records data) k bit j)
  rw [order, stores_eq _ d decode]
  cases live : geometry.occupied .store with
  | false =>
    have none : Read.writerCount (memoryPlan geometry) = 0 := by
      cases he : geometry.occupied .load <;>
        simp [Read.writerCount, memoryPlan, occupiedFamilies, live, he,
          StraddleFamily.load, StraddleFamily.store]
    simp [Read.portWrites, readHooks, memoryHooks, Finset.sum_const, none]
  | true =>
    have time : geometry.logCycles = admitted.logT :=
      congrArg PortGeometry.logCycles placement.dimensions
    have bitPoint : indexPoint 6 bit.val = Protocol.bits bit := by
      simp only [indexPoint, Nat.mod_eq_of_lt (show bit.val < 2 ^ 6 from bit.isLt)]
      rfl
    simp only [Read.portWrites, readHooks, memoryHooks, Finset.sum_const, Finset.card_univ,
      Fintype.card_fin, writer_count_one live, one_smul, ↓reduceIte, familyList, sum_filter]
    rw [← Equiv.sum_comp finFunctionFinEquiv, writeShare, bitPoint]
    refine Finset.sum_congr rfl fun s _ => ?_
    simp only [vertex_recovered]
    have row := decode .store live s
    cases h : d .store s with
    | none =>
      rw [h] at row
      simp [RecordRow.flagValue, bitValue, row.1]
    | some r =>
      rw [h] at row
      have hs : r.kind.isStore = true := live_kind row
      simp only [Option.map_some, Option.getD_some, StraddleRecord.committed, hs, ↓reduceIte]
      exact write_at_slot row placement.ram time k bit j

/-- The comparison index places the lane in the low bit and the slot in the remaining bits. -/
private theorem old_bit
    (compared : Read.ComparisonsAgree (readConfig native) (readHooks native placement)
      (trace data) data)
    (member : family ∈ occupiedFamilies geometry)
    (slot : Vertex (geometry.recordBits family)) (lane : Fin 2) (bit : Fin 64) :
    let row := placement.tables data family slot
    row.selectorSum * bitValue ((row.oldWord lane).getLsbD bit.val) =
      ∑ k : Fin (2 ^ admitted.logKRam), ∑ j : Fin (2 ^ admitted.logT),
        row.selectorSum * cycleProduct (pointerReads geometry family)
          (indexPoint geometry.logCycles j.val) row *
        headValue (pointerReads geometry family) (indexPoint geometry.logRamWords k.val) lane row *
        Read.portRamVal (readConfig native) (readHooks native placement) (trace data) data k bit j := by
  obtain ⟨n, hn⟩ := List.mem_iff_getElem?.mp member
  have count : Read.accessorCount (memoryPlan geometry) = (occupiedFamilies geometry).length := by
    have all : Read.accessorFamilies (memoryPlan geometry) = memoryPlan geometry := by
      apply List.filter_eq_self.mpr
      intro entry h
      obtain ⟨_, _, rfl⟩ := List.mem_map.mp h
      rfl
    rw [Read.accessorCount, all, memoryPlan, List.length_map]
  let acc : Fin (Read.accessorCount (memoryPlan geometry)) :=
    ⟨n, by rw [count]; exact (List.getElem?_eq_some_iff.mp hn).choose⟩
  obtain ⟨plan, pos, _⟩ := accessor_plan family acc hn
  let index := finFunctionFinEquiv (Fin.cons lane slot : Vertex (geometry.recordBits family + 1))
  have h := compared acc ⟨geometry.recordBits family + 1, 1⟩ (by rw [plan]) index 0 bit
  have selected : (occupiedFamilies geometry).getD acc.val .load = family := by
    simp [List.getD, show acc.val = n from rfl, hn]
  have hidx := lane_slot_index slot lane
  have hslot : index.val / 2 = (finFunctionFinEquiv slot).val := by unfold index; rw [hidx]; omega
  have hlane : (if index.val.testBit 0 then (1 : Fin 2) else 0) = lane := by
    unfold index
    rw [hidx, Nat.testBit_eq_decide_div_mod_eq]
    fin_cases lane <;> simp
  dsimp only [Read.comparedHistoryBit, readHooks, memoryHooks] at h
  rw [pos, selected] at h
  simp only [hslot, hlane, vertex_recovered] at h
  exact h

private theorem slot_old
    (compared : Read.ComparisonsAgree (readConfig native) (readHooks native placement)
      (trace data) data)
    (writes : ∀ k bit j, Read.portWrites (readConfig native) (readHooks native placement)
      data k bit j = Constraints.Run.recordIncrement admitted.widths (records data) k bit j)
    (member : family ∈ occupiedFamilies geometry)
    (s : Vertex (geometry.recordBits family)) (r : StraddleRecord)
    (row : Decodes (pointerReads geometry family) (placement.tables data family s) r)
    (j : Fin (2 ^ admitted.logT)) (time : j.val = r.cycle) (lane : Fin 2) :
    Straddle.oldWord r lane =
      (Constraints.Run.tableState (records data) (trace data) admitted.widths native.pub j).ram
        ⟨(r.baseWord + lane.val) % 2 ^ admitted.logKRam, Nat.mod_lt _ (Nat.two_pow_pos _)⟩ := by
  have cycles : geometry.logCycles = admitted.logT :=
    congrArg PortGeometry.logCycles placement.dimensions
  have inside : r.baseWord + lane.val < 2 ^ admitted.logKRam := by
    rw [← placement.ram]
    have := row.baseBound
    omega
  let k : Fin (2 ^ admitted.logKRam) := ⟨r.baseWord + lane.val, inside⟩
  have same : (⟨(r.baseWord + lane.val) % 2 ^ admitted.logKRam,
      Nat.mod_lt _ (Nat.two_pow_pos _)⟩ : Fin (2 ^ admitted.logKRam)) = k :=
    Fin.ext (Nat.mod_eq_of_lt inside)
  rw [same]
  apply BitVec.eq_of_getLsbD_eq
  intro i hi
  let bit : Fin 64 := ⟨i, hi⟩
  have h := old_bit native placement trace data compared member s lane bit
  dsimp only at h
  rw [old_live row, selector_live row, Finset.sum_eq_single_of_mem k (Finset.mem_univ _)] at h
  · rw [Finset.sum_eq_single_of_mem j (Finset.mem_univ _)] at h
    · rw [cycle_product_at row cycles j, ite_eq_left time,
        head_at_word row lane placement.ram k,
        ite_eq_left (show k.val = r.baseWord + lane.val from rfl), mul_one, mul_one, one_mul,
        one_mul, ← history_bit native placement (trace data) (records data) data writes] at h
      have inj : Function.Injective bitValue := by
        intro x y eq
        cases x <;> cases y <;> simp_all only [bitValue, Bool.false_eq_true, ↓reduceIte,
          zero_ne_one, one_ne_zero]
      exact inj h
    · intro cycle _ other
      have different : cycle.val ≠ r.cycle := fun h => other (Fin.ext (h.trans time.symm))
      rw [cycle_product_at row cycles cycle, ite_eq_right different, mul_zero, zero_mul, zero_mul]
  · intro word _ other
    have different : word.val ≠ r.baseWord + lane.val := fun h => other (Fin.ext h)
    refine Finset.sum_eq_zero fun cycle _ => ?_
    rw [head_at_word row lane placement.ram word, ite_eq_right different, mul_zero, zero_mul]

private theorem width_bound (a : Verifier.Admitted) : a.logKRam ≤ 61 := by
  apply (Nat.pow_le_pow_iff_right (by decide : 1 < 2)).mp
  have fits := a.ramFits
  unfold Verifier.Admitted.logKRam
  omega

private theorem agreement_of_fields {a : ℕ}
    {row : RecordRow family (geometry.shape family)} {r : StraddleRecord}
    (live : Decodes (pointerReads geometry family) row r)
    (config : BinaryJoltQed.Bytecode.Configuration) (state : State (2 ^ a))
    (code : BinaryJoltQed.Bytecode.BytecodeRow) (base : BinaryJoltQed.Bytecode.BaseWords)
    (parts : BinaryJoltQed.Bytecode.SourceParts)
    (ram : geometry.logRamWords = a) (width : a ≤ 61) (small : parts.ramIndex.toNat < 2 ^ a)
    (link : Straddle.LinkAgrees family (Straddle.linkCycleOf config code base parts) r)
    (old : ∀ lane : Fin 2, Straddle.oldWord r lane =
      state.ram ⟨(r.baseWord + lane.val) % 2 ^ a, Nat.mod_lt _ (Nat.two_pow_pos _)⟩) :
    r.committed.Agrees config state code base parts := by
  subst a
  exact committed_agrees ((agrees_iff live config state code base parts width
    (small.trans_le (Nat.pow_le_pow_right (by decide) width))).mpr ⟨link, old⟩)

private theorem slot_in_list (d : Slots geometry)
    (hf : family ∈ occupiedFamilies geometry) {r : StraddleRecord}
    {slot : Vertex (geometry.recordBits family)} (hit : d family slot = some r) :
    r.committed ∈ (occupiedFamilies geometry).flatMap (familyList d) := by
  refine List.mem_flatMap.mpr ⟨family, hf, List.mem_filterMap.mpr
    ⟨_, List.mem_range.mpr (finFunctionFinEquiv slot).isLt, ?_⟩⟩
  rw [vertex_recovered, hit, Option.map_some]

private theorem lift_decode (tables : PortTables geometry)
    (h : ∀ f ∈ occupiedFamilies geometry, ∃ d, TableDecodes (pointerReads geometry f) (tables f) d) :
    ∃ d : Slots geometry, Decoded tables d := by
  have get (f : StraddleFamily) : ∃ d, geometry.occupied f = true →
      TableDecodes (pointerReads geometry f) (tables f) d := by
    cases live : geometry.occupied f with
    | false => exact ⟨fun _ => none, by simp⟩
    | true =>
      obtain ⟨d, hd⟩ := h f (List.mem_filter.mpr ⟨by cases f <;> decide, live⟩)
      exact ⟨d, fun _ => hd⟩
  choose d hd using get
  exact ⟨d, hd⟩

private theorem in_list (d : Slots geometry) (r : StraddleRecord)
    (hr : r ∈ (occupiedFamilies geometry).flatMap (familyList d)) :
    ∃ f ∈ occupiedFamilies geometry, ∃ s x, d f s = some x ∧ x.committed = r := by
  obtain ⟨f, hf, mem⟩ := List.mem_flatMap.mp hr
  obtain ⟨i, _, hi⟩ := List.mem_filterMap.mp mem
  obtain ⟨x, hit, rfl⟩ := Option.map_eq_some_iff.mp hi
  exact ⟨f, hf, _, x, hit, rfl⟩

private theorem agreement (d : Slots geometry) (decode : Decoded (placement.tables data) d)
    (order : records data = (occupiedFamilies geometry).flatMap (familyList d))
    (selected : BytecodeRowSelected admitted.widths (fieldTable (trace data)))
    (linksOk : ∀ x : Input admitted,
      (nativeRouter (bundle := bundle) geometry native trace records placement.tables x false).familyHolds
        () data)
    (compared : Read.ComparisonsAgree (readConfig native) (readHooks native placement)
      (trace data) data) :
    ∀ r ∈ records data, ∃ j : Fin (2 ^ admitted.logT), r.cycle = j.val ∧
      r.Agrees native.configuration
        (Constraints.Run.tableState (records data) (trace data) admitted.widths native.pub j)
        (Constraints.Run.laneRow native.configuration (trace data) admitted.widths native.pub j)
        (Constraints.Run.laneBase (records data) (trace data) admitted.widths native.pub j)
        (laneParts (trace data) admitted.widths j) := by
  intro r hr
  rw [order] at hr
  obtain ⟨f, hf, s, x, hit, rfl⟩ := in_list d r hr
  have row := decode f (List.mem_filter.mp hf).2 s
  rw [hit] at row
  have cycles : geometry.logCycles = admitted.logT :=
    congrArg PortGeometry.logCycles placement.dimensions
  let j : Fin (2 ^ admitted.logT) := ⟨x.cycle, by rw [← cycles]; exact row.cycleBound⟩
  refine ⟨j, by unfold StraddleRecord.committed; split <;> rfl, ?_⟩
  exact agreement_of_fields row _ _ _ _ _ placement.ram (width_bound admitted)
    (laneParts_ramIndex_lt _ _ _)
    (slot_link native placement trace records data selected linksOk (width_bound admitted) hf s x row j rfl)
    (slot_old native placement trace records data compared
      (writes_eq native placement records data d decode order) hf s x row j rfl)

open private Integer.Records.rowVariant_eq from BinaryJoltQed.Piop.Integer.Records.Proofs.Fetch

private theorem load_gate (selected : BytecodeRowSelected admitted.widths (fieldTable (trace data)))
    (j : Fin (2 ^ admitted.logT)) (r : StraddleRecord)
    (kind : (Constraints.Run.laneRow native.configuration (trace data) admitted.widths
      native.pub j).accessKind native.configuration = some r.kind)
    (load : r.kind.isStore = false) :
    Tables.store admitted.widths (fieldTable (trace data)) native.pub j = 0 := by
  obtain ⟨k, fetch⟩ := selected j
  rw [Tables.store, fetch]
  have clear : native.pub.store k = false := by
    cases valid : native.pub.valid k with
    | false => exact (native.encoded.invalid k valid).2.2.2.2.2.1
    | true =>
      obtain ⟨q, v, hv, one, _, _, _, _, store, _⟩ := native.encoded.kinds k valid
      change ∀ q', native.pub.variant k q' = decide (q' = q) at one
      change native.pub.store k = Protocol.Configured.isStore native.configuration v at store
      have found : (List.finRange (2 ^ 6)).find? (native.pub.variant k) = some q := by
        cases h : (List.finRange (2 ^ 6)).find? (native.pub.variant k) with
        | none => exact False.elim (List.find?_eq_none.mp h q (List.mem_finRange q) (by simp [one]))
        | some x =>
          have same := List.find?_some h
          rw [one] at same
          exact congrArg some (of_decide_eq_true same)
      have variant : Memory.Bytecode.rowVariant native k = some v := by
        rw [Integer.Records.rowVariant_eq, found, Option.bind_some, hv]
      let tag := fun o : Option BinaryJoltQed.Bytecode.Variant =>
        bitValue (decide (o = some v))
      have eq := variant_fetch native (trace data) selected j tag
      rw [fetch, variant] at eq
      have picked : (Constraints.Run.laneRow native.configuration (trace data) admitted.widths
          native.pub j).variant = some v := by
        by_contra ne
        simp [tag, bitValue, ne] at eq
      rw [BinaryJoltQed.Bytecode.BytecodeRow.accessKind, picked, Option.bind_some] at kind
      rw [store, Protocol.Configured.isStore, kind]
      cases hr : r.kind <;> rw [hr] at load <;> contradiction
  rw [clear]
  rfl

private theorem no_overlap (d : Slots geometry) (decode : Decoded (placement.tables data) d)
    (order : records data = (occupiedFamilies geometry).flatMap (familyList d))
    (selected : BytecodeRowSelected admitted.widths (fieldTable (trace data)))
    (linksOk : ∀ x : Input admitted,
      (nativeRouter (bundle := bundle) geometry native trace records placement.tables x false).familyHolds
        () data)
    (off : geometry.occupied .store = false) :
    Read.PortReadsDisjoint (readConfig native) (readHooks native placement) (trace data) data := by
  apply honest_disjoint native placement (trace data) (records data) data
  · intro f hf
    refine ⟨d f, decode f (List.mem_filter.mp hf).2, ?_⟩
    intro s r hit
    rw [order]
    exact slot_in_list d hf hit
  · intro j r mem time bit
    rw [order] at mem
    obtain ⟨f, hf, s, x, hit, rfl⟩ := in_list d r mem
    have row := decode f (List.mem_filter.mp hf).2 s
    rw [hit] at row
    have load : x.kind.isStore = false := by
      rw [live_kind row]
      have occ := (List.mem_filter.mp hf).2
      cases f
      · rfl
      · exact (Bool.false_ne_true (off.symm.trans occ)).elim
    have cycle : j.val = x.cycle := by
      unfold StraddleRecord.committed at time
      split at time <;> exact time.symm
    have link := slot_link native placement trace records data selected linksOk
      (width_bound admitted) hf s x row j cycle
    rw [load_gate native trace data selected j x (code_identifies x _ link.code) load, zero_mul]

end BinaryJoltQed.Piop.Composition.Configured.StraddlePlacement
