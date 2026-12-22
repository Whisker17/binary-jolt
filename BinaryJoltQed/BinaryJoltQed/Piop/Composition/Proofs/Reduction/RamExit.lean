import BinaryJoltQed.Piop.Composition.Proofs.Reduction.Memory
import BinaryJoltQed.Piop.Composition.Proofs.Reduction.Native
import BinaryJoltQed.Piop.Composition.Proofs.Reduction.PlacedRoutes
import BinaryJoltQed.Piop.Composition.Proofs.Reduction.RegisteredCharges
import BinaryJoltQed.Piop.Composition.Proofs.Reduction.StagedBind
import BinaryJoltQed.Piop.Composition.Proofs.Reduction.TransportedMemory
import BinaryJoltQed.Piop.Ports.Proofs.Run.Reconstruct

/-!
# The occupied slot RAM exit from the universal read

The selected RAM products stay on records. Each lane multiplies two extensions at
the same bit point, with the slot coefficient applied once. The scan uses the
native write and all committed store increments strictly before the read cycle.
No condition on the trace residual or the later crossing draws is needed.
-/

noncomputable section

namespace BinaryJoltQed.Piop.Composition.Epoch1.CrossingRegistration

open Interactive Interaction Verifier Verifier.Transcript Router.Cycles
open Integer.Bridge (JoinHost)
open Integer.Bridge.JoinHost (CrossingInput)
open Router.Slots.Virtual
open VirtualOperands (Weight routedSum)
open Reduce.Cycles (TableView)
open Reduce.Ports (PortGeometry occupiedFamilies)
open Reduce.Ports.Epoch1 (Geometry liveRecords liveRecords_bounds)
open Memory.Read (ReadConfig ReadBits readFieldTable portRamVal VirtualReadsHold)
open Memory.Read.Epoch1
open Ports.Epoch1 (CommittedRecord history portWrite cycleWrite)
open Constraints.Run.Epoch1 (nativeWrite scanWrite scanWord crossingPort)
open private Reduce.Ports.Epoch1.live_length Reduce.Ports.Epoch1.live_get
  Reduce.Ports.Epoch1.singleAccess from BinaryJoltQed.Piop.Reduce.Ports.Proofs.Epoch1.Memory
open private Memory.Read.Epoch1.charP_of_two from
  BinaryJoltQed.Piop.Memory.Read.Proofs.Epoch1.Records
open private Native.crossing_shape from BinaryJoltQed.Piop.Composition.Proofs.Reduction.NativeJoin
open private paired from BinaryJoltQed.Piop.Composition.Proofs.Reduction.RegisteredCharges
open private field_at from BinaryJoltQed.Piop.Composition.Proofs.Reduction.TransportedMemory
open private Placed.entry_sample from BinaryJoltQed.Piop.Composition.Proofs.Reduction.PlacedRoutes
open private virtual_projection from BinaryJoltQed.Piop.Composition.Proofs.Reduction.EvaluatedSlot

variable {B : OracleBundle} {a : Admitted} {o : ConfiguredOracles a}
  {view : TableView a o.bundle} {p : Placement view}

section History

open Constraints.Run (storesAt incWord incWord_eq)

private theorem native_history (cfg : ReadConfig) (bits : ReadBits cfg)
    (hot : ∀ j, ∀ c ∈ Protocol.Layout.bytecodeChunks cfg.widths ++ Protocol.Layout.ramChunks cfg.widths,
      Protocol.Tables.OneHot (bits j) c.1 c.2)
    (k : Fin (2 ^ cfg.logKRam)) (z : Fin 64) (j : Fin (2 ^ cfg.logT)) :
    Protocol.Tables.ramVal cfg.widths (readFieldTable bits) cfg.pub k z j =
      Straddle.wordBits (history (Ports.Ram.ofFin cfg.pub.initialRam)
        (nativeWrite bits cfg.widths cfg.pub) j.val k.val) z.val := by
  have : CharP F128 2 := Memory.Read.Epoch1.charP_of_two CharTwo.add_self_eq_zero
  rw [Protocol.Tables.ramVal, Ports.Epoch1.wordBits_history,
    ← Exec.sum_lt_eq_range (fun l =>
      (Straddle.wordBits (nativeWrite bits cfg.widths cfg.pub l k.val) z.val : F128)) j]
  refine congrArg₂ (· + ·) ?_ (Finset.sum_congr rfl fun l _ => ?_)
  · rewrite [Ports.Ram.ofFin, dite_eq_left k.isLt]
    rfl
  · obtain ⟨hk, fetch⟩ := Protocol.bytecodeRowSelected_bytecodeIndex (R := F128)
      cfg.widths bits l (fun c hc => hot l c (List.mem_append_left _ hc))
    have store : Protocol.Tables.store cfg.widths (readFieldTable bits) cfg.pub l =
        Protocol.Tables.ofBool (cfg.pub.store ⟨_, hk⟩) :=
      fetch (fun i => Protocol.Tables.ofBool (cfg.pub.store i))
    have inc : Protocol.Tables.incTable (readFieldTable bits) z l =
        Protocol.Tables.wordBit (incWord bits l) z := by
      rw [incWord_eq bits cfg.widths, Protocol.laneParts, Protocol.Tables.wordBit,
        Protocol.getLsbD_boolWord]
      exact Protocol.Tables.column_ofBool bits l _
    have sel : Protocol.Tables.ramRa cfg.widths (readFieldTable bits) k l =
        if k.val = Protocol.Layout.ramIndex cfg.widths (bits l) then 1 else 0 :=
      Protocol.Tables.ramRa_oneHot cfg.widths bits l
        (fun c hc => hot l c (List.mem_append_right _ hc)) k
    rw [sel, store, inc, nativeWrite, dite_eq_left l.isLt]
    simp only [storesAt, dite_eq_left hk]
    by_cases he : k.val = Protocol.Layout.ramIndex cfg.widths (bits l) <;>
      cases cfg.pub.store ⟨_, hk⟩ <;>
      simp [he, Protocol.Tables.wordBit, Protocol.Tables.ofBool, Straddle.wordBits,
        Straddle.boolF, show Protocol.Layout.ramIndex cfg.widths (bits l) = k.val ↔
          k.val = Protocol.Layout.ramIndex cfg.widths (bits l) from eq_comm]

private theorem ignore_loads (loads stores : List CommittedRecord) (j k : ℕ)
    (zero : ∀ r ∈ loads, r.writeAt k = 0) :
    portWrite (loads ++ stores) j k = portWrite stores j k := by
  induction loads with
  | nil => rfl
  | cons r rs ih =>
    have tail := ih (fun x hx => zero x (List.mem_cons_of_mem _ hx))
    by_cases same : r.cycle = j <;>
      simpa [portWrite, List.filter_cons, same, zero r List.mem_cons_self] using tail

private theorem writer_list (g : PortGeometry) (rs : List CommittedRecord)
    (absent : g.occupied .store = false → rs = []) :
    (List.ofFn fun _ : Fin (Memory.Read.writerCount (readPlan g).toPortPlan) => rs).flatten =
      rs := by
  simp only [readPlan, occupiedFamilies, List.filter_cons, List.filter_nil]
  cases g.occupied .load <;> cases hs : g.occupied .store <;>
    first | exact (absent hs).symm | change [rs].flatten = rs; simp

private theorem scan_matches (plan : Native o p) (d : o.bundle.Data)
    (s : MemorySources o.bundle) (same : s.records = plan.source.records)
    (hot : ∀ j, ∀ c ∈ Protocol.Layout.bytecodeChunks a.widths ++ Protocol.Layout.ramChunks a.widths,
      Protocol.Tables.OneHot (plan.trace d j) c.1 c.2)
    (k : Fin (2 ^ a.logKRam)) (z : Fin 64) (j : Fin (2 ^ a.logT)) :
    portRamVal (readConfig plan.program)
      (readHooks (geometry := portGeometry p.frame) plan.program s) (plan.trace d) d k z j =
      Straddle.wordBits (scanWord (plan.trace d) a.widths (plan.rows d) plan.program.pub
        j.val k.val) z.val := by
  let g := portGeometry p.frame
  have writers : allWrites (fun (_ : Fin (Memory.Read.writerCount (readPlan g).toPortPlan))
      data => s.records .store data) d = plan.source.records .store d := by
    rw [same, allWrites]
    apply writer_list g (plan.source.records .store d)
    intro absent
    have noRanks : p.frame.ranks .store = 0 := by
      simpa [g, portGeometry] using absent
    have empty := p.frame.census_live_le_ranks .store
    rw [noRanks] at empty
    apply List.eq_nil_of_length_eq_zero
    rw [plan.source.records_eq d, Reduce.Ports.Epoch1.live_length]
    exact Nat.eq_zero_of_le_zero empty
  have writes (l w : ℕ) :
      portWrite ((plan.rows d).map crossingPort) l w =
        portWrite (plan.source.records .store d) l w := by
    rw [Native.rows, List.map_append]
    refine ignore_loads _ _ _ _ ?_
    intro r hr
    obtain ⟨row, hm, rfl⟩ := List.mem_map.mp hr
    obtain ⟨rank, _, found⟩ := List.mem_filterMap.mp hm
    obtain ⟨⟨flag, _⟩, _, rfl⟩ := Option.map_eq_some_iff.mp found
    have loads : ∀ pair ∈ Straddle.Family.load.pairs, pair.kind.isStore = false := by decide
    rw [crossingPort, CommittedRecord.writeAt_ofCrossing]
    simp [loads (Straddle.Family.load.pair flag) (List.get_mem _ _)]
  refine (portRamVal_history (config := readConfig plan.program) (oracle := o.bundle)
    CharTwo.add_self_eq_zero (readPlan g) (fun i data => s.reads (readerFamily g i) data)
    (fun _ data => s.records .store data) (plan.trace d) d _ _
    (native_history (readConfig plan.program) (plan.trace d) hot) k z j).trans ?_
  rw [writers]
  have prefixEq := Ports.Epoch1.history_congr (Ports.Ram.ofFin plan.program.pub.initialRam)
    (cycleWrite (nativeWrite (plan.trace d) a.widths plan.program.pub)
      (plan.source.records .store d))
    (scanWrite (plan.trace d) a.widths (plan.rows d) plan.program.pub) j.val
    (fun l hl w => by
      simp only [scanWrite, ite_eq_left (lt_trans hl j.isLt), cycleWrite, writes])
  exact congrArg (fun ram => (Straddle.wordBits (ram k.val) z.val : F128)) prefixEq

/-- The native read uses the very same strict prefix as the two record lanes.
The only address assumptions are one-hot bytecode and RAM chunks on sheet zero.
`crates/binary-jolt-verifier/src/claims/val_evaluation.rs::RamValEvaluationSymbolic::output_expression` -/
theorem slot_ram_read (plan : Native o p) (y : CycleResult plan.host plan.source.links p)
    (d : o.bundle.Data)
    (hot : ∀ j, ∀ c ∈ Protocol.Layout.bytecodeChunks a.widths ++ Protocol.Layout.ramChunks a.widths,
      Protocol.Tables.OneHot (plan.trace d j) c.1 c.2)
    (z : Fin 64) (j : Fin (2 ^ a.logT)) :
    Memory.Read.portRamRead (readConfig plan.program)
      (readHooks (geometry := portGeometry p.frame) plan.program
        ((Crossings.fromRouter y.after).sources plan.source.records)) (plan.trace d) d z j =
      Straddle.wordBits (Constraints.Run.Epoch1.scanRead (plan.trace d) a.widths (plan.rows d)
        plan.program.pub j) z.val := by
  have : CharP F128 2 := Memory.Read.Epoch1.charP_of_two CharTwo.add_self_eq_zero
  obtain ⟨hk, sel⟩ := Protocol.ramWordSelected_ramIndex (R := F128) a.widths (plan.trace d) j
    (fun c hc => hot j c (List.mem_append_right _ hc))
  let s := (Crossings.fromRouter y.after).sources plan.source.records
  let hooks := readHooks (geometry := portGeometry p.frame) plan.program s
  change (∑ k, Protocol.Tables.ramRa a.widths (readFieldTable (plan.trace d)) k j *
    portRamVal (readConfig plan.program) hooks (plan.trace d) d k z j) = _
  change ∀ k, Protocol.Tables.ramRa a.widths (readFieldTable (plan.trace d)) k j = _ at sel
  simp only [sel, ite_mul, one_mul, zero_mul, Finset.sum_ite_eq', Finset.mem_univ, ↓reduceIte,
    Constraints.Run.Epoch1.scanRead, dite_eq_left hk]
  exact scan_matches plan d s rfl hot _ z j

end History

section Lanes

private theorem word_eval (x : Fin 6 → F128) (w : BitVec 64) (b : F128) :
    (∑ z ∈ Finset.range 64, b * pointWeight x z * Straddle.wordBits w z) =
      b * ∑ z : Fin (2 ^ 6), Integer.cubeWeight x z.val * Straddle.wordBits w z.val := by
  rw [Finset.sum_range, Finset.mul_sum]
  refine Finset.sum_congr rfl fun z _ => ?_
  have eq : pointWeight x z.val = Integer.cubeWeight x z.val := by
    rw [pointWeight, dite_eq_left (show z.val < 2 ^ 6 from z.isLt)]
    exact Reduce.Ports.Epoch1.weight_bits x z
  rw [eq, mul_assoc]

private theorem memory_ranks (g : Geometry) (f : Straddle.Family)
    (row : ℕ → Straddle.Projected) (ram : ℕ → Ports.Ram) (x : Fin 6 → F128)
    (low high : ℕ → F128) :
    (crossingReads (liveRecords g f row) low high).memoryPart ram x =
      ∑ i ∈ Finset.range (g.live f),
        (low i * (∑ z : Fin (2 ^ 6), Integer.cubeWeight x z.val *
            Straddle.wordBits (ram (row i).cycle (row i).baseWord) z.val) +
         high i * (∑ z : Fin (2 ^ 6), Integer.cubeWeight x z.val *
            Straddle.wordBits (ram (row i).cycle ((row i).baseWord + 1)) z.val)) := by
  rw [FamilyReads.memoryPart, Ports.Epoch1.readSum]
  dsimp only [crossingReads]
  rw [Ports.Epoch1.laneSum, Finset.sum_range]
  refine Fintype.sum_equiv (finCongr (Reduce.Ports.Epoch1.live_length g f row)) _ _ fun i => ?_
  simp only [finCongr_apply, Fin.val_cast]
  let contribution (r : CommittedRecord) :=
    ∑ p : Fin r.accesses.length, ∑ l ∈ Finset.range r.accesses[p].words,
      ∑ z ∈ Finset.range 64,
        laneWeights x (crossingReads (liveRecords g f row) low high).memoryWeight i p l z *
          Straddle.wordBits (r.accesses[p].readBefore ram r.cycle l) z
  change contribution (liveRecords g f row)[i] = _
  rw [Reduce.Ports.Epoch1.live_get g f row i]
  unfold contribution
  rw [Reduce.Ports.Epoch1.singleAccess]
  case h => rfl
  have two (f : ℕ → F128) : (∑ l ∈ Finset.range 2, f l) = f 0 + f 1 := by
    rw [Finset.sum_range_succ, Finset.sum_range_succ]
    simp
  simp [Ports.Epoch1.ofCrossing, Ports.PortAccess.readBefore, two, laneWeights, crossingReads,
    FamilyReads.memoryWeight, atLane, word_eval]

/-- The padded ranks contribute zero through the weight alone. No restriction on
the source at an inactive rank or on the multiplicity of a cycle is required. -/
private theorem lane_eval (t : VirtualOperands.RecordTable) (w s : Weight F128)
    (x : Fin 6 → F128) (alpha : F128) (fits : t.live ≤ 2 ^ t.logRecords) :
    alpha * MvPolynomial.eval x (bitPolynomial t.logRecords (liveWeight t w) s) =
      ∑ i ∈ Finset.range t.live,
        (alpha * ∑ b : Fin (2 ^ 6), Integer.cubeWeight x b.val * w i b.val) *
          ∑ z : Fin (2 ^ 6), Integer.cubeWeight x z.val * s i z.val := by
  let term := fun i : ℕ =>
    (alpha * ∑ b : Fin (2 ^ 6), Integer.cubeWeight x b.val * w i b.val) *
      ∑ z : Fin (2 ^ 6), Integer.cubeWeight x z.val * s i z.val
  rw [Join.eval_bitPolynomial, Finset.mul_sum]
  trans ∑ r : Fin (2 ^ t.logRecords), if r.val < t.live then term r.val else 0
  · refine Finset.sum_congr rfl fun r _ => ?_
    by_cases inside : r.val < t.live
    · simp only [Join.atBit, liveWeight, inside, ↓reduceIte, term, mul_assoc]
    · simp [Join.atBit, liveWeight, inside]
  · rw [Fin.sum_univ_eq_sum_range (fun i => if i < t.live then term i else 0),
      ← Finset.sum_filter]
    have eq : (Finset.range (2 ^ t.logRecords)).filter (· < t.live) = Finset.range t.live := by
      ext i
      simp only [Finset.mem_filter, Finset.mem_range]
      omega
    rw [eq]

private theorem old_bit (ram : ℕ → Ports.Ram) (row : Straddle.Projected)
    (l : Fin 2) (z : Fin (2 ^ 6)) :
    (Straddle.pairBits (ram row.cycle (row.baseWord + 1) ++ ram row.cycle row.baseWord)
      l.val z.val : F128) =
      Straddle.wordBits (ram row.cycle (row.baseWord + l.val)) z.val := by
  have small : z.val < 64 := z.isLt
  unfold Straddle.pairBits Straddle.wordBits
  rw [BitVec.getLsbD_append]
  fin_cases l <;> simp [small]

private theorem crossing_part (logT : ℕ) (d : B.Data) (c : Join.CrossingGather B)
    (g : Geometry) (row : ℕ → Straddle.Projected) (ram : ℕ → Ports.Ram)
    (x : Fin 6 → F128) (alpha : F128)
    (live : c.table.live = g.live c.family)
    (old : ∀ (l : Fin 2) (i : ℕ) (z : Fin (2 ^ 6)),
      c.ramSources.old d (Ports.PortId.ofStraddle c.family).familyIndex l.val i z.val =
        Straddle.wordBits (ram (row i).cycle ((row i).baseWord + l.val)) z.val) :
    routedSum (gatherParts logT [c.gather, c.ram] alpha x d) .memory =
      (crossingReads (liveRecords g c.family row)
        (fun i => alpha * ∑ b : Fin (2 ^ 6), Integer.cubeWeight x b.val * c.laneWeight 0 i b.val)
        (fun i => alpha * ∑ b : Fin (2 ^ 6), Integer.cubeWeight x b.val * c.laneWeight 1 i b.val)
        ).memoryPart ram x := by
  let src := fun l : Fin 2 =>
    c.ramSources.old d (Ports.PortId.ofStraddle c.family).familyIndex l.val
  let poly := fun l : Fin 2 =>
    bitPolynomial c.table.logRecords (liveWeight c.table (c.laneWeight l)) (src l)
  have fits : c.table.live ≤ 2 ^ c.table.logRecords := c.valid.1.trans c.valid.2
  have pair : routedSum (gatherParts logT [c.gather, c.ram] alpha x d) .memory =
      alpha * MvPolynomial.eval x (poly 0) + alpha * MvPolynomial.eval x (poly 1) := by
    simp [routedSum, gatherParts, Join.CrossingGather.gather, Join.CrossingGather.ram,
      RoutedGather.ofRam, OffsetWeight.products, Product.polynomial, Product.indexedWeight,
      Product.logLength, poly, src, Bool.beq_eq_decide_eq]
  rw [pair, memory_ranks]
  unfold poly
  rw [lane_eval _ _ _ _ _ fits, lane_eval _ _ _ _ _ fits, live, ← Finset.sum_add_distrib]
  refine Finset.sum_congr rfl fun i _ => ?_
  have lo : ∀ z : Fin (2 ^ 6), src 0 i z.val =
      Straddle.wordBits (ram (row i).cycle (row i).baseWord) z.val := old 0 i
  have hi : ∀ z : Fin (2 ^ 6), src 1 i z.val =
      Straddle.wordBits (ram (row i).cycle ((row i).baseWord + 1)) z.val := old 1 i
  simp only [lo, hi]

end Lanes

private theorem reader_order (g : PortGeometry) :
    List.ofFn (readerFamily g) = occupiedFamilies g := by
  apply List.ext_getElem
  · rw [List.length_ofFn]
    simp only [readPlan, occupiedFamilies, List.filter_cons, List.filter_nil]
    cases g.occupied .load <;> cases g.occupied .store <;> rfl
  · intro i _ hi
    rw [List.getElem_ofFn, readerFamily]
    exact List.getD_eq_getElem _ _ hi

private theorem reader_mem (g : PortGeometry)
    (i : Fin (Memory.Read.accessorCount (readPlan g).toPortPlan)) :
    readerFamily g i ∈ occupiedFamilies g := by
  rw [← reader_order]
  exact List.mem_ofFn.mpr ⟨i, rfl⟩

private theorem parts_sum (logT : ℕ) (d : B.Data) (xs : List (Join.CrossingGather B))
    (alpha : F128) (x : Fin 6 → F128) :
    routedSum (gatherParts logT (xs.flatMap fun c => [c.gather, c.ram]) alpha x d) .memory =
      (xs.map fun c => routedSum (gatherParts logT [c.gather, c.ram] alpha x d) .memory).sum := by
  induction xs with
  | nil => simp [routedSum, gatherParts]
  | cons c xs ih =>
    rw [List.flatMap_cons, List.map_cons, List.sum_cons, ← ih]
    simp only [routedSum, gatherParts, List.flatMap_append, List.filter_append, List.map_append,
      List.sum_append]

section Selected

variable (plan : Native o p) (y : CycleResult plan.host plan.source.links p)
  (d : o.bundle.Data)

private theorem registered_input (c : CrossingInput o.bundle)
    (mem : c ∈ plan.host.crossingInputs y.after.output y.after.betas) :
    Crossings.fromRouter y.after c.crossing.family = some c := by
  have order := y.layout.1
  have distinct : ((plan.host.crossingInputs y.after.output y.after.betas).map
      (fun e => e.crossing.family)).Nodup := by
    rw [order]
    exact (show [Straddle.Family.load, .store].Nodup by decide).filter (portGeometry p.frame).occupied
  unfold Crossings.fromRouter
  cases hit : (plan.host.crossingInputs y.after.output y.after.betas).find?
      (fun e => e.crossing.family == c.crossing.family) with
  | none => exact False.elim (List.find?_eq_none.mp hit c mem (by simp))
  | some e =>
    exact congrArg some (List.inj_on_of_nodup_map distinct
      (List.mem_of_find?_eq_some hit) mem
      (eq_of_beq (List.find?_some (p := fun r : CrossingInput o.bundle =>
        r.crossing.family == c.crossing.family) hit)))

private theorem ram_sum
    (placed : ∀ c ∈ plan.host.registered.crossings, c.ramSources = Placed.ram p plan.program)
    (x : Fin 6 → F128) (alpha : F128)
    (point : plan.host.bitPoint y.after.output = x)
    (scale : plan.host.scalarAlpha y.after.output.linked.statement = alpha) :
    let g := portGeometry p.frame
    let s := (Crossings.fromRouter y.after).sources plan.source.records
    let ram := scanWord (plan.trace d) a.widths (plan.rows d) plan.program.pub
    routedSum (gatherParts a.logT plan.host.registered.gathers alpha x d) .memory =
      virtualTarget ram x (List.ofFn fun i => s.reads (readerFamily g i) d) := by
  intro g s ram
  have pairs : plan.host.registered.gathers = plan.host.registered.crossings.flatMap
      (fun c => [c.gather, c.ram]) :=
    paired a.logT plan.load plan.store plan.loadKind plan.storeKind
  have order : (plan.host.crossingInputs y.after.output y.after.betas).map
      (fun e => e.crossing.family) = occupiedFamilies g := y.layout.1
  have list : (List.ofFn fun i => s.reads (readerFamily g i) d) =
      (occupiedFamilies g).map fun f => s.reads f d := by
    simp only [← reader_order, List.map_ofFn, Function.comp_def]
  rw [pairs, parts_sum, ← (plan.host.crossingInputs_order y.after).1,
    virtualTarget, list, ← order, List.map_map, List.map_map, List.map_map]
  apply congrArg List.sum
  apply List.map_congr_left
  intro c mem
  have inReg : c.crossing ∈ plan.host.registered.crossings := by
    rw [← (plan.host.crossingInputs_order y.after).1]
    exact List.mem_map.mpr ⟨c, mem, rfl⟩
  have coeff : c.alpha = alpha ∧ c.bitPoint = x := by
    obtain ⟨pair, _, rfl⟩ := List.mem_map.mp mem
    exact ⟨scale, point⟩
  have eq := registered_input plan y c mem
  have live : c.crossing.table.live = (Geometry.ofPlaced p.frame).live c.crossing.family := by
    change c.crossing.shape.census.live = _
    rewrite [(y.layout.2 c mem).1]
    rfl
  have lane (l : Fin 2) : c.lane l = fun i =>
      alpha * ∑ b : Fin (2 ^ 6), Integer.cubeWeight x b.val * c.crossing.laneWeight l i b.val := by
    funext i
    rw [CrossingInput.lane, coeff.1, coeff.2]
  simp only [Function.comp_apply, s, MemorySources.reads, Crossings.sources, eq, lane]
  rw [plan.source.records_eq]
  refine crossing_part a.logT d c.crossing (.ofPlaced p.frame)
    (plan.source.tables d c.crossing.family).table.row ram x alpha live ?_
  intro l i z
  rw [placed c.crossing inReg]
  have old : (Placed.ram p plan.program).old d
      (Ports.PortId.ofStraddle c.crossing.family).familyIndex l.val i z.val =
      (Straddle.pairBits (Placed.oldPair p plan.program d c.crossing.family i)
        l.val z.val : F128) := by
    generalize c.crossing.family = f
    cases f <;> rfl
  rw [old]
  exact old_bit ram ((plan.source.tables d c.crossing.family).table.row i) l z

private theorem true_target
    (hot : ∀ j, ∀ c ∈ Protocol.Layout.bytecodeChunks a.widths ++ Protocol.Layout.ramChunks a.widths,
      Protocol.Tables.OneHot (plan.trace d j) c.1 c.2)
    (dec : Decode plan.source d) (x : Fin 6 → F128)
    (index : Fin (Memory.Read.memoryReads (readPlan (portGeometry p.frame)).toPortPlan)) :
    let g := portGeometry p.frame
    let s := (Crossings.fromRouter y.after).sources plan.source.records
    let ram := scanWord (plan.trace d) a.widths (plan.rows d) plan.program.pub
    let hooks := readHooks (geometry := g) plan.program s
    ∀ memory, VirtualReadsHold (readConfig plan.program) hooks (plan.trace d) d x memory →
      memory index = virtualTarget ram x (List.ofFn fun i => s.reads (readerFamily g i) d) := by
  intro g s ram hooks memory virt
  let reads := fun i (data : o.bundle.Data) => s.reads (readerFamily g i) data
  let writes := fun (_ : Fin (Memory.Read.writerCount (readPlan g).toPortPlan))
    (data : o.bundle.Data) => s.records .store data
  have bounds : ∀ i, ∀ r ∈ (reads i d).records,
      r.cycle < 2 ^ a.logT ∧ r.InRam (2 ^ a.logKRam) := by
    intro i
    let f := readerFamily g i
    have fm : f ∈ occupiedFamilies g := reader_mem g i
    have occ : g.occupied f = true := (List.mem_filter.mp fm).2
    change ∀ r ∈ plan.source.records f d, r.cycle < 2 ^ a.logT ∧ r.InRam (2 ^ a.logKRam)
    rw [plan.source.records_eq, ← p.trace, ← p.ram]
    exact liveRecords_bounds (.ofPlaced p.frame) f
      (Reduce.Ports.Epoch1.placedRows p.frame (p.bit d)) (plan.source.tables d f).table.row
      (y.fits f occ) (dec f fm)
  let value := virtualTarget ram x (List.ofFn fun i => reads i d)
  have correct := virtualReadsHold_recordHooks (config := readConfig plan.program)
    (oracle := o.bundle) (readPlan g) reads writes (plan.trace d) d ram x
    (scan_matches plan d s rfl hot)
    (fun i r hr => (bounds i r hr).1) (fun i r hr => (bounds i r hr).2)
    (fun _ => value) (fun _ => rfl)
  exact (virt index).trans (correct index).symm

end Selected

section Prefix

private theorem slot_projection {domain : Router.Slots.TraceDomain} {exit : VirtualOperands.ExitShape}
    (gs : List (RoutedGather B)) (s : ConfiguredOutput domain exit gs)
    (v : VirtualOutput domain exit) (pre : Join.prefixOf gs s = some v) :
    gs ≠ [] ∧ Join.slotOutput gs s = v.toOutput := by
  cases gs with
  | nil => cases pre
  | cons g gs =>
    cases Option.some.inj pre
    exact ⟨by simp, rfl⟩

private theorem single_provider (logT : ℕ) (lo st : Option (Join.CrossingGather B))
    (hl : ∀ c ∈ lo, c.family = .load) (hs : ∀ c ∈ st, c.family = .store)
    (present : lo.toList ++ st.toList ≠ []) :
    (Join.Registered.crossingOnly (logT := logT) lo st hl hs).joinProviders.length = 1 := by
  cases lo <;> cases st
  · exact (present rfl).elim
  all_goals rfl

private theorem slot_alpha (plan : Native o p) (stmt : plan.host.Statement)
    (v : VirtualOutput ⟨a.logT⟩ plan.host.exit)
    (present : plan.host.registered.crossings ≠ [])
    (split : plan.host.registered.split v.pending v.portExit = some (plan.host.joined stmt)) :
    plan.host.scalarAlpha stmt = v.alpha := by
  have providers := Join.split_providers plan.host.registered v.pending v.portExit split
  have parts := Join.split_parts plan.host.registered v.pending v.portExit split
  have size : (plan.host.joined stmt).length = 1 := by
    have len := congrArg List.length providers
    rw [List.length_map] at len
    exact len.trans (single_provider a.logT plan.load plan.store plan.loadKind plan.storeKind present)
  have nonempty : ∀ provider ∈ plan.host.registered.joinProviders, provider.gathers ≠ [] :=
    (Native.crossing_shape a.logT plan.load plan.store plan.loadKind plan.storeKind).2.2.1
  rw [JoinHost.scalarAlpha, ite_eq_right (fun h => present (List.isEmpty_iff.mp h))]
  generalize plan.host.joined stmt = xs at providers parts size ⊢
  cases xs with
  | nil => cases size
  | cons pair rest =>
    have empty : rest = [] := List.eq_nil_of_length_eq_zero (by simpa using size)
    subst rest
    have has := nonempty pair.1 (by rw [← providers]; simp)
    obtain ⟨length, subset, _⟩ := parts pair List.mem_cons_self
    change pair.2.alphas.headD 0 = _
    cases eq : pair.2.alphas with
    | nil =>
      rw [eq] at length
      exact (has (List.eq_nil_of_length_eq_zero length.symm)).elim
    | cons b bs =>
      exact List.eq_of_mem_replicate (subset b (by rw [eq]; simp))

private theorem occupied_exit (g : PortGeometry) (present : occupiedFamilies g ≠ []) :
    0 < Memory.Read.memoryReads (readPlan g).toPortPlan ∧
      memoryExitShape g = VirtualOperands.ExitShape.slots 0 true := by
  revert present
  simp only [readPlan, occupiedFamilies, List.filter_cons, List.filter_nil, memoryExitShape]
  cases g.occupied .load <;> cases g.occupied .store <;> intro present
  · exact (present rfl).elim
  all_goals exact ⟨by decide, rfl⟩

private theorem exit_fields {exit : VirtualOperands.ExitShape}
    (g : PortGeometry) (single : memoryExitShape g = VirtualOperands.ExitShape.slots 0 true)
    (shape : exit = memoryExitShape g)
    (fields : Fin (memoryExitShape g).fieldCount → F128)
    (port : Fin exit.fieldCount → F128)
    (same : ∀ i, fields i = port (Fin.cast (congrArg VirtualOperands.ExitShape.fieldCount
      shape.symm) i))
    (parts : List (VirtualOperands.Route × F128))
    (value : (slotTarget g fields).getD 0 = routedSum parts .memory) :
    port = fun i => (VirtualOperands.honestExit exit parts).fields.getD i.val 0 := by
  subst exit
  have eq : fields = port := funext same
  clear same
  subst port
  unfold slotTarget at value
  revert fields
  rewrite [single]
  intro fields value
  funext i
  change Fin 1 at i
  fin_cases i
  exact value

/-- The actual prefix and its successful split determine the target, the common
six bits and the earlier scalar. Only the RAM source of each registration matters
here. The fixed cycle pointer belongs to the separate trace obligation.
`crates/binary-jolt-verifier/src/bitz/bridge/straddle.rs::Straddles::prefix` -/
theorem slot_ports_of_virtual (plan : Native o p)
    (placed : ∀ c ∈ plan.host.registered.crossings, c.ramSources = Placed.ram p plan.program)
    (y : CycleResult plan.host plan.source.links p)
    (v : VirtualOutput ⟨a.logT⟩ plan.host.exit)
    (pre : Join.prefixOf plan.host.registered.gathers
      (plan.host.slots y.after.output.linked.statement) = some v)
    (split : plan.host.registered.split v.pending v.portExit =
      some (plan.host.joined y.after.output.linked.statement))
    (d : o.bundle.Data) (dec : Decode plan.source d)
    (hot : ∀ j, ∀ c ∈ Protocol.Layout.bytecodeChunks a.widths ++ Protocol.Layout.ramChunks a.widths,
      Protocol.Tables.OneHot (plan.trace d j) c.1 c.2)
    (virt : VirtualReadsHold (readConfig plan.program)
      (readHooks (geometry := portGeometry p.frame) plan.program
        ((Crossings.fromRouter y.after).sources plan.source.records))
      (plan.trace d) d (y.reads plan.program).toInput.p
      (fun _ => (slotTarget (portGeometry p.frame) y.fields).getD 0)) :
    v.port = honestPortFields a.logT plan.host.registered.gathers plan.host.exit
      v.alpha v.prefixPoint d := by
  obtain ⟨nonempty, projection⟩ := slot_projection _ _ _ pre
  have present : plan.host.registered.crossings ≠ [] := by
    intro nil
    apply nonempty
    have pairs : plan.host.registered.gathers = plan.host.registered.crossings.flatMap
        (fun c => [c.gather, c.ram]) :=
      paired a.logT plan.load plan.store plan.loadKind plan.storeKind
    rw [pairs, nil, List.flatMap_nil]
  have occupied : occupiedFamilies (portGeometry p.frame) ≠ [] := by
    have order : plan.host.registered.crossings.map (·.family) =
        occupiedFamilies (portGeometry p.frame) := plan.layout.1
    exact fun empty => present (List.map_eq_nil_iff.mp (order.trans empty))
  obtain ⟨positive, single⟩ := occupied_exit _ occupied
  have slots : plan.host.native.batch.outputSlotPoint (plan.host.nativeOut y.after.output) =
      v.claims.slotPoint :=
    congrArg (fun s : Router.Slots.Output ⟨a.logT⟩ => s.claims.slotPoint) projection
  have point : plan.host.bitPoint y.after.output = v.prefixPoint := by
    rw [JoinHost.bitPoint, slots]
    funext b
    exact dite_eq_left (show b.val < 17 from lt_trans b.isLt (by decide : 6 < 17))
  have bit : (y.reads plan.program).toInput.p = v.prefixPoint :=
    congrArg (fun r : Fin 17 → F128 => fun b : Fin 6 => r (Router.Slots.bitSlot b)) slots
  rw [bit] at virt
  have scale := slot_alpha plan _ v present split
  have shape : plan.host.exit = memoryExitShape (portGeometry p.frame) :=
    (congrArg Join.Families.exitShape y.families).trans (cycleFamilies_exit _ _)
  refine exit_fields _ single shape y.fields v.port ?_
    (gatherParts a.logT plan.host.registered.gathers v.alpha v.prefixPoint d) ?_
  · intro i
    dsimp only [CycleResult.fields, Function.comp_apply]
    rewrite [field_at, pre]
    rfl
  · rw [ram_sum plan y d placed _ _ point scale]
    exact true_target plan y d hot dec v.prefixPoint ⟨0, positive⟩ _ virt

end Prefix

/-- At the selected no-M cycle return the universal folded read fixes the entire
slot port vector. Both the registered products and the hook records use the
original datum, with no extra truth condition on the reports.
`crates/binary-jolt-verifier/src/stages/memory/read/ports.rs::RamReadPorts::read_memory`,
`crates/binary-jolt-verifier/src/bitz/bridge/straddle.rs::ValuePoint::register` -/
theorem slot_ports_of_folded (placed : Placement view)
    (prog : Memory.Bytecode.NativeConfiguration a)
    (configuration : prog.configuration = placed.frame.registration.configuration)
    (scope : prog.configuration.InScope = true)
    (absent : placed.frame.placement.integer.isSome = false)
    (route : Straddle.Family → ℕ → ℕ) (samples : Selections placed.frame) :
    let src := Placed.fixed placed prog route
    let first := noM (oracles := o) placed absent
    let plan : Native o placed :=
      { program := prog
        configuration := configuration
        scope := scope
        absent := absent
        load := samples.load.entry src
        store := samples.store.entry src
        loadKind := samples.load.kind src
        storeKind := samples.store.kind src
        layout := layout first src samples }
    ∀ (y : CycleResult plan.host plan.source.links placed)
      (exit : VirtualOperands.ExitShape) (_ : plan.host.exit = exit)
      (_ : plan.registered.gathers ≠ [])
      (pack : VirtualOutput ⟨a.logT⟩ exit = plan.Statement)
      (v : VirtualOutput ⟨a.logT⟩ exit) (d : o.bundle.Data),
      let stmt := plan.binding.statement (cast pack v)
      let g := portGeometry placed.frame
      let s := (Crossings.fromRouter y.after).sources plan.source.records
      y.after.output.linked.statement = stmt →
      plan.registered.split v.pending v.portExit = some (plan.host.joined stmt) →
      Decode plan.source d →
      (∀ j, ∀ c ∈ Protocol.Layout.bytecodeChunks a.widths ++ Protocol.Layout.ramChunks a.widths,
        Protocol.Tables.OneHot (plan.trace d j) c.1 c.2) →
      Memory.Read.FoldedReadsHold (readConfig prog) (readHooks (geometry := g) prog s)
        (plan.trace d) d (y.reads prog).toInput.p (fun _ => (slotTarget g y.fields).getD 0) →
      v.port = honestPortFields a.logT plan.registered.gathers exit v.alpha v.prefixPoint d := by
  intro src first plan y exit same present pack v d stmt g s wire split dec hot folded
  subst exit
  have registered : ∀ c ∈ plan.host.registered.crossings, c.ramSources = Placed.ram placed prog := by
    intro c mem
    change c ∈ (samples.load.entry src).toList ++ (samples.store.entry src).toList at mem
    rcases List.mem_append.mp mem with mem | mem
    · obtain ⟨_, _, rfl⟩ := Placed.entry_sample samples.load src mem
      rfl
    · obtain ⟨_, _, rfl⟩ := Placed.entry_sample samples.store src mem
      rfl
  refine slot_ports_of_virtual plan registered y v ?_ ?_ d dec hot ?_
  · rw [wire]
    exact (virtual_projection plan.registered.gathers present pack v).2
  · rw [wire]
    exact split
  · exact (foldedReadsHold_iff_virtualReadsHold (readPlan g)
      (readHooks (geometry := g) prog s) (plan.trace d) d (y.reads prog).toInput.p
      (fun _ => (slotTarget g y.fields).getD 0)).mp folded

end BinaryJoltQed.Piop.Composition.Epoch1.CrossingRegistration
