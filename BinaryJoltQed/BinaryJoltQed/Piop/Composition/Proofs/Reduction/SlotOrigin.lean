import BinaryJoltQed.Piop.Composition.Proofs.Reduction.NativeSlots
import BinaryJoltQed.Piop.Composition.Proofs.Reduction.Registered
import BinaryJoltQed.Piop.Straddle.Proofs.Equations
import BinaryJoltQed.Piop.Straddle.Proofs.Projection
import BinaryJoltQed.Piop.Straddle.Proofs.ValueCheck.Identity
import BinaryJoltQed.Piop.VirtualOperands.Proofs.Claim

/-!
# The native slot input from placed crossing rows

The machine fixes the result of a load and the increment of a store on the old
pair read by the RAM scan. These equations determine the registered trace value
once the two old-word claims and the store increment claim are fixed. The slot
prefix then uses a single draw for all trace and RAM gathers.
-/

noncomputable section

namespace BinaryJoltQed.Piop.Composition.Epoch1.Native

open Interactive Interaction OracleComp Verifier Verifier.Transcript
open Router.Cycles (ConfiguredOracles)
open Router.Slots.Virtual
open Reduce.Cycles (TableView)
open Constraints.Run.Epoch1 (CrossingRow StraddleRecordsHold reconstruct records scanWord)

attribute [local instance] SpartanOuter.fieldComparison SpartanOuter.lawfulFieldComparison

variable {admitted : Admitted} {oracles : ConfiguredOracles admitted}
    {view : TableView admitted oracles.bundle} {placement : Placement view}

section Rows

open Straddle

private theorem live_equations {family : Family} (shape : ValueShape family)
    (fits : shape.Valid) (w : ValueWitness F128) {g t : ℕ} {flag : Fin family.flagCount}
    (hit : shape.census.unrank g = some (flag, t)) (r : Rv64i.StraddleRecord)
    (pair : Reduce.Ports.StraddlePair.mk r.kind r.offset = family.pair flag)
    (old : w.oldWords g = pairBits r.oldPair)
    (pre inc : BitVec 64)
    (source : w.sources family.valueSource (w.pointer g) =
      wordBits (if family = .load then pre ^^^ inc else pre))
    (result : r.kind.isStore = false → r.loadResult = pre ^^^ inc)
    (preValue : r.kind.isStore = true → r.source = pre)
    (delta : family = .store → r.kind.isStore = true → ∀ i,
      w.committed shape.deltaView g i = boolF ((deltaPair r).getLsbD i)) :
    ∀ i < family.outputWidth, w.residual shape g i = 0 := by
  cases family with
  | load =>
    have loads : ∀ p ∈ Family.load.pairs, p.kind.isStore = false := by decide
    have kind := loads (Family.load.pair flag) (List.get_mem _ _)
    rw [← pair] at kind
    refine (residual_load_iff shape w hit (pre ^^^ inc) r.oldPair source old).mpr ?_
    rw [← pair, resultWord_eq_loadResult r, result kind]
  | store =>
    have stores : ∀ p ∈ Family.store.pairs, p.kind.isStore = true := by decide
    have kind := stores (Family.store.pair flag) (List.get_mem _ _)
    rw [← pair] at kind
    refine (residual_store_iff shape fits w hit pre r.oldPair source old).mpr ?_
    intro lane hl z hz
    rw [delta rfl kind, ← pair, ← preValue kind]
    exact congrArg (boolF (F := F128)) ((deltaPair_getLsbD r ⟨lane, hl⟩ hz).trans
      (congrArg (fun x : BitVec 64 => x.getLsbD z)
        (deltaWord_eq_increment r kind ⟨lane, hl⟩).symm))

private theorem live_mem (plan : Native oracles placement) (data : oracles.bundle.Data)
    (family : Family) (row : CrossingRow)
    (mem : row ∈ (plan.tables data family).table.live) : row ∈ plan.rows data := by
  cases family
  · exact List.mem_append_left _ mem
  · exact List.mem_append_right _ mem

private theorem machine_values (plan : Native oracles placement) (data : oracles.bundle.Data)
    (valid : StraddleRecordsHold plan.program.configuration admitted.widths
      (fieldTable (plan.trace data)) (plan.rows data) plan.program.pub)
    (family : Family) (index : ℕ) (w : ValueWitness F128) :
    let table := (plan.tables data family).table
    let scan := scanWord (plan.trace data) admitted.widths (plan.rows data) plan.program.pub
    table.Valid →
    w.committed index = table.deltaColumn F128 →
    (family = .store → ∀ g, table.census.live ≤ g → g < table.ranks →
      ∀ i < 128, table.deltaColumn F128 g i = 0) →
    (∀ g < table.census.live,
      let row := table.row g
      w.oldWords g = pairBits (scan row.cycle (row.baseWord + 1) ++ scan row.cycle row.baseWord) ∧
      ∀ j : Fin (2 ^ admitted.logT), row.cycle = j.val →
        let pre := (Protocol.laneBase (plan.trace data) admitted.widths plan.program.pub j).rdPreValue
        let inc := (Protocol.laneParts (plan.trace data) admitted.widths j).inc
        w.sources family.valueSource (w.pointer g) =
          wordBits (if family = .load then pre ^^^ inc else pre)) →
    ValueHolds table index w := by
  intro table scan fits committed padding reads g _
  cases hit : table.census.unrank g with
  | none =>
    intro i hi
    have inactive : table.census.live ≤ g := by
      apply Nat.le_of_not_gt
      intro live
      have present := (table.census.unrank_isSome_iff g).mpr live
      simp [hit] at present
    simp only [ValueWitness.residual, Table.valueShape, hit, add_zero]
    change (if family = .store ∧ g < table.ranks then w.committed index g i else 0) = 0
    by_cases h : family = .store ∧ g < table.ranks
    · have width : family.outputWidth = 128 := congrArg Family.outputWidth h.1
      calc
        _ = w.committed index g i := ite_eq_left h
        _ = table.deltaColumn F128 g i := congrFun (congrFun committed g) i
        _ = 0 := padding h.1 g inactive h.2 i (width ▸ hi)
    · exact ite_eq_right h
  | some p =>
    obtain ⟨flag, t⟩ := p
    have live := (table.census.unrank_isSome_iff g).mp (by simp [hit])
    let row : CrossingRow := (family.pair flag, table.row g)
    have mem : row ∈ plan.rows data := by
      apply live_mem plan data family
      change row ∈ table.live
      unfold Table.live
      refine List.mem_filterMap.mpr ⟨g, List.mem_range.mpr live, ?_⟩
      simp only [hit, Option.map_some, row]
    obtain ⟨straddling, _, bits, embed, deltas, cycle⟩ := valid
    have same : bits = plan.trace data := Constraints.Run.embedded_unique embed (fun _ _ => rfl)
    subst bits
    obtain ⟨r, hr, time, pair, words⟩ :
        ∃ r, reconstruct (plan.trace data) admitted.widths plan.program.pub (plan.rows data) row =
          some r ∧ r.cycle = row.2.cycle ∧ Reduce.Ports.StraddlePair.mk r.kind r.offset = row.1 ∧
          r.oldPair = scan row.2.cycle (row.2.baseWord + 1) ++ scan row.2.cycle row.2.baseWord := by
      rw [reconstruct, dite_eq_left (straddling row mem)]
      exact ⟨_, rfl, rfl, rfl, rfl⟩
    let j : Fin (2 ^ admitted.logT) := ⟨row.2.cycle, plan.cycle_bound data family g⟩
    have present : r ∈ records (plan.trace data) admitted.widths plan.program.pub (plan.rows data) :=
      List.mem_filterMap.mpr ⟨row, mem, hr⟩
    have agree := (cycle j).agrees r (List.mem_filter.mpr ⟨present, beq_iff_eq.mpr time⟩)
    obtain ⟨old, source⟩ := reads g live
    refine live_equations (table.valueShape index) fits w hit r pair (old.trans
      (congrArg (pairBits (F := F128)) words.symm)) _ _ (source j rfl) agree.result agree.source ?_
    intro store kind i
    have stored : row.1.kind.isStore = true := by rw [← pair]; exact kind
    have value := deltas row mem stored r hr
    have bit : (row.2.delta.map (·.getLsbD i)).getD false =
        (row.2.delta.getD 0).getLsbD i := by
      cases row.2.delta <;> simp
    change w.committed index g i = _
    rw [committed]
    change boolF (F := F128) (decide (family = .store) &&
      (row.2.delta.map (·.getLsbD i)).getD false) = _
    rw [decide_eq_true store, Bool.true_and, bit, value]

end Rows

section Gathers

open Router.Cycles
open VirtualOperands (pair)

variable {bundle : OracleBundle}

/-- Outside the live prefix the tile weight vanishes, even if the RAM source does not. -/
private theorem ram_pair (c : Join.CrossingGather bundle) (w : Straddle.ValueWitness F128)
    (k : Straddle.Component) (lane : ℕ) (a : F128) :
    let ω := Straddle.tileWeights c.family c.shape.census c.recordPoint c.theta k
    pair c.table.logRecords (liveWeight c.table (fun g b => a * VirtualOperands.Omega.eval ω g b))
      (fun g => w.oldWords g lane) = a * Straddle.ramValue c.shape w lane ω := by
  intro ω
  change (∑ g ∈ Finset.range (2 ^ c.shape.logRecords), ∑ b ∈ Finset.range 64,
    (if g < c.shape.census.live then a * VirtualOperands.Omega.eval ω g b else 0) * w.oldWords g lane b) = _
  simp only [Straddle.ramValue, Finset.mul_sum]
  refine Finset.sum_congr rfl fun g _ => Finset.sum_congr rfl fun b hb => ?_
  by_cases h : g < c.shape.census.live
  · rw [ite_eq_left h, mul_assoc]
  · have absent : c.shape.census.unrank g = none := by
      rw [← Option.not_isSome_iff_eq_none, c.shape.census.unrank_isSome_iff]
      exact h
    have off : VirtualOperands.Omega.eval ω g b = 0 := by
      unfold ω
      simp only [Straddle.tileWeights_eval (family := c.family) c.shape.census
        (c.valid.1.trans c.valid.2) c.recordPoint c.theta k (g := g) (b := b)
        (Finset.mem_range.mp hb), absent, Option.map_none, Option.getD_none]
    simp only [ite_eq_right h, off, zero_mul, mul_zero]

private theorem trace_value (logT : ℕ) (c : Join.CrossingGather bundle)
    (w : Straddle.ValueWitness F128)
    (inside : ∀ g < c.shape.census.live, w.pointer g < 2 ^ logT)
    (zero : ∀ g < 2 ^ c.shape.logRecords, ∀ i < c.family.outputWidth,
      w.residual c.shape g i = 0) :
    let actual := Straddle.trueFields logT c.shape w c.recordPoint c.theta
    c.sent.low = actual.low → c.sent.high = actual.high →
    (c.family = .store → c.sent.delta = actual.delta) → c.sent.trace = actual.trace := by
  intro actual low high store
  obtain ⟨_, read⟩ := c.accepted
  have total : actual.total = 0 := by
    refine (Straddle.trueFields_total logT c.shape w c.valid inside c.recordPoint c.theta).trans ?_
    unfold Straddle.valuePoly
    refine Finset.sum_eq_zero fun g hg => Finset.sum_eq_zero fun i hi => ?_
    rw [zero g (Finset.mem_range.mp hg) i (Finset.mem_range.mp hi), mul_zero]
  have delta : c.sent.delta = actual.delta := by
    by_cases h : c.family = .store
    · exact store h
    · have sent : c.sent.delta = none := by
        rw [← Option.not_isSome_iff_eq_none, Straddle.readValues_delta read]
        simp [h]
      have real : actual.delta = none := by
        unfold actual
        rw [← Option.not_isSome_iff_eq_none, Straddle.trueFields_delta]
        simp [h]
      exact sent.trans real.symm
  have same := (Straddle.readValues_total read).trans total.symm
  unfold Straddle.ValueFields.total at same
  rw [low, high, delta] at same
  exact add_right_cancel (add_right_cancel (add_right_cancel same))

private theorem crossing_residuals (logT : ℕ) (c : Join.CrossingGather bundle)
    (data : bundle.Data) (committed : VirtualOperands.Committed F128) :
    let w := registeredWitness c data committed
    let actual := Straddle.trueFields logT c.shape w c.recordPoint c.theta
    c.sent.trace = actual.trace → c.sent.low = actual.low → c.sent.high = actual.high →
    c.gather.residual logT data = 0 ∧ c.ram.residual logT data = 0 := by
  intro w actual trace low high
  constructor
  · unfold RoutedGather.residual
    apply sub_eq_zero.mpr
    change [pair logT (c.table.push c.weight) (c.source data)].sum = c.coefficients 0 * c.sent.trace
    let base := VirtualOperands.Omega.eval
      (Straddle.tileWeights c.family c.shape.census c.recordPoint c.theta .trace)
    have scaled : c.table.push c.weight = fun i b => c.coefficients 0 * c.table.push base i b :=
      VirtualOperands.RecordTable.push_smul c.table (c.coefficients 0) base
    rw [List.sum_singleton, scaled]
    exact (VirtualOperands.pair_smul logT (c.coefficients 0) (c.table.push base)
      (c.source data)).trans (congrArg (c.coefficients 0 * ·) trace.symm)
  · unfold RoutedGather.residual
    apply sub_eq_zero.mpr
    change [pair c.table.logRecords (liveWeight c.table (c.laneWeight 0)) (fun g => w.oldWords g 0),
      pair c.table.logRecords (liveWeight c.table (c.laneWeight 1)) (fun g => w.oldWords g 1)].sum =
      c.coefficients 1 * c.sent.low + c.coefficients 2 * c.sent.high
    rw [List.sum_cons, List.sum_singleton, low, high]
    exact congrArg₂ (· + ·) (ram_pair c w .low 0 (c.coefficients 1))
      (ram_pair c w .high 1 (c.coefficients 2))

private theorem sum_of_residuals_zero (logT : ℕ) (data : bundle.Data)
    (gs : List (RoutedGather bundle)) (zero : ∀ g ∈ gs, g.residual logT data = 0) :
    (gs.map fun g => g.residual logT data).sum = 0 := by
  refine List.sum_eq_zero fun x hx => ?_
  obtain ⟨g, hg, rfl⟩ := List.mem_map.mp hx
  exact zero g hg

set_option maxRecDepth 32768 in
private theorem gather_sum (logT : ℕ) (lo st : Option (Join.CrossingGather bundle))
    (hl : ∀ c ∈ lo, c.family = .load) (hs : ∀ c ∈ st, c.family = .store)
    (data : bundle.Data)
    (each : ∀ c ∈ lo.toList ++ st.toList,
      c.gather.residual logT data = 0 ∧ c.ram.residual logT data = 0) :
    ((Join.Registered.crossingOnly (logT := logT) lo st hl hs).gathers.map
      fun g => g.residual logT data).sum = 0 := by
  refine sum_of_residuals_zero logT data _ ?_
  cases lo <;> cases st
  · exact fun _ h => (List.not_mem_nil h).elim
  · rename_i c
    change ∀ g ∈ [c.gather, c.ram], g.residual logT data = 0
    simp only [List.forall_mem_cons, List.not_mem_nil, false_implies, implies_true, and_true]
    exact each c (by simp)
  · rename_i c
    change ∀ g ∈ [c.gather, c.ram], g.residual logT data = 0
    simp only [List.forall_mem_cons, List.not_mem_nil, false_implies, implies_true, and_true]
    exact each c (by simp)
  · rename_i a b
    change ∀ g ∈ [a.gather, a.ram, b.gather, b.ram], g.residual logT data = 0
    simp only [List.forall_mem_cons, List.not_mem_nil, false_implies, implies_true, and_true]
    obtain ⟨traceA, ramA⟩ := each a (by simp)
    exact ⟨traceA, ramA, each b (by simp)⟩

end Gathers

open Hosted Protocol

/-- The outer report, the registered reads, the two RAM claims and the
store increment claim give the actual slot input. Every supported slot run keeps the
sheets and supplies the checked cycle input. When a prefix exists, the pending
vector repeats its common coefficient once per gather. -/
theorem input_of_registered_outer (plan : Native oracles placement)
    (tau : Fin (6 + admitted.logT) → F128) {shapes : List MemberShape}
    (members : HostedMembers oracles.bundle shapes)
    (result : HostOutput (outerShape admitted.logT) shapes) (data : oracles.bundle.Data)
    (reported : (result, data) ∈ hostOutputLanguage
      (routedPart (bundle := oracles.bundle) plan.source.routed tau) members)
    (selected : BytecodeRowSelected admitted.widths (fieldTable (plan.trace data)))
    (valid : StraddleRecordsHold plan.program.configuration admitted.widths
      (fieldTable (plan.trace data)) (plan.rows data) plan.program.pub)
    (padding : ∀ c ∈ plan.registered.crossings, c.family = .store →
      let table := (plan.tables data c.family).table
      ∀ g, table.census.live ≤ g → g < table.ranks → ∀ i < 128, table.deltaColumn F128 g i = 0)
    (reads : ∀ c ∈ plan.registered.crossings,
      let table := (plan.tables data c.family).table
      let w := registeredWitness c data (fun _ => table.deltaColumn F128)
      let scan := scanWord (plan.trace data) admitted.widths (plan.rows data) plan.program.pub
      ∀ g < table.census.live,
        let row := table.row g
        w.pointer g = row.cycle ∧
        w.oldWords g = Straddle.pairBits
          (scan row.cycle (row.baseWord + 1) ++ scan row.cycle row.baseWord) ∧
        ∀ j : Fin (2 ^ admitted.logT), row.cycle = j.val →
          let pre := (Protocol.laneBase (plan.trace data) admitted.widths plan.program.pub j).rdPreValue
          let inc := (Protocol.laneParts (plan.trace data) admitted.widths j).inc
          w.sources c.family.valueSource j.val =
            Straddle.wordBits (if c.family = .load then pre ^^^ inc else pre))
    (claims : ∀ c ∈ plan.registered.crossings,
      let table := (plan.tables data c.family).table
      let w := registeredWitness c data (fun _ => table.deltaColumn F128)
      let actual := Straddle.trueFields admitted.logT c.shape w c.recordPoint c.theta
      c.sent.low = actual.low ∧ c.sent.high = actual.high ∧
        (c.family = .store → c.sent.delta = actual.delta)) :
    let input := slotInput (domain := ⟨admitted.logT⟩) (shapes := shapes) result
    (input, data) ∈ configuredInputLanguage plan.source.routing plan.registered.gathers ∧
    ∀ o ∈ support ((configuredProtocol ⟨admitted.logT⟩ plan.source.routing plan.host.exit
      plan.registered.gathers input).jointRunAux () data true),
      o.2.2 = some o.2.1.1 ∧ o.2.1.1.2 = data ∧ plan.registered.splits o.2.1.1.1 = true ∧
        (plan.binding.statement o.2.1.1.1, data) ∈ Router.Cycles.configuredInputLanguage
          plan.host.phase plan.source.checkedBatch.toNativeConfiguration none ∧
        ∀ slot, Router.Cycles.Join.prefixOf (domain := ⟨admitted.logT⟩) (exit := plan.host.exit)
          plan.registered.gathers o.2.1.1.1 = some slot →
          slot.pending.alphas = List.replicate plan.registered.gathers.length slot.alpha := by
  intro input
  have truth : (input, data) ∈ configuredInputLanguage plan.source.routing plan.registered.gathers := by
    refine (slots_of_outer plan.source tau members result data reported).mpr ?_
    refine gather_sum admitted.logT plan.load plan.store plan.loadKind plan.storeKind data ?_
    intro c hc
    let table := (plan.tables data c.family).table
    let w := registeredWitness c data (fun _ => table.deltaColumn F128)
    have shape : c.shape = table.valueShape c.shape.deltaView :=
      plan.source.registered_shape data c hc
    have fits : table.Valid := by
      have fit := c.valid
      rw [shape] at fit
      exact fit
    have inside : ∀ g < c.shape.census.live, w.pointer g < 2 ^ admitted.logT := by
      rw [shape]
      intro g live
      exact lt_of_eq_of_lt (reads c hc g live).1 (plan.cycle_bound data c.family g)
    have zero : ∀ g < 2 ^ c.shape.logRecords, ∀ i < c.family.outputWidth,
        w.residual c.shape g i = 0 := by
      rw [shape]
      refine machine_values plan data valid c.family c.shape.deltaView w fits rfl (padding c hc) ?_
      intro g live
      obtain ⟨pointer, words, source⟩ := reads c hc g live
      refine ⟨words, ?_⟩
      intro j time
      have atCycle : w.pointer g = j.val := pointer.trans time
      exact (congrArg (w.sources c.family.valueSource) atCycle).trans (source j time)
    obtain ⟨low, high, delta⟩ := claims c hc
    have trace := trace_value admitted.logT c w inside zero low high delta
    exact crossing_residuals admitted.logT c data (fun _ => table.deltaColumn F128) trace low high
  refine ⟨truth, ?_⟩
  intro o ho
  obtain ⟨accepted, kept, split, checked⟩ :=
    plan.input_of_machine_run input data truth selected valid o ho
  refine ⟨accepted, kept, split, checked, ?_⟩
  have count := (placed_run plan.source input data truth o ho).2.2
  intro slot present
  exact congrArg (fun n => List.replicate n slot.alpha) (count slot present)

end BinaryJoltQed.Piop.Composition.Epoch1.Native
