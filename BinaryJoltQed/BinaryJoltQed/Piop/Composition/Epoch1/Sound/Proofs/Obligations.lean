import Batteries.Tactic.OpenPrivate
import BinaryJoltQed.Piop.Composition.Epoch1.Sound.Obligations
import BinaryJoltQed.Piop.Composition.Proofs.Reduction.LaneRecovery
import BinaryJoltQed.Piop.Composition.Proofs.Machine.Entries
import BinaryJoltQed.Piop.Ports.Proofs.Run.ExtractAgreement

/-!
# Assembling the sheet identities from the six blocks

A soundness tree's state is a statement about the sheets, fixed before any draw. Trees for
several states on the same script and price therefore combine without any new probability
bound. If some group fails, take the first failing group in the order of `Obligations`. Its block
applies, because every earlier group holds, and its tree rejects the sheets.

## Main results

* `LocalChecked.mono`: a tree for a stronger state is a tree for a weaker one.
* `localChecked_of_exchange`: a tree on the exchange after each passing outer transcript gives a
  tree on the whole wire.
* `lanesHold_of_residual`: the lane rows follow from the zero residuals and the earlier groups.
* `identitiesRelation_of_groups`: the six groups and the lane rows give the sheet identities.
* `localIdentities_of_blocks`: the six blocks give `ExtractionRate.LocalIdentities`.
* `outerBlock_of_continuation`: `OuterLaneRecovery.checked_run` gives the outer block.
-/

noncomputable section

namespace BinaryJoltQed.Piop.Composition.Epoch1.Obligations

open scoped ENNReal
open Interactive Interaction OracleComp PFunctor FreeM Verifier Verifier.Transcript
open Spec.Epoch1 (Instance Shape)
open Commitment (Bundle)
open CrossingRegistration
open CrossingRegistration.AdmittedShape (Auxiliary)
open Router.Slots (Checked Errors)
open BinaryDraws (price)
open private OuterBind.front_eval from BinaryJoltQed.Piop.Composition.Proofs.Reduction.BindOuter

/-- A tree whose state is `S` at every node. No move and no challenge makes a false `S` true. -/
private def keep (S : Prop) : {p : OracleProtocolSpec} → {accept : OracleTranscript p → Prop} →
    {draw : QueryImpl (challengeSpec oracleRoles p) ProbComp} → {err : Errors p} →
    (∀ tr, accept tr → S) → RBRSoundnessTree oracleRoles p S accept draw err
  | .pure _, _, _, _, h => .done fun hn ha => hn (h _ ha)
  | .liftBind (.message _) _, _, _, _, h => .messageKeep fun x => keep S fun tr => h ⟨x, tr⟩
  | .liftBind (.oracle _ _) _, _, _, _, h =>
    .proverMove rfl (fun _ => S) (fun hn _ => hn) fun x => keep S fun tr => h ⟨x, tr⟩
  | .liftBind (.challenge _) _, _, _, _, h =>
    .challenge rfl (fun _ => S) (fun hn => by simp [hn]) fun x => keep S fun tr => h ⟨x, tr⟩

/-- Pass a fixed statement through a script unchanged. -/
private theorem held {O M : OracleBundle} {A : Type} {p : OracleProtocolSpec}
    [Choreo.HasUniformChallenges p] {script : Choreo .oracle (.base O) M Unit Unit A p}
    {d : O.Data} {S : Prop} {err : Errors p} :
    Checked script d S (fun _ _ => S) err :=
  ⟨keep S fun _ h => h.2⟩

variable {s : Shape} (off : s.placement.integer = none) (aux : Auxiliary)
  (i : Instance s) (d : (Bundle s).Data)

/-- **Weaken the state of a tree on the wire.** Let `A` imply `B`. A tree that rejects a false
`A` also rejects a false `B`, because a false `B` makes `A` false. -/
theorem LocalChecked.mono {A B : Prop} (h : A → B) (cert : LocalChecked off aux i d A) :
    LocalChecked off aux i d B := by
  unfold LocalChecked Checked at cert ⊢
  obtain ⟨tree⟩ := cert
  exact ⟨tree.weaken (mt h) fun _ x => x⟩

/-- **Lift a tree on the exchange to the whole wire.** The outer batch carries `state` unchanged.
After each passing outer transcript, the exchange tree rejects a false `state`.

The checks of the outer batch still run first. A failed outer check rejects at once.
The price is that of `checked_run`: the outer prices, then `exchangeRate`.
`crates/binary-jolt-verifier/src/verifier/commitments/stream.rs::read_body` -/
theorem localChecked_of_exchange {state : Prop} (next : ExchangeChecked off aux i d state) :
    LocalChecked off aux i d state := by
  let : Choreo.HasUniformChallenges (RunSlots.exchangeWire i) :=
    @GroupedSlots.wireUniform i.frame (ResumeCycles.localTail i).spec
      ⟨(ResumeCycles.localTail i).uniform⟩
  have first : Checked (IndexedOuter.run off i) d state (fun _ _ => state)
      (price (PublicRows.outerRows s)) := held
  have body := Checked.bind_evaluated (q := RunSlots.exchangeWire i)
    (k := OuterBind.callback i (RunSlots.exchange off i (RunSlots.routeAt i d.2)))
    (cost := CompressedBudget.exchangeRate i aux) (post := fun _ _ => True)
    first (fun tr pass => by
      have kept : ((IndexedOuter.run off i).eval d tr).2.2 = d :=
        (OuterBind.handoff off i d tr).2.1
      rw [kept]
      obtain ⟨child⟩ := next tr pass
      refine ⟨child.weaken id ?_⟩
      intro tail valid
      unfold OuterBind.callback at valid
      erw [Choreo.eval_mapBundle] at valid
      exact valid)
  obtain ⟨tree⟩ := body
  refine ⟨tree.weaken (fun h => h) ?_⟩
  intro tr valid
  unfold RunSlots.run OuterBind.run at valid
  erw [OuterBind.front_eval] at valid
  exact ⟨fun chk hc => valid.1 chk (List.mem_append_right _ hc), valid.2⟩

section Lanes

open Bytecode (Configuration BytecodeRow stores)
open Constraints.Run (laneRow crossingBit CrossingLoadsAdmitted)
open Constraints.Run.Epoch1 (CrossingRow RowsStraddle DeltasMatch reconstruct records scanPairs
  laneBase laneRowsHold_iff selectedRowsOfFrame)
open Protocol.Layout (ChunkWidths constraintChunks)
open Protocol.Tables (PublicRows logKRam logKBytecode ofBool laneResidual)
open SheetExtraction (selectedRows rowAt)
open Straddle (Family LinkCycle linkCycleOf TableKeyLinkAt ValueReads ValueHolds CoverageHolds
  tableKey_agrees)
open private Constraints.Run.Epoch1.rank_values from
  BinaryJoltQed.Piop.Ports.Proofs.Run.ExtractAgreement
open private Straddle.decode_kind from BinaryJoltQed.Piop.Straddle.Proofs.Link
open private MachineProof.validSelection from BinaryJoltQed.Piop.Composition.Proofs.Machine.Entries

variable {t : ℕ} (B : Fin (2 ^ t) → Fin 256 → Bool) (w : ChunkWidths)
  (P : PublicRows (logKRam w) (logKBytecode w)) (rows : List CrossingRow)
  (cfg : Configuration) (cycles : ℕ → LinkCycle)
  (decoded : ∀ j : Fin (2 ^ t), cycles j.val =
    linkCycleOf cfg (laneRow cfg B w P j) (laneBase rows B w P j) (Protocol.laneParts B w j))

include decoded in
/-- The rank equation uses the same scan pair as reconstruction, even before the memory
batch bounds the base word. Only the cycle pointer needs a bound here. -/
private theorem live_update {f : Family} (table : Straddle.Table f) (valid : table.Valid)
    (key : ∀ α b u, TableKeyLinkAt t table (fun n => (cycles n).key) α b u)
    (values : ∃ view v, ValueReads table view cycles (scanPairs B w P rows table) v ∧
      ValueHolds table view v) (row : CrossingRow) (mem : row ∈ table.live) :
    Bytecode.straddles row.1.kind.width row.1.offset = true ∧
    (row.1.kind.isStore = true → ∀ r, reconstruct B w P rows row = some r →
      row.2.delta.getD 0 = Straddle.deltaPair r) := by
  obtain ⟨view, v, reads, value⟩ := values
  obtain ⟨g, hg, atRank⟩ := List.mem_filterMap.mp mem
  obtain ⟨⟨h, i⟩, tile, rfl⟩ := Option.map_eq_some_iff.mp atRank
  have live := List.mem_range.mp hg
  have bound := (tableKey_agrees t table valid _ key g live).1
  have here := decoded ⟨(table.row g).cycle, bound⟩
  refine ⟨f.pair_straddles h, ?_⟩
  intro store r found
  change (f.pair h).kind.isStore = true at store
  have fields : f.pair h = r.pair ∧ scanPairs B w P rows table g = r.oldPair ∧
      r.source = (cycles (table.row g).cycle).rdPre := by
    rw [reconstruct, dite_eq_left (f.pair_straddles h)] at found
    cases Option.some.inj found
    refine ⟨rfl, rfl, ?_⟩
    change cycles (table.row g).cycle = _ at here
    rw [here]
    simp only [Straddle.Projected.lift, ite_eq_left store, Constraints.Run.Epoch1.rdPreAt,
      dite_eq_left bound, linkCycleOf, laneBase]
  have delta := (Constraints.Run.Epoch1.rank_values table valid reads value live tile r
    fields.1 fields.2.1 (fun _ => fields.2.2)).2
  have kind : (f.pair h).kind = r.kind := congrArg (·.kind) fields.1
  exact delta (kind ▸ store)

/-- The access kind alone determines the store flag. -/
private theorem store_of_kind {row : BytecodeRow} {k : Bytecode.AccessKind}
    (lines : cfg.ZicclsmLines) (kind : row.accessKind cfg = some k) :
    k.isStore = stores row := by
  unfold BytecodeRow.accessKind at kind
  unfold stores
  cases hv : row.variant with
  | none => simp [hv] at kind
  | some v =>
    simp only [hv, Option.bind_some, Bytecode.Variant.lineFor_eq_withFlags cfg,
      lines.1, lines.2] at kind
    cases v <;> cases kind <;> rfl

include decoded in
/-- When no load is reserved, a crossing cycle must be covered by a store. The kind
coefficient of the key link suffices to identify it. -/
private theorem loads_admitted (scope : cfg.InScope = true)
    (loads : Straddle.Table .load) (storesTable : Straddle.Table .store)
    (valid : storesTable.Valid) (occupied : Bool)
    (empty : occupied = false → loads.census.live = 0)
    (key : ∀ α b u, TableKeyLinkAt t storesTable (fun n => (cycles n).key) α b u)
    (selector : ℕ → Bool) (control : ∀ j : Fin (2 ^ t), selector j.val = crossingBit cfg B w P j)
    (coverage : CoverageHolds F128 t selector [loads.records, storesTable.records]) :
    CrossingLoadsAdmitted cfg occupied B w P := by
  intro absent j cross
  have enabled : cfg.zicclsm = true := by
    unfold crossingBit BytecodeRow.crossesWord at cross
    split at cross
    · exact (Bool.and_eq_true_iff.mp cross).1
    · contradiction
  obtain ⟨table, mem, g, live, ptr⟩ := Straddle.covered_of_straddling
    CharTwo.add_self_eq_zero coverage j.isLt ((control j).trans cross)
  rcases List.mem_cons.mp mem with rfl | mem
  · change g < loads.census.live at live
    rw [empty absent] at live
    exact (Nat.not_lt_zero g live).elim
  obtain rfl := List.mem_singleton.mp mem
  change g < storesTable.census.live at live
  change (storesTable.row g).cycle = j.val at ptr
  obtain ⟨⟨h, i⟩, tile⟩ := Option.isSome_iff_exists.mp
    ((storesTable.census.unrank_isSome_iff g).mpr live)
  have link := (tableKey_agrees t storesTable valid _ key g live).2 (Family.store.pair h)
    (by simp [Straddle.Table.pairAt, tile])
  rw [ptr, decoded j] at link
  have member : (Family.store.pair h).kind ∈ Family.store.kinds :=
    (show ∀ p ∈ Family.store.pairs, p.kind ∈ Family.store.kinds by decide) _ (List.get_mem _ _)
  have kind := Straddle.decode_kind member ((laneRow cfg B w P j).accessKind cfg) link.code
  rw [← store_of_kind cfg ⟨enabled, Router.Slots.Routing.no_expansion cfg scope⟩ kind]
  exact (show ∀ k ∈ Family.store.kinds, k.isStore = true by decide) _ member

/-- Transfer the routed sum to the reconstructed history, select the fetched rows using
residual one, and remove the crossing correction using coverage parity. -/
private theorem lanes_of_history (low : Rv64i.Word) (load : Bool) (scope : cfg.InScope = true)
    (encoded : Protocol.Configured.RowsEncoded cfg low P)
    {prog : Rv64i.Program} (listed : Constraints.Run.ListsProgram cfg prog low P)
    (chunks : Protocol.ChunksOneHot w (fun j c => (ofBool (B j c) : F128)))
    (straddling : RowsStraddle rows) (deltas : DeltasMatch B w P rows)
    (admitted : CrossingLoadsAdmitted cfg load B w P)
    (parity : ∀ j : Fin (2 ^ t),
      (Rv64i.StraddleRecord.recordsAt (records B w P rows) j.val).length % 2 =
        (crossingBit cfg B w P j).toNat)
    (zero : ∀ a j, laneResidual Protocol.Encoding.theta
      (Constraints.Run.Epoch1.routedWitness w (fun j c => ofBool (B j c)) rows P
        (Router.Slots.canonicalRoutes cfg w low load)) a j = 0) :
    Constraints.Run.Epoch1.LaneRowsHold cfg w (fun j c => (ofBool (B j c) : F128)) rows P low := by
  let bits := fun j c => (ofBool (B j c) : F128)
  let rs := records B w P rows
  let rt := Router.Slots.canonicalRoutes cfg w low load
  have counts := Constraints.Run.Epoch1.familyCount_eq (R := F128) B w P rows straddling
  have read := (Constraints.Run.Epoch1.history_eq_of_deltasMatch B w P rows straddling deltas bits).2.2
  have sources : Constraints.Run.Epoch1.source w bits rows P cfg.zicclsm rt.straddleLoad =
      Constraints.Run.source w bits rs P cfg.zicclsm rt.straddleLoad := by
    funext r s j
    cases r <;> simp only [Constraints.Run.Epoch1.source, Constraints.Run.source, counts, read, rs]
  have same : Constraints.Run.Epoch1.routedWitness w bits rows P rt =
      Constraints.Run.routedWitness w bits rs P rt := by
    funext c j
    rw [Constraints.Run.Epoch1.routedWitness, Constraints.Run.routedWitness, sources]
  change ∀ a j, laneResidual Protocol.Encoding.theta
    (Constraints.Run.Epoch1.routedWitness w bits rows P rt) a j = 0 at zero
  rw [same] at zero
  have hot := Constraints.Run.hot_of_embed (bits := bits) B w (fun _ _ => rfl) chunks
  have realize := (Router.Slots.canonical_routes_realize_witness cfg w P low scope load).2
  obtain ⟨C, embed, columns⟩ := realize F128 _ B rs hot (fun j => by
    obtain ⟨bound, fetch⟩ := Protocol.bytecodeRowSelected_bytecodeIndex (R := F128) w B j
      (fun c hc => hot j c (by simp [constraintChunks, hc]))
    have valid := MachineProof.validSelection encoded B rs rt j ⟨_, bound⟩ fetch (zero 1 j)
    obtain ⟨_, row, _, _, stored⟩ := listed _ valid
    exact ⟨_, row, rfl, stored⟩) admitted
  have eq : C = B := Constraints.Run.embedded_unique embed (fun _ _ => rfl)
  subst C
  apply (laneRowsHold_iff B w P rows straddling deltas cfg bits low).mpr
  refine ⟨B, fun _ _ => rfl, fun j a => ?_⟩
  have cancel : Constraints.Run.crossingCorrection (R := F128) cfg B w rs P j = 0 := by
    unfold Constraints.Run.crossingCorrection
    split
    · rw [add_assoc, Constraints.Run.familyCount_sum, CharP.cast_eq_mod F128 2]
      unfold rs
      rw [parity]
      cases crossingBit cfg B w P j <;> simp [ofBool, CharTwo.add_self_eq_zero]
    · rfl
  refine (Protocol.laneResidual_eq_residual (Constraints.Run.routedWitness w bits rs P rt)
    _ j ?_ a).symm.trans (zero a j)
  intro c hc
  simpa only [cancel, ite_self, add_zero] using columns c hc j

/-- Reindex the reader's routed residuals to the public trace and selected layout. -/
private theorem selected_residual (i : Instance s) (d : (Bundle s).Data)
    (residual : LaneResidualZero i d) (pub : HEq (selectedRows i) i.base.pub) :
    let B := d.2 ⟨0, Nat.two_pow_pos _⟩
    let tables := i.frame.decodeTable d.2
    let rows := (tables .load).live ++ (tables .store).live
    let rt := Router.Slots.canonicalRoutes s.configuration i.frame.widths
      i.base.lowestAddress.toBitVec ((portGeometry i.frame).occupied .load)
    ∀ a j, laneResidual Protocol.Encoding.theta
      (Constraints.Run.Epoch1.routedWitness i.frame.widths (fun j c => ofBool (B j c))
        rows (selectedRows i) rt) a j = 0 := by
  intro B tables rows rt
  let r := Commitment.reader i
  have move (n : ℕ) (u : ChunkWidths) (p : PublicRows (logKRam u) (logKBytecode u))
      (config : Configuration) (address : Rv64i.Word)
      (ht : n = s.logT) (hw : u = i.frame.widths) (hp : HEq p (selectedRows i))
      (hc : config = s.configuration) (ha : address = i.base.lowestAddress.toBitVec) :
      (∀ a j, laneResidual Protocol.Encoding.theta
        (Constraints.Run.Epoch1.routedWitness u
          (fun j c => ofBool (B (Fin.cast (congrArg (2 ^ ·) ht) j) c)) rows p
          (Router.Slots.canonicalRoutes config u address ((portGeometry i.frame).occupied .load)))
            a j = 0) →
        ∀ a j, laneResidual Protocol.Encoding.theta
          (Constraints.Run.Epoch1.routedWitness i.frame.widths (fun j c => ofBool (B j c))
            rows (selectedRows i) rt) a j = 0 := by
    subst n u config address
    obtain rfl := eq_of_heq hp
    exact id
  apply move _ _ r.program.pub _ _ r.time.symm r.widths.symm (r.pub.trans pub.symm)
    r.config (congrArg UInt64.toBitVec r.low)
  unfold LaneResidualZero at residual
  rw [IndexedOuter.witness_eq] at residual
  exact residual

/-- **The lane rows follow from the zero residuals.** Let every lane residual of the routed
witness be zero. Let the chunk, bytecode, slot and cycle groups hold. Then the lane rows hold.

Read the premises in order. The residuals are those of the routed witness. The routes select
through one-hot chunks, which needs `ChunksHold`. The crossing values make the committed
increments the reconstructed ones, and the coverage identity cancels the crossing term on
control bit 3. Both come from `SlotCycleHolds`. `BytecodeHolds` supplies the public rows'
entry and final row. The statement makes no draw and reads no transcript.
`crates/binary-jolt-verifier/src/public/routes.rs::RouteTensors::lane`,
`crates/binary-jolt-verifier/src/public/routes/builder.rs::Builder::collect` -/
theorem lanesHold_of_residual (i : Instance s) (d : (Bundle s).Data)
    (residual : LaneResidualZero i d) (chunks : ChunksHold i d.2) (bytecode : BytecodeHolds i d.2)
    (slots : SlotCycleHolds i d.2) :
    LanesHold i d.2 := by
  let f := i.frame
  let B := d.2 ⟨0, Nat.two_pow_pos _⟩
  let P := selectedRows i
  let tables := f.decodeTable d.2
  let rows := (tables .load).live ++ (tables .store).live
  let cycles := fun n => (rowAt i d.2 (Fin.ofNat _ n)).1
  let selector := fun n => (rowAt i d.2 (Fin.ofNat _ n)).2
  have index (j : Fin (2 ^ s.logT)) : Fin.ofNat (2 ^ s.logT) j.val = j :=
    Fin.ext (Nat.mod_eq_of_lt j.isLt)
  have decoded (j : Fin (2 ^ s.logT)) : cycles j.val =
      linkCycleOf s.configuration (laneRow s.configuration B f.widths P j)
        (laneBase rows B f.widths P j) (Protocol.laneParts B f.widths j) :=
    congrArg Prod.fst (congrArg (rowAt i d.2) (index j))
  have control (j : Fin (2 ^ s.logT)) :
      selector j.val = crossingBit s.configuration B f.widths P j :=
    congrArg Prod.snd (congrArg (rowAt i d.2) (index j))
  obtain ⟨key, values, coverage⟩ := slots
  have valid (family : Family) : (tables family).Valid :=
    ⟨f.census_live_le_ranks family, f.ranks_le_pow family⟩
  have updates (row : CrossingRow) (mem : row ∈ rows) :
      Bytecode.straddles row.1.kind.width row.1.offset = true ∧
      (row.1.kind.isStore = true → ∀ r, reconstruct B f.widths P rows row = some r →
        row.2.delta.getD 0 = Straddle.deltaPair r) := by
    obtain ⟨family, live⟩ : ∃ family, row ∈ (tables family).live :=
      (List.mem_append.mp mem).elim (fun h => ⟨.load, h⟩) (fun h => ⟨.store, h⟩)
    exact live_update B f.widths P rows s.configuration cycles decoded (tables family)
      (valid family) (key family) (values family) row live
  have straddling : RowsStraddle rows := fun row mem => (updates row mem).1
  have deltas : DeltasMatch B f.widths P rows := fun row mem => (updates row mem).2
  have admitted := loads_admitted B f.widths P rows s.configuration cycles decoded i.scope
    (tables .load) (tables .store) (valid .store) ((portGeometry f).occupied .load)
    (fun absent => by
      have bound := (valid .load).1
      change (f.ranks .load != 0) = false at absent
      have empty : f.ranks .load = 0 := by simpa using absent
      exact Nat.eq_zero_of_le_zero (bound.trans_eq empty))
    (key .store) selector control coverage
  obtain ⟨pub, low, _, _, instanceValid⟩ := selectedRowsOfFrame f i.base i.source
    i.sourceProgram rfl i.baseChecks.2.2.1 i.selectedLayout i.baseChecks.2.1
  rw [low] at instanceValid
  unfold LanesHold
  simp only [low]
  refine lanes_of_history B f.widths P rows s.configuration i.base.lowestAddress.toBitVec
    ((portGeometry f).occupied .load) i.scope instanceValid.encoded instanceValid.lists
    chunks straddling deltas admitted ?_ (selected_residual i d residual pub)
  intro j
  rw [Constraints.Run.Epoch1.recordsAt_length_eq_coverCount B f.widths P rows
    (tables .load) (tables .store) rfl straddling, ← control j]
  have parity := Straddle.coverage_parity CharTwo.add_self_eq_zero coverage j.val j.isLt
  simp only [List.map_cons, List.map_nil, List.sum_cons, List.sum_nil, add_zero] at parity
  exact parity

end Lanes

/-- **The groups give the sheet identities.** The conjuncts of
`SheetExtraction.identitiesRelation` are exactly those of the six groups and the lane rows,
in another order. -/
theorem identitiesRelation_of_groups (sheets : s.Sheets) (chunks : ChunksHold i sheets)
    (bytecode : BytecodeHolds i sheets) (slots : SlotCycleHolds i sheets)
    (lanes : LanesHold i sheets) (memory : MemoryHolds i sheets)
    (integer : IntegerClauseHolds i sheets) :
    SheetExtraction.identitiesRelation i sheets := by
  obtain ⟨entry, finalRow⟩ := bytecode
  obtain ⟨keys, values, coverage⟩ := slots
  obtain ⟨outputs, protect, bounds⟩ := memory
  exact ⟨chunks, entry, finalRow, outputs, protect, lanes, bounds, keys, values, coverage,
    integer⟩

/-- **The six blocks give the local identities.** If every block holds at every instance and
every sheet datum, then `ExtractionRate.LocalIdentities off aux` holds.

The proof splits on the first group that fails. Its block applies because every earlier group
holds, and its tree rejects a false group. A false group makes `identitiesRelation` false.
If no group fails, the integer block's tree serves, with a true state.
The lane rows come from `lanesHold_of_residual` before the memory block.
`crates/binary-jolt-verifier/src/verifier/commitments/stream.rs::read_body` -/
theorem localIdentities_of_blocks
    (outer : ∀ i d, OuterBlock off aux i d) (reduction : ∀ i d, ReductionBlock off aux i d)
    (bytecode : ∀ i d, BytecodeBlock off aux i d) (slots : ∀ i d, SlotCycleBlock off aux i d)
    (memory : ∀ i d, MemoryBlock off aux i d) (integer : ∀ i d, IntegerBlock off aux i d) :
    ExtractionRate.LocalIdentities off aux := by
  intro i d
  change LocalChecked off aux i d (SheetExtraction.identitiesRelation i d.2)
  by_cases r : LaneResidualZero i d
  swap
  · exact LocalChecked.mono off aux i d (fun h => (r h).elim) (outer i d)
  by_cases c : ChunksHold i d.2
  swap
  · exact LocalChecked.mono off aux i d (fun h => (c h).elim) (reduction i d r)
  by_cases b : BytecodeHolds i d.2
  swap
  · exact LocalChecked.mono off aux i d (fun h => (b h).elim) (bytecode i d r c)
  by_cases sl : SlotCycleHolds i d.2
  swap
  · exact LocalChecked.mono off aux i d (fun h => (sl h).elim) (slots i d r c b)
  have l := lanesHold_of_residual i d r c b sl
  by_cases m : MemoryHolds i d.2
  swap
  · exact LocalChecked.mono off aux i d (fun h => (m h).elim) (memory i d r c b sl l)
  exact LocalChecked.mono off aux i d (identitiesRelation_of_groups i d.2 c b sl l m)
    (integer i d r c b sl l m)

/-- **The outer block from the native continuation.** If the exchange rejects every false slot
input after each passing outer transcript, then the outer block holds.

`OuterLaneRecovery.NativeContinuation` is that exchange tree, with the route read from the
sheets. `OuterLaneRecovery.checked_run` grafts it onto the outer batch's tree.
`crates/binary-jolt-verifier/src/verifier/outer.rs::verify_batch` -/
theorem outerBlock_of_continuation
    (next : OuterLaneRecovery.NativeContinuation off i (RunSlots.routeAt i d.2) aux d) :
    OuterBlock off aux i d :=
  OuterLaneRecovery.checked_run off i (RunSlots.routeAt i d.2) aux d next

end BinaryJoltQed.Piop.Composition.Epoch1.Obligations
