import BinaryJoltQed.Piop.Ports.Proofs.Run.SailReplay
import BinaryJoltQed.Spec.Proofs.Straddle.Epoch1

/-!
# Live crossing classes of the lifted Sail run

A crossing step determines a kind and a byte offset. The window and the lane agree on
the offset, and the configured row preserves the kind, including loads to register zero.
Parity supplies a record with that pair. Its public tile supplies a class-local index.
The image of those indices under the cycle pointer covers all steps of the class, even
when several records point to the same step.
-/

namespace BinaryJoltQed.Constraints.Run.Epoch1

open BinaryJoltQed.Bytecode (Configuration BytecodeRow BaseWords SourceParts straddles)
open BinaryJoltQed.Piop.Composition (machineWindow publicRows)
open BinaryJoltQed.Piop.Composition.MachineProof (atDimensions selectedRows windowFields)
open BinaryJoltQed.Piop.Reduce.Ports (StraddlePair)
open BinaryJoltQed.Piop.Straddle
open BinaryJoltQed.Protocol (boolTable laneParts)
open BinaryJoltQed.Protocol.Layout (ChunkWidths)
open BinaryJoltQed.Protocol.Tables (PublicRows logKRam logKBytecode ofBool bitHom mapTable)
open BinaryJoltQed.Rv64i hiding ofBool
open BinaryJoltQed.Rv64i.StraddleRecord (recordsAt)
open BinaryJoltQed.Spec (AdmissibleRun Instance Shape haltPc ramImage sailInit)
open BinaryJoltQed.Spec.Epoch1 (classCount classType classType_straddlePair
  classCount_crossing_eq_zero straddleClassOf straddlePairOf straddleType_classType)
open BinaryJoltQed.Verifier.Transcript (F128)
open private lower_of_base_instruction from BinaryJoltQed.Cycle.M
open private replayFetch replayObligations replayPc from
  BinaryJoltQed.Piop.Ports.Proofs.Run.ReplayStep
open private pairOf_fetch crossingCountOf from BinaryJoltQed.Spec.Proofs.Counts.Epoch1

/-- Under Zicclsm the row and the source instruction select the same discard kind. -/
private theorem loadKind {cfg : Configuration} (lines : cfg.ZicclsmLines)
    (low pc : Word) (op : LoadOp) (rd a : Reg) (imm : BitVec 12) :
    (rowOf low pc (.load op rd a imm)).accessKind cfg =
      (Instr.load op rd a imm).accessKind := by
  by_cases discard : rd = 0 <;> cases op <;>
    simp only [Instr.accessKind, rowOf, BytecodeRow.accessKind, sourceRow, discard, ↓reduceIte,
      Option.bind_some, Bytecode.Variant.lineFor_eq_withFlags cfg, lines.1, lines.2] <;> rfl

/-- The odd bucket has a member. Agreement fixes both fields of that member's class.
`crates/binary-jolt-prover/src/stages/link/ports/straddle.rs::straddle_class` -/
private theorem recordOfPair {K : ℕ} {cfg : Configuration} {prog : Program} {w : Window K}
    {σ : State K} {i : Instr} {bc : BytecodeRow} {base : BaseWords} {parts : SourceParts}
    {rs : List StraddleRecord} {cycle : ℕ} {pair : StraddlePair}
    (lines : cfg.ZicclsmLines) (enabled : w.zicclsm = true)
    (lower : Configured.lower cfg w.lowestAddress σ.pc i = some bc)
    (ob : Obligations prog w σ bc base parts)
    (lane : Lane.CycleRelation (Configured.laneWords cfg w.lowestAddress bc base parts))
    (checked : StraddleObligations cfg σ bc base parts rs cycle)
    (hit : crossingPair w σ i = some pair) :
    ∃ r ∈ recordsAt rs cycle, r.pair = pair := by
  have member (width : ℕ) (hw : bc.accessWidth = some width)
      (kind : bc.accessKind cfg = i.accessKind)
      (eq : (if 8 < parts.pos.toNat % 8 + width then
          i.accessKind.map (fun k => (⟨k, parts.pos.toNat % 8⟩ : StraddlePair))
        else none) = some pair) :
      ∃ r ∈ recordsAt rs cycle, r.pair = pair := by
    split at eq
    · rename_i cross
      have hc : straddles width (parts.pos.toNat % 8) = true := by
        rw [straddles, decide_eq_true_eq]
        exact ⟨Nat.mod_lt _ (by decide), cross⟩
      obtain ⟨r, head, agree⟩ := checked.head_of_crossing lines.1 hw hc
      rw [← kind, agree.kind, Option.map_some] at eq
      refine ⟨r, List.mem_of_mem_head? head, ?_⟩
      rw [StraddleRecord.pair, agree.offset]
      exact Option.some.inj eq
    · contradiction
  have access : i.isAccess = true := by cases i <;> first | rfl | simp [crossingPair] at hit
  have baseOp : i.inM = false := by cases i <;> first | rfl | contradiction
  rw [(lower_of_base_instruction _ _ _ _ baseOp).1] at lower
  cases lower
  have dec := (Configured.laneWords_relation _ _ _ _ _ ob.pos).mp lane
  cases i with
  | load op rd a imm =>
    have addr := ((Configured.load_decoded_zicclsm lines _ _ _ _ _ _ _ _).mp dec).1
    have loc : w.locate (σ.read a + sext imm) op.width =
        some (⟨parts.ramIndex.toNat, ob.ramIndex⟩, parts.pos.toNat % 8) := by
      apply Configured.locate_of_checked_address enabled lines.1 checked (load_access_width ..)
        (by cases op <;> simp [LoadOp.width])
      rw [addr, ob.rs2, rowOf_load_rs2, add_sub_lowestAddress]
    apply member op.width (load_access_width ..) (loadKind lines w.lowestAddress σ.pc op rd a imm)
    simpa only [crossingPair, loc] using hit
  | store op src a imm =>
    have addr := ((Configured.store_decoded_zicclsm lines _ _ _ _ _ _ _ _).mp dec).1
    have loc : w.locate (σ.read a + sext imm) op.width =
        some (⟨parts.ramIndex.toNat, ob.ramIndex⟩, parts.pos.toNat % 8) := by
      apply Configured.locate_of_checked_address enabled lines.1 checked (store_access_width ..)
        (by cases op <;> simp [StoreOp.width])
      rw [addr, ob.rs2, rowOf_store_rs2, add_sub_lowestAddress]
    apply member op.width (store_access_width ..)
      (store_access_kind cfg w.lowestAddress σ.pc op src a imm)
    simpa only [crossingPair, loc] using hit
  | _ => contradiction

/-- Transport the Sail access calculation to the window indexed by the admitted widths. -/
private theorem sailPair {shape : Shape} (inst : Instance shape) {s : SailState}
    (inside : Spec.WithinWindow inst s)
    {σ : State (2 ^ logKRam inst.admitted.widths)}
    (rep : Represents inst.source (ramImage inst.base) (machineWindow inst) σ s)
    {i : Instr} (fetch : inst.source σ.pc = some i) :
    straddlePairOf inst.source s = crossingPair (machineWindow inst) σ i := by
  have bridge := (atDimensions inst (fun w _ => ∀ state,
    Represents inst.source (ramImage inst.base) w state s →
    ∀ instr, inst.source state.pc = some instr →
      straddlePairOf inst.source s = crossingPair w state instr)).mpr
    (fun _ represented instr found => pairOf_fetch represented inside instr found)
  exact bridge σ rep i fetch

/-- The family tag and the public index distinguish classes even when they share an offset. -/
private theorem sameIndex {f : Family} {a b : Fin f.flagCount}
    (eq : classType f a = classType f b) : a = b := by
  cases f with
  | load =>
    exact Fin.ext (congrArg Fin.val (Full.Epoch1.RecordType.straddleLoad.inj eq))
  | store =>
    exact Fin.ext (congrArg Fin.val (Full.Epoch1.RecordType.straddleStore.inj eq))

/-- Follow a reconstructed record back through the public tile. Its class-local rank
points to the original cycle, regardless of the other records in the same bucket.
`crates/binary-jolt-arith/src/family/capacity/entries.rs::RecordEntries::class_tiles` -/
private theorem rankOfRecord {T : ℕ} {B : Fin T → Fin 256 → Bool} {widths : ChunkWidths}
    {pub : PublicRows (logKRam widths) (logKBytecode widths)} {rows : List CrossingRow}
    (tables : ∀ family : Family, Table family)
    (layout : rows = (tables .load).live ++ (tables .store).live)
    {cycle : ℕ} {r : StraddleRecord} (mem : r ∈ recordsAt (records B widths pub rows) cycle)
    (f : Family) (h : Fin f.flagCount) (pair : r.pair = f.pair h) :
    ∃ g i, (tables f).census.unrank g = some (h, i) ∧ ((tables f).row g).cycle = cycle := by
  obtain ⟨contains, time⟩ := List.mem_filter.mp mem
  obtain ⟨row, live, found⟩ := List.mem_filterMap.mp contains
  obtain ⟨other, member⟩ : ∃ family, row ∈ (tables family).live := by
    rw [layout] at live
    exact (List.mem_append.mp live).elim (fun m => ⟨.load, m⟩) (fun m => ⟨.store, m⟩)
  obtain ⟨g, _, atRank⟩ := List.mem_filterMap.mp member
  obtain ⟨⟨a, i⟩, tile, rfl⟩ := Option.map_eq_some_iff.mp atRank
  have fields : r.pair = other.pair a ∧ r.cycle = ((tables other).row g).cycle := by
    rw [reconstruct, dite_eq_left (other.pair_straddles a)] at found
    cases Option.some.inj found
    exact ⟨rfl, rfl⟩
  have cls : classType other a = classType f h := by
    have eq := straddleType_classType other a
    rw [← fields.1, pair, straddleType_classType] at eq
    exact Option.some.inj eq.symm
  have familyEq : other = f := by
    cases other <;> cases f <;> first | rfl | simp [classType] at cls
  subst other
  have index := sameIndex cls
  subst a
  exact ⟨g, i, tile, fields.2.symm.trans (eq_of_beq time)⟩

/-- Distinct steps have distinct cycle numbers. The image of all local indices can
only shrink if several of their records point to the same cycle. -/
private theorem countCoveredClass {n : ℕ} {f : Family} (table : Table f) (h : Fin f.flagCount)
    (steps : Finset (Fin n))
    (cover : ∀ j ∈ steps, ∃ g i, table.census.unrank g = some (h, i) ∧
      (table.row g).cycle = j.val) :
    steps.card ≤ table.census.count h := by
  let pointer := fun i => (table.census.rank h i).map fun g => (table.row g).cycle
  let localRanks := Finset.range (table.census.count h)
  calc
    steps.card ≤ (localRanks.image pointer).card := by
      apply Finset.card_le_card_of_injOn (fun j : Fin n => some j.val)
      · intro j hj
        obtain ⟨g, i, tile, cycle⟩ := cover j hj
        refine Finset.mem_image.mpr ⟨i, Finset.mem_range.mpr (table.census.unrank_lt tile), ?_⟩
        simp only [pointer, table.census.rank_unrank tile, Option.map_some, cycle]
      · exact fun _ _ _ _ eq => Fin.ext (Option.some.inj eq)
    _ ≤ localRanks.card := Finset.card_image_le
    _ = table.census.count h := Finset.card_range _

variable {F : Type} [Field F] [CharP F 2] [DecidableEq F] {rows : List CrossingRow}

/-- Count only the represented pre-states of retired steps. If misalignment is disabled,
the alignment rule already excludes every crossing. -/
private theorem liftedCount {shape : Shape} (inst : Instance shape)
    {B : Fin (2 ^ shape.logT) → Fin 256 → Bool}
    {bits : Fin (2 ^ shape.logT) → Fin 256 → F}
    (embed : ∀ j c, bits j c = ofBool (B j c))
    (hot : Machine.Run.Hot inst.admitted.widths B)
    (entry : Protocol.EntryPc inst.admitted.widths bits (publicRows inst))
    (final : FinalRowHalts shape.configuration inst.admitted.widths (publicRows inst)
      inst.statement.panic)
    (laneRows : LaneRowsHold shape.configuration inst.admitted.widths bits rows (publicRows inst)
      inst.base.lowestAddress.toBitVec)
    (tables : ∀ family : Family, Table family)
    (layout : rows = (tables .load).live ++ (tables .store).live)
    (straddling : RowsStraddle rows)
    (deltas : DeltasMatch B inst.admitted.widths (publicRows inst) rows)
    (checked : ∀ t : Fin (2 ^ shape.logT), StraddleObligations shape.configuration
      (stateAt B inst.admitted.widths (publicRows inst) rows shape.configuration t.val)
      (laneRow shape.configuration B inst.admitted.widths (publicRows inst) t)
      (laneBase rows B inst.admitted.widths (publicRows inst) t)
      (laneParts B inst.admitted.widths t)
      (records B inst.admitted.widths (publicRows inst) rows) t.val)
    {n : ℕ} (hn : n ≤ 2 ^ shape.logT) {states : Fin (n + 1) → SailState}
    (execution : AdmissibleRun inst n states)
    (reps : ∀ j, Represents inst.source (ramImage inst.base) (machineWindow inst)
      (extract shape.configuration inst.admitted.widths bits rows (publicRows inst)
        (Fin.castLE (Nat.succ_le_succ hn) j)) (states j))
    (f : Family) (h : Fin f.flagCount) :
    classCount inst.source states (classType f h) ≤ (tables f).census.count h := by
  have crossing := Option.isSome_of_eq_some (classType_straddlePair f h)
  by_cases enabled : shape.configuration.zicclsm = true
  · rw [crossingCountOf crossing]
    apply countCoveredClass (tables f) h
    intro j hj
    have hit := (Finset.mem_filter.mp hj).2
    let t : Fin (2 ^ shape.logT) := ⟨j.val, j.isLt.trans_le hn⟩
    obtain ⟨low, flag⟩ := windowFields inst
    have ordinary : shape.configuration.ap = false :=
      Piop.Router.Slots.Routing.no_expansion _ inst.admitted.validRegistration.1
    have admitted : ValidInstance shape.configuration shape.logT inst.admitted.widths
        (publicRows inst) (machineWindow inst).lowestAddress inst.source := by
      rw [low]
      exact (selectedRows inst).2
    rw [← low] at laneRows
    obtain ⟨C, ec, lanes⟩ := laneRows
    cases embedded_unique embed ec
    have embedded : bits = fun k c => ofBool (B k c) := funext fun k => funext (embed k)
    have first : Protocol.EntryPc inst.admitted.widths (boolTable B) (publicRows inst) := by
      have mapped : bits = mapTable bitHom (boolTable B) :=
        embedded.trans (Protocol.Tables.embed_eq_mapTable B)
      intro i
      apply Run.Sound.bitHom_injective (F := F)
      rw [← Protocol.Tables.pc_map, ← mapped, Protocol.Tables.map_wordBit, entry]
    obtain ⟨i, fetch, lower, _⟩ :=
      (replayFetch (w := machineWindow inst) admitted hot lanes t).2
    rw [← replayPc shape.configuration rows first _ t.isLt.le] at fetch lower
    have rep := reps j.castSucc
    unfold extract at rep
    rw [embedded, Run.Sound.boolOf_embed] at rep
    have pair := sailPair inst (execution.withinWindow j) rep fetch
    rw [straddleClassOf, pair, Option.bind_eq_some_iff] at hit
    obtain ⟨p, access, classified⟩ := hit
    have same : p = f.pair h := Option.some.inj
      (((Spec.Epoch1.straddleType_eq_some_iff _ _).mp classified).symm.trans
        (classType_straddlePair f h))
    obtain ⟨_, k, found, validRow, _⟩ := final
    have ob := replayObligations (w := machineWindow inst) admitted ordinary hot
      ⟨k, found, validRow⟩ lanes straddling deltas t
    obtain ⟨r, mem, matchPair⟩ := recordOfPair (cfg := shape.configuration)
      (w := machineWindow inst) ⟨enabled, ordinary⟩ (flag.trans enabled) lower ob
      ((Lane.holds_witness_iff _).mp (lanes t)) (checked t) access
    exact rankOfRecord tables layout mem f h (matchPair.trans same)
  · rw [classCount_crossing_eq_zero execution enabled crossing]
    exact Nat.zero_le _

/-- **The two crossing cases of the epoch-1 census on the lifted execution.**
The additional header premise identifies the public tile counts. It holds by definition
for the tables decoded by `Spec.Epoch1.PlacedHeader.decodeTable`. The table identities,
lane equations and replay inputs are the same as for `sailReplay_of_liveTables`.
`crates/binary-jolt-arith/src/family/capacity/entries.rs::RecordEntries::class_tiles` -/
theorem crossingCensus_of_liveTables {shape : Shape} (inst : Instance shape)
    {B : Fin (2 ^ shape.logT) → Fin 256 → Bool}
    (bits : Fin (2 ^ shape.logT) → Fin 256 → F)
    (embed : ∀ j c, bits j c = ofBool (B j c))
    (chunks : Protocol.ChunksOneHot inst.admitted.widths bits)
    (entry : Protocol.EntryPc inst.admitted.widths bits (publicRows inst))
    (final : FinalRowHalts shape.configuration inst.admitted.widths (publicRows inst)
      inst.statement.panic)
    (outputs : OutputsAgree inst.admitted.widths bits rows (publicRows inst))
    (protect : ProtectionHolds inst.admitted.widths bits rows (publicRows inst)
      inst.base.protectedWords)
    (laneRows : LaneRowsHold shape.configuration inst.admitted.widths bits rows (publicRows inst)
      inst.base.lowestAddress.toBitVec)
    (integerRows : IntegerRecordsHold shape.configuration inst.admitted.widths bits rows
      (publicRows inst))
    (cycles : ℕ → LinkCycle)
    (decoded : ∀ j : Fin (2 ^ shape.logT), cycles j.val =
      linkCycleOf shape.configuration (laneRow shape.configuration B inst.admitted.widths
        (publicRows inst) j) (laneBase rows B inst.admitted.widths (publicRows inst) j)
        (laneParts B inst.admitted.widths j))
    (tables : ∀ family : Family, Table family)
    (header : Spec.Epoch1.Header shape.configuration shape.logT)
    (tiles : ∀ f h, (tables f).census.count h = header.records.liveCount (classType f h))
    (layout : rows = (tables .load).live ++ (tables .store).live)
    (valid : ∀ f, (tables f).Valid)
    (inside : ∀ f, ∀ g < (tables f).census.live,
      ((tables f).row g).baseWord + 1 < 2 ^ logKRam inst.admitted.widths)
    (key : ∀ f α b u, TableKeyLinkAt shape.logT (tables f) (fun n => (cycles n).key) α b u)
    (values : ∀ f, ∃ view v,
      ValueReads (tables f) view cycles
        (scanPairs B inst.admitted.widths (publicRows inst) rows (tables f)) v ∧
      ValueHolds (tables f) view v)
    (selector : ℕ → Bool)
    (control : ∀ j : Fin (2 ^ shape.logT), selector j.val =
      (laneRow shape.configuration B inst.admitted.widths (publicRows inst) j).crossesWord
        shape.configuration ((laneParts B inst.admitted.widths j).pos.toNat % 8))
    (coverage : CoverageHolds F128 shape.logT selector
      [(tables .load).records, (tables .store).records]) :
    let σ := extract shape.configuration inst.admitted.widths bits rows (publicRows inst)
    ∃ (n : ℕ) (hn : n ≤ 2 ^ shape.logT) (states : Fin (n + 1) → SailState),
      AdmissibleRun inst n states ∧ haltPc inst n = inst.finalPc ∧
      (∀ j : Fin (n + 1), WholeRun.sailRun j.val (sailInit inst) = .ok () (states j)) ∧
      (∀ j, Represents inst.source (ramImage inst.base) (machineWindow inst)
        (σ (Fin.castLE (Nat.succ_le_succ hn) j)) (states j)) ∧
      Halted inst.source (σ ⟨n, Nat.lt_succ_of_le hn⟩) ∧
      (∀ j : Fin (n + 1), j.val < n →
        ¬ Halted inst.source (σ (Fin.castLE (Nat.succ_le_succ hn) j))) ∧
      σ ⟨n, Nat.lt_succ_of_le hn⟩ = σ (Fin.last _) ∧
      (∀ p, classCount inst.source states (.straddleLoad p) ≤
        header.records.liveCount (.straddleLoad p)) ∧
      (∀ p, classCount inst.source states (.straddleStore p) ≤
        header.records.liveCount (.straddleStore p)) := by
  intro σ
  obtain ⟨n, hn, states, execution, pc, prefixes, reps, halted, before, same⟩ :=
    sailReplay_of_liveTables inst bits embed chunks entry final outputs protect laneRows
      integerRows cycles decoded tables layout valid inside key values selector control coverage
  refine ⟨n, hn, states, execution, pc, prefixes, reps, halted, before, same, ?_⟩
  have admitted := (selectedRows inst).2
  have hot := hot_of_embed B inst.admitted.widths embed chunks
  have ramExp : logKRam inst.admitted.widths ≤ 61 := by have := admitted.dims.ram.2; omega
  obtain ⟨⟨straddling, _, C, ec, deltas, _⟩, checked⟩ :=
    straddleRecordsHold_of_liveTables B inst.admitted.widths (publicRows inst) rows
      shape.configuration admitted.encoded admitted.lists ramExp hot cycles decoded bits embed
      tables layout valid inside key values selector control coverage
  cases embedded_unique embed ec
  have bound (f : Family) (h : Fin f.flagCount) :
      classCount inst.source states (classType f h) ≤ header.records.liveCount (classType f h) :=
    (liftedCount inst embed hot entry final laneRows tables layout straddling deltas checked
      hn execution reps f h).trans_eq (tiles f h)
  constructor
  · intro p
    exact bound .load (p.cast (by decide))
  · intro p
    exact bound .store (p.cast (by decide))

end BinaryJoltQed.Constraints.Run.Epoch1
