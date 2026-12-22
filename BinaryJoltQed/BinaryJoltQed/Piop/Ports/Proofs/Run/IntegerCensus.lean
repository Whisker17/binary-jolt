import BinaryJoltQed.Piop.Ports.Proofs.Run.SailReplay
import BinaryJoltQed.Spec.Proofs.Straddle.Epoch1
import BinaryJoltQed.Spec.Proofs.SlotBound

/-!
# Integer capacity of the epoch-1 Sail prefix

Each active M instruction selects an advice row. Coverage supplies a live pointer
and membership fixes its opcode. Counting distinct cycle numbers in each decoded
opcode bucket tolerates several ranks pointing to the same cycle. The dyadic tiles
give the live counts, while the selected BitZ plan covers the declared capacities.
-/

namespace BinaryJoltQed.Constraints.Run.Epoch1

open Interactive
open BinaryJoltQed.Piop.Composition (machineWindow publicRows)
open BinaryJoltQed.Piop.Composition.MachineProof (adviceCode selectedRows windowFields)
open BinaryJoltQed.Piop.Integer.Records (MOpcode)
open BinaryJoltQed.Piop.Integer.Bridge
open BinaryJoltQed.Protocol (boolTable)
open BinaryJoltQed.Protocol.Tables (ofBool bitHom mapTable)
open BinaryJoltQed.Rv64i (Represents)
open BinaryJoltQed.Spec (Instance Shape BitzPlan bitzPlanAdmitted selectedPlan selectedSlots
  fetchedInstruction sailPc ramImage integerCount opcodeIndexInjective)
open BinaryJoltQed.Spec.Epoch1 (PlacedHeader classCount)
open private rankOrder countBound from BinaryJoltQed.Spec.Proofs.Straddle.Epoch1
open private catalogue from BinaryJoltQed.Spec.Proofs.Ranks
open private classRepresentative from BinaryJoltQed.Spec.Proofs.RunHeader
open private classOf from BinaryJoltQed.Spec.Proofs.Counts
open private replayFetch replayPc from BinaryJoltQed.Piop.Ports.Proofs.Run.ReplayStep
open private MachineProofs.advice_iff from BinaryJoltQed.Piop.Integer.Bridge.Proofs.Bridge.Machine
open private immediate_of_mode from BinaryJoltQed.Piop.Composition.Configured.Proofs.Integer
open private integerRecord_iff_eval from BinaryJoltQed.Piop.Integer.Proofs.Configured.Trace

/-- The epoch-1 rank permutation enumerates precisely the live portion of each class.
`crates/binary-jolt-arith/src/family/dyadic_tiles.rs::DyadicTiledTable::from_counts` -/
private theorem liveRanks (frame : PlacedHeader) (op : MOp) :
    (frame.integerRanks.filter fun x => x.1 = op).length =
      frame.header.integerCount (MOpcode.index op) := by
  rw [((rankOrder frame).filter (fun x => x.1 = op)).length_eq, List.filter_flatMap]
  let group := fun a : MOp =>
    (List.range (frame.header.integerCount (MOpcode.index a))).map (Prod.mk a)
  have keep (xs : List MOp) :
      (xs.flatMap fun a => (group a).filter fun x => x.1 = op) =
        (xs.filter fun a => op = a).flatMap group := by
    induction xs with
    | nil => rfl
    | cons a xs ih =>
      rw [List.flatMap_cons, ih]
      by_cases h : op = a
      · subst a; simp [group, List.filter_map, Function.comp_def]
      · simp [group, List.filter_map, h, Ne.symm h]
  rw [keep, catalogue]
  simp [group]

/-- The absent layout decodes no records. Otherwise the decoder visits each rank once. -/
private theorem decodedBound (frame : PlacedHeader) (sheets : frame.Sheets) (op : MOp) :
    ((frame.decodeInteger sheets).filter fun r => r.op = op).length ≤
      frame.header.integerCount (MOpcode.index op) := by
  rw [← liveRanks frame op]
  unfold PlacedHeader.decodeInteger
  cases frame.placement.integer with
  | none => simp
  | some layout =>
    simp only [Option.toList_some, List.flatMap_cons, List.flatMap_nil, List.append_nil,
      List.filter_map, List.length_map, Function.comp_def]
    have erase := congrArg (fun xs : List (MOp × ℕ) =>
      (xs.filter fun x => x.1 = op).length) (List.zipIdx_map_fst 0 frame.integerRanks)
    simp only [List.filter_map, List.length_map, Function.comp_def] at erase
    exact erase.le

/-- Only the cycle selected by one fixed rank is unique. Coverage may choose
any of several live ranks for a given cycle.
`crates/binary-jolt-verifier/src/bitz/bridge/coverage.rs::check_coverage`,
`crates/binary-jolt-verifier/src/bitz/bridge/classes.rs::draw_membership` -/
private theorem pointedRecord {O : OracleBundle} (v : BridgeView O) (d : O.Data)
    (rs : List MRecord) (selected : BytecodeSelected v d) (hot : v.pointer.OneHot v.live d)
    (coverage : ParityCoverage v d) (membership : MembershipHolds v d)
    (size : rs.length = v.live)
    (placed : ∀ i : Fin rs.length,
      let r := rs.get i
      let rank := Fin.castLE (size.le.trans v.live_le) i
      ∃ (j : Fin (2 ^ v.logT)) (localIndex : ℕ), j.val = r.cycle ∧ PointsTo v d rank j ∧
        v.registration.placement.recordAt rank = some (r.op, localIndex))
    (j : Fin (2 ^ v.logT)) (advice : (v.fetchedRow d j).variant = some .ADVICE) :
    ∃ r ∈ rs, r.cycle = j.val ∧ (v.fetchedRow d j).mode = some (.mul r.op) := by
  obtain ⟨active, agree⟩ := MachineProofs.active_rows_of_bridge v d selected hot coverage membership
  obtain ⟨rank, live, points⟩ := active j ((MachineProofs.advice_iff selected j).1.mpr advice)
  have unique (k : Fin (2 ^ v.logT)) (other : PointsTo v d rank k) : j = k := by
    by_contra ne
    have eq := (points j).symm.trans (other j)
    simp [ne] at eq
  let i : Fin rs.length := ⟨rank.val, live.trans_eq size.symm⟩
  obtain ⟨k, localIndex, time, target, location⟩ := placed i
  obtain ⟨t, _, op, _, hit, actual, _, _, mode, _⟩ := agree rank live
  have same : op = (rs.get i).op :=
    (Prod.mk.inj (Option.some.inj (actual.symm.trans location))).1
  refine ⟨rs.get i, List.get_mem _ _, time.symm.trans (congrArg Fin.val (unique k target).symm), ?_⟩
  rw [unique t hit, ← same]
  exact mode

variable {shape : Shape} {rows : List CrossingRow} {n : ℕ}
    {F : Type} [Field F] [CharP F 2] [DecidableEq F]

/-- The PC in the represented Sail state selects the same row as replay. The
lowering distinguishes active M instructions from writes discarded at x0. -/
private theorem sailAdvice (inst : Instance shape)
    {B : Fin (2 ^ shape.logT) → Fin 256 → Bool}
    (bits : Fin (2 ^ shape.logT) → Fin 256 → F) (embed : ∀ j c, bits j c = ofBool (B j c))
    (chunks : Protocol.ChunksOneHot inst.admitted.widths bits)
    (entry : Protocol.EntryPc inst.admitted.widths bits (publicRows inst))
    (laneRows : LaneRowsHold shape.configuration inst.admitted.widths bits rows (publicRows inst)
      inst.base.lowestAddress.toBitVec)
    (hn : n ≤ 2 ^ shape.logT) (states : Fin (n + 1) → SailState)
    (rep : ∀ j, Represents inst.source (ramImage inst.base) (machineWindow inst)
      (extract shape.configuration inst.admitted.widths bits rows (publicRows inst)
        (Fin.castLE (Nat.succ_le_succ hn) j)) (states j))
    (j : Fin n) (cls : Fin Verifier.mClassCount)
    (active : (fetchedInstruction inst.source (states j.castSucc)).bind Spec.Instr.mClass =
      some cls) :
    let cycle := Fin.castLE hn j
    let row := laneRow shape.configuration B inst.admitted.widths (publicRows inst) cycle
    row.variant = some .ADVICE ∧ row.imm.toNat = cls.val := by
  intro cycle row
  have low := (windowFields inst).1
  have valid : ValidInstance shape.configuration shape.logT inst.admitted.widths
      (publicRows inst) (machineWindow inst).lowestAddress inst.source := by
    rw [low]
    exact (selectedRows inst).2
  rw [← low] at laneRows
  obtain ⟨D, ed, lanes⟩ := laneRows
  cases embedded_unique embed ed
  have hot := hot_of_embed B inst.admitted.widths embed chunks
  obtain ⟨instr, fetch, lower, _⟩ :=
    (replayFetch (w := machineWindow inst) valid hot lanes cycle).2
  have embedded : bits = fun j c => ofBool (B j c) := funext fun j => funext (embed j)
  have first : Protocol.EntryPc inst.admitted.widths (boolTable B) (publicRows inst) := by
    have mapped : bits = mapTable bitHom (boolTable B) :=
      embedded.trans (Protocol.Tables.embed_eq_mapTable B)
    intro i
    apply Run.Sound.bitHom_injective (F := F)
    rw [← Protocol.Tables.pc_map, ← mapped, Protocol.Tables.map_wordBit, entry]
  have pc := (rep j.castSucc).pc
  unfold extract at pc
  rw [embedded, Run.Sound.boolOf_embed] at pc
  change sailPc (states j.castSucc) =
    some ((stateAt B inst.admitted.widths (publicRows inst) rows shape.configuration cycle.val).pc) at pc
  rw [replayPc shape.configuration rows first cycle.val cycle.isLt.le] at pc
  simp only [fetchedInstruction, pc, Option.bind_some, fetch, classOf] at active
  obtain ⟨op, hop, index⟩ := Option.map_eq_some_iff.mp active
  have code := adviceCode lower
  rw [hop] at code
  exact ⟨code.1, code.2.trans (congrArg Fin.val index)⟩

/-- The image of the opcode bucket under the cycle projection contains every
active index. Repeated pointers can only decrease the size of that image. -/
private theorem countActive (frame : PlacedHeader) (sheets : frame.Sheets)
    (source : Rv64i.Program) (states : Fin (n + 1) → SailState)
    (covered : ∀ (j : Fin n) cls,
      (fetchedInstruction source (states j.castSucc)).bind Spec.Instr.mClass = some cls →
      ∃ r ∈ frame.decodeInteger sheets, r.cycle = j.val ∧ MOpcode.index r.op = cls)
    (cls : Fin Verifier.mClassCount) :
    integerCount source states cls ≤ frame.header.integerCount cls := by
  classical
  obtain ⟨op, rfl⟩ := classRepresentative cls
  refine le_trans ?_ (decodedBound frame sheets op)
  let bucket := (frame.decodeInteger sheets).filter fun r => decide (r.op = op)
  unfold integerCount
  refine le_trans ?_ ((List.toFinset_card_le (bucket.map MRecord.cycle)).trans_eq (List.length_map _))
  apply Finset.card_le_card_of_injOn Fin.val
  · intro j hj
    obtain ⟨r, mem, cycle, same⟩ :=
      covered j (MOpcode.index op) (Finset.mem_filter.mp hj).2
    have eq : r.op = op := opcodeIndexInjective same
    exact List.mem_toFinset.mpr (List.mem_map.mpr
      ⟨r, List.mem_filter.mpr ⟨mem, decide_eq_true eq⟩, cycle⟩)
  · exact fun _ _ _ _ h => Fin.ext h

/-- The M clauses of `Spec.Epoch1.FitsCapacity` for the very states represented by
the extracted prefix. The reserved branch checks the coverage and membership equations
on the live ranks of the decoded table. Without a reservation the advice selector is
zero. The plan is selected from capacities even when some live counts are smaller.
`crates/binary-jolt-verifier/src/bitz/plan/mod.rs::plan_selected`,
`crates/binary-jolt-verifier/src/bitz/piop/layout.rs::IntegerLayout::from_shared` -/
theorem integerCensus_of_liveTables (inst : Instance shape)
    (frame : PlacedHeader) (sheets : frame.Sheets) (time : frame.logT = shape.logT)
    (plan : Option BitzPlan) (admitted : bitzPlanAdmitted frame.header.integerCapacity plan = true)
    (bits : Fin (2 ^ shape.logT) → Fin 256 → F)
    (chunks : Protocol.ChunksOneHot inst.admitted.widths bits)
    (entry : Protocol.EntryPc inst.admitted.widths bits (publicRows inst))
    (laneRows : LaneRowsHold shape.configuration inst.admitted.widths bits rows (publicRows inst)
      inst.base.lowestAddress.toBitVec)
    (integerRows : IntegerRecordsHold shape.configuration inst.admitted.widths bits rows
      (publicRows inst))
    (hn : n ≤ 2 ^ shape.logT) (states : Fin (n + 1) → SailState)
    (rep : ∀ j, Represents inst.source (ramImage inst.base) (machineWindow inst)
      (extract shape.configuration inst.admitted.widths bits rows (publicRows inst)
        (Fin.castLE (Nat.succ_le_succ hn) j)) (states j)) :
    let B := fun j : Fin (2 ^ shape.logT) =>
      sheets ⟨0, Nat.two_pow_pos _⟩ (Fin.cast (congrArg (2 ^ ·) time.symm) j)
    let row := laneRow shape.configuration B inst.admitted.widths (publicRows inst)
    let rs := frame.decodeInteger sheets
    (∀ j c, bits j c = ofBool (B j c)) →
    (if frame.placement.integer.isSome then
      ∃ (O : OracleBundle) (v : BridgeView O) (d : O.Data),
        v.logT = shape.logT ∧
        (∀ (j : Fin (2 ^ v.logT)) (k : Fin (2 ^ shape.logT)),
          j.val = k.val → v.fetchedRow d j = row k) ∧
        BytecodeSelected v d ∧ v.pointer.OneHot v.live d ∧
        ParityCoverage v d ∧ MembershipHolds v d ∧
        ∃ size : rs.length = v.live, ∀ i : Fin rs.length,
          let r := rs.get i
          let rank := Fin.castLE (size.le.trans v.live_le) i
          ∃ (j : Fin (2 ^ v.logT)) (localIndex : ℕ), j.val = r.cycle ∧ PointsTo v d rank j ∧
            v.registration.placement.recordAt rank = some (r.op, localIndex)
    else ∀ j, (row j).variant ≠ some .ADVICE) →
    (∀ (j : Fin n) cls,
      (fetchedInstruction inst.source (states j.castSucc)).bind Spec.Instr.mClass = some cls →
      ∃ r ∈ rs, r.cycle = j.val ∧ MOpcode.index r.op = cls ∧
        let base := laneBase rows B inst.admitted.widths (publicRows inst) (Fin.castLE hn j)
        base.rdWriteValue = MOpcode.eval r.op base.rs1Value base.rs2Value) ∧
    (∀ cls, classCount inst.source states (.m cls) ≤ frame.header.records.liveCount (.m cls)) ∧
    ∀ p ∈ plan, ∑ cls, integerCount inst.source states cls ≤ 2 ^ p.logSlots := by
  intro B row rs embed checked
  have linked (k : Fin (2 ^ shape.logT)) (advice : (row k).variant = some .ADVICE) :
      ∃ r ∈ rs, r.cycle = k.val ∧ (row k).mode = some (.mul r.op) := by
    split at checked
    · obtain ⟨O, v, d, dim, same, selected, hot, coverage, membership, size, placed⟩ := checked
      let t : Fin (2 ^ v.logT) := ⟨k.val, by rw [dim]; exact k.isLt⟩
      have eq := same t k rfl
      rw [← eq] at advice ⊢
      exact pointedRecord v d rs selected hot coverage membership size placed t advice
    · exact (checked k advice).elim
  obtain ⟨D, ed, arithmetic⟩ := integerRows
  cases embedded_unique embed ed
  have matched (j : Fin n) (cls : Fin Verifier.mClassCount)
      (active : (fetchedInstruction inst.source (states j.castSucc)).bind Spec.Instr.mClass =
        some cls) :
      ∃ r ∈ rs, r.cycle = j.val ∧ MOpcode.index r.op = cls ∧
        let base := laneBase rows B inst.admitted.widths (publicRows inst) (Fin.castLE hn j)
        base.rdWriteValue = MOpcode.eval r.op base.rs1Value base.rs2Value := by
    let k := Fin.castLE hn j
    obtain ⟨advice, code⟩ :=
      sailAdvice inst (B := B) bits embed chunks entry laneRows hn states rep j cls active
    obtain ⟨r, mem, ptr, mode⟩ := linked k advice
    have decode : (row k).mode =
        if (row k).variant = some .ADVICE then modeOfCode (row k).imm else none := rfl
    have word : modeOfCode (row k).imm = some (.mul r.op) := by
      rw [decode, ite_eq_left (show (row k).variant = some .ADVICE from advice)] at mode
      exact mode
    have opcode := immediate_of_mode (row k).imm r.op word
    exact ⟨r, mem, ptr, Fin.ext (opcode.symm.trans code),
      (integerRecord_iff_eval (row k) _ r.op mode).mp (arithmetic k)⟩
  have counts := countActive frame sheets inst.source states (fun j cls active => by
    obtain ⟨r, mem, ptr, index, _⟩ := matched j cls active
    exact ⟨r, mem, ptr, index⟩)
  refine ⟨matched, counts, ?_⟩
  intro p hp
  rw [show plan = some p from hp] at admitted
  have choice : selectedPlan frame.header.integerCapacity = some p := of_decide_eq_true admitted
  exact (Finset.sum_le_sum fun cls _ => (counts cls).trans (countBound frame cls)).trans
    (selectedSlots choice)

end BinaryJoltQed.Constraints.Run.Epoch1
