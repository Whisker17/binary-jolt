import BinaryJoltQed.Piop.Integer.PlacementStatements
import BinaryJoltQed.Piop.Integer.Bridge.Proofs.Certificate
import BinaryJoltQed.Piop.Integer.Records.Proofs.Fetch
import BinaryJoltQed.Piop.Integer.Records.Proofs.Witness.Trace
import BinaryJoltQed.Piop.Integer.Proofs.Configured
import BinaryJoltQed.Piop.Integer.Proofs.Endpoint.Values
import BinaryJoltQed.Constraints.Run.Proofs.Statements
import BinaryJoltQed.Run.Complete.Trace

/-!
# Proofs for the placed honest M witness

The same witness supplies the front, the sparse members and the bridge.
The rank enumeration follows the tile expansion in `Proofs/EndpointRanks.lean` and
uses disjoint opcode ranges to prove uniqueness.

## Main definitions

See `Piop/Integer/PlacementStatements.lean` for the propositions.

## Main results

* `honestPlacement_projects` recovers the records of the run.
* `honestPlacement_checks` gives the integer equations and sparse checks.
* `honestPlacement_bridge` gives the bridge identities on the placed witness.
* `honestPlacement_stage` identifies the input to the configured front.
-/

namespace BinaryJoltQed.Piop.Integer

open Interactive Records
open Constraints.Run (mRecordsAt)
open Protocol.Layout
open Protocol (boolTable)
open Rv64i

namespace HonestPlacement

/-- The local indices covered by a tile, in increasing order. -/
private def tileRecords (tile : SharedTile) : List (MOpcode × ℕ) :=
  (List.range' tile.localStart (2 ^ tile.logSize)).map (Prod.mk tile.opcode)

/-- The low set bits of a count tile the corresponding suffix of its records. -/
private theorem classSuffix (op : MOpcode) (count n : ℕ) :
    (((List.range n).reverse.filter fun h => count.testBit h).map
      fun h => (⟨op, count - count % 2 ^ (h + 1), h, 0⟩ : SharedTile)).flatMap tileRecords =
    (List.range' (count - count % 2 ^ n) (count % 2 ^ n)).map (Prod.mk op) := by
  induction n with
  | zero => simp [Nat.mod_one]
  | succ n ih =>
    have rem := Nat.mod_le count (2 ^ (n + 1))
    rw [pow_succ, Nat.mod_mul] at rem
    rw [List.range_succ, List.reverse_append, List.reverse_singleton, List.singleton_append,
      List.filter_cons]
    by_cases bit : count / 2 ^ n % 2 = 1
    · have start : count - count % 2 ^ n = count - count % 2 ^ (n + 1) + 2 ^ n := by
        rw [bit, mul_one] at rem
        rw [pow_succ, Nat.mod_mul, bit, mul_one]
        omega
      simp only [Nat.testBit_eq_decide_div_mod_eq (x := count) (i := n), bit, decide_true,
        ↓reduceIte, List.map_cons, List.flatMap_cons, ih]
      unfold tileRecords
      dsimp only
      rw [start, ← List.map_append, List.range'_append_1]
      have len : 2 ^ n + count % 2 ^ n = count % 2 ^ (n + 1) := by
        rw [pow_succ, Nat.mod_mul, bit, mul_one, add_comm]
      rw [len]
    · have zero : count / 2 ^ n % 2 = 0 := by omega
      have len : count % 2 ^ (n + 1) = count % 2 ^ n := by
        rw [pow_succ, Nat.mod_mul, zero, mul_zero, add_zero]
      simp only [Nat.testBit_eq_decide_div_mod_eq (x := count) (i := n), bit,
        decide_false, Bool.false_eq_true, ↓reduceIte, ih, len]

/-- Placement changes offsets only, so a rank looks up its entry in the expanded tiles. -/
private theorem lookupPlaced (tiles : List SharedTile) (start rank : ℕ) (hr : start ≤ rank) :
    (((placeTiles start tiles).find? fun tile =>
      decide (tile.offset ≤ rank ∧ rank < tile.offset + 2 ^ tile.logSize)).map fun tile =>
        (tile.opcode, tile.localStart + (rank - tile.offset))) =
      (tiles.flatMap tileRecords)[rank - start]? := by
  induction tiles generalizing start with
  | nil => simp [placeTiles]
  | cons tile tiles ih =>
    rw [placeTiles, List.find?_cons, List.flatMap_cons]
    by_cases hit : rank < start + 2 ^ tile.logSize
    · have bound : rank - start < 2 ^ tile.logSize := by omega
      rw [List.getElem?_append_left (by simpa [tileRecords] using bound)]
      simp [hr, hit, tileRecords, List.getElem?_range' bound]
    · rw [List.getElem?_append_right (by simp [tileRecords]; omega)]
      simp only [hr, hit, and_false, decide_false, tileRecords, List.length_map,
        List.length_range', Nat.sub_sub]
      exact ih _ (by omega)

/-- The expanded tiles in the order in which the bridge looks up ranks. -/
private def placedRecords (plan : ConfiguredLayout) :=
  ((MOpcode.all.flatMap fun op => classTiles op (plan.layout.counts op)).mergeSort
    fun a b => decide (b.logSize ≤ a.logSize)).flatMap tileRecords

/-- Sorting by tile height permutes the concatenated local ranges. -/
private theorem recordsPerm (plan : ConfiguredLayout) :
    (placedRecords plan).Perm (MOpcode.all.flatMap fun op =>
      (List.range (plan.layout.counts op)).map (Prod.mk op)) := by
  unfold placedRecords
  refine (List.Perm.flatMap_right tileRecords (List.mergeSort_perm _ _)).trans ?_
  rw [List.flatMap_assoc]
  suffices h : ∀ op, (classTiles op (plan.layout.counts op)).flatMap tileRecords =
      (List.range (plan.layout.counts op)).map (Prod.mk op) by
    simp only [h, List.Perm.refl]
  intro op
  have bound : plan.layout.counts op < 2 ^ 32 := by
    rw [plan.census]
    cases plan.header.integer.toOption with
    | none => exact Nat.two_pow_pos _
    | some counts => exact UInt32.toNat_lt _
  rw [classTiles, classSuffix, Nat.mod_eq_of_lt bound, Nat.sub_self, List.range_eq_range']

/-- Global lookup enumerates the local indices without repetitions. -/
private theorem rankEnumeration (plan : ConfiguredLayout) :
    (∀ op index, index < plan.layout.counts op →
      ∃! rank : Fin plan.liveRecords, plan.rankRecord rank = some (op, index)) ∧
    ∀ rank < plan.liveRecords, ∃ op index, plan.rankRecord rank = some (op, index) ∧
      index < plan.layout.counts op := by
  have lookup (rank : ℕ) : plan.rankRecord rank = (placedRecords plan)[rank]? := by
    unfold ConfiguredLayout.rankRecord recordTiles placedRecords
    rw [lookupPlaced _ _ _ (Nat.zero_le _), Nat.sub_zero]
  have len : (placedRecords plan).length = plan.liveRecords := by
    rw [(recordsPerm plan).length_eq, List.length_flatMap]
    simp [ConfiguredLayout.liveRecords]
  have mem (op : MOpcode) (index : ℕ) :
      (op, index) ∈ placedRecords plan ↔ index < plan.layout.counts op := by
    have listed : op ∈ MOpcode.all := by rcases op with op | op <;> cases op <;> decide
    simp only [(recordsPerm plan).mem_iff, List.mem_flatMap, List.mem_map, List.mem_range,
      Prod.mk.injEq]
    exact ⟨by rintro ⟨_, _, _, h, rfl, rfl⟩; exact h, fun h => ⟨op, listed, index, h, rfl, rfl⟩⟩
  have distinct : (placedRecords plan).Nodup := by
    rw [(recordsPerm plan).nodup_iff, List.nodup_flatMap]
    refine ⟨fun op _ => List.nodup_range.map (fun _ _ e => (Prod.mk.inj e).2), ?_⟩
    apply (show MOpcode.all.Nodup by decide).imp
    intro op other different
    simp [Function.onFun, List.disjoint_left, Ne.symm different]
  constructor
  · intro op index live
    obtain ⟨rank, found⟩ := List.mem_iff_getElem?.mp ((mem op index).mpr live)
    obtain ⟨bound, atRank⟩ := List.getElem?_eq_some_iff.mp found
    refine ⟨⟨rank, len ▸ bound⟩, (lookup rank).trans found, ?_⟩
    intro other otherFound
    rw [lookup] at otherFound
    obtain ⟨_, atOther⟩ := List.getElem?_eq_some_iff.mp otherFound
    exact Fin.ext (distinct.getElem_inj.mp (atOther.trans atRank.symm))
  · intro rank live
    rw [← len] at live
    cases found : (placedRecords plan)[rank] with
    | mk op index =>
      refine ⟨op, index, ?_, (mem _ _).mp (found ▸ List.getElem_mem live)⟩
      rw [lookup, List.getElem?_eq_getElem live, found]

variable {plan : ConfiguredLayout} (execution : HonestPlacement plan)

/-- The run counts agree with both the census and the physical capacities. -/
private theorem projection :
    plan.geometry.Fits execution.straddle execution.integer ∧
    plan.geometry.Projects execution.witness execution.table execution.straddle execution.integer :=
  Constraints.Run.honest_witness_projects _ _ _ _ _ _ _ _ _ _ _ _ _ execution.lawful
    execution.nativeColumns (by rw [plan.population]; exact execution.counts)
    execution.straddleFit execution.runs execution.encoding

/-- Decoding a class permutes the committed parts of its records. -/
private theorem decodedPerm (op : MOpcode) :
    (plan.decoded execution.witness op).Perm
      ((execution.integer.filter fun record => decide (record.op = op)).map
        Constraints.Run.MRecord.committed) := by
  have perm := execution.projection.2.integer.filter (fun record => decide (record.op = op))
  rw [List.filter_map] at perm
  exact perm

/-- Each live class has precisely its public number of decoded entries. -/
private theorem decodedLength (op : MOpcode) :
    (plan.decoded execution.witness op).length = plan.layout.counts op := by
  rw [(execution.decodedPerm op).length_eq, List.length_map, execution.projection.1.1 op,
    plan.population]

/-- The fixed fields precede all the address chunks. -/
private theorem fixedBelow (widths : ChunkWidths) : fixedColumns ≤ usedColumns widths :=
  le_startAt _ _ _

/-- The native sheet agrees with the trace at every stored bytecode digit. -/
private theorem fetchNative (j : Fin (2 ^ plan.logT)) :
    ∀ f, Protocol.Tables.fetch plan.widths (boolTable (plan.native execution.witness)) f j =
      Protocol.Tables.fetch plan.widths (boolTable execution.table) f j := by
  have product (cs : List (ℕ × ℕ)) (sub : cs ⊆ bytecodeChunks plan.widths) (k : ℕ) :
      Protocol.Tables.chunkProduct (boolTable (plan.native execution.witness)) cs k j =
        Protocol.Tables.chunkProduct (boolTable execution.table) cs k j := by
    induction cs generalizing k with
    | nil => rfl
    | cons c cs ih =>
      obtain ⟨i, rfl⟩ := Run.mem_addressChunks (widths := plan.widths)
        (List.mem_append_right _ (sub (List.mem_cons_self (a := c))))
      have column (v : ℕ) (lo : 1 ≤ v) (hi : v < 2 ^ chunkWidth plan.widths i) :
          Protocol.Tables.column (boolTable (plan.native execution.witness)) j
              (chunkStart plan.widths i + v - 1) =
            Protocol.Tables.column (boolTable execution.table) j (chunkStart plan.widths i + v - 1) := by
        have bound := chunkStart_add_le plan.widths i i.isLt
        unfold indicators at bound
        have used : chunkStart plan.widths i + v - 1 < usedColumns plan.widths := by
          unfold usedColumns
          omega
        unfold Protocol.Tables.column
        split
        · exact congrArg Protocol.Tables.ofBool (execution.projection.2.native j
            ⟨_, by assumption⟩ (used.trans_le execution.nativeColumns))
        · rfl
      rw [Protocol.Tables.chunkProduct, Protocol.Tables.chunkProduct,
        ih (fun _ h => sub (List.mem_cons_of_mem _ h))]
      congr 1
      unfold Protocol.Tables.restoredEntry
      split
      · exact congrArg (1 + ·) (Finset.sum_congr rfl fun v hv =>
          column v (Finset.mem_Ico.mp hv).1 (Finset.mem_Ico.mp hv).2)
      · exact column _ (Nat.one_le_iff_ne_zero.mpr (by assumption)) (Nat.mod_lt _ (Nat.two_pow_pos _))
  intro f
  unfold Protocol.Tables.fetch Protocol.Tables.bcRa
  exact Finset.sum_congr rfl fun k _ => congrArg (· * f k) (product _ (by exact fun _ h => h) k)

/-- The two position digits and all three flags lie in the fixed columns. -/
private theorem writeNative (j : Fin (2 ^ plan.logT)) (fields : Constraints.Run.IntegerFields)
    (written : fields.writeTo (Protocol.laneParts execution.table plan.widths j) =
      Protocol.laneParts execution.table plan.widths j) :
    fields.writeTo (Protocol.laneParts (plan.native execution.witness) plan.widths j) =
      Protocol.laneParts (plan.native execution.witness) plan.widths j := by
  have fixed (c : ℕ) (hc : c < 81) :
      readColumn (plan.native execution.witness j) c = readColumn (execution.table j) c := by
    unfold readColumn
    split
    · exact execution.projection.2.native j _ (Nat.lt_of_lt_of_le hc
        ((fixedBelow _).trans execution.nativeColumns))
    · rfl
  have digitEq (s : ℕ) (hs : s ≤ 73) :
      digit (plan.native execution.witness j) s 3 = digit (execution.table j) s 3 := by
    have bits (i : ℕ) : digitBit (plan.native execution.witness j) s 3 i =
        digitBit (execution.table j) s 3 i := by
      apply List.foldl_ext
      intro acc n hn
      have : n < 7 := List.mem_range.mp hn
      rw [fixed _ (by omega)]
    simp only [digit, bits]
  simp only [Constraints.Run.IntegerFields.writeTo, Protocol.laneParts, Bytecode.SourceParts.mk.injEq,
    indexOf, digitEq _ (show posChunkStart 0 ≤ 73 by decide),
    digitEq _ (show posChunkStart 1 ≤ 73 by decide),
    fixed _ (show keysDifferColumn < 81 by decide), fixed _ (show shouldBranchColumn < 81 by decide),
    fixed _ (show jalrLowBitColumn < 81 by decide), true_and] at written ⊢
  exact written

open private read_step lowered_opcode from BinaryJoltQed.Piop.Integer.Records.Proofs.Witness.Trace

/-- Lowering selects advice exactly for a retained M result and stores its class code. -/
private theorem lowerAdvice {cfg : Bytecode.Configuration} {low pc : Rv64i.Word} {instr : Instr}
    {row : Bytecode.BytecodeRow} (lower : Configured.lower cfg low pc instr = some row) :
    match Constraints.Run.activeMOp instr with
    | none => row.variant ≠ some .ADVICE
    | some op => row.variant = some .ADVICE ∧ row.mode = some (.mul op) ∧
        row.imm.toNat = MOpcode.index op := by
  have opcode := lowered_opcode lower
  cases active : Constraints.Run.activeMOp instr with
  | none =>
    rw [active] at opcode
    exact opcode
  | some op =>
    rw [active] at opcode
    exact ⟨opcode.1, opcode.2.2, opcode.2.1⟩

/-- The committed bytecode index selects the program row at the current PC. -/
private theorem storedFetch (j : Fin (2 ^ plan.logT)) (pc : Rv64i.Word) (instr : Instr)
    (row : Bytecode.BytecodeRow) (parts : Bytecode.SourceParts)
    (fetch : execution.program pc = some instr)
    (lower : Configured.lower plan.configuration execution.window.lowestAddress pc instr = some row)
    (stored : execution.table j =
      Run.committedRow plan.widths ((pc - plan.pub.pcBase).toNat / 4) parts) :
    ∃ k, plan.pub.pc k = pc ∧ Constraints.Run.StoresRow plan.configuration plan.pub k row ∧
      ∀ f, Protocol.Tables.fetch plan.widths (boolTable execution.table) f j = f k := by
  obtain ⟨k, _, address, lowered, stores⟩ := execution.valid.rows pc instr fetch
  obtain rfl := Option.some.inj (lowered.symm.trans lower)
  rw [← address, Run.pc_row execution.valid.pcRange] at stored
  refine ⟨k, address, stores, ?_⟩
  have hot : ∀ c ∈ bytecodeChunks plan.widths, Protocol.Tables.OneHot (execution.table j) c.1 c.2 := by
    rw [stored]
    exact (Run.encodes_committedRow_bytecode _ execution.valid.admissible _ _).oneHot
  obtain ⟨_, selected⟩ := Protocol.bytecodeRowSelected_bytecodeIndex (R := ZMod 2)
    plan.widths execution.table j hot
  intro f
  refine (selected f).trans (congrArg f (Fin.ext ?_))
  dsimp only
  rw [stored]
  exact Run.bytecodeIndex_committedRow _ execution.valid.admissible _ _ k.isLt

/-- A committed bytecode index fetches its stored lowered row on the native sheet. -/
private theorem readRow (j : Fin (2 ^ plan.logT)) (pc : Rv64i.Word) (instr : Instr)
    (row : Bytecode.BytecodeRow) (parts : Bytecode.SourceParts)
    (fetch : execution.program pc = some instr)
    (lower : Configured.lower plan.configuration execution.window.lowestAddress pc instr = some row)
    (stored : execution.table j =
      Run.committedRow plan.widths ((pc - plan.pub.pcBase).toNat / 4) parts) :
    plan.row execution.witness j = row := by
  obtain ⟨k, address, stores, read⟩ := execution.storedFetch j pc instr row parts fetch lower stored
  rw [← address] at lower
  apply Constraints.Run.laneRow_of_storesRow _ _ _ _ _ k instr _ _ lower stores
  intro f
  rw [execution.fetchNative, read]

section Registers

open Protocol.Tables (regVal wordBit logKRam)
open BinaryJoltQed.Run (regOf regOf_eq initialState)
open BinaryJoltQed.Run.Sound (regAt regAt_zero regAt_succ regVal_eq_regAt)
open Constraints.Run (store_digit read_inc)

/-- The register scan agrees with each execution prefix. The step uses the straddle record
only when the instruction crosses a word boundary. -/
private theorem registerHistory (r : Fin 32) (b : Fin 64) :
    ∀ n ≤ 2 ^ plan.logT, ∀ state,
      run execution.program execution.window n (initialState plan.pub) = some state →
      regAt plan.widths (boolTable execution.table) plan.pub r b n =
        wordBit (state.read (regOf r)) b := by
  intro n
  induction n with
  | zero =>
    intro _ state before
    cases Option.some.inj before
    simp [regAt_zero, wordBit, initialState, State.read, Protocol.Tables.ofBool]
  | succ n ih =>
    intro bound nextState after
    have lt : n < 2 ^ plan.logT := bound
    obtain ⟨state, before⟩ := Run.run_prefix _ _ _ _ after (Nat.le_succ n)
    obtain ⟨instr, row, base, parts, fetch, lower, ob, lanes, result, committed, _, cross⟩ :=
      execution.encoding.cycles ⟨n, lt⟩ state before
    obtain ⟨_, _, stored, read⟩ := execution.storedFetch _ _ _ _ _ fetch lower committed
    have ordinary : plan.configuration.ap = false := by
      obtain ⟨_, _, gf, keccak, bigint⟩ := plan.supported
      simp [Bytecode.Configuration.ap_eq, gf, keccak, bigint]
    have step := read_step ordinary execution.valid.programAligned fetch lower ob lanes result
      cross (Run.run_step _ _ _ state nextState before after) (regOf r)
    rw [regAt_succ _ _ _ _ _ _ lt, ih lt.le state before, step, read_inc committed]
    simp only [wordBit, BitVec.getLsbD_xor, Protocol.Tables.ofBool_xor, Protocol.Tables.rdWa,
      Protocol.Tables.store, read, stored.rd, stored.store, store_digit, Run.one_add_ofBool,
      Run.ofBool_getLsbD_ite, ← regOf_eq stored.rd_lt]
    by_cases eq : r.val = row.rd.toNat <;> cases Bytecode.stores row <;>
      simp [eq, Protocol.Tables.ofBool]

/-- The native register reads recover the operands and destination of a committed record.
The advice is the only field truncated by the commitment. -/
private theorem recoverFields (record : Constraints.Run.MRecord) (member : record ∈ execution.integer) :
    record.committed.virtualize execution.table plan.widths plan.pub
      (execution.encoding.integerInTrace record member) = record.withCommittedAdvice := by
  let j : Fin (2 ^ plan.logT) := ⟨record.cycle, execution.encoding.integerInTrace record member⟩
  obtain ⟨state, before⟩ := Run.run_prefix _ _ _ _ execution.runs j.isLt.le
  obtain ⟨instr, row, base, parts, fetch, lower, ob, _, _, committed, records, _⟩ :=
    execution.encoding.cycles j state before
  obtain ⟨_, _, stored, read⟩ := execution.storedFetch _ _ _ _ _ fetch lower committed
  have get (x : BitVec 8) (hx : x.toNat < 32) (b : Fin 64) :
      ∑ u : Fin 32, (Protocol.Tables.ofBool (decide (u.val = x.toNat)) : ZMod 2) *
        regVal plan.widths (boolTable execution.table) plan.pub u b j =
          wordBit (state.read (x.setWidth 5)) b := by
    simp only [Protocol.Tables.ofBool, decide_eq_true_eq]
    rw [Run.sum_indicator _ _ hx, regVal_eq_regAt,
      execution.registerHistory _ b j.val j.isLt.le state before, (regOf_eq hx _).mp rfl]
  have here : record ∈ mRecordsAt execution.integer j.val := by simp [mRecordsAt, j, member]
  split at records
  · rename_i op active
    obtain ⟨flags, single⟩ := records
    rw [single, List.mem_singleton] at here
    have decoded := Run.laneParts_committedRow plan.widths execution.valid.admissible
      execution.table j _ _ committed ob.ramIndex ob.pos
    have recovered := Constraints.Run.virtualize_record j op base
      (encodeIntegerFields op base.rs1Value base.rs2Value)
      (pub := plan.pub) (widths := plan.widths) (table := execution.table) (by
        dsimp only [Protocol.laneBase]
        refine ⟨Run.Sound.wordOf_eq_of_bits fun b => ?_, Run.Sound.wordOf_eq_of_bits fun b => ?_,
          Run.Sound.wordOf_eq_of_bits fun b => ?_⟩
        · simp only [Protocol.Tables.rs1, Protocol.Tables.rs1Ra, read, stored.rs1, ob.rs1]
          exact get _ stored.rs1_lt b
        · simp only [Protocol.Tables.rs2, Protocol.Tables.rs2Ra, read, stored.rs2, ob.rs2]
          exact get _ stored.rs2_lt b
        · simp only [Protocol.Tables.rdPre, Protocol.Tables.rdWa, read, stored.rd, get _ stored.rd_lt,
            Protocol.Tables.store, stored.store, store_digit, read_inc committed, ob.rdWrite, ob.rdPre]
          simp only [wordBit, BitVec.getLsbD_xor, Protocol.Tables.ofBool_xor]
          cases Bytecode.stores row <;> simp [Protocol.Tables.ofBool, CharTwo.add_self_eq_zero])
      (by rw [decoded]; exact flags)
    have transfer (a b : Constraints.Run.MRecord) (eq : a = b)
        (ha : a.cycle < 2 ^ plan.logT) (hb : b.cycle < 2 ^ plan.logT)
        (restored : a.committed.virtualize execution.table plan.widths plan.pub ha =
          a.withCommittedAdvice) :
        b.committed.virtualize execution.table plan.widths plan.pub hb = b.withCommittedAdvice := by
      subst b
      exact restored
    exact transfer _ _ here.symm j.isLt _ recovered
  · rw [records] at here
    contradiction

end Registers

/-- Each active cycle has just its encoded record, with the native position and flags. -/
private theorem cycleRecords (j : Fin (2 ^ plan.logT)) :
    let row := plan.row execution.witness j
    let parts := Protocol.laneParts (plan.native execution.witness) plan.widths j
    (row.variant ≠ some .ADVICE ∧ mRecordsAt execution.integer j = []) ∨
    ∃ r : Constraints.Run.MRecord, mRecordsAt execution.integer j = [r] ∧
      row.variant = some .ADVICE ∧ row.mode = some (.mul r.op) ∧ row.imm.toNat = MOpcode.index r.op ∧
      r.rd = MOpcode.eval r.op r.rs1 r.rs2 ∧ r.fields = encodeIntegerFields r.op r.rs1 r.rs2 ∧
      r.fields.writeTo parts = parts := by
  obtain ⟨state, ran⟩ := Run.run_prefix _ _ _ _ execution.runs j.isLt.le
  obtain ⟨instr, row, base, parts, fetch, lower, obligations, _, result, stored, records, _⟩ :=
    execution.encoding.cycles j state ran
  have fetched := execution.readRow j _ instr row parts fetch lower stored
  have decoded := Run.laneParts_committedRow _ execution.valid.admissible _ _ _ _ stored
    obligations.ramIndex obligations.pos
  have code := lowerAdvice lower
  dsimp only
  rw [fetched]
  cases active : Constraints.Run.activeMOp instr with
  | none =>
    rw [active] at records code
    exact .inl ⟨code, records⟩
  | some op =>
    rw [active] at records code
    obtain ⟨advice, mode, imm⟩ := code
    refine .inr ⟨_, records.2, advice, mode, imm, ?_, rfl, execution.writeNative j _ ?_⟩
    · rw [Configured.IntegerRecord, mode] at result
      cases op <;> exact result
    · rw [decoded]
      exact records.1

/-- The quotient fits above the gap when both magnitudes are at most half the modulus. -/
private theorem packedBound {a b w : ℕ} (ha : a ≤ 2 ^ w) (hb : b ≤ 2 ^ w) :
    let gap := b - a % b - 1
    let k := if gap = 0 then 0 else gap.log2 + 1
    gap + a / b * 2 ^ k < 2 ^ (w + 1) := by
  intro gap k
  have pos := Nat.two_pow_pos w
  have small : gap < 2 ^ w := by unfold gap; omega
  by_cases zero : gap = 0
  · simp only [k, zero, ↓reduceIte, pow_zero, mul_one, zero_add, pow_succ]
    have := Nat.div_le_self a b
    omega
  have radix : k = gap.log2 + 1 := ite_eq_right zero
  have fits : gap < 2 ^ k := by rw [radix]; exact Nat.lt_log2_self
  have scale : 2 ^ k ≤ gap * 2 := by
    rw [radix, pow_succ]
    exact Nat.mul_le_mul_right _ (Nat.log2_self_le zero)
  have high : a / b * 2 ^ k < 2 ^ (w + 1) := by
    rw [pow_succ]
    by_cases empty : a / b = 0
    · simp [empty, pos]
    have strict := Nat.mul_lt_mul_of_pos_left (show gap < b by unfold gap; omega)
      (Nat.pos_of_ne_zero empty)
    have product : a / b * b ≤ a := Nat.div_mul_le_self a b
    calc
      _ ≤ a / b * (gap * 2) := Nat.mul_le_mul_left _ scale
      _ < 2 ^ w * 2 := by rw [← mul_assoc]; omega
  have width : k ≤ w + 1 := by have := (Nat.log2_lt zero).mpr small; omega
  rw [show 2 ^ (w + 1) = 2 ^ (w + 1 - k) * 2 ^ k by
    rw [← pow_add, Nat.sub_add_cancel width]] at high ⊢
  have next := Nat.mul_le_mul_right (2 ^ k) (Nat.lt_of_mul_lt_mul_right high)
  rw [Nat.succ_mul] at next
  omega

/-- A signed 32-bit operand has magnitude at most the absolute value of its minimum. -/
private theorem magnitude32 (x : ℕ) (bound : x < 2 ^ 32) :
    (if signOf 32 x then 2 ^ 32 - x else x) ≤ 2 ^ 31 := by
  simp only [signOf, Nat.testBit_eq_decide_div_mod_eq, decide_eq_true_eq]
  split <;> omega

/-- W-form advice, including the packed signed remainder certificate, fits its low word. -/
private theorem wordAdvice (op : MulDivWOp) (a b : Rv64i.Word) :
    (encodeIntegerFields (.inr op) a b).advice.toNat < 2 ^ 32 := by
  have left : truncate 32 a.toNat < 2 ^ 32 := Nat.mod_lt _ (by decide)
  have right : truncate 32 b.toNat < 2 ^ 32 := Nat.mod_lt _ (by decide)
  have dividend := magnitude32 _ left
  have divisor := magnitude32 _ right
  have low (n : ℕ) (h : n < 2 ^ 32) : (BitVec.ofNat 64 n).toNat < 2 ^ 32 :=
    (Nat.mod_le _ _).trans_lt h
  cases op <;> simp only [encodeIntegerFields, MOpcode.width, MOpcode.shape, comparisonFields,
    reduceCtorEq, ↓reduceIte] <;> apply low
  case mulw =>
    rw [Nat.div_lt_iff_lt_mul (by decide)]
    exact (Nat.mul_le_mul_right _ left.le).trans_lt (Nat.mul_lt_mul_of_pos_left right (by decide))
  case divw => exact (Nat.mod_le _ _).trans_lt (dividend.trans_lt (by decide))
  case divuw => exact (Nat.mod_le _ _).trans_lt left
  case remw => exact packedBound dividend divisor
  case remuw =>
    split
    · decide
    · exact (Nat.div_le_self _ _).trans_lt left

/-- Committing an encoded record removes no advice bits. -/
private theorem restoreRecord (record : Constraints.Run.MRecord) (member : record ∈ execution.integer)
    (encoded : record.fields = encodeIntegerFields record.op record.rs1 record.rs2)
    (recovered : record.committed.virtualize execution.table plan.widths plan.pub
      (execution.encoding.integerInTrace record member) = record.withCommittedAdvice) :
    record.committed.virtualize (plan.native execution.witness) plan.widths plan.pub
      (execution.encoding.integerInTrace record member) = record := by
  have bound : record.fields.advice.toNat < 2 ^ Constraints.Run.MOp.width record.op := by
    rw [encoded]
    cases record.op with
    | inl op => exact BitVec.isLt _
    | inr op => exact wordAdvice op _ _
  have unchanged : record.committed.advice.setWidth 64 = record.fields.advice := by
    apply BitVec.eq_of_toNat_eq
    simp only [Constraints.Run.MRecord.committed, BitVec.toNat_setWidth, Nat.mod_eq_of_lt bound,
      Nat.mod_eq_of_lt record.fields.advice.isLt]
  have agree : Constraints.Run.NativeAgree plan.widths (plan.native execution.witness)
      execution.table := fun j c hc => execution.projection.2.native j c
        (hc.trans_le execution.nativeColumns)
  have same : record.committed.virtualize (plan.native execution.witness) plan.widths plan.pub
      (execution.encoding.integerInTrace record member) = record.committed.virtualize
        execution.table plan.widths plan.pub (execution.encoding.integerInTrace record member) := by
    simp only [Constraints.Run.CommittedMRecord.virtualize,
      (agree.words plan.pub execution.straddle).1, agree.parts]
  rw [same, recovered, Constraints.Run.MRecord.withCommittedAdvice, unchanged]

/-- A record in the run is the sole M record at its cycle and carries the machine result. -/
private theorem recordFacts (record : Constraints.Run.MRecord) (member : record ∈ execution.integer)
    (cycle : Fin (2 ^ plan.logT)) (points : record.cycle = cycle.val) :
    let row := plan.row execution.witness cycle
    let parts := Protocol.laneParts (plan.native execution.witness) plan.widths cycle
    mRecordsAt execution.integer cycle = [record] ∧ row.variant = some .ADVICE ∧
      row.mode = some (.mul record.op) ∧ row.imm.toNat = MOpcode.index record.op ∧
      record.rd = MOpcode.eval record.op record.rs1 record.rs2 ∧
      record.fields = encodeIntegerFields record.op record.rs1 record.rs2 ∧
      record.fields.writeTo parts = parts := by
  have present : record ∈ mRecordsAt execution.integer cycle :=
    List.mem_filter.mpr ⟨member, beq_iff_eq.mpr points⟩
  rcases execution.cycleRecords cycle with ⟨_, empty⟩ | ⟨r, single, facts⟩
  · simp [empty] at present
  · rw [single, List.mem_singleton] at present
    subst r
    exact ⟨single, facts⟩

/-- A live local index decodes the committed part of a run record of that opcode. -/
private theorem readLocal (op : MOpcode) (index : ℕ) (live : index < plan.layout.counts op) :
    ∃ record ∈ execution.integer, record.op = op ∧
      (plan.decoded execution.witness op)[index]? = some record.committed := by
  have bound : index < (plan.decoded execution.witness op).length := by
    rwa [execution.decodedLength]
  obtain ⟨record, member, same⟩ := List.mem_map.mp
    ((execution.decodedPerm op).mem_iff.mp (List.getElem_mem bound))
  obtain ⟨member, opEq⟩ := List.mem_filter.mp member
  exact ⟨record, member, of_decide_eq_true opEq, by rw [same, List.getElem?_eq_getElem bound]⟩

/-- A decoded pointer follows the rank lookup to the original in-range cycle. -/
private theorem followRank {rank index : ℕ} {op : MOpcode} {record : Constraints.Run.CommittedMRecord}
    (found : plan.rankRecord rank = some (op, index))
    (decoded : (plan.decoded execution.witness op)[index]? = some record)
    (cycle : Fin (2 ^ plan.logT)) (points : record.cycle = cycle.val) :
    plan.rankCycle execution.witness rank = some cycle := by
  simp [ConfiguredLayout.rankCycle, found, decoded, points,
    cycle.isLt]

end HonestPlacement

/-- The placed sheets recover every live record and its native fields. -/
theorem honestPlacement_projects : HonestPlacementProjects := by
  intro plan execution
  have representable := (Constraints.Run.honest_records_representable _ _ _ _ _ _ _ _ _ _ _ _
    execution.runs execution.encoding)
  obtain ⟨unique, ranks⟩ := HonestPlacement.rankEnumeration plan
  refine ⟨representable, execution.projection.1, execution.projection.2, execution.decodedLength,
    unique, ?_⟩
  intro rank live
  obtain ⟨op, index, found, bound⟩ := ranks rank live
  obtain ⟨record, member, rfl, decoded⟩ := execution.readLocal op index bound
  let cycle : Fin (2 ^ plan.logT) := ⟨record.cycle, representable.2 record member⟩
  obtain ⟨_, _, mode, _, _, encoded, written⟩ := execution.recordFacts record member cycle rfl
  have inTrace : record.committed.cycle < 2 ^ plan.logT := cycle.isLt
  have restored := execution.restoreRecord record member encoded (execution.recoverFields record member)
  refine ⟨record.op, index, record, cycle, inTrace, found, bound,
    execution.followRank found decoded cycle rfl, member, rfl, rfl, decoded, restored,
    ?_, mode, encoded, written⟩
  simp only [ConfiguredLayout.recordsOf, decoded, dite_eq_left inTrace, restored]

/-- The rank of a live local index reads the original record and its encoded fields. -/
private theorem HonestPlacement.liveChecks {plan : ConfiguredLayout}
    (execution : HonestPlacement plan) (op : MOpcode) (index : ℕ)
    (live : index < plan.layout.counts op) :
    MRecordChecks op (plan.recordsOf execution.witness op index) := by
  obtain ⟨_, _, _, _, unique, reads⟩ := honestPlacement_projects plan execution
  obtain ⟨rank, found, _⟩ := unique op index live
  obtain ⟨_, _, record, cycle, _, atRank, _, _, member, rfl, points, _, _, placed, _, encoded, _⟩ :=
    reads rank rank.isLt
  obtain ⟨rfl, rfl⟩ := Prod.mk.inj (Option.some.inj (found.symm.trans atRank))
  have result := (execution.recordFacts record member cycle points).2.2.2.2.1
  rw [placed]
  simp only [classRecord, result, encoded]
  exact encodedChecks record.cycle record.op record.rs1 record.rs2

/-- The placed records and the public padding satisfy the integer and sparse checks.
`crates/binary-jolt-verifier/src/statement/registration.rs::validate_registration_header` -/
theorem honestPlacement_checks : HonestPlacementChecks := by
  intro plan execution
  constructor
  · exact (mLayout_equations_iff_classEquations plan.layout plan.admitted plan.bounded
      (plan.recordsOf execution.witness)).mpr (fun op i live => (execution.liveChecks op i live).1)
  · intro shape auxiliary blocks index block found position _
    have mem : block ∈ plan.layout.classBlocks := blocks ▸ List.mem_of_getElem? found
    have count := (Endpoints.dimensions plan block mem).1
    simp only [ConfiguredLayout.sparseSources, SparseSources.records, found, count]
    split
    · exact (execution.liveChecks _ _ (by assumption)).2
    · exact (dummyRecord_checks _).2.2.2.2

namespace HonestPlacement

open Bridge

/-- Summing the selected polynomial-basis vectors recovers a word's raw field encoding. -/
private theorem packWord (x : Rv64i.Word) :
    ∑ bit, bitPacking bit * Bridge.bitValue x.toNat bit = rawField x.toNat := by
  have low (n : ℕ) : (∑ i ∈ Finset.range n, rawField (2 ^ i) * Bridge.bitValue x.toNat i) =
      rawField (x.toNat % 2 ^ n) := by
    induction n with
    | zero =>
      rw [Finset.range_zero, Finset.sum_empty, pow_zero, Nat.mod_one]
      exact (BF128Ghash.ofBitVec_toBitVec 0).symm
    | succ n ih =>
      rw [Finset.sum_range_succ, ih, Bridge.bitValue]
      have slice (i : ℕ) : (x.toNat % 2 ^ (n + 1)).testBit i =
          ((x.toNat % 2 ^ n).testBit i ^^ (x.toNat.testBit n && (2 ^ n).testBit i)) := by
        rw [Nat.testBit_mod_two_pow, Nat.testBit_mod_two_pow, Nat.testBit_two_pow]
        by_cases eq : n = i
        · subst i
          simp
        · simp [eq, show i < n + 1 ↔ i < n by omega]
      split
      · rename_i set
        rw [mul_one, rawField, rawField, rawField, BF128Ghash.add_eq_ofBitVec,
          BF128Ghash.toBitVec_ofBitVec, BF128Ghash.toBitVec_ofBitVec]
        apply congrArg BF128Ghash.ofBitVec
        apply BitVec.eq_of_getLsbD_eq
        intro i hi
        simp only [BitVec.getLsbD_xor, BitVec.getLsbD_ofNat, hi, decide_true, Bool.true_and,
          slice, set]
      · rename_i unset
        rw [mul_zero, add_zero]
        have same : x.toNat % 2 ^ (n + 1) = x.toNat % 2 ^ n := by
          apply Nat.eq_of_testBit_eq
          intro i
          simp [slice, unset]
        rw [same]
  unfold bitPacking
  rw [Fin.sum_univ_eq_sum_range (fun i => rawField (2 ^ i) * Bridge.bitValue x.toNat i), low,
    Nat.mod_eq_of_lt (show x.toNat < 2 ^ (2 ^ wordBits) from x.isLt)]

variable {plan : ConfiguredLayout} (execution : HonestPlacement plan)

/-- Filtering by class and permuting the committed records preserves distinct cycle pointers. -/
private theorem decodedDistinct (op : MOpcode) :
    ((plan.decoded execution.witness op).map Constraints.Run.CommittedMRecord.cycle).Nodup := by
  have distinct : (execution.integer.map Constraints.Run.MRecord.cycle).Nodup := by
    apply List.nodup_iff_count_eq_one.mpr
    intro cycle present
    obtain ⟨record, member, rfl⟩ := List.mem_map.mp present
    have single := (execution.recordFacts record member
      ⟨record.cycle, execution.encoding.integerInTrace record member⟩ rfl).1
    rw [List.count_eq_countP, List.countP_map, List.countP_eq_length_filter]
    change (mRecordsAt execution.integer record.cycle).length = 1
    rw [single]
    rfl
  rw [((execution.decodedPerm op).map _).nodup_iff, List.map_map]
  exact distinct.sublist (List.filter_sublist.map Constraints.Run.MRecord.cycle)

/-- The sole record at an advice cycle has a unique global rank even after decoding. -/
private theorem uniquePointer (cycle : Fin (2 ^ plan.logT)) (record : Constraints.Run.MRecord)
    (single : mRecordsAt execution.integer cycle = [record]) :
    ∃! rank : Fin plan.liveRecords, plan.rankCycle execution.witness rank = some cycle := by
  have present : record ∈ mRecordsAt execution.integer cycle := by simp [single]
  obtain ⟨member, points⟩ := List.mem_filter.mp present
  have decoded : record.committed ∈ plan.decoded execution.witness record.op :=
    (execution.decodedPerm _).mem_iff.mpr (List.mem_map.mpr
      ⟨record, List.mem_filter.mpr ⟨member, decide_eq_true rfl⟩, rfl⟩)
  obtain ⟨index, lookup⟩ := List.mem_iff_getElem?.mp decoded
  obtain ⟨bound, atIndex⟩ := List.getElem?_eq_some_iff.mp lookup
  have live := (execution.decodedLength record.op) ▸ bound
  obtain ⟨_, _, _, _, unique, reads⟩ := honestPlacement_projects plan execution
  obtain ⟨rank, found, onlyRank⟩ := unique record.op index live
  refine ⟨rank, execution.followRank found lookup cycle (beq_iff_eq.mp points), ?_⟩
  intro other follows
  obtain ⟨op, i, r, t, _, atRank, _, pointer, mem, rfl, time, atLocal, _⟩ := reads other other.isLt
  obtain rfl := Option.some.inj (pointer.symm.trans follows)
  have same := (execution.recordFacts r mem _ time).1.symm.trans single
  obtain rfl := List.cons.inj same |>.1
  obtain ⟨bound', atIndex'⟩ := List.getElem?_eq_some_iff.mp atLocal
  have sameIndex : i = index := by
    apply ((execution.decodedDistinct r.op).getElem_inj (i := i) (j := index)
      (hi := by simpa using bound') (hj := by simpa using bound)).mp
    rw [List.getElem_map, List.getElem_map, atIndex, atIndex']
  exact onlyRank other (sameIndex ▸ atRank)

/-- A unique live rank contributes one even when the sum extends over padding.
The capacity bound embeds the live rank into the padded domain. -/
private theorem sum_unique_rank {live capacity : ℕ} (fits : live ≤ capacity)
    (selected : ℕ → Prop) [DecidablePred selected]
    (unique : ∃! rank : Fin live, selected rank.val) :
    (∑ rank : Fin capacity, if rank.val < live then
      if selected rank.val then (1 : Verifier.Transcript.F128) else 0 else 0) = 1 := by
  obtain ⟨rank, hit, onlyRank⟩ := unique
  let extended : Fin capacity := ⟨rank, rank.isLt.trans_le fits⟩
  rw [Finset.sum_eq_single_of_mem extended (Finset.mem_univ _),
    ite_eq_left (show extended.val < live from rank.isLt), ite_eq_left hit]
  intro other _ different
  split
  · rename_i bound
    apply ite_eq_right
    intro otherHit
    have same : other.val = rank.val := congrArg Fin.val (onlyRank ⟨other.val, bound⟩ otherHit)
    exact different (Fin.ext same)
  · rfl

/-- The live one-hot rows sum to the advice selector, without any contribution from padding. -/
private theorem coverage {logRecords : ℕ} (fits : plan.liveRecords ≤ 2 ^ logRecords)
    (cycle : Fin (2 ^ plan.logT)) :
    (∑ rank : Fin (2 ^ logRecords), if rank.val < plan.liveRecords then
      if plan.rankCycle execution.witness rank = some cycle then (1 : Verifier.Transcript.F128) else 0
      else 0) = if (plan.row execution.witness cycle).variant = some .ADVICE then 1 else 0 := by
  rcases execution.cycleRecords cycle with ⟨inactive, empty⟩ | ⟨record, single, active, _⟩
  · rw [ite_eq_right inactive]
    apply Finset.sum_eq_zero
    intro rank _
    split
    · rename_i live
      obtain ⟨_, _, record, time, _, _, _, pointer, member, _, points, _⟩ :=
        (honestPlacement_projects plan execution).2.2.2.2.2 rank live
      apply ite_eq_right
      intro eq
      have present : record ∈ mRecordsAt execution.integer time :=
        List.mem_filter.mpr ⟨member, beq_iff_eq.mpr points⟩
      rw [Option.some.inj (pointer.symm.trans eq), empty] at present
      exact List.not_mem_nil present
    · rfl
  · rw [ite_eq_left active]
    exact sum_unique_rank fits (fun rank => plan.rankCycle execution.witness rank = some cycle)
      (execution.uniquePointer cycle record single)

open Verifier.Transcript Bridge.CertificateProofs

/-- Restoring the omitted zero entry selects exactly the digit stored on a live rank. -/
private theorem entry_eq {n : ℕ} (entries : Fin (n - 1) → F128) (x y : Fin n)
    (stored : ∀ i, entries i = if x.val = i.val + 1 then 1 else 0) :
    (if y.val = 0 then 1 + ∑ i, entries i
      else ∑ i, if i.val + 1 = y.val then entries i else 0) = if y = x then 1 else 0 := by
  cases n with
  | zero => exact Fin.elim0 x
  | succ n =>
    cases y using Fin.cases with
    | zero =>
      cases x using Fin.cases with
      | zero => simp [stored]
      | succ x =>
        simp only [Fin.val_zero, ↓reduceIte]
        rw [Fintype.sum_eq_single (show Fin (n + 1 - 1) from x)]
        · simp [stored, CharTwo.add_self_eq_zero, (Fin.succ_ne_zero x).symm]
        · intro i different
          rw [stored, ite_eq_right]
          exact fun eq => different (Fin.ext (Nat.succ.inj eq.symm))
    | succ y =>
      simp only [Fin.val_succ, Nat.succ_ne_zero, ↓reduceIte, Nat.add_right_cancel_iff,
        Fin.val_inj, Finset.sum_ite_eq', Finset.mem_univ]
      simp [stored, Fin.ext_iff, eq_comm]

/-- The product of the restored digit entries selects the cycle written by the prover. -/
private theorem indicator_eq {bundle : OracleBundle} (view : BridgeView bundle)
    (data : bundle.Data) (rank : Fin (2 ^ view.logRecords)) (cycle : Fin (2 ^ view.logT))
    (stored : ∀ digit entry, view.pointer.stored data rank digit entry =
      if cycle.val / 2 ^ view.pointer.start digit % 2 ^ view.pointer.width digit =
        entry.val + 1 then 1 else 0) (t : Fin (2 ^ view.logT)) :
    view.pointerIndicator data rank t = if t = cycle then 1 else 0 := by
  let digits := (cycleEquiv view).symm
  have digitEq (d : Fin view.pointer.digitCount) :
      view.pointer.entryAt data rank d (t.val / 2 ^ view.pointer.start d % 2 ^ view.pointer.width d) =
        if digits t d = digits cycle d then 1 else 0 := by
    rw [← cycle_digit (v := view)]
    exact entry_eq _ (digits cycle d) (digits t d) (by
      intro i
      rw [stored, show (digits cycle d).val = _ from cycle_digit (v := view) cycle d])
  unfold BridgeView.pointerIndicator PointerLayout.indicator
  simp only [digitEq]
  split
  · next h => simp [h]
  · next h =>
      have distinct : digits t ≠ digits cycle := fun eq => h (digits.injective eq)
      obtain ⟨d, different⟩ := Function.ne_iff.mp distinct
      exact Finset.prod_eq_zero (Finset.mem_univ d) (ite_eq_right different)

-- CHECK: crates/binary-jolt-prover/src/bitz/placement.rs::write_blocks leaves native columns
-- unchanged by `packed_witness`, including the address chunks.
/-- Placing the native columns preserves the bytecode row selected on each cycle. -/
private theorem selected (R : Type) [Field R] [CharP R 2] (logT : ℕ) (widths : ChunkWidths)
    (trace : Fin (2 ^ logT) → Fin 256 → Bool)
    (lengthEq : logT = plan.logT) (widthsEq : widths = plan.widths)
    (traceEq : ∀ cycle (column : Fin 256), column.val < usedColumns plan.widths →
      trace cycle column = plan.native execution.witness (Fin.ofNat _ cycle.val) column) :
    Protocol.BytecodeRowSelected widths (fun j c => (Protocol.Tables.ofBool (trace j c) : R)) := by
  subst logT widths
  have agree : Constraints.Run.NativeAgree plan.widths trace execution.table := by
    intro j c hc
    rw [traceEq j c hc, show Fin.ofNat (2 ^ plan.logT) j.val = j from
      Fin.ext (Nat.mod_eq_of_lt j.isLt)]
    exact execution.projection.2.native j c (hc.trans_le execution.nativeColumns)
  intro cycle
  rw [(agree.reads R).fetchEq]
  obtain ⟨state, before⟩ := Run.run_prefix _ _ _ _ execution.runs cycle.isLt.le
  obtain ⟨_, _, _, parts, _, _, _, _, _, stored, _⟩ := execution.encoding.cycles cycle state before
  have hot : ∀ c ∈ bytecodeChunks plan.widths, Protocol.Tables.OneHot (execution.table cycle) c.1 c.2 := by
    rw [stored]
    exact (Run.encodes_committedRow_bytecode _ execution.valid.admissible _ _).oneHot
  obtain ⟨bound, fetch⟩ := Protocol.bytecodeRowSelected_bytecodeIndex (R := R)
    plan.widths execution.table cycle hot
  exact ⟨⟨_, bound⟩, fetch⟩

-- CHECK: crates/binary-jolt-prover/src/bitz/placement.rs::write_blocks preserves the fetched row
-- by the native-column agreement in `packed_witness`.
/-- Transporting the trace and public rows along the admitted dimensions preserves decoding. -/
private theorem fetched (logT : ℕ) (widths : ChunkWidths) (trace : Fin (2 ^ logT) → Fin 256 → Bool)
    (rows : Protocol.Tables.PublicRows (Protocol.Tables.logKRam widths)
      (Protocol.Tables.logKBytecode widths))
    (lengthEq : logT = plan.logT) (widthsEq : widths = plan.widths)
    (traceEq : ∀ cycle (column : Fin 256), column.val < usedColumns plan.widths →
      trace cycle column = plan.native execution.witness (Fin.ofNat _ cycle.val) column)
    (rowsEq : HEq rows plan.pub) (time : Fin (2 ^ logT)) :
    Constraints.Run.laneRow plan.configuration trace widths rows time =
      plan.row execution.witness (Fin.cast (congrArg (2 ^ ·) lengthEq) time) := by
  subst logT widths
  have agree : Constraints.Run.NativeAgree plan.widths trace (plan.native execution.witness) := by
    intro j c hc
    rw [traceEq j c hc, show Fin.ofNat (2 ^ plan.logT) j.val = j from
      Fin.ext (Nat.mod_eq_of_lt j.isLt)]
  rw [eq_of_heq rowsEq, agree.row plan.pub plan.configuration]
  rfl

end HonestPlacement

/-- The decoded pointers give agreement, membership and coverage on the native trace. -/
theorem honestPlacement_bridge : HonestPlacementBridge := by
  intro plan execution bundle view data placed
  obtain ⟨traceLength, widths, configured, publicRows, trace, census, tiles, _, stored⟩ := placed
  have live : view.live = plan.liveRecords := by
    rw [view.live_eq, census]
    rfl
  obtain ⟨_, _, _, counts, _, reads⟩ := honestPlacement_projects plan execution
  let time := Fin.cast (congrArg (2 ^ ·) traceLength)
  let slot := Fin.cast (congrArg (2 ^ ·) traceLength.symm)
  have selected : Bridge.BytecodeSelected view data :=
    execution.selected Verifier.Transcript.F128 _ _ _ traceLength widths trace
  have native (t : Fin (2 ^ view.logT)) :
      view.adviceTable data t = (if (plan.row execution.witness (time t)).variant = some .ADVICE
        then 1 else 0) ∧
      view.sourceTable view.registration.adviceSource data ⟨0, Nat.two_pow_pos _⟩ t =
        view.adviceTable data t ∧
      (∑ bit, Bridge.bitPacking bit * view.sourceTable view.registration.immSource data bit t) =
        Bridge.rawField (plan.row execution.witness (time t)).imm.toNat := by
    have row : view.fetchedRow data t = plan.row execution.witness (time t) := by
      unfold Bridge.BridgeView.fetchedRow
      rw [configured]
      exact execution.fetched _ _ _ _ traceLength widths trace publicRows t
    obtain ⟨advice, imm⟩ := bridge_fetch view data selected t
    rw [row] at advice imm
    refine ⟨by simpa only [boolField, decide_eq_true_eq] using advice, ?_, ?_⟩
    · rw [Bridge.BridgeView.sourceTable, view.registration.advice_eq]
      rfl
    · rw [← HonestPlacement.packWord]
      apply Finset.sum_congr rfl
      intro bit _
      rw [Bridge.BridgeView.sourceTable, view.registration.imm_eq, imm, Bridge.bitValue,
        BitVec.testBit_toNat]
      rfl
  have code (rank : Fin (2 ^ view.logRecords)) (op : MOpcode) (index : ℕ)
      (found : plan.rankRecord rank = some (op, index)) :
      view.registration.recordCode rank = op.index.val := by
    have same : view.registration.placement.recordAt rank = plan.rankRecord rank := by
      rw [Bridge.RecordPlacement.recordAt, tiles]
      rfl
    rw [Bridge.Registration.recordCode, same, found]
  have indicator (rank : Fin (2 ^ view.logRecords)) (cycle : Fin (2 ^ plan.logT))
      (active : rank.val < plan.liveRecords)
      (pointer : plan.rankCycle execution.witness rank = some cycle) :=
    HonestPlacement.indicator_eq view data rank (slot cycle) (stored rank cycle active pointer)
  refine ⟨traceLength, live, counts, ?_, native, fun _ _ _ _ => rfl, ?_, ?_⟩
  · intro rank active
    rw [live] at active
    obtain ⟨op, index, record, cycle, inTrace, found, bound, pointer, _, _, points, decoded, _⟩ :=
      reads rank active
    refine ⟨op, index, record.committed, found, bound, decoded, code rank op index found, inTrace, ?_⟩
    intro t
    simp only [indicator rank cycle active pointer, Fin.ext_iff, slot, Fin.val_cast,
      Constraints.Run.MRecord.committed, points]
  · intro rank active
    rw [live] at active
    obtain ⟨op, index, record, cycle, _, found, _, pointer, member, same, points, _⟩ :=
      reads rank active
    obtain ⟨_, advice, _, imm, _⟩ := execution.recordFacts record member cycle points
    rw [same] at imm
    have pull (source : Fin view.sourceCount) (bit : Fin (2 ^ Bridge.wordBits)) :
        view.virtualSource source data rank bit = view.sourceTable source data bit (slot cycle) := by
      simp only [Bridge.BridgeView.virtualSource, Bridge.BridgeView.recordBit,
        indicator rank cycle active pointer, ite_mul, zero_mul, one_mul, Finset.sum_ite_eq',
        Finset.mem_univ, ↓reduceIte]
      rfl
    obtain ⟨selector, flag, packed⟩ := native (slot cycle)
    have back : time (slot cycle) = cycle := Fin.ext rfl
    rw [back, advice, ite_eq_left rfl] at selector
    rw [back, imm] at packed
    simp only [pull, flag, selector, packed, code rank op index found, and_self]
  · intro t
    rw [(native t).1, ← execution.coverage (live ▸ view.live_le) (time t)]
    unfold Bridge.liveCountTable
    apply Finset.sum_congr rfl
    intro rank _
    rw [live]
    split
    · next active =>
        obtain ⟨_, _, _, cycle, _, _, _, pointer, _⟩ := reads rank active
        simp only [indicator rank cycle active pointer, pointer, Option.some.injEq,
          Fin.ext_iff, time, slot, Fin.val_cast, eq_comm]
    · rfl

/-- The configured projection reads the bits that satisfy the input language. -/
theorem honestPlacement_stage : HonestPlacementStage := by
  intro stage execution earlier data placed carried
  refine ⟨(stage.projection_eq data).trans (congrArg stage.plan.witnessBits placed), carried, ?_⟩
  change IntegerEquationsHold _ (stage.plan.witnessBits (stage.witness data))
  rw [placed]
  exact (honestPlacement_checks _ execution).1

end BinaryJoltQed.Piop.Integer
