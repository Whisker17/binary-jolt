import BinaryJoltQed.Machine.Run.Proofs.Complete
import BinaryJoltQed.Piop.Composition.Proofs.Reduction.HonestResponses
import BinaryJoltQed.Piop.Composition.Proofs.Reduction.StoreTensorPadding
import BinaryJoltQed.Piop.Ports.Proofs.Run.Reconstruct
import BinaryJoltQed.Spec.Proofs.Counts.Classes

/-!
# Crossing reads from the packed honest execution

The two live tables permute the projections of the semantic records. Their
committed increments therefore give the same RAM before each cycle. Only the
native columns of sheet zero must agree with the execution trace.
-/

noncomputable section

namespace BinaryJoltQed.Piop.Composition.Epoch1.CrossingRegistration

open Interactive Verifier Verifier.Transcript
open BinaryJoltQed.Rv64i (StraddleRecord Program Window State)
open BinaryJoltQed.Constraints.Run (MRecord IntegerEncoder NativeAgree HonestPremises
  HonestEncoding RecordsRepresentable)
open BinaryJoltQed.Constraints.Run.Epoch1 (crossingPort)
open BinaryJoltQed.Protocol.Layout (ChunkWidths readColumn usedColumns)
open BinaryJoltQed.Protocol.Tables (PublicRows logKRam logKBytecode)
open Straddle (Family familyRecords project cycleValueWord)
open private Constraints.Run.pair_mem from BinaryJoltQed.Spec.Proofs.Counts.Classes
open private Constraints.Run.Epoch1.crossingPort_writeAt from BinaryJoltQed.Piop.Ports.Proofs.Run.Scan
open private Machine.Run.Replay.checks from BinaryJoltQed.Machine.Run.Proofs.Complete

private theorem family_partition (rs : List StraddleRecord) :
    (familyRecords .load rs ++ familyRecords .store rs).Perm rs := by
  have other : familyRecords .store rs =
      rs.filter fun r => !decide (r.pair ∈ Family.load.pairs) := by
    unfold familyRecords
    apply List.filter_congr
    intro r _
    have cross : r.offset < 8 ∧ 8 < r.offset + r.kind.width :=
      of_decide_eq_true r.straddling
    have mem : r.pair ∈ Constraints.Run.familyPairs (Constraints.Run.pairFamily r.pair) :=
      Constraints.Run.pair_mem r.kind cross.1 cross.2
    cases h : Constraints.Run.pairFamily r.pair with
    | load =>
      rw [h] at mem
      have yes : r.pair ∈ Family.load.pairs := mem
      have no : r.pair ∉ Family.store.pairs := fun hit =>
        nomatch h.symm.trans (Constraints.Run.pairFamily_of_mem (fam := .store) hit)
      simp [yes, no]
    | store =>
      rw [h] at mem
      have yes : r.pair ∈ Family.store.pairs := mem
      have no : r.pair ∉ Family.load.pairs := fun hit =>
        nomatch h.symm.trans (Constraints.Run.pairFamily_of_mem (fam := .load) hit)
      simp [yes, no]
  rw [other]
  exact List.filter_append_perm (fun r => decide (r.pair ∈ Family.load.pairs)) rs

/-- Reordering by class and rank preserves the update of every word at every cycle. -/
private theorem projected_updates {T : ℕ} (widths : ChunkWidths) (rs : List StraddleRecord)
    (tables : (f : Family) → Straddle.Table f)
    (live : ∀ f, (tables f).live.Perm
      ((familyRecords f rs).map fun r => (r.pair, project f r)))
    (k : Fin (2 ^ logKRam widths)) (i : Fin 64) (j : Fin T) :
    Constraints.Run.Epoch1.recordIncrement (R := ZMod 2) widths
        ((tables .load).live ++ (tables .store).live) k i j =
      Constraints.Run.recordIncrement widths rs k i j := by
  let place := fun r : StraddleRecord =>
    (r.pair, project (if r.kind.isStore then .store else .load) r)
  have perm (f : Family) : (tables f).live.Perm ((familyRecords f rs).map place) := by
    refine (live f).trans (List.Perm.of_eq (List.map_congr_left ?_))
    intro r hr
    have mem : r.pair ∈ f.pairs := of_decide_eq_true (List.mem_filter.mp hr).2
    have kind : (if r.kind.isStore then Family.store else Family.load) = f := by
      cases f with
      | load =>
        have loads : ∀ p ∈ Family.load.pairs, p.kind.isStore = false := by decide
        exact ite_eq_right (Bool.eq_false_iff.mp (loads _ mem))
      | store =>
        have stores : ∀ p ∈ Family.store.pairs, p.kind.isStore = true := by decide
        exact ite_eq_left (stores _ mem)
    simp only [place, kind]
  have allRows : ((tables .load).live ++ (tables .store).live).Perm (rs.map place) := by
    refine ((perm .load).append (perm .store)).trans ?_
    rw [← List.map_append]
    exact (family_partition rs).map place
  have write (r : StraddleRecord) : (crossingPort (place r)).writeAt k.val = r.delta k := by
    refine Constraints.Run.Epoch1.crossingPort_writeAt (place r) r rfl rfl ?_ k
    intro store
    change r.kind.isStore = true at store
    simp [place, store, project]
  unfold Constraints.Run.Epoch1.recordIncrement Constraints.Run.recordIncrement
  refine (((allRows.filter (fun row => decide (row.2.cycle = j.val))).map
    (fun row => (Protocol.Tables.ofBool
      (((crossingPort row).writeAt k.val).getLsbD i.val) : ZMod 2))).sum_eq).trans ?_
  rw [List.filter_map, List.map_map]
  have time (r : StraddleRecord) : (place r).2.cycle = r.cycle := rfl
  simp only [Function.comp_def, time, write, StraddleRecord.recordsAt, ← Bool.beq_eq_decide_eq]

private theorem packed_hot {T : ℕ} {widths : ChunkWidths} {B C : Fin T → Fin 256 → Bool}
    (same : NativeAgree widths B C) (hot : Machine.Run.Hot widths C) :
    Machine.Run.Hot widths B := by
  intro j c hc a b ha la hb lb first second
  have bound : c.1 + (2 ^ c.2 - 1) ≤ usedColumns widths := Constraints.Run.chunk_end_le hc
  have read (n : ℕ) (pos : 1 ≤ n) (hn : n < 2 ^ c.2) :
      readColumn (B j) (c.1 + n - 1) = readColumn (C j) (c.1 + n - 1) := by
    unfold readColumn
    split
    · exact same j _ (by change c.1 + n - 1 < usedColumns widths; omega)
    · rfl
  rw [read a ha la] at first
  rw [read b hb lb] at second
  exact hot j c hc a b ha la hb lb first second

/-- Read the pre-state from the packed trace and live projected rows, before
using any load equation or store equation. -/
private theorem packed_ram {T : ℕ} {widths : ChunkWidths}
    (pub : PublicRows (logKRam widths) (logKBytecode widths))
    {B C : Fin T → Fin 256 → Bool} (same : NativeAgree widths B C)
    (hot : Machine.Run.Hot widths C) (rs : List StraddleRecord)
    (tables : (f : Family) → Straddle.Table f)
    (live : ∀ f, (tables f).live.Perm
      ((familyRecords f rs).map fun r => (r.pair, project f r)))
    (j : Fin T) (k : Fin (2 ^ logKRam widths)) :
    Constraints.Run.Epoch1.scanRam B widths ((tables .load).live ++ (tables .store).live)
      pub j.val k = (Constraints.Run.tableState rs C widths pub j).ram k := by
  rw [← (Constraints.Run.Epoch1.scanAgreesWithHistory B widths pub
    ((tables .load).live ++ (tables .store).live) (packed_hot same hot)).1 k j,
    ← (same.words pub rs).2.2]
  change _ = Protocol.wordOf fun i => Constraints.Run.ramVal widths (Protocol.boolTable B) rs pub k i j
  simp only [Constraints.Run.Epoch1.ramVal, Constraints.Run.ramVal,
    projected_updates (T := T) widths rs tables live]

variable {admitted : Admitted} {bundle : OracleBundle}
    {view : Reduce.Cycles.TableView admitted bundle}
    (p : Placement view) (prog : Memory.Bytecode.NativeConfiguration admitted) (data : bundle.Data)
    {program : Program} {window : Window (2 ^ admitted.logKRam)} {panic : Bool}
    {final : State (2 ^ admitted.logKRam)} {encode : IntegerEncoder}
    {native : Fin (2 ^ admitted.logT) → Fin 256 → Bool}
    {rs : List StraddleRecord} {ms : List MRecord}

/-- One semantic record supplies both old words and the cycle's value word.
For a discard load the replayed result already accounts for the zero destination. -/
private theorem record_words
    (lines : prog.configuration.ZicclsmLines)
    (prem : HonestPremises (logT := admitted.logT) prog.configuration admitted.widths
      prog.pub program window panic final)
    (enc : HonestEncoding prog.configuration encode admitted.widths prog.pub program window
      (Run.initialState prog.pub) (2 ^ admitted.logT) native rs ms)
    (same : NativeAgree admitted.widths (Placed.trace p data) native)
    (live : ∀ f, (Placed.table p data f).live.Perm
      ((familyRecords f rs).map fun r => (r.pair, project f r)))
    {f : Family} {g : ℕ} (r : StraddleRecord) (member : r ∈ rs)
    (row : (Placed.table p data f).row g = project f r) :
    Placed.oldPair p prog data f g = r.oldPair ∧
    (r.kind.isStore = false → cycleValueWord .load (Placed.cycle p prog data r.cycle) =
      r.loadResult) ∧
    (r.kind.isStore = true → cycleValueWord .store (Placed.cycle p prog data r.cycle) =
      r.source) := by
  have time := enc.straddleInTrace r member
  let j : Fin (2 ^ admitted.logT) := ⟨r.cycle, time⟩
  have checks := (Machine.Run.Replay.checks lines prem enc j).2.2
  have here : r ∈ StraddleRecord.recordsAt rs j.val := by
    exact List.mem_filter.mpr ⟨member, beq_iff_eq.mpr rfl⟩
  have a := checks.agrees r here
  have mem := packed_ram prog.pub same (Machine.Run.Replay.hot lines prem enc) rs
    (Placed.table p data) live j
  have lo := (mem ⟨r.baseWord, Nat.lt_of_succ_lt a.inside⟩).trans a.oldLow.symm
  have hi := (mem ⟨r.baseWord + 1, a.inside⟩).trans a.oldHigh.symm
  constructor
  · unfold Placed.oldPair
    rw [row]
    exact congrArg₂ (fun high low : Rv64i.Word => high ++ low) hi lo
  have pre : (Placed.cycle p prog data r.cycle).rdPre =
      (Constraints.Run.laneBase rs native admitted.widths prog.pub j).rdPreValue := by
    rw [Placed.cycle, dite_eq_left time]
    change (Protocol.laneBase (Placed.trace p data) admitted.widths prog.pub j).rdPreValue = _
    rewrite [(same.words prog.pub rs).1]
    rfl
  have inc : (Placed.cycle p prog data r.cycle).inc =
      (Protocol.laneParts native admitted.widths j).inc := by
    rw [Placed.cycle, dite_eq_left time]
    change (Protocol.laneParts (Placed.trace p data) admitted.widths j).inc = _
    rw [same.parts]
  constructor
  · intro load
    rw [cycleValueWord, pre, inc]
    exact (a.result load).symm
  · intro store
    exact pre.trans (a.source store).symm

/-- The four inputs of `honest_responses` at the same packed datum. Counts
refer to the live records of each class. Capacity may exceed their sum, even
when the family is idle. No value-check outcome or pointer agreement is needed.
`crates/binary-jolt-prover/src/stages/link/ports/straddle.rs::write_straddle_records`,
`crates/binary-jolt-prover/src/bitz/bridge/straddle.rs::fold_tiles` -/
theorem packed_reads
    (lines : prog.configuration.ZicclsmLines)
    (prem : HonestPremises (logT := admitted.logT) prog.configuration admitted.widths
      prog.pub program window panic final)
    (enc : HonestEncoding prog.configuration encode admitted.widths prog.pub program window
      (Run.initialState prog.pub) (2 ^ admitted.logT) native rs ms)
    (packed : p.witness data = p.frame.placeRecords
      (fun j => native (Fin.cast (congrArg (2 ^ ·) p.trace) j)) rs ms)
    (counts : ∀ f, Straddle.CountsMatch f (p.frame.census f) (familyRecords f rs)) :
    (∀ f, ∀ g < (p.frame.census f).live,
      ((Placed.table p data f).row g).cycle < 2 ^ admitted.logT) ∧
    (∀ g h j, (p.frame.census .load).unrank g = some (h, j) →
      cycleValueWord .load (Placed.cycle p prog data ((Placed.table p data .load).row g).cycle) =
        Straddle.resultWord (Family.load.pair h) (Placed.oldPair p prog data .load g)) ∧
    (∀ g h j, (p.frame.census .store).unrank g = some (h, j) → ∀ lane < 2, ∀ z < 64,
      (Placed.table p data .store).deltaColumn F128 g (64 * lane + z) =
        Straddle.boolF ((Straddle.deltaWord (Family.store.pair h) (Placed.oldPair p prog data .store g)
          (cycleValueWord .store (Placed.cycle p prog data ((Placed.table p data .store).row g).cycle))
          lane).getLsbD z)) ∧
    (∀ g, (p.frame.census .store).live ≤ g → g < p.frame.ranks .store →
      ∀ i < 128, (Placed.table p data .store).deltaColumn F128 g i = 0) := by
  let bits := fun j : Fin (2 ^ p.frame.logT) => native (Fin.cast (congrArg (2 ^ ·) p.trace) j)
  have rep : RecordsRepresentable (2 ^ p.frame.logT) (2 ^ p.frame.logKRam) rs ms := by
    rw [p.trace, p.ram]
    exact Constraints.Run.honest_records_representable prog.configuration encode admitted.widths
      prog.pub program window (Run.initialState prog.pub) final (2 ^ admitted.logT) native rs ms
      prem.runs enc
  have same : NativeAgree admitted.widths (Placed.trace p data) native := by
    intro j c used
    have low : c.val < p.frame.nativeColumns := by
      change c.val < usedColumns p.frame.widths
      rwa [p.widths]
    let t := Fin.cast (congrArg (2 ^ ·) p.trace.symm) j
    unfold Placed.trace
    rw [packed]
    exact (p.frame.placeRecords_native bits rs ms t c low).trans
      (congrArg (fun k => native k c) (Fin.ext rfl))
  have live (f : Family) : (Placed.table p data f).live.Perm
      ((familyRecords f rs).map fun r => (r.pair, project f r)) := by
    apply Straddle.live_perm_of_rows (table := Placed.table p data f) (counts f)
    intro g hg
    change p.frame.decodeRow (p.witness data) f g = p.frame.honestRow f rs g
    rw [packed]
    exact p.frame.decodeRow_live bits rs ms rep f hg
  have atRank (f : Family) (g : ℕ) (h : Fin f.flagCount) (j : ℕ)
      (tile : (p.frame.census f).unrank g = some (h, j)) :
      ∃ r ∈ rs, r.pair = f.pair h ∧ (Placed.table p data f).row g = project f r := by
    obtain ⟨r, hr, row⟩ := p.frame.decodeRow_live_record bits rs ms rep f (counts f) tile
    refine ⟨r, (List.mem_filter.mp (List.mem_filter.mp hr).1).1, Straddle.classRecords_pair hr, ?_⟩
    change p.frame.decodeRow (p.witness data) f g = _
    rw [packed]
    exact row
  refine ⟨?_, ?_, ?_, ?_⟩
  · intro f g hg
    obtain ⟨⟨h, j⟩, tile⟩ := Option.isSome_iff_exists.mp
      (((p.frame.census f).unrank_isSome_iff g).mpr hg)
    obtain ⟨r, member, _, row⟩ := atRank f g h j tile
    rw [row]
    exact enc.straddleInTrace r member
  · intro g h j tile
    obtain ⟨r, member, pair, row⟩ := atRank .load g h j tile
    obtain ⟨old, result, _⟩ := record_words p prog data lines prem enc same live r member row
    have loads : ∀ q ∈ Family.load.pairs, q.kind.isStore = false := by decide
    have load : r.kind.isStore = false := loads r.pair (by rw [pair]; exact List.get_mem _ _)
    rw [row, old, ← pair]
    exact (result load).trans (Straddle.resultWord_eq_loadResult r).symm
  · intro g h j tile lane hl z hz
    obtain ⟨r, member, pair, row⟩ := atRank .store g h j tile
    obtain ⟨old, _, source⟩ := record_words p prog data lines prem enc same live r member row
    have stores : ∀ q ∈ Family.store.pairs, q.kind.isStore = true := by decide
    have store : r.kind.isStore = true := stores r.pair (by rw [pair]; exact List.get_mem _ _)
    let l : Fin 2 := ⟨lane, hl⟩
    rw [Straddle.Table.deltaColumn, row, old, ← pair]
    change Straddle.boolF (F := F128) ((Straddle.deltaPair r).getLsbD (64 * l.val + z)) =
      Straddle.boolF ((Straddle.deltaWord r.pair r.oldPair
        (cycleValueWord .store (Placed.cycle p prog data r.cycle)) l.val).getLsbD z)
    rw [source store, Straddle.deltaPair_getLsbD r l hz]
    exact congrArg (fun w : Rv64i.Word => Straddle.boolF (F := F128) (w.getLsbD z))
      (Straddle.deltaWord_eq_increment r store l).symm
  · intro g inactive _ i _
    have blank : (Placed.table p data .store).row g = Straddle.Projected.blank .store := by
      change p.frame.decodeRow (p.witness data) .store g = _
      rw [packed]
      exact p.frame.decodeRow_inactive bits rs ms rep .store (counts .store) inactive
    rw [Straddle.Table.deltaColumn, blank]
    change Straddle.boolF ((0#128).getLsbD i) = (0 : F128)
    rewrite [BitVec.getLsbD_zero]
    rfl

end BinaryJoltQed.Piop.Composition.Epoch1.CrossingRegistration
