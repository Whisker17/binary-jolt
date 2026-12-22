import BinaryJoltQed.Constraints.Run.Proofs.RamAgreement
import BinaryJoltQed.Piop.Ports.Proofs.Run.Tables
import BinaryJoltQed.Piop.Straddle.Proofs.KeyLink
import BinaryJoltQed.Piop.Straddle.Proofs.Projection

/-!
# Crossing records in the extracted epoch-1 state

Reconstruction reads both words before the named cycle, even for a discard load. The RAM
agreement theorem identifies them with the extracted state without using any crossing check.
On live ranks the key link then identifies the decoded access, and the value equations give
the load result or both lanes of the committed store increment.
-/

namespace BinaryJoltQed.Constraints.Run.Epoch1

open BinaryJoltQed.Bytecode (Configuration straddles)
open BinaryJoltQed.Piop.Straddle
open BinaryJoltQed.Protocol.Layout (ChunkWidths constraintChunks)
open BinaryJoltQed.Protocol.Tables (PublicRows logKRam logKBytecode OneHot)
open BinaryJoltQed.Rv64i (Program Word State StraddleRecord StraddleObligations)
open BinaryJoltQed.Rv64i.StraddleRecord (recordsAt)
open BinaryJoltQed.Verifier.Transcript (F128)

section Memory

variable {T : ℕ} (B : Fin T → Fin 256 → Bool) (widths : ChunkWidths)
  (pub : PublicRows (logKRam widths) (logKBytecode widths)) (rows : List CrossingRow)
  (cfg : Configuration) {low : Word} {prog : Program}

/-- Each in-window old word is the corresponding word of the extracted pre-state. The
store source is the same cycle's destination pre-value. -/
theorem reconstruct_agrees_stateAt
    (encoded : Protocol.Configured.RowsEncoded cfg low pub)
    (listed : ListsProgram cfg prog low pub) (ramExp : logKRam widths ≤ 64)
    (hot : ∀ j, ∀ c ∈ constraintChunks widths, OneHot (B j) c.1 c.2)
    {row : CrossingRow} {r : StraddleRecord} (found : reconstruct B widths pub rows row = some r)
    (j : Fin T) (time : r.cycle = j.val) :
    (∀ k : Fin (2 ^ logKRam widths), k.val = r.baseWord →
      (stateAt B widths pub rows cfg j.val).ram k = r.oldLow) ∧
    (∀ k : Fin (2 ^ logKRam widths), k.val = r.baseWord + 1 →
      (stateAt B widths pub rows cfg j.val).ram k = r.oldHigh) ∧
    (r.kind.isStore = true → r.source = (laneBase rows B widths pub j).rdPreValue) := by
  rw [stateAt_ram_eq_tableState B widths pub rows cfg encoded listed ramExp hot j]
  exact reconstruct_agrees_memory B widths pub rows hot row r found j time

/-- The two words read by the value check at a rank, with the base word in the low half. -/
def scanPairs {family : Family} (table : Table family) (g : ℕ) : BitVec 128 :=
  let row := table.row g
  let ram := scanWord B widths rows pub row.cycle
  ram (row.baseWord + 1) ++ ram row.baseWord

/-- At a live rank the two old-word inputs of the value equations are the bits of the
extracted RAM pair. This identification needs neither the key nor the value identity. -/
theorem valueReads_oldWords_stateAt
    (encoded : Protocol.Configured.RowsEncoded cfg low pub)
    (listed : ListsProgram cfg prog low pub) (ramExp : logKRam widths ≤ 64)
    (hot : ∀ j, ∀ c ∈ constraintChunks widths, OneHot (B j) c.1 c.2)
    {family : Family} (table : Table family) {view : ℕ} {cycles : ℕ → LinkCycle}
    {w : ValueWitness F128}
    (reads : ValueReads table view cycles (scanPairs B widths pub rows table) w)
    (g : ℕ) (live : g < table.census.live)
    (inside : (table.row g).baseWord + 1 < 2 ^ logKRam widths) :
    w.oldWords g = pairBits ((stateAt B widths pub rows cfg (table.row g).cycle).pairAt
      ⟨(table.row g).baseWord, by omega⟩) := by
  simp only [reads.oldWords g live, State.pairAt, State.nextWord, dite_eq_left inside,
    stateAt_ram_eq_scanRam B widths pub rows cfg encoded listed ramExp hot, scanPairs, scanRam]

end Memory

/-- Every reconstructed record naming a trace cycle reads the actual extracted RAM pair
before that cycle. This also covers repeated records and loads to register zero. -/
theorem recordsAt_agrees_extract {logT : ℕ} {F : Type*} [DecidableEq F] [One F]
    (cfg : Configuration) (widths : ChunkWidths) (bits : Fin (2 ^ logT) → Fin 256 → F)
    (rows : List CrossingRow) (pub : PublicRows (logKRam widths) (logKBytecode widths))
    {low : Word} {prog : Program} (encoded : Protocol.Configured.RowsEncoded cfg low pub)
    (listed : ListsProgram cfg prog low pub) (ramExp : logKRam widths ≤ 64)
    (hot : ∀ j, ∀ c ∈ constraintChunks widths, OneHot (Run.boolOf bits j) c.1 c.2)
    (j : Fin (2 ^ logT)) (r : StraddleRecord)
    (mem : r ∈ recordsAt (records (Run.boolOf bits) widths pub rows) j.val)
    (inside : r.baseWord + 1 < 2 ^ logKRam widths) :
    let σ := extract cfg widths bits rows pub j.castSucc
    r.oldLow = σ.ram ⟨r.baseWord, by omega⟩ ∧
    r.oldHigh = σ.ram ⟨r.baseWord + 1, inside⟩ ∧
    r.oldPair = σ.pairAt ⟨r.baseWord, by omega⟩ ∧
    (r.kind.isStore = true → r.source = (laneBase rows (Run.boolOf bits) widths pub j).rdPreValue) := by
  obtain ⟨member, time⟩ := List.mem_filter.mp mem
  obtain ⟨row, _, found⟩ := List.mem_filterMap.mp member
  obtain ⟨lo, hi, source⟩ := reconstruct_agrees_stateAt (Run.boolOf bits) widths pub rows cfg
    encoded listed ramExp hot found j (eq_of_beq time)
  have first := (lo ⟨r.baseWord, by omega⟩ rfl).symm
  have second := (hi ⟨r.baseWord + 1, inside⟩ rfl).symm
  refine ⟨first, second, ?_, source⟩
  change r.oldPair = (stateAt (Run.boolOf bits) widths pub rows cfg j.val).pairAt
    ⟨r.baseWord, by omega⟩
  rw [StraddleRecord.oldPair, State.pairAt, State.nextWord, dite_eq_left inside, first, second]

private theorem delta_eq_of_bits (table : Table .store) (g : ℕ) (r : StraddleRecord)
    (bits : ∀ lane : Fin 2, ∀ z < 64, table.deltaColumn F128 g (64 * lane.val + z) =
      boolF ((r.increment lane).getLsbD z)) :
    (table.row g).delta.getD 0 = deltaPair r := by
  have column (i : ℕ) : table.deltaColumn F128 g i =
      boolF (((table.row g).delta.getD 0).getLsbD i) := by
    cases hd : (table.row g).delta <;> simp [Table.deltaColumn, hd]
  have injective : Function.Injective (boolF : Bool → F128) := by
    intro a b
    cases a <;> cases b <;> simp [boolF]
  apply BitVec.eq_of_getLsbD_eq
  intro i hi
  let lane : Fin 2 := ⟨i / 64, by omega⟩
  have hz : i % 64 < 64 := Nat.mod_lt _ (by decide)
  have atBit := bits lane (i % 64) hz
  rw [column, ← deltaPair_getLsbD r lane hz,
    show 64 * lane.val + i % 64 = i from Nat.div_add_mod i 64] at atBit
  exact injective atBit

/-- The load equation binds the result. The store equations bind the entire increment,
including the bits outside the write mask. -/
private theorem rank_values {family : Family} (table : Table family) (valid : table.Valid)
    {view : ℕ} {cycles : ℕ → LinkCycle} {old : ℕ → BitVec 128} {w : ValueWitness F128}
    (reads : ValueReads table view cycles old w) (value : ValueHolds table view w)
    {g i : ℕ} {h : Fin family.flagCount} (live : g < table.census.live)
    (tile : table.census.unrank g = some (h, i)) (r : StraddleRecord)
    (pair : family.pair h = r.pair) (words : old g = r.oldPair)
    (source : r.kind.isStore = true → r.source = (cycles (table.row g).cycle).rdPre) :
    (r.kind.isStore = false → r.loadResult = cycleValueWord .load (cycles (table.row g).cycle)) ∧
    (r.kind.isStore = true → (table.row g).delta.getD 0 = deltaPair r) := by
  have stored := live.trans_le valid.1
  have member : family.pair h ∈ family.pairs := List.get_mem _ _
  rw [pair] at member
  cases family with
  | load =>
    have loads : ∀ p ∈ Family.load.pairs, p.kind.isStore = false := by decide
    have load : r.kind.isStore = false := loads _ member
    refine ⟨fun _ => ?_, fun store => Bool.noConfusion (load.symm.trans store)⟩
    have out := (residual_load_iff (table.valueShape view) w tile
      (cycleValueWord .load (cycles (table.row g).cycle)) (old g)
      (by rw [reads.pointer]; exact reads.sources g live) (reads.oldWords g live)).mp
        (value g (stored.trans_le valid.2))
    rw [pair, words] at out
    exact (resultWord_eq_loadResult r).symm.trans out.symm
  | store =>
    have stores : ∀ p ∈ Family.store.pairs, p.kind.isStore = true := by decide
    have store : r.kind.isStore = true := stores _ member
    refine ⟨fun load => Bool.noConfusion (store.symm.trans load), fun _ => ?_⟩
    have delta := (residual_store_iff (table.valueShape view) valid w tile
      (recordSource table cycles g) (old g)
      (by rw [reads.pointer]; exact reads.sources g live) (reads.oldWords g live)).mp
        (value g (stored.trans_le valid.2))
    have src : recordSource table cycles g = r.source := (source store).symm
    apply delta_eq_of_bits table g r
    intro lane z hz
    have bit : 64 * lane.val + z < 128 := by omega
    rw [← reads.committed rfl g stored _ bit, ← deltaWord_eq_increment r store]
    rw [pair, words, src] at delta
    exact delta lane.val lane.isLt z hz

section Live

variable {logT : ℕ} (B : Fin (2 ^ logT) → Fin 256 → Bool) (widths : ChunkWidths)
  (pub : PublicRows (logKRam widths) (logKBytecode widths)) (rows : List CrossingRow)
  (cfg : Configuration) {low : Word} {prog : Program}
  (encoded : Protocol.Configured.RowsEncoded cfg low pub)
  (listed : ListsProgram cfg prog low pub) (ramExp : logKRam widths ≤ 61)
  (hot : ∀ j, ∀ c ∈ constraintChunks widths, OneHot (B j) c.1 c.2)
  (cycles : ℕ → LinkCycle)
  (decoded : ∀ j : Fin (2 ^ logT), cycles j.val =
    linkCycleOf cfg (laneRow cfg B widths pub j) (laneBase rows B widths pub j)
      (Protocol.laneParts B widths j))

include encoded listed ramExp hot decoded in
/-- The key and value identities for one family give agreement of each live crossing
with the extracted state and identify the committed update on stores. The 61-bit bound
keeps the relative byte address from wrapping. -/
theorem liveRow_agrees_stateAt {family : Family} (table : Table family) (valid : table.Valid)
    (inside : ∀ g < table.census.live, (table.row g).baseWord + 1 < 2 ^ logKRam widths)
    (key : ∀ α b u, TableKeyLinkAt logT table (fun n => (cycles n).key) α b u)
    {view : ℕ} {w : ValueWitness F128}
    (reads : ValueReads table view cycles (scanPairs B widths pub rows table) w)
    (value : ValueHolds table view w) (row : CrossingRow) (mem : row ∈ table.live) :
    straddles row.1.kind.width row.1.offset = true ∧ row.2.cycle < 2 ^ logT ∧
    ∀ r, reconstruct B widths pub rows row = some r →
      (row.1.kind.isStore = true → row.2.delta.getD 0 = deltaPair r) ∧
      ∀ j : Fin (2 ^ logT), r.cycle = j.val →
        r.Agrees cfg (stateAt B widths pub rows cfg j.val) (laneRow cfg B widths pub j)
          (laneBase rows B widths pub j) (Protocol.laneParts B widths j) := by
  obtain ⟨g, hg, atRank⟩ := List.mem_filterMap.mp mem
  obtain ⟨⟨h, i⟩, tile, rfl⟩ := Option.map_eq_some_iff.mp atRank
  have live := List.mem_range.mp hg
  obtain ⟨bound, linked⟩ := tableKey_agrees logT table valid _ key g live
  refine ⟨family.pair_straddles h, bound, ?_⟩
  intro r found
  have fields : r.cycle = (table.row g).cycle ∧ r.pair = family.pair h ∧
      r.baseWord = (table.row g).baseWord ∧ scanPairs B widths pub rows table g = r.oldPair := by
    rw [reconstruct, dite_eq_left (family.pair_straddles h)] at found
    cases Option.some.inj found
    exact ⟨rfl, rfl, rfl, rfl⟩
  obtain ⟨cycle, pair, base, words⟩ := fields
  let j : Fin (2 ^ logT) := ⟨(table.row g).cycle, bound⟩
  have here : cycles (table.row g).cycle =
      linkCycleOf cfg (laneRow cfg B widths pub j) (laneBase rows B widths pub j)
        (Protocol.laneParts B widths j) := decoded j
  have link : KeyAgrees (cycles (table.row g).cycle).key r.pair r.baseWord := by
    rw [pair, base]
    exact linked _ (by simp [Table.pairAt, tile])
  rw [here] at link
  have member : r.pair ∈ family.pairs := by rw [pair]; exact List.get_mem _ _
  have fits : r.baseWord + 1 < 2 ^ logKRam widths := base.symm ▸ inside g live
  have window : 2 ^ logKRam widths ≤ 2 ^ 61 := Nat.pow_le_pow_right (by decide) ramExp
  have word : r.baseWord < 2 ^ 61 :=
    ((Nat.lt_succ_self _).trans fits).trans_le window
  have access := keyAgreement_of_keyAgrees member
    ((Protocol.laneParts_ramIndex_lt B widths j).trans_le window) word link
  obtain ⟨lo, hi, source⟩ := reconstruct_agrees_stateAt B widths pub rows cfg
    encoded listed (by omega) hot found j cycle
  obtain ⟨result, delta⟩ := rank_values table valid reads value live tile r pair.symm words
    (by rw [here]; exact source)
  constructor
  · change (family.pair h).kind.isStore = true → (table.row g).delta.getD 0 = deltaPair r
    rw [← pair]
    exact delta
  · intro k time
    have same : k = j := Fin.ext (time.symm.trans cycle)
    subst k
    rw [here] at result
    exact ⟨access.kind, access.baseWord, access.offset, fits,
      (lo ⟨r.baseWord, by omega⟩ rfl).symm, (hi ⟨r.baseWord + 1, fits⟩ rfl).symm, source, result⟩

private theorem live_count {family : Family} (table : Table family) (j : ℕ) :
    (table.live.filter fun row => row.2.cycle == j).length = coverCount table.records j := by
  have pointers : table.live.map (fun row => row.2.cycle) =
      (List.range table.census.live).map (fun g => (table.row g).cycle) := by
    rw [Table.live, List.map_filterMap, ← List.filterMap_eq_map]
    apply List.filterMap_congr
    intro g hg
    obtain ⟨⟨h, i⟩, tile⟩ := Option.isSome_iff_exists.mp
      ((table.census.unrank_isSome_iff g).mpr (List.mem_range.mp hg))
    simp [tile]
  have count := congrArg (fun xs : List ℕ => (xs.filter fun n => n == j).length) pointers
  simp only [List.filter_map, List.length_map, Function.comp_def] at count
  rw [count, ← List.toFinset_card_of_nodup (List.nodup_range.filter _), coverCount]
  apply congrArg Finset.card
  apply Finset.ext
  intro g
  have rhs : g ∈ (Finset.range table.records.live).filter
      (fun rank : ℕ => table.records.pointer rank = j) ↔
      g < table.records.live ∧ table.records.pointer g = j := by
    constructor
    · intro hg
      obtain ⟨inRange, hit⟩ := Finset.mem_filter.mp hg
      exact ⟨Finset.mem_range.mp inRange, hit⟩
    · rintro ⟨live, hit⟩
      exact Finset.mem_filter.mpr ⟨Finset.mem_range.mpr live, hit⟩
  simp only [List.mem_toFinset, List.mem_filter, List.mem_range, beq_iff_eq]
  exact rhs.symm

open private map_recordsAt from BinaryJoltQed.Piop.Ports.Proofs.Run.Tables

/-- Counting by rank preserves repeated pointers, including duplicates in one family. -/
theorem recordsAt_length_eq_coverCount (loads : Table .load) (stores : Table .store)
    (layout : rows = loads.live ++ stores.live) (straddling : RowsStraddle rows) (j : ℕ) :
    (recordsAt (records B widths pub rows) j).length =
      coverCount loads.records j + coverCount stores.records j := by
  have count := congrArg List.length (map_recordsAt B widths pub rows straddling j
    (fun _ => ()) (fun _ => ()) (fun _ _ _ _ => rfl))
  simp only [List.length_map] at count
  rw [← count, layout, List.filter_append, List.length_append, live_count, live_count]

include encoded listed ramExp hot decoded in
/-- The key, value and coverage identities for the live load and store tables supply the
configured crossing entry and the same obligations on the extracted state. The value
witness reads the committed scan. No semantic increment or run is assumed. -/
theorem straddleRecordsHold_of_liveTables {R : Type*} [CommRing R] [CharP R 2]
    (bits : Fin (2 ^ logT) → Fin 256 → R)
    (embed : ∀ j c, bits j c = Protocol.Tables.ofBool (B j c))
    (tables : ∀ family : Family, Table family)
    (layout : rows = (tables .load).live ++ (tables .store).live)
    (valid : ∀ f, (tables f).Valid)
    (inside : ∀ f, ∀ g < (tables f).census.live,
      ((tables f).row g).baseWord + 1 < 2 ^ logKRam widths)
    (key : ∀ f α b u, TableKeyLinkAt logT (tables f) (fun n => (cycles n).key) α b u)
    (values : ∀ f, ∃ view w,
      ValueReads (tables f) view cycles (scanPairs B widths pub rows (tables f)) w ∧
      ValueHolds (tables f) view w)
    (selector : ℕ → Bool)
    (control : ∀ j : Fin (2 ^ logT), selector j.val =
      (laneRow cfg B widths pub j).crossesWord cfg ((Protocol.laneParts B widths j).pos.toNat % 8))
    (coverage : CoverageHolds F128 logT selector [(tables .load).records, (tables .store).records]) :
    StraddleRecordsHold cfg widths bits rows pub ∧
    ∀ j : Fin (2 ^ logT), StraddleObligations cfg (stateAt B widths pub rows cfg j.val)
      (laneRow cfg B widths pub j) (laneBase rows B widths pub j) (Protocol.laneParts B widths j)
      (records B widths pub rows) j.val := by
  have checked (row : CrossingRow) (mem : row ∈ rows) :
      straddles row.1.kind.width row.1.offset = true ∧ row.2.cycle < 2 ^ logT ∧
      ∀ r, reconstruct B widths pub rows row = some r →
        (row.1.kind.isStore = true → row.2.delta.getD 0 = deltaPair r) ∧
        ∀ j : Fin (2 ^ logT), r.cycle = j.val →
          r.Agrees cfg (stateAt B widths pub rows cfg j.val) (laneRow cfg B widths pub j)
            (laneBase rows B widths pub j) (Protocol.laneParts B widths j) := by
    obtain ⟨f, live⟩ : ∃ f, row ∈ (tables f).live := by
      rw [layout] at mem
      exact (List.mem_append.mp mem).elim (fun h => ⟨.load, h⟩) (fun h => ⟨.store, h⟩)
    obtain ⟨view, w, reads, value⟩ := values f
    exact liveRow_agrees_stateAt B widths pub rows cfg encoded listed ramExp hot cycles decoded
      (tables f) (valid f) (inside f) (key f) reads value row live
  have straddling : RowsStraddle rows := fun row mem => (checked row mem).1
  have deltas : DeltasMatch B widths pub rows :=
    fun row mem store r found => ((checked row mem).2.2 r found).1 store
  have obligations (j : Fin (2 ^ logT)) :
      StraddleObligations cfg (stateAt B widths pub rows cfg j.val) (laneRow cfg B widths pub j)
        (laneBase rows B widths pub j) (Protocol.laneParts B widths j)
        (records B widths pub rows) j.val := by
    constructor
    · rw [recordsAt_length_eq_coverCount B widths pub rows (tables .load) (tables .store)
        layout straddling, ← control j]
      simpa using coverage_parity CharTwo.add_self_eq_zero coverage j.val j.isLt
    · intro r hr
      obtain ⟨member, time⟩ := List.mem_filter.mp hr
      obtain ⟨row, mem, found⟩ := List.mem_filterMap.mp member
      exact ((checked row mem).2.2 r found).2 j (eq_of_beq time)
  refine ⟨⟨straddling, fun row mem => (checked row mem).2.1, B, embed, deltas, ?_⟩, obligations⟩
  intro j
  refine ⟨(obligations j).parity, ?_⟩
  intro r hr
  have a := (obligations j).agrees r hr
  have ram := stateAt_ram_eq_tableState B widths pub rows cfg encoded listed (by omega) hot j
  exact ⟨a.kind, a.baseWord, a.offset, a.inside, a.oldLow.trans (congrFun ram _),
    a.oldHigh.trans (congrFun ram _), a.source, a.result⟩

end Live

end BinaryJoltQed.Constraints.Run.Epoch1
