import BinaryJoltQed.Piop.Straddle.Proofs.Equations
import BinaryJoltQed.Piop.Straddle.Proofs.KeyLink.Agreement
import BinaryJoltQed.Piop.Straddle.Proofs.KeyLink.Coverage
import BinaryJoltQed.Piop.Straddle.Proofs.KeyLink.Push
import BinaryJoltQed.Piop.Straddle.Proofs.KeyLink.Soundness
import BinaryJoltQed.Piop.Straddle.Proofs.KeyLink.Terms
import BinaryJoltQed.Piop.Straddle.Proofs.KeyLink.Tiles

/-!
# Full agreement of a crossing table with the trace

The pair link fixes each live record's cycle, class and base word. The value check, once its
identity holds on every Boolean rank and output bit, fixes the record's value: a load's output
word is the load result of its old pair, and a store's committed increment is the store increment
of its old pair and source. Together they make every live record agree with its cycle in kind
code, address and value word (`LinkAgrees`), which `straddleLink_gives_agreement` turns into
agreement with the decoded row.

The value identity is a hypothesis here. The value check's soundness
(`card_value_check_bad_le`) and the authentication of its trace and RAM sources provide it.

## Main results

* `Table.pairAt_isSome`, `Table.recordAt_isSome`, `Table.recordAt_spec`: the records of the live
  ranks.
* `load_value_agrees`, `store_increment_agrees`, `inactive_delta_zero`: the value identity per
  rank.
* `full_agreement`: **full agreement** of every live record with its cycle.
-/

namespace BinaryJoltQed.Piop.Straddle

open scoped BigOperators
open BinaryJoltQed.Bytecode BinaryJoltQed.Rv64i
open BinaryJoltQed.Records.PublicTiles
open BinaryJoltQed.Piop.Reduce.Ports (StraddlePair)
open BinaryJoltQed.Verifier.Transcript (F128)

variable {family : Family}

/-- Every live rank has a public class. -/
theorem Table.pairAt_isSome (table : Table family) {g : ℕ} (live : g < table.census.live) :
    (table.pairAt g).isSome := by
  rw [Table.pairAt, Option.isSome_map, Census.unrank_isSome_iff]
  exact live

/-- Every live rank has a record. -/
theorem Table.recordAt_isSome (table : Table family) (old : ℕ → BitVec 128)
    (source : ℕ → BitVec 64) {g : ℕ} (live : g < table.census.live) :
    (table.recordAt old source g).isSome := by
  rw [Table.recordAt, Option.isSome_map, Census.unrank_isSome_iff]
  exact live

/-- The record of a rank carries the rank's class, cycle and base word, and the supplied old pair
and source. -/
theorem Table.recordAt_spec (table : Table family) {old : ℕ → BitVec 128}
    {source : ℕ → BitVec 64} {g : ℕ} {record : StraddleRecord}
    (hrecord : table.recordAt old source g = some record) :
    table.pairAt g = some ⟨record.kind, record.offset⟩ ∧ record.cycle = (table.row g).cycle ∧
      record.baseWord = (table.row g).baseWord ∧ record.oldPair = old g ∧
      record.source = source g := by
  unfold Table.recordAt at hrecord
  obtain ⟨p, hu, rfl⟩ := Option.map_eq_some_iff.mp hrecord
  rw [Table.pairAt, hu]
  exact ⟨rfl, rfl, rfl, BitVec.extractLsb'_append_extractLsb' (w := 64) (len := 64), rfl⟩

/-- **The load values.** Under the value identity, every live load record's cycle holds the load
result of the record. -/
theorem load_value_agrees (table : Table .load) (valid : table.Valid) {view : ℕ}
    {cycles : ℕ → LinkCycle} {old : ℕ → BitVec 128} {w : ValueWitness F128}
    (reads : ValueReads table view cycles old w) (value : ValueHolds table view w) :
    ∀ g < table.census.live, ∀ record,
      table.recordAt old (recordSource table cycles) g = some record →
        cycleValueWord .load (cycles record.cycle) = record.loadResult := by
  intro g live record hrecord
  obtain ⟨pair, cycle, _, words, _⟩ := table.recordAt_spec hrecord
  unfold Table.pairAt at pair
  obtain ⟨⟨h, j⟩, hu, hp⟩ := Option.map_eq_some_iff.mp pair
  change Family.load.pair h = ⟨record.kind, record.offset⟩ at hp
  rw [cycle, ← resultWord_eq_loadResult, words, ← hp]
  exact (residual_load_iff (table.valueShape view) w hu
    (cycleValueWord .load (cycles (table.row g).cycle)) (old g)
    (by rw [reads.pointer]; exact reads.sources g live) (reads.oldWords g live)).mp
      (value g (live.trans_le (valid.1.trans valid.2)))

/-- **The store increments.** Under the value identity, every live store record's committed
increment is the record's increment, lane by lane. -/
theorem store_increment_agrees (table : Table .store) (valid : table.Valid) {view : ℕ}
    {cycles : ℕ → LinkCycle} {old : ℕ → BitVec 128} {w : ValueWitness F128}
    (reads : ValueReads table view cycles old w) (value : ValueHolds table view w) :
    ∀ g < table.census.live, ∀ record,
      table.recordAt old (recordSource table cycles) g = some record →
        ∀ lane : Fin 2, ∀ z < 64,
          table.deltaColumn F128 g (64 * lane.val + z) = boolF ((record.increment lane).getLsbD z) := by
  intro g live record hrecord lane z hz
  obtain ⟨pair, _, _, words, source⟩ := table.recordAt_spec hrecord
  unfold Table.pairAt at pair
  obtain ⟨⟨h, j⟩, hu, hp⟩ := Option.map_eq_some_iff.mp pair
  change Family.store.pair h = ⟨record.kind, record.offset⟩ at hp
  have stores : ∀ p ∈ Family.store.pairs, p.kind.isStore = true := by decide
  have store := stores (Family.store.pair h) (List.get_mem _ _)
  rw [hp] at store
  have stored := live.trans_le valid.1
  have bit : 64 * lane.val + z < 128 := by omega
  rw [← reads.committed rfl g stored _ bit, ← deltaWord_eq_increment record store,
    words, source, ← hp]
  exact (residual_store_iff (table.valueShape view) valid w hu
    (recordSource table cycles g) (old g)
    (by rw [reads.pointer]; exact reads.sources g live) (reads.oldWords g live)).mp
      (value g (stored.trans_le valid.2)) lane.val lane.isLt z hz

/-- **The stored inactive ranks.** Under the value identity, the committed increment of a store
rank between the live prefix and the physical ranks is zero. -/
theorem inactive_delta_zero (table : Table .store) (valid : table.Valid) {view : ℕ}
    {cycles : ℕ → LinkCycle} {old : ℕ → BitVec 128} {w : ValueWitness F128}
    (reads : ValueReads table view cycles old w) (value : ValueHolds table view w) :
    ∀ g, table.census.live ≤ g → g < table.ranks → ∀ i < 128, table.deltaColumn F128 g i = 0 := by
  intro g inactive stored i hi
  have hu : table.census.unrank g = none := by
    rw [← Option.not_isSome_iff_eq_none, Census.unrank_isSome_iff]
    exact not_lt.mpr inactive
  rw [← reads.committed rfl g stored i hi]
  exact (residual_store_inactive_iff (table.valueShape view) w hu stored).mp
    (value g (stored.trans_le valid.2)) i hi

/-- **Full agreement.** If a valid table's key link holds at every draw and its value identity
holds on every Boolean rank and output bit, then every live rank has a record whose cycle lies
inside the trace and agrees with it in kind code, address and value word. A store record's
committed increment is moreover its increment. -/
theorem full_agreement (logT : ℕ) (table : Table family) (valid : table.Valid) {view : ℕ}
    {cycles : ℕ → LinkCycle} {old : ℕ → BitVec 128} {w : ValueWitness F128}
    (key : ∀ α b u, TableKeyLinkAt logT table (fun j => (cycles j).key) α b u)
    (reads : ValueReads table view cycles old w) (value : ValueHolds table view w) :
    ∀ g < table.census.live, ∃ record,
      table.recordAt old (recordSource table cycles) g = some record ∧ record.cycle < 2 ^ logT ∧
        LinkAgrees family (cycles record.cycle) record ∧
        (family = .store → ∀ lane : Fin 2, ∀ z < 64,
          table.deltaColumn F128 g (64 * lane.val + z) = boolF ((record.increment lane).getLsbD z)) := by
  intro g live
  obtain ⟨record, hrecord⟩ := Option.isSome_iff_exists.mp
    (table.recordAt_isSome old (recordSource table cycles) live)
  obtain ⟨pair, cycle, base, _, source⟩ := table.recordAt_spec hrecord
  obtain ⟨inside, agrees⟩ := tableKey_agrees logT table valid _ key g live
  have ha := agrees _ pair
  refine ⟨record, hrecord, cycle.symm ▸ inside, ⟨?_, ?_, ?_⟩, ?_⟩
  · rw [cycle]
    exact ha.code
  · rw [cycle, base]
    exact ha.address
  · cases family with
    | load => exact load_value_agrees table valid reads value g live record hrecord
    | store =>
      rw [cycle]
      exact source.symm
  · rintro rfl
    exact store_increment_agrees table valid reads value g live record hrecord

end BinaryJoltQed.Piop.Straddle
