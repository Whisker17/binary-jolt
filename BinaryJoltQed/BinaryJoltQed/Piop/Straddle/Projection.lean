import BinaryJoltQed.Constraints.Run.Defs.Honest.Epoch1
import BinaryJoltQed.Piop.Straddle.ValueCheck
import BinaryJoltQed.Records.PublicTiles.Rank

/-!
# The committed projection of crossing records

Epoch 1 commits three things per crossing record: the cycle pointer $\sigma(g)$, the RAM base
word $A(g)$ and, for a store, the 128 bits of its increment $\Delta$, lane zero first. The class
$h = (k, o)$ of rank $g$ is public: it is the class of the tile that covers $g$. The old words,
the store source and the 26 or 11 class flags are no longer committed.

A family table stores $R$ physical ranks, where $R$ is the family reservation $B$, the sum of
the class capacities. The live ranks $[0, L)$ carry records, the stored ranks $[L, R)$ are inactive,
and the suffix $[R, 2^m)$ has no cells. Decoding a committed table gives one `Projected` row per
rank. The honest prover writes the records of class $h$, in run order, at the ranks
`Census.rank h 0, Census.rank h 1, ...`, and leaves every other cell zero.

## Main definitions

* `Projected`, `Projected.blank`: one decoded row, and the row of all-zero cells.
* `project`: the committed projection of a semantic crossing record.
* `Projected.lift`: a semantic record from a projected row, a public class and the words the
  commitment omits.
* `Table`, `Table.Valid`, `Table.live`: one family's decoded table and its live rows with their
  public classes.
* `Family.all`, `familyRecords`: the families and the records of one family.
* `classRecords`, `CountsMatch`, `arrange`, `honestRow`: the honest assignment of records to
  ranks.
* `Table.deltaColumn`, `Table.valueShape`: the committed view and the public table that the
  value check reads.

## Main results

`Piop/Straddle/Proofs/Projection.lean` states that the honest arrangement fills exactly the live
ranks, that each rank's record has the class of its tile, and that the live rows are the projected
records up to order.
-/

namespace BinaryJoltQed.Piop.Straddle

open BinaryJoltQed.Rv64i BinaryJoltQed.Bytecode
open BinaryJoltQed.Records.PublicTiles
open BinaryJoltQed.Piop.Reduce.Ports (StraddlePair)

/-- One decoded row of a crossing table: the cycle pointer, the base word and, for a store, the
increment of both lanes as one 128-bit value whose bit $64\ell + z$ is bit $z$ of lane $\ell$.
`crates/binary-jolt-prover/src/stages/link/ports/straddle.rs::straddle_record`,
`crates/binary-jolt-arith/src/straddle/geometry.rs::Segment` -/
structure Projected where
  /-- The cycle $\sigma(g)$ that the cycle pointer names. -/
  cycle : ℕ
  /-- The index $A$ of the first RAM word, from the base pointer. -/
  baseWord : ℕ
  /-- The committed increment $\Delta$ of a store, absent for a load. -/
  delta : Option (BitVec 128)
  deriving DecidableEq, Repr

/-- The row that all-zero cells decode to: both pointers zero and, for a store, a zero increment.
Every rank of the implicit suffix and every honest inactive rank decodes to it. -/
def Projected.blank (family : Family) : Projected :=
  ⟨0, 0, if family = .store then some 0 else none⟩

/-- The increment of both lanes of a crossing record, lane zero in the low half.
`crates/binary-jolt-verifier/src/stages/reduce/ports/straddle/words.rs::delta_words` -/
def deltaPair (record : StraddleRecord) : BitVec 128 :=
  record.increment 1 ++ record.increment 0

/-- **The committed projection** of a crossing record in a family table: its cycle and base word,
and for the store family its increment. The class, the old words and the source stay out.
`crates/binary-jolt-prover/src/stages/link/ports/straddle.rs::straddle_record` -/
def project (family : Family) (record : StraddleRecord) : Projected :=
  ⟨record.cycle, record.baseWord,
    if family = .store then some (deltaPair record) else none⟩

/-- The semantic record of a projected row of class `pair`, given the two old words and the store
source that the commitment omits. The caller supplies them from the RAM history before the
cycle and from the trace, and proves nothing about them here.
`crates/binary-jolt-verifier/src/stages/router/cycles/straddle.rs::StraddleValues::members` -/
def Projected.lift (row : Projected) (pair : StraddlePair)
    (straddling : straddles pair.kind.width pair.offset = true) (oldLow oldHigh source : Word) :
    StraddleRecord where
  cycle := row.cycle
  kind := pair.kind
  offset := pair.offset
  straddling := straddling
  baseWord := row.baseWord
  oldLow := oldLow
  oldHigh := oldHigh
  source := source

/-- One family's decoded crossing table: the public class census, the physical rank count $R$,
the record dimension $m$ and the decoded row of every rank.
`crates/binary-jolt-arith/src/family/capacity/table.rs::RecordTable`,
`crates/binary-jolt-verifier/src/statement/straddle.rs::FamilyDescriptor::straddle_geometries` -/
structure Table (family : Family) where
  /-- The live count of each class. -/
  census : Census (Fin family.flagCount)
  /-- The physical ranks $R$, here the family reservation $B$. -/
  ranks : ℕ
  /-- The record dimension $m = \lceil \log_2 R \rceil$. -/
  logRecords : ℕ
  /-- The decoded row of each rank. -/
  row : ℕ → Projected

/-- The table's dimensions are consistent: $L \le R \le 2^m$.
`crates/binary-jolt-arith/src/family/capacity/table.rs::RecordTable::log_records` -/
def Table.Valid {family : Family} (table : Table family) : Prop :=
  table.census.live ≤ table.ranks ∧ table.ranks ≤ 2 ^ table.logRecords

/-- The live rows in rank order, each with the public class of its tile. -/
def Table.live {family : Family} (table : Table family) : List (StraddlePair × Projected) :=
  (List.range table.census.live).filterMap fun g =>
    (table.census.unrank g).map fun (h, _) => (family.pair h, table.row g)

/-- The two crossing families, loads first.
`crates/binary-jolt-arith/src/straddle.rs::Family::ALL` -/
def Family.all : List Family := [.load, .store]

/-- The records whose class belongs to the family, in list order. -/
def familyRecords (family : Family) (records : List StraddleRecord) : List StraddleRecord :=
  records.filter fun record => record.pair ∈ family.pairs

/-- The records of class `h`, in list order.
`crates/binary-jolt-prover/src/stages/link/ports/straddle.rs::straddle_records` -/
def classRecords (family : Family) (h : Fin family.flagCount) (records : List StraddleRecord) :
    List StraddleRecord :=
  records.filter fun record => record.pair = family.pair h

/-- The records fit the census exactly: every record has a class of the family, and each class
has exactly its live count of records.
`crates/binary-jolt-prover/src/stages/link/ports/straddle.rs::Placement::place` -/
def CountsMatch (family : Family) (census : Census (Fin family.flagCount))
    (records : List StraddleRecord) : Prop :=
  (∀ record ∈ records, record.pair ∈ family.pairs) ∧
    ∀ h, (classRecords family h records).length = census.count h

/-- **The honest arrangement**: rank $g$ of class $h$ and local index $i$ holds record $i$
of class $h$. Ranks from the live count on hold no record.
`crates/binary-jolt-prover/src/stages/link/ports/straddle.rs::Placement::place` -/
def arrange (family : Family) (census : Census (Fin family.flagCount))
    (records : List StraddleRecord) (g : ℕ) : Option StraddleRecord :=
  (census.unrank g).bind fun (h, i) => (classRecords family h records)[i]?

/-- The honest row at rank $g$: the projection of the arranged record, else the blank row.
`crates/binary-jolt-prover/src/stages/link/ports/straddle.rs::write_straddle_records` -/
def honestRow (family : Family) (census : Census (Fin family.flagCount))
    (records : List StraddleRecord) (g : ℕ) : Projected :=
  (arrange family census records g).elim (Projected.blank family) (project family)

/-- The committed increment as a field-valued view, by rank and bit $64\ell + z$. It is zero for
a load, whatever its rows hold, because a load table commits no increment. It is also zero on a
store rank whose row has no increment.
`crates/binary-jolt-verifier/src/bitz/bridge/straddle.rs::delta_claim` -/
def Table.deltaColumn {family : Family} (F : Type) [CommRing F] (table : Table family) :
    ℕ → ℕ → F :=
  fun g i =>
    boolF (decide (family = .store) && ((table.row g).delta.map (·.getLsbD i)).getD false)

/-- The public table that the value check reads, with the committed increment at view `view`.
`crates/binary-jolt-verifier/src/stages/reduce/ports/batch/geometry.rs::PortGeometry` -/
def Table.valueShape {family : Family} (table : Table family) (view : ℕ) : ValueShape family where
  census := table.census
  logRecords := table.logRecords
  ranks := table.ranks
  deltaView := view

/-! ### Test cases -/

/-- A store census with two `SW` records at offset 5 and one `SD` record at offset 1. -/
private def storeCensus : Census (Fin Family.store.flagCount) where
  order := List.finRange _
  distinct := List.nodup_finRange _
  complete := List.mem_finRange
  count h := if (Family.store.pair h) = ⟨.SW, 5⟩ then 2
    else if (Family.store.pair h) = ⟨.SD, 1⟩ then 1 else 0

-- The two `SW` records take the size-2 tile at ranks 0 and 1, and `SD` takes rank 2.
#guard storeCensus.live == 3
#guard ((List.range 4).map fun g => (storeCensus.unrank g).map fun (h, i) =>
    (Family.store.pair h, i)) ==
  [some (⟨.SW, 5⟩, 0), some (⟨.SW, 5⟩, 1), some (⟨.SD, 1⟩, 0), none]

/-- A load table of one rank whose row carries an increment, which a load never commits. -/
private def loadWithDelta : Table .load :=
  ⟨⟨List.finRange _, List.nodup_finRange _, List.mem_finRange, fun _ => 0⟩, 1, 0,
    fun _ => ⟨0, 0, some 1⟩⟩

-- The load's increment view is zero even where its row holds a one; a store row is read.
#guard loadWithDelta.deltaColumn ℤ 0 0 == 0
#guard (Table.deltaColumn ℤ (⟨storeCensus, 3, 2, fun _ => ⟨0, 0, some 1⟩⟩ : Table .store) 0 0) == 1

end BinaryJoltQed.Piop.Straddle
