import BinaryJoltQed.Constraints.Run.Defs.Geometry
import BinaryJoltQed.Piop.Straddle.Projection

/-!
# Configured whole runs: the epoch-1 committed witness

Epoch 1 changes what a crossing table commits. Each rank stores only the cycle pointer, the base
pointer and, for a store, the 128-bit increment $\Delta$. The class of a rank is public and comes
from the tile that covers it, so the table of a family has one census of live counts per class,
a physical rank count $R$ (the family reservation) and a record dimension $m$. The old words and
the store source are no longer committed, so decoding cannot return semantic records. It returns
the projection `Piop.Straddle.Projected` of every rank.

Placing an honest witness and decoding it gives back the projection of each record at the rank
that the public tiles assign to it. The stored inactive ranks $[L, R)$ and the implicit suffix
$[R, 2^m)$ decode to the blank row, and the second fact holds for every witness. The M records
keep the epoch-5 encoding. The epoch-5 geometry in `Constraints/Run/Defs/Geometry.lean` stays in
place until its consumers switch.

## Main definitions

* `Epoch1.WitnessGeometry`: the sheet count, the native columns, the M counts and capacities, the
  crossing censuses and dimensions, and the maps between records and the committed witness.
* `WitnessGeometry.straddleTable`: the decoded table of one crossing family.
* `WitnessGeometry.Admitted`, `WitnessGeometry.Fits`: the dimensions and the honest record counts.
* `WitnessGeometry.Projects`: a committed witness projects to a native table and two record lists.
* `WitnessGeometry.Suffix`, `WitnessGeometry.Lawful`: the suffix rule and the placement law.
-/

namespace BinaryJoltQed.Constraints.Run.Epoch1

open BinaryJoltQed.Rv64i
open BinaryJoltQed.Records.PublicTiles
open BinaryJoltQed.Piop.Straddle (Projected Table CountsMatch familyRecords honestRow)

/-- The geometry of an epoch-1 committed witness over `T` cycles:

* `logSheets`, `nativeColumns`: the sheet exponent and the native columns of sheet 0;
* `integerLive`, `integerCapacity`: the live count and capacity of each M operation;
* `census`, `straddleRanks`, `straddleLogRecords`: the class census, the physical ranks $R$ and
  the record dimension $m$ of each crossing family;
* `place`: the committed witness of a native table, crossing records and M records;
* `decodeStraddle`: the decoded row of each rank of each crossing family;
* `decodeInteger`: the committed M records.

`crates/binary-jolt-arith/src/family/segments.rs::Placement`,
`crates/binary-jolt-verifier/src/statement/straddle.rs::FamilyDescriptor::straddle_geometries` -/
structure WitnessGeometry (T : ℕ) where
  /-- The base-two logarithm of the sheet count. -/
  logSheets : ℕ
  /-- The native columns of sheet 0. -/
  nativeColumns : ℕ
  /-- The admitted number of live records of each M operation. -/
  integerLive : MOp → ℕ
  /-- The record capacity of each M operation. -/
  integerCapacity : MOp → ℕ
  /-- The live count of each class of each crossing family. -/
  census : (family : Piop.Straddle.Family) → Census (Fin family.flagCount)
  /-- The physical ranks $R$ of each crossing family. -/
  straddleRanks : Piop.Straddle.Family → ℕ
  /-- The record dimension $m$ of each crossing family. -/
  straddleLogRecords : Piop.Straddle.Family → ℕ
  /-- The committed witness of a native table, crossing records and M records. -/
  place : (Fin T → Fin 256 → Bool) → List StraddleRecord → List MRecord →
    Fin (2 ^ logSheets) → Fin T → Fin 256 → Bool
  /-- The decoded row at each rank of each crossing family. -/
  decodeStraddle : (Fin (2 ^ logSheets) → Fin T → Fin 256 → Bool) →
    Piop.Straddle.Family → ℕ → Projected
  /-- The class, cycle pointer and advice of each live M record. -/
  decodeInteger : (Fin (2 ^ logSheets) → Fin T → Fin 256 → Bool) → List CommittedMRecord

namespace WitnessGeometry

variable {T : ℕ} (geo : WitnessGeometry T)

/-- The decoded table of a crossing family in a committed witness. -/
def straddleTable (witness : Fin (2 ^ geo.logSheets) → Fin T → Fin 256 → Bool)
    (family : Piop.Straddle.Family) : Table family :=
  ⟨geo.census family, geo.straddleRanks family, geo.straddleLogRecords family,
    geo.decodeStraddle witness family⟩

/-- The dimensions are admissible: each M live count is at most its capacity, and each crossing
table holds its live ranks inside $2^m$ ranks, $L \le R \le 2^m$.
`crates/binary-jolt-arith/src/family/capacity.rs::check_capacity`,
`crates/binary-jolt-arith/src/family/capacity/table.rs::RecordTable::log_records` -/
def Admitted : Prop :=
  (∀ op, geo.integerLive op ≤ geo.integerCapacity op) ∧
    ∀ family, (geo.census family).live ≤ geo.straddleRanks family ∧
      geo.straddleRanks family ≤ 2 ^ geo.straddleLogRecords family

/-- The record lists fit exactly: each M operation has its live count of records, and the crossing
records of each class number exactly that class's live count. -/
def Fits (straddle : List StraddleRecord) (integer : List MRecord) : Prop :=
  (∀ op, (integer.filter fun record => record.op = op).length = geo.integerLive op) ∧
    ∀ family, CountsMatch family (geo.census family) (familyRecords family straddle)

/-- The committed witness `witness` projects to the native table `table` and the record lists
`straddle` and `integer`. Its native columns of sheet 0 are `table`. Every live rank of a crossing
family decodes to the projection of the record that the public tiles place there, and every rank
from the live count on decodes to the blank row. Its decoded M records are the committed parts of
`integer` up to order. -/
structure Projects (witness : Fin (2 ^ geo.logSheets) → Fin T → Fin 256 → Bool)
    (table : Fin T → Fin 256 → Bool) (straddle : List StraddleRecord) (integer : List MRecord) :
    Prop where
  /-- The native columns of sheet 0 are the native table. -/
  native : ∀ j (c : Fin 256), c.val < geo.nativeColumns →
    witness ⟨0, Nat.two_pow_pos _⟩ j c = table j c
  /-- Each live rank decodes to the projection of its record. -/
  live : ∀ family g, g < (geo.census family).live →
    geo.decodeStraddle witness family g =
      honestRow family (geo.census family) (familyRecords family straddle) g
  /-- Each rank from the live count on decodes to the blank row. -/
  inactive : ∀ family g, (geo.census family).live ≤ g →
    geo.decodeStraddle witness family g = Projected.blank family
  /-- The decoded M records are the committed parts of `integer`. -/
  integer : (geo.decodeInteger witness).Perm (integer.map MRecord.committed)

/-- Every rank of the implicit suffix $[R, 2^m)$ decodes to the blank row in every committed
witness: the suffix has no cells.
`crates/binary-jolt-arith/src/family/capacity/table.rs::RecordTable::virtual_suffix` -/
def Suffix : Prop :=
  ∀ witness family g, geo.straddleRanks family ≤ g →
    geo.decodeStraddle witness family g = Projected.blank family

/-- The geometry is lawful over `K` RAM words: its dimensions are admitted, its suffix decodes to
blank rows, and placing records that fit and are representable gives a committed witness that
projects back to them. -/
def Lawful (K : ℕ) : Prop :=
  geo.Admitted ∧ geo.Suffix ∧
    ∀ (table : Fin T → Fin 256 → Bool) (straddle : List StraddleRecord) (integer : List MRecord),
      (∀ j (c : Fin 256), geo.nativeColumns ≤ c.val → table j c = false) →
      geo.Fits straddle integer → RecordsRepresentable T K straddle integer →
        geo.Projects (geo.place table straddle integer) table straddle integer

end WitnessGeometry

end BinaryJoltQed.Constraints.Run.Epoch1
