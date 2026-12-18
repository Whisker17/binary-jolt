import BinaryJoltQed.Constraints.Run.Defs.Honest
import BinaryJoltQed.Protocol.Constraints.Indices

/-!
# Configured whole runs: the committed witness and its placement

A configured proof commits one witness of $2^{s}$ sheets, each a table of $T$ rows and 256
columns. Sheet 0 holds the native trace in its first columns, and the record families fill
rectangles of the spare columns and of further sheets
(`crates/binary-jolt-arith/src/family/segments.rs::Placement`, whose `rects` list the rectangles).
The claim writer models the rectangles and the record encoding inside them. Here the geometry is
an abstract parameter, `WitnessGeometry`, with the fields the statements read.

The admitted row fixes the number of live records of each M operation separately from the
capacity of its rectangles (`crates/binary-jolt-arith/src/integer/placement.rs::with_live_counts`,
keyed by `MOpcode::ALL`). The load family omits the source word. Each M class stores the cycle
pointer and the low $w$ bits of the advice word. The verifier reads the other fields from the
native table at that cycle (`CommittedMRecord.virtualize`).

## Main definitions

* `CommittedMRecord.virtualize`: the full M record reconstructed from the family and native table.
* `WitnessGeometry`: the sheet count, the native columns, the live counts and capacities, and the
  maps between records and the committed witness.
* `WitnessGeometry.Admitted`: the live counts are admissible for the capacities.
* `WitnessGeometry.Fits`: the record lists have the live M counts and fit the straddle capacities.
* `RecordsRepresentable`: the records name cycles below `T` and RAM words below `K`.
* `WitnessGeometry.Projects`: a committed witness projects to a native table and the committed
  parts of two record lists.
* `WitnessGeometry.Lawful`: the live counts are admitted, and placing representable records and
  decoding them gives back their committed parts.

## Main statements

`Constraints/Run/Statements.lean` states the record bounds (`HonestRecordsRepresentable`),
recovery of the native fields (`HonestMRecordRecovery`), placement (`HonestWitnessProjects`)
and the BitZ checks after placement (`HonestPlacedMRecords`).
-/

namespace BinaryJoltQed.Constraints.Run

open BinaryJoltQed.Rv64i
open BinaryJoltQed.Protocol.Layout (ChunkWidths)
open BinaryJoltQed.Protocol.Tables (PublicRows logKRam logKBytecode)

/-- Reconstruct an M record at its cycle in the native table. The pointer must be in range to
read the operands and result from `Protocol.laneBase` and the position and three flags from
`Protocol.laneParts`. The flags occupy the same columns as in `IntegerFields.writeTo`.
`crates/binary-jolt-verifier/src/bitz/bridge/reads.rs::SourceId::reads`,
`crates/binary-jolt-arith/src/integer/view.rs::RecordFlag::field` -/
def CommittedMRecord.virtualize {T : ℕ} (record : CommittedMRecord)
    (table : Fin T → Fin 256 → Bool) (widths : ChunkWidths)
    (pub : PublicRows (logKRam widths) (logKBytecode widths)) (hCycle : record.cycle < T) :
    MRecord :=
  let cycle : Fin T := ⟨record.cycle, hCycle⟩
  let base := Protocol.laneBase table widths pub cycle
  let parts := Protocol.laneParts table widths cycle
  { cycle := record.cycle
    op := record.op
    rs1 := base.rs1Value
    rs2 := base.rs2Value
    rd := base.rdWriteValue
    fields :=
      { advice := record.advice.setWidth 64
        position := ⟨parts.pos.toNat, Protocol.laneParts_pos_lt table widths cycle⟩
        zeroDivisor := parts.shouldBranch
        overflow := parts.jalrLowBit
        keysDiffer := parts.keysDiffer } }

/-- The record lists are representable over `T` cycles and `K` RAM words: every record names a
cycle below `T`, and both RAM words of every straddle record are below `K`. The byte offset of a
straddle record is below 8 by `StraddleRecord.straddling`. -/
def RecordsRepresentable (T K : ℕ) (straddle : List StraddleRecord) (integer : List MRecord) : Prop :=
  (∀ record ∈ straddle, record.cycle < T ∧ record.baseWord + 1 < K) ∧
    ∀ record ∈ integer, record.cycle < T

-- CHECK: the claim writer instantiates every field from the admitted row and Rust's placement
-- (`crates/binary-jolt-arith/src/family/segments.rs::Placement::for_plan`). The record encoding
-- inside the rectangles (`place`, `decodeStraddle`, `decodeInteger`) is the BitZ and port
-- layout, which this package does not model.
/-- The geometry of a configured committed witness over `T` cycles:

* `logSheets`: the committed witness has $2^{\mathit{logSheets}}$ sheets;
* `nativeColumns`: sheet 0 holds the native trace in columns below `nativeColumns`;
* `integerLive`: the admitted number of live records of each M operation;
* `integerCapacity`, `straddleCapacity`: the number of records the rectangles of each M operation
  and each straddle family hold;
* `place`: the committed witness of a native table and two record lists;
* `decodeStraddle`, `decodeInteger`: the committed records a committed witness encodes. -/
structure WitnessGeometry (T : ℕ) where
  /-- The base-two logarithm of the sheet count. -/
  logSheets : ℕ
  /-- The native columns of sheet 0. -/
  nativeColumns : ℕ
  /-- The admitted number of live records of each M operation. -/
  integerLive : MOp → ℕ
  /-- The record capacity of each M operation. -/
  integerCapacity : MOp → ℕ
  /-- The record capacity of each straddle family. -/
  straddleCapacity : StraddleFamily → ℕ
  /-- The committed witness of a native table, straddle records and M records. -/
  place : (Fin T → Fin 256 → Bool) → List StraddleRecord → List MRecord →
    Fin (2 ^ logSheets) → Fin T → Fin 256 → Bool
  /-- The committed straddle records of a committed witness. -/
  decodeStraddle : (Fin (2 ^ logSheets) → Fin T → Fin 256 → Bool) → List StraddleRecord
  /-- The class, cycle pointer and advice of each live M record. -/
  decodeInteger : (Fin (2 ^ logSheets) → Fin T → Fin 256 → Bool) → List CommittedMRecord

namespace WitnessGeometry

variable {T : ℕ} (geo : WitnessGeometry T)

/-- The active M counts are admissible: each is at most its reserved capacity.
A reserved class may have no active records.
`crates/binary-jolt-arith/src/integer/placement.rs::RecordPlacement::with_live_counts`,
`crates/binary-jolt-arith/src/family/capacity.rs::check_capacity` -/
def Admitted : Prop :=
  ∀ op, geo.integerLive op ≤ geo.integerCapacity op

/-- The record lists fit: for every M operation the number of records is the live count, and for
every straddle family it is at most the capacity. -/
def Fits (straddle : List StraddleRecord) (integer : List MRecord) : Prop :=
  (∀ op, (integer.filter fun record => record.op = op).length = geo.integerLive op) ∧
    ∀ fam, (straddle.filter fun record => record.family = fam).length ≤ geo.straddleCapacity fam

/-- The committed witness `witness` projects to the native table `table` and the record lists
`straddle` and `integer`: its native columns of sheet 0 are `table`, and its decoded records are
the committed parts of the two lists (`StraddleRecord.committed`, `MRecord.committed`) up to
order. -/
structure Projects (witness : Fin (2 ^ geo.logSheets) → Fin T → Fin 256 → Bool)
    (table : Fin T → Fin 256 → Bool) (straddle : List StraddleRecord) (integer : List MRecord) :
    Prop where
  /-- The native columns of sheet 0 are the native table. -/
  native : ∀ j (c : Fin 256), c.val < geo.nativeColumns →
    witness ⟨0, Nat.two_pow_pos _⟩ j c = table j c
  /-- The decoded straddle records are the committed parts of `straddle`. -/
  straddle : (geo.decodeStraddle witness).Perm (straddle.map StraddleRecord.committed)
  /-- The decoded M records are the committed parts of `integer`. -/
  integer : (geo.decodeInteger witness).Perm (integer.map MRecord.committed)

/-- The geometry is lawful over `K` RAM words: the live counts are admitted, and for every native
table that is zero outside the native columns and record lists that fit (`Fits`) and are
representable (`RecordsRepresentable`), `place` gives a committed witness that projects back to them.
The claim writer owes this for every placement Rust admits. -/
def Lawful (K : ℕ) : Prop :=
  geo.Admitted ∧
    ∀ (table : Fin T → Fin 256 → Bool) (straddle : List StraddleRecord) (integer : List MRecord),
      (∀ j (c : Fin 256), geo.nativeColumns ≤ c.val → table j c = false) →
      geo.Fits straddle integer → RecordsRepresentable T K straddle integer →
        geo.Projects (geo.place table straddle integer) table straddle integer

end WitnessGeometry

end BinaryJoltQed.Constraints.Run
