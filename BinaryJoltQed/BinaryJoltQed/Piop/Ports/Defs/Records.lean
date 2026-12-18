import BinaryJoltQed.Piop.Ports.Defs.Id

/-!
# Port records

A port record describes one call of a port family. It holds the cycle, the first RAM word of each
port, and the increments of the written port. The straddle families use the record of the constraint
model, `Rv64i.StraddleRecord`. The Keccak partitions and the Xbigint classes use the records
below. `PortRecord` joins the three kinds, and `PortRecord.accesses` gives the ports of a record
in the order `rs1`, `rs2`, `rd`.

A table pads its records with inactive ones. Inactive records contribute nothing to the memory
identities, and these definitions describe only the active records. A table of a family is a list
of its active records.

## Main definitions

* `KeccakPortRecord`, `KeccakPortRecord.flavour?`, `KeccakPortRecord.dead`: a Keccak record.
* `BigintPortRecord`: the port part of an Xbigint record.
* `PortRecord`, `PortRecord.id`, `PortRecord.cycle`: a record of any port family.
* `PortAccess`, `PortRecord.accesses`: the ports of a record with their bases and increments.
* `PortRecord.committedOld`: the old words that a record commits and compares with RAM.
-/

namespace BinaryJoltQed.Piop.Ports

open BinaryJoltQed.Ext
open Rv64i (Word)

/-! ## Keccak records -/

/-- **A Keccak port record**: the checkpoint, the flags, the cycle pointer, the port bases and
the increment of the written port.
`crates/binary-jolt-verifier/src/stages/link/keccak_port/record.rs::KeccakPortRecord` -/
structure KeccakPortRecord where
  /-- The checkpoint $S_{12}$: the state after rounds 0 to 11, in 32 words. Words 0 to 24 are
  the lanes by slot. The rounds leave words 25 to 31 as they were in the input. -/
  s12 : Vector Word 32
  /-- One flag per flavour of the partition, in the order of `keccakFlavour`. An active record
  sets exactly the flag of its flavour, and an inactive one sets none. -/
  flags : Vector Bool 2
  /-- The cycle $\sigma$ of the call. -/
  cycle : ℕ
  /-- The RAM word index $A_\pi$ of the first word of each port, in the order `rs1`, `rs2`,
  `rd`. An unused port has base zero. -/
  bases : Vector ℕ 3
  /-- The increments of the written port, lane by lane: the old word XOR the new word. -/
  increment : Vector Word 25

/-- The flavour whose flag is set, if exactly that flag is set.
`crates/binary-jolt-arith/src/records.rs::KeccakRecord::flavour` -/
def KeccakPortRecord.flavour? (sponge : Bool) (record : KeccakPortRecord) :
    Option Keccak.Call :=
  if record.flags = #v[true, false] then some (keccakFlavour sponge 0)
  else if record.flags = #v[false, true] then some (keccakFlavour sponge 1)
  else none

/-- The checkpoint of the all-zero input: rounds 0 to 11 applied to the zero state. Words 25
to 31 are zero. It is not the zero vector.
`crates/binary-jolt-arith/src/records.rs::KeccakRecord::DEAD` -/
def deadCheckpoint : Vector Word 32 :=
  let lanes := Keccak.State.ofLanes (Keccak.firstHalf (Array.replicate 25 0))
  .ofFn fun word => lanes.toArray.getD word.val 0

/-- **The inactive Keccak record** that pads a table. It holds the checkpoint of the all-zero
input, and its flags, cycle, bases and increments are zero.
`crates/binary-jolt-verifier/src/stages/link/keccak_port/record.rs::KeccakPortRecord::dead` -/
def KeccakPortRecord.dead : KeccakPortRecord where
  s12 := deadCheckpoint
  flags := #v[false, false]
  cycle := 0
  bases := #v[0, 0, 0]
  increment := Vector.replicate 25 0

/-! ## Xbigint records -/

/-- **The port part of an Xbigint record** of class `flavour`: the cycle pointer, the port bases
and the increment $\Delta_C$ of the result port. The arithmetic advice of the record is not part
of it. Every record of a class's active prefix is active.
`crates/binary-jolt-prover/src/prover/bigint/ports.rs::BigintRecords::port_records`,
`crates/binary-jolt-verifier/src/statement/bigint/ports.rs::PortSegments::bigint` -/
structure BigintPortRecord (flavour : Fin 10) where
  /-- The cycle $\sigma$ of the call. -/
  cycle : ℕ
  /-- The RAM word index $A_\pi$ of the first word of each port of the class, in the order `rs1`,
  `rs2`, `rd`. `MULMOD` has three bases and `INVMOD` has two. -/
  bases : Vector ℕ (bigintCall flavour).ports.length
  /-- The increment $\Delta_C$ of the four result words: the old word XOR the result word. -/
  increment : Vector Word 4

/-! ## Records of any family -/

/-- **A record of a port family.** -/
inductive PortRecord
  /-- A record of a straddle family. Its kind decides the family. -/
  | straddle (record : Rv64i.StraddleRecord)
  /-- A record of a Keccak partition. -/
  | keccak (sponge : Bool) (record : KeccakPortRecord)
  /-- A record of an Xbigint class. -/
  | bigint (flavour : Fin 10) (record : BigintPortRecord flavour)

namespace PortRecord

/-- The family of a record. A straddle record is a store record when its kind is a store.
`crates/binary-jolt-verifier/src/stages/memory/read/ports.rs::RamPortPlan::family` -/
def id : PortRecord → PortId
  | .straddle record => if record.kind.isStore then .straddleStore else .straddleLoad
  | .keccak sponge _ => .keccak sponge
  | .bigint flavour _ => .bigint flavour

/-- The cycle $\sigma$ that the cycle pointer of a record names.
`crates/binary-jolt-prover/src/stages/link/ports.rs::PortRecord` -/
def cycle : PortRecord → ℕ
  | .straddle record => record.cycle
  | .keccak _ record => record.cycle
  | .bigint _ record => record.cycle

end PortRecord

/-- **One port of a record**: its first RAM word, its words, its direction and its increments.
Lane `ℓ` of the port is RAM word `base + ℓ`.
`crates/binary-jolt-prover/src/stages/link/ports.rs::PortRecord` -/
structure PortAccess where
  /-- The RAM word index $A_\pi$ of the first word, counted from the start of the RAM window. -/
  base : ℕ
  /-- The number $n_{f,\pi}$ of words that the record's flavour uses. -/
  words : ℕ
  /-- Whether the record reads the words, writes them, or does both. -/
  direction : Direction
  /-- The increment $\Delta_\pi(\ell)$ of lane `ℓ`. It is zero for a port that is not written and
  for lanes from `words` on. -/
  increment : ℕ → Word

/-- The increment of lane `ℓ` of a written port of `words` words, read from the record's
increment words. Lanes from `words` on have increment zero.
`crates/binary-jolt-verifier/src/stages/reduce/ports/direction.rs::WordForm` -/
def laneIncrement {n : ℕ} (direction : Direction) (words : ℕ) (increment : Vector Word n)
    (lane : ℕ) : Word :=
  if direction.writes = true ∧ lane < words then increment.toArray.getD lane 0 else 0

/-- The accesses of an Xkeccak or Xbigint call with bases `bases`, in port order. Only the written
port reads the increment words. A port past the end of `bases` gets base zero, which never happens
for the records here.
`crates/binary-jolt-isa/src/ports.rs::PortCall::ports` -/
def callAccesses {m n : ℕ} (ports : List Port) (bases : Vector ℕ m) (increment : Vector Word n) :
    List PortAccess :=
  ports.zipIdx.map fun (port, index) =>
    { base := bases.toArray.getD index 0
      words := port.words
      direction := port.direction
      increment := laneIncrement port.direction port.words increment }

/-- **The ports of a record** in the order `rs1`, `rs2`, `rd`, with the word counts of the
record's flavour. A straddle record has one port of two words, and only a store has nonzero
increments. An inactive Keccak record has no ports.
`crates/binary-jolt-verifier/src/stages/reduce/ports/direction.rs::WordForm` -/
def PortRecord.accesses : PortRecord → List PortAccess
  | .straddle record =>
    [{ base := record.baseWord
       words := 2
       direction := if record.kind.isStore then .readWrite else .read
       increment := fun lane => if h : lane < 2 then record.increment ⟨lane, h⟩ else 0 }]
  | .keccak sponge record =>
    match record.flavour? sponge with
    | some call => callAccesses call.ports record.bases record.increment
    | none => []
  | .bigint flavour record =>
    callAccesses (bigintCall flavour).ports record.bases record.increment

/-- **The old words that a record commits**, as pairs of a RAM word index and a word. A straddle
record commits $M_0$ and $M_1$, which the RAM read check compares with RAM. Keccak and Xbigint
records commit no old word: their reads route to RAM without a comparison.
`crates/binary-jolt-verifier/src/stages/reduce/ports/direction.rs::OldWord` -/
def PortRecord.committedOld : PortRecord → List (ℕ × Word)
  | .straddle record => [(record.baseWord, record.oldLow), (record.baseWord + 1, record.oldHigh)]
  | .keccak _ _ => []
  | .bigint _ _ => []

end BinaryJoltQed.Piop.Ports
