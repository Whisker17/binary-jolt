import BinaryJoltQed.Piop.Reduce.Ports.Defs.Members
import BinaryJoltQed.Piop.Straddle.KeyLink
import BinaryJoltQed.Piop.Ports.Write
import BinaryJoltQed.Spec.Defs.Machine.Epoch1

/-!
# The committed rows of the epoch-1 crossing tables

An epoch-1 crossing family commits, for each of its $R$ physical ranks, the cycle pointer
$\sigma(g)$, the base pointer $A(g)$ and, for a store, the 128 bits of the increment $\Delta(g)$,
lane zero in the low half. The class of a rank is public: it is the class of the census tile
that covers the rank. The live selector $s(g) = [g < L]$ is public too. A table has $2^m$ rows
for $m = \lceil \log_2 R \rceil$. The ranks from $R$ on have no cells and read as zeros.

The members of `reduce.ports` read a row through public affine reads of its pointer bits, and
through the word lifts of its increment lanes. This file defines the rows, those reads, and when
a table decodes to the projected rows of `Straddle.Table`.

## Main definitions

* `Geometry`, `Geometry.ofPlaced`: the sizes and the public census of each family.
* `Row`, `Tables`, `selector`: the committed rows and the public live selector.
* `Row.cycleAt`, `Row.baseAt`, `Row.headAt`, `Row.carryAt`, `Row.deltaAt`: the reads of a row.
* `RowDecodes`, `RanksDecode`, `toTable`, `liveRecords`: decoding into projected rows and records.
* `Row.Unused`, `PastCapacityUnused`: the rows off the live prefix and past the capacity.
* `RowCell`, `Row.cell`, `Row.unit`: the committed cells of a row.
* `Row.ofProjected`, `honestTable`: the honest rows of projected records.

## Main results

The statements are in `BinaryJoltQed.Piop.Reduce.Ports.Proofs.Epoch1`.
-/

noncomputable section

namespace BinaryJoltQed.Piop.Reduce.Ports.Epoch1

open BinaryJoltQed.Verifier.Transcript (F128)
open BinaryJoltQed.Records.PublicTiles (Census cubeWeight)
open BinaryJoltQed.Piop.Straddle (Projected)
open BinaryJoltQed.Piop.Ports.Epoch1 (CommittedRecord ofCrossing)

/-- **The public sizes of the epoch-1 crossing tables**: the trace and RAM exponents, the
physical ranks $R$ of each family as its record capacity, the occupied families, and the census
that fixes the class and the live count of each family.
`crates/binary-jolt-verifier/src/stages/reduce/ports/batch/geometry.rs::PortFamilies` -/
structure Geometry where
  /-- The exponents, the physical ranks $R$ and the occupied families. -/
  ports : PortGeometry
  /-- The public census of each family. -/
  census : (family : StraddleFamily) → Census (Fin family.flagCount)

namespace Geometry

variable (geometry : Geometry) (family : StraddleFamily)

/-- The number $m$ of record coordinates of a family. -/
abbrev recordBits : ℕ := geometry.ports.recordBits family

/-- The pointer shape of a family. -/
abbrev shape : StraddleShape geometry.ports.logCycles := geometry.ports.shape family

/-- The number $d$ of cycle digits of a family. -/
abbrev cycleChunks : ℕ := (geometry.shape family).cycleChunks

/-- The number $e$ of RAM digits of a family. -/
abbrev baseChunks : ℕ := (geometry.shape family).baseChunks

/-- The live count $L$ of a family. -/
abbrev live : ℕ := (geometry.census family).live

/-- The live ranks fit in the physical ranks: $L \le R$. Admission checks this, and
$R \le 2^m$ holds by the choice of $m$.
`crates/binary-jolt-arith/src/family/capacity/table.rs::RecordTable::log_records` -/
def Fits : Prop := geometry.live family ≤ geometry.ports.recordCapacity family

/-- **The geometry of a placed header.** A family is occupied when it reserves ranks.
`crates/binary-jolt-verifier/src/statement/straddle.rs::FamilyDescriptor::straddle_table` -/
def ofPlaced (frame : Spec.Epoch1.PlacedHeader) : Geometry where
  ports :=
    { logCycles := frame.logT
      logRamWords := frame.logKRam
      recordCapacity := frame.ranks
      occupied := fun family => frame.ranks family != 0 }
  census := frame.census

end Geometry

variable {geometry : Geometry} {family : StraddleFamily}

/-- **A committed row** of a family: the indicator bits of its cycle and base pointers and its
increment $\Delta$. A load table commits no increment, so no member of a load reads `delta`.
`crates/binary-jolt-prover/src/stages/link/ports/straddle.rs::write_straddle_records` -/
structure Row (geometry : Geometry) (family : StraddleFamily) where
  /-- The indicators of the cycle pointer $\sigma$. -/
  cycleAux : Fin (geometry.shape family).cycleAuxWidth → Bool
  /-- The indicators of the base pointer $A$. -/
  baseAux : Fin (geometry.shape family).baseAuxWidth → Bool
  /-- The increment $\Delta$, bit $64\ell + z$ for bit $z$ of lane $\ell$. -/
  delta : BitVec 128

/-- The committed rows of both families, indexed by the Boolean point of the rank. -/
abbrev Tables (geometry : Geometry) : Type :=
  (family : StraddleFamily) → Vertex (geometry.recordBits family) → Row geometry family

/-- **The live selector** $s(g) = [g < L]$, a public table.
`crates/binary-jolt-verifier/src/stages/reduce/ports/builder.rs::Builder::selector` -/
def selector (geometry : Geometry) (family : StraddleFamily)
    (g : Vertex (geometry.recordBits family)) : F128 :=
  bitValue (decide (vertexIndex g < geometry.live family))

/-- **A committed cell of a row**: a cycle indicator, a base indicator or a bit of the increment.
`crates/binary-jolt-prover/src/stages/link/ports/straddle.rs::write_straddle_records` -/
abbrev RowCell (geometry : Geometry) (family : StraddleFamily) : Type :=
  Fin (geometry.shape family).cycleAuxWidth ⊕ Fin (geometry.shape family).baseAuxWidth ⊕ Fin 128

namespace Row

variable (row : Row geometry family)

/-- **The cycle read** $\Phi_r$ of a row at the cycle point $r$: the product of the direct reads
of its cycle digits.
`crates/binary-jolt-verifier/src/stages/reduce/ports/straddle.rs::StraddleRead` -/
def cycleAt (point : Fin geometry.ports.logCycles → F128) : F128 :=
  ∏ chunk, ((pointerReads geometry.ports family).cycleRead point chunk).apply row.cycleAux

/-- **The base read** $\mathrm{lift}_b(8A)$ of a row at the word-bit point $b$.
`crates/binary-jolt-verifier/src/stages/reduce/ports/straddle.rs::StraddleReads::bind` -/
def baseAt (bitPoint : Fin 6 → F128) : F128 :=
  ((pointerReads geometry.ports family).baseRead bitPoint).apply row.baseAux

/-- **The RAM head** $H_\ell$ of a row at the address point $a$: the sum over the carry paths of
the products of their head factors.
`crates/binary-jolt-verifier/src/stages/reduce/ports/builder.rs::Builder::head_terms` -/
def headAt (address : Fin geometry.ports.logRamWords → F128) (lane : Fin 2) : F128 :=
  ∑ term, ∏ factor,
    ((pointerReads geometry.ports family).headFactor address term factor lane).apply row.baseAux

/-- **The overflow product** of a row: one when adding one to $A$ carries out of every digit.
`crates/binary-jolt-verifier/src/stages/link/pointer/scalar.rs::ScalarPlan::bind` -/
def carryAt : F128 :=
  ∏ factor, ((pointerReads geometry.ports family).carryFactor 0 factor).apply row.baseAux

/-- **The increment read** $\mathrm{lift}_b(\Delta_\ell)$ of lane $\ell$ at the word-bit point $b$.
`crates/binary-jolt-verifier/src/stages/reduce/ports/direction/straddle.rs::StraddlePort::delta` -/
def deltaAt (bitPoint : Fin 6 → F128) (lane : Fin 2) : F128 :=
  wordLift bitPoint (row.delta.extractLsb' (64 * lane.val) 64)

/-- The row whose cells are all zero: an inactive rank of an honest table, and every rank of the
implicit suffix. -/
def blank : Row geometry family :=
  ⟨fun _ => false, fun _ => false, 0⟩

/-- The bit a row stores in a cell. -/
def cell : RowCell geometry family → Bool :=
  Sum.elim row.cycleAux (Sum.elim row.baseAux fun bit => row.delta.getLsbD bit.val)

/-- The row with one cell set and every other cell zero. -/
def unit (cell : RowCell geometry family) : Row geometry family :=
  ⟨fun column => decide (cell = .inl column), fun column => decide (cell = .inr (.inl column)),
    Sum.elim (fun _ => 0) (Sum.elim (fun _ => 0) fun bit => BitVec.twoPow 128 bit.val) cell⟩

/-- **The honest row of a projected record**: its canonical pointer indicators and its increment,
zero for a load.
`crates/binary-jolt-prover/src/stages/link/ports/straddle.rs::write_straddle_records` -/
def ofProjected (p : Projected) : Row geometry family :=
  ⟨encodedPointer geometry.ports.logCycles p.cycle,
    encodedPointer geometry.ports.logRamWords p.baseWord, p.delta.getD 0⟩

/-- **An unused row**: both pointers are zero, and a store row has a zero increment. A load
commits no increment, so its `delta` is not constrained.
`crates/binary-jolt-prover/src/stages/link/ports/straddle.rs::write_straddle_records` -/
def Unused : Prop :=
  (∀ column, row.cycleAux column = false) ∧ (∀ column, row.baseAux column = false) ∧
    (family = .store → row.delta = 0)

end Row

/-- **A row decodes to a projected record**: the pointers store the canonical indicators of the
cycle and of the first word, both words lie in RAM, and a store's row carries its increment.
`crates/binary-jolt-prover/src/stages/link/ports/straddle.rs::straddle_record` -/
structure RowDecodes (row : Row geometry family) (p : Projected) : Prop where
  /-- The cycle is a cycle of the trace. -/
  cycleBound : p.cycle < 2 ^ geometry.ports.logCycles
  /-- Both words of the crossing lie in RAM. -/
  baseBound : p.baseWord + 1 < 2 ^ geometry.ports.logRamWords
  /-- The cycle indicators are those of the cycle. -/
  cycle : row.cycleAux = encodedPointer geometry.ports.logCycles p.cycle
  /-- The base indicators are those of the first word. -/
  base : row.baseAux = encodedPointer geometry.ports.logRamWords p.baseWord
  /-- A store row's increment is the record's, and a load has none. -/
  delta : p.delta = if family = .store then some row.delta else none

variable (geometry family)

/-- **A table decodes**: each live rank decodes to the projected row `decoded` names for it, and
every other rank is unused. A store's increment is zero on an inactive rank as in Rust: the
increment claim covers every allocated rank, and the value check forces the increment to zero off
the live prefix.
`crates/binary-jolt-verifier/src/stages/link/pointer.rs::mirror_summand`,
`crates/binary-jolt-verifier/src/bitz/bridge/straddle.rs::delta_claim` -/
def RanksDecode (table : Vertex (geometry.recordBits family) → Row geometry family)
    (decoded : ℕ → Projected) : Prop :=
  ∀ g, if vertexIndex g < geometry.live family then RowDecodes (table g) (decoded (vertexIndex g))
    else (table g).Unused

/-- **The ranks past the physical capacity are unused.** The table has $2^m$ ranks but Rust
commits cells only for the $R$ allocated ranks, so a sent field or increment claim sums over those
alone. A table that models the commitment gives every later rank the unused row.
`crates/binary-jolt-verifier/src/stages/reduce/cycles/family/pieces.rs::RecordPieces::new` -/
def PastCapacityUnused (table : Vertex (geometry.recordBits family) → Row geometry family) : Prop :=
  ∀ g, geometry.ports.recordCapacity family ≤ vertexIndex g → (table g).Unused

/-- The decoded table of `Straddle`, with the public census, ranks and dimension of the family. -/
def toTable (decoded : ℕ → Projected) : Straddle.Table family :=
  ⟨geometry.census family, geometry.ports.recordCapacity family, geometry.recordBits family,
    decoded⟩

/-- **The committed records of the live ranks**, in rank order, each with the class of its tile.
`crates/binary-jolt-verifier/src/stages/reduce/ports/direction/straddle.rs::FamilyLowering::straddle` -/
def liveRecords (decoded : ℕ → Projected) : List CommittedRecord :=
  (toTable geometry family decoded).live.map fun entry => ofCrossing entry.1 entry.2

/-- The honest table of projected rows, such as `Straddle.honestRow`, which is blank off the live
prefix. -/
def honestTable (rows : ℕ → Projected) : Vertex (geometry.recordBits family) → Row geometry family :=
  fun g => Row.ofProjected (rows (vertexIndex g))

end BinaryJoltQed.Piop.Reduce.Ports.Epoch1
