import BinaryJoltQed.Piop.Reduce.Ports.Defs.Epoch1.Inputs

/-!
# The shared endpoint of an epoch-1 crossing family

All record members of a family end at one point: the lane coordinate, then the record point.
The first member sends the linear part of every distinct read there, and each member's terminal
adds the public constant of its own read. Reads with the same linear part share one field. The
fields of the occupied families, after the store's committed increment, become the crossing
tensor claims of the cycle reduction.

An epoch-1 row has no flags, old words or source word. A family reads the increment of a store,
the base pointer through the RAM head, the carries and the aligned address, and the cycle pointer
at the points $r_3$, $r_4$ and, for a store, $r_5$.

## Main definitions

* `RecordRead`, `RecordRead.alias`, `ReadUsed`: the reads of a row, the first read with the same
  linear part, and the reads the members use.
* `fieldPlan`: the fields a family sends, in Rust order.
* `RecordRead.atLane`, `RecordRead.constant`, `fieldOutputs`, `fieldRead`: honest values and
  the values the terminals use.
* `fieldWeight`, `deltaWeight`: the weight of each committed cell in a tensor claim.
* `CrossingClaim`, `crossingClaims`: the crossing tensor claims in order.
-/

noncomputable section

namespace BinaryJoltQed.Piop.Reduce.Ports.Epoch1

open BinaryJoltQed.Verifier.Transcript (F128)

/-- **The reads of an epoch-1 crossing row.** A head factor is named by its carry path and its
digit.
`crates/binary-jolt-verifier/src/stages/reduce/ports/family.rs::Functional` -/
inductive RecordRead (geometry : Geometry) (family : StraddleFamily) where
  /-- The increment of the lane at the word-bit point, a store's only word form. -/
  | delta
  /-- A factor of the shifted RAM equality. -/
  | head (term factor : ℕ)
  /-- A factor of the final carry of $A + 1$. -/
  | carry (product factor : ℕ)
  /-- The lift of the aligned byte address $8A$. -/
  | base
  /-- The direct read of a RAM digit. -/
  | baseDirect (chunk : Fin (geometry.baseChunks family))
  /-- The mirrored read of a RAM digit. -/
  | baseMirror (chunk : Fin (geometry.baseChunks family))
  /-- The cycle digit at the RAM read point $r_4$. -/
  | cycleRead (chunk : Fin (geometry.cycleChunks family))
  /-- The cycle digit at the RAM value point $r_5$. -/
  | cycleValue (chunk : Fin (geometry.cycleChunks family))
  /-- The cycle digit at the router point $r_3$. -/
  | cycleLink (chunk : Fin (geometry.cycleChunks family))
  /-- The mirrored read of a cycle digit at $r_3$. -/
  | cycleMirror (chunk : Fin (geometry.cycleChunks family))
  /-- The folded padding read of the cycle pointer. -/
  | cyclePadding
  /-- The folded padding read of the base pointer. -/
  | basePadding
  deriving DecidableEq

variable {geometry : Geometry} {family : StraddleFamily}

/-- **The first read with the same linear part.** An upper digit's unshifted head entry is its
direct read, and a one-bit digit reads coefficient one on its only bit at every point. These
aliases depend on the layout alone.
`crates/binary-jolt-verifier/src/stages/reduce/ports/linear.rs::Linear::alias_index`,
`crates/binary-jolt-verifier/src/stages/reduce/ports/endpoint.rs::PortFamily::grouped` -/
def RecordRead.alias : RecordRead geometry family → RecordRead geometry family
  | .head term factor =>
    .head (if term < factor then 0 else min term (factor + 1)) factor
  | .carry product factor =>
    if factor ≠ 0 ∧ digitWidth geometry.ports.logRamWords factor = 1 then .head 0 factor
    else .carry product factor
  | .baseDirect chunk => if chunk.val = 0 then .baseDirect chunk else .head 0 chunk.val
  | .cycleValue chunk =>
    if (geometry.shape family).cycleMirrored chunk then .cycleValue chunk else .cycleRead chunk
  | .cycleLink chunk =>
    if (geometry.shape family).cycleMirrored chunk then .cycleLink chunk else .cycleRead chunk
  | read => read

/-- **The reads a member of the family uses**: a store's increment and value reads, certified
mirrors, and head and carry factors inside the RAM digits.
`crates/binary-jolt-verifier/src/stages/reduce/ports/members.rs::PortFamily::member_relations` -/
def ReadUsed : RecordRead geometry family → Prop
  | .delta => family = .store
  | .cycleValue _ => family = .store
  | .cycleMirror chunk => (geometry.shape family).cycleMirrored chunk = true
  | .baseDirect chunk => (geometry.shape family).baseMirrored chunk = true
  | .baseMirror chunk => (geometry.shape family).baseMirrored chunk = true
  | .head term factor => term < geometry.baseChunks family ∧ factor < geometry.baseChunks family
  | .carry product factor => product < 1 ∧ factor < geometry.baseChunks family
  | .base => True
  | .cycleRead _ => True
  | .cycleLink _ => True
  | .cyclePadding => True
  | .basePadding => True

variable (geometry family)

/-- The reads of one RAM digit: its head entries, its carry, the aligned address at the low
digit, and the mirror certificate of a mirrored digit.
`crates/binary-jolt-verifier/src/stages/link/pointer/shifted.rs::PointerFactorPlan::new`,
`crates/binary-jolt-verifier/src/stages/reduce/ports/endpoint.rs::PortFamily::grouped` -/
def baseDigitFields (chunk : Fin (geometry.baseChunks family)) : List (RecordRead geometry family) :=
  let digit := chunk.val
  let entries : List (RecordRead geometry family) :=
    ([.head 0 digit] : List (RecordRead geometry family)) ++
      (if digit = 0 then [] else [.head digit digit] : List (RecordRead geometry family)) ++
      (if digit + 1 < geometry.baseChunks family then [.head (digit + 1) digit] else [] :
        List (RecordRead geometry family))
  let certificate : List (RecordRead geometry family) :=
    if (geometry.shape family).baseMirrored chunk then [.baseDirect chunk, .baseMirror chunk]
    else []
  entries ++ ([.carry 0 digit] : List (RecordRead geometry family)) ++
    (if digit = 0 then [.base] else [] : List (RecordRead geometry family)) ++ certificate

/-- **The fields a family sends**, in order of first use: the store's increment, the RAM digits,
the cycle digits at $r_4$ and, for a store, at $r_5$, then the link reads at $r_3$, the cycle
mirrors, the cycle padding and the base padding. Each field is one distinct linear part.
`crates/binary-jolt-verifier/src/stages/reduce/ports/endpoint.rs::PortFamily::grouped` -/
def fieldPlan : List (RecordRead geometry family) :=
  let cycle := List.finRange (geometry.cycleChunks family)
  let base := List.finRange (geometry.baseChunks family)
  let reads : List (RecordRead geometry family) :=
    (if family = .store then [.delta] else [] : List (RecordRead geometry family)) ++
      base.flatMap (baseDigitFields geometry family) ++ cycle.map RecordRead.cycleRead ++
      (if family = .store then cycle.map RecordRead.cycleValue else [] :
        List (RecordRead geometry family)) ++
      cycle.map RecordRead.cycleLink ++
      (cycle.filter (geometry.shape family).cycleMirrored).map RecordRead.cycleMirror ++
      ([.cyclePadding] : List (RecordRead geometry family)) ++
      (if base.isEmpty then [] else [.basePadding] : List (RecordRead geometry family))
  (reads.map RecordRead.alias).eraseDups

variable {geometry family}

/-- **A read on one row at a Boolean lane**, its public constant included. Only the increment
and the RAM head depend on the lane.
`crates/binary-jolt-verifier/src/stages/reduce/ports/reads.rs::PortReads::read` -/
def RecordRead.atLane (shared : SharedPoints geometry.ports) (parameters : Parameters geometry family)
    (row : Row geometry family) (lane : Fin 2) : RecordRead geometry family → F128
  | .delta => row.deltaAt shared.wordBits lane
  | .head term factor =>
    let reads := pointerReads geometry.ports family
    if hTerm : term < reads.headTermCount then
      if hFactor : factor < reads.headFactorCount ⟨term, hTerm⟩ then
        (reads.headFactor shared.address ⟨term, hTerm⟩ ⟨factor, hFactor⟩ lane).apply row.baseAux
      else 0
    else 0
  | .carry product factor =>
    let reads := pointerReads geometry.ports family
    if hProduct : product < reads.carryProductCount then
      if hFactor : factor < reads.carryFactorCount ⟨product, hProduct⟩ then
        (reads.carryFactor ⟨product, hProduct⟩ ⟨factor, hFactor⟩).apply row.baseAux
      else 0
    else 0
  | .base => row.baseAt shared.wordBits
  | .baseDirect chunk =>
    ((pointerReads geometry.ports family).baseDirectRead shared.address chunk).apply row.baseAux
  | .baseMirror chunk =>
    ((pointerReads geometry.ports family).baseMirrorRead shared.address chunk).apply row.baseAux
  | .cycleRead chunk =>
    ((pointerReads geometry.ports family).cycleRead shared.read chunk).apply row.cycleAux
  | .cycleValue chunk =>
    ((pointerReads geometry.ports family).cycleRead shared.value chunk).apply row.cycleAux
  | .cycleLink chunk =>
    ((pointerReads geometry.ports family).cycleRead shared.link chunk).apply row.cycleAux
  | .cycleMirror chunk =>
    ((pointerReads geometry.ports family).cycleMirrorRead shared.link chunk).apply row.cycleAux
  | .cyclePadding => ∑ chunk, parameters.cyclePadding chunk *
      ((pointerReads geometry.ports family).cyclePaddingRead shared.link chunk).apply row.cycleAux
  | .basePadding => ∑ chunk, parameters.basePadding chunk *
      ((pointerReads geometry.ports family).basePaddingRead shared.address chunk).apply row.baseAux

/-- The read at a lane challenge. -/
def RecordRead.atPoint (shared : SharedPoints geometry.ports)
    (parameters : Parameters geometry family) (lane : F128) (row : Row geometry family)
    (read : RecordRead geometry family) : F128 :=
  (1 - lane) * read.atLane shared parameters row 0 + lane * read.atLane shared parameters row 1

/-- The public constant of a read: its value on the blank row.
`crates/binary-jolt-verifier/src/stages/link/pointer.rs::AuxRead::constant` -/
def RecordRead.constant (shared : SharedPoints geometry.ports)
    (parameters : Parameters geometry family) (lane : F128) (read : RecordRead geometry family) :
    F128 :=
  read.atPoint shared parameters lane Row.blank

/-- **The linear values the first member sends** at the endpoint, whose first coordinate is the
lane and whose others form the record point. Each sums over the $R$ allocated ranks only, the
ranks that have committed cells.
`crates/binary-jolt-verifier/src/stages/reduce/ports/batch/carrier.rs::FamilyEnd::at`,
`crates/binary-jolt-verifier/src/stages/reduce/cycles/family/pieces.rs::RecordPieces::new` -/
def fieldOutputs (shared : SharedPoints geometry.ports) (parameters : Parameters geometry family)
    (table : Vertex (geometry.recordBits family) → Row geometry family)
    (point : Fin (geometry.recordBits family + 1) → F128)
    (index : Fin (fieldPlan geometry family).length) : F128 :=
  let read := (fieldPlan geometry family).get index
  ∑ g, if vertexIndex g < geometry.ports.recordCapacity family then
    equalityWeight (Fin.tail point) (vertexPoint g) *
      (read.atPoint shared parameters (point 0) (table g) - read.constant shared parameters (point 0))
  else 0

/-- The honest outputs by position, zero past the plan. -/
def fieldValues (shared : SharedPoints geometry.ports) (parameters : Parameters geometry family)
    (table : Vertex (geometry.recordBits family) → Row geometry family)
    (point : Fin (geometry.recordBits family + 1) → F128) (index : ℕ) : F128 :=
  if hIndex : index < (fieldPlan geometry family).length then
    fieldOutputs shared parameters table point ⟨index, hIndex⟩
  else 0

/-- **The value a terminal uses for a read**: the sent linear value of its alias plus its own
constant. A read with no field contributes its constant only.
`crates/binary-jolt-verifier/src/stages/reduce/ports/batch/carrier.rs::FamilyEnd::at` -/
def fieldRead (shared : SharedPoints geometry.ports) (parameters : Parameters geometry family)
    (lane : F128) (values : ℕ → F128) (read : RecordRead geometry family) : F128 :=
  (((fieldPlan geometry family).idxOf? read.alias).map values).getD 0 +
    read.constant shared parameters lane

/-- **The weight of a committed cell in a field's tensor claim**: the field's linear part on the
row with only that cell set, times the record equality at the endpoint, on an allocated rank.
Every read is affine in the cells, so the field's sent value is the sum of these weights against
the committed bits.
`crates/binary-jolt-verifier/src/stages/reduce/ports/batch/claims.rs::tensor_claims`,
`crates/binary-jolt-verifier/src/stages/reduce/cycles/family/pieces.rs::RecordPieces::new` -/
def fieldWeight (shared : SharedPoints geometry.ports) (parameters : Parameters geometry family)
    (point : Fin (geometry.recordBits family + 1) → F128)
    (index : Fin (fieldPlan geometry family).length) (g : Vertex (geometry.recordBits family))
    (cell : RowCell geometry family) : F128 :=
  let read := (fieldPlan geometry family).get index
  if vertexIndex g < geometry.ports.recordCapacity family then
    equalityWeight (Fin.tail point) (vertexPoint g) *
      (read.atPoint shared parameters (point 0) (Row.unit cell) -
        read.constant shared parameters (point 0))
  else 0

/-- **The weight of a committed cell in the store's increment claim**: the value check's record
weight of the rank times $\mathrm{eq}(\theta, c)$ on increment bit $c$ for the seven coordinates of
$\theta$, and zero on the pointer cells. The claim covers every allocated rank, live or not, and
no rank past the capacity.
`crates/binary-jolt-verifier/src/bitz/bridge/straddle.rs::delta_claim`,
`crates/binary-jolt-verifier/src/stages/reduce/cycles/family/pieces.rs::RecordPieces::new` -/
def deltaWeight (records : Vertex (geometry.recordBits .store) → F128) (theta : Fin 7 → F128)
    (g : Vertex (geometry.recordBits .store)) (cell : RowCell geometry .store) : F128 :=
  if vertexIndex g < geometry.ports.recordCapacity .store then
    Sum.elim (fun _ => 0) (Sum.elim (fun _ => 0) fun bit =>
      records g * equalityWeight theta (indexPoint 7 bit.val)) cell
  else 0

/-- **A crossing tensor claim**: the store's committed increment from the value check, or one sent
field of an occupied family.
`crates/binary-jolt-verifier/src/stages/reduce/ports/batch/claims.rs::PortClaims::take_straddles` -/
inductive CrossingClaim (geometry : Geometry) where
  /-- The full committed increment of the store table.
  `crates/binary-jolt-verifier/src/bitz/bridge/straddle.rs::delta_claim` -/
  | delta
  /-- A sent field of a family, by its position in `fieldPlan`. -/
  | field (family : StraddleFamily) (index : Fin (fieldPlan geometry family).length)

/-- **The crossing tensor claims in order**: the store's increment claim first, then the fields of
the load, then those of the store. They follow the claims of the other families, so each draws
its coefficient in this order.
`crates/binary-jolt-verifier/src/stages/reduce/ports/batch/claims.rs::PortClaims::take_straddles`,
`crates/binary-jolt-verifier/src/stages/reduce/ports/batch/claims.rs::PortClaims::new` -/
def crossingClaims (geometry : Geometry) : List (CrossingClaim geometry) :=
  (if geometry.ports.occupied .store then [.delta] else [] : List (CrossingClaim geometry)) ++
    (occupiedFamilies geometry.ports).flatMap fun family => List.ofFn (CrossingClaim.field family)

/-- The number of crossing tensor claims, and so of their coefficients. -/
def crossingClaimCount (geometry : Geometry) : ℕ := (crossingClaims geometry).length

end BinaryJoltQed.Piop.Reduce.Ports.Epoch1
