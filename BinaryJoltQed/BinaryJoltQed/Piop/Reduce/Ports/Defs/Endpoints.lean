import BinaryJoltQed.Piop.Reduce.Cycles.Defs.Interface
import BinaryJoltQed.Piop.Reduce.Ports.Defs.Inputs
import BinaryJoltQed.Piop.Reduce.Ports.Defs.Placement

/-!
# The shared straddle endpoint and its tensor claims

The first member of a family sends the linear part of each read once. Every member uses
the same values, adding back the public constant of its own read. The verifier passes each
sent value and its weights on the committed bits to the final cycle reduction.

## Main definitions

* `endpointPlan` lists the linear parts in the order the prover sends them.
* `endpointOutputs` gives their honest values and `endpointRead` restores the constants.
* `portClaims` builds the tensor claims over the admitted rectangles.
* `portFamilyProjection` orders the tensor claims for the final cycle reduction.

## Main results

See `BinaryJoltQed.Piop.Reduce.Ports.Statements`.
-/

noncomputable section

namespace BinaryJoltQed.Piop.Reduce.Ports

open Interactive Verifier Verifier.Transcript

/-- The reads of a straddle family. A head factor is named by its path through the carry
matrices and its digit. Several paths can use the same matrix entry.
`crates/binary-jolt-verifier/src/stages/reduce/ports/family.rs::Functional` -/
inductive PortRead (geometry : PortGeometry) (family : StraddleFamily) where
  /-- The two old words at the lane point. -/
  | old
  /-- The two increments for this pair at the lane point. -/
  | delta (flag : Fin family.flagCount)
  /-- The indicator of this pair. -/
  | flag (index : Fin family.flagCount)
  /-- A factor of the shifted RAM equality. -/
  | head (term factor : ℕ)
  /-- A factor of the final carry of $A+1$. -/
  | carry (product factor : ℕ)
  /-- The lift of the aligned byte address $8A$. -/
  | base
  /-- The direct read of a RAM digit. -/
  | baseDirect (chunk : Fin (geometry.shape family).baseChunks)
  /-- The mirrored read of a RAM digit. -/
  | baseMirror (chunk : Fin (geometry.shape family).baseChunks)
  /-- The cycle digit at the RAM read point $r_4$. -/
  | cycleRead (chunk : Fin (geometry.shape family).cycleChunks)
  /-- The cycle digit at the RAM value point $r_5$. -/
  | cycleValue (chunk : Fin (geometry.shape family).cycleChunks)
  /-- The cycle digit at the router point $r_3$. -/
  | cycleLink (chunk : Fin (geometry.shape family).cycleChunks)
  /-- The link value of this pair. -/
  | value (flag : Fin family.flagCount)
  /-- The source word shared by every store pair. -/
  | source
  /-- The mirrored read of a cycle digit. -/
  | cycleMirror (chunk : Fin (geometry.shape family).cycleChunks)
  /-- The folded inactive-row read of the cycle pointer. -/
  | cyclePadding
  /-- The folded inactive-row read of the RAM pointer. -/
  | basePadding
  deriving DecidableEq

variable {geometry : PortGeometry} {family : StraddleFamily}

/-- The first use of a linear part. An upper digit's unshifted head entry is its direct
read. For a one-bit affine digit every plain read has coefficient one on its only stored
bit. These aliases depend on the layout alone, even when sampled points coincide.
`crates/binary-jolt-verifier/src/stages/reduce/ports/linear.rs::Linear::alias_index`,
`crates/binary-jolt-verifier/src/stages/reduce/ports/endpoint.rs::PortFamily::grouped` -/
def PortRead.field : PortRead geometry family → PortRead geometry family
  | .head term factor =>
    .head (if term < factor then 0 else min term (factor + 1)) factor
  | .carry product factor =>
    if factor ≠ 0 ∧ digitWidth geometry.logRamWords factor = 1 then .head 0 factor
    else .carry product factor
  | .baseDirect chunk => if chunk.val = 0 then .baseDirect chunk else .head 0 chunk.val
  | .cycleValue chunk =>
    if (geometry.shape family).cycleMirrored chunk then .cycleValue chunk else .cycleRead chunk
  | .cycleLink chunk =>
    if (geometry.shape family).cycleMirrored chunk then .cycleLink chunk else .cycleRead chunk
  | .value selected => if family = .store then .source else .value selected
  | read => read

/-- The reads of one RAM digit, in matrix row order followed by the carry and certificate.
Only the low digit reads the lane. An outgoing carry from the high digit would leave RAM,
so its matrix has only the column for outgoing carry zero.
`crates/binary-jolt-verifier/src/stages/link/pointer/shifted.rs::PointerFactorPlan::new`,
`crates/binary-jolt-verifier/src/stages/reduce/ports/endpoint.rs::PortFamily::grouped` -/
def baseFields (geometry : PortGeometry) (family : StraddleFamily)
    (chunk : Fin (geometry.shape family).baseChunks) : List (PortRead geometry family) :=
  let digit := chunk.val
  let entries : List (PortRead geometry family) :=
    ([.head 0 digit] : List (PortRead geometry family)) ++
    (if digit = 0 then [] else [.head digit digit] : List (PortRead geometry family)) ++
    (if digit + 1 < (geometry.shape family).baseChunks then [.head (digit + 1) digit] else [])
  let certificate : List (PortRead geometry family) :=
    if (geometry.shape family).baseMirrored chunk then [.baseDirect chunk, .baseMirror chunk]
    else []
  entries ++ ([.carry 0 digit] : List (PortRead geometry family)) ++
    (if digit = 0 then [.base] else [] : List (PortRead geometry family)) ++ certificate

/-- **The fields a family sends**, in order of first use. The value forms exclude discard
loads, the cycle mirrors exclude one-bit digits, and only stores have increments and a second
RAM cycle point. Each field represents one distinct linear part.
`crates/binary-jolt-verifier/src/stages/reduce/ports/endpoint.rs::PortFamily::grouped`,
`crates/binary-jolt-verifier/src/stages/reduce/ports/straddle.rs::PortFamily::straddle_functionals` -/
def endpointPlan (geometry : PortGeometry) (family : StraddleFamily) :
    List (PortRead geometry family) :=
  let flags := List.finRange family.flagCount
  let cycle := List.finRange (geometry.shape family).cycleChunks
  let base := List.finRange (geometry.shape family).baseChunks
  let reads : List (PortRead geometry family) :=
    ([.old] : List (PortRead geometry family)) ++
    (if family = .store then flags.map PortRead.delta else [] : List (PortRead geometry family)) ++
    flags.map PortRead.flag ++ base.flatMap (baseFields geometry family) ++
    cycle.map PortRead.cycleRead ++
    (if family = .store then cycle.map PortRead.cycleValue else [] : List (PortRead geometry family)) ++
    cycle.map PortRead.cycleLink ++
    (flags.filter fun flag => decide (family.hasValue flag)).map PortRead.value ++
    (cycle.filter (geometry.shape family).cycleMirrored).map PortRead.cycleMirror ++
    ([.cyclePadding] : List (PortRead geometry family)) ++
    (if base.isEmpty then [] else [.basePadding] : List (PortRead geometry family))
  (reads.map PortRead.field).eraseDups

/-- A read on a single record at a Boolean lane. For a load result or a store increment the
bit maps select the committed old and source bits, including repeated sign bits.
`crates/binary-jolt-verifier/src/stages/reduce/ports/straddle/words.rs::PortFamily::straddle_word_reads` at `9780f8d31a`,
`crates/binary-jolt-verifier/src/stages/reduce/ports/reads.rs::PortReads::read` -/
def PortRead.atLane (input : PortInput geometry) (parameters : FamilyParameters geometry family)
    (row : RecordRow family (geometry.shape family)) (lane : Fin 2)
    (read : PortRead geometry family) : F128 :=
  let reads := pointerReads geometry family
  let points := input.shared
  match read with
  | .old => oldWordForm lane points.wordBits row
  | .delta selected => deltaForm (family.pair selected) lane points.wordBits row
  | .flag selected => row.flagValue selected
  | .head term factor =>
    if hTerm : term < reads.headTermCount then
      if hFactor : factor < reads.headFactorCount ⟨term, hTerm⟩ then
        (reads.headFactor points.address ⟨term, hTerm⟩ ⟨factor, hFactor⟩ lane).apply row.baseAux
      else 0
    else 0
  | .carry product factor =>
    if hProduct : product < reads.carryProductCount then
      if hFactor : factor < reads.carryFactorCount ⟨product, hProduct⟩ then
        (reads.carryFactor ⟨product, hProduct⟩ ⟨factor, hFactor⟩).apply row.baseAux
      else 0
    else 0
  | .base => (reads.baseRead points.wordBits).apply row.baseAux
  | .baseDirect chunk => (reads.baseDirectRead points.address chunk).apply row.baseAux
  | .baseMirror chunk => (reads.baseMirrorRead points.address chunk).apply row.baseAux
  | .cycleRead chunk => (reads.cycleRead points.read chunk).apply row.cycleAux
  | .cycleValue chunk => (reads.cycleRead points.value chunk).apply row.cycleAux
  | .cycleLink chunk => (reads.cycleRead points.link chunk).apply row.cycleAux
  | .value selected => valueForm selected points.wordBits row
  | .source => wordLift points.wordBits row.source
  | .cycleMirror chunk => (reads.cycleMirrorRead points.link chunk).apply row.cycleAux
  | .cyclePadding => ∑ chunk, parameters.cyclePadding chunk *
      (reads.cyclePaddingRead points.link chunk).apply row.cycleAux
  | .basePadding => ∑ chunk, parameters.basePadding chunk *
      (reads.basePaddingRead points.address chunk).apply row.baseAux

/-- The read at the lane challenge, with its public constant included. -/
def PortRead.atPoint (input : PortInput geometry) (parameters : FamilyParameters geometry family)
    (lane : F128) (row : RecordRow family (geometry.shape family))
    (read : PortRead geometry family) : F128 :=
  (1 - lane) * read.atLane input parameters row 0 + lane * read.atLane input parameters row 1

/-- The public constant of an affine read is its value when every stored bit is zero.
`crates/binary-jolt-verifier/src/stages/link/pointer.rs::AuxRead::constant` -/
def PortRead.constant (input : PortInput geometry) (parameters : FamilyParameters geometry family)
    (lane : F128) (read : PortRead geometry family) : F128 :=
  read.atPoint input parameters lane
    { flag := fun _ => false, oldWord := fun _ => 0, source := 0,
      cycleAux := fun _ => false, baseAux := fun _ => false }

/-- The linear values sent by the first member of a family. The first coordinate is the lane
point and the remaining coordinates form the record point $g^*$.
`crates/binary-jolt-verifier/src/stages/reduce/ports/batch/carrier.rs::FamilyEnd::at` -/
def endpointOutputs (input : PortInput geometry) (parameters : FamilyParameters geometry family)
    (table : PortTables geometry) (point : Fin (geometry.recordBits family + 1) → F128)
    (index : Fin (endpointPlan geometry family).length) : F128 :=
  let read := (endpointPlan geometry family).get index
  ∑ slot, equalityWeight (Fin.tail point) (vertexPoint slot) *
    (read.atPoint input parameters (point 0) (table family slot) -
      read.constant input parameters (point 0))

/-- The value used by a member. Each alias adds its own constant to the linear value of
the shared field. A read with empty support contributes only its constant.
`crates/binary-jolt-verifier/src/stages/reduce/ports/batch/carrier.rs::FamilyEnd::at` -/
def endpointRead (input : PortInput geometry) (parameters : FamilyParameters geometry family)
    (lane : F128) (values : ℕ → F128) (read : PortRead geometry family) : F128 :=
  ((endpointPlan geometry family).idxOf? read.field |>.map values).getD 0 +
    read.constant input parameters lane

variable {admitted : Admitted} {O : OracleBundle} {view : Cycles.TableView admitted O}

/-- **One tensor claim per sent field**, loads before stores. The weight of a committed cell
is the linear part evaluated with just that bit set. Thus a bit outside the field's segments
has weight zero. Inside a segment the weight includes the record equality, the lane weight
when present, and every word-bit weight that selects that bit.
`crates/binary-jolt-verifier/src/stages/reduce/ports/batch/claims.rs::tensor_claims`,
`crates/binary-jolt-verifier/src/stages/reduce/ports/batch/claims.rs::PortClaims::new` -/
def portClaims (placement : PortPlacement geometry view) (input : PortInput geometry)
    (draws : ParameterDraws geometry)
    (point : (family : StraddleFamily) → Fin (geometry.recordBits family + 1) → F128)
    (values : (family : StraddleFamily) → Fin (endpointPlan geometry family).length → F128) :
    List (Cycles.TensorClaim view) :=
  (occupiedFamilies geometry).flatMap fun family =>
    List.ofFn fun index : Fin (endpointPlan geometry family).length =>
      { value := values family index
        weight := fun cycle column =>
          let unitTable := placement.tablesOf fun row bit => row.val == cycle.val && bit.val == column.val
          endpointOutputs input (familyParameters geometry draws family) unitTable
            (point family) index }

/-- Each tensor claim is true of the same committed table as the family member of the cycle
reduction. This is the tensor clause of `Cycles.InputClaimsHold`. -/
def PortClaimsHold (view : Cycles.TableView admitted O) (data : O.Data)
    (claims : List (Cycles.TensorClaim view)) : Prop :=
  ∀ claim ∈ claims, ∑ cycle, ∑ column, claim.weight cycle column * view.cells data cycle column =
    claim.value

variable {R : Type} {shape : Cycles.BatchShape admitted}

-- NOTE: Rust sorts completed groups by kind. The M group (3) precedes the straddle group (9),
-- which contains the load fields followed by the store fields.
/-- The indexed projection for `Cycles.Upstream.family`. The size equality ensures that the
family member draws exactly one coefficient per field.
`crates/binary-jolt-verifier/src/stages/reduce/cycles/family/claims.rs::FamilyClaims::ordered`,
`crates/binary-jolt-arith/src/family/catalogue.rs::FamilyKind` -/
def portFamilyProjection (integer ports : R → List (Cycles.TensorClaim view))
    (hSize : ∀ record, (integer record ++ ports record).length = Cycles.familySize shape)
    (record : R) : Fin (Cycles.familySize shape) → Cycles.TensorClaim view :=
  fun index => (integer record ++ ports record).get (Fin.cast (hSize record).symm index)

/-- The family vector of the cycle reduction consists of the M claims and then the straddle
claims, with no missing or extra fields. -/
def FamilyClaimsOrdered (upstream : Cycles.Upstream R view shape)
    (integer ports : R → List (Cycles.TensorClaim view)) : Prop :=
  ∀ record, List.ofFn (upstream.family record) = integer record ++ ports record

end BinaryJoltQed.Piop.Reduce.Ports
