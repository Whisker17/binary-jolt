import BinaryJoltQed.Piop.Reduce.Ports.Defs.Epoch1.Rows
import BinaryJoltQed.Piop.Reduce.Ports.Defs.ProtocolSpec
import BinaryJoltQed.Piop.Composition.Defs.Memory.Epoch1

/-!
# The inputs and late parameters of the epoch-1 record members

The record members of a crossing family read values that earlier stages fix: the router's link
claims $W_P(r_3)$, $\mathrm{Cnt}_P(r_3)$ and $z_P$ at the record point $u_P$ with the key
coefficients $\alpha$; the bridge's trace weight $\Omega$, its pushed trace value and the fresh
scale $\beta$ that binds the two; the bridge's pushed RAM weight $\omega$; and the fold and the
address openings of the memory batches. The batch then draws its late parameters: the cycle
mirror and padding weights, the protection weight $\mu$ of a store, the record point $\tau_P$,
the bound weight $\eta$, and the base mirror and padding weights.

## Main definitions

* `FamilyInput`, `Input`: the values the members read from earlier stages.
* `Parameters`, `Draws`, `parameters`: the late parameters of a family and their draw vector.
* `parameterGroups`: the five challenge groups of a family.
-/

noncomputable section

namespace BinaryJoltQed.Piop.Reduce.Ports.Epoch1

open BinaryJoltQed.Verifier.Transcript (F128)
open BinaryJoltQed.Piop.Memory.Read.Epoch1 (RecordWeights)

/-- **What a crossing family's members read from earlier stages.** The trace weight is the live
masked weight of the bridge's trace gather at each rank, and `pushedTrace` is its value pushed to
the trace. The pushed RAM weight is the weight $\omega$ of the bridge's read endpoints by rank,
port and lane; honestly it is the memory weight of `Memory.Read.Epoch1.crossingReads`.
`crates/binary-jolt-verifier/src/stages/reduce/ports/batch/pipeline.rs::prepare_ports`,
`crates/binary-jolt-verifier/src/bitz/bridge/straddle.rs::Straddles::bind` -/
structure FamilyInput (geometry : Geometry) (family : StraddleFamily) where
  /-- The key coefficients $(\alpha_K, \alpha_A)$ of the router link. -/
  key : Straddle.KeyCoefficients F128
  /-- The record point $u_P$ of the router link. -/
  linkPoint : Fin (geometry.recordBits family) → F128
  /-- The link weight claim $W_P(r_3)$. -/
  linkWeight : F128
  /-- The link count claim $\mathrm{Cnt}_P(r_3)$. -/
  linkCount : F128
  /-- The link table claim $z_P$. -/
  linkValue : F128
  /-- The scale $\beta$ of the trace weight. -/
  traceScale : F128
  /-- The trace weight $\Omega(g)$ of each rank. -/
  traceWeight : Vertex (geometry.recordBits family) → F128
  /-- The pushed trace value $t$ that $\beta$ binds to $W_P(r_3)$. -/
  pushedTrace : F128
  /-- The pushed RAM weight $\omega$ by rank, port and lane. -/
  pushed : RecordWeights
  /-- The fold $f$ and the address openings of the memory batches. -/
  memory : Composition.Epoch1.FamilyMemory family

/-- The inputs of both families, with the points they share. -/
structure Input (geometry : Geometry) where
  /-- The cycle points $r_3, r_4, r_5$, the address point $a$ and the word-bit point $b$. -/
  shared : SharedPoints geometry.ports
  /-- The inputs of each family. -/
  family : (family : StraddleFamily) → FamilyInput geometry family

/-- The inputs with the scale $\beta$ of the trace weight replaced in every family. -/
def Input.withTraceScale {geometry : Geometry} (input : Input geometry) (scale : F128) :
    Input geometry :=
  { input with family := fun family => { input.family family with traceScale := scale } }

/-- **The late parameters of a family**, in draw order.
`crates/binary-jolt-verifier/src/stages/reduce/ports/batch/draws.rs::draw_parameters` -/
structure Parameters (geometry : Geometry) (family : StraddleFamily) where
  /-- The mirror weight $\beta_u$ of each certified cycle digit. -/
  cycleMirror : {chunk // (geometry.shape family).cycleMirrored chunk = true} → F128
  /-- The padding weight $\beta''_u$ of each cycle digit. -/
  cyclePadding : Fin (geometry.cycleChunks family) → F128
  /-- The protection weight $\mu$, drawn for a protected writer only. -/
  protectionWeight : Option F128
  /-- The record point $\tau_P$. -/
  recordPoint : Fin (geometry.recordBits family) → F128
  /-- The bound weight $\eta$ of the family's one port. -/
  boundWeight : F128
  /-- The mirror weight $\beta_u$ of each certified base digit. -/
  baseMirror : {chunk // (geometry.shape family).baseMirrored chunk = true} → F128
  /-- The padding weight $\beta''_u$ of each base digit. -/
  basePadding : Fin (geometry.baseChunks family) → F128

namespace Geometry

variable (geometry : Geometry) (family : StraddleFamily)

/-- The position of $\mu$ among a family's draws: after the cycle mirror draws. -/
def protectionStart : ℕ := geometry.ports.cycleDrawCount family

/-- The position of $\tau_P$ among a family's draws. -/
def recordPointStart : ℕ :=
  geometry.protectionStart family + (geometry.ports.protects family).toNat

/-- The position of the base mirror draws: after $\tau_P$ and $\eta$. -/
def baseMirrorStart : ℕ := geometry.recordPointStart family + geometry.recordBits family + 1

/-- **The number of draws of a family**: the cycle mirror draws, $\mu$ for a protected writer,
the $m$ coordinates of $\tau_P$, one $\eta$, and the base mirror draws. No crossing family has
group folds or an increment residual.
`crates/binary-jolt-verifier/src/stages/reduce/ports/batch/draws.rs::draw_parameters` -/
def familyDrawCount : ℕ := geometry.baseMirrorStart family + geometry.ports.baseDrawCount family

/-- The position of a family's first draw: the load's draws come first when it is occupied. -/
def familyOffset : StraddleFamily → ℕ
  | StraddleFamily.load => 0
  | StraddleFamily.store =>
    if geometry.ports.occupied StraddleFamily.load then geometry.familyDrawCount .load else 0

/-- The number of draws of the phase, over the occupied families. -/
def drawCount : ℕ :=
  ((occupiedFamilies geometry.ports).map geometry.familyDrawCount).sum

end Geometry

/-- The late draws of the phase as one vector, the families in key order. -/
abbrev Draws (geometry : Geometry) : Type := Fin geometry.drawCount → F128

/-- The draw at a position, and zero past the end. -/
def drawOf {geometry : Geometry} (draws : Draws geometry) (index : ℕ) : F128 :=
  if hIndex : index < geometry.drawCount then draws ⟨index, hIndex⟩ else 0

/-- **The parameters of a family** read from the draw vector at the family's offset.
`crates/binary-jolt-verifier/src/stages/reduce/ports/batch/draws.rs::draw_parameters` -/
def parameters (geometry : Geometry) (draws : Draws geometry) (family : StraddleFamily) :
    Parameters geometry family where
  cycleMirror chunk := drawOf draws (geometry.familyOffset family +
    chunkStart (geometry.shape family).cycleMirrored chunk.1)
  cyclePadding chunk := drawOf draws (geometry.familyOffset family +
    chunkStart (geometry.shape family).cycleMirrored chunk +
    ((geometry.shape family).cycleMirrored chunk).toNat)
  protectionWeight := if geometry.ports.protects family then
    some (drawOf draws (geometry.familyOffset family + geometry.protectionStart family))
    else none
  recordPoint coordinate :=
    drawOf draws (geometry.familyOffset family + geometry.recordPointStart family + coordinate)
  boundWeight := drawOf draws (geometry.familyOffset family + geometry.recordPointStart family +
    geometry.recordBits family)
  baseMirror chunk := drawOf draws (geometry.familyOffset family + geometry.baseMirrorStart family +
    chunkStart (geometry.shape family).baseMirrored chunk.1)
  basePadding chunk := drawOf draws (geometry.familyOffset family +
    geometry.baseMirrorStart family + chunkStart (geometry.shape family).baseMirrored chunk +
    ((geometry.shape family).baseMirrored chunk).toNat)

/-- **The five challenge groups of a family**, in draw order: the cycle mirror draws, $\mu$, the
point $\tau_P$, $\eta$, and the base mirror draws.
`crates/binary-jolt-verifier/src/stages/reduce/ports/batch/draws.rs::family_parameter_groups` -/
def parameterGroups (geometry : Geometry) (family : StraddleFamily) : List Ledger.GroupKind :=
  [.linear (geometry.ports.cycleDrawCount family), .linear (geometry.ports.protects family).toNat,
    .point (geometry.recordBits family), .linear 1, .linear (geometry.ports.baseDrawCount family)]

end BinaryJoltQed.Piop.Reduce.Ports.Epoch1
