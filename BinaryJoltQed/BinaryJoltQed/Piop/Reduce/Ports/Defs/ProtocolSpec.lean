import BinaryJoltQed.Piop.Ledger.Defs
import BinaryJoltQed.Piop.Reduce.Ports.Defs.Records

/-!
# The parameter draws of the port reductions

Before the hosted batch runs the port members, the verifier draws each occupied family's late
parameters in one phase, in key order (`StraddleLoad`, then `StraddleStore`): the $F - 1$
GroupFlags folds $\gamma$, the cycle mirror pairs $(\beta, \beta'')$, the protection weight $\mu$
of a protected writer, the record point $\tau_P$, the bound weight $\eta$ of the one port, and the
base mirror pairs. This file fixes the layout of these draws as one challenge vector, decodes it
into each family's parameters, and gives the round-by-round error that the grinding ledger
charges to the phase.

## Main definitions

* `familyDrawCount`, `familyOffset`, `parameterCount`, `ParameterDraws`: the draw vector.
* `FamilyParameters`, `familyParameters`: the parameters of one family.
* `parameterProtocolSpec`: the challenge of a nonempty phase.
* `familyParameterGroups`, `parameterLoss`, `parameterRbrError`: the ledger error of the phase.

## Main results

See `BinaryJoltQed.Piop.Reduce.Ports.Statements`.
-/

noncomputable section

namespace BinaryJoltQed.Piop.Reduce.Ports

open scoped ENNReal
open Interactive Interaction PFunctor FreeM Verifier.Transcript

/-- The number of cycle mirror draws of a family. -/
def PortGeometry.cycleDrawCount (geometry : PortGeometry) (family : StraddleFamily) : ℕ :=
  mirrorDrawCount (geometry.shape family).cycleMirrored

/-- The number of base mirror draws of a family. -/
def PortGeometry.baseDrawCount (geometry : PortGeometry) (family : StraddleFamily) : ℕ :=
  mirrorDrawCount (geometry.shape family).baseMirrored

/-- The position of the protection weight $\mu$ in a family's draws: after the $F - 1$ folds
and the cycle mirror draws. -/
def PortGeometry.protectionStart (geometry : PortGeometry) (family : StraddleFamily) : ℕ :=
  (family.flagCount - 1) + geometry.cycleDrawCount family

/-- The position of the record point $\tau_P$ in a family's draws. -/
def PortGeometry.recordPointStart (geometry : PortGeometry) (family : StraddleFamily) : ℕ :=
  geometry.protectionStart family + (geometry.protects family).toNat

/-- The position of the base mirror draws in a family's draws: after $\tau_P$ and $\eta$. -/
def PortGeometry.baseMirrorStart (geometry : PortGeometry) (family : StraddleFamily) : ℕ :=
  geometry.recordPointStart family + geometry.recordBits family + 1

/-- **The number of draws of one family**: $F - 1$ folds, the cycle mirror draws, $\mu$ for a
protected writer, the $m$ coordinates of $\tau_P$, one $\eta$ for the one port, and the base
mirror draws.
`crates/binary-jolt-verifier/src/stages/reduce/ports/batch/draws.rs::draw_parameters` -/
def PortGeometry.familyDrawCount (geometry : PortGeometry) (family : StraddleFamily) : ℕ :=
  geometry.baseMirrorStart family + geometry.baseDrawCount family

/-- The position of a family's first draw: the load family's draws come first when it is
occupied. -/
def PortGeometry.familyOffset (geometry : PortGeometry) : StraddleFamily → ℕ
  | StraddleFamily.load => 0
  | StraddleFamily.store =>
    if geometry.occupied StraddleFamily.load then geometry.familyDrawCount StraddleFamily.load
    else 0

-- NOTE: Rust also absorbs the `ReducePorts` tag and grinds once before these draws
-- (`batch/draws.rs::draw_parameters`); Fiat-Shamir and grinding are out of scope, so a nonempty
-- phase is one uniform challenge vector. An empty plan has no protocol moves.
/-- The number of draws of the phase, over the occupied families. -/
def parameterCount (geometry : PortGeometry) : ℕ :=
  ((occupiedFamilies geometry).map geometry.familyDrawCount).sum

/-- **The parameter draws** of the phase as one vector, the families in key order. -/
abbrev ParameterDraws (geometry : PortGeometry) : Type :=
  Fin (parameterCount geometry) → F128

/-- The draw at position `index`, and `0` past the end (never read for an occupied family). -/
def drawAt {geometry : PortGeometry} (draws : ParameterDraws geometry) (index : ℕ) : F128 :=
  if hIndex : index < parameterCount geometry then draws ⟨index, hIndex⟩ else 0

/-- **The late parameters of one family**, in draw order.
`crates/binary-jolt-verifier/src/stages/reduce/ports/batch/draws.rs::FamilyDraws` -/
structure FamilyParameters (geometry : PortGeometry) (family : StraddleFamily) where
  /-- The GroupFlags folds $\gamma_0, \ldots, \gamma_{F-2}$. -/
  groupFold : Fin (family.flagCount - 1) → F128
  /-- The mirror weight $\beta_u$ of each certified cycle digit. -/
  cycleMirror : {chunk // (geometry.shape family).cycleMirrored chunk = true} → F128
  /-- The padding weight $\beta''_u$ of each cycle digit. -/
  cyclePadding : Fin (geometry.shape family).cycleChunks → F128
  /-- The protection weight $\mu$, drawn for a protected writer only. -/
  protectionWeight : Option F128
  /-- The record point $\tau_P$. -/
  recordPoint : Fin (geometry.recordBits family) → F128
  /-- The bound weight $\eta$ of the family's one port. -/
  boundWeight : F128
  /-- The mirror weight $\beta_u$ of each certified base digit. -/
  baseMirror : {chunk // (geometry.shape family).baseMirrored chunk = true} → F128
  /-- The padding weight $\beta''_u$ of each base digit. -/
  basePadding : Fin (geometry.shape family).baseChunks → F128

-- NOTE: Rust draws $\mu'$ after $\mu$ when the family has an increment residual.
-- No straddle family has one (`FamilyLowering::increment_residual`), so $\mu'$ is never drawn here.
-- `crates/binary-jolt-verifier/src/stages/reduce/ports/members.rs::PortFamily::parameters`
/-- **The parameters of a family** read from the draw vector at the family's offset.
`crates/binary-jolt-verifier/src/stages/reduce/ports/batch/draws.rs::draw_parameters` -/
def familyParameters (geometry : PortGeometry) (draws : ParameterDraws geometry)
    (family : StraddleFamily) : FamilyParameters geometry family where
  groupFold fold := drawAt draws (geometry.familyOffset family + fold)
  cycleMirror chunk := drawAt draws (geometry.familyOffset family + (family.flagCount - 1) +
    chunkStart (geometry.shape family).cycleMirrored chunk.1)
  cyclePadding chunk := drawAt draws (geometry.familyOffset family + (family.flagCount - 1) +
    chunkStart (geometry.shape family).cycleMirrored chunk +
    ((geometry.shape family).cycleMirrored chunk).toNat)
  protectionWeight := if geometry.protects family then
    some (drawAt draws (geometry.familyOffset family + geometry.protectionStart family))
    else none
  recordPoint coordinate :=
    drawAt draws (geometry.familyOffset family + geometry.recordPointStart family + coordinate)
  boundWeight := drawAt draws (geometry.familyOffset family + geometry.recordPointStart family +
    geometry.recordBits family)
  baseMirror chunk := drawAt draws (geometry.familyOffset family + geometry.baseMirrorStart family +
    chunkStart (geometry.shape family).baseMirrored chunk.1)
  basePadding chunk := drawAt draws (geometry.familyOffset family +
    geometry.baseMirrorStart family + chunkStart (geometry.shape family).baseMirrored chunk +
    ((geometry.shape family).baseMirrored chunk).toNat)

/-- The verifier skips the whole phase when the plan is empty. Otherwise the only move is
a single challenge containing the draws of all occupied families.
`crates/binary-jolt-verifier/src/stages/reduce/ports/batch/pipeline.rs::prepare_ports` -/
def parameterProtocolSpec (geometry : PortGeometry) : OracleProtocolSpec :=
  if (occupiedFamilies geometry).isEmpty then OracleProtocolSpec.done
  else OracleProtocolSpec.challenge (ParameterDraws geometry) OracleProtocolSpec.done

/-- The empty protocol has no challenges. The nonempty protocol draws a uniform vector. -/
instance parameterUniform (geometry : PortGeometry) :
    Choreo.HasUniformChallenges (parameterProtocolSpec geometry) := by
  unfold parameterProtocolSpec
  split <;> infer_instance

/-- The six groups of one family, in draw order. The ledger drops empty groups before it
adds the losses for that family.
`crates/binary-jolt-verifier/src/stages/reduce/ports/batch/draws.rs::family_parameter_groups` -/
def familyParameterGroups (geometry : PortGeometry) (family : StraddleFamily) :
    List Ledger.GroupKind :=
  [.linear (family.flagCount - 1), .linear (geometry.cycleDrawCount family),
    .linear (geometry.protects family).toNat, .point (geometry.recordBits family),
    .linear 1, .linear (geometry.baseDrawCount family)]

/-- A nonempty phase loses the largest family loss. An omitted phase costs nothing.
`crates/binary-jolt-verifier/src/grinding/phase.rs::loss` -/
def parameterLoss (geometry : PortGeometry) : ℕ :=
  let families := occupiedFamilies geometry
  if families.isEmpty then 0
  else Ledger.phaseLoss (Ledger.parameterGroups (families.map (familyParameterGroups geometry)))

/-- Each challenge node costs the phase loss divided by the field size. The domain is empty
when the verifier skips the phase. -/
def parameterRbrError (geometry : PortGeometry) :
    ChallengeNode oracleRoles (parameterProtocolSpec geometry) → ℝ≥0∞ :=
  fun _ => Ledger.nodeError (parameterLoss geometry)

end BinaryJoltQed.Piop.Reduce.Ports
