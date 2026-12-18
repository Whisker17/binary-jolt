import BinaryJoltQed.Piop.Ledger.Defs
import BinaryJoltQed.Piop.Reduce.Ports.Defs.Members

/-!
# The lane degree of the hosted port members

A straddling access reads two RAM words. The lane bit selects one of them. Only the lowest
digit of the base address depends on this bit, even for a multidigit address. The
host can therefore use a tighter bound on the same Sum-check polynomial.

## Main definitions

* `SelectedPortReads`: the dimensions and product lengths of the selected reads.
* `scopedPortShape`, `scopedPortClaims`: the port members with the lane degree bound.

## Main results

`Piop/Ledger/Statements/Ports.lean` states the bound and agreement with the bytecode batch.
-/

noncomputable section

namespace BinaryJoltQed.Piop.Ledger

open Interactive Verifier.Transcript
open BinaryJoltQed.Piop.Hosted (MemberShape)
open BinaryJoltQed.Piop.Reduce.Ports

/-- The public dimensions and product lengths that determine the port degrees. Each positive
capacity $B$ selects a family with $\lceil\log_2 B\rceil$ record rounds, including zero
rounds for a singleton. For a base of $d$ digits the shift by
one lane has $d$ paths ending without overflow, each with one factor per digit. The bound
check has one product, a carry from the lowest digit through all higher digits.
`crates/binary-jolt-verifier/src/stages/link/pointer/shifted.rs::PointerFactorPlan::new`,
`crates/binary-jolt-verifier/src/stages/link/pointer/scalar.rs::ScalarPlan::carry_factors` -/
def SelectedPortReads (shape : Spec.Shape) (geometry : PortGeometry)
    (reads : (family : StraddleFamily) → PointerReads geometry family) : Prop :=
  geometry.logCycles = shape.logT ∧ geometry.logRamWords = shape.logKRam.toNat ∧
  (occupiedFamilies geometry).map (fun family => (family, geometry.recordBits family)) =
    (occupiedStraddles shape).map (fun entry => (entry.1.port, entry.2)) ∧
  ∀ family ∈ occupiedFamilies geometry,
    let digits := (geometry.shape family).baseChunks
    geometry.cycleChunks family = (Spec.straddleWidths geometry.logCycles).length ∧
    digits = (Spec.straddleWidths geometry.logRamWords).length ∧
    0 < digits ∧ (reads family).headTermCount = digits ∧
    (∀ term, (reads family).headFactorCount term = digits) ∧
    (reads family).carryProductCount = 1 ∧
    ∀ product, (reads family).carryFactorCount product = digits

/-- Only a window with one more variable than the record point has a lane. Its first
round has degree at most two. This retains the linear link weight and leaves every
record round unchanged, including the first round of a record-only window.
`crates/binary-jolt-verifier/src/stages/link/record.rs::RecordCheck::scoped_degrees` -/
def scopedPortShape (recordBits : ℕ) (member : MemberShape) : MemberShape :=
  let degree := fun round : Fin member.windowLength =>
    if member.windowLength = recordBits + 1 ∧ round.val = 0 ∧ 2 < member.degrees round then
      (⟨2, Nat.succ_pos 1⟩ : ℕ+)
    else ⟨member.degrees round, member.degrees_pos round⟩
  { member with
    degrees := fun round => (degree round).val
    degrees_pos := fun round => (degree round).property }

variable {oracle : OracleBundle}

/-- The degree bounds of a family member before it is assigned an output block.
The output count and deferral flag do not affect the round degrees. -/
def scopedPortDegrees {geometry : PortGeometry} {family : StraddleFamily}
    (member : PortMember oracle geometry family) : Fin member.windowLength → ℕ :=
  (scopedPortShape (geometry.recordBits family)
    ⟨member.windowLength, member.degrees, member.positive, 0, false⟩).degrees

/-- Each of the original family summands respects its tighter degree bound on every
oracle table. This is the proof the host needs to use the narrower round polynomial. -/
def PortDegreesRespected (geometry : PortGeometry)
    (reads : (family : StraddleFamily) → PointerReads geometry family)
    (view : oracle.Data → PortTables geometry) (input : PortInput geometry)
    (draws : ParameterDraws geometry) : Prop :=
  ∀ family ∈ occupiedFamilies geometry,
    ∀ claim ∈ familyMemberClaims (O := oracle) geometry family (reads family) view input
        (familyParameters geometry draws family),
      ∀ data round, (claim.1.summand data).degreeOf round ≤ scopedPortDegrees claim.1 round

/-- The hosted port members with their original summands, output claims, terminal checks
and targets. The first member of each occupied family carries its shared endpoint.
`crates/binary-jolt-verifier/src/stages/reduce/ports/batch/carrier.rs::FamilyEnd::at`,
`crates/binary-jolt-verifier/src/stages/reduce/ports/builder.rs::Builder::finish` -/
def scopedPortClaims (geometry : PortGeometry)
    (reads : (family : StraddleFamily) → PointerReads geometry family)
    (view : oracle.Data → PortTables geometry) (input : PortInput geometry)
    (draws : ParameterDraws geometry)
    (hDegrees : PortDegreesRespected (oracle := oracle) geometry reads view input draws) :
    List (HostedClaim oracle) :=
  (occupiedFamilies geometry).attach.flatMap fun family =>
    let parameters := familyParameters geometry draws family.val
    let first := familyPosition (O := oracle) geometry reads view input draws 0 family.val
    (familyMemberClaims (O := oracle) geometry family.val (reads family.val) view input
      parameters).attach.zipIdx.map fun entry =>
        let claim := hostedClaim (O := oracle) view input parameters first entry.2 entry.1.val
        ⟨scopedPortShape (geometry.recordBits family.val) claim.shape, {
          summand := claim.member.summand
          degreeOf_summand_le :=
            hDegrees family.val family.property entry.1.val entry.1.property
          outputs := claim.member.outputs
          expectedFinalClaim := claim.member.expectedFinalClaim }, claim.target⟩

end BinaryJoltQed.Piop.Ledger
