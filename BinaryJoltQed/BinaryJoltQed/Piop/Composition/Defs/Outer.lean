import BinaryJoltQed.Piop.Composition.Defs.Arithmetic
import BinaryJoltQed.Piop.Integer.Bridge.Defs.Configured.Bytecode

/-!
# Spartan's outer check on the configured lanes

The native member interpolates the three lane factors separately. It shares the cubic
Sum-check with the sparse checks and, on a multilevel plan, the auxiliary member.

## Main definitions

* `outerNative` reads the routed witness on the same sheets as the slot router.
* `outer` draws the equality point before the joint batching coefficients.
* `slotInput` projects the native point and three values from the host output.

## Main results

The security statements are in `Statements.lean`.
-/

noncomputable section

namespace BinaryJoltQed.Piop.Composition

open Integer.Bridge Interactive Interaction Hosted Router.Slots Protocol Verifier.Transcript
open scoped Interactive.Choreo.ProtocolNotation

/-- The six row bits precede the cycle bits. One residual gives three factor openings.
`crates/binary-jolt-verifier/src/claims/spartan_outer.rs::SpartanOuterSymbolic` -/
abbrev outerShape (logT : ℕ) : NativeShape where
  claimCount := 1
  rounds := 6 + logT
  rounds_pos := Nat.add_pos_left (by decide) _
  degrees _ := 3
  degrees_pos _ := by decide
  valueCount := 3

variable {domain : TraceDomain} {oracles : MachineOracles domain}
  (tables : MachineTables oracles) (load : Bool)

/-- The equality-weighted residual of the native rows. Interpolation takes place before
multiplication, so the prover can evaluate the polynomial away from the Boolean cube.
`crates/binary-jolt-verifier/src/claims/spartan_outer.rs::SpartanOuterSymbolic::output_expression` -/
def outerPolynomial (tau : Fin (6 + domain.logT) → F128) (data : oracles.bundle.Data) :=
  let witness := tables.witness load data
  let extend := fun factor : Fin 64 → Fin (2 ^ domain.logT) → F128 =>
    MvPolynomial.MLE' ((Protocol.SpartanOuter.rowCycleCube (logT := domain.logT) factor) ∘
      finFunctionFinEquiv.symm)
  let equality := MvPolynomial.MLE' (fun index => Protocol.eq tau (Protocol.bits index))
  equality * (extend (Tables.laneA witness) * extend (Tables.laneB Encoding.theta witness) +
    extend (Tables.laneC Encoding.theta witness))

/-- The native terminal uses the three claims that the slot router will check.
`crates/binary-jolt-verifier/src/verifier/outer.rs::verify_outer_stream` -/
def outerNative (tau : Fin (6 + domain.logT) → F128) :
    NativePart oracles.bundle (outerShape domain.logT) where
  summand _ data := boundedPolynomial 3 (outerPolynomial tables load tau data)
  degreeOf_summand_le _ data :=
    degreeOf_boundedPolynomial_le 3 (outerPolynomial tables load tau data)
  values data point :=
    let values := (NativeRouting.configured tables load).factorTriple
      ⟨List.ofFn point, by rw [List.length_ofFn, Nat.add_zero]⟩ data
    ![values.1, values.2.1, values.2.2]
  term point values _ := Protocol.eq tau point * (values 0 * values 1 + values 2)

/-- The zero target precedes the claims of the sparse and auxiliary members.
`crates/binary-jolt-verifier/src/verifier/outer.rs::verify_outer_stream` -/
def outer {shapes : List MemberShape} (members : HostedMembers oracles.bundle shapes)
    (targets : Fin shapes.length → F128)
    (rest : HostOutput (outerShape domain.logT) shapes → Batches oracles.bundle) :
    Batches oracles.bundle :=
  Batches.step (Choreo.challenge (Fin (6 + domain.logT) → F128) fun tau =>
    hostProtocol (outerNative tables load tau) members (Fin.append ![0] targets))
    (PhaseMap.hosted .spartanOuter 2) rest

/-- Read the native tail of the host point even when a longer member sets the window.
`crates/binary-jolt-verifier/src/stages/router/slots/verify.rs::from_upstream` -/
def slotInput {shapes : List MemberShape}
    (output : HostOutput (outerShape domain.logT) shapes) : Input domain :=
  let point := tailPoint (6 + domain.logT) output.1
  let values := output.2.2.1
  ⟨fun index => point (Fin.castAdd domain.logT index), fun index => point (Fin.natAdd 6 index),
    values 0, values 1, values 2⟩

/-- A one-level plan has no auxiliary message. The sparse members then use only the
projection to the original sheets. -/
def projectMembers {bundle extended : OracleBundle} {shapes : List MemberShape}
    (project : bundle.Data → extended.Data) (members : HostedMembers extended shapes) :
    HostedMembers bundle shapes := fun index =>
  ⟨(members index).summand ∘ project, fun data => (members index).degreeOf_summand_le (project data),
    (members index).outputs ∘ project, (members index).expectedFinalClaim⟩

end BinaryJoltQed.Piop.Composition
