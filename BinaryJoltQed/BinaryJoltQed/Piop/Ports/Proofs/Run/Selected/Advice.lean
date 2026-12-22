import BinaryJoltQed.Piop.Composition.Proofs.Reduction.SelectedNative
import BinaryJoltQed.Piop.Ports.Proofs.Run.UnreservedAdvice

/-!
# Unreserved Advice on the selected original sheets

The native plan fixes the reader, crossing registrations and absence of an M
reservation before the cycle point varies. The address host uses the same datum
at every point. Its native claim remains first even with occupied crossing ports.
-/

namespace BinaryJoltQed.Constraints.Run.Epoch1

open Matrix
open BinaryJoltQed.Piop (BitTable fieldTable)
open BinaryJoltQed.Piop.Composition.Epoch1
open BinaryJoltQed.Piop.Hosted
open BinaryJoltQed.Piop.Memory.Bytecode
open BinaryJoltQed.Piop.Reduce.Ports.Epoch1 (Draws hostClaims hostClaims_shapes hostMembers
  hostTargets placedRows)
open BinaryJoltQed.Protocol.Tables (PublicRows)
open BinaryJoltQed.Spec.Epoch1 (PlacedHeader)
open BinaryJoltQed.Verifier (Admitted LayoutFacts)
open BinaryJoltQed.Verifier.Transcript (F128)
open private nativePrefix nativeSum adviceAt from BinaryJoltQed.Piop.Ports.Proofs.Run.UnreservedAdvice
open private mle_bits from BinaryJoltQed.Piop.Memory.Bytecode.Proofs.Language

/-- For a plan from `selected_native`, the result supplies the body of the unreserved
branch of `decodedReplay_of_checks` with witnesses `a`, `plan.program` and `ht.symm`.
The enabled consumer retains its coefficient although its producer is omitted.
The universal host identities are required upstream of this Boolean specialization.
`crates/binary-jolt-verifier/src/claims/bytecode_read.rs::BytecodeConsumer::present`
`crates/binary-jolt-verifier/src/claims/bytecode_read.rs::BytecodeConsumer::producer`
`crates/binary-jolt-verifier/src/stages/memory/bytecode/verify.rs::from_upstream` -/
theorem unreservedAdviceAtSelected {cfg : Bytecode.Configuration}
    (f : PlacedHeader) (b : Spec.BaseAdmitted cfg)
    (layout : LayoutFacts b.logKBytecode b.logKRam f.widths)
    {a : Admitted} {ht : f.logT = a.logT} {hr : f.logKRam = a.logKRam}
    {hw : f.widths = a.widths}
    (plan : Native (Original.oracles f a ht) (Original.placement f a ht hr hw))
    (pub : HEq plan.program.pub b.pub) (data : f.Sheets)
    (enabled : f.registration.configuration.m = true) :
    let placed := Original.placement f a ht hr hw
    let source := plan.source
    (∀ point : Fin a.logT → F128,
      ∃ (cycle : CycleResult plan.host source.links placed)
        (claims : MemoryClaims (geometry := portGeometry f) source.native
          (Original.table f a) ((Crossings.fromRouter cycle.after).sources source.records)),
        cycle.after.output.point = point ∧
        ∀ coefficients : source.AddressCoefficients, ∃ draws : Draws (.ofPlaced f),
          let view := fun d : f.Sheets => placedRows f (placed.bit d)
          let input := cycle.ports source.records claims
          let members := hostMembers (O := Original.bundle f) (.ofPlaced f) view input draws []
          let targets := hostTargets (O := Original.bundle f) (shape := addressShape a)
            (.ofPlaced f) view input draws [] (fun _ =>
              configuredInputClaim a source.native (bytecodeOccupancy f)
                (source.bytecode cycle claims) coefficients)
          ∀ weights, weights ⬝ᵥ targets =
            cubeSum (hostPolynomial (source.addressPart cycle claims coefficients)
              members weights data)) →
    let P := cast (congrArg₂ PublicRows layout.2.2.1.symm layout.2.2.2.symm) b.pub
    let B := data ⟨0, Nat.two_pow_pos _⟩
    let trace : BitTable a := fun j => B (Fin.cast (congrArg (2 ^ ·) ht.symm) j)
    a.widths = f.widths ∧ plan.program.configuration = f.registration.configuration ∧
      HEq plan.program.pub P ∧
      ∀ j, Protocol.Tables.fetch a.widths (fieldTable trace) (adviceRowTable plan.program) j = 0 := by
  intro placed source identities P B trace
  have rows : HEq P b.pub := cast_heq (congrArg₂ PublicRows layout.2.2.1.symm layout.2.2.2.symm) b.pub
  refine ⟨hw.symm, plan.configuration, pub.trans rows.symm, ?_⟩
  intro j
  have config : source.native.configuration = f.registration.configuration := plan.configuration
  have adv : source.native.configuration.adv = true := by
    simp only [config, Bytecode.Configuration.adv_eq, enabled, Bool.true_or]
  have absent : (bytecodeOccupancy f).advice = false := plan.absent
  obtain ⟨cycle, claims, atPoint, sums⟩ := identities (Protocol.bits j)
  have identity : ConfiguredReadAddressIdentity a source.native (bytecodeOccupancy f)
      (source.bytecode cycle claims) (source.trace data) := by
    apply (bytecode_native_input_iff a (Original.bundle f) source.trace source.native
      (bytecodeOccupancy f) (source.bytecode cycle claims) data).mpr
    intro coefficients
    obtain ⟨draws, joint⟩ := sums coefficients
    let view := fun d : f.Sheets => placedRows f (placed.bit d)
    let input := cycle.ports source.records claims
    let targets := fun _ : Fin 1 => configuredInputClaim a source.native (bytecodeOccupancy f)
      (source.bytecode cycle claims) coefficients
    have first := nativePrefix (s := addressShape a)
      (hostClaims (O := Original.bundle f) (.ofPlaced f) view input draws [])
      (hostClaims_shapes (O := Original.bundle f) (.ofPlaced f) view input draws [])
      targets (0 : Fin 1)
    exact first.symm.trans (nativeSum (source.addressPart cycle claims coefficients)
      (hostMembers (O := Original.bundle f) (.ofPlaced f) view input draws []) data
      (hostTargets (O := Original.bundle f) (shape := addressShape a)
        (.ofPlaced f) view input draws [] targets) joint (0 : Fin 1))
  have zero := adviceAt source.native (bytecodeOccupancy f) (source.bytecode cycle claims)
    (source.trace data) adv absent identity
  have same : source.trace data = trace := Original.trace_eq f a ht hr hw source data
  rw [source.bytecode_cycle cycle claims, atPoint, mle_bits, same] at zero
  exact zero

end BinaryJoltQed.Constraints.Run.Epoch1
