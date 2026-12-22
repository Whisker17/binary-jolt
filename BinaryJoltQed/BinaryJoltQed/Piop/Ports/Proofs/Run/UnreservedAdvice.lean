import BinaryJoltQed.Piop.Composition.Defs.Memory.Hosted
import BinaryJoltQed.Piop.Hosted.Proofs.Batch
import BinaryJoltQed.Piop.Memory.Bytecode.Proofs.Configured
import BinaryJoltQed.Piop.Memory.Bytecode.Proofs.Hosted
import BinaryJoltQed.Piop.Ports.Proofs.Run.BridgeReplay

/-!
# Advice on the unreserved epoch-1 branch

Without an M pointer there is no count contribution and the router omits its Advice
opening. With M enabled the bytecode consumer still has a coefficient. Its equation
binds the missing claim's zero value to the selector fetched from the original sheets.
The extraction uses identities over the draws, so it leaves the probabilistic reduction
from the sampled verifier checks to those identities upstream.
-/

namespace BinaryJoltQed.Constraints.Run.Epoch1

open Interactive Matrix
open BinaryJoltQed.Piop (BitTable fieldTable)
open BinaryJoltQed.Piop.Composition (NativeRows nativeConfiguration nativeContext native_rows)
open BinaryJoltQed.Piop.Composition.Epoch1
open BinaryJoltQed.Piop.Hosted
open BinaryJoltQed.Piop.Integer.Bridge (JoinHost)
open BinaryJoltQed.Piop.Memory.Bytecode
open BinaryJoltQed.Piop.Reduce.Ports (HostedClaim batchTargets claimShapes)
open BinaryJoltQed.Piop.Reduce.Ports.Epoch1 (Geometry Draws hostMembers hostTargets
  hostClaims hostClaims_shapes placedRows)
open BinaryJoltQed.Spec (Instance Shape)
open BinaryJoltQed.Spec.Epoch1 (PlacedHeader)
open BinaryJoltQed.Verifier (Admitted)
open BinaryJoltQed.Verifier.Transcript (F128)
open private rowSum_fetch mle_bits from BinaryJoltQed.Piop.Memory.Bytecode.Proofs.Language

/-- Reindexing the port suffix leaves the native targets in their original positions. -/
private theorem nativePrefix {O : OracleBundle} {s : NativeShape} {shapes : List MemberShape}
    (claims : List (HostedClaim O)) (same : claimShapes claims = shapes)
    (targets : Fin s.claimCount → F128) (i : Fin s.claimCount) :
    (same ▸ batchTargets (shape := s) targets claims :
      Fin (s.claimCount + shapes.length) → F128) (Fin.castAdd shapes.length i) = targets i := by
  subst shapes
  exact Fin.append_left targets (Piop.Reduce.Ports.claimTargets claims) i

/-- A unit weight isolates a native claim even when crossing members share its rounds. -/
private theorem nativeSum {O : OracleBundle} {s : NativeShape} {shapes : List MemberShape}
    (native : NativePart O s) (members : HostedMembers O shapes) (data : O.Data)
    (targets : Fin (s.claimCount + shapes.length) → F128)
    (identity : ∀ weights, weights ⬝ᵥ targets =
      cubeSum (hostPolynomial native members weights data)) (i : Fin s.claimCount) :
    targets (Fin.castAdd shapes.length i) = cubeSum (native.summand i data) := by
  have h := identity (Pi.single (Fin.castAdd shapes.length i) 1)
  rw [hostTarget] at h
  simpa only [single_dotProduct, one_mul, trueClaims, Fin.addCases_left] using h

private theorem omitted {present : Bool} (claim : AddedClaim present) (off : present = false) :
    claim.value = 0 := by
  subst present
  rfl

/-- Separate the Advice coefficient from the other bytecode coefficients. The public
row pairing is the multilinear extension of the fetched selector at the router point.
`crates/binary-jolt-verifier/src/claims/bytecode_read.rs::BytecodeReadAddressSymbolic::input_expression` -/
private theorem adviceAt {a : Admitted} (native : NativeConfiguration a) (occ : Occupancy)
    (record : ConfiguredInput a native occ) (trace : BitTable a)
    (enabled : native.configuration.adv = true) (absent : occ.advice = false)
    (identity : ConfiguredReadAddressIdentity a native occ record trace) :
    Protocol.EvalContext.mleAt record.base.points.r₃
      (Protocol.Tables.fetch a.widths (fieldTable trace) (adviceRowTable native)) = 0 := by
  have fetched := (configured_added_claims_fetched a native occ record trace identity).1 enabled
  have zero := omitted record.adviceClaim (by simp [advicePresent, absent])
  exact (rowSum_fetch record.base.points trace .router (adviceRowTable native)).symm.trans
    (fetched.symm.trans zero)

/-- Supply the enabled, unreserved premise of `bridgeReplay_of_liveTables`. The cycle
and memory outputs may vary with the cycle point. For each bytecode draw the host
identity uses the actual port targets with an empty list of preceding record claims.
The program, source and original commitment stay fixed across all points.
`crates/binary-jolt-verifier/src/stages/memory/bytecode/verify.rs::from_upstream`
`crates/binary-jolt-verifier/src/bitz/bridge/coverage.rs::check_coverage` -/
theorem unreservedAdvice_of_host {shape : Shape} (inst : Instance shape)
    (frame : PlacedHeader) (sheets : frame.Sheets) (time : frame.logT = shape.logT)
    (widths : frame.widths = inst.admitted.widths)
    (absent : frame.placement.integer.isSome = false) :
    let a := nativeContext inst
    let dim := time.trans (native_rows inst).1.symm
    let chunks := widths.trans (native_rows inst).2.1.symm
    let ram : frame.logKRam = a.logKRam :=
      frame.admitted.2.1.2.2.1.symm.trans (congrArg Protocol.Tables.logKRam chunks)
    let placement := Original.placement frame a dim ram chunks
    ∀ {host : JoinHost a (Original.oracles frame a dim)}
      (source : CycleSource host placement), NativeRows inst source.native →
    (∀ point : Fin a.logT → F128,
      ∃ (cycle : CycleResult host source.links placement)
        (claims : MemoryClaims (geometry := portGeometry frame) source.native
          (Original.table frame a) ((Crossings.fromRouter cycle.after).sources source.records)),
        cycle.after.output.point = point ∧
        ∀ coefficients : source.AddressCoefficients, ∃ draws : Draws (.ofPlaced frame),
          let view := fun data : frame.Sheets => placedRows frame (placement.bit data)
          let input := cycle.ports source.records claims
          let members := hostMembers (O := Original.bundle frame) (.ofPlaced frame)
            view input draws []
          let targets := hostTargets (O := Original.bundle frame) (shape := addressShape a)
            (.ofPlaced frame) view input draws [] (fun _ =>
              configuredInputClaim a source.native (bytecodeOccupancy frame)
                (source.bytecode cycle claims) coefficients)
          ∀ weights, weights ⬝ᵥ targets =
            cubeSum (hostPolynomial (source.addressPart cycle claims coefficients)
              members weights sheets)) →
    let B := fun j : Fin (2 ^ shape.logT) =>
      sheets ⟨0, Nat.two_pow_pos _⟩ (Fin.cast (congrArg (2 ^ ·) time.symm) j)
    let trace : BitTable (nativeContext inst) := fun j =>
      B (Fin.cast (congrArg (2 ^ ·) (native_rows inst).1) j)
    shape.configuration.m = true → ∀ j,
      Protocol.Tables.fetch (nativeContext inst).widths (fieldTable trace)
        (adviceRowTable (nativeConfiguration inst)) j = 0 := by
  intro a dim chunks ram placement host source native identities B trace enabled
  have adv : source.native.configuration.adv = true := by
    simp only [native.2.2.1, Bytecode.Configuration.adv_eq, enabled, Bool.true_or]
  have vanish (point : Fin a.logT → F128) :
      Protocol.EvalContext.mleAt point (Protocol.Tables.fetch a.widths
        (fieldTable (source.trace sheets)) (adviceRowTable source.native)) = 0 := by
    obtain ⟨cycle, claims, atPoint, sums⟩ := identities point
    have identity : ConfiguredReadAddressIdentity a source.native (bytecodeOccupancy frame)
        (source.bytecode cycle claims) (source.trace sheets) := by
      apply (bytecode_native_input_iff a (Original.bundle frame) source.trace source.native
        (bytecodeOccupancy frame) (source.bytecode cycle claims) sheets).mpr
      intro coefficients
      obtain ⟨draws, joint⟩ := sums coefficients
      let view := fun data : frame.Sheets => placedRows frame (placement.bit data)
      let input := cycle.ports source.records claims
      let targets := fun _ : Fin 1 => configuredInputClaim a source.native (bytecodeOccupancy frame)
        (source.bytecode cycle claims) coefficients
      have firstTarget := nativePrefix (s := addressShape a)
        (hostClaims (O := Original.bundle frame) (.ofPlaced frame) view input draws [])
        (hostClaims_shapes (O := Original.bundle frame) (.ofPlaced frame) view input draws [])
        targets (0 : Fin 1)
      exact firstTarget.symm.trans (nativeSum (source.addressPart cycle claims coefficients)
        (hostMembers (O := Original.bundle frame) (.ofPlaced frame) view input draws []) sheets
        (hostTargets (O := Original.bundle frame) (shape := addressShape a)
          (.ofPlaced frame) view input draws [] targets) joint (0 : Fin 1))
    have zero := adviceAt source.native (bytecodeOccupancy frame) (source.bytecode cycle claims)
      (source.trace sheets) adv absent identity
    rw [source.bytecode_cycle cycle claims, atPoint] at zero
    exact zero
  have same : source.trace sheets = trace :=
    Original.trace_eq frame a dim ram chunks source sheets
  have pub : source.native.pub = (nativeConfiguration inst).pub :=
    eq_of_heq (native.2.2.2.1.trans (native_rows inst).2.2.2.1.symm)
  have cfg : source.native.configuration = (nativeConfiguration inst).configuration :=
    native.2.2.1.trans (native_rows inst).2.2.1.symm
  have table : adviceRowTable source.native = adviceRowTable (nativeConfiguration inst) := by
    funext k
    have variant : rowVariant source.native k = rowVariant (nativeConfiguration inst) k := by
      unfold rowVariant
      rw [pub, cfg]
    exact congrArg (fun v : Option Bytecode.Variant =>
      (Protocol.Tables.ofBool (decide (v = some .ADVICE)) : F128)) variant
  intro j
  have zero := vanish (Protocol.bits j)
  rw [mle_bits, same, table] at zero
  exact zero

end BinaryJoltQed.Constraints.Run.Epoch1
