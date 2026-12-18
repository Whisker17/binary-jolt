import BinaryJoltQed.Piop.Integer.Defs.Cycle

/-!
# The cycle gather between the slot prefix and record preparation

The member reuses the router's native openings. The only extra outputs are the pushed
weights and the reads of the committed columns.

## Main definitions

* `CycleMemberTermsAgree` identifies the terminal with the gather polynomial.
* `CycleInputOfPending` adds the prefix residual to the native claims.
* `RecordInputOfCycleOutput` identifies the input of record preparation.

## Main results

The corresponding theorems are in `Piop/Integer/Proofs/Cycle.lean`.
-/

namespace BinaryJoltQed.Piop.Integer

open Interactive Hosted Bridge Verifier.Transcript

/-- **The terminal computed from native values and reads is the cycle gather polynomial.**
The router must evaluate the same tables as the bridge at the same word-bit and cycle points.
This permits reconstruction of the destination and position values from the column reads.
`crates/binary-jolt-verifier/src/bitz/bridge/gather.rs::CycleGather::expected_final_claim` -/
def CycleMemberTermsAgree : Prop :=
  ∀ {bundle : OracleBundle} {shape : NativeShape} (native : NativePart bundle shape)
    (view : BridgeView bundle) (plan : CyclePlan view)
    (weights : Fin view.sourceCount → Fin (2 ^ view.logRecords) → Fin (2 ^ wordBits) → F128)
    (pending : PendingCycleClaim view.sourceCount),
    plan.NativeTablesAgree pending native →
      MemberTermsAgree native (singleMember (plan.member weights pending))

/-- **The pending residual gives the cycle member's input.** The native claims must also
be true because the host proves them in the same rounds.
`crates/binary-jolt-verifier/src/bitz/bridge/gather.rs::CycleGather::input_claim` -/
def CycleInputOfPending : Prop :=
  ∀ {bundle : OracleBundle} {shape : NativeShape} (native : NativePart bundle shape)
    (view : BridgeView bundle) (plan : CyclePlan view)
    (weights : Fin view.sourceCount → Fin (2 ^ view.logRecords) → Fin (2 ^ wordBits) → F128)
    (pending : PendingCycleClaim view.sourceCount) (data : bundle.Data)
    (nativeClaims : Fin shape.claimCount → F128),
    (pending, data) ∈ pendingLanguage view weights →
    (∀ claim, nativeClaims claim = cubeSum (native.summand claim data)) →
    (Fin.append nativeClaims ![pending.residual], data) ∈
      hostInputLanguage native (singleMember (plan.member weights pending))

/-- **True cycle outputs give true record inputs at the native cycle point.** The native
tables supply the advice selector. Coverage accounts for it entirely with M pointers.
The digit and certificate premises identify the pointer evaluations that record preparation
uses. The weights must vanish off the live ranks because only live pointers contribute.
`crates/binary-jolt-verifier/src/bitz/bridge/coverage.rs::RegisteredCoverage::prepare` -/
def RecordInputOfCycleOutput : Prop :=
  ∀ {bundle : OracleBundle} {shape : NativeShape} (native : NativePart bundle shape)
    (view : BridgeView bundle) (plan : CyclePlan view)
    (weights : Fin view.sourceCount → Fin (2 ^ view.logRecords) → Fin (2 ^ wordBits) → F128)
    (pending : PendingCycleClaim view.sourceCount) (certificate : PointerCertificateView view)
    (output : HostOutput shape [plan.shape]) (data : bundle.Data),
    plan.NativeTablesAgree pending native →
    (output, data) ∈ hostOutputLanguage native (singleMember (plan.member weights pending)) →
    (∀ cycle, liveCountTable view data cycle = view.adviceTable data cycle) →
    (∀ index, WeightsOnLive view.live (weights index)) →
    let cyclePoint := tailPoint view.logT output.1
    DigitsMatchPointer certificate data cyclePoint →
    PointerCertified certificate data cyclePoint →
    (plan.recordInput output, data) ∈ recordPreparationInputLanguage view certificate weights
      pending.bitPoint cyclePoint plan.reads.get

end BinaryJoltQed.Piop.Integer
