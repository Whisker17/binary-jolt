import BinaryJoltQed.Piop.Integer.Bridge.Defs.Records

/-!
# The shared challenge of record preparation

The verifier checks the coverage contribution before drawing the pointer certificate and
the column-read coefficients. No prover message separates these draws. Rust gives the
whole vector one entry in the soundness ledger.

## Main definitions

* `sharedRecordProtocolSpec` puts the certificate first and the read coefficients last.
* `sharedRecordRbrError` charges the vector once.
* `AffineMirrorResidual` bounds the degree in the mirror coefficients at every record.

## Main results

The security statements are in `Piop/Ledger/Statements/Records.lean`.
-/

noncomputable section

namespace BinaryJoltQed.Piop.Ledger

open scoped ENNReal
open Interactive Interaction Verifier.Transcript Integer.Bridge

variable {oracle : OracleBundle}

/-- The prover sends the coverage contribution. The verifier draws one vector with a
coordinate for each pointer draw and each column read, in that order.
`crates/binary-jolt-verifier/src/grinding/coverage/bitz.rs::rows` -/
abbrev sharedRecordProtocolSpec (view : BridgeView oracle)
    (certificate : PointerCertificateView view) (readCount : ℕ) : OracleProtocolSpec :=
  OracleProtocolSpec.message F128 fun _ =>
    OracleProtocolSpec.challenge (Fin (pointerDrawCount view certificate + readCount) → F128)
      OracleProtocolSpec.done

/-- The verifier tests two identities at the same challenge. A false pointer identity
costs at most $(m + 3)/|F|$ for $m$ record bits. A false column identity costs at most
$1/|F|$. Both must pass, so the larger bound covers either false identity.
`crates/binary-jolt-verifier/src/grinding/coverage/bitz.rs::rows` -/
def sharedRecordRbrError (view : BridgeView oracle) (certificate : PointerCertificateView view)
    (readCount : ℕ) :
    ChallengeNode oracleRoles (sharedRecordProtocolSpec view certificate readCount) → ℝ≥0∞ :=
  fun _ => ((view.logRecords + 3 : ℕ) : ℝ≥0∞) / (Fintype.card F128 : ℝ≥0∞)

/-- At each record, the mirror and padding residual is affine in the verifier's weights.
The degree bound on `PointerCertificateView` concerns the reads. Soundness of the shared
draw also needs this bound in the weights, with the pointer bits and live mask fixed.
`crates/binary-jolt-verifier/src/stages/link/pointer.rs::mirror_summand` -/
def AffineMirrorResidual {view : BridgeView oracle} (certificate : PointerCertificateView view)
    (cyclePoint : Fin view.logT → F128) : Prop :=
  ∀ (data : oracle.Data) (record : Fin (2 ^ view.logRecords)),
    ∃ (constant : F128) (coefficients : Fin certificate.mirrorCount → F128),
      ∀ weights, pointerResidual certificate data cyclePoint weights record =
        constant + ∑ index, coefficients index * weights index

end BinaryJoltQed.Piop.Ledger
