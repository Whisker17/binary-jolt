import ArkLib.ProofSystem.Batching.Claims
import BinaryJoltQed.Piop.Hosted.Defs.Summand

/-!
# Message and challenge types and soundness errors of a host batch and of the prefix

A host batch draws one coefficient for each native claim and each hosted member, runs its rounds
with the degree schedule, and then receives the native values and each member's output claims.
When the second router batch has gathers, the prefix rounds host them with the native summand.
The prover then sends the native part's claim at the prefix point. The remaining native rounds
test that claim and the prover sends the native values.

Everything here depends only on the shapes of the parts (`NativeShape`, `MemberShape`), not on
their summands.

## Main definitions

* `hostProtocolSpec`, `hostRbrError`: the host batch.
* `prefixDegreeSchedule`, `prefixProtocolSpec`, `prefixRbrError`: the prefix.

## Main statements

None here; see `BinaryJoltQed.Piop.Hosted.Statements`.
-/

noncomputable section

namespace BinaryJoltQed.Piop.Hosted

open scoped ENNReal NNReal
open Interactive Interaction PFunctor FreeM Sumcheck Verifier.Transcript


/-- The messages of a host batch after its rounds: the native values, then the output claims of
every member, in member order.
`crates/binary-jolt-verifier/src/stages/hosted.rs::append_outputs` -/
abbrev hostTerminalProtocolSpec (shape : NativeShape) (shapes : List MemberShape) :
    OracleProtocolSpec :=
  OracleProtocolSpec.message (Fin shape.valueCount → F128) fun _ =>
    OracleProtocolSpec.message
      ((member : Fin shapes.length) → Fin (shapes.get member).outputCount → F128) fun _ =>
      OracleProtocolSpec.done

/-- The rounds of a host batch: `hostRounds` rounds, round $j$ with the degree
`degreeSchedule shape shapes j`. -/
abbrev hostRoundsProtocolSpec (shape : NativeShape) (shapes : List MemberShape) :
    OracleProtocolSpec :=
  scheduledSumcheckProtocolSpec (hostDegreeBound shape shapes)
    (degreeLeftOf (degreeSchedule shape shapes)) (hostRounds shape shapes)

/-- **The messages and challenges of a host batch**, in order:
1. the verifier draws one coefficient for every native claim and every member, as one vector
   (`Batching.combineClaimsProtocolSpec`). Rust absorbs the input claims and then draws the
   coefficients one at a time; no message lies between the draws, so this is the same draw;
2. the rounds with the degree schedule (`hostRoundsProtocolSpec`);
3. the native values, then the members' output claims (`hostTerminalProtocolSpec`).
`crates/binary-jolt-verifier/src/stages/hosted.rs::reduce`,
`crates/binary-jolt-verifier/src/stages/hosted.rs::append_outputs` -/
abbrev hostProtocolSpec (shape : NativeShape) (shapes : List MemberShape) :
    OracleProtocolSpec :=
  FreeM.append
    (Batching.combineClaimsProtocolSpec (Fin (shape.claimCount + shapes.length) → F128))
    fun _ => FreeM.append (hostRoundsProtocolSpec shape shapes) fun _ =>
      hostTerminalProtocolSpec shape shapes

/-- **The round-by-round error of a host batch**: $1/q$ for the coefficient vector, since
independent uniform coefficients are orthogonal to a fixed nonzero vector with probability
$1/q$ (`CoreDefinitions.independentGenerator`), and $d_j/q$ for the challenge of round $j$ of
degree $d_j$ = `degreeSchedule shape shapes j`, with $q = |\mathbb{F}_{2^{128}}|$. The messages
after the rounds carry no challenge. -/
def hostRbrError (shape : NativeShape) (shapes : List MemberShape) :
    ChallengeNode oracleRoles (hostProtocolSpec shape shapes) → ℝ≥0∞ :=
  combineDraw (m := fun _ => ℝ≥0∞) oracleRoles
    (Batching.combineClaimsProtocolSpec (Fin (shape.claimCount + shapes.length) → F128))
    (fun _ => FreeM.append (hostRoundsProtocolSpec shape shapes) fun _ =>
      hostTerminalProtocolSpec shape shapes)
    (fun _ => (Fintype.card F128 : ℝ≥0∞)⁻¹) fun _ =>
  combineDraw (m := fun _ => ℝ≥0∞) oracleRoles (hostRoundsProtocolSpec shape shapes)
    (fun _ => hostTerminalProtocolSpec shape shapes)
    (scheduledRbrError (hostDegreeBound shape shapes)
      (degreeLeftOf (degreeSchedule shape shapes)) (hostRounds shape shapes))
    fun _ _ => 0

/-- The largest degree of the native rounds. The prefix runs every native round at this
degree, as Rust does.
`crates/binary-jolt-verifier/src/bitz/bridge/slots/stream.rs::verify_stream` -/
def nativeMaxDegree (shape : NativeShape) : ℕ :=
  Finset.univ.sup shape.degrees

/-- **The degree schedule of the prefix rounds**: round $j < k$ of the prefix, with $k$ =
`exit`, has the largest of the native degree and the members' degrees in round $j$. A member
shorter than the prefix counts as degree `1` beyond its rounds; the prefix shape check rejects
such members.
`crates/binary-jolt-verifier/src/stages/hosted/prefix.rs::PrefixExit::new` -/
def prefixDegreeSchedule (shape : NativeShape) (shapes : List MemberShape) (exit : ℕ)
    (round : Fin exit) : ℕ :=
  shapes.foldr
    (fun member degree =>
      max (if hRound : (round : ℕ) < member.windowLength then member.degrees ⟨round, hRound⟩
        else 1) degree)
    (nativeMaxDegree shape)

/-- The degree schedule of the native rounds after the exit: the native maximum degree in
every round. -/
def prefixTailDegreeSchedule (shape : NativeShape) (exit : ℕ) :
    Fin (shape.rounds - exit) → ℕ :=
  fun _ => nativeMaxDegree shape

/-- The rounds of the prefix with the members. -/
abbrev prefixHeadProtocolSpec (shape : NativeShape) (shapes : List MemberShape) (exit : ℕ) :
    OracleProtocolSpec :=
  scheduledSumcheckProtocolSpec (Finset.univ.sup (prefixDegreeSchedule shape shapes exit))
    (degreeLeftOf (prefixDegreeSchedule shape shapes exit)) exit

/-- The native rounds after the exit. -/
abbrev prefixTailProtocolSpec (shape : NativeShape) (exit : ℕ) : OracleProtocolSpec :=
  scheduledSumcheckProtocolSpec (nativeMaxDegree shape)
    (degreeLeftOf (prefixTailDegreeSchedule shape exit)) (shape.rounds - exit)

/-- **The messages and challenges of a batch with at least one prefix member.** With no
members, `hostProtocolSpec shape []` has one uninterrupted loop and no exit message.
With members the moves are as follows.
1. the verifier draws one coefficient for every native claim and every member;
2. `exit` rounds that host the members with the native summand, with
   `prefixDegreeSchedule`;
3. the prover sends the exit value $c_{\mathrm{native}}$, the native part's claim at the prefix
   point;
4. the remaining `shape.rounds - exit` native rounds, at the native maximum degree;
5. the prover sends the native values.
`crates/binary-jolt-verifier/src/stages/hosted/prefix.rs::PrefixExit`,
`crates/binary-jolt-verifier/src/bitz/bridge/slots/stream.rs::verify_stream` -/
abbrev prefixProtocolSpec (shape : NativeShape) (shapes : List MemberShape) (exit : ℕ) :
    OracleProtocolSpec :=
  FreeM.append
    (Batching.combineClaimsProtocolSpec (Fin (shape.claimCount + shapes.length) → F128))
    fun _ => FreeM.append (prefixHeadProtocolSpec shape shapes exit) fun _ =>
      OracleProtocolSpec.message F128 fun _ =>
        FreeM.append (prefixTailProtocolSpec shape exit) fun _ =>
          OracleProtocolSpec.message (Fin shape.valueCount → F128) fun _ =>
            OracleProtocolSpec.done

/-- **The round-by-round error of the prefix**: $1/q$ for the coefficients, $d_j/q$ for the
challenge of prefix round $j$ of degree $d_j$ = `prefixDegreeSchedule shape shapes exit j`, and
$d/q$ for each native round after the exit, $d$ = `nativeMaxDegree shape`. The exit value and
the native values carry no challenge. -/
def prefixRbrError (shape : NativeShape) (shapes : List MemberShape) (exit : ℕ) :
    ChallengeNode oracleRoles (prefixProtocolSpec shape shapes exit) → ℝ≥0∞ :=
  combineDraw (m := fun _ => ℝ≥0∞) oracleRoles
    (Batching.combineClaimsProtocolSpec (Fin (shape.claimCount + shapes.length) → F128))
    (fun _ => FreeM.append (prefixHeadProtocolSpec shape shapes exit) fun _ =>
      FreeM.append (OracleProtocolSpec.message F128 fun _ => OracleProtocolSpec.done) fun _ =>
        FreeM.append (prefixTailProtocolSpec shape exit) fun _ =>
          OracleProtocolSpec.message (Fin shape.valueCount → F128) fun _ =>
            OracleProtocolSpec.done)
    (fun _ => (Fintype.card F128 : ℝ≥0∞)⁻¹) fun _ =>
  combineDraw (m := fun _ => ℝ≥0∞) oracleRoles (prefixHeadProtocolSpec shape shapes exit)
    (fun _ => FreeM.append (OracleProtocolSpec.message F128 fun _ => OracleProtocolSpec.done)
      fun _ => FreeM.append (prefixTailProtocolSpec shape exit) fun _ =>
        OracleProtocolSpec.message (Fin shape.valueCount → F128) fun _ =>
          OracleProtocolSpec.done)
    (scheduledRbrError (Finset.univ.sup (prefixDegreeSchedule shape shapes exit))
      (degreeLeftOf (prefixDegreeSchedule shape shapes exit)) exit) fun _ =>
  combineDraw (m := fun _ => ℝ≥0∞) oracleRoles
    (OracleProtocolSpec.message F128 fun _ => OracleProtocolSpec.done)
    (fun _ => FreeM.append (prefixTailProtocolSpec shape exit) fun _ =>
      OracleProtocolSpec.message (Fin shape.valueCount → F128) fun _ => OracleProtocolSpec.done)
    (fun _ => 0) fun _ =>
  combineDraw (m := fun _ => ℝ≥0∞) oracleRoles (prefixTailProtocolSpec shape exit)
    (fun _ => OracleProtocolSpec.message (Fin shape.valueCount → F128) fun _ =>
      OracleProtocolSpec.done)
    (scheduledRbrError (nativeMaxDegree shape)
      (degreeLeftOf (prefixTailDegreeSchedule shape exit)) (shape.rounds - exit))
    fun _ _ => 0

end BinaryJoltQed.Piop.Hosted
