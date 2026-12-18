import BinaryJoltQed.Piop.Hosted.Defs.ProtocolSpec

/-!
# The host protocol and the prefix protocol

`hostProtocol native members` is the generic host batch under mask 3: the native
part `native` of a batch together with the hosted members `members`. The batches with members
instantiate it. When the second router batch has gathers, `prefixProtocol native members exit`
hosts them for the first `exit` rounds and leaves their residual as a pending claim. Without
gathers, `hostProtocol native noMembers` runs all native rounds without an exit.

## Main definitions

* `hostProtocol`, with `HostOutput`, `hostInputLanguage` and `hostOutputLanguage`.
* `noMembers`: the empty list of members.
* `prefixProtocol`, with `PrefixOutput`, `prefixHeadPolynomial`, `prefixTailPolynomial`,
  `prefixHead`, `prefixSoundnessOutputLanguage` and `prefixOutputLanguage`.
* `NativeTermsAgree`, `MemberTermsAgree`, `TermsAgree`, `PrefixShape`: the conditions on the
  parts under which the protocols are complete and sound.
* `PositiveDegrees`: the degree condition of Rust, which every shape meets by construction.

## Main statements

None here; see `BinaryJoltQed.Piop.Hosted.Statements`.
-/

noncomputable section

namespace BinaryJoltQed.Piop.Hosted

open scoped Interactive.Choreo.ProtocolNotation
open Interactive Interaction Sumcheck Verifier.Transcript CoreDefinitions

variable {O : OracleBundle} {shape : NativeShape} {shapes : List MemberShape}

/-! ### The host protocol -/

/-- The output statement of a host batch: the host's final point, the coefficients, the
native values, the members' output claims, and the residual of the member that defers, if one
does. -/
abbrev HostOutput (shape : NativeShape) (shapes : List MemberShape) : Type :=
  (Fin (hostRounds shape shapes) → F128) × (Fin (shape.claimCount + shapes.length) → F128) ×
    (Fin shape.valueCount → F128) ×
    ((member : Fin shapes.length) → Fin (shapes.get member).outputCount → F128) × Option F128

/-- **A host batch with hosted members.** The input is one claimed sum for each native claim
and each member (native first, then members in order), with the batch's oracles attached.
1. The verifier draws the coefficients, one per claim, with ArkLib's `Batching.combineClaims` and
   independent uniform weights. The combined claim is the weighted sum of the input claims.
2. Sum-check runs over the host summand (`hostSummand`, `hostPolynomial`) for `hostRounds`
   rounds; round $j$ has degree `degreeSchedule shape shapes j` and its message has that many
   field elements (`scheduledSumcheck`). The rounds end at the point $r$ with the claim $s$.
3. The prover sends the native values at the native point, the tail of $r$.
4. The prover sends each member's output claims at its point, the tail of $r$ of its window.
5. The verifier rejects if more than one member defers. Otherwise it computes the expected value
   $e = \sum w \cdot \mathrm{idleScale} \cdot \mathrm{term}$ over the native claims and the
   members that do not defer (`expectedFinalValue`). Without a deferring member it checks
   $s = e$; with one, the residual $s - e$ becomes an output claim of the host.
The output is the point, the coefficients, the reported values and the residual, with the oracles
unchanged.
`crates/binary-jolt-verifier/src/stages/hosted.rs::reduce`,
`crates/binary-jolt-verifier/src/stages/hosted.rs::HostedRounds::check_terminal`,
`crates/binary-jolt-verifier/src/stages/hosted.rs::append_outputs` -/
def hostProtocol (native : NativePart O shape) (members : HostedMembers O shapes) :
    Choreo.OracleScript (Fin (shape.claimCount + shapes.length) → F128) O
      (HostOutput shape shapes) O (hostProtocolSpec shape shapes) Unit Unit :=
  protocol
    input claims
    run (target, weights, _) ← fun _ =>
      Batching.combineClaims (Stmt := fun _ => Unit) (B := O)
        (independentGenerator (Fin (shape.claimCount + shapes.length)) F128) Unit
        (fun index => (claims index, ()))
    run (finalClaim, (_, challenges)), oracles data ← fun _ =>
      scheduledSumcheck (hostSummand O shape shapes) (degreeLeftOf (degreeSchedule shape shapes))
        (hostRounds shape shapes) Unit (target, hostInitialStatement native members weights)
    prover sends nativeValues : Fin shape.valueCount → F128 :=
      native.values data
        (tailPoint shape.rounds (pointOfChallenges (hostRounds shape shapes) challenges))
    prover sends memberOutputs :
        (member : Fin shapes.length) → Fin (shapes.get member).outputCount → F128 :=
      honestMemberOutputs shape members data
        (pointOfChallenges (hostRounds shape shapes) challenges)
    verifier checks "at most one deferral" : deferralCount shapes ≤ 1
    verifier checks "hosted terminal" : (deferredMember shapes).isSome ∨
      finalClaim = expectedFinalValue native members weights
        (pointOfChallenges (hostRounds shape shapes) challenges) nativeValues memberOutputs
    output (pointOfChallenges (hostRounds shape shapes) challenges, weights, nativeValues,
        memberOutputs, (deferredMember shapes).map fun _ => finalClaim - expectedFinalValue native
          members weights (pointOfChallenges (hostRounds shape shapes) challenges) nativeValues
          memberOutputs), oracles data

/-- The empty list of hosted members. -/
def noMembers : HostedMembers O [] :=
  fun member => member.elim0

/-- **The true input claims of a host batch**: each native claim is the sum of its summand over
the Boolean cube of the native window, and each member's claim is the sum of its summand over the
Boolean cube of its window. -/
def hostInputLanguage (native : NativePart O shape) (members : HostedMembers O shapes) :
    Set ((Fin (shape.claimCount + shapes.length) → F128) × O.Data) :=
  {input |
    (∀ claim, input.1 (Fin.castAdd shapes.length claim) = cubeSum (native.summand claim input.2))
    ∧ ∀ member, input.1 (Fin.natAdd shape.claimCount member) =
      cubeSum ((members member).summand input.2)}

/-- **The true output claims of a host batch**: the native values are the true native values at
the native point; each member's output claims are its true output claims at its point; and the
residual is present exactly when a member defers, and then equals that member's coefficient
times its idle scale times its summand at its point, the claim its continuation must prove. -/
def hostOutputLanguage (native : NativePart O shape) (members : HostedMembers O shapes) :
    Set (HostOutput shape shapes × O.Data) :=
  {output |
    output.1.2.2.1 = native.values output.2 (tailPoint shape.rounds output.1.1) ∧
    (∀ member, output.1.2.2.2.1 member =
      (members member).outputs output.2
        (tailPoint (shapes.get member).windowLength output.1.1)) ∧
    output.1.2.2.2.2 = (deferredMember shapes).map fun member =>
      memberWeight output.1.2.1 member *
        idleScale (hostRounds shape shapes - (shapes.get member).windowLength) output.1.1 *
        MvPolynomial.eval (tailPoint (shapes.get member).windowLength output.1.1)
          ((members member).summand output.2)}

/-- **Every round has positive degree**: every native round and every round of every member's
window has a degree of at least one. Rust rejects a degree of zero
(`crates/binary-jolt-verifier/src/stages/hosted.rs::HostSchedule::native_widths`,
`crates/binary-jolt-verifier/src/stages/hosted.rs::HostSchedule::merge_widths`). A round of degree
zero would send no coefficient, and over $\mathbb{F}_{2^{128}}$, where $1 + 1 = 0$, the verifier
could not recover the linear coefficient from the claim. Every shape meets this condition by its
field `degrees_pos`, so no statement assumes it. -/
def PositiveDegrees (shape : NativeShape) (shapes : List MemberShape) : Prop :=
  (∀ round, 0 < shape.degrees round) ∧
    ∀ member ∈ shapes, ∀ round, 0 < member.degrees round

/-- **The native terms are the native summands**: at every point of the native window and for
every oracle data, with the true native values, the term of every native claim is its summand at
that point. Each batch proves this about its native part; the terminal check says something about
the native summands only through it. -/
def NativeTermsAgree (native : NativePart O shape) : Prop :=
  ∀ data (point : Fin shape.rounds → F128) claim,
    native.term point (native.values data point) claim =
      MvPolynomial.eval point (native.summand claim data)

/-- **The members' terms are their summands**: for every member that does not defer, at every
point of the host and for every oracle data, its expected final claim, computed from its view of
the host with the true native values and the true output claims of every member, is its summand
at its point. Each member's batch proves this. -/
def MemberTermsAgree (native : NativePart O shape) (members : HostedMembers O shapes) : Prop :=
  ∀ member : Fin shapes.length, (shapes.get member).defers = false →
    ∀ data (point : Fin (hostRounds shape shapes) → F128),
      (members member).expectedFinalClaim
          (hostView shape shapes point (native.values data (tailPoint shape.rounds point))
            (honestMemberOutputs shape members data point) member) =
        MvPolynomial.eval (tailPoint (shapes.get member).windowLength point)
          ((members member).summand data)

/-- **The terminal terms are the summands**, for the native part and for every member that does
not defer (`NativeTermsAgree`, `MemberTermsAgree`). -/
def TermsAgree (native : NativePart O shape) (members : HostedMembers O shapes) : Prop :=
  NativeTermsAgree native ∧ MemberTermsAgree native members

/-! ### The prefix protocol -/

/-- The point of the native window from the prefix point `head` of `exit` coordinates and the
point `tail` of the remaining rounds. -/
def prefixPoint {rounds : ℕ} (exit : ℕ) (head : Fin exit → F128)
    (tail : Fin (rounds - exit) → F128) : Fin rounds → F128 :=
  fun round =>
    if hHead : (round : ℕ) < exit then head ⟨round, hHead⟩
    else tail ⟨round - exit, by omega⟩

/-- A member's summand as a polynomial in the `exit` prefix variables, when its window has
exactly `exit` rounds; otherwise `0`, a case that the prefix shape check rejects. -/
def prefixMemberPolynomial {memberShape : MemberShape} (exit : ℕ)
    (member : HostedMember O memberShape) (data : O.Data) : MvPolynomial (Fin exit) F128 :=
  if hWindow : memberShape.windowLength = exit then
    MvPolynomial.rename (Fin.cast hWindow) (member.summand data)
  else 0

/-- **The summand of the prefix rounds**, a polynomial in the first `exit` native variables:
the weighted native summands summed over the Boolean values of the remaining native variables,
plus the weighted members' summands, each a polynomial in the prefix variables.
`crates/binary-jolt-verifier/src/bitz/bridge/slots/stream.rs::verify_stream` -/
def prefixHeadPolynomial (native : NativePart O shape) (members : HostedMembers O shapes)
    (exit : ℕ) (weights : Fin (shape.claimCount + shapes.length) → F128) (data : O.Data) :
    MvPolynomial (Fin exit) F128 :=
  (∑ claim : Fin shape.claimCount, MvPolynomial.C (nativeWeight weights claim) *
      ∑ vertex : Fin (shape.rounds - exit) → Fin 2,
        MvPolynomial.aeval
          (fun round : Fin shape.rounds =>
            if hHead : (round : ℕ) < exit then MvPolynomial.X ⟨round, hHead⟩
            else MvPolynomial.C ((![0, 1] : Fin 2 → F128) (vertex ⟨round - exit, by omega⟩)))
          (native.summand claim data)) +
    ∑ member : Fin shapes.length, MvPolynomial.C (memberWeight weights member) *
      prefixMemberPolynomial exit (members member) data

/-- **The summand of the native rounds after the exit**, a polynomial in the remaining
`shape.rounds - exit` variables: the weighted native summands with the prefix variables fixed
to the prefix point `head`. Its sum over the Boolean cube is the honest exit value
$c_{\mathrm{native}}$. The member shapes `shapes` only fix the type of the weights. -/
def prefixTailPolynomial (native : NativePart O shape) (shapes : List MemberShape) (exit : ℕ)
    (weights : Fin (shape.claimCount + shapes.length) → F128) (head : Fin exit → F128)
    (data : O.Data) : MvPolynomial (Fin (shape.rounds - exit)) F128 :=
  ∑ claim : Fin shape.claimCount, MvPolynomial.C (nativeWeight weights claim) *
    MvPolynomial.aeval
      (fun round : Fin shape.rounds =>
        if hHead : (round : ℕ) < exit then MvPolynomial.C (head ⟨round, hHead⟩)
        else MvPolynomial.X ⟨round - exit, by omega⟩)
      (native.summand claim data)

/-- A prefix has at least one member. All members leave at the same round, strictly inside the
native window. Rust takes the exit from the first member and rejects an empty list. With no
gathers the router runs the ordinary batch (`hostProtocol native noMembers`) instead.
`crates/binary-jolt-verifier/src/bitz/bridge/slots/stream.rs::verify_stream`,
`crates/binary-jolt-verifier/src/stages/hosted/prefix.rs::PrefixExit::new` -/
def PrefixShape (shape : NativeShape) (shapes : List MemberShape) (exit : ℕ) : Prop :=
  0 < shapes.length ∧ (∀ member ∈ shapes, member.windowLength = exit) ∧
    0 < exit ∧ exit < shape.rounds

instance (shape : NativeShape) (shapes : List MemberShape) (exit : ℕ) :
    Decidable (PrefixShape shape shapes exit) := by
  unfold PrefixShape; infer_instance

/-- The output statement of the prefix: the native point, the coefficients, the native values,
the exit value $c_{\mathrm{native}}$, and the residual $c_{\mathrm{prefix}} - c_{\mathrm{native}}$,
a pending claim. -/
abbrev PrefixOutput (shape : NativeShape) (shapes : List MemberShape) : Type :=
  (Fin shape.rounds → F128) × (Fin (shape.claimCount + shapes.length) → F128) ×
    (Fin shape.valueCount → F128) × F128 × F128

/-- **The prefix of the second router batch.** The input is one claimed sum for each native
claim and each member, as for `hostProtocol`.
1. The verifier draws the coefficients, one per claim (`Batching.combineClaims`).
2. Sum-check runs for `exit` rounds over `prefixHeadPolynomial`, which hosts the members with the
   native summand, with `prefixDegreeSchedule`. The rounds end at the prefix point with the claim
   $c_{\mathrm{prefix}}$.
3. The prover sends the exit value $c_{\mathrm{native}}$, the weighted native claim at the
   prefix point, the sum of `prefixTailPolynomial` over the Boolean cube.
4. Sum-check runs from $c_{\mathrm{native}}$ for the remaining native rounds over
   `prefixTailPolynomial`, at the native maximum degree, ending with the claim $s$.
5. The prover sends the native values at the native point.
6. The verifier checks the prefix shape and $s = \sum w \cdot \mathrm{term}$ over the native
   claims.
The output is the native point, the coefficients, the native values, the exit value
$c_{\mathrm{native}}$, and the residual $c_{\mathrm{prefix}} - c_{\mathrm{native}}$, which is the
members' pending claim at the prefix point. The native rounds after the exit test the exit
value. The shape check rejects a prefix without members. Rust also absorbs the port exit's
memory value and deltas after $c_{\mathrm{native}}$ when ports are present. This definition leaves
them out because they are data of the router batch, not of the prefix. Under mask 3 they carry
no claim that the prefix checks.
`crates/binary-jolt-verifier/src/sumcheck/stream.rs::Channel::reduce_prefix`,
`crates/binary-jolt-verifier/src/bitz/bridge/slots/stream.rs::verify_stream` -/
def prefixProtocol (native : NativePart O shape) (members : HostedMembers O shapes) (exit : ℕ) :
    Choreo.OracleScript (Fin (shape.claimCount + shapes.length) → F128) O
      (PrefixOutput shape shapes) O (prefixProtocolSpec shape shapes exit) Unit Unit :=
  protocol
    input claims
    run (target, weights, _) ← fun _ =>
      Batching.combineClaims (Stmt := fun _ => Unit) (B := O)
        (independentGenerator (Fin (shape.claimCount + shapes.length)) F128) Unit
        (fun index => (claims index, ()))
    run (prefixClaim, (_, headChallenges)), oracles data ← fun _ =>
      scheduledSumcheck
        (symbolicSummand O
          (Finset.univ.sup (prefixDegreeSchedule shape shapes exit))).recordChallenges
        (degreeLeftOf (prefixDegreeSchedule shape shapes exit)) exit Unit
        (target, (fun data => boundedInput _ (prefixHeadPolynomial native members exit weights
          data), []))
    prover sends exitValue : F128 :=
      cubeSum (prefixTailPolynomial native shapes exit weights
        (pointOfChallenges exit headChallenges) data)
    run (finalClaim, (_, tailChallenges)), oracles data ← fun _ =>
      scheduledSumcheck (symbolicSummand O (nativeMaxDegree shape)).recordChallenges
        (degreeLeftOf (prefixTailDegreeSchedule shape exit)) (shape.rounds - exit) Unit
        (exitValue, (fun data => boundedInput _ (prefixTailPolynomial native shapes exit weights
          (pointOfChallenges exit headChallenges) data), []))
    prover sends nativeValues : Fin shape.valueCount → F128 :=
      native.values data (prefixPoint exit (pointOfChallenges exit headChallenges)
        (pointOfChallenges (shape.rounds - exit) tailChallenges))
    verifier checks "prefix shape" : PrefixShape shape shapes exit
    verifier checks "continued claim" : finalClaim =
      ∑ claim : Fin shape.claimCount, nativeWeight weights claim *
        native.term (prefixPoint exit (pointOfChallenges exit headChallenges)
          (pointOfChallenges (shape.rounds - exit) tailChallenges)) nativeValues claim
    output (prefixPoint exit (pointOfChallenges exit headChallenges)
        (pointOfChallenges (shape.rounds - exit) tailChallenges), weights, nativeValues,
        exitValue, prefixClaim - exitValue), oracles data

/-- The prefix point: the first `exit` coordinates of the native point `point`. -/
def prefixHead {rounds : ℕ} (exit : ℕ) (point : Fin rounds → F128) : Fin exit → F128 :=
  fun round => if hRound : (round : ℕ) < rounds then point ⟨round, hRound⟩ else 0

/-- **The claims that later batches check** are the native values at the native point and the
residual, the weighted sum of the members' summands at the first `exit` coordinates of that
point. The native rounds already test the exit value, so soundness must cover every value
the prover sends.
`crates/binary-jolt-verifier/src/bitz/bridge/slots/stream.rs::verify_stream` -/
def prefixSoundnessOutputLanguage (native : NativePart O shape)
    (members : HostedMembers O shapes) (exit : ℕ) : Set (PrefixOutput shape shapes × O.Data) :=
  {output |
    output.1.2.2.1 = native.values output.2 output.1.1 ∧
    output.1.2.2.2.2 = ∑ member : Fin shapes.length, memberWeight output.1.2.1 member *
      MvPolynomial.eval (prefixHead exit output.1.1)
        (prefixMemberPolynomial exit (members member) output.2)}

/-- **The honest output of the prefix** also has the correct exit value. At the prefix point
the honest prover sums the weighted native summand over the remaining Boolean cube. Completeness
records this equality in addition to the claims that later batches check. -/
def prefixOutputLanguage (native : NativePart O shape) (members : HostedMembers O shapes)
    (exit : ℕ) : Set (PrefixOutput shape shapes × O.Data) :=
  {output | output ∈ prefixSoundnessOutputLanguage native members exit ∧
    output.1.2.2.2.1 = cubeSum (prefixTailPolynomial native shapes exit output.1.2.1
      (prefixHead exit output.1.1) output.2)}

end BinaryJoltQed.Piop.Hosted
