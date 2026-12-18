import BinaryJoltQed.Piop.Hosted.Defs.Rounds
import ArkLib.ProofSystem.Sumcheck.Summand
import CompPoly.Multivariate.MvPolyEquiv.Eval
import Mathlib.Algebra.MvPolynomial.Rename

/-!
# Hosted members and the host summand

Under mask 3 a Sum-check batch is a *host*: besides its native claims it carries
*hosted members*, further Sum-check claims that run in the same rounds. Each part of a host, the
native part or a member, runs on a *tail window* of the host's rounds: its last rounds. On every
round before its window, the part is idle, and its summand is multiplied by the *idle selector*
$1 - X$ of that round, a polynomial of degree one. Over the Boolean values $\{0, 1\}$ of an idle
coordinate, the selector is $1$ at $0$ and $0$ at $1$, so the part's sum over the host's cube is
its sum over its own window. At the final point $r$, the idle selectors become the *idle scale*
$\prod (1 - r_j)$ over the idle rounds $j$.

Each part has a *shape* (`NativeShape`, `MemberShape`): its counts, window and degrees, which
fix the messages and challenges of the protocol. Its summands, values and terms are indexed by
the shape (`NativePart`, `HostedMember`), so the protocol spec depends only on the shapes, and
two parts of one shape run with the same messages.

The summands are Mathlib polynomials (`MvPolynomial`) in the variables of their window, given as
functions of the data of the batch's oracles `O`, which every part reads. Variables are listed
in the order Sum-check binds them, least significant bit first.

## Main definitions

* `NativeShape`, `NativePart`: the shape of the native claims of a host batch, and their
  summands, values and terms.
* `MemberShape`, `HostedMember`, `HostedMembers`: the shape of a hosted member (window, degrees,
  output count, deferral), its summand and output claims, and a list of members by shape.
* `HostView`: what a member's terminal evaluator reads: the point, its own output claims, and
  the values that the whole host reports.
* `hostRounds`: the number of rounds of the host, the longest window.
* `paddedDegree`, `degreeSchedule`, `hostDegreeBound`: the degree of every round.
* `idleSelector`, `idleScale`, `tailEmbed`, `tailPoint`: the padding of a part to the host's
  rounds.
* `hostPolynomial`: the host summand as a polynomial in the host's variables.
* `cubeSum`: the sum of a polynomial over the Boolean cube.
* `hostSummand`, `hostInitialStatement`: the host summand as an ArkLib Sum-check summand.
* `hostView`, `honestMemberOutputs`: the view of each member, and the honest output claims.
* `expectedFinalValue`: the value the terminal check expects from the reported values.
* `deferralCount`, `deferredMember`: the members that defer their final claim.

## Main statements

None here; see `BinaryJoltQed.Piop.Hosted.Statements`.
-/

noncomputable section

namespace BinaryJoltQed.Piop.Hosted

open CPoly Interactive Sumcheck Verifier.Transcript

/-- The equality test on field elements derived from decidable equality, as in the summand of
Spartan's outer Sum-check (`BinaryJoltQed.Piop.SpartanOuter.fieldComparison`), so that the
computable polynomials here use the equality test of ArkLib's Sum-check laws. -/
@[reducible] local instance fieldComparison : BEq F128 := instBEqOfDecidableEq

/-- The equality test `fieldComparison` returns true exactly on equal field elements. -/
local instance lawfulFieldComparison : LawfulBEq F128 where
  rfl := by intro value; exact decide_eq_true rfl
  eq_of_beq := by intro left right hEqual; exact of_decide_eq_true hEqual

variable {O : OracleBundle}

/-- **The shape of the native part of a host batch**: what fixes its messages and challenges.
* `claimCount` native claims, each about a polynomial in the `rounds` variables of the native
  window.
* `degrees round` is the native degree of that round, the native degree schedule of the Rust
  verifier. The window is nonempty and every degree is positive (`rounds_pos`, `degrees_pos`),
  as Rust requires
  (`crates/binary-jolt-verifier/src/stages/hosted.rs::HostSchedule::native_widths`).
* After the rounds, the prover sends `valueCount` native values. -/
structure NativeShape where
  /-- The number of native claims. -/
  claimCount : ℕ
  /-- The number of rounds of the native window. -/
  rounds : ℕ
  /-- The native window is nonempty. -/
  rounds_pos : 0 < rounds
  /-- The degree bound of every native round, in draw order. -/
  degrees : Fin rounds → ℕ
  /-- Every native round has positive degree. -/
  degrees_pos : ∀ round, 0 < degrees round
  /-- The number of native values that the prover sends after the rounds. -/
  valueCount : ℕ

/-- **The native part of a host batch** of shape `shape`: what the batch proves without hosted
members. It does not depend on the members.
* `summand claim data` is the summand of native claim `claim`, a polynomial in the variables of
  the native window, of degree at most `shape.degrees round` in each variable
  (`degreeOf_summand_le`). A native member of the Rust verifier whose window is shorter than the
  native window is padded inside `summand`.
* `values data point` are the honest native values at the native point.
* `term point values claim` is the value of native claim `claim` that the terminal check
  computes from the native point and the reported values (the Rust `native_terms`).
`crates/binary-jolt-verifier/src/stages/hosted.rs::reduce`,
`crates/binary-jolt-verifier/src/stages/hosted.rs::HostedRounds::check_terminal` -/
structure NativePart (O : OracleBundle) (shape : NativeShape) where
  /-- The summand of each native claim, a polynomial in the native window's variables. -/
  summand : Fin shape.claimCount → O.Data → MvPolynomial (Fin shape.rounds) F128
  /-- Each native summand respects the native degree schedule. -/
  degreeOf_summand_le :
    ∀ claim data round, (summand claim data).degreeOf round ≤ shape.degrees round
  /-- The honest native values at the native point. -/
  values : O.Data → (Fin shape.rounds → F128) → Fin shape.valueCount → F128
  /-- The value of each native claim's summand at the native point, as the terminal check
  computes it from the reported native values. -/
  term : (Fin shape.rounds → F128) → (Fin shape.valueCount → F128) → Fin shape.claimCount → F128

/-- **The shape of a hosted member**: what fixes its messages and the terminal check's use of it.
* It runs in the last `windowLength` rounds of the host, its tail window, which may be empty.
* `degrees round` is its degree in each round of the window, the Rust
  `HostedMember::degrees`; every degree is positive (`degrees_pos`), as Rust requires
  (`crates/binary-jolt-verifier/src/stages/hosted.rs::HostSchedule::merge_widths`).
* After the rounds, the prover sends `outputCount` output claims for it.
* `defers` says that the member defers its final claim to a continuation, the Rust
  `HostedMember::defers`: the terminal check then does not read its expected final claim, and
  the residual becomes an output claim of the host.
`crates/binary-jolt-verifier/src/stages/hosted.rs::HostedMember` -/
structure MemberShape where
  /-- The number of rounds of the member's tail window. -/
  windowLength : ℕ
  /-- The degree bound of every round of the window, in draw order. -/
  degrees : Fin windowLength → ℕ
  /-- Every round of the window has positive degree. -/
  degrees_pos : ∀ round, 0 < degrees round
  /-- The number of output claims that the prover sends for the member. -/
  outputCount : ℕ
  /-- Whether the member defers its final claim to a continuation. -/
  defers : Bool

/-- **What a member's terminal evaluator reads**, for a member whose window has `windowLength`
rounds and which sends `outputCount` output claims:
* `windowPoint`, the member's point, the tail of the host's point over its window;
* `ownOutputs`, the output claims that the member itself sends;
* `hostPoint`, the host's whole point, in round order;
* `nativeValues`, the native values that the host reports;
* `memberOutputs`, the output claims of every member of the host, in member order.
The prover sends each reported value once and every member may read it, as Rust does: the
hosted family member sends no output claim and reads the native values
(`crates/binary-jolt-verifier/src/stages/reduce/cycles/family/hosted.rs::HostedFamily`), and
of the carrier members of a port batch, one sends the shared endpoint values and the others
read them (`crates/binary-jolt-verifier/src/stages/reduce/ports/batch/carrier.rs::FamilyCheck`).
The host's values are lists, since a member is defined before the host that runs it. -/
structure HostView (windowLength outputCount : ℕ) where
  /-- The member's point. -/
  windowPoint : Fin windowLength → F128
  /-- The member's own output claims. -/
  ownOutputs : Fin outputCount → F128
  /-- The host's point. -/
  hostPoint : List F128
  /-- The native values of the host. -/
  nativeValues : List F128
  /-- The output claims of every member of the host. -/
  memberOutputs : List (List F128)

/-- **A hosted member** of shape `shape`: a Sum-check claim that a host batch runs in the tail
window of its rounds.
* `summand data` is its summand, a polynomial in the variables of its window, of degree at most
  `shape.degrees round` in each variable (`degreeOf_summand_le`). The member's input claim, the
  Rust `HostedMember::input_claim`, is the claimed sum of this summand over the Boolean cube; it
  is part of the host's input statement (`hostInputLanguage`), as ArkLib's
  `Batching.combineClaims` takes the targets of its claims.
* `outputs data point` are its honest output claims at its point, the Rust
  `HostedMember::output_claims`.
* `expectedFinalClaim view` is the value of the summand that the terminal check computes from
  the member's view of the host (`HostView`): its point, its reported output claims and the
  values that the host reports, the Rust `HostedMember::expected_final_claim`.

Members that *join* (the Rust `HostedMember::joins`) send one joint value in place of their
terms. No member joins today and every host passes no joint value
(`crates/binary-jolt-verifier/src/stages/hosted.rs::HostedRounds::check_terminal` with `joint`
equal to `None`), so joins are left out.
`crates/binary-jolt-verifier/src/stages/hosted.rs::HostedMember` -/
structure HostedMember (O : OracleBundle) (shape : MemberShape) where
  /-- The member's summand, a polynomial in the variables of its window. -/
  summand : O.Data → MvPolynomial (Fin shape.windowLength) F128
  /-- The summand respects the member's degrees. -/
  degreeOf_summand_le : ∀ data round, (summand data).degreeOf round ≤ shape.degrees round
  /-- The honest output claims at the member's point. -/
  outputs : O.Data → (Fin shape.windowLength → F128) → Fin shape.outputCount → F128
  /-- The value of the summand at the member's point, computed from its view of the host. -/
  expectedFinalClaim : HostView shape.windowLength shape.outputCount → F128

/-- The hosted members of a host, one for each shape in `shapes`, in member order. -/
abbrev HostedMembers (O : OracleBundle) (shapes : List MemberShape) : Type :=
  (member : Fin shapes.length) → HostedMember O (shapes.get member)

/-- **The number of rounds of a host**: the longest window among the native window and the
members' windows. Every window is a tail of these rounds.
`crates/binary-jolt-verifier/src/stages/hosted.rs::HostSchedule::rounds` -/
def hostRounds (shape : NativeShape) (shapes : List MemberShape) : ℕ :=
  shapes.foldr (fun member rounds => max member.windowLength rounds) shape.rounds

/-- The degree of a part with a tail window of `windowLength` rounds in round `round` of a host
with `total` rounds: its own degree in that round inside its window, and `1`, the degree of the
idle selector $1 - X$, on every round before its window.
`crates/binary-jolt-verifier/src/stages/hosted.rs::HostSchedule::merge_widths` -/
def paddedDegree (total windowLength : ℕ) (degrees : Fin windowLength → ℕ) (round : ℕ) : ℕ :=
  if hWindow : total - windowLength ≤ round ∧ round < total then
    degrees ⟨round - (total - windowLength), by omega⟩
  else 1

-- NOTE: the note says each round has the largest degree among the members active in it; Rust
-- starts from `1` on the rounds before the native window and from the native degree inside it,
-- then takes the maximum with each member's degrees. Since native degrees are positive
-- (`NativeShape.degrees_pos`), this equals the maximum of the padded degrees below.
/-- **The degree schedule of a host**: the degree of round `round` is the largest padded degree
of the native part and the members in that round, that is, the largest degree among the parts
active in the round, and at least `1` when some part is idle in it.
`crates/binary-jolt-verifier/src/stages/hosted.rs::HostSchedule::new`,
`crates/binary-jolt-verifier/src/sumcheck.rs::degree_schedule` -/
def degreeSchedule (shape : NativeShape) (shapes : List MemberShape)
    (round : Fin (hostRounds shape shapes)) : ℕ :=
  shapes.foldr
    (fun member degree =>
      max (paddedDegree (hostRounds shape shapes) member.windowLength member.degrees round)
        degree)
    (paddedDegree (hostRounds shape shapes) shape.rounds shape.degrees round)

/-- The degree bound of the host summand as an ArkLib summand: the largest degree in the
schedule. -/
def hostDegreeBound (shape : NativeShape) (shapes : List MemberShape) : ℕ :=
  Finset.univ.sup (degreeSchedule shape shapes)

/-- **The idle selector** of a part whose window starts at round `offset` of a host with
`total` rounds: the product of $1 - X_j$ over the rounds $j$ before the window.
`crates/binary-jolt-verifier/src/stages/hosted.rs::idle_selector` -/
def idleSelector (total offset : ℕ) : MvPolynomial (Fin total) F128 :=
  ∏ round ∈ Finset.univ.filter (fun round : Fin total => (round : ℕ) < offset),
    (1 - MvPolynomial.X round)

/-- **The idle scale** of a part whose window starts at round `offset`: the product of
$1 - r_j$ over the challenges $r_j$ of the rounds $j$ before the window, the idle selector at the
point `point`.
`crates/binary-jolt-verifier/src/stages/hosted.rs::HostedEndpoint`,
`crates/binary-jolt-verifier/src/stages/hosted.rs::HostedRounds::check_terminal` -/
def idleScale {total : ℕ} (offset : ℕ) (point : Fin total → F128) : F128 :=
  ∏ round ∈ Finset.univ.filter (fun round : Fin total => (round : ℕ) < offset),
    (1 - point round)

/-- A polynomial in the `windowLength` variables of a tail window, as a polynomial in the
`total` variables of the host: variable `v` of the window is variable
`total - windowLength + v` of the host. A window longer than the host is never formed
(`hostRounds` is the longest window); it maps to `0`. -/
def tailEmbed (total windowLength : ℕ) (polynomial : MvPolynomial (Fin windowLength) F128) :
    MvPolynomial (Fin total) F128 :=
  if hWindow : windowLength ≤ total then
    MvPolynomial.rename
      (fun coordinate : Fin windowLength =>
        (⟨total - windowLength + coordinate, by omega⟩ : Fin total))
      polynomial
  else 0

/-- The point of a tail window of `windowLength` rounds: the last `windowLength` coordinates of
the host's point `point`.
`crates/binary-jolt-verifier/src/stages/hosted.rs::HostedRounds::check_terminal` -/
def tailPoint {total : ℕ} (windowLength : ℕ) (point : Fin total → F128) :
    Fin windowLength → F128 :=
  fun coordinate =>
    if hInside : total - windowLength + coordinate < total then
      point ⟨total - windowLength + coordinate, hInside⟩
    else 0

/-- The weight of native claim `claim` among the host's weights: the native claims come first. -/
def nativeWeight {shape : NativeShape} {shapes : List MemberShape}
    (weights : Fin (shape.claimCount + shapes.length) → F128) (claim : Fin shape.claimCount) :
    F128 :=
  weights (Fin.castAdd shapes.length claim)

/-- The weight of member `member` among the host's weights: the members follow the native
claims, in member order. -/
def memberWeight {shape : NativeShape} {shapes : List MemberShape}
    (weights : Fin (shape.claimCount + shapes.length) → F128) (member : Fin shapes.length) :
    F128 :=
  weights (Fin.natAdd shape.claimCount member)

variable {shape : NativeShape} {shapes : List MemberShape}

/-- **The host summand** as a polynomial in the host's variables, for the weights `weights` of
the native claims and the members (native first, then members in order). Each native summand is
placed on the tail of the host's rounds, each member's summand on its own tail window, and each
is multiplied by its weight and by its idle selector:
$$\sum_i w_i \prod_{j < o_i} (1 - X_j) \, f_i(X_{o_i}, \ldots, X_{n-1}),$$
where $o_i$ is the first round of part $i$'s window and $n$ the number of host rounds.
`crates/binary-jolt-verifier/src/stages/hosted.rs::reduce` -/
def hostPolynomial (native : NativePart O shape) (members : HostedMembers O shapes)
    (weights : Fin (shape.claimCount + shapes.length) → F128) (data : O.Data) :
    MvPolynomial (Fin (hostRounds shape shapes)) F128 :=
  (∑ claim : Fin shape.claimCount,
      MvPolynomial.C (nativeWeight weights claim) *
        idleSelector (hostRounds shape shapes) (hostRounds shape shapes - shape.rounds) *
        tailEmbed (hostRounds shape shapes) shape.rounds (native.summand claim data)) +
    ∑ member : Fin shapes.length,
      MvPolynomial.C (memberWeight weights member) *
        idleSelector (hostRounds shape shapes)
          (hostRounds shape shapes - (shapes.get member).windowLength) *
        tailEmbed (hostRounds shape shapes) (shapes.get member).windowLength
          ((members member).summand data)

/-- The sum of a polynomial over the Boolean cube $\{0, 1\}^m$: the true value of a Sum-check
claim about it on the grid `![0, 1]`. -/
def cubeSum {arity : ℕ} (polynomial : MvPolynomial (Fin arity) F128) : F128 :=
  ∑ vertex : Fin arity → Fin 2,
    MvPolynomial.eval ((![0, 1] : Fin 2 → F128) ∘ vertex) polynomial

/-- A Mathlib polynomial with degree at most `bound` in each variable, as ArkLib's input
polynomial, a computable polynomial with that degree bound. -/
def inputOfBounded {arity : ℕ} (bound : ℕ)
    (polynomial : MvPolynomial (Fin arity) F128)
    (hBound : ∀ coordinate, polynomial.degreeOf coordinate ≤ bound) :
    Sumcheck.Input F128 bound arity :=
  ⟨polyRingEquiv.symm polynomial, fun coordinate => by
    rw [congrFun (CPoly.degreeOf_equiv (S := F128)) coordinate, ← CPoly.coe_polyRingEquiv,
      RingEquiv.apply_symm_apply]
    exact hBound coordinate⟩

/-- A Mathlib polynomial as ArkLib's input polynomial of degree bound `bound`, or the zero
polynomial if some variable exceeds the bound. The host summand always meets its bound
(`HostDegreeScheduleEq`), so the zero branch is never taken for it; the case split only lets the
summand be defined before that is proved. -/
def boundedInput {arity : ℕ} (bound : ℕ) (polynomial : MvPolynomial (Fin arity) F128) :
    Sumcheck.Input F128 bound arity :=
  open Classical in
  if hBound : ∀ coordinate, polynomial.degreeOf coordinate ≤ bound then
    inputOfBounded bound polynomial hBound
  else
    inputOfBounded bound 0 fun coordinate => by simp

/-- A Sum-check summand whose public statement is the summand itself, as a function of the
oracle data: the statement with `k` variables left is a polynomial in `k` variables for every
value of the data of the oracles `O`, and fixing a variable fixes it in every such polynomial.
The verifier never evaluates the statement on data it does not have: it only uses the final
statement through the oracles, as the summands of the merged batches do. -/
def symbolicSummand (O : OracleBundle) (bound : ℕ) : Summand F128 bound where
  Stmt variablesLeft := O.Data → Sumcheck.Input F128 bound variablesLeft
  Oracle _ := O
  poly statement data := statement data
  fixStmt challenge statement := fun data => (fixFirstVar challenge).f (statement data)
  fixOracle _ := OracleMap.id O
  poly_fix _ _ _ := rfl

/-- **The host summand** as an ArkLib Sum-check summand of degree bound `hostDegreeBound`, over
the oracles `O`: the statement is the host polynomial as a function of the oracle data, and it
records the challenges drawn so far (`Summand.recordChallenges`), so that the terminal check
reads the final point. -/
def hostSummand (O : OracleBundle) (shape : NativeShape) (shapes : List MemberShape) :
    Summand F128 (hostDegreeBound shape shapes) :=
  (symbolicSummand O (hostDegreeBound shape shapes)).recordChallenges

/-- The statement of `hostSummand` before the first round, for the weights `weights`: the host
polynomial for every value of the oracle data, and no challenge drawn yet. -/
def hostInitialStatement (native : NativePart O shape) (members : HostedMembers O shapes)
    (weights : Fin (shape.claimCount + shapes.length) → F128) :
    (hostSummand O shape shapes).Stmt (hostRounds shape shapes) :=
  (fun data => boundedInput (hostDegreeBound shape shapes)
    (hostPolynomial native members weights data), [])

/-- The challenges of the host's rounds, read from the list that `hostSummand` records, as a
point; missing coordinates are `0` (the list has one entry per round when the rounds are done). -/
def pointOfChallenges (total : ℕ) (challenges : List F128) : Fin total → F128 :=
  fun round => challenges.getD round 0

/-- **The view of member `member`** at the host's point `point`, with the reported native values
and member output claims. -/
def hostView (shape : NativeShape) (shapes : List MemberShape)
    (point : Fin (hostRounds shape shapes) → F128) (nativeValues : Fin shape.valueCount → F128)
    (memberOutputs : (member : Fin shapes.length) → Fin (shapes.get member).outputCount → F128)
    (member : Fin shapes.length) :
    HostView (shapes.get member).windowLength (shapes.get member).outputCount where
  windowPoint := tailPoint (shapes.get member).windowLength point
  ownOutputs := memberOutputs member
  hostPoint := List.ofFn point
  nativeValues := List.ofFn nativeValues
  memberOutputs := List.ofFn fun other => List.ofFn (memberOutputs other)

/-- The honest output claims of every member at the host's point `point`: each member's output
claims at its own point. -/
def honestMemberOutputs (shape : NativeShape) (members : HostedMembers O shapes)
    (data : O.Data) (point : Fin (hostRounds shape shapes) → F128) :
    (member : Fin shapes.length) → Fin (shapes.get member).outputCount → F128 :=
  fun member => (members member).outputs data (tailPoint (shapes.get member).windowLength point)

/-- **The value that the terminal check expects** at the host's final point `point`, from the
reported native values and the members' reported output claims: the sum of
`weight · idleScale · term` over the native claims and the members that do not defer. Each
member's term reads its view of the host (`hostView`).
`crates/binary-jolt-verifier/src/stages/hosted.rs::HostedRounds::check_terminal` -/
def expectedFinalValue (native : NativePart O shape) (members : HostedMembers O shapes)
    (weights : Fin (shape.claimCount + shapes.length) → F128)
    (point : Fin (hostRounds shape shapes) → F128) (nativeValues : Fin shape.valueCount → F128)
    (memberOutputs : (member : Fin shapes.length) → Fin (shapes.get member).outputCount → F128) :
    F128 :=
  (∑ claim : Fin shape.claimCount,
      nativeWeight weights claim * idleScale (hostRounds shape shapes - shape.rounds) point *
        native.term (tailPoint shape.rounds point) nativeValues claim) +
    ∑ member : Fin shapes.length,
      if (shapes.get member).defers then 0
      else
        memberWeight weights member *
          idleScale (hostRounds shape shapes - (shapes.get member).windowLength) point *
          (members member).expectedFinalClaim
            (hostView shape shapes point nativeValues memberOutputs member)

/-- The number of members that defer their final claim. -/
def deferralCount (shapes : List MemberShape) : ℕ :=
  (shapes.filter (·.defers)).length

/-- The first member that defers its final claim, if any.
`crates/binary-jolt-verifier/src/stages/hosted.rs::HostedRounds::check_terminal` -/
def deferredMember (shapes : List MemberShape) : Option (Fin shapes.length) :=
  (List.finRange shapes.length).find? fun member => (shapes.get member).defers

end BinaryJoltQed.Piop.Hosted
