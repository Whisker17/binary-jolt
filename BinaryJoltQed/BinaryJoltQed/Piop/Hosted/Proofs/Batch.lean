import BinaryJoltQed.Piop.Hosted.Proofs.Algebra
import BinaryJoltQed.Piop.Hosted.Proofs.Composition
import BinaryJoltQed.Piop.Hosted.Proofs.Codec
import BinaryJoltQed.Piop.Hosted.Proofs.Loop

/-!
# Combining the native and member claims

Random weights combine the native and hosted claims into one Sum-check target with a batching
error of at most $2^{-128}$.
-/

noncomputable section

namespace BinaryJoltQed.Piop.Hosted

open scoped ENNReal
open Interactive Interaction CoreDefinitions Verifier.Transcript

variable {O : OracleBundle} {shape : NativeShape} {shapes : List MemberShape}

/-- The weights and targets have one coordinate for every claim, in protocol order. -/
abbrev Weights (shape : NativeShape) (shapes : List MemberShape) :=
  Fin (shape.claimCount + shapes.length) → F128

/-- ArkLib keeps the public statements of the individual claims after batching. -/
abbrev Combined (shape : NativeShape) (shapes : List MemberShape) :=
  F128 × Weights shape shapes × (Fin (shape.claimCount + shapes.length) → Unit)

/-- The true claim vector in the same order as the coefficient draw. -/
def trueClaims (native : NativePart O shape) (members : HostedMembers O shapes)
    (data : O.Data) : Weights shape shapes :=
  Fin.addCases (fun i => cubeSum (native.summand i data))
    (fun i => cubeSum ((members i).summand data))

/-- The combined target agrees with the oracle data. -/
def combined (native : NativePart O shape) (members : HostedMembers O shapes) :
    Set (Combined shape shapes × O.Data) :=
  {x | x.1.1 = x.1.2.1 ⬝ᵥ trueClaims native members x.2}

/-- Draw independent weights and combine the input targets. -/
def drawWeights (shape : NativeShape) (shapes : List MemberShape) :
    Step O (Weights shape shapes) (Combined shape shapes)
      (Batching.combineClaimsProtocolSpec (Weights shape shapes)) :=
  fun claims => Batching.combineClaims (Stmt := fun _ => Unit) (B := O)
    (independentGenerator (Fin (shape.claimCount + shapes.length)) F128) Unit
    (fun i => (claims i, ()))

/-- The two blocks of the input language are exactly ArkLib's family of claims. -/
private theorem trueClaimsIff (native : NativePart O shape) (members : HostedMembers O shapes)
    (claims : Weights shape shapes) (data : O.Data) :
    (∀ i, claims i = trueClaims native members data i) ↔
      (claims, data) ∈ hostInputLanguage native members := by
  constructor
  · intro h
    exact ⟨fun i => by simpa [trueClaims] using h (Fin.castAdd shapes.length i),
      fun i => by simpa [trueClaims] using h (Fin.natAdd shape.claimCount i)⟩
  · intro h i
    refine Fin.addCases (m := shape.claimCount) (n := shapes.length) ?_ ?_ i
    · intro j
      simpa [trueClaims] using h.1 j
    · intro j
      simpa [trueClaims] using h.2 j

/-- The independent generator has error one over the field size. -/
theorem drawSecure (ok : Prop) (native : NativePart O shape) (members : HostedMembers O shapes) :
    Secure ok (drawWeights (O := O) shape shapes) (hostInputLanguage native members)
      (combined native members) (combined native members)
      (fun _ => (Fintype.card F128 : ℝ≥0∞)⁻¹) := by
  let value := fun i (_ : Unit) (d : O.Data) => trueClaims native members d i
  let gen := independentGenerator (Fin (shape.claimCount + shapes.length)) F128
  refine Secure.specialize (X := Weights shape shapes) (O := O)
    (input := hostInputLanguage native members)
    (s := fun _ => Batching.combineClaims (Stmt := fun _ => Unit) (B := O) gen Unit)
    (mid := fun _ => Batching.claimsLanguage (B := O) value)
    (fun claims i => (claims i, ())) (trueClaimsIff native members) fun _ => ?_
  constructor
  · exact fun _ => Batching.combineClaims_perfectlyComplete (B := O) value gen Unit
  · refine Batching.combineClaims_rbrSoundness (B := O) value gen
      (ε := (Fintype.card F128 : ℝ≥0∞)⁻¹) ?_
    intro v hv
    rw [prob_dotProduct_independentGenerator_eq_zero v hv, one_div]

/-- The host starts Sum-check with the combined claim. -/
theorem hostTarget (native : NativePart O shape) (members : HostedMembers O shapes)
    (weights : Weights shape shapes) (data : O.Data) :
    cubeSum (hostPolynomial native members weights data) =
      weights ⬝ᵥ trueClaims native members data := by
  rw [hostSum native members weights data, dotProduct, Fin.sum_univ_add]
  simp only [trueClaims, Fin.addCases_left, Fin.addCases_right, nativeWeight, memberWeight]

/-- For a valid prefix each member's window is exactly the prefix cube. -/
theorem prefixTarget (native : NativePart O shape) (members : HostedMembers O shapes)
    (exit : ℕ) (hs : PrefixShape shape shapes exit)
    (weights : Weights shape shapes) (data : O.Data) :
    cubeSum (prefixHeadPolynomial native members exit weights data) =
      weights ⬝ᵥ trueClaims native members data := by
  rw [(prefixSum native members exit hs.2.2.2.le weights data).1, dotProduct, Fin.sum_univ_add]
  simp only [trueClaims, Fin.addCases_left, Fin.addCases_right, nativeWeight, memberWeight]
  refine congrArg (_ + ·) (Finset.sum_congr rfl fun i _ => ?_)
  exact congrArg (weights (Fin.natAdd shape.claimCount i) * ·)
    (prefixMemberSum exit (members i) data (hs.2.1 _ (List.get_mem shapes i)))

/-- The final claim, specialized polynomial, and challenge history of a loop. -/
abbrev Final (O : OracleBundle) (bound : ℕ) :=
  F128 × (symbolicSummand O bound).recordChallenges.Stmt 0

/-- Start a fresh loop on a polynomial that depends on the attached data. -/
def runRounds {rounds : ℕ} (bound : ℕ) (schedule : Fin rounds → ℕ)
    (P : O.Data → MvPolynomial (Fin rounds) F128) :
    Step O F128 (Final O bound)
      (scheduledSumcheckProtocolSpec bound (degreeLeftOf schedule) rounds) :=
  fun t => scheduledSumcheck (symbolicSummand O bound).recordChallenges
    (degreeLeftOf schedule) rounds Unit (t, (fun o => boundedInput bound (P o), []))

/-- The loop preserves the pending claims and tests the sum at the recorded point. -/
def finalLanguage {rounds : ℕ} (bound : ℕ)
    (P : O.Data → MvPolynomial (Fin rounds) F128) (pending : O.Data → Prop) :
    Set (Final O bound × O.Data) :=
  {q | pending q.2 ∧ q.1.1 = MvPolynomial.eval (pointOfChallenges rounds q.1.2.2) (P q.2)}

/-- Each challenge is charged only its round degree, even when the loop has a larger bound. -/
theorem roundsSecure {rounds bound : ℕ} (ok : Prop) (schedule : Fin rounds → ℕ)
    (P : O.Data → MvPolynomial (Fin rounds) F128) (pending : O.Data → Prop)
    (pos : ∀ j, 1 ≤ schedule j) (fits : ∀ j, schedule j ≤ bound)
    (degree : ∀ data j, (P data).degreeOf j ≤ schedule j) :
    Secure ok (runRounds (O := O) bound schedule P)
      {q | pending q.2 ∧ q.1 = cubeSum (P q.2)}
      (finalLanguage bound P pending) (finalLanguage bound P pending)
      (scheduledRbrError bound (degreeLeftOf schedule) rounds) :=
  ⟨fun _ => scheduledPerfectlyComplete (O := O) schedule P pending pos fits degree codecRecovers,
    scheduledSound (O := O) schedule P pending pos fits degree decodedDegree⟩

end BinaryJoltQed.Piop.Hosted
