import BinaryJoltQed.Piop.Router.Slots.Proofs.Certificates
import BinaryJoltQed.Piop.Router.Slots.Proofs.Restriction
import BinaryJoltQed.Piop.Router.Slots.Proofs.Gathers

/-!
# Carrying a deferred check through the shared sumcheck rounds

The slot challenges restrict a deferred polynomial of degree at most two in each slot variable
to the point reported by the native router.
-/

namespace BinaryJoltQed.Piop.Router.Slots

open Interactive Interaction OracleComp Sumcheck MvPolynomial
open BinaryJoltQed.Verifier BinaryJoltQed.Verifier.Transcript
open Integer.Bridge (wordBits)
open scoped ENNReal NNReal

attribute [local instance] SpartanOuter.fieldComparison SpartanOuter.lawfulFieldComparison

noncomputable section

/-- The verifier's round claim and the prover's message do not affect the recorded draw. -/
private theorem track_rounds {b : ℕ} (S : Summand F128 b)
    (codec : ℕ → Codec F128 b) (degree : ℕ → ℕ)
    (bad : ∀ k, S.Stmt k → (S.Oracle k).Data → Prop) (n : ℕ)
    (step : ∀ k < n, ∀ x : S.Stmt (k + 1), ∀ d, ¬ bad (k + 1) x d →
      Pr{let a ← $ᵗ F128}[bad k (S.fixStmt a x) ((S.fixOracle a).f d)] ≤
        (((degree k : ℝ≥0) / Fintype.card F128 : ℝ≥0) : ℝ≥0∞))
    (input : F128 × S.Stmt n) (data : (S.Oracle n).Data) :
    Tracks (Choreo.repeatDown (T := fun k => F128 × S.Stmt k) (B := S.Oracle)
      (W := fun _ => Unit) (p := fun k => (codec k).roundProtocolSpec) n
      (fun k => S.roundWith ![0, 1] (codec k) k Unit)
      (S.sumcheckWith ![0, 1] (codec 0) 0 Unit) input) data (bad n input.2 data)
      (fun out d => bad 0 out.2 d)
      (Choreo.repeatDownNodes (M := fun _ => ℝ≥0∞) n OracleProtocolSpec.done
        (fun k _ => (((degree k : ℝ≥0) / Fintype.card F128 : ℝ≥0) : ℝ≥0∞)) fun _ => 0) := by
  induction n with
  | zero => exact ⟨.done fun h => h⟩
  | succ n ih =>
    rw [Choreo.repeatDown_succ, Choreo.repeatDownNodes]
    apply Tracks.bind (mid := fun out d => bad n out.2 d)
    · refine ⟨.messageKeep fun msg => .oracleChallenge
        (fun a => bad n (S.fixStmt a input.2) ((S.fixOracle a).f data)) ?_
        (fun a => .done fun h => h)⟩
      exact step n (Nat.lt_succ_self n) input.2 data
    · exact ih (fun k hk => step k (Nat.lt_succ_of_lt hk))

variable {m : ℕ} {O : OracleBundle} {domain : TraceDomain}

/-- The invariant is vacuous on malformed histories, which no honest challenge recording creates. -/
private theorem track_history (p : MvPolynomial (Fin slotCount ⊕ Fin m) F128)
    (deg : ∀ i, p.degreeOf (.inl i) ≤ 2) (prior xs : List F128) (k n : ℕ)
    (total : prior.length + n ≤ slotCount) (d : ℕ) (hd : 2 ≤ d)
    (hn : ¬ (xs.length + (k + 1) ≠ n ∨ vanished p (prior ++ xs))) :
    Pr{let a ← $ᵗ F128}[(xs ++ [a]).length + k ≠ n ∨ vanished p (prior ++ (xs ++ [a]))] ≤
      (((d : ℝ≥0) / Fintype.card F128 : ℝ≥0) : ℝ≥0∞) := by
  push Not at hn
  have len : ∀ a : F128, (xs ++ [a]).length + k = n := by
    intro a
    rw [List.length_append, List.length_singleton]
    omega
  simp only [len, ne_eq, not_true_eq_false, false_or, ← List.append_assoc]
  exact vanished_step p deg _ (by rw [List.length_append]; omega) hn.2 d hd

/-- A scheduled prefix or suffix records a fresh list, following the earlier slots. -/
private theorem track_scheduled (p : O.Data → MvPolynomial (Fin slotCount ⊕ Fin m) F128)
    (deg : ∀ d i, (p d).degreeOf (.inl i) ≤ 2)
    (prior : List F128) (b n : ℕ) (ds : Fin n → ℕ) (hd : ∀ i, 2 ≤ ds i)
    (total : prior.length + n ≤ slotCount)
    (input : F128 × ((O.Data → Sumcheck.Input F128 b n) × List F128))
    (data : O.Data) :
    Tracks (Hosted.scheduledSumcheck (Hosted.symbolicSummand O b).recordChallenges
        (Hosted.degreeLeftOf ds) n Unit input) data
      (input.2.2.length + n ≠ n ∨ vanished (p data) (prior ++ input.2.2))
      (fun out d => out.2.2.length + 0 ≠ n ∨ vanished (p d) (prior ++ out.2.2))
      (Hosted.scheduledRbrError b (Hosted.degreeLeftOf ds) n) := by
  apply track_rounds (Hosted.symbolicSummand O b).recordChallenges
    (fun k => Hosted.scheduledCodec b (Hosted.degreeLeftOf ds k)) (Hosted.degreeLeftOf ds)
    (fun k x d => x.2.length + k ≠ n ∨ vanished (p d) (prior ++ x.2))
  intro k hk x d hn
  exact track_history (p d) (deg d) prior x.2 k n total _
    (by rw [Hosted.degreeLeftOf, dite_eq_left hk]; exact hd _) hn

/-- Ignored coefficient draws preserve the current state. -/
private theorem track_challenge {A C : Type} [SampleableType C] {q : OracleProtocolSpec}
    [Choreo.HasUniformChallenges q] {k : C → Choreo .oracle (.base O) O Unit Unit A q}
    {data : O.Data} {state : Prop} {post : A → O.Data → Prop}
    {err : Errors (OracleProtocolSpec.challenge C q)}
    (next : ∀ c, Tracks (k c) data state post (errChild oracleRoles err c)) :
    Tracks (.challenge C k) data state post err := by
  classical
  refine ⟨.oracleChallenge (fun _ => state) ?_ (fun c => Classical.choice (next c))⟩
  intro hn
  simp [hn]

/-- Replace a state by any condition whose failure implies failure of the state. -/
private theorem Tracks.start {A : Type} {q : OracleProtocolSpec} [Choreo.HasUniformChallenges q]
    {s : Choreo .oracle (.base O) O Unit Unit A q} {d : O.Data} {state prior : Prop}
    {post : A → O.Data → Prop} {err : Errors q} (cert : Tracks s d state post err)
    (h : ¬ prior → ¬ state) : Tracks s d prior post err := by
  obtain ⟨tree⟩ := cert
  exact ⟨tree.weaken h (fun _ hv => hv)⟩

/-- The native loop records the slot draws directly in its dependent statement. -/
private theorem native_tracks (routing : NativeRouting domain O)
    (p : O.Data → MvPolynomial (Fin slotCount ⊕ Fin m) F128)
    (deg : ∀ d i, (p d).degreeOf (.inl i) ≤ 2)
    (input : Input domain) (data : O.Data) :
    Tracks (nativeProtocol domain routing input) data (p data = 0)
      (fun out d => restrictSlots (p d) out.claims.slotPoint = 0) routerSlotsRoundError := by
  unfold nativeProtocol
  apply track_challenge
  intro c
  apply track_challenge
  intro β
  have cert := track_rounds (slotSummand routing) (fun _ => quadraticCodec) (fun _ => 2)
    (fun _ x d => vanished (p d) x.fixed) slotCount
    (fun k _ x d hn => vanished_step (p d) (deg d) x.fixed
      (by have := x.length_fixed; omega) hn 2 le_rfl)
    (β * slotClaim input c, initialStatement input c β) data
  refine Tracks.bind (cert.start (fun hn h => hn ((vanished_nil _).mp h))) ?_
  rintro ⟨e, x⟩ d
  refine ⟨.messageKeep fun _ => .done fun hn hz => hn ?_⟩
  apply vanished_full (p d) x.fixed x.point x.length_fixed _ hz
  intro i
  have hi : i.val < x.fixed.length := by have := x.length_fixed; omega
  simp [SlotStatement.point, List.getD, hi]

/-- A public exit message carries the current state unchanged to every continuation. -/
private theorem track_message {A X : Type} {q : OracleProtocolSpec}
    [Choreo.HasUniformChallenges q] {k : X → Choreo .oracle (.base O) O Unit Unit A q}
    {msg : Unit → O.Data → ProbComp ((_ : X) × Unit)}
    {data : O.Data} {state : Prop} {post : A → O.Data → Prop}
    {err : Errors (OracleProtocolSpec.message X fun _ => q)}
    (next : ∀ x, Tracks (k x) data state post (errChild oracleRoles err x)) :
    Tracks (.send X msg k) data state post err :=
  ⟨.messageKeep fun x => Classical.choice (next x)⟩

/-- Every shared round includes the native degree, regardless of the other members. -/
private theorem head_degree (shapes : List Hosted.MemberShape) (i : Fin wordBits) :
    2 ≤ Hosted.prefixDegreeSchedule slotsShape shapes wordBits i := by
  induction shapes with
  | nil => exact Finset.le_sup (f := slotsShape.degrees) (Finset.mem_univ (0 : Fin slotCount))
  | cons _ _ ih => exact le_trans ih (le_max_right _ _)

/-- Concatenation puts the head and tail challenges in the native order. -/
private theorem prefix_full (p : MvPolynomial (Fin slotCount ⊕ Fin m) F128)
    (xs ys : List F128) (hx : xs.length = wordBits) (hy : ys.length = slotCount - wordBits)
    (hz : restrictSlots p (Hosted.prefixPoint wordBits (Hosted.pointOfChallenges wordBits xs)
      (Hosted.pointOfChallenges (slotCount - wordBits) ys)) = 0) :
    vanished p (xs ++ ys) := by
  apply vanished_full p _ _ (by rw [List.length_append, hx, hy]; decide) _ hz
  intro i
  unfold Hosted.prefixPoint Hosted.pointOfChallenges List.getD
  split
  · rw [List.getElem?_append_left (by omega)]
  · rw [List.getElem?_append_right (by omega), hx]

/-- The exit splits the history into six shared rounds and eleven native rounds. -/
private theorem prefix_tracks (native : Hosted.NativePart O slotsShape)
    {shapes : List Hosted.MemberShape} (gathers : Gathers O shapes)
    (p : O.Data → MvPolynomial (Fin slotCount ⊕ Fin m) F128)
    (deg : ∀ d i, (p d).degreeOf (.inl i) ≤ 2)
    (claims : Fin (1 + shapes.length) → F128) (data : O.Data) :
    Tracks (Hosted.prefixProtocol native gathers wordBits claims) data (p data = 0)
      (fun out d => restrictSlots (p d) out.1 = 0)
      (Hosted.prefixRbrError slotsShape shapes wordBits) := by
  unfold Hosted.prefixProtocol Hosted.prefixRbrError
  apply Tracks.bind (mid := fun _ d => p d = 0)
  · refine ⟨.oracleChallenge (fun _ => p data = 0) ?_ (fun _ => .done fun h => h)⟩
    intro hn
    simp [hn]
  rintro ⟨target, weights, _⟩ d
  apply Tracks.bind (mid := fun out d => out.2.2.length + 0 ≠ wordBits ∨
    vanished (p d) ([] ++ out.2.2))
  · refine (track_scheduled p deg [] _ wordBits _ (head_degree shapes) (by decide) _ d).start ?_
    simp [vanished_nil]
  rintro ⟨claim, _, xs⟩ d
  by_cases hx : xs.length = wordBits
  case neg => exact Tracks.of_true (Or.inl hx)
  apply track_message
  intro exitValue
  apply Tracks.bind (mid := fun out d => out.2.2.length + 0 ≠ slotsShape.rounds - wordBits ∨
    vanished (p d) (xs ++ out.2.2))
  · have le : 2 ≤ Hosted.nativeMaxDegree slotsShape :=
      Finset.le_sup (f := slotsShape.degrees) (Finset.mem_univ (0 : Fin slotCount))
    refine (track_scheduled p deg xs _ _ (Hosted.prefixTailDegreeSchedule slotsShape wordBits)
      (fun _ => le) (by rw [hx]; decide) _ d).start ?_
    simp [hx]
  rintro ⟨finalClaim, _, ys⟩ d
  refine ⟨.messageKeep fun _ => .done fun hn hz => hn (Or.inr ?_)⟩
  exact prefix_full (p d) xs ys hx (of_not_not fun h => hn (Or.inl h)) hz

/-- The outer coefficient draw and the output projection preserve the native slot point. -/
private theorem prefixed_tracks (routing : NativeRouting domain O)
    {shapes : List Hosted.MemberShape} (gathers : Gathers O shapes)
    (p : O.Data → MvPolynomial (Fin slotCount ⊕ Fin m) F128)
    (deg : ∀ d i, (p d).degreeOf (.inl i) ≤ 2)
    (input : GatheredInput domain shapes.length) (data : O.Data) :
    Tracks (prefixedProtocol domain routing gathers input) data (p data = 0)
      (fun out d => restrictSlots (p d) out.claims.slotPoint = 0)
      (prefixedRoundError shapes) := by
  unfold prefixedProtocol
  apply track_challenge
  intro c
  refine Tracks.bind (prefix_tracks (slotsNative routing input.input c) gathers p deg
    (prefixClaims input c) data) ?_
  exact fun _ _ => ⟨.done fun h => h⟩

/-- Either configured script restricts a single polynomial at its native output point. -/
theorem track_configured (routing : NativeRouting domain O)
    (shapes : List Hosted.MemberShape) (gathers : Gathers O shapes)
    (p : O.Data → MvPolynomial (Fin slotCount ⊕ Fin m) F128)
    (deg : ∀ d i, (p d).degreeOf (.inl i) ≤ 2) :
    (Choreo.oracleVerifier (configuredProtocol domain routing shapes gathers)).rbrSoundnessUsing
      {x | p x.2 = 0}
      {y | restrictSlots (p y.2) (nativeOutput domain shapes y.1).claims.slotPoint = 0}
      ⟨Choreo.uniformDraw (configuredProtocolSpec shapes)⟩ (configuredRoundError shapes) := by
  apply sound_of_tracks (fun _ d => p d = 0)
    (fun y d => restrictSlots (p d) (nativeOutput domain shapes y).claims.slotPoint = 0)
  cases shapes with
  | nil => exact native_tracks routing p deg
  | cons m ms => exact prefixed_tracks routing gathers p deg

end

end BinaryJoltQed.Piop.Router.Slots
