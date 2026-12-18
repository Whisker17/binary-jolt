import BinaryJoltQed.Piop.Integer.Exponent.Proofs.Query
import BinaryJoltQed.Piop.Integer.Exponent.Proofs.Local
import BinaryJoltQed.Piop.Integer.Exponent.Proofs.Moves
import BinaryJoltQed.Piop.Integer.Exponent.Proofs.Collisions

/-!
# Security of the optional commitment and the terminal disclosure

After the optional commitment, the terminal check reduces the bit query to product and parity
identities fixed before the first random point.
-/

namespace BinaryJoltQed.Piop.Integer.ExponentModel

open BF128Ghash (ConcreteBF128Ghash)
local notation "F" => ConcreteBF128Ghash

open Interactive Interaction OracleComp Choreo
open scoped ENNReal

variable (s : LeafSources) (a : ExponentSchedule s.system.logBits)
  (mode : Option (AdvicePlacement s))
local notation "D" => OracleBundle.Data (exponentOracles s a)
local notation "V" => Fin (2 ^ a.columnLog a.terminal) → Word

/-- Uniform round-by-round soundness composes with the concatenated schedule. -/
theorem uniform_bind {X Y Z : Type} {B C E : OracleBundle} {p r : OracleProtocolSpec}
    [HasUniformChallenges p] [HasUniformChallenges r]
    {S : OracleScript X B Y C p} {T : OracleScript Y C Z E r}
    {L : Set (X × B.Data)} {M : Set (Y × C.Data)} {N : Set (Z × E.Data)}
    {e : ChallengeNode oracleRoles p → ℝ≥0∞} {f : ChallengeNode oracleRoles r → ℝ≥0∞}
    (hs : (oracleVerifier S).rbrSoundnessUsing L M ⟨uniformDraw p⟩ e)
    (ht : (oracleVerifier T).rbrSoundnessUsing M N ⟨uniformDraw r⟩ f) :
    (oracleVerifier fun x => (S x).bind T).rbrSoundnessUsing L N
      ⟨uniformDraw (PFunctor.FreeM.append p fun _ => r)⟩
      (combineDraw (m := fun _ => ℝ≥0∞) oracleRoles p (fun _ => r) e (fun _ => f)) := by
  rw [uniformDraw_append]
  exact rbrSoundnessUsing_bind S T hs ht

/-- Fix the current public statement while proving security of the remaining moves. -/
theorem specialize_sound {X Y Z : Type} {B C : OracleBundle} {p : OracleProtocolSpec}
    [HasUniformChallenges p] {L : Set (X × B.Data)} {M : Set (Z × C.Data)}
    {e : ChallengeNode oracleRoles p → ℝ≥0∞} (T : X → OracleScript Y B Z C p) (f : X → Y)
    (K : X → Set (Y × B.Data)) (hk : ∀ x d, (f x,d) ∈ K x → (x,d) ∈ L)
    (ht : ∀ x, (oracleVerifier (T x)).rbrSoundnessUsing (K x) M ⟨uniformDraw p⟩ e) :
    (oracleVerifier fun x => T x (f x)).rbrSoundnessUsing L M ⟨uniformDraw p⟩ e := by
  refine local_sound _ _ _ _ fun x d h => ⟨_,_,_,_,T x,K x,M,f x,d,mt (hk x d) h,ht x,?_⟩
  intro tr ha
  rw [oracleVerifier_validAcceptance_iff] at ha ⊢
  exact ha

/-- The bit query after a possibly empty extension of the oracle bundle. -/
def extended (present : Bool) :
    Set (BitQuery s.system × (frontBundle s a present).Data) :=
  {i | (i.1, configuredData s a present i.2) ∈ inputLanguage s a mode}

/-- The commitment can append arbitrary bits without changing the configured input. -/
theorem payload_sound (present : Bool) :
    (oracleVerifier (sendPayload s a present)).rbrSoundnessUsing (inputLanguage s a mode)
      (extended s a mode present) ⟨uniformDraw (payloadProtocolSpec a present)⟩ (fun _ => 0) := by
  refine RBRSoundnessTree.oracleVerifier_rbrSoundnessUsing _ _ _ _ _ fun ⟨z,d⟩ hn => ?_
  cases present with
  | false =>
    refine .done fun _ ha => hn ?_
    exact ((oracleVerifier_validAcceptance_iff (sendPayload s a false) z d ⟨⟩ _).mp ha).2
  | true =>
    refine .oracleKeep fun b => .done fun _ ha => hn ?_
    exact ((oracleVerifier_validAcceptance_iff (sendPayload s a true) z d ⟨b, ⟨⟩⟩ _).mp ha).2

/-- An honest commitment gives the expected payload whenever one is required. -/
theorem payload_complete (present : Bool) (he : present = a.hasAuxiliary) :
    PerfectlyComplete (sendPayload s a present) (exponentRelation s a)
      {o | let data := configuredData s a present o.1.2
           ((o.1.1, data), ()) ∈ exponentRelation s a ∧
           (0 < a.nonterminalCount → auxiliaryData s a present o.1.2 =
             a.honestPayload o.1.1.point (s.bitsOf data))} := by
  rintro ⟨z,d⟩ w h obs ho
  cases present with
  | false =>
    simp only [jointRun, sendPayload, emptyFront, withInputOracles] at ho
    obtain rfl := OracleComp.eq_of_mem_support_pure _ ho
    exact ⟨rfl, h, fun hn => by simp [ExponentSchedule.hasAuxiliary, hn] at he⟩
  | true =>
    simp only [jointRun, sendPayload, withInputOracles] at ho
    obtain rfl := OracleComp.eq_of_mem_support_pure _ ho
    exact ⟨rfl, h, fun _ => rfl⟩

variable (z : BitQuery s.system)

/-- Both families of identities are fixed before the first random point. -/
def ForestHolds (v : V) (d : D) : Prop :=
  RootsHold a z.point (entries s a mode d) v ∧ Parities a z.point (entries s a mode d) v

/-- The target check reduces the bit query to the product and parity identities. -/
theorem terminal_sound :
    (oracleVerifier (fun _ : Unit => terminalCheck s a z)).rbrSoundnessUsing
      {i | (z, i.2) ∈ extended s a mode a.hasAuxiliary}
      {o | ForestHolds s a mode z o.1 o.2}
      ⟨uniformDraw (terminalPartialsProtocolSpec a)⟩ (fun _ => 0) := by
  refine RBRSoundnessTree.oracleVerifier_rbrSoundnessUsing _ _ _ _ _ fun ⟨_,d⟩ hn =>
    .messageKeep fun v => .done fun _ ha => hn ?_
  obtain ⟨hc, hr, hp⟩ := (oracleVerifier_validAcceptance_iff
    (fun _ : Unit => terminalCheck s a z) () d ⟨v, ⟨⟩⟩ _).mp ha
  have hm : 0 < z.prime ∧ a.AdmitsModulus z.prime :=
    of_decide_eq_true (hc _ List.mem_cons_self)
  have ht : a.terminalTarget z.point v = z.value :=
    of_decide_eq_true (hc _ (List.mem_cons_of_mem _ List.mem_cons_self))
  exact query_of_checks s a mode z d v hm.1 hm.2 ht hr hp

/-- On the honest payload the verifier accepts the disclosed partials. -/
theorem terminal_complete :
    PerfectlyComplete (fun _ : Unit => terminalCheck s a z)
      {i | HonestInput s a z i.1.2} {o | ExactWords s a z o.1.1 o.1.2} := by
  rintro ⟨_,d⟩ w h obs ho
  change HonestInput s a z d at h
  simp only [jointRun, terminalCheck, withInputOracles, jointRunAux_send,
    liftUnif_pure, pure_bind, jointRunAux_finish, simulateQ_pure] at ho
  obtain rfl := OracleComp.eq_of_mem_support_pure _ ho
  refine ⟨?_, exact_honest s a z d h⟩
  have hm : 0 < z.prime ∧ a.AdmitsModulus z.prime := ⟨h.1.1, h.1.2.1⟩
  erw [decide_eq_true hm, decide_eq_true (honest_target s a z d h)]
  rfl

end BinaryJoltQed.Piop.Integer.ExponentModel
