import BinaryJoltQed.Piop.Memory.Read.Proofs.Certificate
import BinaryJoltQed.Piop.Memory.Read.Proofs.MemberClaims

/-! Simultaneous restriction of the three Sum-check members and the mirror claims. -/

noncomputable section

namespace BinaryJoltQed.Piop.Memory.Read

open Interactive Interaction Sumcheck Matrix
open BinaryJoltQed.Protocol BinaryJoltQed.Verifier BinaryJoltQed.Verifier.Transcript
open BinaryJoltQed.Protocol.EvalContext (mleAt)
open PFunctor FreeM OracleComp
open scoped ENNReal NNReal

open Sumcheck.Impl.Representation (evaluate toMessage evaluate_eq)

attribute [local instance] fieldComparison lawfulFieldComparison

/-- A side condition that can share the challenges of a cubic Sum-check. -/
structure CarriesThroughRounds (M : List F128 → Prop) : Prop where
  keep : ∀ l, M l → ∀ r, M (l ++ [r])
  bound : ∀ l, ¬ M l → {r | M (l ++ [r])}.ncard ≤ 3

/-- Convert the count of exceptional challenges to the codec's error convention. -/
private theorem cubic_bound (p : F128 → Prop) (h : {x | p x}.ncard ≤ 3) :
    Pr{let x ← $ᵗ F128}[p x] ≤ (((3 : ℕ) : ℝ≥0) / Fintype.card F128 : ℝ≥0) := by
  classical
  rw [ENNReal.coe_div (by simp), ENNReal.coe_natCast, ENNReal.coe_natCast,
    SampleableType.prEvent_uniformSample_le_div_iff]
  rw [Set.ncard_eq_toFinset_card] at h
  simpa using h

section Loop

variable (S : Summand F128 3) (o : ∀ k, (S.Oracle k).Data)
  (H M : ∀ k, S.Stmt k → Prop)

/-- The script preserves the oracle data, the statement shape and a side condition. -/
private structure RoundInvariant : Prop where
  tables : ∀ k r, (S.fixOracle (k := k) r).f (o (k + 1)) = o k
  shape : ∀ k r x, H (k + 1) x → H k (S.fixStmt r x)
  keep : ∀ k r x, M (k + 1) x → M k (S.fixStmt r x)
  bound : ∀ k x, ¬ M (k + 1) x → {r | M k (S.fixStmt r x)}.ncard ≤ 3

/-- A false sum and its decoded cubic agree with the honest polynomial on at most three draws. -/
private theorem round_agreement (k : ℕ) (t : F128) (x : S.Stmt (k + 1))
    (msg : cubicCodec.Msg) (bad : ((t, x), o (k + 1)) ∉ S.language ![0, 1] (k + 1)) :
    let g := cubicCodec.decode (Rule.grid ![0, 1]) t msg
    Pr{let r ← $ᵗ F128}[((evaluate F128 3 g r, S.fixStmt r x),
      (S.fixOracle r).f (o (k + 1))) ∈ S.language ![0, 1] k] ≤
        (((3 : ℕ) : ℝ≥0) / Fintype.card F128 : ℝ≥0) := by
  let D : Fin 2 → F128 := ![0, 1]
  let g := cubicCodec.decode (Rule.grid D) t msg
  have determines : cubicCodec.Determines (Rule.grid D) :=
    (Codec.omitCoeff_determines_iff _ _).mpr (Rule.coeffWeight_boolean_of_ne_zero one_ne_zero)
  have hsum : ∑ i, evaluate F128 3 g (D i) = t := by
    rw [← Rule.apply_grid]
    exact determines _ _
  let honest := roundMessage 3 D (S.poly x (o (k + 1)))
  obtain ⟨a, ha⟩ : ∃ a, evaluate F128 3 honest (D a) ≠ evaluate F128 3 g (D a) := by
    by_contra! same
    exact bad ((sum_evaluate_roundMessage 3 D _).symm.trans
      ((Finset.sum_congr rfl fun i _ => same i).trans hsum))
  refine (prEvent_mono _ _ _ fun r hr => ?_).trans (Probability.prob_agreement_of_sum_ne {D a}
    (toMessage F128 3 honest) (toMessage F128 3 g) (by simpa [← evaluate_eq] using ha))
  unfold honest
  rw [← evaluate_eq, ← evaluate_eq, evaluate_roundMessage_eq_sum_fixFirstVar,
    ← S.poly_fixStmt_fixOracle]
  exact hr

/-- The next state includes the shape even on malicious transcripts. -/
private def roundState (k : ℕ) (y : F128 × S.Stmt k) : Prop :=
  (y, o k) ∈ S.language ![0, 1] k ∧ H k y.2 ∧ M k y.2

/-- One round carries the conjunction at the larger of the two error bounds. -/
private theorem round_certificate (laws : RoundInvariant S o H M)
    (k : ℕ) (t : F128) (x : S.Stmt (k + 1)) (hx : H (k + 1) x) :
    Certificate (S.roundWith ![0, 1] cubicCodec k Unit (t, x)) (o (k + 1)) (o k)
      (roundState S o H M (k + 1) (t, x)) (roundState S o H M k)
      (fun _ => (((3 : ℕ) : ℝ≥0) / Fintype.card F128 : ℝ≥0)) := by
  constructor
  · rintro ⟨_, r, ⟨⟩⟩
    exact laws.tables k r
  · let inv := fun n (y : S.Stmt n) (data : (S.Oracle n).Data) (_ : Unit) =>
      data = o n ∧ H n y ∧ M n y
    have preserved : S.IsFixInvariant inv := by
      rintro n r y _ _ ⟨rfl, shape, side⟩
      exact ⟨laws.tables n r, laws.shape n r y shape, laws.keep n r y side⟩
    have lawful : cubicCodec.Lawful (Rule.grid ![0, 1]) :=
      (Codec.omitCoeff_lawful_iff _ _).mpr (Rule.coeffWeight_boolean_of_ne_zero one_ne_zero)
    intro hp obs hobs
    obtain ⟨ok, valid, same, shape, side⟩ :=
      S.roundWith_perfectlyComplete ![0, 1] cubicCodec lawful k inv preserved
        ((t, x), o (k + 1)) () ⟨hp.1, rfl, hp.2⟩ obs hobs
    refine ⟨ok, same, ?_, shape, side⟩
    rw [← same]
    exact valid
  · refine ⟨.messageKeep fun msg => ?_⟩
    let g := cubicCodec.decode (Rule.grid ![0, 1]) t msg
    let next := fun r => roundState S o H M k (evaluate F128 3 g r, S.fixStmt r x)
    refine .oracleChallenge next (fun bad => ?_) fun _ => .done fun hn h => hn h.2
    by_cases side : M (k + 1) x
    · have hbad := round_agreement S o k t x msg (fun valid => bad ⟨valid, hx, side⟩)
      refine (prEvent_mono _ _ _ fun r hr => ?_).trans hbad
      rw [laws.tables]
      exact hr.1
    · exact (prEvent_mono _ _ _ fun _ h => h.2.2).trans (cubic_bound _ (laws.bound k x side))

/-- Iterate the joint invariant and apply the terminal test on reachable statements. -/
private theorem rounds_certificate (laws : RoundInvariant S o H M)
    (Q : F128 × S.Stmt 0 → Prop)
    (terminal : ∀ y, H 0 y.2 → (roundState S o H M 0 y ↔ Q y))
    (k : ℕ) (y : F128 × S.Stmt k) (hy : H k y.2) :
    Certificate (S.sumcheckWith ![0, 1] cubicCodec k Unit y) (o k) (o 0)
      (roundState S o H M k y) Q (cubicCodec.sumcheckRbrError k) := by
  induction k with
  | zero =>
    refine Certificate.finish rfl ?_
    erw [Choreo.VerifierComp.eval_pure]
    simpa using terminal y hy
  | succ k ih =>
    rcases y with ⟨t, x⟩
    refine Certificate.bindWhere (k := S.sumcheckWith ![0, 1] cubicCodec k Unit)
      (δ := cubicCodec.sumcheckRbrError k) (H := fun z => H k z.2)
      (round_certificate S o H M laws k t x hy) ?_ (fun _ hz => hz.2.1) ih
    rintro ⟨_, r, ⟨⟩⟩
    exact laws.shape k r x hy

end Loop

/-- All three members retain the same challenges, coefficients and side condition. -/
theorem readRounds_certificate (config : ReadConfig) (oracle : OracleBundle)
    (bitsOf : oracle.Data → ReadBits config) {plan : PortPlan}
    (hooks : PortHooks config oracle plan) (data : oracle.Data)
    (p : Fin 6 → F128) (r₃ : Fin config.logT → F128) (τ : Fin config.logKRam → F128)
    (γ : Fin 3 → F128) (draws : PortDraws config.logKRam plan) (β : Fin 3 → F128) (s : F128)
    (P : Prop) (M : List F128 → Prop) (carry : CarriesThroughRounds M) :
    let S := readBatch config oracle bitsOf hooks p r₃ τ γ draws
    let n := config.logKRam + config.logT
    let start := (s, (β, fun _ : Fin 3 => initialStatement config))
    Certificate (S.sumcheckWith ![0, 1] cubicCodec n Unit start)
      (fun _ => data) (fun _ => data)
      ((start, fun _ => data) ∈ S.language ![0, 1] n ∧ P ∧ M [])
      (fun y => ((y.1, (β, fun _ => y.2.2 0)), fun _ => data) ∈ S.language ![0, 1] 0 ∧
        P ∧ M (y.2.2 0).val) (cubicCodec.sumcheckRbrError n) := by
  intro S n start
  let o : ∀ k, (S.Oracle k).Data := fun _ _ => data
  let H : ∀ k, S.Stmt k → Prop := fun _ x => x.1 = β ∧ x.2 = fun _ => x.2 0
  let side : ∀ k, S.Stmt k → Prop := fun _ x => P ∧ M (x.2 0).val
  have laws : RoundInvariant S o H side := by
    constructor
    · exact fun _ _ => rfl
    · rintro k r ⟨w, points⟩ ⟨hβ, same⟩
      refine ⟨hβ, funext fun i => Subtype.ext ?_⟩
      exact congrArg (fun z => z.val ++ [r]) (congrFun same i)
    · exact fun _ r _ h => ⟨h.1, carry.keep _ h.2 r⟩
    · intro k x hn
      by_cases hp : P
      · refine le_trans ?_ (carry.bound (x.2 0).val (fun h => hn ⟨hp, h⟩))
        exact Set.ncard_le_ncard fun _ h => h.2
      · have empty : {r | side k (S.fixStmt r x)} = ∅ :=
          Set.eq_empty_of_forall_notMem fun _ h => hp h.1
        rw [empty, Set.ncard_empty]
        exact Nat.zero_le _
  have initial : H n start.2 := ⟨rfl, rfl⟩
  refine Certificate.congr (rounds_certificate S o H side laws (fun y =>
    ((y.1, (β, fun _ => y.2.2 0)), fun _ => data) ∈ S.language ![0, 1] 0 ∧
        P ∧ M (y.2.2 0).val) ?_ n start initial) ?_
    (fun _ => Iff.rfl)
  · rintro ⟨t, w, points⟩ shape
    unfold roundState
    have same : (w, points) = (β, fun _ => points 0) := Prod.ext shape.1 shape.2
    have eq : (t, w, points) = (t, β, fun _ => points 0) := congrArg (t, ·) same
    rw [and_iff_right shape]
    exact and_congr (iff_of_eq (congrArg (fun z => (z, o 0) ∈ S.language ![0, 1] 0) eq)) Iff.rfl
  · exact ⟨fun h => ⟨h.1, initial, h.2⟩, fun h => ⟨h.1, h.2.2⟩⟩

end BinaryJoltQed.Piop.Memory.Read
