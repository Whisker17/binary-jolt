import BinaryJoltQed.Piop.Memory.Read.Proofs.Factors
import BinaryJoltQed.Exec.Bridge

/-!
# The terminal identity of the memory read batch

The equality kernel splits across address and cycle coordinates. For the register member it
splits once more, between the low placement coordinates and the five register coordinates.
The endpoint terms then give exactly the extra read and write terms of the RAM member.
-/

noncomputable section

namespace BinaryJoltQed.Piop.Memory.Read

open Interactive Matrix
open BinaryJoltQed.Protocol BinaryJoltQed.Verifier BinaryJoltQed.Verifier.Transcript
open BinaryJoltQed.Protocol.EvalContext (mleAt)

section Interpolation

variable {n m l : ℕ}

/-- The low-first integer indexing of a Boolean table gives ArkLib's multilinear extension. -/
theorem cubeValue_eq_eval_MLE (x : Fin n → F128) (f : (Fin n → Fin 2) → F128) :
    cubeValue x f = MvPolynomial.eval x (MvPolynomial.MLE f) := by
  rw [cubeValue, mleAt, ← finFunctionFinEquiv.sum_comp, MvPolynomial.MLE_eval]
  refine Finset.sum_congr rfl fun b _ => ?_
  have hdigits : (Protocol.bits (finFunctionFinEquiv b) : Fin n → F128) =
      (b : Fin n → F128) := funext (Exec.bits_finFunctionFinEquiv b)
  rw [Equiv.symm_apply_apply, hdigits, eq_eq_eqTilde, MvPolynomial.eqTilde,
    MvPolynomial.eqPolynomial_symm]
  rfl

/-- Interpolation preserves a constant table, including the table on no coordinates. -/
private theorem cubeValue_const (x : Fin n → F128) (c : F128) :
    cubeValue x (fun _ => c) = c := by
  rw [cubeValue_eq_eval_MLE, ← MvPolynomial.eq_MLE_of_degreeOf_le_one_of_eval_zeroOne_eq
    _ (MvPolynomial.C c) (by simp) (by simp), MvPolynomial.eval_C]

/-- The multilinear extension of equality weights is the equality kernel. -/
private theorem cubeValue_eq (x y : Fin n → F128) :
    cubeValue x (fun b => Protocol.eq y (Protocol.bits (finFunctionFinEquiv b))) =
      Protocol.eq y x := by
  rw [cubeValue_eq_eval_MLE, eq_eq_eqTilde y x]
  refine congrArg (MvPolynomial.eval x)
    (MvPolynomial.eq_MLE_of_degreeOf_le_one_of_eval_zeroOne_eq _ _
      (MvPolynomial.eqPolynomial_degreeOf y) ?_).symm
  intro b
  rw [eq_eq_eqTilde]
  exact congrArg (fun z => MvPolynomial.eqTilde y z)
    (funext (Exec.bits_finFunctionFinEquiv b)).symm

/-- The all-zero indicator interpolates to the product of the zero-coordinate weights. -/
private theorem cubeValue_at_zero (x : Fin n → F128) :
    cubeValue x (fun b => if ∀ i, b i = 0 then 1 else 0) = ∏ i, (1 + x i) := by
  rw [cubeValue_eq_eval_MLE, MvPolynomial.MLE_eval, Finset.sum_eq_single 0]
  · simp [← eq_eq_eqTilde, Protocol.eq]
  · intro b _ hb
    have h : ¬ ∀ i, b i = 0 := fun he => hb (funext he)
    simp [h]
  · simp

/-- Evaluate a table one coordinate block at a time. -/
private theorem cubeValue_append (x : Fin m → F128) (y : Fin n → F128)
    (f : (Fin (m + n) → Fin 2) → F128) :
    cubeValue (Fin.append x y) f =
      cubeValue x fun a => cubeValue y fun b => f (Fin.append a b) := by
  have h := Exec.BooleanTable.extension_ofTwo
    (fun i j => f (Fin.append (finFunctionFinEquiv.symm i) (finFunctionFinEquiv.symm j))) x y
  have join (b : Fin (m + n) → Fin 2) :
      Fin.append (BooleanTable.low b) (BooleanTable.high b) = b := Fin.append_castAdd_natAdd
  simp only [Exec.BooleanTable.extension, BooleanTable.ofTwo, BooleanTable.index,
    Equiv.symm_apply_apply, join] at h
  exact h

/-- A constant factor can be pulled out of an interpolation. -/
private theorem cubeValue_mul (x : Fin n → F128) (c : F128) (f : (Fin n → Fin 2) → F128) :
    cubeValue x (fun b => c * f b) = c * cubeValue x f := by
  simp only [cubeValue, mleAt, Finset.mul_sum]
  exact Finset.sum_congr rfl fun _ _ => mul_left_comm _ _ _

/-- Interpolation factors on products of independent tables. -/
private theorem cubeValue_product (x : Fin m → F128) (y : Fin n → F128)
    (f : (Fin m → Fin 2) → F128) (g : (Fin n → Fin 2) → F128) :
    cubeValue (Fin.append x y) (fun b => f (BooleanTable.low b) * g (BooleanTable.high b)) =
      cubeValue x f * cubeValue y g := by
  rw [cubeValue_append]
  unfold BooleanTable.low BooleanTable.high
  simp only [Fin.append_left, Fin.append_right, cubeValue_mul]
  simp only [cubeValue, mleAt, Finset.sum_mul, mul_assoc]

/-- The added low coordinates do not change a table on the high coordinates. -/
private theorem cubeValue_high (h : m + l = n) (x : Fin n → F128)
    (f : (Fin l → Fin 2) → F128) :
    cubeValue x (fun b => f fun i => b (Fin.cast h (Fin.natAdd m i))) =
      cubeValue (fun i => x (Fin.cast h (Fin.natAdd m i))) f := by
  subst n
  rw [← Fin.append_castAdd_natAdd (f := x), cubeValue_append]
  simp only [Fin.cast_refl, id_eq, Fin.append_right, cubeValue_const]

/-- Low-zero placement contributes exactly the zero weight on the low coordinates. -/
private theorem cubeValue_low_zero (h : m + l = n) (x : Fin n → F128) :
    cubeValue x (fun b => if ∀ i : Fin n, i.val < m → b i = 0 then 1 else 0) =
      ∏ i : Fin n, if i.val < m then 1 + x i else 1 := by
  subst n
  have hlow (u : Fin m → Fin 2) (v : Fin l → Fin 2) :
      (∀ i : Fin (m + l), i.val < m → Fin.append u v i = 0) ↔ ∀ i, u i = 0 := by
    constructor
    · intro h i
      simpa using h (Fin.castAdd l i) i.isLt
    · intro h i hi
      exact (Fin.append_left u v ⟨i.val, hi⟩).trans (h _)
  rw [← Fin.append_castAdd_natAdd (f := x), cubeValue_append, Fin.prod_univ_add]
  simp [hlow, cubeValue_const, cubeValue_at_zero]

/-- A table indexed by two integers evaluates to the two-part opening. -/
private theorem cubeValue_two (x : Fin m → F128) (y : Fin n → F128)
    (f : Fin (2 ^ m) → Fin (2 ^ n) → F128) :
    cubeValue (Fin.append x y) (fun b => f (finFunctionFinEquiv (BooleanTable.low b))
        (finFunctionFinEquiv (BooleanTable.high b))) = twoPartValue x y f := by
  change Exec.BooleanTable.extension (BooleanTable.ofTwo m n f) (Fin.append x y) = _
  rw [Exec.BooleanTable.extension_ofTwo]
  simp only [twoPartValue, mleAt, Finset.mul_sum, mul_assoc]

/-- Fixing the middle bit point first gives the same three-part opening. -/
private theorem twoPartValue_mleAt (x : Fin m → F128) (p : Fin l → F128) (y : Fin n → F128)
    (f : Fin (2 ^ m) → Fin (2 ^ l) → Fin (2 ^ n) → F128) :
    twoPartValue x y (fun i k => mleAt p fun j => f i j k) = threePartValue x p y f := by
  simp only [twoPartValue, threePartValue, mleAt, Finset.mul_sum]
  refine Finset.sum_congr rfl fun _ _ => ?_
  rw [Finset.sum_comm]
  exact Finset.sum_congr rfl fun _ _ => Finset.sum_congr rfl fun _ _ => by ring

end Interpolation

section Placement

variable (config : ReadConfig) (aRam : Fin config.logKRam → F128) (r₄ : Fin config.logT → F128)

/-- A register table depends only on the top five address coordinates and the cycles. -/
private theorem register_opening (f : Fin 32 → Fin (2 ^ config.logT) → F128) :
    cubeValue (Fin.append aRam r₄) (fun b => f (registerIndex b) (cycleIndex b)) =
      twoPartValue (registerPoint aRam) r₄ f := by
  rw [cubeValue_append]
  simp only [registerIndex, cycleIndex, Fin.append_left, Fin.append_right]
  rw [cubeValue_high (Nat.sub_add_cancel config.ramBound) aRam
    (fun a => cubeValue r₄ fun b => f (finFunctionFinEquiv a) (finFunctionFinEquiv b))]
  simp only [cubeValue, Equiv.apply_symm_apply, twoPartValue, mleAt, Finset.mul_sum, mul_assoc]
  rfl

/-- The register member's first factor combines the low-address placement and cycle weight. -/
private theorem register_weight (r₃ : Fin config.logT → F128) :
    cubeValue (Fin.append aRam r₄)
      (fun b => lowAddressZero b * Protocol.eq r₃ (Protocol.bits (cycleIndex b))) =
        registerPlacementWeight aRam * Protocol.eq r₃ r₄ := by
  refine (cubeValue_product aRam r₄
    (fun a => if ∀ i : Fin config.logKRam, i.val < config.logKRam - 5 → a i = 0 then 1 else 0)
    (fun b => Protocol.eq r₃ (Protocol.bits (finFunctionFinEquiv b)))).trans ?_
  rw [cubeValue_low_zero (Nat.sub_add_cancel config.ramBound), cubeValue_eq]
  rfl

/-- The output member's first factor places its equality weight at cycle zero. -/
private theorem output_weight (τ : Fin config.logKRam → F128) :
    cubeValue (Fin.append aRam r₄)
      (fun b => Protocol.eq τ (Protocol.bits (addressIndex b)) * cycleZero b) =
        outputPlacementWeight r₄ * Protocol.eq τ aRam := by
  refine (cubeValue_product aRam r₄ (fun a => Protocol.eq τ (Protocol.bits (finFunctionFinEquiv a)))
    (fun b => if ∀ i, b i = 0 then 1 else 0)).trans ?_
  rw [cubeValue_eq, cubeValue_at_zero, mul_comm]
  rfl

/-- A cycle weight is constant in the entire address block. -/
private theorem cycle_weight (r₃ : Fin config.logT → F128) :
    cubeValue (Fin.append aRam r₄)
      (fun b => Protocol.eq r₃ (Protocol.bits (cycleIndex b))) = Protocol.eq r₃ r₄ := by
  rw [cubeValue_append]
  simp only [cycleIndex, Fin.append_right, cubeValue_eq, cubeValue_const]

/-- A table that ignores the cycles gives just the address opening. -/
private theorem address_opening (f : Fin (2 ^ config.logKRam) → F128) :
    cubeValue (Fin.append aRam r₄) (fun b => f (addressIndex b)) = mleAt aRam f := by
  rw [cubeValue_append]
  simp only [addressIndex, Fin.append_left, cubeValue_const]
  simp only [cubeValue, Equiv.apply_symm_apply]

/-- The writer's first factor separates into its address and cycle weights. -/
private theorem writer_weight (r₃ : Fin config.logT → F128) (q : Fin config.logKRam → F128)
    (γp : F128) :
    cubeValue (Fin.append aRam r₄) (fun b =>
      γp * Protocol.eq r₃ (Protocol.bits (cycleIndex b)) *
        Protocol.eq q (Protocol.bits (addressIndex b))) =
      γp * Protocol.eq r₃ r₄ * Protocol.eq q aRam := by
  simp_rw [mul_comm (γp * _) (Protocol.eq q _)]
  refine (cubeValue_product aRam r₄ (fun a => Protocol.eq q (Protocol.bits (finFunctionFinEquiv a)))
    (fun b => γp * Protocol.eq r₃ (Protocol.bits (finFunctionFinEquiv b)))).trans ?_
  rw [cubeValue_mul, cubeValue_eq, cubeValue_eq]

end Placement

section Members

variable (config : ReadConfig) {oracle : OracleBundle} {plan : PortPlan}
    (hooks : PortHooks config oracle plan) (bits : ReadBits config) (data : oracle.Data)
    (p : Fin 6 → F128) (r₃ : Fin config.logT → F128) (τ : Fin config.logKRam → F128)
    (γ : Fin 3 → F128) (draws : PortDraws config.logKRam plan)
    (aRam : Fin config.logKRam → F128) (r₄ : Fin config.logT → F128)

/-- The product of three multilinear extensions at the full round point. -/
private def tripleValue (f : Fin 3 → BooleanPoint config → F128) : F128 :=
  cubeValue (Fin.append aRam r₄) (f 0) * cubeValue (Fin.append aRam r₄) (f 1) *
    cubeValue (Fin.append aRam r₄) (f 2)

/-- The register triple uses the three register addresses and their common register state. -/
private theorem register_triple (γp : F128) :
    let values := portTrueValues config hooks bits data p γp aRam r₄
    tripleValue config aRam r₄ (registersFactors config bits p r₃ γ) =
      registerPlacementWeight aRam * Protocol.eq r₃ r₄ *
        (γ 0 * values.rs1Ra + γ 1 * values.rs2Ra + γ 2 * values.rdWa) * values.registersVal := by
  let table := readFieldTable bits
  have linear :
      twoPartValue (registerPoint aRam) r₄ (fun i j =>
        γ 0 * Tables.rs1Ra config.widths table config.pub i j +
        γ 1 * Tables.rs2Ra config.widths table config.pub i j +
        γ 2 * Tables.rdWa config.widths table config.pub i j) =
      γ 0 * twoPartValue (registerPoint aRam) r₄ (Tables.rs1Ra config.widths table config.pub) +
      γ 1 * twoPartValue (registerPoint aRam) r₄ (Tables.rs2Ra config.widths table config.pub) +
      γ 2 * twoPartValue (registerPoint aRam) r₄ (Tables.rdWa config.widths table config.pub) := by
    simp only [twoPartValue, Finset.mul_sum, ← Finset.sum_add_distrib]
    exact Finset.sum_congr rfl fun _ _ => Finset.sum_congr rfl fun _ _ => by ring
  dsimp only [tripleValue, registersFactors, Matrix.cons_val]
  rw [register_weight, register_opening config aRam r₄ (fun i j =>
        γ 0 * Tables.rs1Ra config.widths table config.pub i j +
        γ 1 * Tables.rs2Ra config.widths table config.pub i j +
        γ 2 * Tables.rdWa config.widths table config.pub i j)]
  refine congrArg₂ (· * ·)
    (congrArg (registerPlacementWeight aRam * Protocol.eq r₃ r₄ * ·) linear) ?_
  exact (register_opening config aRam r₄ (fun i j => mleAt p fun bit =>
    Tables.regVal config.widths table config.pub i bit j)).trans
      (twoPartValue_mleAt (registerPoint aRam) p r₄ (Tables.regVal config.widths table config.pub))

/-- The RAM member opens the protected state at the address, bit and cycle points. -/
private theorem ram_triple (γp : F128) :
    let values := portTrueValues config hooks bits data p γp aRam r₄
    tripleValue config aRam r₄ (portRamReadFactors config hooks bits data p r₃ γp) =
      Protocol.eq r₃ r₄ * values.ramRa * values.ramVal := by
  dsimp only [tripleValue, portRamReadFactors, Matrix.cons_val]
  rw [cycle_weight]
  exact congrArg₂ (· * ·)
    (congrArg (Protocol.eq r₃ r₄ * ·)
      (cubeValue_two aRam r₄ (Tables.ramRa config.widths (readFieldTable bits))))
    ((cubeValue_two aRam r₄ (fun i k => mleAt p fun j =>
      portProtectedRamVal config hooks bits data γp i j k)).trans
        (twoPartValue_mleAt aRam p r₄ (portProtectedRamVal config hooks bits data γp)))

/-- The output triple opens the final RAM and the public values under the I/O mask. -/
private theorem output_triple :
    tripleValue config aRam r₄ (portOutputFactors config hooks bits data p τ) =
      outputPlacementWeight r₄ * Protocol.eq τ aRam *
        mleAt aRam (Tables.ioMask config.widths config.pub) *
        (twoPartValue aRam p (portRamFinal config hooks bits data) +
          twoPartValue aRam p (Tables.valIo config.widths config.pub)) := by
  dsimp only [tripleValue, portOutputFactors, Matrix.cons_val]
  rw [output_weight, address_opening config aRam r₄ (Tables.ioMask config.widths config.pub),
    address_opening config aRam r₄ (fun k => mleAt p fun bit =>
      portRamFinal config hooks bits data k bit + Tables.valIo config.widths config.pub k bit)]
  simp only [mleAt, twoPartValue, mul_add, Finset.sum_add_distrib, Finset.mul_sum, mul_assoc]

/-- The extra terms split in wire order into read-address and write-address openings. -/
private theorem port_triples :
    let γp := protectionCoefficient plan draws.2
    ∑ t, tripleValue config aRam r₄ (portRamTerms config hooks bits data p r₃ γp draws t) =
      portRamClaim config r₃ draws aRam r₄
        (portTrueValues config hooks bits data p γp aRam r₄).ramVal
        (portEndpoints config hooks data p draws aRam r₄) := by
  dsimp only [portRamClaim, portEndpoints, portRamTerms]
  erw [Fin.sum_univ_add (a := accessorCount plan) (b := writerCount plan)]
  rw [Finset.sum_mul, Finset.mul_sum]
  apply congrArg₂ (· + ·)
  · refine Finset.sum_congr rfl fun accessor _ => ?_
    rw [Fin.append_left, Fin.append_left]
    dsimp only [tripleValue, Matrix.cons_val, portRamReadFactors]
    rw [cubeValue_const, one_mul]
    refine congrArg₂ (· * ·) (cubeValue_two aRam r₄ (hooks.readTable draws accessor data)) ?_
    exact (cubeValue_two aRam r₄ (fun k j => mleAt p fun bit =>
      portProtectedRamVal config hooks bits data (protectionCoefficient plan draws.2) k bit j)).trans
      (twoPartValue_mleAt aRam p r₄
        (portProtectedRamVal config hooks bits data (protectionCoefficient plan draws.2)))
  · refine Finset.sum_congr rfl fun writer _ => ?_
    rw [Fin.append_right, Fin.append_right]
    dsimp only [tripleValue, Matrix.cons_val]
    rw [writer_weight, address_opening config aRam r₄ (Tables.protectedMask config.protectedWords)]
    exact congrArg (_ * ·) ((cubeValue_two aRam r₄ (fun k j => mleAt p fun bit =>
      hooks.writeTable writer data k bit j)).trans (twoPartValue_mleAt aRam p r₄
        (hooks.writeTable writer data)))

/-- Separate the first triple from all remaining terms in a member. -/
private theorem memberValue_cons {m : ℕ} (first : Fin 3 → BooleanPoint config → F128)
    (rest : Fin m → Fin 3 → BooleanPoint config → F128) :
    memberValue (cubeValue (Fin.append aRam r₄)) (Fin.cons first rest) =
      tripleValue config aRam r₄ first + ∑ i, tripleValue config aRam r₄ (rest i) := by
  rw [memberValue, Fin.sum_univ_succ]
  simp only [Fin.cons_zero, Fin.cons_succ, tripleValue]

/-- At the final point, the batched member evaluation equals the verifier's terminal check. -/
theorem terminal_memberValue (β : Fin 3 → F128) (aRam : Fin config.logKRam → F128)
    (r₄ : Fin config.logT → F128) :
    let γp := protectionCoefficient plan draws.2
    let values := portTrueValues config hooks bits data p γp aRam r₄
    (β ⬝ᵥ fun member => memberValue (cubeValue (Fin.append aRam r₄))
      (readFactors config hooks bits data p r₃ τ γ draws member)) =
      terminalClaim config p r₃ τ γ β aRam r₄ values +
        β 1 * portRamClaim config r₃ draws aRam r₄ values.ramVal
          (portEndpoints config hooks data p draws aRam r₄) := by
  have zero : tripleValue config aRam r₄ (fun _ _ => 0) = 0 := by
    simp only [tripleValue, cubeValue_const, mul_zero]
  dsimp only
  rw [dotProduct, Fin.sum_univ_three]
  simp only [readFactors, memberValue_cons config, portMemberFactors, Matrix.cons_val,
    show (0 : Fin 3) ≠ 1 by decide, show (2 : Fin 3) ≠ 1 by decide,
    ite_false, ite_true, zero, Finset.sum_const_zero, add_zero]
  rw [register_triple config hooks bits data p r₃ γ aRam r₄ (protectionCoefficient plan draws.2),
    ram_triple, output_triple, port_triples]
  unfold terminalClaim
  rw [mul_add (β 1), ← add_assoc (β 0 * _), add_right_comm]
  rfl

end Members

end BinaryJoltQed.Piop.Memory.Read
