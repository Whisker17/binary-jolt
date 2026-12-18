import BinaryJoltQed.Piop.Memory.Read.Proofs.Cube
import BinaryJoltQed.Piop.Memory.Read.Proofs.Terminal

/-!
# The two ends of the memory read Sum-check

Before the first round, the three members sum to their register, RAM and output values.
After the last round, their combination is the terminal expression at the true openings.
With no ports the same statements apply to the native Sum-check.
-/

noncomputable section

namespace BinaryJoltQed.Piop.Memory.Read

open CPoly Interactive Sumcheck Matrix
open BinaryJoltQed.Protocol BinaryJoltQed.Verifier BinaryJoltQed.Verifier.Transcript
open BinaryJoltQed.Protocol.EvalContext (mleAt)

attribute [local instance] fieldComparison lawfulFieldComparison

/-- The memory read Sum-check with the batching coefficients in the statement. -/
abbrev readBatch (config : ReadConfig) (oracle : OracleBundle) (bitsOf : oracle.Data → ReadBits config)
    {plan : PortPlan} (hooks : PortHooks config oracle plan) (p : Fin 6 → F128)
    (r₃ : Fin config.logT → F128) (τ : Fin config.logKRam → F128) (γ : Fin 3 → F128)
    (draws : PortDraws config.logKRam plan) : Summand F128 3 :=
  Summand.sumOf (portMembers config oracle bitsOf hooks p r₃ τ γ draws)

/-- The true sums in batch order, including the folded reads and the two residual tests. -/
def readSums (config : ReadConfig) {oracle : OracleBundle} {plan : PortPlan}
    (hooks : PortHooks config oracle plan) (bits : ReadBits config) (data : oracle.Data)
    (p : Fin 6 → F128) (r₃ : Fin config.logT → F128) (τ : Fin config.logKRam → F128)
    (γ : Fin 3 → F128) (draws : PortDraws config.logKRam plan) : Fin 3 → F128 :=
  ![γ 0 * twoPartValue p r₃ (Tables.rs1 config.widths (readFieldTable bits) config.pub) +
      γ 1 * twoPartValue p r₃ (Tables.rs2 config.widths (readFieldTable bits) config.pub) +
      γ 2 * twoPartValue p r₃ (Tables.rdPre config.widths (readFieldTable bits) config.pub),
    twoPartValue p r₃ (portRamRead config hooks bits data) +
      (∑ k, ∑ cycle, (∑ accessor, hooks.readTable draws accessor data k cycle) *
        mleAt p (fun bit => portRamVal config hooks bits data k bit cycle)) +
      protectionCoefficient plan draws.2 * mleAt (writerAddress plan draws.2)
        (combinedProtectionResidual config hooks bits data p r₃),
    mleAt τ (portOutputResidual config hooks bits data p)]

/-- Evaluating the restricted sum of products evaluates each of the three factors in each term. -/
private theorem productSum_eval {n remaining : ℕ} (fixed : FixedChallenges n remaining)
    (x : Fin remaining → F128) (evaluate : ((Fin n → Fin 2) → F128) → F128)
    (hEval : ∀ f, (restrictedTable fixed f).eval x = evaluate f) (terms : ℕ)
    (factors : Fin (terms + 1) → Fin 3 → (Fin n → Fin 2) → F128) :
    (productSumPolynomial fixed terms factors).eval x = memberValue evaluate factors := by
  induction terms with
  | zero =>
    simp only [productSumPolynomial, productPolynomial, CMvPolynomial.eval_mul, hEval, memberValue]
    erw [Fin.sum_univ_one]
  | succ terms ih =>
    rw [productSumPolynomial, CMvPolynomial.eval_add, ih, memberValue, memberValue,
      Fin.sum_univ_succ (n := terms + 1)]
    simp only [productPolynomial, CMvPolynomial.eval_mul, hEval]

/-- Before the first round each table takes its original values on the Boolean grid. -/
private theorem initial_factor (config : ReadConfig) (b : BooleanPoint config)
    (f : BooleanPoint config → F128) :
    (restrictedTable (initialStatement config) f).eval ((![0, 1] : Fin 2 → F128) ∘ b) = f b := by
  have grid : (![0, 1] : Fin 2 → F128) ∘ b = fun i => ((b i : ℕ) : F128) := by
    funext i
    change (![0, 1] : Fin 2 → F128) (b i) = _
    generalize b i = bit
    fin_cases bit <;> simp
  rw [grid, restrictedTable, Spartan.eval_restrictTable_boolean]
  simp only [initialStatement, Spartan.columnPoint_nil, CompPoly.CMlPolynomialEval.eval_ofFn_boolean,
    Equiv.symm_apply_apply]

/-- With no free coordinates, the column point is the address followed by the cycle point. -/
private theorem final_point (config : ReadConfig)
    (fixed : FixedChallenges (config.logKRam + config.logT) 0) :
    Spartan.columnPoint fixed.val (Fin.elim0 : Fin 0 → F128) =
      Fin.append (pointAddress (config := config) fixed) (pointCycle (config := config) fixed) := by
  funext i
  refine Fin.addCases (fun i => ?_) (fun i => ?_) i <;>
    simp [Spartan.columnPoint, pointAddress, pointCycle]

/-- The last restriction interpolates a table at the full round point. -/
private theorem terminal_factor (config : ReadConfig)
    (fixed : FixedChallenges (config.logKRam + config.logT) 0) (x : Fin 0 → F128)
    (f : BooleanPoint config → F128) :
    (restrictedTable fixed f).eval x =
      cubeValue (Fin.append (pointAddress (config := config) fixed)
        (pointCycle (config := config) fixed)) f := by
  rw [restrictedTable, Spartan.eval_restrictTable_zero,
    CompPoly.CMlPolynomialEval.eval_ofFn_eq_MvPolynomial_MLE', final_point config fixed,
    cubeValue_eq_eval_MLE, MvPolynomial.MLE']
  simp only [Function.comp_def, Equiv.symm_apply_apply]

section Claims

variable (config : ReadConfig) (oracle : OracleBundle) (bitsOf : oracle.Data → ReadBits config)
    {plan : PortPlan} (hooks : PortHooks config oracle plan) (data : oracle.Data)
    (p : Fin 6 → F128) (r₃ : Fin config.logT → F128) (τ : Fin config.logKRam → F128)
    (γ : Fin 3 → F128) (draws : PortDraws config.logKRam plan) (β : Fin 3 → F128) (s : F128)

/-- On the initial statement the grid sums of the members are the three entries of readSums. -/
theorem readBatch_initial_iff (active : PortReadsDisjoint config hooks (bitsOf data) data) :
    ((s, (β, fun _ => initialStatement config)), fun _ => data) ∈
        (readBatch config oracle bitsOf hooks p r₃ τ γ draws).language ![0, 1]
          (config.logKRam + config.logT) ↔
      β ⬝ᵥ readSums config hooks (bitsOf data) data p r₃ τ γ draws = s := by
  refine (Summand.mem_sumOf_language _ _ _ _ _ _).trans ?_
  apply iff_of_eq
  refine congrArg (· = s) (Finset.sum_congr rfl fun member _ => congrArg (β member * ·) ?_)
  let factors := readFactors config hooks (bitsOf data) data p r₃ τ γ draws member
  refine Eq.trans (Finset.sum_congr rfl fun point _ =>
    productSum_eval (initialStatement config) _ (fun f => f point) (initial_factor config point)
      (endpointCount plan) factors) ?_
  unfold factors
  fin_cases member
  · exact registers_cube_sum config hooks (bitsOf data) data p r₃ τ γ draws
  · exact ram_cube_sum config hooks (bitsOf data) data p r₃ τ γ draws active
  · exact outputs_cube_sum config hooks (bitsOf data) data p r₃ τ γ draws

/-- With all coordinates fixed the final language is exactly the check at the true openings. -/
theorem readBatch_terminal_iff (fixed : FixedChallenges (config.logKRam + config.logT) 0) :
    let aRam := pointAddress (config := config) fixed
    let r₄ := pointCycle (config := config) fixed
    let values := portTrueValues config hooks (bitsOf data) data p
      (protectionCoefficient plan draws.2) aRam r₄
    ((s, (β, fun _ => fixed)), fun _ => data) ∈
        (readBatch config oracle bitsOf hooks p r₃ τ γ draws).language ![0, 1] 0 ↔
      terminalClaim config p r₃ τ γ β aRam r₄ values +
        β 1 * portRamClaim config r₃ draws aRam r₄ values.ramVal
          (portEndpoints config hooks data p draws aRam r₄) = s := by
  dsimp only
  refine (Summand.mem_sumOf_language _ _ _ _ _ _).trans ?_
  apply iff_of_eq
  refine congrArg (· = s) (Eq.trans ?_
    (terminal_memberValue config hooks (bitsOf data) data p r₃ τ γ draws β _ _))
  refine Finset.sum_congr rfl fun member _ => congrArg (β member * ·) ?_
  rw [Fintype.sum_unique]
  exact productSum_eval fixed _ _ (terminal_factor config fixed _) (endpointCount plan)
    (readFactors config hooks (bitsOf data) data p r₃ τ γ draws member)

end Claims

section Empty

variable (config : ReadConfig) {oracle : OracleBundle} (hooks : PortHooks config oracle [])
    (bits : ReadBits config) (data : oracle.Data)

/-- Without writers, port writes are the empty sum. -/
private theorem no_writes (k i j) : portWrites config hooks data k i j = 0 :=
  Fin.sum_univ_zero _

/-- Without writers, the protected state is the native protected state. -/
private theorem protected_empty (γp : F128) :
    portProtectedRamVal config hooks bits data γp =
      Tables.protectedRamVal config.widths (readFieldTable bits) config.pub config.protectedWords
        γp := by
  funext k i j
  simp only [portProtectedRamVal, portRamVal, no_writes, mul_zero, Finset.sum_const_zero, add_zero]
  rfl

/-- Without writers, the final RAM agrees with native RAM. -/
private theorem final_empty :
    portRamFinal config hooks bits data =
      Tables.ramFinal config.widths (readFieldTable bits) config.pub := by
  funext k i
  simp only [portRamFinal, no_writes, Finset.sum_const_zero, add_zero]

/-- With no ports, all seven values agree with the native openings. -/
theorem portTrueValues_empty (p : Fin 6 → F128) (γp : F128) (aRam : Fin config.logKRam → F128)
    (r₄ : Fin config.logT → F128) :
    portTrueValues config hooks bits data p γp aRam r₄ =
      trueValues config bits p γp aRam r₄ := by
  rw [portTrueValues, protected_empty, final_empty]
  rfl

/-- With no endpoints the port contribution vanishes. -/
theorem portRamClaim_empty (r₃ : Fin config.logT → F128) (draws : PortDraws config.logKRam [])
    (aRam : Fin config.logKRam → F128) (r₄ : Fin config.logT → F128) (ramVal : F128)
    (endpoints : Fin (endpointCount []) → F128) :
    portRamClaim config r₃ draws aRam r₄ ramVal endpoints = 0 := by
  unfold portRamClaim
  erw [Fin.sum_univ_zero]
  rw [zero_mul, mul_zero, add_zero]

/-- At the empty plan only the native triple of each member remains. -/
theorem empty_member_factors (p : Fin 6 → F128) (r₃ : Fin config.logT → F128)
    (τ : Fin config.logKRam → F128) (γ : Fin 3 → F128) (γp : F128) :
    portMemberFactors config hooks bits data p r₃ τ γ γp =
      memberFactors config bits p r₃ τ γ γp := by
  simp only [portMemberFactors, portRamReadFactors, portOutputFactors, protected_empty, final_empty]
  rfl

end Empty

end BinaryJoltQed.Piop.Memory.Read
