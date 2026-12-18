import ArkLib.ProofSystem.Sumcheck.Sum
import BinaryJoltQed.Piop.Memory.Read.Defs.PortTables

/-!
# The summands of the memory read batch

Each member of the memory read batch is a product of three multilinear tables on the cube of
$a + t$ variables (`Defs/Tables.lean`), so its degree in each variable is at most three. This
file turns such a product into an ArkLib Sum-check summand and builds the three members.

## Main definitions

* `FixedChallenges`: the Sum-check challenges drawn so far.
* `restrictedTable`: the multilinear extension of a table with its first coordinates fixed.
* `productSummand`: the product of three tables as an ArkLib summand of degree three.
* `productSumSummand`: a sum of such products as an ArkLib summand of degree three.
* `members`: the three members of the batch.
* `initialStatement`: a member's statement before any coordinate is fixed.
* `memberTargets`: the members' claimed sums.
* `portMembers`, `portTargets`: the members and their claimed sums for a nonempty port plan.

## References

* `crates/binary-jolt-verifier/src/claims/ram/read_checking.rs::RamReadCheckingSymbolic`
-/

noncomputable section

namespace BinaryJoltQed.Piop.Memory.Read

open CPoly Interactive Sumcheck
open BinaryJoltQed.Protocol BinaryJoltQed.Verifier BinaryJoltQed.Verifier.Transcript
open BinaryJoltQed.Protocol.EvalContext (mleAt)

/-- The equality test on field elements derived from decidable equality, as in
`SpartanOuter.fieldComparison`: ArkLib's Sum-check laws use this test, so the summands use it
too. -/
@[reducible] local instance fieldComparison : BEq F128 := instBEqOfDecidableEq

/-- The equality test `fieldComparison` returns true exactly on equal field elements. -/
local instance lawfulFieldComparison : LawfulBEq F128 where
  rfl := by intro value; exact decide_eq_true rfl
  eq_of_beq := by intro left right hEqual; exact of_decide_eq_true hEqual

/-- The Sum-check challenges drawn so far, in draw order, when `remaining` of the `count`
variables are still free. -/
abbrev FixedChallenges (count remaining : ℕ) :=
  {challenges : List F128 // challenges.length + remaining = count}

/-- The multilinear extension of a table on the cube of `count` variables with its first
coordinates fixed to the challenges in `fixed`, as a polynomial in the `remaining` free
variables. -/
def restrictedTable {count remaining : ℕ} (fixed : FixedChallenges count remaining)
    (table : (Fin count → Fin 2) → F128) : CMvPolynomial remaining F128 :=
  Spartan.restrictTable (fun index => table (finFunctionFinEquiv.symm index)) fixed.val remaining
    fixed.property

/-- The product of the multilinear extensions of three tables, with the first coordinates fixed
to the challenges in `fixed`. -/
def productPolynomial {count remaining : ℕ} (fixed : FixedChallenges count remaining)
    (factors : Fin 3 → (Fin count → Fin 2) → F128) : CMvPolynomial remaining F128 :=
  restrictedTable fixed (factors 0) * restrictedTable fixed (factors 1) *
    restrictedTable fixed (factors 2)

/-- Each free variable has degree at most three in the product, one from each factor. -/
private theorem productPolynomial_degreeOf_le {count remaining : ℕ}
    (fixed : FixedChallenges count remaining) (factors : Fin 3 → (Fin count → Fin 2) → F128)
    (index : Fin remaining) : (productPolynomial fixed factors).degreeOf index ≤ 3 :=
  (degreeOf_mul_le index _ _).trans <| Nat.add_le_add
    ((degreeOf_mul_le index _ _).trans <| Nat.add_le_add
      (Spartan.degreeOf_restrictTable_le _ _ _ fixed.property index)
      (Spartan.degreeOf_restrictTable_le _ _ _ fixed.property index))
    (Spartan.degreeOf_restrictTable_le _ _ _ fixed.property index)

/-- Substituting the next challenge into the first free variable appends it to the fixed
coordinates of every factor. -/
private theorem partialEvalFirst_productPolynomial {count remaining : ℕ}
    (fixed : FixedChallenges count (remaining + 1))
    (factors : Fin 3 → (Fin count → Fin 2) → F128) (challenge : F128) :
    CMvPolynomial.partialEvalFirst challenge (productPolynomial fixed factors) =
      productPolynomial (remaining := remaining)
        ⟨fixed.val ++ [challenge], Spartan.length_append_singleton_add _ _ fixed.property⟩
        factors := by
  simp only [productPolynomial, restrictedTable, CMvPolynomial.partialEvalFirst_mul,
    Spartan.partialEvalFirst_restrictTable]

/-- **The product of three tables as a Sum-check summand of degree three.** The tables on the
cube of `count` variables are read from the oracle data by `factors`. The statement with $k$
variables left is the list of challenges fixed so far (`FixedChallenges`), and fixing a variable
appends the challenge. The oracle is unchanged at every round. -/
def productSummand (count : ℕ) (oracle : OracleBundle)
    (factors : oracle.Data → Fin 3 → (Fin count → Fin 2) → F128) : Summand F128 3 where
  Stmt := FixedChallenges count
  Oracle _ := oracle
  poly fixed data := ⟨productPolynomial fixed (factors data),
    productPolynomial_degreeOf_le fixed (factors data)⟩
  fixStmt challenge fixed := ⟨fixed.val ++ [challenge],
    Spartan.length_append_singleton_add _ _ fixed.property⟩
  fixOracle _ := OracleMap.id _
  poly_fix challenge fixed data :=
    (partialEvalFirst_productPolynomial fixed (factors data) challenge).symm

/-- The sum of the products of `terms + 1` triples of tables, each with the first coordinates
fixed to the challenges in `fixed`. -/
def productSumPolynomial {count remaining : ℕ} (fixed : FixedChallenges count remaining) :
    (terms : ℕ) → (Fin (terms + 1) → Fin 3 → (Fin count → Fin 2) → F128) →
      CMvPolynomial remaining F128
  | 0, factors => productPolynomial fixed (factors 0)
  | terms + 1, factors => productPolynomial fixed (factors 0) +
    productSumPolynomial fixed terms fun term => factors term.succ

/-- Each free variable has degree at most three in a sum of products of three tables. -/
private theorem productSumPolynomial_degreeOf_le {count remaining : ℕ}
    (fixed : FixedChallenges count remaining) :
    (terms : ℕ) → (factors : Fin (terms + 1) → Fin 3 → (Fin count → Fin 2) → F128) →
      (index : Fin remaining) → (productSumPolynomial fixed terms factors).degreeOf index ≤ 3
  | 0, factors, index => productPolynomial_degreeOf_le fixed (factors 0) index
  | terms + 1, factors, index => (degreeOf_add_le index _ _).trans <| max_le
    (productPolynomial_degreeOf_le fixed (factors 0) index)
    (productSumPolynomial_degreeOf_le fixed terms (fun term => factors term.succ) index)

/-- Substituting the next challenge into the first free variable of a sum of products appends it
to the fixed coordinates of every factor. -/
private theorem partialEvalFirst_productSumPolynomial {count remaining : ℕ}
    (fixed : FixedChallenges count (remaining + 1)) (challenge : F128) :
    (terms : ℕ) → (factors : Fin (terms + 1) → Fin 3 → (Fin count → Fin 2) → F128) →
      CMvPolynomial.partialEvalFirst challenge (productSumPolynomial fixed terms factors) =
        productSumPolynomial (remaining := remaining)
          ⟨fixed.val ++ [challenge], Spartan.length_append_singleton_add _ _ fixed.property⟩
          terms factors
  | 0, factors => partialEvalFirst_productPolynomial fixed (factors 0) challenge
  | terms + 1, factors => by
    simp only [productSumPolynomial, CMvPolynomial.partialEvalFirst_add,
      partialEvalFirst_productPolynomial,
      partialEvalFirst_productSumPolynomial fixed challenge terms]

/-- **A sum of products of three tables as a Sum-check summand of degree three**, with
`terms + 1` products whose tables are read from the oracle data by `factors`. The statements and
oracle maps are those of `productSummand`. -/
def productSumSummand (count : ℕ) (oracle : OracleBundle) (terms : ℕ)
    (factors : oracle.Data → Fin (terms + 1) → Fin 3 → (Fin count → Fin 2) → F128) :
    Summand F128 3 where
  Stmt := FixedChallenges count
  Oracle _ := oracle
  poly fixed data := ⟨productSumPolynomial fixed terms (factors data),
    productSumPolynomial_degreeOf_le fixed terms (factors data)⟩
  fixStmt challenge fixed := ⟨fixed.val ++ [challenge],
    Spartan.length_append_singleton_add _ _ fixed.property⟩
  fixOracle _ := OracleMap.id _
  poly_fix challenge fixed data :=
    (partialEvalFirst_productSumPolynomial fixed challenge terms (factors data)).symm

/-- **The three members of the memory read batch**, in batch order: registers read checking,
RAM read checking and the RAM output check (`memberFactors`), each a product of three tables on
the cube of $a + t$ variables. The witness table is read from the oracle data by `bitsOf`. The
bit point $p$ and the cycle point $r_3$ come from earlier batches; $\tau$, $\gamma$ and
$\gamma_p$ are this batch's draws. -/
def members (config : ReadConfig) (oracle : OracleBundle)
    (bitsOf : oracle.Data → ReadBits config) (p : Fin 6 → F128)
    (r₃ : Fin config.logT → F128) (τ : Fin config.logKRam → F128) (γ : Fin 3 → F128)
    (γp : F128) : Fin 3 → Summand F128 3 :=
  fun member => productSummand (config.logKRam + config.logT) oracle
    fun data => memberFactors config (bitsOf data) p r₃ τ γ γp member

/-- The statement of a member before the first round: no coordinate is fixed, and all $a + t$
address and cycle variables are free. -/
def initialStatement (config : ReadConfig) :
    FixedChallenges (config.logKRam + config.logT) (config.logKRam + config.logT) :=
  ⟨[], Nat.zero_add _⟩

/-- The members' claimed sums: $\gamma_1 \mathrm{rs1} + \gamma_2 \mathrm{rs2} + \gamma_3
\mathrm{rdPre}$ for the registers, the RAM read value for the RAM read, and zero for the output
check (`Verifier.Stages.Memory.Read.registersClaim`; the three input claims that
`crates/binary-jolt-verifier/src/stages/hosted.rs::reduce` absorbs). -/
def memberTargets (γ : Fin 3 → F128) (rs1Value rs2Value rdPreValue ramReadValue : F128) :
    Fin 3 → F128 :=
  ![γ 0 * rs1Value + γ 1 * rs2Value + γ 2 * rdPreValue, ramReadValue, 0]

/-- The port terms of the RAM read member: for each accessor family the factors
$1$, $\mathrm{RA}_P[k, j]$ and the protected state $Z$ of `portRamReadFactors`, then for each
writing family the factors $\gamma_p\,\mathrm{eq}(r_3, j)\,\mathrm{eq}(q, k)$, the
protected-word mask $C[k]$ and $\mathrm{WA}_P$ at the bit point $p$.
`crates/binary-jolt-verifier/src/claims/ram/read_checking.rs::RamReadCheckingSymbolic` -/
def portRamTerms (config : ReadConfig) {oracle : OracleBundle} {plan : PortPlan}
    (hooks : PortHooks config oracle plan) (bits : ReadBits config) (data : oracle.Data)
    (p : Fin 6 → F128) (r₃ : Fin config.logT → F128) (γp : F128)
    (draws : PortDraws config.logKRam plan) :
    Fin (endpointCount plan) → Fin 3 → BooleanPoint config → F128 :=
  Fin.append
    (fun accessor => ![fun _ => 1,
      fun point => hooks.readTable draws accessor data (addressIndex point) (cycleIndex point),
      portRamReadFactors config hooks bits data p r₃ γp 2])
    (fun writer => ![fun point => γp * Protocol.eq r₃ (Protocol.bits (cycleIndex point)) *
        Protocol.eq (writerAddress plan draws.2) (Protocol.bits (addressIndex point)),
      fun point => Tables.protectedMask config.protectedWords (addressIndex point),
      fun point => mleAt p fun bit =>
        hooks.writeTable writer data (addressIndex point) bit (cycleIndex point)])

/-- **The three members of the memory read batch for a port plan**, each a sum of
`endpointCount plan + 1` products of three tables: the member's native term over the history
with the port writes (`portMemberFactors`),
then the port terms of `portRamTerms` for the RAM read member and zero terms for the registers
and output members. -/
def portMembers (config : ReadConfig) (oracle : OracleBundle)
    (bitsOf : oracle.Data → ReadBits config) {plan : PortPlan}
    (hooks : PortHooks config oracle plan) (p : Fin 6 → F128) (r₃ : Fin config.logT → F128)
    (τ : Fin config.logKRam → F128) (γ : Fin 3 → F128) (draws : PortDraws config.logKRam plan) :
    Fin 3 → Summand F128 3 :=
  fun member => productSumSummand (config.logKRam + config.logT) oracle (endpointCount plan)
    fun data => Fin.cons
      (portMemberFactors config hooks (bitsOf data) data p r₃ τ γ
        (protectionCoefficient plan draws.2) member)
      fun term => if member = 1 then
          portRamTerms config hooks (bitsOf data) data p r₃ (protectionCoefficient plan draws.2)
            draws term
        else fun _ _ => 0

/-- The members' claimed sums for a port plan: those of `memberTargets`, with the port target
$z_{\rm port}$ (`portTarget`) added to the RAM read claim. -/
def portTargets {plan : PortPlan} {addressBits : ℕ} (γ : Fin 3 → F128)
    (rs1Value rs2Value rdPreValue ramReadValue : F128) (draws : PortDraws addressBits plan)
    (memoryTarget : Fin (memoryReads plan) → F128) : Fin 3 → F128 :=
  memberTargets γ rs1Value rs2Value rdPreValue
    (ramReadValue + portTarget plan draws memoryTarget)

end BinaryJoltQed.Piop.Memory.Read
