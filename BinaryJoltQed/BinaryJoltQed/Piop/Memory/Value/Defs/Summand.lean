import BinaryJoltQed.Piop.Memory.Value.Defs.ProtocolSpec
import BinaryJoltQed.Piop.Memory.Value.Defs.Records

/-!
# The summands of the value evaluation

The value evaluation batches two members over the $t$ cycle variables, at the fixed address point
$a_{\rm ram}$ (with $a_{\rm reg}$ its last five coordinates), bit point $p$ and cycle point $r_4$.
With $\mathrm{lt}(j, r_4)$ the multilinear extension of $[j < r_4]$:
* the register member, $\mathrm{RegistersVal} =
  \sum_j \mathrm{lt}(j, r_4) \cdot \mathrm{RdWa}(a_{\rm reg}, j) (1 + \mathrm{Store}(j))
  \mathrm{Inc}(p, j)$;
* the RAM member, $\gamma_v (\mathrm{RamVal} + \iota) + \gamma_f (\mathrm{RamFinal} + \iota) =
  \sum_j (\gamma_v \mathrm{lt}(j, r_4) + \gamma_f) (\mathrm{RamRa}(a_{\rm ram}, j) \mathrm{Store}(j)
  \mathrm{Inc}(p, j) + \sum_P \mathrm{WA}_P(a_{\rm ram}, p, j)) +
  \gamma_v w \, \mathrm{eq}(r_4, j) \mathrm{Store}(j) \mathrm{Inc}(p, j)$, with
  $\iota = \tilde M_0(a_{\rm ram}, p)$ and $w$ the protection weight.

Each member is an ArkLib Sum-check summand of degree four (`memberSummand`) over the configured
oracle bundle. The batch is ArkLib's `Summand.sumOf` of the two members with both members reading
the same oracle data (`valueSummand`), because Rust runs both members over one committed table.
Each cycle factor is the multilinear extension of a cycle table with the fixed points already
applied, and Sum-check fixes the cycle variables least significant bit first.

## Main definitions

* `FixedCycles`: the Sum-check challenges drawn so far.
* `MemberData`: the input record with the RAM coefficients $(\gamma_v, \gamma_f)$.
* `beforeTable`, `equalityTable`, `writeAddressTable`, `storeTable`, `incrementTable`,
  `ramAddressTable`, `portTable`, `portWriteTable`: the cycle tables at the fixed points.
* `ramWeightTable`, `protectionTable`: the cycle weights of the RAM member.
* `registerResidual`, `ramResidual`: the two members with the first cycle coordinates fixed.
* `memberSummand`: member `0` (registers) or `1` (RAM) as an ArkLib Sum-check summand.
* `valueSummand`: `Summand.sumOf memberSummand` with one shared copy of the oracle data.
* `ramClaims`, `memberClaims`: the claims that `Batching.combineClaims` combines.
* `nativeValuesAt`, `portValuesAt`: the true output values at a cycle point.
* `terminalValue`: the value of the batched summand at the final point, from the output values.

## Main statements

* `mem_valueSummand_language`: a claim about `valueSummand` is the claim about
  `Summand.sumOf memberSummand` with the oracle data copied to both members.

The statements about the value evaluation are in `Statements.lean`.

## References

* `docs/book/src/protocol/piop.md`, section "Registers and RAM".
-/

noncomputable section

namespace BinaryJoltQed.Piop.Memory.Value

open CPoly Interactive Interaction OracleComp Sumcheck
open BinaryJoltQed.Protocol BinaryJoltQed.Verifier BinaryJoltQed.Verifier.Transcript

/-- The Sum-check challenges drawn so far, in draw order, when `remaining` cycle variables are
still free. Fixed and free variables together number $t$. -/
abbrev FixedCycles (config : ValueConfig) (remaining : ℕ) :=
  {challenges : List F128 // challenges.length + remaining = config.logT}

/-- The point of a statement with every cycle variable fixed: the challenges in draw order. -/
def FixedCycles.point {config : ValueConfig} (fixed : FixedCycles config 0) :
    Fin config.logT → F128 :=
  fun index => fixed.val[index.val]'(by have hLength := fixed.property; omega)

/-- The data that a member reads besides the fixed cycles: the input record and the RAM
coefficients $(\gamma_v, \gamma_f)$, which only the RAM member uses. -/
structure MemberData (config : ValueConfig) where
  /-- The input record. -/
  input : ValueInput config
  /-- $(\gamma_v, \gamma_f)$. -/
  γ : Fin 2 → F128

/-- The statement of a member with `remaining` cycle variables left. -/
abbrev MemberStatement (config : ValueConfig) (remaining : ℕ) :=
  MemberData config × FixedCycles config remaining

/-- The equality test on field elements derived from decidable equality, as in
`SpartanOuter.fieldComparison`: polynomial arithmetic then agrees with ArkLib's summand laws. -/
@[reducible] local instance fieldComparison : BEq F128 := instBEqOfDecidableEq

/-- The equality test `fieldComparison` returns true exactly on equal field elements. -/
local instance lawfulFieldComparison : LawfulBEq F128 where
  rfl := by intro value; exact decide_eq_true rfl
  eq_of_beq := by intro left right hEqual; exact of_decide_eq_true hEqual

/-- $\mathrm{lt}(j, r_4)$ at each cycle $j$: one exactly when $j < r_4$ for a Boolean $r_4$.
`crates/binary-jolt-verifier/src/claims/val_evaluation.rs::RegistersValEvaluationSymbolic` -/
def beforeTable {config : ValueConfig} (r₄ : Fin config.logT → F128)
    (cycle : Fin (2 ^ config.logT)) : F128 :=
  lt (Protocol.bits cycle) r₄

/-- $\mathrm{eq}(r_4, j)$ at each cycle $j$.
`crates/binary-jolt-verifier/src/claims/val_evaluation.rs::RamValEvaluationSymbolic::with_protection` -/
def equalityTable {config : ValueConfig} (r₄ : Fin config.logT → F128)
    (cycle : Fin (2 ^ config.logT)) : F128 :=
  eq r₄ (Protocol.bits cycle)

/-- $\mathrm{RdWa}(a_{\rm reg}, j)$ at each cycle $j$: the destination-register indicator of the
fetched row (`Tables.rdWa`) at the register point. -/
def writeAddressTable (config : ValueConfig) (witness : config.Oracle.Data)
    (aRam : Fin config.logKRam → F128) (cycle : Fin (2 ^ config.logT)) : F128 :=
  EvalContext.mleAt (registerPoint config aRam) fun register =>
    Tables.rdWa config.widths (config.trace witness) config.pub register cycle

/-- $\mathrm{Store}(j)$ at each cycle $j$: the store flag of the fetched row (`Tables.store`). -/
def storeTable (config : ValueConfig) (witness : config.Oracle.Data)
    (cycle : Fin (2 ^ config.logT)) : F128 :=
  Tables.store config.widths (config.trace witness) config.pub cycle

/-- $\mathrm{Inc}(p, j)$ at each cycle $j$: the committed increment bits (`Tables.incTable`) at
the bit point. -/
def incrementTable (config : ValueConfig) (witness : config.Oracle.Data) (p : Fin 6 → F128)
    (cycle : Fin (2 ^ config.logT)) : F128 :=
  EvalContext.mleAt p fun bit => Tables.incTable (config.trace witness) bit cycle

/-- $\mathrm{RamRa}(a_{\rm ram}, j)$ at each cycle $j$: the RAM address indicator of the cycle
(`Tables.ramRa`) at the address point. -/
def ramAddressTable (config : ValueConfig) (witness : config.Oracle.Data)
    (aRam : Fin config.logKRam → F128) (cycle : Fin (2 ^ config.logT)) : F128 :=
  EvalContext.mleAt aRam fun word => Tables.ramRa config.widths (config.trace witness) word cycle

/-- $\mathrm{WA}_P(a_{\rm ram}, p, j)$ at each cycle $j$ for one port write table. -/
def portTable (config : ValueConfig) (port : Fin config.portCount) (witness : config.Oracle.Data)
    (aRam : Fin config.logKRam → F128) (p : Fin 6 → F128) (cycle : Fin (2 ^ config.logT)) :
    F128 :=
  EvalContext.mleAt aRam fun word => EvalContext.mleAt p fun bit =>
    config.portWrite port witness word bit cycle

/-- $\sum_P \mathrm{WA}_P(a_{\rm ram}, p, j)$ at each cycle $j$, zero without ports.
`crates/binary-jolt-verifier/src/claims/val_evaluation.rs::RamValEvaluationSymbolic::with_port_writes` -/
def portWriteTable (config : ValueConfig) (witness : config.Oracle.Data)
    (aRam : Fin config.logKRam → F128) (p : Fin 6 → F128) (cycle : Fin (2 ^ config.logT)) :
    F128 :=
  ∑ port, portTable config port witness aRam p cycle

/-- The weight $\gamma_v \mathrm{lt}(j, r_4) + \gamma_f$ of the RAM writes at each cycle $j$. -/
def ramWeightTable {config : ValueConfig} (data : MemberData config)
    (cycle : Fin (2 ^ config.logT)) : F128 :=
  data.γ 0 * beforeTable data.input.r₄ cycle + data.γ 1

/-- The weight $\gamma_v w \, \mathrm{eq}(r_4, j)$ of the protection term at each cycle $j$, with
$w$ the protection weight (`protectionWeightAt`). -/
def protectionTable (config : ValueConfig) (data : MemberData config)
    (cycle : Fin (2 ^ config.logT)) : F128 :=
  data.γ 0 * protectionWeightAt config data.input.γp data.input.aRam *
    equalityTable data.input.r₄ cycle

/-- The multilinear extension of a cycle table with its first coordinates fixed to the
challenges in `fixed`, as a polynomial in the `remaining` free cycle variables. -/
def restrictedCycle {config : ValueConfig} {remaining : ℕ} (fixed : FixedCycles config remaining)
    (table : Fin (2 ^ config.logT) → F128) : CMvPolynomial remaining F128 :=
  Spartan.restrictTable table fixed.val remaining fixed.property

/-- The register member with its first cycle coordinates fixed to the challenges in `fixed`:
$\tilde\ell \tilde W \tilde I + \tilde\ell \tilde W \tilde S \tilde I$, writing $\tilde X$ for the
restricted multilinear extension of a cycle table, with $\ell$ = `beforeTable`,
$W$ = `writeAddressTable`, $S$ = `storeTable` and $I$ = `incrementTable`.
`crates/binary-jolt-verifier/src/claims/val_evaluation.rs::RegistersValEvaluationSymbolic` -/
def registerResidual (config : ValueConfig) (witness : config.Oracle.Data)
    (data : MemberData config) {remaining : ℕ} (fixed : FixedCycles config remaining) :
    CMvPolynomial remaining F128 :=
  restrictedCycle fixed (beforeTable data.input.r₄) *
      restrictedCycle fixed (writeAddressTable config witness data.input.aRam) *
      restrictedCycle fixed (incrementTable config witness data.input.p) +
    restrictedCycle fixed (beforeTable data.input.r₄) *
      restrictedCycle fixed (writeAddressTable config witness data.input.aRam) *
      restrictedCycle fixed (storeTable config witness) *
      restrictedCycle fixed (incrementTable config witness data.input.p)

/-- The RAM member with its first cycle coordinates fixed to the challenges in `fixed`:
$\tilde\mu \tilde A \tilde S \tilde I + \tilde\pi \tilde S \tilde I + \tilde\mu \tilde P$, with
$A$ = `ramAddressTable`, $P$ = `portWriteTable`, $\mu$ = `ramWeightTable` and
$\pi$ = `protectionTable`. The port writes carry the weight $\mu$ but not the protection term.
`crates/binary-jolt-verifier/src/claims/val_evaluation.rs::RamValEvaluationSymbolic` -/
def ramResidual (config : ValueConfig) (witness : config.Oracle.Data)
    (data : MemberData config) {remaining : ℕ} (fixed : FixedCycles config remaining) :
    CMvPolynomial remaining F128 :=
  restrictedCycle fixed (ramWeightTable data) *
      restrictedCycle fixed (ramAddressTable config witness data.input.aRam) *
      restrictedCycle fixed (storeTable config witness) *
      restrictedCycle fixed (incrementTable config witness data.input.p) +
    restrictedCycle fixed (protectionTable config data) *
      restrictedCycle fixed (storeTable config witness) *
      restrictedCycle fixed (incrementTable config witness data.input.p) +
    restrictedCycle fixed (ramWeightTable data) *
      restrictedCycle fixed (portWriteTable config witness data.input.aRam data.input.p)

/-- Member `0` is the register member and member `1` the RAM member. -/
def memberResidual (config : ValueConfig) (member : Fin 2) (witness : config.Oracle.Data)
    (data : MemberData config) {remaining : ℕ} (fixed : FixedCycles config remaining) :
    CMvPolynomial remaining F128 :=
  if member = 0 then registerResidual config witness data fixed
  else ramResidual config witness data fixed

section Degree

variable {config : ValueConfig} {remaining : ℕ} (fixed : FixedCycles config remaining)
  (index : Fin remaining)

private theorem restricted_one (table : Fin (2 ^ config.logT) → F128) :
    (restrictedCycle fixed table).degreeOf index ≤ 1 :=
  Spartan.degreeOf_restrictTable_le _ _ _ fixed.property index

private theorem restricted_two (first second : Fin (2 ^ config.logT) → F128) :
    (restrictedCycle fixed first * restrictedCycle fixed second).degreeOf index ≤ 2 :=
  (degreeOf_mul_le index _ _).trans
    (Nat.add_le_add (restricted_one fixed index _) (restricted_one fixed index _))

private theorem restricted_three (first second third : Fin (2 ^ config.logT) → F128) :
    (restrictedCycle fixed first * restrictedCycle fixed second *
      restrictedCycle fixed third).degreeOf index ≤ 3 :=
  (degreeOf_mul_le index _ _).trans
    (Nat.add_le_add (restricted_two fixed index _ _) (restricted_one fixed index _))

private theorem restricted_four (first second third fourth : Fin (2 ^ config.logT) → F128) :
    (restrictedCycle fixed first * restrictedCycle fixed second *
      restrictedCycle fixed third * restrictedCycle fixed fourth).degreeOf index ≤ 4 :=
  (degreeOf_mul_le index _ _).trans
    (Nat.add_le_add (restricted_three fixed index _ _ _) (restricted_one fixed index _))

/-- Each free cycle variable of a member has degree at most four, because each term is a product
of at most four multilinear factors. -/
private theorem memberResidual_degreeOf_le (member : Fin 2) (witness : config.Oracle.Data)
    (data : MemberData config) :
    (memberResidual config member witness data fixed).degreeOf index ≤ 4 := by
  unfold memberResidual
  split
  · exact (degreeOf_add_le index _ _).trans
      (max_le ((restricted_three fixed index _ _ _).trans (by norm_num))
        (restricted_four fixed index _ _ _ _))
  · refine (degreeOf_add_le index _ _).trans (max_le ?_ ((restricted_two fixed index _ _).trans
      (by norm_num)))
    exact (degreeOf_add_le index _ _).trans
      (max_le (restricted_four fixed index _ _ _ _)
        ((restricted_three fixed index _ _ _).trans (by norm_num)))

end Degree

/-- Substituting the next challenge into the first free variable of a member appends that
challenge to the fixed cycles. -/
private theorem partialEvalFirst_memberResidual (config : ValueConfig) (member : Fin 2)
    (witness : config.Oracle.Data) (data : MemberData config) {remaining : ℕ}
    (fixed : FixedCycles config (remaining + 1)) (challenge : F128) :
    CMvPolynomial.partialEvalFirst challenge (memberResidual config member witness data fixed) =
      memberResidual config member witness data (remaining := remaining)
        ⟨fixed.val ++ [challenge], Spartan.length_append_singleton_add _ _ fixed.property⟩ := by
  unfold memberResidual
  split <;>
    simp only [registerResidual, ramResidual, restrictedCycle, CMvPolynomial.partialEvalFirst_add,
      CMvPolynomial.partialEvalFirst_mul, Spartan.partialEvalFirst_restrictTable]

/-- **Member `member` of the value evaluation as an ArkLib Sum-check summand of degree four**:
`registerResidual` for member `0` and `ramResidual` for member `1`. Its statement with $k$ cycle
variables left is the member data with the challenges fixed so far (`FixedCycles`), and fixing a
variable appends the challenge. Its oracle is the configured bundle at every round, unchanged.
`crates/binary-jolt-verifier/src/claims/val_evaluation.rs::RegistersValEvaluationSymbolic`,
`crates/binary-jolt-verifier/src/claims/val_evaluation.rs::RamValEvaluationSymbolic` -/
def memberSummand (config : ValueConfig) (member : Fin 2) : Summand F128 4 where
  Stmt remaining := MemberStatement config remaining
  Oracle _ := config.Oracle
  poly statement witness := ⟨memberResidual config member witness statement.1 statement.2,
    fun index => memberResidual_degreeOf_le statement.2 index member witness statement.1⟩
  fixStmt challenge statement := (statement.1, ⟨statement.2.val ++ [challenge],
    Spartan.length_append_singleton_add _ _ statement.2.property⟩)
  fixOracle _ := OracleMap.id _
  poly_fix challenge statement witness :=
    (partialEvalFirst_memberResidual config member witness statement.1 statement.2
      challenge).symm

/-- **The batched summand of the value evaluation**: ArkLib's `Summand.sumOf memberSummand`, the
combination $\beta_R \cdot (\text{register}) + \beta_M \cdot (\text{RAM})$ with the weights in the
statement, except that both members read one shared copy of the oracle data. `Summand.sumOf` keeps
one copy per member (`OracleBundle.indexed`), and Rust runs both members over one committed table.
`crates/binary-jolt-verifier/src/stages/memory/value/verify.rs::verify_with_advice` -/
def valueSummand (config : ValueConfig) : Summand F128 4 where
  Stmt remaining := (Summand.sumOf (memberSummand config)).Stmt remaining
  Oracle _ := config.Oracle
  poly statement witness := (Summand.sumOf (memberSummand config)).poly statement fun _ => witness
  fixStmt := (Summand.sumOf (memberSummand config)).fixStmt
  fixOracle _ := OracleMap.id _
  poly_fix challenge statement witness :=
    (Summand.sumOf (memberSummand config)).poly_fix challenge statement fun _ => witness

/-- **The shared-oracle summand is `Summand.sumOf` on copied oracle data.** A claim about
`valueSummand` with oracle data `witness` holds exactly when the same claim about
`Summand.sumOf memberSummand` holds with `witness` given to both members. -/
theorem mem_valueSummand_language (config : ValueConfig) {gridSize : ℕ} (grid : Fin gridSize → F128)
    (remaining : ℕ) (claim : F128 × (valueSummand config).Stmt remaining)
    (witness : config.Oracle.Data) :
    (claim, witness) ∈ (valueSummand config).language grid remaining ↔
      (claim, fun _ => witness) ∈
        (Summand.sumOf (memberSummand config)).language grid remaining :=
  Iff.rfl

/-- The two RAM claims that `Batching.combineClaims` combines with $(\gamma_v, \gamma_f)$:
$\mathrm{RamVal} + \iota$ and $\mathrm{RamFinal} + \iota$ with $\iota = \tilde M_0(a_{\rm ram}, p)$
(`initialMemoryAt`), each with the input record as its statement.
`crates/binary-jolt-verifier/src/claims/val_evaluation.rs::RamValEvaluationSymbolic::input_expression` -/
def ramClaims (config : ValueConfig) (input : ValueInput config) :
    Fin 2 → F128 × ValueInput config :=
  let initialMemory := initialMemoryAt config input.aRam input.p
  fun index => (![input.ramVal + initialMemory, input.ramFinal + initialMemory] index, input)

/-- The two member claims that `Batching.combineClaims` combines with $(\beta_R, \beta_M)$: the
register claim `RegistersVal` and the combined RAM claim `ramTarget`, each with the member data
and no cycle coordinate fixed. -/
def memberClaims (config : ValueConfig) (input : ValueInput config) (γ : Fin 2 → F128)
    (ramTarget : F128) : Fin 2 → F128 × MemberStatement config config.logT :=
  fun index => (![input.registersVal, ramTarget] index, (⟨input, γ⟩, ⟨[], Nat.zero_add _⟩))

/-- The true native values at the cycle point $r_5$: `RdWa` at $(a_{\rm reg}, r_5)$, `Store` at
$r_5$, `Inc` at $(p, r_5)$ and `RamRa` at $(a_{\rm ram}, r_5)$, computed from the trace columns of
the oracle data. These are the honest prover's messages.
`crates/binary-jolt-verifier/src/claims/val_evaluation.rs::RamValEvaluationOutputClaims` -/
def nativeValuesAt (config : ValueConfig) (aRam : Fin config.logKRam → F128) (p : Fin 6 → F128)
    (r₅ : Fin config.logT → F128) (witness : config.Oracle.Data) :
    Verifier.Stages.Memory.Value.Values :=
  ⟨EvalContext.mleAt r₅ (writeAddressTable config witness aRam),
    EvalContext.mleAt r₅ (storeTable config witness),
    EvalContext.mleAt r₅ (incrementTable config witness p),
    EvalContext.mleAt r₅ (ramAddressTable config witness aRam)⟩

/-- The true port write values $\mathrm{WA}_P(a_{\rm ram}, p, r_5)$, in port order.
`crates/binary-jolt-verifier/src/claims/val_evaluation.rs::RamValEvaluationOutputClaims` -/
def portValuesAt (config : ValueConfig) (aRam : Fin config.logKRam → F128) (p : Fin 6 → F128)
    (r₅ : Fin config.logT → F128) (witness : config.Oracle.Data) : Fin config.portCount → F128 :=
  fun port => EvalContext.mleAt r₅ (portTable config port witness aRam p)

/-- The value of the batched summand at the final point $r_5$ from the output values, the
verifier's expected final claim $\beta_R \mathrm{out}_R + \beta_M \mathrm{out}_M$ with
$\ell = \mathrm{lt}(r_5, r_4)$:
$\mathrm{out}_R = \ell \cdot \mathrm{rdWa} \cdot \mathrm{inc} +
\ell \cdot \mathrm{rdWa} \cdot \mathrm{store} \cdot \mathrm{inc}$ and
$\mathrm{out}_M = \gamma_v \ell \cdot \mathrm{ramRa} \cdot \mathrm{store} \cdot \mathrm{inc} +
\gamma_f \mathrm{ramRa} \cdot \mathrm{store} \cdot \mathrm{inc} +
\gamma_v w \, \mathrm{eq}(r_4, r_5) \cdot \mathrm{store} \cdot \mathrm{inc} +
(\gamma_v \ell + \gamma_f) \sum_P \mathrm{wa}_P$.
`crates/binary-jolt-verifier/src/claims/val_evaluation.rs::RamValEvaluationSymbolic::output_expression`,
`Verifier.Stages.Memory.Value.expected` -/
def terminalValue (config : ValueConfig) (input : ValueInput config) (γ β : Fin 2 → F128)
    (r₅ : Fin config.logT → F128) (values : Verifier.Stages.Memory.Value.Values)
    (portValues : Fin config.portCount → F128) : F128 :=
  let before := lt r₅ input.r₄
  let weight := protectionWeightAt config input.γp input.aRam
  β 0 * (before * values.rdWa * values.inc + before * values.rdWa * values.store * values.inc) +
    β 1 * (γ 0 * before * values.ramRa * values.store * values.inc +
      γ 1 * values.ramRa * values.store * values.inc +
      γ 0 * weight * eq input.r₄ r₅ * values.store * values.inc +
      (γ 0 * before + γ 1) * ∑ port, portValues port)

end BinaryJoltQed.Piop.Memory.Value
