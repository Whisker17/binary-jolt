import BinaryJoltQed.Piop.WitnessOracle
import BinaryJoltQed.Piop.Memory.Bytecode.Defs.ProtocolSpec
import BinaryJoltQed.Verifier.Stages.Memory.Bytecode

/-!
# The summand of the bytecode read-address batch

Batch `memory.bytecode` reduces 15 claims about fetched fields, made by batches `router.cycles`,
`memory.read` and `memory.value`, to one claim at a bytecode address point $a_{\mathrm{bc}}$.
Each fetched field is $\sum_k \mathrm{BcRa}[k, j] f(k)$ for a public row function $f$
(`Tables.fetch`). With the 17 bytecode coefficients, the 15 claims, the entry term, the next term
and $\kappa$ combine into one input claim $c_{\mathrm{in}}$ (`inputClaim`). On an honest
witness table, the sum over the $2^b$ bytecode rows $k$ of

$$g(k) = \beta \Big(\sum_e H_e(k) R_e(k) + \kappa \, \mathrm{eq}(k, f)
  \sum_{y < 45} \mathrm{col}_y(k)\Big),$$

where $e$ runs over the five cycle-weight groups (router, read, value, entry, next), $H_e$ is the
public fold table (`foldTable`), $R_e[k] = \sum_j E_e(j) \mathrm{BcRa}[k, j]$ is the weighted
bytecode table (`readTable`), $f$ is the final row and $\mathrm{col}_y$ are the 45 variant
columns of the packed bytecode sheet (`laneSumTable`), equals $\beta c_{\mathrm{in}}$.
See `docs/book/src/protocol/piop.md`, section "Bytecode".

This file builds $g$ as an ArkLib Sum-check summand of degree two over the $b$ bytecode address
variables, least significant first.

## Main definitions

* `Points`, `InputStatement`: the points and claims that the batch reads.
* `bytecodeCoefficient`: the 17 coefficients by name.
* `bytecodeContext`: the catalogue context of the batch, from which the folds are read.
* `foldTable`, `readTable`, `eqFinalAt`, `laneSumTable`, `columnAt`: the tables and values of the
  summand and of the terminal check.
* `inputClaim`: the input claim $c_{\mathrm{in}}$.
* `AddressCoordinates`: the Sum-check challenges drawn so far.
* `productSummand`: a Sum-check summand of degree two from a family of pairs of tables.
* `addressSummand`: $g$ as an ArkLib Sum-check summand of degree two.
* `addressClaimAt`: the true address claim $z_{\mathrm{bc}}$ at a point.

## References

* `docs/arklib-model/ledger.md`, row `memory.bytecode`.
* `crates/binary-jolt-verifier/src/claims/bytecode_read.rs::BytecodeReadAddressSymbolic` and
  `crates/binary-jolt-verifier/src/stages/memory/bytecode/bytecode_read.rs::BytecodeReadAddress`.
-/

noncomputable section

namespace BinaryJoltQed.Piop.Memory.Bytecode

open CPoly Interactive Interaction OracleComp Sumcheck
open BinaryJoltQed.Protocol BinaryJoltQed.Verifier BinaryJoltQed.Verifier.Transcript
open Protocol.Tables (BytecodeGroup)

/-- The points that batch `memory.bytecode` reads from the earlier batches. Each is stored once
and carried to the output.
* `x`: the 17 coordinates of batch `router.slots`. The first six, $p = x_{0:6}$, are the word-bit
  point of the router claims, and the kind selectors read the slots of `factorPoint`.
* `aRam`: the RAM address point of batch `memory.read`; five of its coordinates are the register
  address point $a_{\mathrm{reg}}$ of the register claims (`EvalContext.aReg`).
* `r₃`, `r₄`, `r₅`: the cycle points of batches `router.cycles`, `memory.read` and `memory.value`.

-- NOTE: the executable stage's input `Verifier.Stages.Memory.Bytecode.In` has no `r₄` and `r₅`,
-- since the verifier never evaluates the cycle weights at these points; Rust passes them into
-- the member's input points. Here they enter the input language through `ClaimsHold`, which
-- opens the register claims at $r_4$ and $r_5$, and the honest summand and the output language
-- through the cycle weights.
`crates/binary-jolt-verifier/src/claims/bytecode_read.rs::BytecodeReadAddressInputClaims` -/
structure Points (admitted : Admitted) where
  /-- The 17 coordinates $x$ of batch `router.slots`. -/
  x : Fin 17 → F128
  /-- The RAM address point $a_{\mathrm{ram}}$. -/
  aRam : Fin admitted.logKRam → F128
  /-- The cycle point $r_3$ of batch `router.cycles`. -/
  r₃ : Fin admitted.logT → F128
  /-- The cycle point $r_4$ of batch `memory.read`. -/
  r₄ : Fin admitted.logT → F128
  /-- The cycle point $r_5$ of batch `memory.value`. -/
  r₅ : Fin admitted.logT → F128

/-- The input statement of batch `memory.bytecode`: the 15 fetched-field claims of batches
`router.cycles`, `memory.read` and `memory.value`, and the points at which they were made. -/
structure InputStatement (admitted : Admitted) where
  /-- The points of the earlier batches. -/
  points : Points admitted
  /-- The 15 fetched-field claims. -/
  claims : Verifier.Stages.Memory.Bytecode.Claims

/-- The 17 bytecode coefficients by name, read from the drawn vector in `BytecodeChallenge`
order (`Verifier.Stages.Memory.Bytecode.coeff`): the 14 claim coefficients, the entry and next
coefficients, then $\kappa$. The consumer and capture coefficients, which a public RV64I program
does not draw, are zero. -/
def bytecodeCoefficient (coefficients : Fin 17 → F128) : BytecodeChallenge → F128 :=
  Verifier.Stages.Memory.Bytecode.coeff (Vector.ofFn coefficients)

/-- The catalogue context of batch `memory.bytecode` at the bytecode address point `aBc`: the
public data of `admitted`, the points `points`, the coefficients, and zero for every point
and coefficient that the batch does not read. The folds `EvalContext.bytecodeFolds` and the
address claim table `VirtualPolynomial.table .bytecodeAddressClaim` are read from it. -/
def bytecodeContext (admitted : Admitted) (points : Points admitted)
    (coefficients : Fin 17 → F128) (aBc : Fin admitted.logKBytecode → F128) :
    EvalContext F128 where
  logT := admitted.logT
  widths := admitted.widths
  dims := admitted.dims
  pub := admitted.pub
  inputRam := admitted.inputRam
  protectedWords := admitted.protectedWords
  lowestAddress := admitted.lowestAddress.toBitVec
  encoded := admitted.encoded
  pcRange := admitted.pcRange
  θ := Encoding.theta
  τ _ := 0
  ρ₁ _ := 0
  r₁ _ := 0
  x := points.x
  r₃ := points.r₃
  τOut _ := 0
  aRam := points.aRam
  r₄ := points.r₄
  r₅ := points.r₅
  aBc := aBc
  r₆ _ := 0
  laneA := 0
  laneB := 0
  γRead _ := 0
  γProtect := 0
  γRamVal _ := 0
  γBc := bytecodeCoefficient coefficients
  γRamRa _ := 0
  δ _ := 0
  μ _ := 0

/-- The public fold table $H_e$ of group `e` at the bytecode row `k`: the fold
`EvalContext.bytecodeFolds` with the address point at the Boolean point of `k`, which is the
value of the fold's row function at `k`. For example
$H_{\mathrm{entry}}(k) = \gamma_{\mathrm{entry}} \mathrm{lift}(\mathrm{pc}_k, p)$.
See `docs/book/src/protocol/piop.md`, section "Bytecode".
`crates/binary-jolt-verifier/src/public/bytecode.rs::BytecodeWeights::row`,
`crates/binary-jolt-verifier/src/public/bytecode.rs::BytecodeWeights::row_parts` and
`crates/binary-jolt-verifier/src/public/bytecode.rs::BytecodeWeights::fold_pc` -/
def foldTable (admitted : Admitted) (points : Points admitted)
    (coefficients : Fin 17 → F128) (e : BytecodeGroup) :
    Fin (2 ^ admitted.logKBytecode) → F128 :=
  fun k => (bytecodeContext admitted points coefficients (bits k)).bytecodeFolds e

/-- The weighted bytecode table $R_e[k] = \sum_{j < T} E_e(j) \mathrm{BcRa}[k, j]$ of group `e`
(`Tables.bytecodeWeighted`), with the cycle weights $\mathrm{eq}(r_3, j)$, $\mathrm{eq}(r_4, j)$,
$\mathrm{eq}(r_5, j)$, $\mathrm{eq}(0, j)$ and $\mathrm{next}(r_3, j)$
(`Tables.bytecodeCycleWeight`), on the witness table `bits`.
`crates/binary-jolt-prover/src/optimized/address.rs::AddressKernel::output_claims` -/
def readTable (admitted : Admitted) (points : Points admitted) (bits : BitTable admitted)
    (e : BytecodeGroup) : Fin (2 ^ admitted.logKBytecode) → F128 :=
  Tables.bytecodeWeighted admitted.widths (fieldTable bits)
    (Tables.bytecodeCycleWeight points.r₃ points.r₄ points.r₅ e)

/-- $\mathrm{eq}(u, f)$ for the checked final row $f$ of the public rows `pub`
(`PublicRows.finalRow`), zero when there is no final row. -/
def eqFinalOf {a b : ℕ} (pub : Tables.PublicRows a b) (u : Fin b → F128) : F128 :=
  match pub.finalRow with
  | some f => Protocol.eq u (bits f)
  | none => 0

/-- $\mathrm{eq}(u, f)$ for the checked final row $f$ of `admitted` (`eqFinalOf`). This is
`BytecodeAddressDerived.value .eqFinal` at the address point `u`.
`crates/binary-jolt-verifier/src/stages/memory/bytecode/bytecode_read.rs::BytecodeReadAddress::eq_final` -/
def eqFinalAt (admitted : Admitted) (u : Fin admitted.logKBytecode → F128) : F128 :=
  eqFinalOf admitted.pub u

/-- Column `y` of the packed bytecode sheet as a table over the bytecode rows: one at row `k`
when lane `y` of the packed row is set (`packedSheet`, the table of
`StaticPolynomial.table (.bytecodeColumn y)`). -/
def columnTable (admitted : Admitted) (y : Fin 256) : Fin (2 ^ admitted.logKBytecode) → F128 :=
  fun k => Tables.ofBool (packedSheet admitted.lowestAddress.toBitVec admitted.pub k y)

/-- The value of column `y` at the address point `u`, the multilinear extension of
`columnTable`. On the public path these are the 256 static columns that the verifier computes
from the public rows. -/
def columnAt (admitted : Admitted) (u : Fin admitted.logKBytecode → F128) (y : Fin 256) : F128 :=
  EvalContext.mleAt u (columnTable admitted y)

/-- The sum $\sum_{y < 45} \mathrm{col}_y(k)$ of the 45 variant columns at row `k`. At a valid
row that selects one variant it is one.
`crates/binary-jolt-verifier/src/stages/memory/bytecode/bytecode_read.rs::BytecodeReadAddress::expected_output` -/
def laneSumTable (admitted : Admitted) : Fin (2 ^ admitted.logKBytecode) → F128 :=
  fun k => ∑ y : Fin Batches.variantLanes,
    columnTable admitted (Fin.castLE (by decide) y) k

/-- The input claim $c_{\mathrm{in}}$ for the public rows `pub`, whose entry and final PCs
enter the entry and final-PC terms (`inputClaim`). -/
def inputClaimOf {admitted : Admitted}
    (pub : Tables.PublicRows admitted.logKRam admitted.logKBytecode)
    (record : InputStatement admitted) (coefficients : Fin 17 → F128) : F128 :=
  let γ := bytecodeCoefficient coefficients
  let v := record.claims
  let p : Fin 6 → F128 := EvalContext.slice record.points.x 0 6
  γ .imm * v.imm + γ .fallThroughPC * v.fallThroughPC + γ .pcPlusImm * v.pcPlusImm +
    γ .pc * v.pc + γ .variant * v.variant + γ .shiftKind * v.shiftKind +
    γ .accessKind * v.accessKind + γ .keyKind * v.keyKind + γ .branch * v.branch +
    γ .rs1Ra * v.rs1Ra + γ .rs2Ra * v.rs2Ra + γ .rdWaRead * v.rdWaRead +
    γ .rdWaWrite * v.rdWaWrite + γ .store * v.store + γ .next * v.nextPC +
    γ .entry * lift pub.entry p +
    γ .next * ((∏ i, record.points.r₃ i) * lift pub.final p) + γ .kappa

/-- The input claim of batch `memory.bytecode`:
$$c_{\mathrm{in}} = \sum_u \gamma_u v_u + \gamma_{\mathrm{entry}} \mathrm{lift}(\mathrm{entry}, p)
  + \gamma_{\mathrm{next}} \Big(\prod_i r_{3,i}\Big) \mathrm{lift}(\mathrm{final}, p) + \kappa,$$
with $p = x_{0:6}$. The sum runs over the 15 claims $v_u$, and $\gamma_{\mathrm{next}}$ weighs
both the `NextPC` claim and the final-PC term. The constant $\kappa$ is the membership term of
the final row. This is `Verifier.Stages.Memory.Bytecode.ev_input` for the catalogue context.
`crates/binary-jolt-verifier/src/claims/bytecode_read.rs::BytecodeReadAddressSymbolic::input_expression` -/
def inputClaim (admitted : Admitted) (record : InputStatement admitted)
    (coefficients : Fin 17 → F128) : F128 :=
  inputClaimOf admitted.pub record coefficients

/-- The Sum-check challenges drawn so far, in draw order, when `remaining` of the $b$ bytecode
address variables are still free. -/
abbrev AddressCoordinates (admitted : Admitted) (remaining : ℕ) :=
  {challenges : List F128 // challenges.length + remaining = admitted.logKBytecode}

/-- The equality test on field elements derived from decidable equality, as in
`Piop/SpartanOuter/Summand.lean`: ArkLib's Sum-check laws use it. -/
@[reducible] local instance fieldComparison : BEq F128 := instBEqOfDecidableEq

/-- The equality test `fieldComparison` returns true exactly on equal field elements. -/
local instance lawfulFieldComparison : LawfulBEq F128 where
  rfl := by intro value; exact decide_eq_true rfl
  eq_of_beq := by intro left right hEqual; exact of_decide_eq_true hEqual

/-- The two factors of each of the six products of $g$: for a group `e`, the public factor
$\beta H_e$ and the witness factor $R_e$; for the membership term (`none`), the public factor
$\beta \kappa \, \mathrm{eq}(k, f)$ and the public factor $\sum_{y < 45} \mathrm{col}_y(k)$. -/
def summandFactors (admitted : Admitted) (points : Points admitted)
    (coefficients : Fin 17 → F128) (β : F128) (bits : BitTable admitted) :
    Option BytecodeGroup → (Fin (2 ^ admitted.logKBytecode) → F128) ×
      (Fin (2 ^ admitted.logKBytecode) → F128)
  | some e => (fun k => β * foldTable admitted points coefficients e k,
      readTable admitted points bits e)
  | none => (fun k => β * bytecodeCoefficient coefficients .kappa *
      eqFinalAt admitted (Protocol.bits k), laneSumTable admitted)

/-- The polynomial $\sum_t \tilde A_t \tilde B_t$ for a finite family `factors` of pairs of
tables $(A_t, B_t)$ over the bytecode rows, with its first coordinates fixed to the challenges in
`fixed`. Its degree in each free variable is at most two. -/
def productPolynomial (admitted : Admitted) {ι : Type} [Fintype ι]
    (factors : ι → (Fin (2 ^ admitted.logKBytecode) → F128) ×
      (Fin (2 ^ admitted.logKBytecode) → F128))
    {remaining : ℕ} (fixed : AddressCoordinates admitted remaining) :
    CMvPolynomial remaining F128 :=
  ∑ term, Spartan.restrictTable (factors term).1 fixed.val remaining fixed.property *
    Spartan.restrictTable (factors term).2 fixed.val remaining fixed.property

/-- Each free variable of `productPolynomial` has degree at most two, since each factor is
multilinear. -/
private theorem productPolynomial_degreeOf_le (admitted : Admitted) {ι : Type} [Fintype ι]
    (factors : ι → (Fin (2 ^ admitted.logKBytecode) → F128) ×
      (Fin (2 ^ admitted.logKBytecode) → F128))
    {remaining : ℕ} (fixed : AddressCoordinates admitted remaining) (index : Fin remaining) :
    (productPolynomial admitted factors fixed).degreeOf index ≤ 2 := by
  refine Finset.sum_induction _ (fun p : CMvPolynomial remaining F128 => p.degreeOf index ≤ 2)
    (fun _ _ hp hq => (degreeOf_add_le index _ _).trans (max_le hp hq)) (by simp) ?_
  intro term _
  exact (degreeOf_mul_le index _ _).trans
    (Nat.add_le_add (Spartan.degreeOf_restrictTable_le _ _ _ fixed.property index)
      (Spartan.degreeOf_restrictTable_le _ _ _ fixed.property index))

/-- Substituting the next challenge into the first free variable appends that challenge to the
fixed coordinates. -/
private theorem partialEvalFirst_productPolynomial (admitted : Admitted) {ι : Type} [Fintype ι]
    (factors : ι → (Fin (2 ^ admitted.logKBytecode) → F128) ×
      (Fin (2 ^ admitted.logKBytecode) → F128))
    {remaining : ℕ} (fixed : AddressCoordinates admitted (remaining + 1)) (challenge : F128) :
    CMvPolynomial.partialEvalFirst challenge (productPolynomial admitted factors fixed) =
      productPolynomial admitted factors (remaining := remaining)
        ⟨fixed.val ++ [challenge], Spartan.length_append_singleton_add _ _ fixed.property⟩ := by
  dsimp only [productPolynomial]
  rw [← CMvPolynomial.partialEvalFirstHom_apply, map_sum]
  refine Finset.sum_congr rfl fun term _ => ?_
  rw [CMvPolynomial.partialEvalFirstHom_apply, CMvPolynomial.partialEvalFirst_mul,
    Spartan.partialEvalFirst_restrictTable, Spartan.partialEvalFirst_restrictTable]

/-- The ArkLib Sum-check summand of degree two over the $b$ bytecode address variables whose
polynomial on the witness table `bits` is `productPolynomial` of `factors bits`. Its statement
with $k$ variables left is the list of challenges fixed so far (`AddressCoordinates`), and fixing
a variable appends the challenge. Its oracle is the witness table at every round, unchanged. -/
def productSummand (admitted : Admitted) {ι : Type} [Fintype ι]
    (factors : BitTable admitted → ι → (Fin (2 ^ admitted.logKBytecode) → F128) ×
      (Fin (2 ^ admitted.logKBytecode) → F128)) : Summand F128 2 where
  Stmt := AddressCoordinates admitted
  Oracle _ := bitsOracle admitted
  poly fixed bits := ⟨productPolynomial admitted (factors bits) fixed,
    productPolynomial_degreeOf_le admitted (factors bits) fixed⟩
  fixStmt challenge fixed := ⟨fixed.val ++ [challenge],
    Spartan.length_append_singleton_add _ _ fixed.property⟩
  fixOracle _ := OracleMap.id _
  poly_fix challenge fixed bits :=
    (partialEvalFirst_productPolynomial admitted (factors bits) fixed challenge).symm

/-- The summand $g$ of batch `memory.bytecode` as an ArkLib Sum-check summand of degree two, for
the coefficients `coefficients` and the batching coefficient `β`: the sum of the six products of
the multilinear extensions of `summandFactors` (`productSummand`). The membership term is a
product of two multilinear extensions, as Rust evaluates it, so its value at a point is
$\beta \kappa \, \mathrm{eq}(a, f) \sum_{y<45} \mathrm{col}_y(a)$.
`crates/binary-jolt-verifier/src/stages/memory/bytecode/bytecode_read.rs::BytecodeReadAddress` -/
def addressSummand (admitted : Admitted) (points : Points admitted)
    (coefficients : Fin 17 → F128) (β : F128) : Summand F128 2 :=
  productSummand admitted (summandFactors admitted points coefficients β)

/-- The statement of `addressSummand` before the first round: no coordinate is fixed. -/
def initialCoordinates (admitted : Admitted) : AddressCoordinates admitted admitted.logKBytecode :=
  ⟨[], Nat.zero_add _⟩

/-- The address point of a statement with every coordinate fixed, as a function on the $b$
coordinates, in draw order. -/
def addressPoint {admitted : Admitted} (fixed : AddressCoordinates admitted 0) :
    Fin admitted.logKBytecode → F128 :=
  fun i => fixed.val.get (Fin.cast (by simpa using fixed.property.symm) i)

/-- The true address claim $z_{\mathrm{bc}} = \sum_e h_e R_e(a_{\mathrm{bc}})$ at the address
point `aBc`: the multilinear extension at `aBc` of `Tables.bytecodeAddressClaim` with the folds
$h_e$ = `EvalContext.bytecodeFolds` at `aBc` and the cycle weights at $r_3, r_4, r_5$, which is the
table of `VirtualPolynomial.table .bytecodeAddressClaim`. Batch `reduce.cycles` later checks it.
`crates/binary-jolt-verifier/src/claims/bytecode_read.rs::BytecodeReadCycleInputClaims` -/
def addressClaimAt (admitted : Admitted) (points : Points admitted)
    (coefficients : Fin 17 → F128) (aBc : Fin admitted.logKBytecode → F128)
    (bits : BitTable admitted) : F128 :=
  EvalContext.mleAt aBc
    (Tables.bytecodeAddressClaim admitted.widths (fieldTable bits)
      (bytecodeContext admitted points coefficients aBc).bytecodeFolds
      (Tables.bytecodeCycleWeight points.r₃ points.r₄ points.r₅))

end BinaryJoltQed.Piop.Memory.Bytecode
