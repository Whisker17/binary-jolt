import BinaryJoltQed.Piop.Reduce.Cycles.Defs.Protocol
import BinaryJoltQed.Protocol.Catalogue.Semantics

/-!
# The input and output languages of the final cycle reduction

The input language holds when every claim that the earlier stages leave to the final cycle
reduction is true about the committed table. A member combines several claims with the
coefficients that the verifier draws, so the language states each claim on its own: the claim of
a member at the coefficient vector that is $1$ at one position and $0$ elsewhere. Each native
claim is a sum over the $2^t$ cycles of the member's terms (`termsSum`); each tensor claim is a
sum over the cycles and the committed columns.

The output language holds when the trace column values $C$ are the true values of the trace
columns at the final point $r_6$, and, when the table grows, the family endpoint's residual is
the member's weight times its true value at $r_6$ (`familyGrowthValue`), which `open.columns`
must prove.

The canonical claims (`CanonicalClaimsHold`) state the eight RV64I input claims as the openings
that the earlier stages name: the bytecode address claim, the two RAM address claims, the four
router columns and `Inc`, each the extension of its table in `Protocol.Tables` at the upstream
points. `Statements.lean` relates them to `InputClaimsHold` (`ReduceCyclesInputClaimsIff`).

## Main definitions

* `InputClaimsHold`, `inputLanguage`: the true input claims.
* `outputLanguage`: the true output claims.
* `tableAt`, `foldOf`, `layoutDigitPoints`, `CanonicalClaimsHold`: the canonical openings.

## Main statements

None.
-/

noncomputable section

namespace BinaryJoltQed.Piop.Reduce.Cycles

open Interactive
open BinaryJoltQed.Protocol BinaryJoltQed.Verifier BinaryJoltQed.Verifier.Transcript

variable {admitted : Admitted} {O : OracleBundle}

/-- **The input claims of the final cycle reduction hold** for the input `input` and the oracle
data `data`, with the trace rows read through `view`:
1. the address claim of `memory.bytecode` is the sum of the bytecode read-cycle member;
2. the two RAM address claims are the sums of the RAM address-product member at
   $\gamma = (1, 0)$ and $\gamma = (0, 1)$;
3. each of the five column claims, `VariantBits`, $\mathrm{Pos}_0$, $\mathrm{Pos}_1$ and
   `ShouldBranch` at $r_3$ and `Inc` at $r_5$, is the sum of the bits-reduction member at the
   corresponding unit vector $\delta$. The two position claims include the digit-zero
   corrections of `bitsReductionInput`;
4. each added column claim is the sum of its own terms;
5. each tensor claim is $\sum_j \sum_z \hat\omega(j, z)\, \mathrm{Bits}(j, z)$ over the committed
   table;
6. for each chunk $c_k$ of the mirror set, the mirror claim
   $\sum_j \mathrm{eq}(r_3, j)\, \mathrm{Chunk}_{c_k}(u_{c_k}, j)\, \mathrm{Flip}_{c_k}(u_{c_k}, j)
   = \prod_h u_{c_k,h}(1 + u_{c_k,h})$ holds. It holds exactly when the chunk's mirror residual
   vanishes at $(r_3, u_{c_k})$ (`MirrorClaimIffResidualEval`). -/
def InputClaimsHold (view : TableView admitted O) (shape : BatchShape admitted)
    (input : ConfiguredInput view shape) (data : O.Data) : Prop :=
  let rows := view.traceRow data
  let record := input.base
  termsSum rows (bytecodeReadCycleTerms record) = record.claims.addressClaim ∧
    termsSum rows (ramRaProductTerms record (Pi.single 0 1)) = record.claims.ramRaRead ∧
    termsSum rows (ramRaProductTerms record (Pi.single 1 1)) = record.claims.ramRaVal ∧
    (∀ functional : Fin 5, termsSum rows (bitsReductionTerms record (Pi.single functional 1)) =
      bitsReductionInput record (Pi.single functional 1)) ∧
    (∀ i, termsSum rows (addedClaimTerms record input.added (Pi.single i 1)) =
      (input.added i).value) ∧
    (∀ i, ∑ j, ∑ z, (input.family i).weight j z * view.cells data j z = (input.family i).value) ∧
    ∀ k, termsSum rows (chunkMirrorTerms shape.mirror record (Pi.single k 1)) =
      Protocol.mirrorTarget (digitPoint record (mirrorIndex shape.mirror k))

/-- The input language of the final cycle reduction: the inputs and oracle data whose input
claims hold (`InputClaimsHold`). -/
def inputLanguage (view : TableView admitted O) (shape : BatchShape admitted) :
    Set (ConfiguredInput view shape × O.Data) :=
  {claim | InputClaimsHold view shape claim.1 claim.2}

/-- **The output language of the final cycle reduction**:
1. the column values $C$ are the true values
   $\mathrm{Bits}(y, r_6) = \sum_j \mathrm{eq}(r_6, j)\, \mathrm{Bits}(y, j)$ of the trace columns
   at the final point $r_6$ (`columnValuesAt`);
2. the family endpoint is present exactly when the family member defers (`familyDeferred`);
3. when present, its residual is its weight times the member's value at $r_6$ over all committed
   columns, growth sheets included (`familyGrowthValue`). This is the claim that `open.columns`
   proves. -/
def outputLanguage (view : TableView admitted O) (shape : BatchShape admitted) :
    Set (CyclesOutput view shape × O.Data) :=
  {claim |
    claim.1.columns = columnValuesAt view claim.1.point claim.2 ∧
    (claim.1.endpoint.isSome = familyDeferred view shape) ∧
    ∀ endpoint ∈ claim.1.endpoint, endpoint.residual =
      endpoint.weight *
        familyGrowthValue view endpoint.claims endpoint.gammas claim.1.point claim.2}

/-! ## The canonical openings -/

/-- The extension of a table over $2^n$ indices and $2^t$ cycles at the point $(u, r)$:
$\sum_v \sum_j \mathrm{eq}(u, v)\, \mathrm{eq}(r, j)\, f[v, j]$. -/
def tableAt {n logT : ℕ} (u : Fin n → F128) (r : Fin logT → F128)
    (table : Fin (2 ^ n) → Fin (2 ^ logT) → F128) : F128 :=
  ∑ v, ∑ j, Protocol.eq u (Protocol.bits v) * Protocol.eq r (Protocol.bits j) * table v j

/-- The fold of each bytecode group, read from the record's five folds in `CycleWeight` order. -/
def foldOf (record : StageInput admitted) : Tables.BytecodeGroup → F128
  | .router => record.folds[0]
  | .read => record.folds[1]
  | .value => record.folds[2]
  | .entry => record.folds[3]
  | .next => record.folds[4]

/-- The digit points of the chunks in `Layout.constraintChunks` order, read from the upstream
points: the bytecode chunks at consecutive slices of $a_{\rm bc}$, the RAM chunks at consecutive
slices of $a_{\rm ram}$, then $p_0 = x_{6:9}$ and $p_1 = x_{9:12}$, as `Protocol.mirrorInput`
reads them.
`crates/binary-jolt-verifier/src/stages/reduce/cycles/chunk_mirror.rs::ChunkMirror` -/
def layoutDigitPoints (record : StageInput admitted) : List (List F128) :=
  EvalContext.chunkPoints (pointOf record.aBc) admitted.widths.bytecode 0 ++
    EvalContext.chunkPoints (pointOf record.aRam) admitted.widths.ram 0 ++
    [List.ofFn (EvalContext.slice (pointOf record.x) 6 3),
      List.ofFn (EvalContext.slice (pointOf record.x) 9 3)]

/-- **The eight canonical openings** of the RV64I record `record` on the table `bits`, each the
extension of its table at the upstream points:
1. the address claim is `Tables.bytecodeAddressClaim` at $a_{\rm bc}$, with the record's folds
   and the cycle weights at $r_3, r_4, r_5$;
2. the two RAM address claims are `Tables.ramRa` at $(a_{\rm ram}, r_4)$ and
   $(a_{\rm ram}, r_5)$;
3. `VariantBits` is `Tables.variantBits` at $(x_{0:10}, r_3)$;
4. $\mathrm{Pos}_d$ is `Tables.posTable` at $(p_d, r_3)$, with the restored digit zero;
5. `ShouldBranch` is `Tables.sbTable` at $r_3$;
6. `Inc` is `Tables.incTable` at $(x_{0:6}, r_5)$.
`crates/binary-jolt-verifier/src/stages/reduce/cycles/verify.rs::from_upstream` -/
def CanonicalClaimsHold (record : StageInput admitted)
    (bits : Fin (2 ^ admitted.logT) → Fin 256 → F128) : Prop :=
  let x := pointOf record.x
  let r₃ := pointOf record.r₃
  let r₅ := pointOf record.r₅
  let claims := record.claims
  claims.addressClaim = ∑ k, Protocol.eq (pointOf record.aBc) (Protocol.bits k) *
      Tables.bytecodeAddressClaim admitted.widths bits (foldOf record)
        (Tables.bytecodeCycleWeight r₃ (pointOf record.r₄) r₅) k ∧
    claims.ramRaRead = tableAt (pointOf record.aRam) (pointOf record.r₄)
      (Tables.ramRa admitted.widths bits) ∧
    claims.ramRaVal = tableAt (pointOf record.aRam) r₅ (Tables.ramRa admitted.widths bits) ∧
    claims.variantBits = tableAt (EvalContext.slice x 0 10) r₃
      (Tables.variantBits admitted.widths bits) ∧
    claims.posRa0 = tableAt (EvalContext.slice x 6 3) r₃ (Tables.posTable bits 0) ∧
    claims.posRa1 = tableAt (EvalContext.slice x 9 3) r₃ (Tables.posTable bits 1) ∧
    claims.shouldBranch = ∑ j, Protocol.eq r₃ (Protocol.bits j) * Tables.sbTable bits j ∧
    claims.inc = tableAt (EvalContext.slice x 0 6) r₅ (Tables.incTable bits)

end BinaryJoltQed.Piop.Reduce.Cycles
