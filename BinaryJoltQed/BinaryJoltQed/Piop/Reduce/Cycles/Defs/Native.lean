import BinaryJoltQed.Piop.Reduce.Cycles.Defs.Family

/-!
# The configured batch: its shape, input, coefficients and native part

The final cycle reduction of a native configuration and occupancy has a *shape*
(`BatchShape`): the mirror set, the number of column claims that mask 3 adds to the
bits-reduction member, and the number of tensor claims of the joint family member when some
family record is live. The shape fixes the messages and challenges. The input statement
(`ConfiguredInput`) carries the RV64I record, the added column claims and the tensor claims, in
Rust's order.

The native part of the host (`nativePart`) has the four native members, followed by the joint
family member when it is present and the table does not grow. The hosted members
(`familyMembers`) are the joint family member when it is present and the table grows, and none
otherwise. RV64I is the shape `BatchShape.base` over `baseView`: the certified mirror set, no
added claim, no family.

## Main definitions

* `BatchShape`, `BatchShape.base`, `familySize`, `familyChecked`, `familyDeferred`,
  `checkedCount`.
* `ConfiguredInput`, `ConfiguredInput.ofBase`.
* `MemberCoefficients`: $(\delta, \kappa, \gamma, \mu, \gamma_F)$.
* `nativeInputs`, `nativeTerms`: the input claim and the terms of each native member.
* `nativePart`, `nativeShape`, `familyShapes`, `familyMembers`, `hostClaims`: the arguments of
  `Hosted.hostProtocol`.

## Main statements

None.
-/

noncomputable section

namespace BinaryJoltQed.Piop.Reduce.Cycles

open Interactive Hosted
open Integer.Bridge (boundedPolynomial degreeOf_boundedPolynomial_le)
open BinaryJoltQed.Verifier BinaryJoltQed.Verifier.Transcript

variable {admitted : Admitted} {O : OracleBundle}

/-- **The shape of the batch** for a native configuration and occupancy.
* `mirror`: the chunks that the mirror member tests.
* `addedCount`: the number of column claims added to the bits-reduction member: the Inc link,
  the bridge functional and the straddle functional, each when its configuration has it.
* `familyCount`: `none` when no family record is live, and then the batch hosts nothing; or
  `some n` with the $n$ tensor claims of the joint family member.
`crates/binary-jolt-verifier/src/stages/reduce/cycles/verify.rs::verify_stream` -/
structure BatchShape (admitted : Admitted) where
  /-- The mirror set. -/
  mirror : MirrorSet admitted.widths
  /-- The number of added column claims. -/
  addedCount : ℕ
  /-- The number of tensor claims, when a family record is live. -/
  familyCount : Option ℕ

/-- The RV64I shape: the certified mirror set, no added column claim and no family. -/
def BatchShape.base (admitted : Admitted) : BatchShape admitted :=
  ⟨certifiedMirrorSet admitted.widths, 0, none⟩

/-- The number of tensor claims, zero without a family. -/
def familySize (shape : BatchShape admitted) : ℕ := shape.familyCount.getD 0

/-- The joint family member is present and checked with the natives: the table does not grow. -/
def familyChecked (view : TableView admitted O) (shape : BatchShape admitted) : Bool :=
  shape.familyCount.isSome && !view.grows

/-- The joint family member is present and defers: the table grows. -/
def familyDeferred (view : TableView admitted O) (shape : BatchShape admitted) : Bool :=
  shape.familyCount.isSome && view.grows

/-- The number of native claims after the four natives: one for a checked family member. -/
def checkedCount (view : TableView admitted O) (shape : BatchShape admitted) : ℕ :=
  if familyChecked view shape then 1 else 0

/-- **The input statement of the configured batch**: the RV64I record, the added column claims
(Inc link, bridge, straddle, in that order) and the tensor claims of the joint family member, in
the global order of `FamilyClaims::ordered`, port straddle claims included.
`crates/binary-jolt-verifier/src/verifier/reduce.rs::verify_stream`,
`crates/binary-jolt-verifier/src/stages/reduce/cycles/family/claims.rs::FamilyClaims::ordered` -/
structure ConfiguredInput (view : TableView admitted O) (shape : BatchShape admitted) where
  /-- The RV64I record: the eight claims, the points and the folds. -/
  base : StageInput admitted
  /-- The added column claims. -/
  added : Fin shape.addedCount → AddedColumnClaim view.traceColumns
  /-- The tensor claims of the joint family member. -/
  family : Fin (familySize shape) → TensorClaim view

/-- The RV64I record as an input of the RV64I shape, which has no added claim and no family. -/
def ConfiguredInput.ofBase (view : TableView admitted O) (record : StageInput admitted) :
    ConfiguredInput view (BatchShape.base admitted) :=
  ⟨record, Fin.elim0, Fin.elim0⟩

/-- The coefficients that the verifier draws before the host batch, as one challenge, in Rust's
order: $\delta$ for the five native column functionals, $\kappa$ for the added column claims,
$\gamma$ for the two RAM address claims, $\mu$ for the mirrored chunks, then $\gamma_F$, one per
tensor claim. No message lies between these draws.
`crates/binary-jolt-verifier/src/stages/reduce/cycles/mod.rs::ReduceCyclesBatchSumchecks::draw_challenges`,
`crates/binary-jolt-verifier/src/stages/reduce/cycles/family/hosted.rs::FamilyMember::draw_admitted` -/
abbrev MemberCoefficients (shape : BatchShape admitted) :=
  (Fin 5 → F128) × (Fin shape.addedCount → F128) × (Fin 2 → F128) ×
    (Fin shape.mirror.chunks.card → F128) × (Fin (familySize shape) → F128)

/-- The input claim of each native member, in member order: the address claim, the two RAM
address claims combined with $\gamma$, the column claims combined with $\delta$ and the added
claims with $\kappa$, and the mirror target combined with $\mu$.
`crates/binary-jolt-verifier/src/stages/reduce/cycles/mod.rs::ReduceCyclesBatchSumchecks` -/
def nativeInputs {view : TableView admitted O} {shape : BatchShape admitted}
    (input : ConfiguredInput view shape) (coefficients : MemberCoefficients shape) : Fin 4 → F128 :=
  let (δ, κ, γ, μ, _) := coefficients
  let record := input.base
  ![record.claims.addressClaim,
    γ 0 * record.claims.ramRaRead + γ 1 * record.claims.ramRaVal,
    bitsReductionInput record δ + ∑ i, κ i * (input.added i).value,
    ∑ k, μ k * Protocol.mirrorTarget (digitPoint record (mirrorIndex shape.mirror k))]

/-- The terms of each native member, in member order, over the trace columns. The added column
claims join the bits-reduction member. -/
def nativeTerms {view : TableView admitted O} {shape : BatchShape admitted}
    (input : ConfiguredInput view shape) (coefficients : MemberCoefficients shape) :
    Fin 4 → List (FactorTerm admitted view.traceColumns) :=
  let (δ, κ, γ, μ, _) := coefficients
  let record := input.base
  ![bytecodeReadCycleTerms record, ramRaProductTerms record γ,
    bitsReductionTerms record δ ++ addedClaimTerms record input.added κ,
    chunkMirrorTerms shape.mirror record μ]

/-- The native claims run on all cycle rounds. The prover sends one value per trace column.
`crates/binary-jolt-verifier/src/stages/reduce/cycles/verify.rs::verify_stream` -/
def nativeShape (view : TableView admitted O) (shape : BatchShape admitted) : NativeShape where
  claimCount := 4 + checkedCount view shape
  rounds := admitted.logT
  rounds_pos := admitted.dims.trace.1
  degrees _ := Verifier.Stages.Reduce.Cycles.degree admitted
  degrees_pos _ := lt_of_lt_of_le (by decide : 0 < 3) (le_max_left _ _)
  valueCount := view.traceColumns

/-- **The native part of the host**: the four native members, then the joint family member when
it is checked with them, over the $t$ cycle rounds, each of degree
$D = \max(3, 1 + m_{\rm bc}, 1 + m_{\rm ram})$. The prover sends the $W_T$ trace column values $C$
at the final point; each native term is computed from $C$ (`termsValueAt`, `familyTerm`).
`crates/binary-jolt-verifier/src/stages/reduce/cycles/verify.rs::verify_stream` -/
def nativePart (view : TableView admitted O) (shape : BatchShape admitted)
    (input : ConfiguredInput view shape) (coefficients : MemberCoefficients shape) :
    NativePart (HostOracle view (familySize shape)) (nativeShape view shape) where
  summand claim data := boundedPolynomial (Verifier.Stages.Reduce.Cycles.degree admitted)
    (Fin.addCases (motive := fun _ => MvPolynomial (Fin admitted.logT) F128)
      (fun member => termsPolynomial (view.traceRow data.1) (nativeTerms input coefficients member))
      (fun _ => familyPolynomial view input.family coefficients.2.2.2.2 data.1) claim)
  degreeOf_summand_le _ _ round := degreeOf_boundedPolynomial_le _ _ round
  values data point := columnValuesAt view point data.1
  term point C claim :=
    Fin.addCases (motive := fun _ => F128)
      (fun member => termsValueAt point C (nativeTerms input coefficients member))
      (fun _ => familyTerm view input.family coefficients.2.2.2.2 point C) claim

/-- Only a deferring family adds a hosted window. The native part checks any other family. -/
def familyShapes (view : TableView admitted O) (shape : BatchShape admitted) : List MemberShape :=
  if familyDeferred view shape then [familyShape admitted] else []

/-- **The hosted members of the batch**: the joint family member when it defers, and none
otherwise. -/
def familyMembers (view : TableView admitted O) (shape : BatchShape admitted) :
    HostedMembers (HostOracle view (familySize shape)) (familyShapes view shape) := by
  unfold familyShapes
  split
  · exact Integer.Bridge.singleMember (familyMember view (familySize shape))
  · exact noMembers

/-- The input claims of the host, natives first, then the members
(`crates/binary-jolt-verifier/src/stages/hosted.rs::reduce`): the four native inputs, the family
input when the family is checked, and the family input when it defers. -/
def hostClaims (view : TableView admitted O) (shape : BatchShape admitted)
    (input : ConfiguredInput view shape) (coefficients : MemberCoefficients shape) :
    Fin ((nativeShape view shape).claimCount + (familyShapes view shape).length) → F128 :=
  Fin.append
    (Fin.append (nativeInputs input coefficients)
      fun (_ : Fin (checkedCount view shape)) => familyInput input.family coefficients.2.2.2.2)
    fun _ => familyInput input.family coefficients.2.2.2.2

end BinaryJoltQed.Piop.Reduce.Cycles
