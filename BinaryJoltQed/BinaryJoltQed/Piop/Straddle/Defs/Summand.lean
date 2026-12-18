import BinaryJoltQed.Piop.Straddle.Defs.Columns
import BinaryJoltQed.Protocol.Tables.Succinct

/-!
# The Sum-check summands of the Zicclsm port protocols

Each port protocol runs Sum-check over one summand. A summand is a product of multilinear
extensions of columns and public tables, with its first coordinates fixed to the challenges drawn
so far (`Spartan.restrictTable`).

* **Straddle link** (degree two, $t$ cycle variables): $W_P(j)\,T_P(j)$ with
  $T_P(j)=\alpha_K C(j)+\alpha_A\,\mathrm{lift}_b(\mathrm{RamAddress}(j))+\alpha_V V_P(b,j)$,
  where $V_L=\mathrm{RdPre}+\mathrm{Inc}$ for loads and $V_S=\mathrm{RdPre}$ for stores
  (`docs/book/src/04-families.md`).
* **Joint protection residual** (degree two, $a$ address variables):
  $N(b,r_3)+C(k)\,\mathrm{WA}_{b,r_3}(k)$, the native residual plus the protected-word mask times
  the summed port writes, which must vanish on the cube.
* **Port-aware read** (degree three, $a+t$ variables, address first):
  $(\mathrm{eq}(r_3,j)\mathrm{RamRa}[k,j]+\sum_P\mathrm{RA}_P[k,j])Z(k,b,j)
  +\gamma\,\mathrm{eq}(q,k)\mathrm{eq}(r_3,j)C(k)\sum_P\mathrm{WA}_P[k,j]$.
* **Port-aware value** (degree four, $t$ cycle variables):
  $h(j)\,(\mathrm{RamRa}\,\mathrm{Store}\,\mathrm{Inc})(j)+h(j)\sum_P\mathrm{WA}_P(j)
  +\gamma_V w\,\mathrm{eq}(r_4,j)(\mathrm{Store}\,\mathrm{Inc})(j)$ with
  $h(j)=\gamma_V\mathrm{lt}(j,r_4)+\gamma_F$.

The equality and less-than weights are multilinear in the summed variables, so their tables
interpolate to the weights themselves, and the final value of each summand is the verifier's
formula in the reported openings (`linkTerminal`, `readTerminal`, `valueTerminal`).

## Main definitions

* `linkSummand`, `protectionSummand`, `readSummand`, `valueSummand`: the four summands.
* `linkWireAt`, `readOpeningsAt`, `valueOpeningsAt`: the honest openings at a point.
* `LinkWire.memberOpenings`: the values one family's link term reads.
* `linkTerminal`, `readTerminal`, `valueTerminal`: the verifier's final formulas.
-/

noncomputable section

namespace BinaryJoltQed.Piop.Straddle

open CPoly Interactive Sumcheck
open BinaryJoltQed.Protocol BinaryJoltQed.Verifier.Transcript

/-- The equality test on field elements derived from decidable equality, the one ArkLib's
Sum-check laws use (as in `Piop/SpartanOuter/Summand.lean`). -/
@[reducible] local instance fieldComparison : BEq F128 := instBEqOfDecidableEq

/-- The equality test `fieldComparison` returns true exactly on equal field elements. -/
local instance lawfulFieldComparison : LawfulBEq F128 where
  rfl := by intro value; exact decide_eq_true rfl
  eq_of_beq := by intro left right hEqual; exact of_decide_eq_true hEqual

/-- The multilinear extension of `table` with its first coordinates fixed to `fixed`, as a
polynomial in the remaining free variables. -/
def restricted {variableCount remaining : ℕ} (table : Fin (2 ^ variableCount) → F128)
    (fixed : FixedPoint variableCount remaining) : CMvPolynomial remaining F128 :=
  Spartan.restrictTable table fixed.val remaining fixed.property

/-! ## The straddle link -/

/-- The increment term of a family's value: $\mathrm{Inc}$ for a load, nothing for a store.
`crates/binary-jolt-verifier/src/stages/router/cycles/straddle.rs::LinkDraws::terms` -/
def loadIncrement : Family → F128 → F128
  | .load, inc => inc
  | .store, _ => 0

/-- The link value $\alpha_K\,\mathit{code}+\alpha_A\,\mathit{address}+\alpha_V(\mathit{rdPre}
+[\text{load}]\,\mathit{inc})$ of one cycle or one record.
`crates/binary-jolt-verifier/src/stages/router/cycles/straddle.rs::LinkDraws::terms` -/
def linkValue (family : Family) (α : LinkCoefficients) (code address rdPre inc : F128) : F128 :=
  α.kind * code + α.address * address + α.value * (rdPre + loadIncrement family inc)

/-- The trace-side link term $T_P(j)$ at each cycle, from the link columns. -/
def linkTermTable {logT : ℕ} (family : Family) (α : LinkCoefficients)
    (tables : LinkColumn → Fin (2 ^ logT) → F128) : Fin (2 ^ logT) → F128 :=
  fun cycle => linkValue family α (tables .code cycle) (tables .address cycle)
    (tables .rdPre cycle) (tables .inc cycle)

/-- The link summand $\tilde W_P\,\tilde T_P$ with its first coordinates fixed. -/
def linkResidual {logT : ℕ} (family : Family) (α : LinkCoefficients)
    (tables : LinkColumn → Fin (2 ^ logT) → F128) {remaining : ℕ}
    (fixed : FixedPoint logT remaining) : CMvPolynomial remaining F128 :=
  restricted (tables .weight) fixed * restricted (linkTermTable family α tables) fixed

/-- **The straddle link summand** of one family, of degree two over the $t$ cycle variables. Its
sum over the cube is $\sum_j W_P(j)T_P(j)$, which the record side computes as
$z_P=\sum_g E(g)U_P(g)$ (`docs/book/src/04-families.md`).
`crates/binary-jolt-verifier/src/stages/router/cycles/straddle.rs::StraddleValues::members` -/
def linkSummand (logT : ℕ) (family : Family) (α : LinkCoefficients) : Summand F128 2 where
  Stmt := FixedPoint logT
  Oracle _ := columnOracle LinkColumn logT
  poly fixed tables := ⟨linkResidual family α tables fixed, fun index =>
    (degreeOf_mul_le index _ _).trans
      (Nat.add_le_add (Spartan.degreeOf_restrictTable_le _ _ _ fixed.property index)
        (Spartan.degreeOf_restrictTable_le _ _ _ fixed.property index))⟩
  fixStmt challenge fixed := fixed.append challenge
  fixOracle _ := OracleMap.id _
  poly_fix challenge fixed tables := by
    simp only [linkResidual, restricted, CMvPolynomial.partialEvalFirst_mul,
      Spartan.partialEvalFirst_restrictTable]
    rfl

/-- The honest openings at the final cycle point. Only the load family opens the increment
column, which can have a nonzero value at this point even in a store-only proof. -/
def linkWireAt {logT : ℕ} (family : Family) (point : FixedPoint logT 0)
    (tables : LinkColumn → Fin (2 ^ logT) → F128) : LinkWire family :=
  let value := fun column => tableValue (tables column) point.point
  ⟨⟨value .code, value .address⟩, value .weight, value .rdPre, fun _ => value .inc⟩

/-- The values family `family`'s link term reads from the wire: the shared cells, its weight, the
native $\mathrm{RdPre}$, and the native increment for a load or zero for a store.
`crates/binary-jolt-verifier/src/stages/router/cycles/straddle.rs::StraddleValues::members` -/
def LinkWire.memberOpenings {family : Family} (wire : LinkWire family) : LinkOpenings :=
  ⟨wire.cells.code, wire.cells.address, wire.weight, wire.rdPre,
    if hLoad : family = .load then wire.inc hLoad else 0⟩

/-- The verifier's final link value $\mathit{weight}\cdot(\alpha_K\,\mathit{code}+\alpha_A\,
\mathit{address}+\alpha_V(\mathit{rdPre}+[\text{load}]\,\mathit{inc}))$.
`crates/binary-jolt-verifier/src/claims/router_cycle/ports.rs::evaluate_link` -/
def linkTerminal (family : Family) (α : LinkCoefficients) (openings : LinkOpenings) : F128 :=
  openings.weight * linkValue family α openings.code openings.address openings.rdPre openings.inc

/-! ## The protection residual -/

/-- The protected-word mask $C$ over the $a$ address variables (`Tables.protectedMask`). -/
def maskTable (logK : ℕ) (protectedWords : List (ℕ × ℕ)) : Fin (2 ^ logK) → F128 :=
  fun address => Tables.protectedMask protectedWords address

/-- The joint protection residual $\tilde N+\tilde C\,\widetilde{\mathrm{WA}}_{b,r_3}$ with its
first coordinates fixed. -/
def protectionResidual {logK : ℕ} (protectedWords : List (ℕ × ℕ))
    (tables : ProtectionColumn → Fin (2 ^ logK) → F128) {remaining : ℕ}
    (fixed : FixedPoint logK remaining) : CMvPolynomial remaining F128 :=
  restricted (tables .native) fixed +
    restricted (maskTable logK protectedWords) fixed * restricted (tables .writes) fixed

/-- **The joint protection residual summand**, of degree two over the $a$ address variables. On
the cube it is $N(b,r_3)+C(k)\,\mathrm{WA}_{b,r_3}(k)$: the native residual plus the summed port
writes at protected words. The read check's coefficient of $\gamma$ is its weighted sum
$\sum_k\mathrm{eq}(q,k)(N+C(k)\mathrm{WA}_{b,r_3}(k))$, since $\sum_k\mathrm{eq}(q,k)=1$
(`docs/book/src/07-soundness.md`).
`crates/binary-jolt-verifier/src/stages/memory/read/ports.rs::RamReadPorts::protect` -/
def protectionSummand (logK : ℕ) (protectedWords : List (ℕ × ℕ)) : Summand F128 2 where
  Stmt := FixedPoint logK
  Oracle _ := columnOracle ProtectionColumn logK
  poly fixed tables := ⟨protectionResidual protectedWords tables fixed, fun index =>
    (degreeOf_add_le index _ _).trans (max_le
      ((Spartan.degreeOf_restrictTable_le _ _ _ fixed.property index).trans (by norm_num))
      ((degreeOf_mul_le index _ _).trans
        (Nat.add_le_add (Spartan.degreeOf_restrictTable_le _ _ _ fixed.property index)
          (Spartan.degreeOf_restrictTable_le _ _ _ fixed.property index))))⟩
  fixStmt challenge fixed := fixed.append challenge
  fixOracle _ := OracleMap.id _
  poly_fix challenge fixed tables := by
    simp only [protectionResidual, restricted, CMvPolynomial.partialEvalFirst_add,
      CMvPolynomial.partialEvalFirst_mul, Spartan.partialEvalFirst_restrictTable]
    rfl

/-! ## The port-aware read check -/

/-- The address part $k$ of a read table index $k + 2^a j$. -/
def addressPart (shape : ReadShape) (index : Fin (2 ^ (shape.addressBits + shape.cycleBits))) :
    Fin (2 ^ shape.addressBits) :=
  Tables.slice index.val 0 shape.addressBits

/-- The cycle part $j$ of a read table index $k + 2^a j$. -/
def cyclePart (shape : ReadShape) (index : Fin (2 ^ (shape.addressBits + shape.cycleBits))) :
    Fin (2 ^ shape.cycleBits) :=
  Tables.slice index.val shape.addressBits shape.cycleBits

/-- The native weight $\mathrm{eq}(r_3,j)$ as a table over the read check's cube. -/
def readCycleTable (shape : ReadShape) (challenges : ReadChallenges shape) :
    Fin (2 ^ (shape.addressBits + shape.cycleBits)) → F128 :=
  fun index => Protocol.eq challenges.readCycle (bits (cyclePart shape index))

/-- The protection weight $\gamma\,\mathrm{eq}(q,k)\,\mathrm{eq}(r_3,j)$ as a table over the read
check's cube. It is multilinear in $(k, j)$. -/
def protectWeightTable (shape : ReadShape) (challenges : ReadChallenges shape) :
    Fin (2 ^ (shape.addressBits + shape.cycleBits)) → F128 :=
  fun index => challenges.protectCoefficient *
    Protocol.eq challenges.protectAddress (bits (addressPart shape index)) *
    Protocol.eq challenges.readCycle (bits (cyclePart shape index))

/-- The protected-word mask $C(k)$ as a table over the read check's cube. -/
def readMaskTable (shape : ReadShape) (protectedWords : List (ℕ × ℕ)) :
    Fin (2 ^ (shape.addressBits + shape.cycleBits)) → F128 :=
  fun index => Tables.protectedMask protectedWords (addressPart shape index)

/-- The summed port read tables $\sum_P \mathrm{RA}_P$. -/
def portReadsTable (shape : ReadShape)
    (tables : ReadColumn shape.ports shape.writers →
      Fin (2 ^ (shape.addressBits + shape.cycleBits)) → F128) :
    Fin (2 ^ (shape.addressBits + shape.cycleBits)) → F128 :=
  fun index => ∑ port, tables (.portRa port) index

/-- The summed port write tables $\sum_P \mathrm{WA}_P$. -/
def portWritesTable (shape : ReadShape)
    (tables : ReadColumn shape.ports shape.writers →
      Fin (2 ^ (shape.addressBits + shape.cycleBits)) → F128) :
    Fin (2 ^ (shape.addressBits + shape.cycleBits)) → F128 :=
  fun index => ∑ writer, tables (.portWa writer) index

/-- The port-aware read summand with its first coordinates fixed. -/
def readResidual (shape : ReadShape) (protectedWords : List (ℕ × ℕ))
    (challenges : ReadChallenges shape)
    (tables : ReadColumn shape.ports shape.writers →
      Fin (2 ^ (shape.addressBits + shape.cycleBits)) → F128) {remaining : ℕ}
    (fixed : FixedPoint (shape.addressBits + shape.cycleBits) remaining) :
    CMvPolynomial remaining F128 :=
  restricted (readCycleTable shape challenges) fixed * restricted (tables .ramRa) fixed *
      restricted (tables .value) fixed +
    restricted (portReadsTable shape tables) fixed * restricted (tables .value) fixed +
    restricted (protectWeightTable shape challenges) fixed *
      restricted (readMaskTable shape protectedWords) fixed *
      restricted (portWritesTable shape tables) fixed

/-- **The port-aware read summand**, of degree three over the $a+t$ address and cycle variables,
address variables first. Its sum over the cube is the right side of the read check
$\mathrm{RamRead}(b,r_3)+z_{\rm port}=\sum_{k,j}(\mathrm{eq}(r_3,j)\mathrm{RamRa}[k,j]+
\sum_P\mathrm{RA}_P[k,j])Z(k,b,j)+\gamma\sum_{k,j}\mathrm{eq}(r_3,j)\mathrm{eq}(q,k)C(k)
\sum_P\mathrm{WA}_P[k,j]$ (`docs/book/src/04-families.md`).
`crates/binary-jolt-verifier/src/claims/ram/read_checking.rs::RamReadCheckingSymbolic::output_expression` -/
def readSummand (shape : ReadShape) (protectedWords : List (ℕ × ℕ))
    (challenges : ReadChallenges shape) : Summand F128 3 where
  Stmt := FixedPoint (shape.addressBits + shape.cycleBits)
  Oracle _ := columnOracle (ReadColumn shape.ports shape.writers)
    (shape.addressBits + shape.cycleBits)
  poly fixed tables := ⟨readResidual shape protectedWords challenges tables fixed, fun index => by
    have hTable := fun table : Fin (2 ^ (shape.addressBits + shape.cycleBits)) → F128 =>
      Spartan.degreeOf_restrictTable_le table _ _ fixed.property index
    have hTriple := fun first second third :
        Fin (2 ^ (shape.addressBits + shape.cycleBits)) → F128 =>
      (degreeOf_mul_le index _ _).trans (Nat.add_le_add
        ((degreeOf_mul_le index _ _).trans (Nat.add_le_add (hTable first) (hTable second)))
        (hTable third))
    have hPair := fun first second : Fin (2 ^ (shape.addressBits + shape.cycleBits)) → F128 =>
      (degreeOf_mul_le index _ _).trans (Nat.add_le_add (hTable first) (hTable second))
    refine (degreeOf_add_le index _ _).trans (max_le ((degreeOf_add_le index _ _).trans
      (max_le ((hTriple _ _ _).trans (by norm_num)) ((hPair _ _).trans (by norm_num))))
      ((hTriple _ _ _).trans (by norm_num)))⟩
  fixStmt challenge fixed := fixed.append challenge
  fixOracle _ := OracleMap.id _
  poly_fix challenge fixed tables := by
    simp only [readResidual, restricted, CMvPolynomial.partialEvalFirst_add,
      CMvPolynomial.partialEvalFirst_mul, Spartan.partialEvalFirst_restrictTable]
    rfl

/-- The address coordinates $a_{\rm ram}$ of a read check point. -/
def readAddressPoint (shape : ReadShape) (point : Fin (shape.addressBits + shape.cycleBits) → F128) :
    Fin shape.addressBits → F128 :=
  fun coordinate => point (Fin.castAdd shape.cycleBits coordinate)

/-- The cycle coordinates $r_4$ of a read check point. -/
def readCyclePoint (shape : ReadShape) (point : Fin (shape.addressBits + shape.cycleBits) → F128) :
    Fin shape.cycleBits → F128 :=
  fun coordinate => point (Fin.natAdd shape.addressBits coordinate)

/-- The honest read openings at a fully fixed point: each column's multilinear extension there. -/
def readOpeningsAt (shape : ReadShape)
    (point : FixedPoint (shape.addressBits + shape.cycleBits) 0)
    (tables : ReadColumn shape.ports shape.writers →
      Fin (2 ^ (shape.addressBits + shape.cycleBits)) → F128) :
    ReadOpenings shape.ports shape.writers :=
  let value := fun column => tableValue (tables column) point.point
  ⟨value .ramRa, value .value, fun port => value (.portRa port),
    fun writer => value (.portWa writer)⟩

/-- The verifier's final read value at the point $(a_{\rm ram}, r_4)$:
$\mathrm{eq}(r_3,r_4)\mathrm{RamRa}\,Z+(\sum_P\mathrm{RA}_P)Z+\gamma\,\mathrm{eq}(q,a_{\rm ram})
\mathrm{eq}(r_3,r_4)\tilde C(a_{\rm ram})\sum_P\mathrm{WA}_P$.
`crates/binary-jolt-verifier/src/claims/ram/read_checking.rs::RamReadCheckingSymbolic::output_expression` -/
def readTerminal (shape : ReadShape) (protectedWords : List (ℕ × ℕ))
    (challenges : ReadChallenges shape) (point : Fin (shape.addressBits + shape.cycleBits) → F128)
    (openings : ReadOpenings shape.ports shape.writers) : F128 :=
  let addressPoint := readAddressPoint shape point
  let eqCycle := Protocol.eq challenges.readCycle (readCyclePoint shape point)
  eqCycle * openings.ramRa * openings.value + (∑ port, openings.portRa port) * openings.value +
    challenges.protectCoefficient * Protocol.eq challenges.protectAddress addressPoint * eqCycle *
      tableValue (maskTable shape.addressBits protectedWords) addressPoint *
      ∑ writer, openings.portWa writer

/-! ## The port-aware value check -/

/-- The history weight $h(j)=\gamma_V\,\mathrm{lt}(j,r_4)+\gamma_F$ at each cycle. -/
def historyWeightTable {logT : ℕ} (challenges : ValueChallenges logT) : Fin (2 ^ logT) → F128 :=
  fun cycle => challenges.valueCoefficient * Protocol.lt (bits cycle) challenges.readCycle +
    challenges.finalCoefficient

/-- The protection correction weight $\gamma_V w\,\mathrm{eq}(r_4, j)$ at each cycle. -/
def protectionCorrectionTable {logT : ℕ} (challenges : ValueChallenges logT) :
    Fin (2 ^ logT) → F128 :=
  fun cycle => challenges.valueCoefficient * challenges.protectionWeight *
    Protocol.eq challenges.readCycle (bits cycle)

/-- The summed port write tables $\sum_P \mathrm{WA}_P(a_{\rm ram}, b, j)$. -/
def valueWritesTable {logT writers : ℕ} (tables : ValueColumn writers → Fin (2 ^ logT) → F128) :
    Fin (2 ^ logT) → F128 :=
  fun cycle => ∑ writer, tables (.portWa writer) cycle

/-- The port-aware value summand with its first coordinates fixed. -/
def valueResidual {logT writers : ℕ} (challenges : ValueChallenges logT)
    (tables : ValueColumn writers → Fin (2 ^ logT) → F128) {remaining : ℕ}
    (fixed : FixedPoint logT remaining) : CMvPolynomial remaining F128 :=
  restricted (historyWeightTable challenges) fixed * restricted (tables .ramRa) fixed *
      restricted (tables .store) fixed * restricted (tables .inc) fixed +
    restricted (historyWeightTable challenges) fixed * restricted (valueWritesTable tables) fixed +
    restricted (protectionCorrectionTable challenges) fixed * restricted (tables .store) fixed *
      restricted (tables .inc) fixed

/-- **The port-aware value summand**, of degree four over the $t$ cycle variables. Its sum over
the cube is the right side of the value check
$\gamma_V Z+\gamma_F\mathrm{RamFinal}+(\gamma_V+\gamma_F)\tilde M_0=\sum_j h(j)(\mathrm{RamRa}\,
\mathrm{Store}\,\mathrm{Inc}+\sum_P\mathrm{WA}_P)(j)+\gamma_V w\sum_j\mathrm{eq}(r_4,j)
(\mathrm{Store}\,\mathrm{Inc})(j)$.
`crates/binary-jolt-verifier/src/claims/val_evaluation.rs::RamValEvaluationSymbolic::output_expression` -/
def valueSummand (logT writers : ℕ) (challenges : ValueChallenges logT) : Summand F128 4 where
  Stmt := FixedPoint logT
  Oracle _ := columnOracle (ValueColumn writers) logT
  poly fixed tables := ⟨valueResidual challenges tables fixed, fun index => by
    have hTable := fun table : Fin (2 ^ logT) → F128 =>
      Spartan.degreeOf_restrictTable_le table _ _ fixed.property index
    have hPair := fun first second : Fin (2 ^ logT) → F128 =>
      (degreeOf_mul_le index _ _).trans (Nat.add_le_add (hTable first) (hTable second))
    have hTriple := fun first second third : Fin (2 ^ logT) → F128 =>
      (degreeOf_mul_le index _ _).trans (Nat.add_le_add (hPair first second) (hTable third))
    have hQuadruple := fun first second third fourth : Fin (2 ^ logT) → F128 =>
      (degreeOf_mul_le index _ _).trans
        (Nat.add_le_add (hTriple first second third) (hTable fourth))
    refine (degreeOf_add_le index _ _).trans (max_le ((degreeOf_add_le index _ _).trans
      (max_le ((hQuadruple _ _ _ _).trans (by norm_num)) ((hPair _ _).trans (by norm_num))))
      ((hTriple _ _ _).trans (by norm_num)))⟩
  fixStmt challenge fixed := fixed.append challenge
  fixOracle _ := OracleMap.id _
  poly_fix challenge fixed tables := by
    simp only [valueResidual, restricted, CMvPolynomial.partialEvalFirst_add,
      CMvPolynomial.partialEvalFirst_mul, Spartan.partialEvalFirst_restrictTable]
    rfl

/-- The honest value openings at a fully fixed point: each column's multilinear extension there. -/
def valueOpeningsAt {logT writers : ℕ} (point : FixedPoint logT 0)
    (tables : ValueColumn writers → Fin (2 ^ logT) → F128) : ValueOpenings writers :=
  let value := fun column => tableValue (tables column) point.point
  ⟨value .ramRa, value .store, value .inc, fun writer => value (.portWa writer)⟩

/-- The verifier's final value at the point $r_5$:
$h(r_5)(\mathrm{RamRa}\,\mathrm{Store}\,\mathrm{Inc}+\sum_P\mathrm{WA}_P)+\gamma_V w\,
\mathrm{eq}(r_4,r_5)\mathrm{Store}\,\mathrm{Inc}$ with $h(r_5)=\gamma_V\mathrm{lt}(r_5,r_4)+\gamma_F$.
`crates/binary-jolt-verifier/src/claims/val_evaluation.rs::RamValEvaluationSymbolic::output_expression` -/
def valueTerminal {logT writers : ℕ} (challenges : ValueChallenges logT) (point : Fin logT → F128)
    (openings : ValueOpenings writers) : F128 :=
  let history := challenges.valueCoefficient * Protocol.lt point challenges.readCycle +
    challenges.finalCoefficient
  history * openings.ramRa * openings.store * openings.inc +
    history * (∑ writer, openings.portWa writer) +
    challenges.valueCoefficient * challenges.protectionWeight *
      Protocol.eq challenges.readCycle point * openings.store * openings.inc

end BinaryJoltQed.Piop.Straddle
