import BinaryJoltQed.Piop.Router.Cycles.Defs.Interface
import BinaryJoltQed.Piop.Router.Cycles.Defs.ProtocolSpec

/-!
# The five summands of the router cycle Sum-check

The router slot Sum-check leaves, for each router $r$, a claim about the fold
$$\mathrm{Fold}_r(x) = \sum_{j < T} \mathrm{eq}(r_1, j)\,
  \widetilde{\mathrm{Source}}_r(x_{\rm src}, j)\,\widetilde{\mathrm{Select}}_r(x_{\rm sel}, j)$$
at the slot point $x$ (`Protocol.Tables.routerFold`). For fixed $x$ each factor is a table on the
$T = 2^t$ cycles, and the router cycle Sum-check runs over the $t$ cycle coordinates of the
product. The selector of a router is a product of factors that read disjoint coordinates of $x$
(`Protocol.Tables.select`), so its extension at $x_{\rm sel}$ is the product of the factors'
extensions. Each member is therefore a product of at most five multilinear cycle tables:

| member  | factors                                              | degree |
|---------|------------------------------------------------------|--------|
| Variant | eq, Source, Variant                                  | 3      |
| Shift   | eq, Source (= Rs2), $\mathrm{Pos}_0$, $\mathrm{Pos}_1$, ShiftKind | 5 |
| Memory  | eq, Source, $\mathrm{Pos}_0$, AccessKind             | 4      |
| Compare | eq, Source, $\mathrm{Pos}_0$, $\mathrm{Pos}_1$, KeyKind | 5   |
| Branch  | eq, Source, Branch, SB                               | 4      |

A product of tables is interpolated factor by factor: the summand multiplies the multilinear
extensions of the factors, which agrees with the product of the tables on the cube.

## Main definitions

* `FixedCycleCoordinates`: the Sum-check challenges drawn so far.
* `cycleFactor`: a table on addresses and cycles, extended in the address at a point.
* `memberCatalogueRouter`, `memberRouter`: the router of each member, in batch order.
* `memberFactors`: the five factors of each member as cycle tables.
* `CycleMember`, `CycleMember.toSummand`, `CycleMember.comap`: a member of a router cycle batch,
  its ArkLib Sum-check summand of degree five, and the member read through a projection.
* `cycleProduct`, `cycleProductMember`, `cycleProductSummand`: the product of five cycle tables as
  a member and as a summand.
* `memberSummand`, `initialClaims`: the five members and their input claims.
* `memberCubeSum`: the sum of a member over the cycles, the true value of its fold claim.
* `variantWordWeight` and its siblings: the weights of the source words at $x$.
* `memberOutput`: a member's terminal value from the opening values, without $\mathrm{eq}(r_1,r_3)$.
* `openingsAt`: the 18 true opening values at $x$ and a cycle point.

## Main statements

None. The statements are in `Statements.lean`.

## References

* `docs/book/src/protocol/piop.md`, section "Routers".
* `docs/executable-layer/verifier.md`.
-/

noncomputable section

namespace BinaryJoltQed.Piop.Router.Cycles

open CPoly Interactive Interaction Sumcheck
open BinaryJoltQed.Protocol BinaryJoltQed.Verifier BinaryJoltQed.Verifier.Transcript
open BinaryJoltQed.Verifier.Stages.Router.Cycles (Values)

/-- The Sum-check challenges drawn so far, in draw order, when `remaining` cycle coordinates are
still free. Fixed and free coordinates together number $t$. -/
abbrev FixedCycleCoordinates (admitted : Admitted) (remaining : ℕ) :=
  {challenges : List F128 // challenges.length + remaining = admitted.logT}

/-- No cycle coordinate is fixed: all $t$ are free. -/
def FixedCycleCoordinates.initial (admitted : Admitted) :
    FixedCycleCoordinates admitted admitted.logT :=
  ⟨[], Nat.zero_add _⟩

/-- With every cycle coordinate fixed, the challenges as a point of
$\mathbb{F}_{2^{128}}^t$, first challenge first. -/
def FixedCycleCoordinates.toPoint {admitted : Admitted} (fixed : FixedCycleCoordinates admitted 0) :
    Fin admitted.logT → F128 :=
  fun j => fixed.val[j.val]'(by have hLength := fixed.property; have hIndex := j.isLt; omega)

/-! ### The factor tables -/

section Factors

variable (admitted : Admitted)

/-- A table on `width`-bit addresses and cycles, extended in the address at the point `address`:
the cycle table $j \mapsto \widetilde{\mathrm{table}}(\mathrm{address}, j)$. -/
def cycleFactor {width : ℕ} (table : Fin (2 ^ width) → Fin (2 ^ admitted.logT) → F128)
    (address : Fin width → F128) : Fin (2 ^ admitted.logT) → F128 :=
  fun j => EvalContext.mleAt address fun a => table a j

/-- The equality table $j \mapsto \mathrm{eq}(r_1, j)$ on the cycles, the cycle weight of every
router fold. -/
def equalityTable (outerCyclePoint : Fin admitted.logT → F128) :
    Fin (2 ^ admitted.logT) → F128 :=
  fun j => Protocol.eq outerCyclePoint (Protocol.bits j)

/-- The source factor $j \mapsto \widetilde{\mathrm{Source}}_r(x_{\rm src}, j)$ of router `r`,
with $x_{\rm src}$ the slots of $x$ that its source reads (`Tables.LaneRouter.sourceSlot`).
`crates/binary-jolt-verifier/src/stages/router/cycles/router_cycle.rs::CycleGeometry::term` -/
def sourceFactor (slotPoint : Fin 17 → F128) (witness : BitTable admitted)
    (router : Tables.LaneRouter) : Fin (2 ^ admitted.logT) → F128 :=
  cycleFactor admitted (Tables.source admitted.widths (fieldTable witness) admitted.pub router)
    fun i => slotPoint (router.sourceSlot i)

/-- The position factor $j \mapsto \widetilde{\mathrm{Pos}}_d(x_{6+3d:9+3d}, j)$. -/
def positionFactor (slotPoint : Fin 17 → F128) (witness : BitTable admitted) (digit : Fin 2) :
    Fin (2 ^ admitted.logT) → F128 :=
  cycleFactor admitted (Tables.posTable (fieldTable witness) digit)
    (EvalContext.slice slotPoint (6 + 3 * digit.val) 3)

/-- The factors of the selector $\widetilde{\mathrm{Select}}_r(x_{\rm sel}, j)$ of router `r`
(`Tables.select`), each extended at its coordinates of $x$ (`Tables.LaneRouter.selectSlot`), padded
with the constant table $1$ to three factors:
* Variant: $\widetilde{\mathrm{Variant}}(x_{10:16}, j)$;
* Shift: $\widetilde{\mathrm{Pos}}_0(x_{6:9}, j)$, $\widetilde{\mathrm{Pos}}_1(x_{9:12}, j)$,
  $\widetilde{\mathrm{ShiftKind}}(x_{12:15}, j)$;
* Memory: $\widetilde{\mathrm{Pos}}_0(x_{6:9}, j)$, $\widetilde{\mathrm{AccessKind}}(x_{11:15}, j)$;
* Compare: $\widetilde{\mathrm{Pos}}_0(x_{6:9}, j)$, $\widetilde{\mathrm{Pos}}_1(x_{9:12}, j)$,
  $\widetilde{\mathrm{KeyKind}}(x_{14:17}, j)$;
* Branch: $\mathrm{Branch}[j]$, $\mathrm{SB}[j]$.

`crates/binary-jolt-verifier/src/stages/router/cycles/router_cycle.rs::CycleGeometry::factor_point` -/
def selectorFactors (slotPoint : Fin 17 → F128) (witness : BitTable admitted) :
    Tables.LaneRouter → Fin 3 → Fin (2 ^ admitted.logT) → F128
  | .variant => ![cycleFactor admitted
      (Tables.variant admitted.widths (fieldTable witness) admitted.pub)
      (EvalContext.slice slotPoint 10 6), fun _ => 1, fun _ => 1]
  | .shift => ![positionFactor admitted slotPoint witness 0,
      positionFactor admitted slotPoint witness 1,
      cycleFactor admitted (Tables.shiftKind admitted.widths (fieldTable witness) admitted.pub)
        (EvalContext.slice slotPoint 12 3)]
  | .memory => ![positionFactor admitted slotPoint witness 0,
      cycleFactor admitted (Tables.accessKind admitted.widths (fieldTable witness) admitted.pub)
        (EvalContext.slice slotPoint 11 4), fun _ => 1]
  | .compare => ![positionFactor admitted slotPoint witness 0,
      positionFactor admitted slotPoint witness 1,
      cycleFactor admitted (Tables.keyKind admitted.widths (fieldTable witness) admitted.pub)
        (EvalContext.slice slotPoint 14 3)]
  | .branch => ![Tables.branch admitted.widths (fieldTable witness) admitted.pub,
      Tables.sbTable (fieldTable witness), fun _ => 1]

/-- The catalogue router of each member, in batch order Variant, Shift, Memory, Compare, Branch.
This is the only place that fixes the member order.
`crates/binary-jolt-verifier/src/stages/router/cycles/mod.rs::RouterCyclesBatchSumchecks` -/
def memberCatalogueRouter : Fin 5 → Router :=
  ![.variant, .shift, .memory, .compare, .branch]

/-- The router of each member as a `Tables.LaneRouter`, read off `memberCatalogueRouter`. -/
def memberRouter (k : Fin 5) : Tables.LaneRouter :=
  (memberCatalogueRouter k).toLane

/-- The five factors of member `k` as cycle tables: the equality table $\mathrm{eq}(r_1, \cdot)$,
the source factor and the three selector factors of its router. At each cycle multiply the five
factors. The sum of these products over all cycles is the router's fold at $x$
(`Tables.routerFold` with $E = \mathrm{eq}(r_1, \cdot)$). -/
def memberFactors (input : Input admitted) (witness : BitTable admitted) (k : Fin 5) :
    Fin 5 → Fin (2 ^ admitted.logT) → F128 :=
  ![equalityTable admitted input.outerCyclePoint,
    sourceFactor admitted input.slotPoint witness (memberRouter k),
    selectorFactors admitted input.slotPoint witness (memberRouter k) 0,
    selectorFactors admitted input.slotPoint witness (memberRouter k) 1,
    selectorFactors admitted input.slotPoint witness (memberRouter k) 2]

/-- The sum of member `k` over the $T$ cycles, $\sum_j \prod_i \mathrm{factor}_i[j]$: the true
value of its fold claim. -/
def memberCubeSum (input : Input admitted) (witness : BitTable admitted) (k : Fin 5) : F128 :=
  ∑ j, ∏ i, memberFactors admitted input witness k i j

end Factors

/-! ### The summand -/

/-- The equality test on field elements derived from decidable equality, as in
`SpartanOuter.constraintSummand`: ArkLib's Sum-check laws use this test, while CompPoly also
gives `ConcreteBF128Ghash` its own. -/
@[reducible] local instance fieldComparison : BEq F128 := instBEqOfDecidableEq

/-- The equality test `fieldComparison` returns true exactly on equal field elements. -/
local instance lawfulFieldComparison : LawfulBEq F128 where
  rfl := by intro value; exact decide_eq_true rfl
  eq_of_beq := by intro left right hEqual; exact of_decide_eq_true hEqual

/-- The multilinear extension of a cycle table with its first coordinates fixed to the
challenges in `fixed`, as a polynomial in the `remaining` free cycle coordinates. -/
def restrictedCycleTable {admitted : Admitted} {remaining : ℕ}
    (fixed : FixedCycleCoordinates admitted remaining) (table : Fin (2 ^ admitted.logT) → F128) :
    CMvPolynomial remaining F128 :=
  Spartan.restrictTable table fixed.val remaining fixed.property

/-- The product of the multilinear extensions of five cycle tables, with the first coordinates
fixed to the challenges in `fixed`. On the cube it is the product of the tables. -/
def cycleProduct {admitted : Admitted} {remaining : ℕ}
    (fixed : FixedCycleCoordinates admitted remaining)
    (factors : Fin 5 → Fin (2 ^ admitted.logT) → F128) : CMvPolynomial remaining F128 :=
  restrictedCycleTable fixed (factors 0) * restrictedCycleTable fixed (factors 1) *
    restrictedCycleTable fixed (factors 2) * restrictedCycleTable fixed (factors 3) *
    restrictedCycleTable fixed (factors 4)

/-- Each free coordinate has degree at most five in `cycleProduct`, one per factor. -/
theorem cycleProduct_degreeOf_le {admitted : Admitted} {remaining : ℕ}
    (fixed : FixedCycleCoordinates admitted remaining)
    (factors : Fin 5 → Fin (2 ^ admitted.logT) → F128) (index : Fin remaining) :
    (cycleProduct fixed factors).degreeOf index ≤ 5 := by
  have hFactor : ∀ table, (restrictedCycleTable fixed table).degreeOf index ≤ 1 := fun table =>
    Spartan.degreeOf_restrictTable_le table fixed.val remaining fixed.property index
  dsimp only [cycleProduct]
  refine (degreeOf_mul_le index _ _).trans (Nat.add_le_add ?_ (hFactor _))
  refine (degreeOf_mul_le index _ _).trans (Nat.add_le_add (b := 3) ?_ (hFactor _))
  refine (degreeOf_mul_le index _ _).trans (Nat.add_le_add (b := 2) ?_ (hFactor _))
  exact (degreeOf_mul_le index _ _).trans (Nat.add_le_add (hFactor _) (hFactor _))

/-- Substituting the next challenge into the first free coordinate appends it to the fixed
coordinates. -/
theorem partialEvalFirst_cycleProduct {admitted : Admitted} {remaining : ℕ}
    (fixed : FixedCycleCoordinates admitted (remaining + 1))
    (factors : Fin 5 → Fin (2 ^ admitted.logT) → F128) (challenge : F128) :
    CMvPolynomial.partialEvalFirst challenge (cycleProduct fixed factors) =
      cycleProduct (remaining := remaining)
        ⟨fixed.val ++ [challenge], Spartan.length_append_singleton_add _ _ fixed.property⟩
        factors := by
  simp only [cycleProduct, restrictedCycleTable, CMvPolynomial.partialEvalFirst_mul,
    Spartan.partialEvalFirst_restrictTable]

/-- A member of a router cycle batch: a polynomial in the free cycle coordinates, read from the
witness table once the first cycle coordinates are fixed to the challenges drawn so far. Each free
coordinate has degree at most five, and substituting the next challenge into the first free
coordinate fixes it. The five routers are products of five multilinear cycle tables
(`cycleProductMember`). A configured batch adds members of other shapes, such as the binary link
members, and router members with extra terms. The member reads the data of the oracle bundle `B`:
the witness table for the RV64I batch, and the configured oracles for a configured batch. -/
structure CycleMember (admitted : Admitted) (B : OracleBundle) where
  /-- The member with the coordinates in `fixed` fixed, over the oracle data. -/
  poly {remaining : ℕ} : FixedCycleCoordinates admitted remaining → B.Data →
    CMvPolynomial remaining F128
  /-- Each free coordinate has degree at most five. -/
  degreeOf_le {remaining : ℕ} (fixed : FixedCycleCoordinates admitted remaining)
    (witness : B.Data) (index : Fin remaining) :
    (poly fixed witness).degreeOf index ≤ 5
  /-- Substituting the next challenge into the first free coordinate appends it to the fixed
  coordinates. -/
  partialEvalFirst_poly {remaining : ℕ} (fixed : FixedCycleCoordinates admitted (remaining + 1))
    (witness : B.Data) (challenge : F128) :
    CMvPolynomial.partialEvalFirst challenge (poly fixed witness) =
      poly (remaining := remaining)
        ⟨fixed.val ++ [challenge], Spartan.length_append_singleton_add _ _ fixed.property⟩ witness

/-- The member `member` read through the projection `project` from the data of another oracle
bundle. -/
def CycleMember.comap {admitted : Admitted} {B B' : OracleBundle} (member : CycleMember admitted B)
    (project : B'.Data → B.Data) : CycleMember admitted B' where
  poly fixed data := member.poly fixed (project data)
  degreeOf_le fixed data := member.degreeOf_le fixed (project data)
  partialEvalFirst_poly fixed data := member.partialEvalFirst_poly fixed (project data)

/-- A cycle member as an ArkLib Sum-check summand of degree five over the $t$ cycle coordinates.
Its statement with $k$ coordinates left is the list of challenges fixed so far, and fixing a
coordinate appends the challenge. Its oracle is the bundle `B` at every round, unchanged. -/
def CycleMember.toSummand {admitted : Admitted} {B : OracleBundle} (member : CycleMember admitted B) :
    Summand F128 5 where
  Stmt := FixedCycleCoordinates admitted
  Oracle _ := B
  poly fixed witness := ⟨member.poly fixed witness, member.degreeOf_le fixed witness⟩
  fixStmt challenge fixed := ⟨fixed.val ++ [challenge],
    Spartan.length_append_singleton_add _ _ fixed.property⟩
  fixOracle _ := OracleMap.id _
  poly_fix challenge fixed witness := (member.partialEvalFirst_poly fixed witness challenge).symm

/-- The product of the five cycle tables `factors witness` as a cycle member. -/
def cycleProductMember (admitted : Admitted)
    (factors : BitTable admitted → Fin 5 → Fin (2 ^ admitted.logT) → F128) :
    CycleMember admitted (bitsOracle admitted) where
  poly fixed witness := cycleProduct fixed (factors witness)
  degreeOf_le fixed witness := cycleProduct_degreeOf_le fixed (factors witness)
  partialEvalFirst_poly fixed witness := partialEvalFirst_cycleProduct fixed (factors witness)

/-- The product of the five cycle tables `factors witness` as an ArkLib Sum-check summand of
degree five over the $t$ cycle coordinates (`CycleMember.toSummand`). -/
def cycleProductSummand (admitted : Admitted)
    (factors : BitTable admitted → Fin 5 → Fin (2 ^ admitted.logT) → F128) : Summand F128 5 :=
  (cycleProductMember admitted factors).toSummand

/-- Member `k` of the router cycle Sum-check at the input `input`: the product of its five
factors (`memberFactors`) over the $t$ cycle coordinates.
`crates/binary-jolt-verifier/src/stages/router/cycles/router_cycle.rs::RouterCycleVariant` and
its four siblings. -/
def memberSummand (admitted : Admitted) (input : Input admitted) (k : Fin 5) : Summand F128 5 :=
  cycleProductSummand admitted fun witness => memberFactors admitted input witness k

/-- The input claims of the five members: member `k` claims that it sums to the fold
`input.folds k` over the cycles, with no coordinate fixed. -/
def initialClaims (admitted : Admitted) (input : Input admitted) :
    (k : Fin 5) → F128 × (memberSummand admitted input k).Stmt admitted.logT :=
  fun k => (input.folds k, FixedCycleCoordinates.initial admitted)

/-- The cycle point $r_3$ at the end of the rounds: the challenges that member 0 fixed. Every
member fixes the same challenges. -/
def cyclePointOf {admitted : Admitted} {input : Input admitted}
    (fixed : (k : Fin 5) → (memberSummand admitted input k).Stmt 0) : Fin admitted.logT → F128 :=
  FixedCycleCoordinates.toPoint (fixed 0)

/-! ### Weights and terminal values -/

/-- The weight $\mathrm{eq}(x_{6:10}, n)$ of Variant source word $n < 8$. It agrees with
`EvalContext.wordWeight .variant n`.
`crates/binary-jolt-verifier/src/stages/router/cycles/router_cycle.rs::CycleGeometry::term` -/
def variantWordWeight (slotPoint : Fin 17 → F128) (n : Fin 8) : F128 :=
  EvalContext.eqAt (EvalContext.slice slotPoint 6 4) n.val

/-- The weight $\mathrm{eq}(x_{0:10}, 768)$ of the Variant source's constant term
$[s = 768]$. -/
def variantOneWeight (slotPoint : Fin 17 → F128) : F128 :=
  EvalContext.eqAt (EvalContext.slice slotPoint 0 10) 768

/-- The weight $\mathrm{eq}(x_9, n)$ of Memory source word $n$, RamRead for $n = 0$ and RdPre for
$n = 1$. It agrees with the catalogue's `EvalContext.wordWeight .memory n`. -/
def memoryWordWeight (slotPoint : Fin 17 → F128) (n : Fin 2) : F128 :=
  EvalContext.eqAt (EvalContext.slice slotPoint 9 1) n.val

/-- The weight $\mathrm{eq}(x_{12:14}, n)$ of Compare source word $n$, Rs1, Rs2 and Imm for
$n = 0, 1, 2$. It agrees with the catalogue's `EvalContext.wordWeight .compare n`. -/
def compareWordWeight (slotPoint : Fin 17 → F128) (n : Fin 3) : F128 :=
  EvalContext.eqAt (EvalContext.slice slotPoint 12 2) n.val

/-- The weight $\mathrm{eq}(x_{0:6}, 0)\,\mathrm{eq}(x_{12:14}, 3)$ of the Compare source's
constant term $[s_{6:8} = 3][s_{0:6} = 0]$. -/
def compareOneWeight (slotPoint : Fin 17 → F128) : F128 :=
  EvalContext.eqAt (EvalContext.slice slotPoint 0 6) 0 *
    EvalContext.eqAt (EvalContext.slice slotPoint 12 2) 3

/-- The weight $\mathrm{eq}(x_6, n)$ of Branch source word $n$, FT for $n = 0$ and PCImm for
$n = 1$. It agrees with the catalogue's `EvalContext.wordWeight .branch n`. -/
def branchWordWeight (slotPoint : Fin 17 → F128) (n : Fin 2) : F128 :=
  EvalContext.eqAt (EvalContext.slice slotPoint 6 1) n.val

/-- The eight Variant source word values, in the order Rs1, Rs2, RdPre, Imm, FT, PCImm, PC,
NextPC of `Tables.variantWord`. -/
def variantWordValues (values : Values) : Fin 8 → F128 :=
  ![values.rs1, values.rs2, values.rdPre, values.imm, values.fallThroughPC, values.pcPlusImm,
    values.pc, values.nextPC]

/-- The terminal value of member `k` from the opening values, without the factor
$\mathrm{eq}(r_1, r_3)$ that every member shares: the source factor at $x$ times the selector
factors.
* Variant: $(\sum_{n<8} w^V_n D_n + \mathrm{VariantBits} + o^V)\,\mathrm{Variant}$;
* Shift: $\mathrm{Rs2}\,\mathrm{Pos}_0\,\mathrm{Pos}_1\,\mathrm{ShiftKind}$;
* Memory: $(w^M_0 \mathrm{RamRead} + w^M_1 \mathrm{RdPre})\,\mathrm{Pos}_0\,\mathrm{AccessKind}$;
* Compare: $(\sum_{n<3} w^C_n U_n + o^C)\,\mathrm{Pos}_0\,\mathrm{Pos}_1\,\mathrm{KeyKind}$;
* Branch: $(w^B_0 \mathrm{FT} + w^B_1 \mathrm{PCImm})\,\mathrm{Branch}\,\mathrm{SB}$.

`crates/binary-jolt-verifier/src/stages/router/cycles/router_cycle.rs::CycleGeometry::term` -/
def memberOutput (slotPoint : Fin 17 → F128) (values : Values) : Fin 5 → F128 :=
  ![(∑ n : Fin 8, variantWordWeight slotPoint n * variantWordValues values n +
        values.variantBits + variantOneWeight slotPoint) * values.variant,
    values.rs2 * values.pos0 * values.pos1 * values.shiftKind,
    (memoryWordWeight slotPoint 0 * values.ramRead + memoryWordWeight slotPoint 1 * values.rdPre) *
      values.pos0 * values.accessKind,
    (compareWordWeight slotPoint 0 * values.rs1 + compareWordWeight slotPoint 1 * values.rs2 +
        compareWordWeight slotPoint 2 * values.imm + compareOneWeight slotPoint) *
      values.pos0 * values.pos1 * values.keyKind,
    (branchWordWeight slotPoint 0 * values.fallThroughPC +
        branchWordWeight slotPoint 1 * values.pcPlusImm) * values.branch * values.shouldBranch]

/-- The true value at the cycle point $r_3$ of a table on addresses and cycles, extended at the
address point `address`: $\widetilde{\mathrm{table}}(\mathrm{address}, r_3)$. -/
def tableAt (admitted : Admitted) {width : ℕ}
    (table : Fin (2 ^ width) → Fin (2 ^ admitted.logT) → F128) (address : Fin width → F128)
    (cyclePoint : Fin admitted.logT → F128) : F128 :=
  EvalContext.mleAt cyclePoint (cycleFactor admitted table address)

/-- The 18 true opening values at the slot point $x$ and the cycle point $r_3$, computed from the
witness table, in wire order. Each value is the multilinear extension of its catalogue table at
the coordinates of $x$ that its member reads, then $r_3$ (`Exec.routerCyclePoint`). These are the
honest prover's last message.
`crates/binary-jolt-verifier/src/stages/router/cycles/mod.rs::RouterCyclesBatchSumchecks::opening_values` -/
def openingsAt (admitted : Admitted) (slotPoint : Fin 17 → F128)
    (cyclePoint : Fin admitted.logT → F128) (witness : BitTable admitted) : Values :=
  let table := fieldTable witness
  let word := fun (column : Fin 64 → Fin (2 ^ admitted.logT) → F128) =>
    tableAt admitted (fun a => column a) (EvalContext.slice slotPoint 0 6) cyclePoint
  { rs1 := word (Tables.rs1 admitted.widths table admitted.pub)
    rs2 := word (Tables.rs2 admitted.widths table admitted.pub)
    rdPre := word (Tables.rdPre admitted.widths table admitted.pub)
    imm := word (Tables.imm admitted.widths table admitted.pub)
    fallThroughPC := word (Tables.ft admitted.widths table admitted.pub)
    pcPlusImm := word (Tables.pcImm admitted.widths table admitted.pub)
    pc := word (Tables.pc admitted.widths table admitted.pub)
    nextPC := word (Tables.nextPC admitted.widths table admitted.pub)
    variantBits := tableAt admitted (Tables.variantBits admitted.widths table)
      (EvalContext.slice slotPoint 0 10) cyclePoint
    variant := tableAt admitted (Tables.variant admitted.widths table admitted.pub)
      (EvalContext.slice slotPoint 10 6) cyclePoint
    shiftKind := tableAt admitted (Tables.shiftKind admitted.widths table admitted.pub)
      (EvalContext.slice slotPoint 12 3) cyclePoint
    pos0 := tableAt admitted (Tables.posTable table 0) (EvalContext.slice slotPoint 6 3) cyclePoint
    pos1 := tableAt admitted (Tables.posTable table 1) (EvalContext.slice slotPoint 9 3) cyclePoint
    ramRead := word (Tables.ramRead admitted.widths table admitted.pub)
    accessKind := tableAt admitted (Tables.accessKind admitted.widths table admitted.pub)
      (EvalContext.slice slotPoint 11 4) cyclePoint
    keyKind := tableAt admitted (Tables.keyKind admitted.widths table admitted.pub)
      (EvalContext.slice slotPoint 14 3) cyclePoint
    branch := EvalContext.mleAt cyclePoint (Tables.branch admitted.widths table admitted.pub)
    shouldBranch := EvalContext.mleAt cyclePoint (Tables.sbTable table) }

end BinaryJoltQed.Piop.Router.Cycles
