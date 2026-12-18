import BinaryJoltQed.Constraints.Run.Defs.Routes
import BinaryJoltQed.Piop.Router.Slots.Defs.ProtocolSpec
import BinaryJoltQed.Piop.SpartanOuter.Summand
import BinaryJoltQed.Verifier.Stages.Router.Slots

/-!
# The summand of the router slots batch

Batch 1 (Spartan's outer Sum-check) ends with three claimed values $v_A, v_B, v_C$ of the lane
factors $\tilde A, \tilde B, \tilde C$ at the outer point $(\rho_1, r_1)$. The routed witness
behind those factors is the sum, over the five routers $r$, of a public route tensor times a
source table and a selector table of the witness. The paper's identity for batch 2a
(`sections/04_piop.tex`, "router slots", `figures/piop_stages`) is

$$c_A v_A + c_B v_B + v_C + \theta^4 \mathrm{eq}(\rho_1, 1)
  = \sum_{u \in \{0,1\}^{17}} \sum_r W_r(u) \, \mathrm{Fold}_r(u),$$

where $W_r$ is the public route weight of router $r$ and $\mathrm{Fold}_r$ is its router fold
with cycle weight $\mathrm{eq}(r_1, \cdot)$. This file names the pieces of that identity and builds
the Sum-check summand $\beta \sum_r W_r \mathrm{Fold}_r$ in the 17 slot coordinates $u$, least
significant first, in the order in which Sum-check fixes them.

## Main definitions

* `TraceDomain`, `OuterPoint`: the public trace exponent and the coordinates of the outer point.
* `Input`, `SlotClaims`, `Output`: the input and output statements of the batch.
* `sumRouters`: the sum over the five routers in Rust's order.
* `slotClaim`: the left side $c_A v_A + c_B v_B + v_C + \theta^4 \mathrm{eq}(\rho_1, 1)$.
* `sourceBits`, `sourceSlot`, `selectSlot`: the slot geometry of a configuration.
* `NativeRouting`: what the configuration and the occupancy fix for the batch: the factor values
  of batch 1, the route weights $W_r$ and the router fold tables.
* `NativeRouting.base`: the routing of RV64I without StraddleLoad records.
* `NativeRouting.foldValue`: the router fold $\mathrm{Fold}_r$ at a slot point.
* `SlotStatement`, `slotResidual`, `slotSummand`: the summand as an ArkLib Sum-check summand of
  degree two.
* `initialStatement`, `SlotStatement.point`: the statement before the first round and the slot
  point after the last.
-/

noncomputable section

namespace BinaryJoltQed.Piop.Router.Slots

open CPoly Interactive Interaction OracleComp Sumcheck
open BinaryJoltQed.Protocol (Router)
open BinaryJoltQed.Verifier BinaryJoltQed.Verifier.Transcript

variable {bundle : OracleBundle}

attribute [local instance] SpartanOuter.fieldComparison SpartanOuter.lawfulFieldComparison

/-! ## Input and output statements -/

/-- The slot rounds need only the trace exponent to index the cycle coordinates.
The configured placement and public program enter through the routing tables. -/
structure TraceDomain where
  /-- A trace has $2^t$ cycles, where $t$ is the public exponent. -/
  logT : ℕ

/-- The executable verifier uses the trace exponent of its admitted header. -/
scoped instance : Coe Admitted TraceDomain where
  coe admitted := ⟨admitted.logT⟩

/-- The six row challenges followed by the cycle challenges. For the executable verifier
this is `SpartanOuter.FixedCoordinates admitted 0`. -/
abbrev OuterPoint (domain : TraceDomain) :=
  {challenges : List F128 // challenges.length + 0 = 6 + domain.logT}

/-- The input statement of the router slots batch: the outer point $(\rho_1, r_1)$ of batch 1
and the three values $v_A, v_B, v_C$ that batch 1 claims for the lane factors there.
`crates/binary-jolt-verifier/src/stages/router/slots/verify.rs::from_upstream` -/
structure Input (domain : TraceDomain) where
  /-- The row point $\rho_1 \in \mathbb{F}_{2^{128}}^6$, the first six coordinates of the outer
  point. -/
  rowPoint : Fin 6 → F128
  /-- The cycle point $r_1 \in \mathbb{F}_{2^{128}}^t$, the last $t$ coordinates of the outer
  point. -/
  cyclePoint : Fin domain.logT → F128
  /-- $v_A$, the claimed value of $\tilde A$ at $(\rho_1, r_1)$. -/
  valueA : F128
  /-- $v_B$, the claimed value of $\tilde B$ at $(\rho_1, r_1)$. -/
  valueB : F128
  /-- $v_C$, the claimed value of $\tilde C$ at $(\rho_1, r_1)$. -/
  valueC : F128

/-- The three claimed values in the record of the executable stage. -/
def Input.values {domain : TraceDomain} (input : Input domain) :
    Verifier.Stages.SpartanOuter.Values :=
  ⟨input.valueA, input.valueB, input.valueC⟩

/-- The outer point $(\rho_1, r_1)$ as the final statement of batch 1's summand. -/
def Input.outerPoint {domain : TraceDomain} (input : Input domain) :
    OuterPoint domain :=
  ⟨List.ofFn input.rowPoint ++ List.ofFn input.cyclePoint, by simp; omega⟩

/-- What the router slots batch adds for later batches: its draws, its slot point and the five
fold values. The record keeps the draws because the route weights at $x$ read them.
`crates/binary-jolt-verifier/src/stages/router/slots/verify.rs::Output` -/
structure SlotClaims where
  /-- The lane coefficients $(c_A, c_B)$. -/
  laneCoefficients : Fin 2 → F128
  /-- The batching coefficient $\beta$. -/
  batchingCoefficient : F128
  /-- The slot point $x \in \mathbb{F}_{2^{128}}^{17}$, the round challenges in draw order. -/
  slotPoint : Fin slotCount → F128
  /-- The claimed router folds $\mathrm{Fold}_r(x)$, one per router. -/
  folds : Router → F128

/-- The output statement of the router slots batch: the input, passed through unchanged, and what
the batch adds. The output claims about the witness read the cycle point $r_1$ of the input. -/
structure Output (domain : TraceDomain) where
  /-- The input statement, unchanged. -/
  input : Input domain
  /-- The draws, the slot point and the five fold values. -/
  claims : SlotClaims

/-! ## The pieces of the identity -/

/-- The sum of a value over the five routers, in Rust's order Variant, Shift, Memory, Compare,
Branch (`crates/binary-jolt-verifier/src/stages/router/slots/lane.rs::derive_output_term`). -/
def sumRouters {M : Type} [Add M] (value : Router → M) : M :=
  value .variant + value .shift + value .memory + value .compare + value .branch

/-- A vertex of the Boolean cube as a point with coordinates $0$ and $1$ in
$\mathbb{F}_{2^{128}}$. -/
def cubePoint {n : ℕ} (vertex : Fin n → Fin 2) : Fin n → F128 :=
  fun i => ((vertex i : ℕ) : F128)

/-- The left side of the paper's identity for batch 2a,
$c_A v_A + c_B v_B + v_C + \theta^4 \mathrm{eq}(\rho_1, 1)$: the claimed values of batch 1
combined with the lane coefficients, plus the correction of the control column. It is the
executable input claim.
`crates/binary-jolt-verifier/src/stages/router/slots/lane.rs::derive_input_term` -/
def slotClaim {domain : TraceDomain} (input : Input domain) (laneCoefficients : Fin 2 → F128) :
    F128 :=
  Verifier.Stages.Router.Slots.inputClaim (laneCoefficients 0) (laneCoefficients 1)
    (Array.ofFn input.rowPoint) input.values

/-- The cycle weight $\mathrm{eq}(r_1, j)$ of cycle $j$. -/
def cycleWeight {logT : ℕ} (cyclePoint : Fin logT → F128) (cycle : Fin (2 ^ logT)) : F128 :=
  Protocol.eq cyclePoint (Protocol.bits cycle)

/-! ## Slot geometry of a configuration -/

/-- The source width of the machine table. Under Zicclsm the Memory router reserves two
word-index bits even when the proof has no StraddleLoad records.
`crates/binary-jolt-verifier/src/public/routes.rs::RouterSlots::word_bits` -/
def sourceBits (zicclsm : Bool) (router : Router) : ℕ :=
  Constraints.Run.sourceBits zicclsm router.toLane

/-- The slot of each source bit of router `router` when the Zicclsm flag is `zicclsm`: the RV64I
slots (`Tables.LaneRouter.sourceSlot`), and slot 10 for the second word-index bit of the Memory
router under Zicclsm. Memory uses slot 9 in every configuration. RV64I leaves slot 10 idle.
Zicclsm reserves slot 10 whether or not the Memory router reads `Inc`.
`crates/binary-jolt-verifier/src/public/routes.rs::RouterSlots::new`,
`crates/binary-jolt-verifier/src/public/routes.rs::source_slots_for` -/
def sourceSlot (zicclsm : Bool) (router : Router) (bit : Fin (sourceBits zicclsm router)) :
    Fin slotCount :=
  if h : bit.val < router.toLane.sourceBits then router.toLane.sourceSlot ⟨bit.val, h⟩ else 10

/-- The slot of each selector bit of router `router`: the same in every configuration, since
every selector factor has the same width in every configuration (`Configuration::selector_bits`
is six in all of them).
`crates/binary-jolt-verifier/src/public/routes.rs::selector_slots_for`,
`crates/binary-jolt-verifier/src/public/routes/source_list.rs::factor_bits` -/
def selectSlot (router : Router) : Fin router.toLane.selectBits → Fin slotCount :=
  router.toLane.selectSlot

/-! ## The routing of a configuration -/

/-- What the configuration and the occupancy of a proof fix for the router slots batch. The slot
geometry follows from the configuration (`sourceBits`, `sourceSlot`, `selectSlot`). The route
tensors and the source tables also depend on whether the proof has StraddleLoad records
(`crates/binary-jolt-verifier/src/public/routes.rs::RouteTensors::lane`, its `straddle_load`
argument, which the verifier reads from `checked.families().has_straddle_load()`), and so do the
factor values of batch 1, which are computed from the routed witness.
`crates/binary-jolt-verifier/src/bitz/bridge/slots/stream.rs::verify_stream` -/
structure NativeRouting (domain : TraceDomain) (bundle : OracleBundle) where
  /-- The configuration of the proof. -/
  configuration : Bytecode.Configuration
  /-- The true values of the lane factors $\tilde A, \tilde B, \tilde C$ of the routed witness at
  a point, the output claims of batch 1. -/
  factorTriple : OuterPoint domain → bundle.Data → F128 × F128 × F128
  /-- The route weight $W_r(u)$ at a slot point, for the row point $\rho_1$ and the lane
  coefficients $(c_A, c_B)$, from the route tensors of this configuration and occupancy. -/
  routeWeight : (Fin 6 → F128) → (Fin 2 → F128) → (Fin slotCount → F128) → Router → F128
  /-- The router fold table
  $\mathrm{Fold}_r[s, h] = \sum_j \mathrm{eq}(r_1, j) \mathrm{Source}_r[s, j]
  \mathrm{Select}_r[h, j]$ of the witness table, on this configuration's source and selector
  indices. -/
  foldTable : bundle.Data → (Fin domain.logT → F128) → (router : Router) →
    Fin (2 ^ sourceBits configuration.zicclsm router) →
      Fin (2 ^ router.toLane.selectBits) → F128

/-- The routing of RV64I without StraddleLoad records, the base configuration.
* The factor values are those of Spartan's outer Sum-check (`SpartanOuter.factorTripleAt`).
* The route weight is the executable evaluator `Verifier.Stages.Router.Slots.routeWeight`, which
  `Verifier.Stages.Router.Weights.routeWeights_eq` identifies with `EvalContext.routeWeight`:
  $W_r(u) = \mathrm{Idle}_r(u) \sum_{c,s,h} \mathrm{Route}_r[c,s,h] \, w(c) \,
  \mathrm{eq}(u_{\mathrm{src}}, s) \, \mathrm{eq}(u_{\mathrm{sel}}, h)$, where $w(c)$ is the lane
  weight of witness column $c$ at $\rho_1$.
* The fold table is `Protocol.Tables.routerFold` with cycle weight $\mathrm{eq}(r_1, \cdot)$.
`crates/binary-jolt-verifier/src/stages/router/slots/lane.rs::route_weight` -/
def NativeRouting.base (admitted : Admitted) : NativeRouting admitted (bitsOracle admitted) where
  configuration := .rv64i
  factorTriple := SpartanOuter.factorTripleAt admitted
  routeWeight rowPoint laneCoefficients slotPoint router :=
    Verifier.Stages.Router.Slots.routeWeight admitted
      (Verifier.Stages.Router.Weights.tables (Array.ofFn slotPoint) (Array.ofFn rowPoint)
        (laneCoefficients 0) (laneCoefficients 1) Verifier.Stages.Router.Slots.thetaPow)
      (Array.ofFn slotPoint) router
  foldTable bits cyclePoint router source :=
    Protocol.Tables.routerFold admitted.widths (fieldTable bits) admitted.pub
      (cycleWeight cyclePoint) router.toLane (Fin.cast (by cases router <;> rfl) source)

/-- The number of source bits of router `router` under `routing`. -/
abbrev NativeRouting.sourceBits {domain : TraceDomain} (routing : NativeRouting domain bundle)
    (router : Router) : ℕ :=
  Slots.sourceBits routing.configuration.zicclsm router

/-- The router fold $\mathrm{Fold}_r(u)$ of router `router` at the slot point `slotPoint`: the
multilinear extension of the fold table at the source slots of $u$ followed by its selector slots.
The router's idle slots do not enter it. In the base configuration this is the opening of
`VirtualPolynomial.routerFold r` at `Verifier.Stages.Router.Slots.foldPoint`.
`crates/binary-jolt-verifier/src/public/routes.rs::restriction_for` -/
def NativeRouting.foldValue {domain : TraceDomain} (routing : NativeRouting domain bundle)
    (data : bundle.Data) (cyclePoint : Fin domain.logT → F128)
    (slotPoint : Fin slotCount → F128) (router : Router) : F128 :=
  MvPolynomial.eval
    (Fin.append (fun i => slotPoint (Slots.sourceSlot routing.configuration.zicclsm router i))
      (fun i => slotPoint (selectSlot router i)))
    (MvPolynomial.MLE (Protocol.BooleanTable.ofTwo (routing.sourceBits router)
      router.toLane.selectBits (routing.foldTable data cyclePoint router)).eval)

/-- The honest prover's last message: the five router folds of the witness at the slot point. -/
def NativeRouting.foldsAt {domain : TraceDomain} (routing : NativeRouting domain bundle)
    (data : bundle.Data) (cyclePoint : Fin domain.logT → F128)
    (slotPoint : Fin slotCount → F128) : Router → F128 :=
  routing.foldValue data cyclePoint slotPoint

/-! ## The summand -/

/-- The statement of the summand with `remaining` slot coordinates still free: the input, the
lane coefficients, the batching coefficient, and the round challenges fixed so far, in draw
order. Fixed and free coordinates together number 17. -/
structure SlotStatement (domain : TraceDomain) (remaining : ℕ) where
  /-- The input statement of the batch. -/
  input : Input domain
  /-- The lane coefficients $(c_A, c_B)$. -/
  laneCoefficients : Fin 2 → F128
  /-- The batching coefficient $\beta$. -/
  batchingCoefficient : F128
  /-- The round challenges fixed so far, in draw order. -/
  fixed : List F128
  /-- Fixed and free coordinates together number 17. -/
  length_fixed : fixed.length + remaining = slotCount

/-- Fixing the next free coordinate to `challenge` appends it to the fixed coordinates. -/
def SlotStatement.fix {domain : TraceDomain} {remaining : ℕ} (challenge : F128)
    (statement : SlotStatement domain (remaining + 1)) : SlotStatement domain remaining :=
  ⟨statement.input, statement.laneCoefficients, statement.batchingCoefficient,
    statement.fixed ++ [challenge],
    Spartan.length_append_singleton_add _ _ statement.length_fixed⟩

/-- The slot point $x$ of a statement with every coordinate fixed. -/
def SlotStatement.point {domain : TraceDomain} (statement : SlotStatement domain 0) :
    Fin slotCount → F128 :=
  fun i => statement.fixed[i.val]'(by have h := statement.length_fixed; have := i.isLt; omega)

/-- The scaled route weight $\beta W_r(u)$ of router `router` on the vertices $u$ of the
17-dimensional cube, as a table. -/
def weightCube {domain : TraceDomain} (routing : NativeRouting domain bundle) {remaining : ℕ}
    (statement : SlotStatement domain remaining) (router : Router) : Fin (2 ^ slotCount) → F128 :=
  fun index => statement.batchingCoefficient *
    routing.routeWeight statement.input.rowPoint statement.laneCoefficients
      (cubePoint (finFunctionFinEquiv.symm index)) router

/-- The router fold $\mathrm{Fold}_r(u)$ of router `router` on the vertices $u$ of the
17-dimensional cube, as a table: the fold table at the source and selector bits of $u$. -/
def foldCube {domain : TraceDomain} (routing : NativeRouting domain bundle) (data : bundle.Data)
    (cyclePoint : Fin domain.logT → F128) (router : Router) : Fin (2 ^ slotCount) → F128 :=
  fun index =>
    let vertex := finFunctionFinEquiv.symm index
    routing.foldTable data cyclePoint router
      (finFunctionFinEquiv fun i =>
        vertex (Slots.sourceSlot routing.configuration.zicclsm router i))
      (finFunctionFinEquiv fun i => vertex (selectSlot router i))

/-- The summand with the first coordinates fixed to the challenges of `statement`.
Each term multiplies the multilinear extensions of `weightCube` and `foldCube`, so its
degree in each free coordinate is at most two. The weight already includes $\beta$,
giving $\beta \sum_r W_r(u) \mathrm{Fold}_r(u)$ on the cube. -/
def slotResidual {domain : TraceDomain} (routing : NativeRouting domain bundle) (data : bundle.Data)
    {remaining : ℕ} (statement : SlotStatement domain remaining) : CMvPolynomial remaining F128 :=
  sumRouters fun router =>
    Spartan.restrictTable (weightCube routing statement router) statement.fixed remaining
        statement.length_fixed *
      Spartan.restrictTable (foldCube routing data statement.input.cyclePoint router)
        statement.fixed remaining statement.length_fixed

/-- Each free coordinate has degree at most two: each term is a product of two multilinear
polynomials. -/
theorem slotResidual_degreeOf_le {domain : TraceDomain} (routing : NativeRouting domain bundle)
    (data : bundle.Data) {remaining : ℕ} (statement : SlotStatement domain remaining)
    (index : Fin remaining) : (slotResidual routing data statement).degreeOf index ≤ 2 := by
  have hTerm : ∀ router : Router,
      (Spartan.restrictTable (weightCube routing statement router) statement.fixed remaining
          statement.length_fixed *
        Spartan.restrictTable (foldCube routing data statement.input.cyclePoint router)
          statement.fixed remaining statement.length_fixed).degreeOf index ≤ 2 :=
    fun router => (degreeOf_mul_le index _ _).trans
      (Nat.add_le_add (Spartan.degreeOf_restrictTable_le _ _ _ _ index)
        (Spartan.degreeOf_restrictTable_le _ _ _ _ index))
  have hAdd : ∀ first second : CMvPolynomial remaining F128, first.degreeOf index ≤ 2 →
      second.degreeOf index ≤ 2 → (first + second).degreeOf index ≤ 2 :=
    fun first second hFirst hSecond => (degreeOf_add_le index first second).trans
      (max_le hFirst hSecond)
  exact hAdd _ _ (hAdd _ _ (hAdd _ _ (hAdd _ _ (hTerm _) (hTerm _)) (hTerm _)) (hTerm _))
    (hTerm _)

/-- Substituting the next challenge into the first free coordinate appends it to the fixed
coordinates. -/
private theorem partialEvalFirst_slotResidual {domain : TraceDomain}
    (routing : NativeRouting domain bundle) (data : bundle.Data) {remaining : ℕ}
    (statement : SlotStatement domain (remaining + 1)) (challenge : F128) :
    CMvPolynomial.partialEvalFirst challenge (slotResidual routing data statement) =
      slotResidual routing data (statement.fix challenge) := by
  simp only [slotResidual, sumRouters, CMvPolynomial.partialEvalFirst_add,
    CMvPolynomial.partialEvalFirst_mul, Spartan.partialEvalFirst_restrictTable]
  rfl

/-- `slotResidual` as an ArkLib Sum-check summand of degree two. Its statement with $k$
coordinates left is a `SlotStatement`, and fixing a coordinate appends the challenge. Its oracle
is the full witness bundle at every round, unchanged.

In the paper's batch 2a (`sections/04_piop.tex`, "router slots"), Sum-check runs on
$\sum_{u \in \{0,1\}^{17}} \sum_r W_r(u) \mathrm{Fold}_r(u)$. The Rust verifier also draws a
batching coefficient $\beta$, which the paper omits because the batch has one member, and runs
Sum-check on $\beta$ times that sum; this summand carries $\beta$ in its weights.
`crates/binary-jolt-verifier/src/stages/router/slots/lane.rs::RouterShortLane` -/
def slotSummand {domain : TraceDomain} (routing : NativeRouting domain bundle) : Summand F128 2 where
  Stmt := SlotStatement domain
  Oracle _ := bundle
  poly statement data := ⟨slotResidual routing data statement,
    slotResidual_degreeOf_le routing data statement⟩
  fixStmt challenge statement := statement.fix challenge
  fixOracle _ := OracleMap.id _
  poly_fix challenge statement data :=
    (partialEvalFirst_slotResidual routing data statement challenge).symm

/-- The statement of `slotSummand` before the first round: the input, the lane coefficients and
the batching coefficient, with no coordinate fixed. -/
def initialStatement {domain : TraceDomain} (input : Input domain)
    (laneCoefficients : Fin 2 → F128) (batchingCoefficient : F128) :
    SlotStatement domain slotCount :=
  ⟨input, laneCoefficients, batchingCoefficient, [], Nat.zero_add _⟩

end BinaryJoltQed.Piop.Router.Slots
