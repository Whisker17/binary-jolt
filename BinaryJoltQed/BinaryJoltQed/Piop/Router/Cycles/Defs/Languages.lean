import BinaryJoltQed.Piop.Router.Cycles.Defs.Summand

/-!
# The input and output languages of the router cycle Sum-check

The input language holds when each of the five fold claims is the sum of its member over the
cycles. The output language holds when the 18 reported values are the openings of their tables at
the slot point $x$ and the cycle point $r_3$. Both are claims about the attached witness table.

The router cycle Sum-check also carries claims that it does not check: the deferred residuals of
`docs/arklib-model/obligations.md` (the protected-write residual $P(p, J)$ and the mirror
residuals $Q_c$), whose cycle coordinates $J$ it binds to $r_3$, and claims that depend only on
$x$ and the witness table (such as the entry-PC and output-agreement claims), which it passes on
unchanged.

## Main definitions

* `inputLanguage`, `outputLanguage`: the true input and output claims.
* `recordOutputLanguage`: the output claims read from the updated interface record.
* `ResidualsVanish`, `ResidualsVanishAt`: a family of deferred residuals is zero at every cycle,
  or its multilinear extension in the cycle coordinates is zero at a cycle point.
* `carriedInputLanguage`, `carriedOutputLanguage`: the languages with the carried claims added.
* `foldPoint`, `contextTable`: where the catalogue opens the folds, and the witness table indexed
  by an evaluation context's cycles.
* `idealRow`: the ideal opening of every column of the witness table at a cycle point.

## Main statements

None. The statements are in `Statements.lean`.
-/

noncomputable section

namespace BinaryJoltQed.Piop.Router.Cycles

open BinaryJoltQed.Protocol BinaryJoltQed.Verifier BinaryJoltQed.Verifier.Transcript

variable (admitted : Admitted)

/-- The true input claims: each fold claim is the sum of its member over the $T$ cycles
(`memberCubeSum`), which is the router fold $\mathrm{Fold}_r(x)$ of the attached witness table
(`InputLanguageIffCatalogueFolds`). -/
def inputLanguage : Set (Input admitted × (bitsOracle admitted).Data) :=
  {claim | ∀ k, claim.1.folds k = memberCubeSum admitted claim.1 claim.2 k}

/-- The true output claims: the 18 reported values are the openings at $x$ and $r_3$ of their
tables over the attached witness table (`openingsAt`). -/
def outputLanguage : Set (Output admitted × (bitsOracle admitted).Data) :=
  {claim | claim.1.values = openingsAt admitted claim.1.slotPoint claim.1.cyclePoint claim.2}

variable {admitted}

/-- The output language on the updated record. The openings use the slot point that later
batches read from the same record. -/
def recordOutputLanguage {Record : Type} (view : EarlierRecord admitted Record) :
    Set ((Record × Addition admitted) × (bitsOracle admitted).Data) :=
  {claim | (outputOfRecord view claim.1, claim.2) ∈ outputLanguage admitted}

/-- A family of deferred residuals vanishes at every cycle. Residual `i` at the slot point `x` is
a table on the cycles, `residual i x witness`. Its earlier coordinates, such as the digits of $p$,
are already bound to field elements read from $x$. -/
def ResidualsVanish {ι : Type}
    (residual : ι → (Fin 17 → F128) → BitTable admitted → Fin (2 ^ admitted.logT) → F128)
    (slotPoint : Fin 17 → F128) (witness : BitTable admitted) : Prop :=
  ∀ i j, residual i slotPoint witness j = 0

/-- The multilinear extension in the cycle coordinates of every residual of a family vanishes at
the cycle point `cyclePoint`. -/
def ResidualsVanishAt {ι : Type}
    (residual : ι → (Fin 17 → F128) → BitTable admitted → Fin (2 ^ admitted.logT) → F128)
    (slotPoint : Fin 17 → F128) (cyclePoint : Fin admitted.logT → F128)
    (witness : BitTable admitted) : Prop :=
  ∀ i, EvalContext.mleAt cyclePoint (residual i slotPoint witness) = 0

/-- The input language with the carried claims: the fold claims are true, the claim `carried`
about $x$ and the witness table holds, and every deferred residual vanishes at every cycle. -/
def carriedInputLanguage {ι : Type}
    (residual : ι → (Fin 17 → F128) → BitTable admitted → Fin (2 ^ admitted.logT) → F128)
    (carried : (Fin 17 → F128) → BitTable admitted → Prop) :
    Set (Input admitted × (bitsOracle admitted).Data) :=
  {claim | claim ∈ inputLanguage admitted ∧ carried claim.1.slotPoint claim.2 ∧
    ResidualsVanish residual claim.1.slotPoint claim.2}

/-- The output language with the carried claims: the opening values are true, the claim
`carried` about $x$ and the witness table holds, and the multilinear extension of every deferred
residual vanishes at $r_3$. -/
def carriedOutputLanguage {ι : Type}
    (residual : ι → (Fin 17 → F128) → BitTable admitted → Fin (2 ^ admitted.logT) → F128)
    (carried : (Fin 17 → F128) → BitTable admitted → Prop) :
    Set (Output admitted × (bitsOracle admitted).Data) :=
  {claim | claim ∈ outputLanguage admitted ∧ carried claim.1.slotPoint claim.2 ∧
    ResidualsVanishAt residual claim.1.slotPoint claim.1.cyclePoint claim.2}

/-! ### Reading the catalogue -/

/-- The point at which the router slot Sum-check opens the fold of router `router`: the slot
point read at the router's source slots, then at its selector slots (`Exec.pointOf` for
`routerShort`).
`crates/binary-jolt-verifier/src/public/routes.rs::restriction_for` -/
def foldPoint (context : EvalContext F128) (router : Router) :
    Fin (router.toLane.sourceBits + router.toLane.selectBits) → F128 :=
  Fin.append (context.sourcePoint router.toLane) (context.selectPoint router.toLane)

/-- The witness table with its cycles indexed as in the evaluation context `context`, whose trace
length is that of `admitted`. -/
def contextTable {context : EvalContext F128} (hLength : context.logT = admitted.logT)
    (witness : BitTable admitted) : Fin (2 ^ context.logT) → Fin 256 → F128 :=
  fun cycle => fieldTable witness (Fin.cast (congrArg (2 ^ ·) hLength) cycle)

/-- The ideal opening of the witness table at the cycle point $r_6$: for each of the
`Layout.width` columns, the Bits oracle's answer at that column, read as a Boolean column point,
and at $r_6$. -/
def idealRow (witness : BitTable admitted) (r₆ : Fin admitted.logT → F128) :
    Fin Layout.width → F128 :=
  fun column => (bitsInterface admitted).answer witness
    (fun i => if column.val.testBit i.val then 1 else 0, r₆)

end BinaryJoltQed.Piop.Router.Cycles
