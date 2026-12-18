import BinaryJoltQed.Piop.Reduce.Ports.Defs.Endpoints

/-!
# The port members of the straddle families

Each occupied straddle family contributes ten Sum-check claims, at most, to the hosted batch
that runs the port members: the five record members `LinkWeights`, `LinkCount`, `LinkTable`,
`OneHot`, `GroupFlags`, then the port members `PortTable`, `PortAccess`, `PortWrite` (store
only), `PortBounds`, `PortOneHot`. This file builds each as a `Hosted.HostedMember` whose summand
is a product formula in the record columns, together with its target, the claimed sum. The
targets come from the straddle link values of the router, the RAM read and write claims of the
port, and this phase's parameters. `portMembers` lists the members of the occupied families in
Rust order. Each member runs in the window given by its shape.

The values that earlier stages produce are typed inputs (`PortInput`); this file does not
define them.

## Main definitions

* `PortMember`, `columnMember`: a hosted member from a product formula in public polynomials and
  committed columns.
* `linkWeightsMember`, `linkCountMember`, `linkTableMember`, `oneHotMember`,
  `groupFlagsMember`, `portTableMember`, `portAccessMember`, `portWriteMember`,
  `portBoundsMember`, `portOneHotMember`: the members.
* `familyMemberClaims`, `portMemberClaims`, `portShapes`, `portMembers`, `portTargets`: the members
  with their targets.

## Main results

See `BinaryJoltQed.Piop.Reduce.Ports.Statements`.
-/

noncomputable section

namespace BinaryJoltQed.Piop.Reduce.Ports

open Interactive Verifier.Transcript
open BinaryJoltQed.Piop.Hosted (HostedMember HostedMembers MemberShape)

variable {O : OracleBundle}

/-! ### Members from product formulas -/

/-- The polynomial of a formula whose variables are committed columns (`Sum.inl`) and window
variables (`Sum.inr`), with each column replaced by its polynomial. -/
def formulaPolynomial {windowLength : ℕ} {Read : Type}
    (column : Read → MvPolynomial (Fin windowLength) F128)
    (formula : MvPolynomial (Read ⊕ Fin windowLength) F128) :
    MvPolynomial (Fin windowLength) F128 :=
  MvPolynomial.aeval (Sum.elim column MvPolynomial.X) formula

/-- A polynomial if its degree in every variable is within `degrees`, and `0` otherwise. Every
port summand is within its degrees (`PortMemberDegreesRespected`), so the zero branch is never
taken; the case split only lets the member carry its degree bound before that is proved. -/
def withinDegrees {windowLength : ℕ} (degrees : Fin windowLength → ℕ)
    (polynomial : MvPolynomial (Fin windowLength) F128) : MvPolynomial (Fin windowLength) F128 :=
  open Classical in
  if ∀ round, polynomial.degreeOf round ≤ degrees round then polynomial else 0

/-- A product formula before the host assigns it a position. The raw polynomial records
the substitution whose formal degrees must fit the schedule. The terminal formula reads
the same columns from the family's shared endpoint.
`crates/binary-jolt-verifier/src/stages/reduce/ports/builder.rs::MemberPlan` -/
structure PortMember (O : OracleBundle) (geometry : PortGeometry) (family : StraddleFamily) where
  /-- The number of record coordinates, plus the lane coordinate when the member uses it. -/
  windowLength : ℕ
  /-- The degree bound in each round of this window. -/
  degrees : Fin windowLength → ℕ
  /-- The host requires positive round degrees. -/
  positive : ∀ round, 0 < degrees round
  /-- The summand before the degree check. -/
  raw : O.Data → MvPolynomial (Fin windowLength) F128
  /-- The verifier evaluates the formula on the expanded reads and public point. -/
  terminal : (PortRead geometry family → F128) → (Fin windowLength → F128) → F128

/-- The polynomial the host sums. `PortMemberDegreesRespected` states that the guard always
returns the raw polynomial. -/
def PortMember.summand {geometry : PortGeometry} {family : StraddleFamily}
    (member : PortMember O geometry family) (data : O.Data) :=
  withinDegrees member.degrees (member.raw data)

/-- Substitute each committed column into the summand. The terminal uses the column's
functional name to find its linear value and public constant in the shared endpoint.
`crates/binary-jolt-verifier/src/stages/reduce/ports/batch/carrier.rs::FamilyEnd::at` -/
def columnMember {geometry : PortGeometry} {family : StraddleFamily}
    (windowLength : ℕ) (degrees : Fin windowLength → ℕ)
    (hPositive : ∀ round, 0 < degrees round) (Read : Type)
    (functional : Read → PortRead geometry family)
    (column : Read → O.Data → MvPolynomial (Fin windowLength) F128)
    (formula : MvPolynomial (Read ⊕ Fin windowLength) F128) : PortMember O geometry family where
  windowLength := windowLength
  degrees := degrees
  positive := hPositive
  raw data := formulaPolynomial (fun read => column read data) formula
  terminal values point := MvPolynomial.eval (Sum.elim (values ∘ functional) point) formula

/-- A committed read as a variable of a formula. -/
def readVariable {windowLength : ℕ} {Read : Type} (read : Read) :
    MvPolynomial (Read ⊕ Fin windowLength) F128 :=
  MvPolynomial.X (Sum.inl read)

/-- A public polynomial in the window variables as a factor of a formula. -/
def publicFactor {windowLength : ℕ} {Read : Type}
    (polynomial : MvPolynomial (Fin windowLength) F128) :
    MvPolynomial (Read ⊕ Fin windowLength) F128 :=
  MvPolynomial.rename Sum.inr polynomial

/-- The column polynomial of a record table, over a window of the $m$ record variables. -/
def recordColumn {m : ℕ} (table : Vertex m → F128) : MvPolynomial (Fin m) F128 :=
  tableExtension table

/-- The column polynomial of a table over the lane and the records, over a window of
$1 + m$ variables, the lane variable first. -/
def laneColumn {m : ℕ} (table : Fin 2 → Vertex m → F128) : MvPolynomial (Fin (m + 1)) F128 :=
  tableExtension fun vertex => table (vertex 0) (Fin.tail vertex)

/-- An equality polynomial in the record variables of a lane window. -/
def recordEquality {m : ℕ} (point : Fin m → F128) : MvPolynomial (Fin (m + 1)) F128 :=
  MvPolynomial.rename Fin.succ (equalityPolynomial point)

/-! ### The ten members -/

section Members

variable (geometry : PortGeometry) (family : StraddleFamily)
  (reads : PointerReads geometry family) (view : O.Data → PortTables geometry)

/-- The number $C$ of cycle digits of a family. -/
abbrev PortGeometry.cycleChunks (geometry : PortGeometry) (family : StraddleFamily) : ℕ :=
  (geometry.shape family).cycleChunks

/-- **`LinkWeights_P`**: $\sum_{\ell, g} [\ell < 1] \, \mathrm{eq}(u_P, g) \sum_h F_h(g)
\Phi_{r_3}(g)$ over the lane and record window, target $W_P(r_3)$. Its degree is $1$ in the
lane and $2 + C$ in each record variable.
`crates/binary-jolt-verifier/src/stages/reduce/ports/straddle/members.rs::PortFamily::plan_straddle` -/
def linkWeightsMember (input : PortInput geometry) : PortMember O geometry family :=
  columnMember (geometry.recordBits family + 1)
    (fun round => if round = 0 then 1 else 2 + geometry.cycleChunks family)
    (by intro round; split <;> omega)
    (Fin family.flagCount ⊕ Fin (geometry.cycleChunks family))
    (Sum.elim PortRead.flag PortRead.cycleLink)
    (fun read data => match read with
      | Sum.inl flag => laneColumn fun _ slot => (view data family slot).flagValue flag
      | Sum.inr chunk => laneColumn fun _ slot =>
          (reads.cycleRead input.shared.link chunk).apply (view data family slot).cycleAux)
    (∑ flag, publicFactor (1 - MvPolynomial.X 0) *
      publicFactor (recordEquality (input.family family).linkPoint) *
      readVariable (Sum.inl flag) * ∏ chunk, readVariable (Sum.inr chunk))

/-- **`LinkCount_P`**: $\sum_g s_P(g) \Phi_{r_3}(g)$ with $s_P = \sum_h F_h$, target
$\mathrm{Cnt}_P(r_3)$. Its degree is $1 + C$ in each record variable.
`crates/binary-jolt-verifier/src/stages/reduce/ports/straddle/members.rs::PortFamily::plan_straddle` -/
def linkCountMember (input : PortInput geometry) : PortMember O geometry family :=
  columnMember (geometry.recordBits family) (fun _ => 1 + geometry.cycleChunks family)
    (fun _ => by omega)
    (Fin family.flagCount ⊕ Fin (geometry.cycleChunks family))
    (Sum.elim PortRead.flag PortRead.cycleLink)
    (fun read data => match read with
      | Sum.inl flag => recordColumn fun slot => (view data family slot).flagValue flag
      | Sum.inr chunk => recordColumn fun slot =>
          (reads.cycleRead input.shared.link chunk).apply (view data family slot).cycleAux)
    (∑ flag, readVariable (Sum.inl flag) * ∏ chunk, readVariable (Sum.inr chunk))

/-- **`LinkTable_P`**: $\sum_g \mathrm{eq}(u_P, g) \sum_h F_h(g) \bigl(\alpha_K c_{k_h} +
\alpha_A (\mathrm{lift}_b(o_h) + \mathrm{lift}_b(8A)) + \alpha_V Q_h\bigr)$, the value term only
for a pair with a value form, target $z_P$. Its degree is $3$ in each record variable.
`crates/binary-jolt-verifier/src/stages/reduce/ports/straddle/members.rs::PortFamily::plan_link_table` at `9780f8d31a` -/
def linkTableMember (input : PortInput geometry) : PortMember O geometry family :=
  columnMember (geometry.recordBits family) (fun _ => 3) (fun _ => by decide)
    (Fin family.flagCount ⊕ Unit ⊕ {flag // family.hasValue flag})
    (Sum.elim PortRead.flag (Sum.elim (fun _ => .base) (fun flag => .value flag.val)))
    (fun read data => match read with
      | Sum.inl flag => recordColumn fun slot => (view data family slot).flagValue flag
      | Sum.inr (Sum.inl ()) => recordColumn fun slot =>
          (reads.baseRead input.shared.wordBits).apply (view data family slot).baseAux
      | Sum.inr (Sum.inr flag) => recordColumn fun slot =>
          valueForm flag.1 input.shared.wordBits (view data family slot))
    (∑ flag, publicFactor (equalityPolynomial (input.family family).linkPoint) *
        readVariable (Sum.inl flag) *
        (MvPolynomial.C ((input.family family).link.kind * kindCode (family.pair flag).kind +
            (input.family family).link.address *
              wordLift input.shared.wordBits (BitVec.ofNat 64 (family.pair flag).offset)) +
          MvPolynomial.C (input.family family).link.address * readVariable (Sum.inr (Sum.inl ()))) +
      ∑ flag : {flag // family.hasValue flag},
        MvPolynomial.C (input.family family).link.value *
          publicFactor (equalityPolynomial (input.family family).linkPoint) *
          readVariable (Sum.inl flag.1) * readVariable (Sum.inr (Sum.inr flag)))

/-- **The mirror certificate of a pointer** as a formula, for the equality factor $E$, the
direct reads $A_u$ and mirrored reads $\bar A_u$ of the certified digits, their weights
$\beta_u$ and targets $t_u$, the padding read $G$ and the flags $F_h$ that use the pointer:
$E \bigl(\sum_u \beta_u A_u \bar A_u + \sum_u \beta_u t_u + G + \sum_h G F_h\bigr)$.
`crates/binary-jolt-verifier/src/stages/link/pointer.rs::mirror_summand` -/
def mirrorFormula {windowLength chunks flags : ℕ} {Read : Type} (equality : MvPolynomial
    (Fin windowLength) F128) (certified : Finset (Fin chunks)) (weight target : Fin chunks → F128)
    (direct mirrored : Fin chunks → Read) (padding : Read) (flag : Fin flags → Read) :
    MvPolynomial (Read ⊕ Fin windowLength) F128 :=
  publicFactor equality *
    (∑ chunk ∈ certified, MvPolynomial.C (weight chunk) * readVariable (direct chunk) *
        readVariable (mirrored chunk) +
      MvPolynomial.C (∑ chunk ∈ certified, weight chunk * target chunk) + readVariable padding +
      ∑ index, readVariable padding * readVariable (flag index))

/-- The certified digits of a pointer. -/
def certifiedChunks {chunks : ℕ} (mirrored : Fin chunks → Bool) : Finset (Fin chunks) :=
  Finset.univ.filter fun chunk => mirrored chunk = true

/-- A weight on the certified digits extended by zero to every digit. -/
def certifiedWeight {chunks : ℕ} {mirrored : Fin chunks → Bool}
    (weight : {chunk // mirrored chunk = true} → F128) (chunk : Fin chunks) : F128 :=
  if hCertified : mirrored chunk = true then weight ⟨chunk, hCertified⟩ else 0

/-- The reads of a mirror certificate: the direct and mirrored read of each digit, the padding
read, and the flags. Only the certified digits enter the formula. -/
abbrev MirrorRead (chunks flags : ℕ) : Type :=
  Fin chunks ⊕ Fin chunks ⊕ Unit ⊕ Fin flags

/-- **`OneHot_P`**: the mirror certificate of the cycle pointer at the link point $r_3$, with
the equality factor $\mathrm{eq}(u_P, g)$, target $0$. Its degree is $3$ in each record
variable.
`crates/binary-jolt-verifier/src/stages/reduce/ports/straddle/members.rs::PortFamily::plan_straddle` -/
def oneHotMember (input : PortInput geometry) (parameters : FamilyParameters geometry family) :
    PortMember O geometry family :=
  columnMember (geometry.recordBits family) (fun _ => 3) (fun _ => by decide)
    (MirrorRead (geometry.cycleChunks family) family.flagCount)
    (Sum.elim PortRead.cycleLink (Sum.elim PortRead.cycleMirror
      (Sum.elim (fun _ => .cyclePadding) PortRead.flag)))
    (fun read data => match read with
      | Sum.inl chunk => recordColumn fun slot =>
          (reads.cycleRead input.shared.link chunk).apply (view data family slot).cycleAux
      | Sum.inr (Sum.inl chunk) => recordColumn fun slot =>
          (reads.cycleMirrorRead input.shared.link chunk).apply (view data family slot).cycleAux
      | Sum.inr (Sum.inr (Sum.inl ())) => recordColumn fun slot =>
          ∑ chunk, parameters.cyclePadding chunk *
            (reads.cyclePaddingRead input.shared.link chunk).apply (view data family slot).cycleAux
      | Sum.inr (Sum.inr (Sum.inr flag)) => recordColumn fun slot =>
          (view data family slot).flagValue flag)
    (mirrorFormula (equalityPolynomial (input.family family).linkPoint)
      (certifiedChunks (geometry.shape family).cycleMirrored)
      (certifiedWeight parameters.cycleMirror) (reads.cycleMirrorTarget input.shared.link)
      Sum.inl (fun chunk => Sum.inr (Sum.inl chunk)) (Sum.inr (Sum.inr (Sum.inl ())))
      fun flag => Sum.inr (Sum.inr (Sum.inr flag)))

/-- The fold $\gamma_{i-1}$ of flag $i \ge 1$ in `GroupFlags_P`. -/
def groupWeight (parameters : FamilyParameters geometry family) (flag : Fin family.flagCount) :
    F128 :=
  if hFold : flag.val - 1 < family.flagCount - 1 then parameters.groupFold ⟨flag.val - 1, hFold⟩
  else 0

/-- **`GroupFlags_P`**: $\sum_g \mathrm{eq}(u_P, g) \sum_{i \ge 1} \gamma_{i-1} \sum_{j < i}
F_i(g) F_j(g)$, target $0$: at most one flag of a record is set. Its degree is $3$ in each record
variable.
`crates/binary-jolt-verifier/src/stages/reduce/ports/straddle/members.rs::PortFamily::plan_straddle` -/
def groupFlagsMember (input : PortInput geometry) (parameters : FamilyParameters geometry family) :
    PortMember O geometry family :=
  columnMember (geometry.recordBits family) (fun _ => 3) (fun _ => by decide) (Fin family.flagCount)
    PortRead.flag
    (fun flag data => recordColumn fun slot => (view data family slot).flagValue flag)
    (∑ later, ∑ earlier ∈ Finset.univ.filter (· < later),
      MvPolynomial.C (groupWeight geometry family parameters later) *
        publicFactor (equalityPolynomial (input.family family).linkPoint) *
        readVariable later * readVariable earlier)

/-- **`PortTable_P`**: $\sum_{\ell, g} \beta \, \mathrm{eq}(\rho, (\ell, g)) \sum_h F_h(g)
\mathrm{lift}_b(M_\ell(g))$, target $z_{0,P}$: the compared old words. Its degree is $2$ in the
lane and $3$ in each record variable.
`crates/binary-jolt-verifier/src/stages/reduce/ports/members.rs::PortFamily::plan_table` at `9780f8d31a` -/
def portTableMember (input : PortInput geometry) : PortMember O geometry family :=
  columnMember (geometry.recordBits family + 1) (fun round => if round = 0 then 2 else 3)
    (by intro round; split <;> omega)
    (Fin family.flagCount ⊕ Unit)
    (Sum.elim PortRead.flag (fun _ => .old))
    (fun read data => match read with
      | Sum.inl flag => laneColumn fun _ slot => (view data family slot).flagValue flag
      | Sum.inr () => laneColumn fun lane slot =>
          oldWordForm lane input.shared.wordBits (view data family slot))
    (∑ flag, MvPolynomial.C (input.family family).readWeight *
      publicFactor (equalityPolynomial (input.family family).readPoint) *
      readVariable (Sum.inl flag) * readVariable (Sum.inr ()))

/-- The reads of the RAM head: one per factor of each product. -/
abbrev HeadRead (reads : PointerReads geometry family) : Type :=
  (term : Fin reads.headTermCount) × Fin (reads.headFactorCount term)

/-- The largest number of factors of a product of the RAM head. -/
def PointerReads.headDegree (reads : PointerReads geometry family) : ℕ :=
  Finset.univ.sup reads.headFactorCount

/-- The number of head factors using the lane coordinate in the widest product.
Only the first digit uses it. The other lane factor is the comparison equality in PortAccess
and the increment in PortWrite.
`crates/binary-jolt-verifier/src/stages/reduce/ports/builder.rs::Builder::head_scope` -/
def PointerReads.headLaneDegree (reads : PointerReads geometry family) : ℕ :=
  Finset.univ.sup fun term =>
    (Finset.univ.filter fun factor => reads.headUsesLane term factor).card

/-- **`PortAccess_P`**: $\sum_{\ell, g} \gamma_{0,P} \beta \, \mathrm{eq}(\rho, (\ell, g))
\sum_h F_h(g) \Phi_{r_4}(g) H_\ell(a_{\mathrm{ram}})(g)$, target
$\mathrm{RA}_P(a_{\mathrm{ram}}, r_4)$: the RAM read addresses of the two old words.
`crates/binary-jolt-verifier/src/stages/reduce/ports/members.rs::PortFamily::plan_access` -/
def portAccessMember (input : PortInput geometry) : PortMember O geometry family :=
  columnMember (geometry.recordBits family + 1)
    (fun round => if round = 0 then 1 + reads.headLaneDegree
      else 2 + geometry.cycleChunks family + reads.headDegree)
    (by intro round; split <;> omega)
    (Fin family.flagCount ⊕ Fin (geometry.cycleChunks family) ⊕ HeadRead geometry family reads)
    (Sum.elim PortRead.flag (Sum.elim PortRead.cycleRead
      (fun factor => .head factor.1.val factor.2.val)))
    (fun read data => match read with
      | Sum.inl flag => laneColumn fun _ slot => (view data family slot).flagValue flag
      | Sum.inr (Sum.inl chunk) => laneColumn fun _ slot =>
          (reads.cycleRead input.shared.read chunk).apply (view data family slot).cycleAux
      | Sum.inr (Sum.inr factor) => laneColumn fun lane slot =>
          (reads.headFactor input.shared.address factor.1 factor.2 lane).apply
            (view data family slot).baseAux)
    (∑ flag, ∑ term, MvPolynomial.C ((input.family family).readFold *
        (input.family family).readWeight) *
      publicFactor (equalityPolynomial (input.family family).readPoint) *
      readVariable (Sum.inl flag) * (∏ chunk, readVariable (Sum.inr (Sum.inl chunk))) *
      ∏ factor, readVariable (Sum.inr (Sum.inr ⟨term, factor⟩)))

/-- **`PortBounds_P`**: $\sum_g \eta \, \mathrm{eq}(\tau_P, g) \sum_h F_h(g) \sum_j \prod
\mathrm{Ovf}_j(g)$ over the carry products of the bound for two words, target $0$: both words
lie inside RAM.
`crates/binary-jolt-verifier/src/stages/reduce/ports/members.rs::PortFamily::plan_bounds` -/
def portBoundsMember (parameters : FamilyParameters geometry family) : PortMember O geometry family :=
  columnMember (geometry.recordBits family)
    (fun _ => 2 + Finset.univ.sup reads.carryFactorCount)
    (fun _ => by omega)
    (Fin family.flagCount ⊕ (product : Fin reads.carryProductCount) ×
      Fin (reads.carryFactorCount product))
    (Sum.elim PortRead.flag (fun factor => .carry factor.1.val factor.2.val))
    (fun read data => match read with
      | Sum.inl flag => recordColumn fun slot => (view data family slot).flagValue flag
      | Sum.inr factor => recordColumn fun slot =>
          (reads.carryFactor factor.1 factor.2).apply (view data family slot).baseAux)
    (∑ flag, ∑ product, MvPolynomial.C parameters.boundWeight *
      publicFactor (equalityPolynomial parameters.recordPoint) * readVariable (Sum.inl flag) *
      ∏ factor, readVariable (Sum.inr ⟨product, factor⟩))

/-- **`PortOneHot_P`**: the mirror certificate of the base pointer, with the equality factor
$\mathrm{eq}(\tau_P, g)$, target $0$.
`crates/binary-jolt-verifier/src/stages/reduce/ports/members.rs::PortFamily::plan_one_hot` -/
def portOneHotMember (input : PortInput geometry) (parameters : FamilyParameters geometry family) :
    PortMember O geometry family :=
  columnMember (geometry.recordBits family) (fun _ => 3) (fun _ => by decide)
    (MirrorRead (geometry.shape family).baseChunks family.flagCount)
    (Sum.elim PortRead.baseDirect (Sum.elim PortRead.baseMirror
      (Sum.elim (fun _ => .basePadding) PortRead.flag)))
    (fun read data => match read with
      | Sum.inl chunk => recordColumn fun slot =>
          (reads.baseDirectRead input.shared.address chunk).apply (view data family slot).baseAux
      | Sum.inr (Sum.inl chunk) => recordColumn fun slot =>
          (reads.baseMirrorRead input.shared.address chunk).apply (view data family slot).baseAux
      | Sum.inr (Sum.inr (Sum.inl ())) => recordColumn fun slot =>
          ∑ chunk, parameters.basePadding chunk *
            (reads.basePaddingRead input.shared.address chunk).apply
              (view data family slot).baseAux
      | Sum.inr (Sum.inr (Sum.inr flag)) => recordColumn fun slot =>
          (view data family slot).flagValue flag)
    (mirrorFormula (equalityPolynomial parameters.recordPoint)
      (certifiedChunks (geometry.shape family).baseMirrored)
      (certifiedWeight parameters.baseMirror) (reads.baseMirrorTarget input.shared.address)
      Sum.inl (fun chunk => Sum.inr (Sum.inl chunk)) (Sum.inr (Sum.inr (Sum.inl ())))
      fun flag => Sum.inr (Sum.inr (Sum.inr flag)))

end Members

/-- The reads of `PortWrite_P`: the flags, the increment forms, the cycle digits at $r_5$ and at
$r_4$, and the head factors. -/
abbrev WriteRead (geometry : PortGeometry) (reads : PointerReads geometry StraddleFamily.store) :
    Type :=
  Fin StraddleFamily.store.flagCount ⊕ Fin StraddleFamily.store.flagCount ⊕
    Fin (geometry.cycleChunks StraddleFamily.store) ⊕
    Fin (geometry.cycleChunks StraddleFamily.store) ⊕ HeadRead geometry StraddleFamily.store reads

/-- **`PortWrite_P`** of the store family: $\sum_{\ell, g} \sum_h F_h(g) D_h[\ell](b)(g)
\bigl(\Phi_{r_5}(g) + \mu \Phi_{r_4}(g)\bigr) H_\ell(a_{\mathrm{ram}})(g)$, the $\mu$ term for a
protected writer only, target $\mathrm{WA}_P(a_{\mathrm{ram}}, b, r_5) + \mu \,
\mathrm{WA}_P(a_{\mathrm{ram}}, b, r_4)$: the increments the store writes.
`crates/binary-jolt-verifier/src/stages/reduce/ports/members.rs::PortFamily::plan_write` -/
def portWriteMember (geometry : PortGeometry) (reads : PointerReads geometry StraddleFamily.store)
    (view : O.Data → PortTables geometry) (input : PortInput geometry)
    (parameters : FamilyParameters geometry StraddleFamily.store) :
    PortMember O geometry StraddleFamily.store :=
  columnMember (geometry.recordBits StraddleFamily.store + 1)
    (fun round => if round = 0 then 1 + reads.headLaneDegree
      else 2 + geometry.cycleChunks StraddleFamily.store + reads.headDegree)
    (by intro round; split <;> omega)
    (WriteRead geometry reads)
    (Sum.elim PortRead.flag (Sum.elim PortRead.delta (Sum.elim PortRead.cycleValue
      (Sum.elim PortRead.cycleRead (fun factor => .head factor.1.val factor.2.val)))))
    (fun read data => match read with
      | Sum.inl flag => laneColumn fun _ slot =>
          (view data StraddleFamily.store slot).flagValue flag
      | Sum.inr (Sum.inl flag) => laneColumn fun lane slot =>
          deltaForm (StraddleFamily.store.pair flag) lane input.shared.wordBits
            (view data StraddleFamily.store slot)
      | Sum.inr (Sum.inr (Sum.inl chunk)) => laneColumn fun _ slot =>
          (reads.cycleRead input.shared.value chunk).apply
            (view data StraddleFamily.store slot).cycleAux
      | Sum.inr (Sum.inr (Sum.inr (Sum.inl chunk))) => laneColumn fun _ slot =>
          (reads.cycleRead input.shared.read chunk).apply
            (view data StraddleFamily.store slot).cycleAux
      | Sum.inr (Sum.inr (Sum.inr (Sum.inr factor))) => laneColumn fun lane slot =>
          (reads.headFactor input.shared.address factor.1 factor.2 lane).apply
            (view data StraddleFamily.store slot).baseAux)
    (∑ flag, ∑ term, readVariable (Sum.inl flag) * readVariable (Sum.inr (Sum.inl flag)) *
      ((∏ chunk, readVariable (Sum.inr (Sum.inr (Sum.inl chunk)))) +
        (parameters.protectionWeight.map fun weight => MvPolynomial.C weight *
          ∏ chunk, readVariable (Sum.inr (Sum.inr (Sum.inr (Sum.inl chunk))))).getD 0) *
      ∏ factor, readVariable (Sum.inr (Sum.inr (Sum.inr (Sum.inr ⟨term, factor⟩)))))

/-- The target of `PortWrite_P`: the written share plus $\mu$ times the protected share.
`crates/binary-jolt-verifier/src/stages/reduce/ports/batch/members.rs::member_target` -/
def portWriteTarget (claims : StoreWriteClaims) (protectionWeight : Option F128) : F128 :=
  claims.written + (protectionWeight.map fun weight => weight * claims.protectedShare).getD 0

/-- The write member of a family with its target: `PortWrite_P` for the store family, nothing
for the load family. -/
def writeMemberClaims (geometry : PortGeometry) (view : O.Data → PortTables geometry)
    (input : PortInput geometry) :
    (family : StraddleFamily) → PointerReads geometry family → FamilyParameters geometry family →
      List (PortMember O geometry family × F128)
  | StraddleFamily.load, _, _ => []
  | StraddleFamily.store, reads, parameters =>
    [(portWriteMember geometry reads view input parameters,
      portWriteTarget (input.family StraddleFamily.store).writeClaims
        parameters.protectionWeight)]

/-- **The members of one family with their targets**, in Rust order: `LinkWeights`,
`LinkCount`, `LinkTable`, `OneHot`, `GroupFlags`, `PortTable`, `PortAccess`, `PortWrite` (store
only), `PortBounds`, `PortOneHot`.
`crates/binary-jolt-verifier/src/stages/reduce/ports/members.rs::PortFamily::members`,
`crates/binary-jolt-verifier/src/stages/reduce/ports/batch/members.rs::member_target` -/
def familyMemberClaims (geometry : PortGeometry) (family : StraddleFamily)
    (reads : PointerReads geometry family) (view : O.Data → PortTables geometry)
    (input : PortInput geometry) (parameters : FamilyParameters geometry family) :
    List (PortMember O geometry family × F128) :=
  [(linkWeightsMember geometry family reads view input, (input.family family).linkWeight),
    (linkCountMember geometry family reads view input, (input.family family).linkCount),
    (linkTableMember geometry family reads view input, (input.family family).linkValue),
    (oneHotMember geometry family reads view input parameters, 0),
    (groupFlagsMember geometry family view input parameters, 0),
    (portTableMember geometry family view input, (input.family family).readTarget),
    (portAccessMember geometry family reads view input, (input.family family).accessClaim)] ++
  writeMemberClaims geometry view input family reads parameters ++
  [(portBoundsMember geometry family reads view parameters, 0),
    (portOneHotMember geometry family reads view input parameters, 0)]

/-- A hosted member and its target, with the window that determines their types. -/
structure HostedClaim (O : OracleBundle) where
  /-- The member's window, degrees and number of outputs. -/
  shape : MemberShape
  /-- The summand, honest sends and terminal check. -/
  member : HostedMember O shape
  /-- The claimed sum of the member. -/
  target : F128

/-- The shape of each hosted claim in order. -/
def claimShapes (claims : List (HostedClaim O)) : List MemberShape :=
  claims.map HostedClaim.shape

/-- Index a list of claims as the member vector that `Hosted.hostProtocol` takes. -/
def claimMembers (claims : List (HostedClaim O)) : HostedMembers O (claimShapes claims) := by
  intro member
  change HostedMember O ((claimShapes claims)[member.val]'member.isLt)
  simp only [claimShapes, List.getElem_map]
  exact (claims.get (Fin.cast (by simp only [claimShapes, List.length_map]) member)).member

/-- Index the targets by exactly the same positions as the members. -/
def claimTargets (claims : List (HostedClaim O)) : Fin (claimShapes claims).length → F128 :=
  fun index => (claims.get (Fin.cast (by simp only [claimShapes, List.length_map]) index)).target

/-- The lane challenge of the family's first member. All its members end at the same record
suffix, including those whose own window omits the lane. -/
def endpointLane (records : ℕ) (point : List F128) : F128 :=
  point.getD (point.length - (records + 1)) 0

/-- Only the first member sends the family's linear values. Every terminal reads that block
at `first`, the index of LinkWeights among all hosted members.
`crates/binary-jolt-verifier/src/stages/reduce/ports/batch/carrier.rs::family_checks` -/
def hostedClaim {geometry : PortGeometry} {family : StraddleFamily}
    (view : O.Data → PortTables geometry) (input : PortInput geometry)
    (parameters : FamilyParameters geometry family) (first index : ℕ)
    (claim : PortMember O geometry family × F128) : HostedClaim O :=
  let member := claim.1
  let count := if index = 0 then (endpointPlan geometry family).length else 0
  let shape : MemberShape := ⟨member.windowLength, member.degrees, member.positive, count, false⟩
  ⟨shape, {
    summand := member.summand
    degreeOf_summand_le data round := by
      unfold PortMember.summand withinDegrees
      split_ifs with hWithin
      · exact hWithin round
      · simp
    outputs data point field :=
      if hField : field.val < (endpointPlan geometry family).length then
        endpointOutputs input parameters (view data)
          (Hosted.tailPoint (geometry.recordBits family + 1) point) ⟨field.val, hField⟩
      else 0
    expectedFinalClaim endpoint :=
      let values := endpoint.memberOutputs.getD first []
      let lane := endpointLane (geometry.recordBits family) endpoint.hostPoint
      member.terminal (endpointRead input parameters lane (fun index => values.getD index 0))
        endpoint.windowPoint }, claim.2⟩

/-- The first output block of a family follows the earlier record members and any earlier
occupied family. Native claims have their own output vector.
`crates/binary-jolt-verifier/src/stages/reduce/ports/batch/carrier.rs::with_port_members` -/
def familyPosition (geometry : PortGeometry)
    (reads : (family : StraddleFamily) → PointerReads geometry family)
    (view : O.Data → PortTables geometry) (input : PortInput geometry)
    (draws : ParameterDraws geometry) (preceding : ℕ) (family : StraddleFamily) : ℕ :=
  preceding + (((occupiedFamilies geometry).takeWhile (· != family)).map fun earlier =>
    (familyMemberClaims (O := O) geometry earlier (reads earlier) view input
      (familyParameters geometry draws earlier)).length).sum

-- NOTE: Rust also builds members for Keccak and Xbigint port calls here. Under RV64IM_Zicclsm
-- only the straddle load and store families can be occupied.
-- `crates/binary-jolt-verifier/src/stages/reduce/ports/batch/members.rs::family_members`
/-- The port members and their targets, loads before stores. The optional offset counts
the record members that precede the ports in the host. -/
def portMemberClaims (geometry : PortGeometry)
    (reads : (family : StraddleFamily) → PointerReads geometry family)
    (view : O.Data → PortTables geometry) (input : PortInput geometry)
    (draws : ParameterDraws geometry) (preceding : ℕ := 0) : List (HostedClaim O) :=
  (occupiedFamilies geometry).flatMap fun family =>
    let parameters := familyParameters geometry draws family
    let first := familyPosition (O := O) geometry reads view input draws preceding family
    (familyMemberClaims (O := O) geometry family (reads family) view input parameters).zipIdx.map
      fun entry => hostedClaim (O := O) view input parameters first entry.2 entry.1

section Interface

variable (geometry : PortGeometry)
  (reads : (family : StraddleFamily) → PointerReads geometry family)
  (view : O.Data → PortTables geometry) (input : PortInput geometry)
  (draws : ParameterDraws geometry)

/-- The windows, degrees and output counts of the port members, in batch order. -/
def portShapes : List MemberShape :=
  claimShapes (portMemberClaims (O := O) geometry reads view input draws)

/-- The vector of port members when they are the only hosted claims. -/
def portMembers : HostedMembers O (portShapes (O := O) geometry reads view input draws) :=
  claimMembers (portMemberClaims (O := O) geometry reads view input draws)

/-- The target of each member in `portMembers`. -/
def portTargets : Fin (portShapes (O := O) geometry reads view input draws).length → F128 :=
  claimTargets (portMemberClaims (O := O) geometry reads view input draws)

/-- The record members followed by the port members, with their indices in the full batch.
`crates/binary-jolt-verifier/src/hosting.rs::Hosting::with_port_schedule` -/
def batchClaims (preceding : List (HostedClaim O)) : List (HostedClaim O) :=
  preceding ++ portMemberClaims geometry reads view input draws preceding.length

end Interface

end BinaryJoltQed.Piop.Reduce.Ports
