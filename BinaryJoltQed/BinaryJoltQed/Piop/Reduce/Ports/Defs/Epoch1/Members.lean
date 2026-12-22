import BinaryJoltQed.Piop.Reduce.Ports.Defs.Epoch1.Endpoints

/-!
# The record members of the epoch-1 crossing families

A load family contributes seven Sum-check members to the hosted batch of `reduce.ports`:
`LinkWeights`, `LinkCount`, `LinkTable`, `OneHot`, `PortAccess`, `PortBounds`, `PortOneHot`. A
store family adds `PortWrite` after `PortAccess`, for eight. No member reads a flag: the live
selector $s(g) = [g < L]$ and the class of each rank are public, so the `GroupFlags` and
`PortTable` members of epoch 5 are gone.

Each member is a product formula in public polynomials and in reads of the committed rows. A read
becomes a column, the multilinear extension of its value on each row. The terminal evaluates the
same formula on the endpoint values that `fieldRead` returns. The member list with its degree
table and targets is `crossingMembers` and `crossingShapes`.

## Main definitions

* `MemberKind`, `kinds`: the members of each family in Rust order.
* `MemberKind.window`, `MemberKind.degrees`, `MemberKind.windowPoint`: the degree table.
* `Member`, `recordMember`, `laneMember`: members from product formulas.
* `selector`-based public tables `jointTable`, `pushedTable`, and `mirrorUsed`,
  `mirrorValue`.
* `linkWeightsMember`, `linkCountMember`, `linkTableMember`, `oneHotMember`, `portAccessMember`,
  `portWriteMember`, `portBoundsMember`, `portOneHotMember`: the members.
* `MemberKind.member`, `MemberKind.target`, `crossingMembers`, `crossingShapes`: the list.

## Main results

The identities are in `BinaryJoltQed.Piop.Reduce.Ports.Proofs.Epoch1`.
-/

noncomputable section

namespace BinaryJoltQed.Piop.Reduce.Ports.Epoch1

open BinaryJoltQed.Verifier.Transcript (F128)
open BinaryJoltQed.Records.PublicTiles (cubeWeight)
open BinaryJoltQed.Piop.Memory.Read.Epoch1 (RecordWeights)
open BinaryJoltQed.Piop.Hosted (MemberShape)

/-- The record members of a crossing family.
`crates/binary-jolt-verifier/src/stages/reduce/ports/members.rs::PortFamily::member_relations` -/
inductive MemberKind
  /-- The router link weights, bound to the trace weight by $\beta$. -/
  | linkWeights
  /-- The router link count. -/
  | linkCount
  /-- The router link table of keys. -/
  | linkTable
  /-- The mirror certificate of the cycle pointer. -/
  | oneHot
  /-- The RAM read addresses of both words. -/
  | portAccess
  /-- The increments a store writes. -/
  | portWrite
  /-- Both words lie in RAM. -/
  | portBounds
  /-- The mirror certificate of the base pointer. -/
  | portOneHot
  deriving DecidableEq, Repr

/-- **The members of a family in Rust order**: seven for a load, eight for a store.
`crates/binary-jolt-verifier/src/stages/reduce/ports/members.rs::PortFamily::member_relations`,
`crates/binary-jolt-verifier/src/stages/reduce/ports/straddle/members.rs::PortFamily::straddle_members` -/
def kinds : StraddleFamily → List MemberKind
  | StraddleFamily.load =>
    [.linkWeights, .linkCount, .linkTable, .oneHot, .portAccess, .portBounds, .portOneHot]
  | StraddleFamily.store =>
    [.linkWeights, .linkCount, .linkTable, .oneHot, .portAccess, .portWrite, .portBounds,
      .portOneHot]

namespace MemberKind

variable (geometry : Geometry) (family : StraddleFamily)

/-- **The window of a member**: the lane and the $m$ record coordinates for the members that read
a lane, the record coordinates alone otherwise.
`crates/binary-jolt-verifier/src/stages/reduce/ports/builder.rs::Builder::finish` -/
def window : MemberKind → ℕ
  | .linkWeights => geometry.recordBits family + 1
  | .linkCount => geometry.recordBits family
  | .linkTable => geometry.recordBits family
  | .oneHot => geometry.recordBits family
  | .portAccess => geometry.recordBits family + 1
  | .portWrite => geometry.recordBits family + 1
  | .portBounds => geometry.recordBits family
  | .portOneHot => geometry.recordBits family

/-- Whether the member's window starts with the lane. -/
def hasLane : MemberKind → Bool
  | .linkWeights => true
  | .portAccess => true
  | .portWrite => true
  | .linkCount => false
  | .linkTable => false
  | .oneHot => false
  | .portBounds => false
  | .portOneHot => false

/-- **The degree table** in the lane round (`lane = true`) and in each record round, for $d$ cycle
digits and $e$ RAM digits: `LinkWeights` $[1] \cdot [d + 1]^m$, `LinkCount` $[d + 1]^m$,
`LinkTable`, `OneHot` and `PortOneHot` $[3]^m$, `PortAccess` and `PortWrite`
$[2] \cdot [2 + d + e]^m$, `PortBounds` $[2 + e]^m$. A round's degree is the largest number of
factors of one term that depend on it.
`crates/binary-jolt-verifier/src/stages/link/record.rs::RecordCheck::scoped_degrees` -/
def degreeAt : MemberKind → Bool → ℕ
  | .linkWeights, true => 1
  | .linkWeights, false => geometry.cycleChunks family + 1
  | .linkCount, _ => geometry.cycleChunks family + 1
  | .linkTable, _ => 3
  | .oneHot, _ => 3
  | .portAccess, true => 2
  | .portAccess, false => 2 + geometry.cycleChunks family + geometry.baseChunks family
  | .portWrite, true => 2
  | .portWrite, false => 2 + geometry.cycleChunks family + geometry.baseChunks family
  | .portBounds, _ => 2 + geometry.baseChunks family
  | .portOneHot, _ => 3

/-- The degree of each round of a member's window. -/
def degrees (kind : MemberKind) (round : Fin (kind.window geometry family)) : ℕ :=
  kind.degreeAt geometry family (kind.hasLane && round.val == 0)

/-- Every round has positive degree. -/
theorem degreeAt_pos (kind : MemberKind) (lane : Bool) : 0 < kind.degreeAt geometry family lane := by
  cases kind <;> cases lane <;> simp only [degreeAt] <;> omega

/-- Every round of a member's window has positive degree. -/
theorem degrees_pos (kind : MemberKind) (round : Fin (kind.window geometry family)) :
    0 < kind.degrees geometry family round :=
  degreeAt_pos geometry family kind _

/-- **The point of a member's window** at the family's endpoint: all of it for a lane window, the
record point otherwise. -/
def windowPoint (point : Fin (geometry.recordBits family + 1) → F128) :
    (kind : MemberKind) → Fin (kind.window geometry family) → F128
  | .linkWeights => point
  | .linkCount => Fin.tail point
  | .linkTable => Fin.tail point
  | .oneHot => Fin.tail point
  | .portAccess => point
  | .portWrite => point
  | .portBounds => Fin.tail point
  | .portOneHot => Fin.tail point

end MemberKind

/-- **A member** over a window of `window` coordinates: its summand on the committed tables and its
terminal on the endpoint reads and the window point.
`crates/binary-jolt-verifier/src/stages/reduce/ports/builder.rs::MemberPlan` -/
structure Member (geometry : Geometry) (family : StraddleFamily) (window : ℕ) where
  /-- The summand, a polynomial in the window coordinates. -/
  raw : Tables geometry → MvPolynomial (Fin window) F128
  /-- The value of the summand at the window point, from the endpoint reads. -/
  terminal : (RecordRead geometry family → F128) → (Fin window → F128) → F128

/-- The sum of a member's summand over the Boolean cube of its window. -/
def Member.sum {geometry : Geometry} {family : StraddleFamily} {window : ℕ}
    (member : Member geometry family window) (tables : Tables geometry) : F128 :=
  Hosted.cubeSum (member.raw tables)

/-- A formula over the record window. -/
abbrev RecordFormula (geometry : Geometry) (family : StraddleFamily) : Type :=
  MvPolynomial (RecordRead geometry family ⊕ Fin (geometry.recordBits family)) F128

/-- A formula over the lane and record window. -/
abbrev LaneFormula (geometry : Geometry) (family : StraddleFamily) : Type :=
  MvPolynomial (RecordRead geometry family ⊕ Fin (geometry.recordBits family + 1)) F128

/-- A polynomial in the record coordinates, in the lane and record window. -/
def liftRecord {m : ℕ} (polynomial : MvPolynomial (Fin m) F128) :
    MvPolynomial (Fin (m + 1)) F128 :=
  MvPolynomial.rename Fin.succ polynomial

variable (geometry : Geometry) (family : StraddleFamily)

/-- **A member over the record window**: each read is the extension of its value at lane zero.
`crates/binary-jolt-verifier/src/stages/reduce/ports/batch/carrier.rs::FamilyEnd::at` -/
def recordMember (shared : SharedPoints geometry.ports) (parameters : Parameters geometry family)
    (formula : RecordFormula geometry family) : Member geometry family (geometry.recordBits family) where
  raw tables := formulaPolynomial
    (fun read => recordColumn fun g => read.atLane shared parameters (tables family g) 0) formula
  terminal values point := MvPolynomial.eval (Sum.elim values point) formula

/-- **A member over the lane and record window**: each read is the extension of its value at both
lanes, the lane coordinate first.
`crates/binary-jolt-verifier/src/stages/reduce/ports/batch/carrier.rs::FamilyEnd::at` -/
def laneMember (shared : SharedPoints geometry.ports) (parameters : Parameters geometry family)
    (formula : LaneFormula geometry family) :
    Member geometry family (geometry.recordBits family + 1) where
  raw tables := formulaPolynomial
    (fun read => laneColumn fun lane g => read.atLane shared parameters (tables family g) lane)
    formula
  terminal values point := MvPolynomial.eval (Sum.elim values point) formula

/-- **The joint tile table** $J(g) = \mathrm{eq}(u, g)\,s(g)$, whose extension at $\tau$ is
`Straddle.jointTileMass`.
`crates/binary-jolt-verifier/src/stages/reduce/ports/family.rs::TileTable::joint_mass` -/
def jointTable (u : Fin (geometry.recordBits family) → F128) :
    Vertex (geometry.recordBits family) → F128 :=
  fun g => cubeWeight u (vertexIndex g) * selector geometry family g

/-- The pushed RAM weight of the one port as a table by lane and rank.
`crates/binary-jolt-verifier/src/bitz/bridge/ports.rs::PortWeights` -/
def pushedTable (weight : RecordWeights) : Fin 2 → Vertex (geometry.recordBits family) → F128 :=
  fun lane g => weight (vertexIndex g) 0 lane

/-- **The mirror certificate of a pointer** with a public `used` factor, for the equality factor
$E$, the direct and mirrored reads $A_u, \bar A_u$ of the certified digits, their weights
$\beta_u$ and targets $t_u$, and the padding read $G$:
$E \bigl(\sum_u \beta_u A_u \bar A_u + \sum_u \beta_u t_u + G + G \cdot \mathrm{used}\bigr)$.
A used row needs valid digits, and an unused row needs all its indicators zero.
`crates/binary-jolt-verifier/src/stages/link/pointer.rs::mirror_summand` -/
def mirrorUsed {window chunks : ℕ} {Read : Type} (equality : MvPolynomial (Fin window) F128)
    (certified : Finset (Fin chunks)) (weight target : Fin chunks → F128)
    (direct mirrored : Fin chunks → Read) (padding : Read)
    (used : MvPolynomial (Fin window) F128) : MvPolynomial (Read ⊕ Fin window) F128 :=
  publicFactor equality *
    (∑ chunk ∈ certified, MvPolynomial.C (weight chunk) * readVariable (direct chunk) *
        readVariable (mirrored chunk) +
      MvPolynomial.C (∑ chunk ∈ certified, weight chunk * target chunk) + readVariable padding +
      readVariable padding * publicFactor used)

/-- **The value of a mirror certificate on one row**: the certified products under their weights,
the weighted targets, and the padding read times $1 + \mathrm{used}$. It is `mirrorUsed` with every
read and the `used` factor replaced by its value. -/
def mirrorValue {chunks : ℕ} (certified : Finset (Fin chunks))
    (weight target direct mirrored : Fin chunks → F128) (padding used : F128) : F128 :=
  ∑ chunk ∈ certified, weight chunk * direct chunk * mirrored chunk +
    ∑ chunk ∈ certified, weight chunk * target chunk + padding * (1 + used)

variable (input : Input geometry) (params : Parameters geometry family)

/-- **`LinkWeights_P`**: $\sum_{\ell, g} [\ell < 1]\,(J(g) + \beta\,\Omega(g))\,\Phi_{r_3}(g)$,
target $W_P(r_3) + \beta t$.
`crates/binary-jolt-verifier/src/stages/reduce/ports/straddle/members.rs::PortFamily::plan_straddle`,
`crates/binary-jolt-verifier/src/bitz/bridge/straddle.rs::Straddles::bind` -/
def linkWeightsMember : Member geometry family (geometry.recordBits family + 1) :=
  let link := input.family family
  laneMember geometry family input.shared params
    ((publicFactor (1 - MvPolynomial.X 0) *
      publicFactor (liftRecord (recordColumn (jointTable geometry family link.linkPoint) +
        MvPolynomial.C link.traceScale * recordColumn link.traceWeight)) *
      ∏ chunk : Fin (geometry.cycleChunks family), readVariable (RecordRead.cycleLink chunk) :
        LaneFormula geometry family))

/-- **`LinkCount_P`**: $\sum_g s(g)\,\Phi_{r_3}(g)$, target $\mathrm{Cnt}_P(r_3)$.
`crates/binary-jolt-verifier/src/stages/reduce/ports/straddle/members.rs::PortFamily::plan_straddle` -/
def linkCountMember : Member geometry family (geometry.recordBits family) :=
  recordMember geometry family input.shared params
    ((publicFactor (recordColumn (selector geometry family)) *
      ∏ chunk : Fin (geometry.cycleChunks family), readVariable (RecordRead.cycleLink chunk) :
        RecordFormula geometry family))

/-- **`LinkTable_P`**: $\sum_g \mathrm{eq}(u_P, g)\,\bigl(K(u_P) + \alpha_A\,s(g)\,
\mathrm{lift}_b(8A(g))\bigr)$, target $z_P$. The public class sum $K(u_P)$ is one constant that the
verifier computes from the census, so the summand is $K(u_P)\,\mathrm{eq}(u_P, X)$ and not
$\mathrm{eq}(u_P, X)\,K(X)$. The two agree on the Boolean cube and differ off it.
`crates/binary-jolt-verifier/src/stages/reduce/ports/straddle/members.rs::PortFamily::plan_straddle`,
`crates/binary-jolt-verifier/src/stages/reduce/ports/straddle.rs::StraddleReads::bind` -/
def linkTableMember : Member geometry family (geometry.recordBits family) :=
  let link := input.family family
  recordMember geometry family input.shared params
    ((MvPolynomial.C (Straddle.classKeySum (geometry.census family) link.key
          input.shared.wordBits link.linkPoint) *
        publicFactor (equalityPolynomial link.linkPoint) +
      MvPolynomial.C link.key.address *
        publicFactor (equalityPolynomial link.linkPoint * recordColumn (selector geometry family)) *
        readVariable (RecordRead.base : RecordRead geometry family) : RecordFormula geometry family))

/-- **`OneHot_P`**: the mirror certificate of the cycle pointer at $r_3$ with the equality factor
$\mathrm{eq}(u_P, g)$ and `used` $= s$, target $0$.
`crates/binary-jolt-verifier/src/stages/reduce/ports/straddle/members.rs::PortFamily::plan_straddle` -/
def oneHotMember : Member geometry family (geometry.recordBits family) :=
  recordMember geometry family input.shared params
    (mirrorUsed (equalityPolynomial (input.family family).linkPoint)
      (certifiedChunks (geometry.shape family).cycleMirrored)
      (certifiedWeight params.cycleMirror)
      ((pointerReads geometry.ports family).cycleMirrorTarget input.shared.link)
      RecordRead.cycleLink RecordRead.cycleMirror RecordRead.cyclePadding
      (recordColumn (selector geometry family)))

/-- **`PortAccess_P`**: $\sum_{\ell, g} f\,\omega(\ell, g)\,s(g)\,\Phi_{r_4}(g)\,
H_\ell(a)(g)$, target $\mathrm{RA}_P(a, r_4)$. A crossing port has two words, so no lane mask.
`crates/binary-jolt-verifier/src/stages/reduce/ports/members.rs::PortFamily::plan_access` -/
def portAccessMember : Member geometry family (geometry.recordBits family + 1) :=
  let reads := pointerReads geometry.ports family
  laneMember geometry family input.shared params
    ((∑ term : Fin reads.headTermCount,
      MvPolynomial.C (input.family family).memory.fold *
        publicFactor (laneColumn (pushedTable geometry family (input.family family).pushed)) *
        publicFactor (liftRecord (recordColumn (selector geometry family))) *
        (∏ chunk : Fin (geometry.cycleChunks family), readVariable (RecordRead.cycleRead chunk)) *
        ∏ factor : Fin (reads.headFactorCount term),
          readVariable (RecordRead.head term.val factor.val : RecordRead geometry family) :
        LaneFormula geometry family))

/-- **`PortWrite_P`** of a store: $\sum_{\ell, g} s(g)\,\mathrm{lift}_b(\Delta_\ell(g))\,
\bigl(\Phi_{r_5}(g) + \mu\,\Phi_{r_4}(g)\bigr)\,H_\ell(a)(g)$, the $\mu$ term for a protected
writer, target $\mathrm{WA}_P(a, b, r_5) + \mu\,\mathrm{WA}_P(a, b, r_4)$.
`crates/binary-jolt-verifier/src/stages/reduce/ports/members.rs::PortFamily::plan_write` -/
def portWriteMember : Member geometry family (geometry.recordBits family + 1) :=
  let reads := pointerReads geometry.ports family
  let protectedRead : LaneFormula geometry family :=
    (params.protectionWeight.map fun weight => MvPolynomial.C weight *
      ∏ chunk : Fin (geometry.cycleChunks family), readVariable (RecordRead.cycleRead chunk)).getD 0
  laneMember geometry family input.shared params
    ((∑ term : Fin reads.headTermCount,
      publicFactor (liftRecord (recordColumn (selector geometry family))) *
        readVariable (RecordRead.delta : RecordRead geometry family) *
        ((∏ chunk : Fin (geometry.cycleChunks family), readVariable (RecordRead.cycleValue chunk)) +
          protectedRead) *
        ∏ factor : Fin (reads.headFactorCount term),
          readVariable (RecordRead.head term.val factor.val : RecordRead geometry family) :
        LaneFormula geometry family))

-- NOTE: Rust skips a port's bound when the port has no carry product. That needs a RAM of one
-- word, which Rust rejects: a layout needs `log_K_ram ≥ 1`, and a crossing port's lane bit must fit
-- the RAM domain. So this model always has the product and degree $2 + e$.
-- `crates/binary-jolt-verifier/src/stages/reduce/ports/members.rs::PortFamily::plan_bounds`,
-- `crates/binary-jolt-arith/src/layout.rs::Layout::check_domain`,
-- `crates/binary-jolt-verifier/src/stages/reduce/ports/reads.rs::ReadPlan::new`
/-- **`PortBounds_P`**: $\sum_g \eta\,\mathrm{eq}(\tau_P, g)\,s(g) \prod_j \mathrm{Ovf}_j(g)$, target
$0$: adding one to the base never carries out of RAM.
`crates/binary-jolt-verifier/src/stages/reduce/ports/members.rs::PortFamily::plan_bounds` -/
def portBoundsMember : Member geometry family (geometry.recordBits family) :=
  let reads := pointerReads geometry.ports family
  recordMember geometry family input.shared params
    ((MvPolynomial.C params.boundWeight * publicFactor (equalityPolynomial params.recordPoint) *
      publicFactor (recordColumn (selector geometry family)) *
      ∏ factor : Fin (reads.carryFactorCount 0),
        readVariable (RecordRead.carry 0 factor.val : RecordRead geometry family) :
        RecordFormula geometry family))

/-- **`PortOneHot_P`**: the mirror certificate of the base pointer at the address point with the
equality factor $\mathrm{eq}(\tau_P, g)$ and `used` $= s$, target $0$.
`crates/binary-jolt-verifier/src/stages/reduce/ports/members.rs::PortFamily::plan_one_hot` -/
def portOneHotMember : Member geometry family (geometry.recordBits family) :=
  recordMember geometry family input.shared params
    (mirrorUsed (equalityPolynomial params.recordPoint)
      (certifiedChunks (geometry.shape family).baseMirrored)
      (certifiedWeight params.baseMirror)
      ((pointerReads geometry.ports family).baseMirrorTarget input.shared.address)
      RecordRead.baseDirect RecordRead.baseMirror RecordRead.basePadding
      (recordColumn (selector geometry family)))

/-- The member of each kind. -/
def MemberKind.member (kind : MemberKind) : Member geometry family (kind.window geometry family) :=
  match kind with
  | .linkWeights => linkWeightsMember geometry family input params
  | .linkCount => linkCountMember geometry family input params
  | .linkTable => linkTableMember geometry family input params
  | .oneHot => oneHotMember geometry family input params
  | .portAccess => portAccessMember geometry family input params
  | .portWrite => portWriteMember geometry family input params
  | .portBounds => portBoundsMember geometry family input params
  | .portOneHot => portOneHotMember geometry family input params

/-- The write target of a family: $\mathrm{WA}_P(a, b, r_5) + \mu\,\mathrm{WA}_P(a, b, r_4)$ for
the store, and zero for the load, which has no `PortWrite`.
`crates/binary-jolt-verifier/src/stages/reduce/ports/batch/members.rs::member_target` -/
def writeTarget : (family : StraddleFamily) → WriteClaims family → Option F128 → F128
  | StraddleFamily.load, _, _ => 0
  | StraddleFamily.store, claims, weight => portWriteTarget claims weight

/-- **The target of each member**: $W_P(r_3) + \beta t$, $\mathrm{Cnt}_P(r_3)$, $z_P$, zero,
$\mathrm{RA}_P(a, r_4)$, the write target, zero and zero.
`crates/binary-jolt-verifier/src/stages/reduce/ports/batch/members.rs::member_target` -/
def MemberKind.target (kind : MemberKind) : F128 :=
  let link := input.family family
  match kind with
  | .linkWeights => link.linkWeight + link.traceScale * link.pushedTrace
  | .linkCount => link.linkCount
  | .linkTable => link.linkValue
  | .oneHot => 0
  | .portAccess => link.memory.accessClaim
  | .portWrite => writeTarget family link.memory.writeClaims params.protectionWeight
  | .portBounds => 0
  | .portOneHot => 0

/-- The hosted shape of a member. Only the family's first member, `LinkWeights`, sends the
family's fields.
`crates/binary-jolt-verifier/src/stages/reduce/ports/batch/carrier.rs::family_checks` -/
def MemberKind.shape (kind : MemberKind) : MemberShape :=
  ⟨kind.window geometry family, kind.degrees geometry family, kind.degrees_pos geometry family,
    if kind = .linkWeights then (fieldPlan geometry family).length else 0, false⟩

/-- A crossing member with its family, kind and target. -/
structure CrossingMember (geometry : Geometry) where
  /-- The family. -/
  family : StraddleFamily
  /-- The kind. -/
  kind : MemberKind
  /-- The member. -/
  member : Member geometry family (kind.window geometry family)
  /-- The claimed sum. -/
  target : F128

/-- **The crossing members of the batch** with their targets: the members of the occupied
families in key order, each family's in `kinds` order.
`crates/binary-jolt-verifier/src/stages/reduce/ports/batch/members.rs::family_members` -/
def crossingMembers (geometry : Geometry) (input : Input geometry) (draws : Draws geometry) :
    List (CrossingMember geometry) :=
  (occupiedFamilies geometry.ports).flatMap fun family =>
    (kinds family).map fun kind =>
      ⟨family, kind, kind.member geometry family input (parameters geometry draws family),
        kind.target geometry family input (parameters geometry draws family)⟩

/-- **The degree table of the crossing members**, in the order of `crossingMembers`.
`crates/binary-jolt-verifier/src/stages/reduce/ports/batch/members.rs::family_members` -/
def crossingShapes (geometry : Geometry) : List MemberShape :=
  (occupiedFamilies geometry.ports).flatMap fun family =>
    (kinds family).map fun kind => kind.shape geometry family

end BinaryJoltQed.Piop.Reduce.Ports.Epoch1
