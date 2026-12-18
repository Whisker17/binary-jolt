import BinaryJoltQed.Piop.Memory.Bytecode.Defs.Configured

/-!
# The interface record around the bytecode read-address batch

Between batches, the statements live in an accumulating interface record
(`docs/reader-path.md`). Batch `memory.bytecode` reads the slot
point of `router.slots`, the cycle point and ten claims of `router.cycles`, the address and cycle
points and three claims of `memory.read`, and the cycle point and two claims of `memory.value`.
It adds the coefficients, the address point $a_{\mathrm{bc}}$ and the address claim
$z_{\mathrm{bc}}$.

The record keeps every earlier claim. Batch `reduce.cycles` reads seven of them that this batch
does not: `RamRa` of `memory.read` and of `memory.value`, `VariantBits`, $\mathrm{Pos}_0$,
$\mathrm{Pos}_1$ and `ShouldBranch` of `router.cycles`, and `Inc` of `memory.value`
(`crates/binary-jolt-verifier/src/stages/reduce/cycles/verify.rs::from_upstream`).
`updateOutput` keeps the whole record before this batch, so they pass through unchanged
(`UpdateOutputKeepsRecord`).

## Main definitions

* `RouterCycleClaims`, `ReadClaims`, `ValueClaims`: the claims that this batch reads, grouped by
  the batch that makes them.
* `UpstreamView`: where a record of type `Record` holds what this batch reads.
* `Addition`: what this batch adds to the record.
* `projectInput`, `updateOutput`: the projection from the record before this batch and the
  update to the record after it.
* `recordOutputLanguage`: the output language read on the record after this batch.
* `ConfiguredView`, `ConfiguredAddition`, `projectConfiguredInput`, `updateConfiguredOutput`: the
  same for `configuredProtocol`.

## Implementation notes

-- CHECK: `Iface` is not defined in Lean yet, so the record type is a parameter, and the
-- composition supplies `UpstreamView` as the projection of `Iface` after `memory.value`.
-/

noncomputable section

namespace BinaryJoltQed.Piop.Memory.Bytecode

open Interactive Interaction
open BinaryJoltQed.Protocol BinaryJoltQed.Verifier BinaryJoltQed.Verifier.Transcript

/-- The ten claims of `router.cycles` that this batch reads, at the slot point and $r_3$.
`crates/binary-jolt-verifier/src/stages/memory/bytecode/verify.rs::from_upstream` -/
structure RouterCycleClaims where
  /-- `Imm` (Variant router). -/
  imm : F128
  /-- `FallThroughPC` (Variant router). -/
  fallThroughPC : F128
  /-- `PCPlusImm` (Variant router). -/
  pcPlusImm : F128
  /-- `PC` (Variant router). -/
  pc : F128
  /-- `NextPC` (Variant router). -/
  nextPC : F128
  /-- `Variant` (Variant router). -/
  variant : F128
  /-- `ShiftKind` (Shift router). -/
  shiftKind : F128
  /-- `AccessKind` (Memory router). -/
  accessKind : F128
  /-- `KeyKind` (Compare router). -/
  keyKind : F128
  /-- `Branch` (Branch router). -/
  branch : F128

/-- The three register address claims of `memory.read`, at $(a_{\mathrm{reg}}, r_4)$. -/
structure ReadClaims where
  /-- `Rs1Ra`. -/
  rs1Ra : F128
  /-- `Rs2Ra`. -/
  rs2Ra : F128
  /-- `RdWa` of the read check. -/
  rdWaRead : F128

/-- The two claims of `memory.value`'s registers member, at $(a_{\mathrm{reg}}, r_5)$. -/
structure ValueClaims where
  /-- `RdWa` of the value evaluation. -/
  rdWaWrite : F128
  /-- `Store`. -/
  store : F128

/-- Where a record of type `Record`, the interface before this batch, holds what this batch
reads, field by field from the batch that produces it. -/
structure UpstreamView (admitted : Admitted) (Record : Type) where
  /-- The slot point $x$ of `router.slots`. -/
  slotPoint : Record → Fin 17 → F128
  /-- The cycle point $r_3$ of `router.cycles`. -/
  routerCyclePoint : Record → Fin admitted.logT → F128
  /-- The ten claims of `router.cycles`. -/
  routerCycleClaims : Record → RouterCycleClaims
  /-- The RAM address point $a_{\mathrm{ram}}$ of `memory.read`. -/
  addressPoint : Record → Fin admitted.logKRam → F128
  /-- The cycle point $r_4$ of `memory.read`. -/
  readCyclePoint : Record → Fin admitted.logT → F128
  /-- The three claims of `memory.read`. -/
  readClaims : Record → ReadClaims
  /-- The cycle point $r_5$ of `memory.value`. -/
  valueCyclePoint : Record → Fin admitted.logT → F128
  /-- The two claims of `memory.value`. -/
  valueClaims : Record → ValueClaims

/-- The input statement of batch `memory.bytecode`, read from the record before it.
`crates/binary-jolt-verifier/src/stages/memory/bytecode/verify.rs::from_upstream` -/
def projectInput {admitted : Admitted} {Record : Type} (view : UpstreamView admitted Record)
    (record : Record) : InputStatement admitted where
  points :=
    { x := view.slotPoint record
      aRam := view.addressPoint record
      r₃ := view.routerCyclePoint record
      r₄ := view.readCyclePoint record
      r₅ := view.valueCyclePoint record }
  claims :=
    { imm := (view.routerCycleClaims record).imm
      fallThroughPC := (view.routerCycleClaims record).fallThroughPC
      pcPlusImm := (view.routerCycleClaims record).pcPlusImm
      pc := (view.routerCycleClaims record).pc
      nextPC := (view.routerCycleClaims record).nextPC
      variant := (view.routerCycleClaims record).variant
      shiftKind := (view.routerCycleClaims record).shiftKind
      accessKind := (view.routerCycleClaims record).accessKind
      keyKind := (view.routerCycleClaims record).keyKind
      branch := (view.routerCycleClaims record).branch
      rs1Ra := (view.readClaims record).rs1Ra
      rs2Ra := (view.readClaims record).rs2Ra
      rdWaRead := (view.readClaims record).rdWaRead
      rdWaWrite := (view.valueClaims record).rdWaWrite
      store := (view.valueClaims record).store }

/-- What batch `memory.bytecode` adds to the record: the 17 coefficients, the address point
$a_{\mathrm{bc}}$ and the address claim $z_{\mathrm{bc}}$. The points are already in the record,
so they are not stored again. -/
structure Addition (admitted : Admitted) where
  /-- The 17 bytecode coefficients. -/
  coefficients : Fin 17 → F128
  /-- The address point $a_{\mathrm{bc}}$. -/
  aBc : Fin admitted.logKBytecode → F128
  /-- The address claim $z_{\mathrm{bc}}$. -/
  addressClaim : F128

/-- The record after batch `memory.bytecode`: the whole record before it, unchanged, with the
coefficients, address point and address claim of the output. The output's points are the
input's on every run of `protocol` (`ProtocolKeepsPoints`), so the record keeps its own. -/
def updateOutput {admitted : Admitted} {Record : Type} (record : Record)
    (output : OutputStatement admitted) : Record × Addition admitted :=
  (record, ⟨output.coefficients, output.aBc, output.addressClaim⟩)

/-- The output statement that a record after this batch holds: the points read through `view`
from the record before it, and the batch's addition. -/
def outputOfRecord {admitted : Admitted} {Record : Type} (view : UpstreamView admitted Record)
    (record : Record × Addition admitted) : OutputStatement admitted :=
  ⟨(projectInput view record.1).points, record.2.coefficients, record.2.aBc,
    record.2.addressClaim⟩

/-- `outputLanguage` read on the record after this batch through `outputOfRecord`. -/
def recordOutputLanguage {admitted : Admitted} {Record : Type}
    (view : UpstreamView admitted Record) :
    Set ((Record × Addition admitted) × (bitsOracle admitted).Data) :=
  {record | (outputOfRecord view record.1, record.2) ∈ outputLanguage admitted}

/-- Where a record holds what the configured batch reads: the base fields, and the two added
claims of `router.cycles`, each present exactly when its producer is (`AddedClaim`). -/
structure ConfiguredView (admitted : Admitted) (native : NativeConfiguration admitted)
    (occupancy : Occupancy) (Record : Type) extends UpstreamView admitted Record where
  /-- The `Advice` claim of `router.cycles` at $r_3$. -/
  adviceClaim : Record → AddedClaim (advicePresent native occupancy)
  /-- The first shared straddle cell of `router.cycles`. -/
  straddleValue : Record → AddedClaim occupancy.straddle

/-- What the configured batch adds to the record: as `Addition`, with the added coefficients after
the 17 native ones. -/
structure ConfiguredAddition (admitted : Admitted) (native : NativeConfiguration admitted)
    (occupancy : Occupancy) where
  /-- The 17 native coefficients and the added ones. -/
  coefficients : Fin (17 + addedDraws native occupancy) → F128
  /-- The address point $a_{\mathrm{bc}}$. -/
  aBc : Fin admitted.logKBytecode → F128
  /-- The address claim $z_{\mathrm{bc}}$. -/
  addressClaim : F128

/-- The input statement of the configured batch, read from the record before it. -/
def projectConfiguredInput {admitted : Admitted} {native : NativeConfiguration admitted}
    {occupancy : Occupancy} {Record : Type} (view : ConfiguredView admitted native occupancy Record)
    (record : Record) : ConfiguredInput admitted native occupancy :=
  ⟨projectInput view.toUpstreamView record, view.adviceClaim record, view.straddleValue record⟩

/-- The record after the configured batch: the whole record before it, with the configured
addition. -/
def updateConfiguredOutput {admitted : Admitted} {native : NativeConfiguration admitted}
    {occupancy : Occupancy} {Record : Type} (record : Record)
    (output : ConfiguredOutput admitted native occupancy) :
    Record × ConfiguredAddition admitted native occupancy :=
  (record, ⟨output.coefficients, output.aBc, output.addressClaim⟩)

end BinaryJoltQed.Piop.Memory.Bytecode
