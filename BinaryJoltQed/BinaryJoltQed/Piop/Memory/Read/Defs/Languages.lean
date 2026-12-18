import BinaryJoltQed.Piop.Memory.Read.Defs.Interface
import BinaryJoltQed.Protocol.Constraints.Lemmas

/-!
# Input and output languages of the memory read batch

The input language holds the claims that the memory read batch reduces: the four read claims of
`router.cycles` are the true values at $(p, r_3)$, and two deferred residuals vanish. The
protected-write residual $P$ vanishes at $(p, r_3)$ and the output residual vanishes at every RAM word
at the bit point $p$. The output language holds the seven values at their points.

The two residuals reach $(p, r_3)$ one coordinate at a time, as the earlier batches draw $p$ and
$r_3$. `ProtectionVanishesAfter` and `OutputsVanishAfter` say that a residual vanishes once some
coordinates are fixed, at every Boolean value of the others. Before any draw they are the machine
entries, and at the full point they are the residual fields of `InputHolds`.

The address rounds of the batch also bind the digit variables of the one-hot mirror residuals of
the RAM chunks, which `reduce.cycles` checks after restricting them to $r_3$.
`RamMirrorRestricted` and `RamMirrorPending` are these residuals before and after the batch.

## Main definitions

* `InputHolds`, `inputLanguage`: the true input claims.
* `outputLanguage`: the true output claims.
* `trueInputStatement`: the four read claims with their true values.
* `prefixPoint`, `ProtectionVanishesAfter`, `OutputsVanishAfter`: the residuals with some
  coordinates fixed.
* `IsRamChunk`, `ramAddressSlice`, `RamMirrorRestricted`, `RamMirrorPending`: the mirror
  residuals of the RAM chunks at $r_3$ and at the address point.
-/

noncomputable section

namespace BinaryJoltQed.Piop.Memory.Read

open BinaryJoltQed.Protocol BinaryJoltQed.Verifier BinaryJoltQed.Verifier.Transcript

/-- **The input claims of the memory read batch hold** for the input statement `claims` and the
witness table `bits`:
* the four read claims are the multilinear extensions of `Tables.rs1`, `Tables.rs2`,
  `Tables.rdPre` and `Tables.ramRead` at $(p, r_3)$;
* the protected-write residual $\widetilde P(p, r_3)$ vanishes (`protectedResidual`), the form
  of `ProtectedStoresKeep` after the draws of $p$ and $r_3$;
* the output residual vanishes at every RAM word at the bit point $p$ (`outputResidual`), the
  form of `OutputsAgree` after the draw of $p$. -/
structure InputHolds (admitted : Admitted) (claims : InputStatement admitted)
    (bits : BitTable admitted) : Prop where
  /-- $\mathrm{rs1} = \widetilde{\mathrm{Rs1}}(p, r_3)$. -/
  rs1 : claims.rs1Value =
    twoPartValue claims.p claims.r₃ (Tables.rs1 admitted.widths (fieldTable bits) admitted.pub)
  /-- $\mathrm{rs2} = \widetilde{\mathrm{Rs2}}(p, r_3)$. -/
  rs2 : claims.rs2Value =
    twoPartValue claims.p claims.r₃ (Tables.rs2 admitted.widths (fieldTable bits) admitted.pub)
  /-- $\mathrm{rdPre} = \widetilde{\mathrm{RdPre}}(p, r_3)$. -/
  rdPre : claims.rdPreValue =
    twoPartValue claims.p claims.r₃ (Tables.rdPre admitted.widths (fieldTable bits) admitted.pub)
  /-- $\mathrm{ramRead} = \widetilde{\mathrm{RamRead}}(p, r_3)$. -/
  ramRead : claims.ramReadValue =
    twoPartValue claims.p claims.r₃ (Tables.ramRead admitted.widths (fieldTable bits) admitted.pub)
  /-- $\widetilde P(p, r_3) = 0$. -/
  protectedWrites :
    twoPartValue claims.p claims.r₃ (protectedResidual (ReadConfig.native admitted) bits) = 0
  /-- $\mathrm{IoMask}(k)(\widetilde{\mathrm{RamFinal}}(k, p) + \widetilde{\mathrm{ValIo}}(k, p))
  = 0$ for every RAM word $k$. -/
  outputs : ∀ k, outputResidual (ReadConfig.native admitted) bits claims.p k = 0

/-- The true input claims of the memory read batch, as pairs of an input statement and the
attached witness table (`InputHolds`). -/
def inputLanguage (admitted : Admitted) : Set (InputStatement admitted × BitTable admitted) :=
  {claim | InputHolds admitted claim.1 claim.2}

/-- The true output claims of the memory read batch: the seven values are the true values of the
attached witness table at their points (`trueValues`): `rs1Ra`, `rs2Ra`, `rdWa` at
$(a_{\rm reg}, r_4)$, `registersVal` at $(a_{\rm reg}, p, r_4)$, `ramRa` at
$(a_{\rm ram}, r_4)$, `ramVal` with the protection term of $\gamma_p$ at
$(a_{\rm ram}, p, r_4)$, and `ramFinal` at $(a_{\rm ram}, p)$. -/
def outputLanguage (admitted : Admitted) : Set (OutputStatement admitted × BitTable admitted) :=
  {claim | claim.1.values =
    trueValues (ReadConfig.native admitted) claim.2 claim.1.p claim.1.γp claim.1.aRam claim.1.r₄}

/-- The four read claims at $(p, r_3)$ with their true values for the witness table `bits`. -/
def trueInputStatement (admitted : Admitted) (bits : BitTable admitted) (p : Fin 6 → F128)
    (r₃ : Fin admitted.logT → F128) : InputStatement admitted :=
  let table := fieldTable bits
  ⟨p, r₃, twoPartValue p r₃ (Tables.rs1 admitted.widths table admitted.pub),
    twoPartValue p r₃ (Tables.rs2 admitted.widths table admitted.pub),
    twoPartValue p r₃ (Tables.rdPre admitted.widths table admitted.pub),
    twoPartValue p r₃ (Tables.ramRead admitted.widths table admitted.pub)⟩

/-! ## Residuals with some coordinates fixed -/

/-- The point whose first `count` coordinates are `fixed` and whose other coordinates are the
Boolean values `rest`. The values of `rest` below `count` are ignored. -/
def prefixPoint {count length : ℕ} (fixed : Fin count → F128) (rest : Fin length → Fin 2) :
    Fin length → F128 :=
  fun index => if h : index.val < count then fixed ⟨index.val, h⟩ else ((rest index : ℕ) : F128)

/-- **The protected-write residual vanishes after the fixed coordinates.** With the first bit
coordinates fixed to `bitPrefix` and the first cycle coordinates fixed to `cyclePrefix`, the
multilinear extension of $P$ vanishes at every Boolean value of the other coordinates. With no
coordinate fixed it says that $P$ vanishes on the cube; with all fixed, that
$\widetilde P(p, r_3) = 0$. -/
def ProtectionVanishesAfter (admitted : Admitted) (bits : BitTable admitted) {bitCount cycleCount : ℕ}
    (bitPrefix : Fin bitCount → F128) (cyclePrefix : Fin cycleCount → F128) : Prop :=
  ∀ (bitRest : Fin 6 → Fin 2) (cycleRest : Fin admitted.logT → Fin 2),
    twoPartValue (prefixPoint bitPrefix bitRest) (prefixPoint cyclePrefix cycleRest)
      (protectedResidual (ReadConfig.native admitted) bits) = 0

/-- **The output residual vanishes after the fixed bit coordinates.** With the first bit
coordinates fixed to `bitPrefix`, the output residual vanishes at every RAM word and every
Boolean value of the other bit coordinates. -/
def OutputsVanishAfter (admitted : Admitted) (bits : BitTable admitted) {bitCount : ℕ}
    (bitPrefix : Fin bitCount → F128) : Prop :=
  ∀ (k : Fin (2 ^ admitted.logKRam)) (bitRest : Fin 6 → Fin 2),
    outputResidual (ReadConfig.native admitted) bits (prefixPoint bitPrefix bitRest) k = 0

/-! ## The mirror residuals of the RAM chunks -/

/-- The constraint chunk `chunk` is a RAM chunk: `Layout.constraintChunks` lists the bytecode
chunks, then the RAM chunks, then the position chunks. -/
def IsRamChunk (config : ReadConfig)
    (chunk : Fin (Layout.constraintChunks config.widths).length) : Prop :=
  config.widths.bytecode.length ≤ chunk.val ∧
    chunk.val < config.widths.bytecode.length + config.widths.ram.length

/-- The coordinates of the address point $a_{\rm ram}$ that a RAM chunk's digits occupy. RAM
chunk $i$ covers the address bits from $\sum_{i' < i} k_{i'}$ on, least significant first;
coordinates past $a$ read as zero, which `IsRamChunk` and $\sum_i k_i = a$ exclude. -/
def ramAddressSlice (config : ReadConfig)
    (chunk : Fin (Layout.constraintChunks config.widths).length)
    (aRam : Fin config.logKRam → F128) :
    Fin ((Layout.constraintChunks config.widths)[chunk]).2 → F128 :=
  fun digit =>
    let coordinate := (config.widths.ram.take (chunk.val - config.widths.bytecode.length)).sum +
      digit.val
    if h : coordinate < config.logKRam then aRam ⟨coordinate, h⟩ else 0

/-- **The mirror residuals of the selected chunks vanish at $r_3$**: the batched one-hot mirror
residual of each chunk in `selected` (`OneHotMirror.batchedResidual`), with its cycle variables
set to $r_3$, is the zero polynomial in the chunk's digit variables. This is the claim that
`reduce.cycles` reduces after it draws $r_3$, for the chunks whose digits this batch binds. -/
def RamMirrorRestricted (config : ReadConfig)
    (selected : List (Fin (Layout.constraintChunks config.widths).length))
    (r₃ : Fin config.logT → F128) (bits : ReadBits config) : Prop :=
  ∀ chunk ∈ selected,
    MvPolynomial.bind₁ (Sum.elim (fun cycle => MvPolynomial.C (r₃ cycle)) MvPolynomial.X)
      (OneHotMirror.batchedResidual (mirrorFamily config.widths (readFieldTable bits) chunk)) = 0

/-- **The mirror residuals of the selected chunks vanish at the address point**: the batched
mirror residual of each chunk in `selected` vanishes at $r_3$ and the chunk's slice of
$a_{\rm ram}$ (`ramAddressSlice`). This is the claim that the composer passes back to the mirror
check after this batch. -/
def RamMirrorPending (config : ReadConfig)
    (selected : List (Fin (Layout.constraintChunks config.widths).length))
    (r₃ : Fin config.logT → F128) (aRam : Fin config.logKRam → F128)
    (bits : ReadBits config) : Prop :=
  ∀ chunk ∈ selected,
    MvPolynomial.eval (Sum.elim r₃ (ramAddressSlice config chunk aRam))
      (OneHotMirror.batchedResidual (mirrorFamily config.widths (readFieldTable bits) chunk)) = 0

end BinaryJoltQed.Piop.Memory.Read
