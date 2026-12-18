import BinaryJoltQed.Piop.WitnessOracle
import BinaryJoltQed.Protocol.Constraints.Protection
import BinaryJoltQed.Protocol.Constraints.Entries
import BinaryJoltQed.Spec.Defs.Admission
import BinaryJoltQed.Verifier.Stages.Memory.Read

/-!
# The tables of the memory read batch

The memory read batch (`memory.read`, paper batch 3) runs one Sum-check of $a + t$ rounds of
degree 3 over three members, with $a = \log K_{\rm ram}$ address variables first and
$t = \log T$ cycle variables after them, each group least significant bit first. This file gives
the three factor tables of each member as functions on the Boolean cube of $a + t$ variables,
and the multilinear extensions that the claims of the batch are about.

The members, with $j$ the cycle part and $k$ the address part of a Boolean point:
* **registers read checking**: $[k_{0:a-5} = 0] \cdot \mathrm{eq}(r_3, j)$, then
  $\gamma_1 \mathrm{Rs1Ra}(k_{\rm reg}, j) + \gamma_2 \mathrm{Rs2Ra}(k_{\rm reg}, j) +
  \gamma_3 \mathrm{RdWa}(k_{\rm reg}, j)$, then $\widetilde{\mathrm{RegVal}}(k_{\rm reg}, p, j)$,
  where $k_{\rm reg}$ is the top five address bits;
* **RAM read checking**: $\mathrm{eq}(r_3, j)$, then $\mathrm{RamRa}(k, j)$, then the protected
  state $\widetilde{\mathrm{RamVal}}(k, p, j) + \gamma_p C(k)\,\mathrm{Store}(j)\,
  \widetilde{\mathrm{Inc}}(p, j)$ (`Tables.protectedRamVal`);
* **RAM output check**: $\mathrm{eq}(\tau, k) \cdot [j = 0]$, then $\mathrm{IoMask}(k)$, then
  $\widetilde{\mathrm{RamFinal}}(k, p) + \widetilde{\mathrm{ValIo}}(k, p)$.

The indicators $[k_{0:a-5} = 0]$ and $[j = 0]$ place the registers member (5 + t rounds at
offset $a - 5$) and the output check (the first $a$ rounds) in the batch of $a + t$ rounds. Their
multilinear extensions at the round point are the scales $\prod_{j < a-5}(1 + (a_{\rm ram})_j)$
and $\prod_{i < t}(1 + (r_4)_i)$ of the executable verifier
(`Verifier.Stages.Memory.Read.registersScale`, `Verifier.Stages.Memory.Read.outputScale`).

## Main definitions

* `ReadConfig`, `ReadConfig.native`, `ReadConfig.ofAdmission`: the public rows, placement
  and protected words for a native or configured program.
* `ReadBits`, `readFieldTable`: the trace columns of the witness and their field values.
* `addressIndex`, `cycleIndex`, `registerIndex`: the parts of a Boolean point.
* `registersFactors`, `ramReadFactors`, `outputFactors`, `memberFactors`: the factor tables.
* `twoPartValue`, `threePartValue`: multilinear extensions of tables on two and three parts.
* `protectedResidual`: the protected-write residual $P[i, j]$.
* `ReadValues`: the seven values that the batch outputs, by name.
* `trueValues`: the seven true values at the round point.

## Main results

`ReadDimensionsOfAdmission` in `Statements` relates the placement to the public row domains.

## References

* `sections/04_piop.tex`, batch 3 ("register and RAM reads plus output check").
* `crates/binary-jolt-verifier/src/stages/memory/read/verify.rs::verify_stream`
-/

noncomputable section

namespace BinaryJoltQed.Piop.Memory.Read

open BinaryJoltQed.Protocol BinaryJoltQed.Verifier BinaryJoltQed.Verifier.Transcript
open BinaryJoltQed.Protocol.EvalContext (mleAt)

/-- **The public data of the memory read batch.** The placement fixes the widths
used to read addresses. The program rows determine the register selectors and store flag,
and the RAM rows give the initial state and public output. The protected intervals determine
the mask in the RAM read check.
`crates/binary-jolt-verifier/src/stages/memory/read/verify.rs::from_upstream` -/
structure ReadConfig where
  /-- The trace has $2^t$ cycles, where $t$ is the trace exponent. -/
  logT : ℕ
  /-- The chunk widths of the admitted placement. -/
  widths : Layout.ChunkWidths
  /-- The public program and RAM rows on the domains of the placement. -/
  pub : Tables.PublicRows (Tables.logKRam widths) (Tables.logKBytecode widths)
  /-- The intervals of protected RAM words. -/
  protectedWords : List (ℕ × ℕ)
  /-- Five address coordinates are needed to select a register. -/
  ramBound : 5 ≤ Tables.logKRam widths

/-- The number of RAM address coordinates. -/
abbrev ReadConfig.logKRam (config : ReadConfig) := Tables.logKRam config.widths

/-- The public data of the executable RV64I verifier. -/
@[reducible]
def ReadConfig.native (admitted : Admitted) : ReadConfig where
  logT := admitted.logT
  widths := admitted.widths
  pub := admitted.pub
  protectedWords := admitted.protectedWords
  ramBound := admitted.dims.ram.1

/-- The placement and the public rows use the same RAM and bytecode domains. The
placement may split either address into different chunks from the initial layout. -/
def ReadDimensionsAgree {registration : Spec.Registration} {logT : ℕ}
    (admitted : Spec.Admitted registration logT) : Prop :=
  Tables.logKRam admitted.widths = admitted.base.logKRam ∧
    Tables.logKBytecode admitted.widths = admitted.base.logKBytecode

/-- The public data of a configured program, including the rows of its M instructions.
`ReadDimensionsOfAdmission` supplies the equalities that let us use the public rows with
the chunk widths of the placement.
`crates/binary-jolt-verifier/src/statement.rs::CheckedInputs` -/
def ReadConfig.ofAdmission {registration : Spec.Registration} {logT : ℕ}
    (admitted : Spec.Admitted registration logT) (hDimensions : ReadDimensionsAgree admitted) :
    ReadConfig where
  logT := logT
  widths := admitted.widths
  pub := cast (congrArg₂ Tables.PublicRows hDimensions.1.symm hDimensions.2.symm) admitted.base.pub
  protectedWords := admitted.base.protectedWords
  ramBound := le_trans admitted.base.layout.1.ram.1 hDimensions.1.ge

/-- The 256 native trace bits of each cycle, extracted from the configured oracles. -/
abbrev ReadBits (config : ReadConfig) := Fin (2 ^ config.logT) → Fin 256 → Bool

/-- The trace bits as field elements, as in `Piop.fieldTable` for the native witness. -/
def readFieldTable {cycles : ℕ} (bits : Fin cycles → Fin 256 → Bool) :
    Fin cycles → Fin 256 → F128 :=
  fun cycle column => Tables.ofBool (bits cycle column)

/-- A Boolean point of the batch's cube: $a$ address coordinates, then $t$ cycle coordinates,
each group least significant bit first. -/
abbrev BooleanPoint (config : ReadConfig) := Fin (config.logKRam + config.logT) → Fin 2

/-- The RAM word index $k$ of a Boolean point, read from its first $a$ coordinates. -/
def addressIndex {config : ReadConfig} (point : BooleanPoint config) :
    Fin (2 ^ config.logKRam) :=
  finFunctionFinEquiv fun index => point (Fin.castAdd config.logT index)

/-- The cycle index $j$ of a Boolean point, read from its last $t$ coordinates. -/
def cycleIndex {config : ReadConfig} (point : BooleanPoint config) :
    Fin (2 ^ config.logT) :=
  finFunctionFinEquiv fun index => point (Fin.natAdd config.logKRam index)

/-- The register index $k_{\rm reg}$ of a Boolean point: the top five of its $a$ address
coordinates, $a \ge 5$ by admission. These are the coordinates $a_{\rm reg} = (a_{\rm ram})_{a-5:a}$ of
`Verifier.Stages.Memory.Read.Out.point`. -/
def registerIndex {config : ReadConfig} (point : BooleanPoint config) : Fin 32 :=
  finFunctionFinEquiv (n := 5) fun index =>
    point (Fin.castAdd config.logT
      (Fin.cast (Nat.sub_add_cancel config.ramBound) (Fin.natAdd (config.logKRam - 5) index)))

/-- The indicator that the low $a - 5$ address coordinates of a Boolean point are zero. Its
multilinear extension at the round point is the registers scale
$\prod_{j < a-5}(1 + (a_{\rm ram})_j)$ in characteristic two. -/
def lowAddressZero {config : ReadConfig} (point : BooleanPoint config) : F128 :=
  if ∀ index : Fin config.logKRam, index.val < config.logKRam - 5 →
      point (Fin.castAdd config.logT index) = 0 then 1 else 0

/-- The indicator that the $t$ cycle coordinates of a Boolean point are zero. Its multilinear
extension at the round point is the output scale $\prod_{i < t}(1 + (r_4)_i)$. -/
def cycleZero {config : ReadConfig} (point : BooleanPoint config) : F128 :=
  if ∀ index : Fin config.logT, point (Fin.natAdd config.logKRam index) = 0 then 1 else 0

/-- The multilinear extension $\sum_{i, j} \mathrm{eq}(x, i)\,\mathrm{eq}(y, j)\,f[i, j]$ of a
table on two parts at the point $(x, y)$, low part first, as `BooleanTable.ofTwo` reads it. -/
def twoPartValue {m n : ℕ} (x : Fin m → F128) (y : Fin n → F128)
    (f : Fin (2 ^ m) → Fin (2 ^ n) → F128) : F128 :=
  ∑ i, ∑ j, Protocol.eq x (Protocol.bits i) * Protocol.eq y (Protocol.bits j) * f i j

/-- The multilinear extension of a table on three parts at the point $(x, y, z)$, low part
first, as `BooleanTable.ofThree` reads it. -/
def threePartValue {m n l : ℕ} (x : Fin m → F128) (y : Fin n → F128) (z : Fin l → F128)
    (f : Fin (2 ^ m) → Fin (2 ^ n) → Fin (2 ^ l) → F128) : F128 :=
  ∑ i, ∑ j, ∑ k,
    Protocol.eq x (Protocol.bits i) * Protocol.eq y (Protocol.bits j) * Protocol.eq z (Protocol.bits k) *
      f i j k

section Factors

variable (config : ReadConfig) (bits : ReadBits config)

/-- The three factor tables of the registers read-checking member: the placement indicator
times $\mathrm{eq}(r_3, j)$, the read addresses combined by $\gamma$, and the register state at
the bit point $p$. Their product sums over the cube to
$\gamma_1 \widetilde{\mathrm{Rs1}}(p, r_3) + \gamma_2 \widetilde{\mathrm{Rs2}}(p, r_3) +
\gamma_3 \widetilde{\mathrm{RdPre}}(p, r_3)$.
`crates/binary-jolt-verifier/src/stages/memory/read/registers_read_checking.rs::derive_output_term` -/
def registersFactors (p : Fin 6 → F128) (r₃ : Fin config.logT → F128) (γ : Fin 3 → F128) :
    Fin 3 → BooleanPoint config → F128 :=
  let table := readFieldTable bits
  ![fun point => lowAddressZero point * Protocol.eq r₃ (Protocol.bits (cycleIndex point)),
    fun point =>
      γ 0 * Tables.rs1Ra config.widths table config.pub (registerIndex point) (cycleIndex point) +
      γ 1 * Tables.rs2Ra config.widths table config.pub (registerIndex point) (cycleIndex point) +
      γ 2 * Tables.rdWa config.widths table config.pub (registerIndex point) (cycleIndex point),
    fun point => mleAt p fun bit =>
      Tables.regVal config.widths table config.pub (registerIndex point) bit
        (cycleIndex point)]

/-- The three factor tables of the RAM read-checking member: $\mathrm{eq}(r_3, j)$, the RAM
address table, and the protected RAM state at the bit point $p$ with coefficient $\gamma_p$
(`Tables.protectedRamVal`). Their product sums over the cube to
$\widetilde{\mathrm{RamRead}}(p, r_3) + \gamma_p \widetilde P(p, r_3)$, with $P$ the
protected-write residual (`protectedResidual`).
`crates/binary-jolt-verifier/src/stages/memory/read/ram_read_checking.rs::derive_output_term` -/
def ramReadFactors (p : Fin 6 → F128) (r₃ : Fin config.logT → F128) (γp : F128) :
    Fin 3 → BooleanPoint config → F128 :=
  let table := readFieldTable bits
  ![fun point => Protocol.eq r₃ (Protocol.bits (cycleIndex point)),
    fun point => Tables.ramRa config.widths table (addressIndex point) (cycleIndex point),
    fun point => mleAt p fun bit =>
      Tables.protectedRamVal config.widths table config.pub config.protectedWords γp
        (addressIndex point) bit (cycleIndex point)]

/-- The three factor tables of the RAM output check: $\mathrm{eq}(\tau, k)$ times the placement
indicator, the I/O mask, and the final RAM plus the public I/O words at the bit point $p$. Their
product sums over the cube to $\sum_k \mathrm{eq}(\tau, k)\,\mathrm{IoMask}(k)
(\widetilde{\mathrm{RamFinal}}(k, p) + \widetilde{\mathrm{ValIo}}(k, p))$, which is zero when the
outputs agree.
`crates/binary-jolt-verifier/src/stages/memory/read/ram_output_check.rs::derive_output_term` -/
def outputFactors (p : Fin 6 → F128) (τ : Fin config.logKRam → F128) :
    Fin 3 → BooleanPoint config → F128 :=
  let table := readFieldTable bits
  ![fun point => Protocol.eq τ (Protocol.bits (addressIndex point)) * cycleZero point,
    fun point => Tables.ioMask config.widths config.pub (addressIndex point),
    fun point => mleAt p fun bit =>
      Tables.ramFinal config.widths table config.pub (addressIndex point) bit +
        Tables.valIo config.widths config.pub (addressIndex point) bit]

/-- The factor tables of the three members in batch order: registers read checking, RAM read
checking, RAM output check (`Verifier.Stages.Memory.Read.spec`). -/
def memberFactors (p : Fin 6 → F128) (r₃ : Fin config.logT → F128)
    (τ : Fin config.logKRam → F128) (γ : Fin 3 → F128) (γp : F128) :
    Fin 3 → Fin 3 → BooleanPoint config → F128 :=
  ![registersFactors config bits p r₃ γ, ramReadFactors config bits p r₃ γp,
    outputFactors config bits p τ]

/-- The protected-write residual $P[i, j] = (\sum_k \mathrm{RamRa}[k, j]\,C[k])\,
\mathrm{Store}[j]\,\mathrm{Inc}[i, j]$, with $C$ the protected-word mask of
`ReadConfig.protectedWords` (`Tables.protectedMask`). It vanishes at every Boolean point exactly
when `ProtectedStoresKeep` holds. The RAM read member carries it with the coefficient $\gamma_p$.
`crates/binary-jolt-kernels/src/ram/protection.rs::Protection::new` -/
def protectedResidual (bit : Fin 64) (cycle : Fin (2 ^ config.logT)) : F128 :=
  let table := readFieldTable bits
  (∑ k, Tables.ramRa config.widths table k cycle *
      Tables.protectedMask config.protectedWords k) *
    Tables.store config.widths table config.pub cycle * Tables.incTable table bit cycle

/-- The output residual at the bit point $p$:
$\mathrm{IoMask}(k)(\widetilde{\mathrm{RamFinal}}(k, p) + \widetilde{\mathrm{ValIo}}(k, p))$ for
the RAM word $k$. It vanishes at every word when the outputs agree (`OutputsAgree`). -/
def outputResidual (p : Fin 6 → F128) (k : Fin (2 ^ config.logKRam)) : F128 :=
  Tables.ioMask config.widths config.pub k *
    mleAt p fun bit =>
      Tables.ramFinal config.widths (readFieldTable bits) config.pub k bit +
        Tables.valIo config.widths config.pub k bit

end Factors

/-- The seven values that the memory read batch outputs, in wire order
(`Verifier.Stages.Memory.Read.Values`). -/
abbrev ReadValues := Verifier.Stages.Memory.Read.Values

/-- The top five coordinates $a_{\rm reg}$ of the address point $a_{\rm ram}$. -/
def registerPoint {config : ReadConfig} (aRam : Fin config.logKRam → F128) : Fin 5 → F128 :=
  fun index =>
    aRam (Fin.cast (Nat.sub_add_cancel config.ramBound) (Fin.natAdd (config.logKRam - 5) index))

/-- The true values of the seven openings for the witness table `bits`, the bit point $p$, the
protection coefficient $\gamma_p$ and the round point $(a_{\rm ram}, r_4)$:
`rs1Ra`, `rs2Ra` and `rdWa` at $(a_{\rm reg}, r_4)$, `registersVal` at $(a_{\rm reg}, p, r_4)$,
`ramRa` at $(a_{\rm ram}, r_4)$, `ramVal` (the protected state) at $(a_{\rm ram}, p, r_4)$ and
`ramFinal` at $(a_{\rm ram}, p)$. These are the honest prover's messages.
`crates/binary-jolt-verifier/src/stages/memory/read/verify.rs::Output` -/
def trueValues (config : ReadConfig) (bits : ReadBits config) (p : Fin 6 → F128) (γp : F128)
    (aRam : Fin config.logKRam → F128) (r₄ : Fin config.logT → F128) : ReadValues :=
  let table := readFieldTable bits
  let aReg := registerPoint aRam
  ⟨twoPartValue aReg r₄ (Tables.rs1Ra config.widths table config.pub),
    twoPartValue aReg r₄ (Tables.rs2Ra config.widths table config.pub),
    twoPartValue aReg r₄ (Tables.rdWa config.widths table config.pub),
    threePartValue aReg p r₄ (Tables.regVal config.widths table config.pub),
    twoPartValue aRam r₄ (Tables.ramRa config.widths table),
    threePartValue aRam p r₄
      (Tables.protectedRamVal config.widths table config.pub config.protectedWords γp),
    twoPartValue aRam p (Tables.ramFinal config.widths table config.pub)⟩

end BinaryJoltQed.Piop.Memory.Read
