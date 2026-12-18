import BinaryJoltQed.Piop.Router.Slots.Defs.Languages
import BinaryJoltQed.Protocol.Constraints.Lemmas
import BinaryJoltQed.Protocol.Constraints.Protection

/-!
# Residuals carried through the router slots batch

Five checks of later batches are polynomial identities whose variables include slot coordinates
of this batch (`docs/arklib-model/obligations.md`). Each is a residual polynomial in the 17 slot
coordinates and some further coordinates, computed from the witness table, that is the zero
polynomial exactly when a constraint of the machine model holds.

* The entry residual and the output residual index the 64 bits of a word by the slot
  coordinates $p = x[0:6]$. The output residual also has the RAM address coordinates.
* The protected-write residual $P(i, j)$ indexes the word bit $i$ by $p = x[0:6]$ and the cycle
  $j$ by further coordinates, which a later batch fixes to $r_3$.
* The mirror residual of the position chunk $\mathrm{Pos}_d$ indexes the chunk's three digit bits
  by the slot coordinates $x[6:9]$ for $d = 0$ and $x[9:12]$ for $d = 1$, the coordinates that
  the Shift and Compare routers read the digits from, and the cycle by further coordinates.

## Main definitions

* `bitSlot`, `posSlot`: the slots of the word-bit index and of the digits of $\mathrm{Pos}_d$.
* `tableResidual`, `tableValue`: the residual of a table and its value for distinct slots.
* `entryResidual`, `outputResidual`, `protectedWriteResidual`: the residuals of `EntryPc`,
  `OutputsAgree` and `ProtectedStoresKeep`.
* `posChunk`, `posMirrorResidual`: the batched mirror residual of the chunk $\mathrm{Pos}_d$,
  with its digit coordinates on the slots `posSlot d`.
* `DeferredResidualsVanish`, `DeferredResidualsVanishAt`: all five residuals are zero, and all
  five are zero once the slot coordinates are fixed to a slot point.
-/

noncomputable section

namespace BinaryJoltQed.Piop.Router.Slots

open MvPolynomial
open BinaryJoltQed.Verifier BinaryJoltQed.Verifier.Transcript

/-! ## Slots -/

/-- The slot of bit `h` of a word-bit index: the bit slots $0$ to $5$.
`crates/binary-jolt-verifier/src/public/routes.rs::RouterSlots::new` -/
def bitSlot (h : Fin 6) : Fin slotCount :=
  Fin.castLE (by decide) h

/-- The slot of bit `h` of digit `d` of the position chunk: slots $6$ to $8$ for
$\mathrm{Pos}_0$ and $9$ to $11$ for $\mathrm{Pos}_1$, after the bit slots and in digit order.
`crates/binary-jolt-verifier/src/public/routes.rs::RouterSlots::pos_start` -/
def posSlot (d : Fin 2) (h : Fin 3) : Fin slotCount :=
  ⟨6 + 3 * d.val + h.val, by unfold slotCount; omega⟩

/-! ## Residuals of tables -/

/-- The residual of the table `table`, whose first index is read on the slots `slot`
and whose second index is read on `m` further coordinates:
$\sum_{u, v} \mathrm{table}[u, v] \, \mathrm{eq}(u, X_{\mathrm{slot}}) \, \mathrm{eq}(v, Y)$.
When `slot` is injective, this polynomial is multilinear and vanishes identically exactly
when the table is zero. -/
def tableResidual {w m : ℕ} (slot : Fin w → Fin slotCount)
    (table : Fin (2 ^ w) → Fin (2 ^ m) → F128) : MvPolynomial (Fin slotCount ⊕ Fin m) F128 :=
  ∑ u, ∑ v, C (table u v) *
    rename (fun h => Sum.inl (slot h)) (eqPolynomial (Protocol.bits u : Fin w → F128)) *
      rename Sum.inr (eqPolynomial (Protocol.bits v : Fin m → F128))

/-- The multilinear extension of the table `table` at the point $(p, z)$:
$\sum_{u, v} \mathrm{table}[u, v] \, \mathrm{eq}(u, p) \, \mathrm{eq}(v, z)$. -/
def tableValue {w m : ℕ} (table : Fin (2 ^ w) → Fin (2 ^ m) → F128) (p : Fin w → F128)
    (z : Fin m → F128) : F128 :=
  ∑ u, ∑ v, table u v * eval p (eqPolynomial (Protocol.bits u : Fin w → F128)) *
    eval z (eqPolynomial (Protocol.bits v : Fin m → F128))

/-- The table of `EntryPc`: bit `i` of the fetched PC at cycle zero plus bit `i` of the entry
point. It has no second index. -/
def entryTable (admitted : Admitted) (bits : BitTable admitted) :
    Fin (2 ^ 6) → Fin (2 ^ 0) → F128 :=
  fun i _ => Protocol.Tables.pc admitted.widths (fieldTable bits) admitted.pub i
      ⟨0, Nat.two_pow_pos admitted.logT⟩ +
    Protocol.Tables.wordBit admitted.pub.entry i

/-- The table of `OutputsAgree`:
$\mathrm{IoMask}[k] (\mathrm{RamFinal}[k, i] + \mathrm{ValIo}[k, i])$ at word bit `i` and RAM
address `k`. -/
def outputTable (admitted : Admitted) (bits : BitTable admitted) :
    Fin (2 ^ 6) → Fin (2 ^ admitted.logKRam) → F128 :=
  fun i k => Protocol.Tables.ioMask admitted.widths admitted.pub k *
    (Protocol.Tables.ramFinal admitted.widths (fieldTable bits) admitted.pub k i +
      Protocol.Tables.valIo admitted.widths admitted.pub k i)

/-- The table of `ProtectedStoresKeep`, the protected-write residual $P(i, j)$:
$\bigl(\sum_k \mathrm{RamRa}[k, j] \, C[k]\bigr) \mathrm{Store}[j] \, \mathrm{Inc}[i, j]$ at word
bit `i` and cycle `j`, where $C$ is the protected mask of the admitted protected words. -/
def protectedWriteTable (admitted : Admitted) (bits : BitTable admitted) :
    Fin (2 ^ 6) → Fin (2 ^ admitted.logT) → F128 :=
  fun i j =>
    (∑ k, Protocol.Tables.ramRa admitted.widths (fieldTable bits) k j *
        Protocol.Tables.protectedMask admitted.protectedWords k) *
      Protocol.Tables.store admitted.widths (fieldTable bits) admitted.pub j *
        Protocol.Tables.incTable (fieldTable bits) i j

/-- The entry residual: `entryTable` with the word bit on the slots $p = x[0:6]$. -/
def entryResidual (admitted : Admitted) (bits : BitTable admitted) :
    MvPolynomial (Fin slotCount ⊕ Fin 0) F128 :=
  tableResidual bitSlot (entryTable admitted bits)

/-- The output residual: `outputTable` with the word bit on the slots $p = x[0:6]$ and the RAM
address on further coordinates. -/
def outputResidual (admitted : Admitted) (bits : BitTable admitted) :
    MvPolynomial (Fin slotCount ⊕ Fin admitted.logKRam) F128 :=
  tableResidual bitSlot (outputTable admitted bits)

/-- The protected-write residual: `protectedWriteTable` with the word bit on the slots
$p = x[0:6]$ and the cycle on further coordinates. -/
def protectedWriteResidual (admitted : Admitted) (bits : BitTable admitted) :
    MvPolynomial (Fin slotCount ⊕ Fin admitted.logT) F128 :=
  tableResidual bitSlot (protectedWriteTable admitted bits)

/-! ## Mirror residuals of the position chunks -/

/-- The index of the position chunk $\mathrm{Pos}_d$ in `Protocol.Layout.constraintChunks`: the two
position chunks come last, after the bytecode and RAM chunks. -/
def posChunk (widths : Protocol.Layout.ChunkWidths) (d : Fin 2) :
    Fin (Protocol.Layout.constraintChunks widths).length :=
  ⟨(Protocol.Layout.bytecodeChunks widths).length + (Protocol.Layout.ramChunks widths).length +
      d.val, by
    simp only [Protocol.Layout.constraintChunks, List.length_append, List.length_cons,
      List.length_nil]
    omega⟩

/-- The position chunk $\mathrm{Pos}_d$ has three digit bits. -/
theorem posChunk_width (widths : Protocol.Layout.ChunkWidths) (d : Fin 2) :
    ((Protocol.Layout.constraintChunks widths)[posChunk widths d]).2 = 3 := by
  fin_cases d <;>
    simp [posChunk, Protocol.Layout.constraintChunks, List.getElem_append_right, Nat.add_assoc]

/-- The mirror residual of the position chunk $\mathrm{Pos}_d$: the batched mirror residual
(`OneHotMirror.batchedResidual`) of the chunk's restored vectors (`mirrorFamily`), with the
digit coordinates on the slots `posSlot d` and the cycle on further coordinates. -/
def posMirrorResidual (admitted : Admitted) (bits : BitTable admitted) (d : Fin 2) :
    MvPolynomial (Fin slotCount ⊕ Fin admitted.logT) F128 :=
  rename (Sum.elim Sum.inr fun h => Sum.inl (posSlot d (Fin.cast (posChunk_width _ d) h)))
    (OneHotMirror.batchedResidual
      (Protocol.mirrorFamily admitted.widths (fieldTable bits) (posChunk admitted.widths d)))

/-! ## All five residuals -/

/-- All five residuals are the zero polynomial: the entry, output and protected-write residuals,
and the mirror residuals of both position chunks. -/
def DeferredResidualsVanish (admitted : Admitted) (bits : BitTable admitted) : Prop :=
  entryResidual admitted bits = 0 ∧ outputResidual admitted bits = 0 ∧
    protectedWriteResidual admitted bits = 0 ∧ ∀ d, posMirrorResidual admitted bits d = 0

/-- All five residuals are the zero polynomial once the slot coordinates are fixed to the slot
point `slotPoint` (`restrictSlots`). -/
def DeferredResidualsVanishAt (admitted : Admitted) (bits : BitTable admitted)
    (slotPoint : Fin slotCount → F128) : Prop :=
  restrictSlots (entryResidual admitted bits) slotPoint = 0 ∧
    restrictSlots (outputResidual admitted bits) slotPoint = 0 ∧
    restrictSlots (protectedWriteResidual admitted bits) slotPoint = 0 ∧
    ∀ d, restrictSlots (posMirrorResidual admitted bits d) slotPoint = 0

end BinaryJoltQed.Piop.Router.Slots
