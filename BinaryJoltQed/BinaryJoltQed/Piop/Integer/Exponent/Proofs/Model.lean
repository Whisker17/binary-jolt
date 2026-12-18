import BinaryJoltQed.Piop.Integer.Exponent.Proofs.Arithmetic

/-!
# A common forest for Boolean bits and physical advice reads

The same product forest describes Boolean bits and advice reads because the two interpretations
differ only at the original level.
-/

namespace BinaryJoltQed.Piop.Integer.ExponentModel

open BF128Ghash

variable {inputLogBits : ℕ} (schedule : ExponentSchedule inputLogBits) {prime : ℕ}
  (point : Fin inputLogBits → ZMod prime) (table : ℕ → ℕ → ConcreteBF128Ghash)

/-! ### The padded forest -/

/-- A leaf reads one field entry on active rows and equals one elsewhere. -/
def leafValue (slot row column : ℕ) : ConcreteBF128Ghash :=
  if slot % 2 = 0 then
    if slot / 2 ≤ schedule.nonterminalCount ∧ row < 2 ^ schedule.logRows (slot / 2) then
      1 + (schedule.rowBase point (slot / 2) row + 1) *
        (table (slot / 2) (row + 2 ^ schedule.logRows (slot / 2) *
          (column % 2 ^ schedule.columnLog (slot / 2))))
    else 1
  else if slot / 2 < schedule.nonterminalCount ∧ row < 2 ^ partialRowLog then
    1 + (partialBase row + 1) *
      (table (slot / 2 + 1) (row + 2 ^ partialRowLog *
        (column % 2 ^ schedule.columnLog (slot / 2))))
  else 1

/-- Each internal node multiplies its four children. -/
def forestValue : ℕ → ℕ → ℕ → ℕ → ConcreteBF128Ghash
  | 0, column, row, slot => leafValue schedule point table slot row column
  | height + 1, column, row, slot =>
    ∏ child : Fin 4, forestValue height column (4 * row + child) slot

/-- Pack the nodes at a fixed depth in column, row and slot order. -/
def nodeTable (depth : ℕ) (index : Fin (2 ^ schedule.parentVars depth)) : ConcreteBF128Ghash :=
  forestValue schedule point table (schedule.layerCount - depth)
    (index.val % 2 ^ schedule.maxColumnLog)
    (index.val / 2 ^ schedule.maxColumnLog % 2 ^ (2 * depth))
    (index.val / 2 ^ (schedule.maxColumnLog + 2 * depth))

/-- Read one child of every parent before applying the selector. -/
def childTable (layer : ℕ) (child : Fin 4) (index : Fin (2 ^ schedule.parentVars layer)) :
    ConcreteBF128Ghash :=
  forestValue schedule point table (schedule.layerCount - layer - 1)
    (index.val % 2 ^ schedule.maxColumnLog)
    (4 * (index.val / 2 ^ schedule.maxColumnLog % 2 ^ (2 * layer)) + child)
    (index.val / 2 ^ (schedule.maxColumnLog + 2 * layer))

/-- Interpolate the active rectangle of a slot at the leaf point. -/
def honestLeafValue (leafPoint : Fin (schedule.parentVars schedule.layerCount) → ConcreteBF128Ghash)
    (slot : ℕ) : ConcreteBF128Ghash :=
  ∑ row ∈ Finset.range (2 ^ schedule.leafRowLog slot),
    ∑ column ∈ Finset.range (2 ^ schedule.leafColumnLog slot),
      cubeWeight (schedule.leafRows leafPoint (schedule.leafRowLog slot)) row *
        cubeWeight (schedule.leafColumns leafPoint (schedule.leafColumnLog slot)) column *
          leafValue schedule point table slot row column

/-- The difference of the two parity claims for one column. -/
def parity (v : Fin (2 ^ schedule.columnLog schedule.terminal) → Word) (l j : ℕ) :
    ConcreteBF128Ghash :=
  (∑ i ∈ Finset.range (2 ^ schedule.logRows l),
    schedule.rowParity point l i * table l (i + 2 ^ schedule.logRows l * j)) +
  if l < schedule.nonterminalCount then table (l + 1) (2 ^ partialRowLog * j)
  else pointAt (fun k => bitValue ((v k).val % 2 = 1)) j

/-- The parity discrepancies vanish at the column coordinates of the leaf point. -/
def ParityAt (v : Fin (2 ^ schedule.columnLog schedule.terminal) → Word)
    (x : Fin (schedule.parentVars schedule.layerCount) → ConcreteBF128Ghash) : Prop :=
  ∀ l ≤ schedule.nonterminalCount, (∑ j ∈ Finset.range (2 ^ schedule.columnLog l),
    cubeWeight (schedule.leafColumns x (schedule.columnLog l)) j *
      parity schedule point table v l j) = 0

variable (b : ℕ → ℕ → Bool)

/-- Boolean entries recover the protocol's forest at every height. -/
theorem forestValue_bits (h c r k : ℕ) :
    forestValue schedule point (fun l i => bitValue (b l i)) h c r k =
      schedule.forestValue point b h c r k := by
  induction h generalizing r with
  | zero => rw [forestValue, ExponentSchedule.forestValue]; rfl
  | succ h ih => rw [forestValue, ExponentSchedule.forestValue]; simp_rw [ih]

/-- On bits the parent table is the prover's table. -/
theorem nodeTable_bits (depth : ℕ) :
    nodeTable schedule point (fun l i => bitValue (b l i)) depth =
      schedule.nodeTable point b depth := by
  funext i
  exact forestValue_bits schedule point b _ _ _ _

/-- On bits each child table is the prover's table. -/
theorem childTable_bits (depth : ℕ) (child : Fin 4) :
    childTable schedule point (fun l i => bitValue (b l i)) depth child =
      schedule.childTable point b depth child := by
  funext i
  exact forestValue_bits schedule point b _ _ _ _

/-- On bits the leaf evaluation is the prover's opening. -/
theorem honestLeafValue_bits (x : Fin (schedule.parentVars schedule.layerCount) → ConcreteBF128Ghash) :
    honestLeafValue schedule point (fun l i => bitValue (b l i)) x =
      schedule.honestLeafValue point b x := rfl

variable (s : LeafSources) (sch : ExponentSchedule s.system.logBits)
  (a : Option (AdvicePlacement s))

/-- Physical reads affect only the original level. All partials are Boolean. -/
noncomputable def entries (d : (exponentOracles s sch).Data) (l i : ℕ) : ConcreteBF128Ghash :=
  match a with
  | none => bitValue (frontTables s sch d l i)
  | some placement =>
    if l = 0 then placement.logicalEntry (configuredData s sch sch.hasAuxiliary d) i
    else bitValue (frontTables s sch d l i)

/-- Interpret pending claims using the same reads as the input query. -/
def outputLanguage : Set (ExponentClaims s sch × (exponentOracles s sch).Data) :=
  match a with
  | none => exponentClaimsLanguage s sch
  | some placement => placement.outputLanguage sch

end BinaryJoltQed.Piop.Integer.ExponentModel
