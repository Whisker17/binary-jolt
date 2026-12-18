import BinaryJoltQed.Protocol.Catalogue.Semantics
import BinaryJoltQed.Piop.Hosted.Defs.Protocol
import BinaryJoltQed.Piop.WitnessOracle
import ArkLib.Data.MvPolynomial.Multilinear

/-!
# The committed table that the final cycle reduction reads

The final cycle reduction reads the committed table through its oracle. On RV64I the table is the
witness table `BitTable`, one row of 256 columns per cycle. Under mask 3 the table has
$P_C = 2^{\log P_C}$ committed sheets of 256 columns, of which the first $P_T = 2^{\log P_T}$ hold
the trace (`TableView`). Committed column $z$ = sheet $\cdot 256$ + column. The prover sends the
values of the $256 P_T$ trace columns at the final point, and the native members read them.
When $P_C > P_T$ the table *grows*: the family member then reads the growth sheets, which the
verifier cannot evaluate from the trace columns.

The hosted family member of the batch reads public data that the input statement and the
challenges fix: its tensor claims and their coefficients. A member of `Piop.Hosted` reads only the
data of the host's oracles, so the batch attaches that public data as a bundle without queries
(`contextBundle`, `attachContext`), which the verifier never queries.

## Main definitions

* `TableView`, `TableView.traceColumns`, `TableView.committedColumns`, `TableView.grows`: the
  committed table of a configuration as seen through the oracle data.
* `baseView`: the RV64I table, one sheet of 256 columns.
* `cycleMle`, `columnValuesAt`, `committedValuesAt`: multilinear extensions in the cycle
  variables.
* `contextBundle`, `attachContext`: public data as an oracle bundle without queries.

## Main statements

None.
-/

noncomputable section

namespace BinaryJoltQed.Piop.Reduce.Cycles

open Interactive
open BinaryJoltQed.Protocol (EvalContext)
open BinaryJoltQed.Verifier BinaryJoltQed.Verifier.Transcript

/-- **The committed table of a configuration**, read from the data of the oracle bundle `O`:
$2^{\log P_C}$ committed sheets of 256 columns, of which the first $2^{\log P_T}$ hold the trace.
`cells data j z` is the cell of cycle $j$ and committed column $z$.
`crates/binary-jolt-verifier/src/stages/reduce/cycles/family/hosted.rs::FamilyMember` -/
structure TableView (admitted : Admitted) (O : OracleBundle) where
  /-- $\log P_T$, the number of sheet bits of the trace. -/
  logTraceSheets : ℕ
  /-- $\log P_C$, the number of sheet bits of the committed table. -/
  logCommittedSheets : ℕ
  /-- The trace sheets are among the committed sheets; Rust rejects the opposite
  (`FamilyMember::draw`). -/
  trace_le : logTraceSheets ≤ logCommittedSheets
  /-- The committed cells, as field elements. -/
  cells : O.Data → Fin (2 ^ admitted.logT) → Fin (256 * 2 ^ logCommittedSheets) → F128

namespace TableView

variable {admitted : Admitted} {O : OracleBundle}

/-- $W_T = 256 P_T$, the number of trace columns, the length of the column vector $C$.
`crates/binary-jolt-verifier/src/stages/reduce/cycles/family/hosted.rs::FamilyMember::trace_columns` -/
def traceColumns (view : TableView admitted O) : ℕ := 256 * 2 ^ view.logTraceSheets

/-- $W_C = 256 P_C$, the number of committed columns.
`crates/binary-jolt-verifier/src/stages/reduce/cycles/family/hosted.rs::FamilyMember::committed_columns` -/
def committedColumns (view : TableView admitted O) : ℕ := 256 * 2 ^ view.logCommittedSheets

/-- The table grows when it has more committed sheets than trace sheets.
`crates/binary-jolt-verifier/src/stages/reduce/cycles/family/hosted.rs::FamilyMember::grows` -/
def grows (view : TableView admitted O) : Bool :=
  decide (view.logTraceSheets < view.logCommittedSheets)

/-- Trace column $y$ as a committed column: the trace sheets come first. -/
def traceColumn (view : TableView admitted O) (y : Fin view.traceColumns) :
    Fin (256 * 2 ^ view.logCommittedSheets) :=
  Fin.castLE (Nat.mul_le_mul_left 256 (Nat.pow_le_pow_right (by norm_num) view.trace_le)) y

/-- The trace row of cycle $j$: its $W_T$ trace columns. -/
def traceRow (view : TableView admitted O) (data : O.Data) (j : Fin (2 ^ admitted.logT)) :
    Fin view.traceColumns → F128 :=
  fun y => view.cells data j (view.traceColumn y)

end TableView

/-- The first 256 entries of a row of `width` columns, the columns of sheet 0, which hold the
RV64I layout; missing entries read as zero. -/
def sheetZero {width : ℕ} (row : Fin width → F128) : Fin 256 → F128 :=
  fun y => if hY : (y : ℕ) < width then row ⟨y, hY⟩ else 0

/-- **The RV64I table**: the witness table `BitTable` with one sheet, no growth. -/
def baseView (admitted : Admitted) : TableView admitted (bitsOracle admitted) where
  logTraceSheets := 0
  logCommittedSheets := 0
  trace_le := le_rfl
  cells bits j z := fieldTable bits j (Fin.cast (by norm_num) z)

/-- The multilinear extension of a cycle table in the $t$ cycle variables, least significant bit
first. -/
def cycleMle {logT : ℕ} (table : Fin (2 ^ logT) → F128) : MvPolynomial (Fin logT) F128 :=
  MvPolynomial.MLE' table

/-- The value of each trace column at the cycle point `r`:
$\mathrm{Bits}(y, r) = \sum_j \mathrm{eq}(r, j)\, \mathrm{Bits}(y, j)$. These are the honest
prover's column values $C$. -/
def columnValuesAt {admitted : Admitted} {O : OracleBundle} (view : TableView admitted O)
    (r : Fin admitted.logT → F128) (data : O.Data) : Fin view.traceColumns → F128 :=
  fun y => EvalContext.mleAt r fun j => view.traceRow data j y

/-- The value of each committed column at the cycle point `r`, growth sheets included. -/
def committedValuesAt {admitted : Admitted} {O : OracleBundle} (view : TableView admitted O)
    (r : Fin admitted.logT → F128) (data : O.Data) :
    Fin (256 * 2 ^ view.logCommittedSheets) → F128 :=
  fun z => EvalContext.mleAt r fun j => view.cells data j z

/-- Public data of type `Context` as an oracle bundle without queries. The verifier never
queries it; a hosted member reads it as part of the host's oracle data. -/
@[reducible]
def contextBundle (Context : Type) : OracleBundle where
  Query := Empty
  spec := fun query => query.elim
  Data := Context
  answer _ := ⟨fun query => query.elim⟩

/-- The oracles `O` with the public data `context` attached: the data is paired with `context`,
and every query of `O` is forwarded unchanged. -/
def attachContext (O : OracleBundle) {Context : Type} (context : Context) :
    OracleMap O (O.sum (contextBundle Context)) where
  f data := (data, context)
  impl := ⟨fun
    | .inl query => liftM (O.spec.query query)
    | .inr query => query.elim⟩
  law _ query := by
    cases query with
    | inl _ => rfl
    | inr query => exact query.elim

end BinaryJoltQed.Piop.Reduce.Cycles
