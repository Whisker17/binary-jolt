import BinaryJoltQed.Piop.Openings.Defs.ProtocolSpec

/-!
# Queries to the configured witness table

The final cycle reduction reads the committed cells through a `TableView`. The opening needs
one more operation on the same oracle bundle, a query at a column and cycle point.

## Main definitions

* `ColumnAccess`, `ColumnAccess.bitsAt`: the query and how the verifier makes it.
* `ColumnAccess.Agrees`: the answer is the multilinear extension of the committed cells.
* `baseAccess`: the query to the RV64I witness oracle.

## Main results

None. The opening statements use `ColumnAccess.Agrees` for configured tables.
-/

noncomputable section

namespace BinaryJoltQed.Piop.Openings

open Interactive
open BinaryJoltQed.Protocol (EvalContext)
open BinaryJoltQed.Verifier BinaryJoltQed.Verifier.Transcript
open Reduce.Cycles (TableView baseView committedValuesAt)

variable {admitted : Admitted} {O : OracleBundle} {view : TableView admitted O}

/-- The committed column selected by a Boolean vertex of the column and sheet cube.
The low eight bits select the column within its sheet. -/
def committedColumn (view : TableView admitted O) (vertex : Fin (2 ^ columnRounds view)) :
    Fin view.committedColumns :=
  Fin.cast (by simp [columnRounds, TableView.committedColumns, pow_add]) vertex

/-- A query to the witness table in the bundle of the final cycle reduction. The bundle may
also contain an auxiliary oracle, so the query must select the witness table. -/
structure ColumnAccess (view : TableView admitted O) where
  /-- The query at a column and sheet point and the final cycle point. -/
  query : (Fin (columnRounds view) → F128) → (Fin admitted.logT → F128) → O.Query
  /-- The field element returned by the selected oracle. -/
  read : ∀ query, O.spec query → F128

/-- The oracle answers every query with the multilinear extension of the cells that
`reduceCycles` reads, first in the cycle variables and then in the column and sheet variables. -/
def ColumnAccess.Agrees (access : ColumnAccess view) : Prop :=
  ∀ (data : O.Data) (columnPoint : Fin (columnRounds view) → F128)
      (cyclePoint : Fin admitted.logT → F128),
    let query := access.query columnPoint cyclePoint
    access.read query (O.answer data query) =
      EvalContext.mleAt columnPoint (fun vertex =>
        committedValuesAt view cyclePoint data (committedColumn view vertex))

/-- The verifier makes one query through the handle `table`. At the column Sum-check endpoint
this query gives the value that Rust reconstructs from the 128 partial openings.
`crates/binary-jolt-verifier/src/stages/reduce/cycles/columns.rs::bits_at` -/
def ColumnAccess.bitsAt (access : ColumnAccess view) {scope : Choreo.OracleScope}
    (table : OracleMap scope.bundle O) (columnPoint : Fin (columnRounds view) → F128)
    (cyclePoint : Fin admitted.logT → F128) : Choreo.VerifierComp scope F128 :=
  let query := access.query columnPoint cyclePoint
  .queryThen (o := ⟨O.Data, O.toInterface⟩) table query fun answer =>
    .pure (access.read query answer)

/-- The RV64I oracle takes the column point and the cycle point in that order and returns
the field element directly. -/
def baseAccess (admitted : Admitted) : ColumnAccess (baseView admitted) where
  query columnPoint cyclePoint := (columnPoint, cyclePoint)
  read _ answer := answer

end BinaryJoltQed.Piop.Openings
