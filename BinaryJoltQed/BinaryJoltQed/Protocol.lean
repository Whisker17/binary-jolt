import BinaryJoltQed.Protocol.Catalogue.Ids
import BinaryJoltQed.Protocol.Catalogue.Expr
import BinaryJoltQed.Protocol.Catalogue.Batches
import BinaryJoltQed.Protocol.Catalogue.Flow
import BinaryJoltQed.Protocol.Catalogue.Semantics
import BinaryJoltQed.Protocol.Catalogue.Scope
import BinaryJoltQed.Protocol.Tables
import BinaryJoltQed.Protocol.Routes
import BinaryJoltQed.Protocol.Routes.Correct
import BinaryJoltQed.Protocol.Bytecode
import BinaryJoltQed.Protocol.SheetReading
import BinaryJoltQed.Protocol.Constraints
import BinaryJoltQed.Protocol.Correspondence.SpartanOuter
import BinaryJoltQed.Protocol.Correspondence.SpartanRouting

/-!
# Protocol layer

The protocol layer: the polynomial and relation ids, the claim expressions of every base-path
sum-check, the claim flow between them, the succinct polynomials, the committed column map, the
tables and constraint equations, and the trusted semantics that ties generated ids to Lean
definitions. The layer spans five folders and two standalone files listed below.
`Protocol/Catalogue/` holds what the verifier runs: the generated ids (`Ids`), the base-path batches
with theorems about their rounds and windows (`Batches`), the claim expressions and the claim flow
(`Expr`, `Flow`), and the trusted semantics of every id with its scope guards (`Semantics`,
`Scope`). The generated `RegisteredOpenings` records the wire output IDs by base-path member
for `Exec.OpeningPoints`. `Protocol/Tables/` holds the tables as polynomials in the committed
table, among them the committed column map (`Layout`), the succinct polynomials (`Succinct`)
and the mirror lemma (`OneHotMirror`). `Protocol/Routes/` holds the lane route tensors built from the decode table and
the proof that they route the lane witness. `Protocol/Constraints/` holds the constraint entries and
facts about the lane witness: its decoded indices (`Indices`), the bitness of the tables on a
Boolean table (`Bitness`), the coefficient encoding of the lane rows over Rust's field (`Encoding`)
and the lane row of a stored source instruction (`RowEncoding`). `Protocol/Correspondence/` holds
the correspondence between the hand-written Spartan member and the lane relation
(`SpartanOuter`) and derives routed-witness matching and lane satisfaction from the
universal Spartan zero claim on a Boolean table with one-hot chunks and admitted source rows
over the GHASH field with $\theta=X$ (`SpartanRouting`).
`Protocol/Bytecode.lean` holds the packed bytecode sheet and its premise `RowsEncoded`, and `Protocol/SheetReading.lean` states row by
row the field formulas with which Rust computes the bytecode folds from the column evaluations of
the packed sheet at one point; Rust never reconstructs a row. The verifier evaluates the geometric PC and FT with the carry recurrence of
`crates/binary-jolt-verifier/src/public/bytecode.rs::BytecodeWeights::geometry`.
`Exec.pcLift_eq` relates the recurrence to the row definition. Rust's PC range check
`Bytecode::check_aperture` (`crates/binary-jolt-arith/src/bytecode/table.rs::check_aperture`) is
modelled: its alignment and no-wrap conditions are `PcRangeFits` (`Protocol/Tables/Public.lean`),
which `TrustedProgram.ofRows` checks. Every definition is a function of the trace exponent `logT`
and the chunk widths `widths`; the sample layouts at which the tests compare it with Rust live in
`Tests/Protocol/Samples.lean`. The protocol files name a particular layout in two places only:
`noChunks` in `Scope`, the layout with no read-address chunks at which the derived-id guards run
(`Guard.derivedChecks_layout` shows the result is the same at every layout), and the empty layout
`⟨[], []⟩` that `positionSelected_of_oneHot` passes to `laneParts` only to name the position, which
does not depend on the layout. `Ids` and `RegisteredOpenings` are generated. The remaining
modules described here are hand-written.

`Protocol/Catalogue/`: what the verifier runs.

* `Protocol/Catalogue/Ids.lean` (generated): the verifier's polynomial, relation, derived and
  challenge ids as Lean inductives, each constructor's base-path flag as `ctorTags`/`basePathTags`,
  and `basePath`, the 17 base-path sum-check members in wire order, counted by `basePath_length`.
* `Protocol/Catalogue/RegisteredOpenings.lean` (generated) records the output IDs that the
  base-path members register through
  `crates/jolt-verifier/src/stages/relations.rs::ConcreteSumcheck::wire_output_openings`.
  The generator checks that the inventory agrees at every sample geometry.
* `Protocol/Catalogue/Expr.lean`: claim expressions (sums of products of openings, challenges and
  derived values) and their evaluation, mirroring `jolt-claim-expr`.
* `Protocol/Catalogue/Batches.lean`: `batches logT widths`, the seven base-path batches with each
  member's rounds, offset, degree, input and output expressions, and aliased openings, and theorems
  about their rounds, degree caps and windows for all `logT` and `widths`.
* `Protocol/Catalogue/Flow.lean`: the claim flow computed from a batch list: which member produces
  each opening a later member consumes, and the five classes of openings at the ends of the flow
  (consumed openings that no member produces, produced aliased outputs, and the other outputs that
  no member consumes; `aliasesWellFormed` states that no member consumes an aliased output and that
  some member produces the canonical side of every alias).
* `Protocol/Catalogue/Semantics.lean`: the trusted bridge from generated ids to Lean meaning: each
  base-path polynomial id to its `Tables` definition as a `BooleanTable`, total values for
  derived ids and challenges in an `EvalContext`, and the checks that every id in a batch list
  is modelled. Its `EvalContext` carries three premises Rust checks or establishes: `encoded`,
  `pcRange` and `dims`.
* `Protocol/Catalogue/Scope.lean`: which derived ids and challenges the base path models, and guards
  that compare this classification, down to every nested router and cycle-weight payload,
  with the generated base-path tags; `Guard.derivedChecks_layout` shows that the result does
  not depend on the layout.

`Protocol/Tables.lean` and `Protocol/Tables/`: the tables the protocol reads, as polynomials in the
committed table.

* `Protocol/Tables/Layout.lean`: the committed column map (fixed columns, then RAM chunks, then
  bytecode chunks), `usedColumns`, `constraintChunks` and the `ramIndex` decoder.
* `Protocol/Tables/Succinct.lean`: computable `eq`, `lt`, `next`, `lift`, `chunkEval` and
  `mirrorTarget`, with their closed forms on Boolean points and the bridges to ArkLib's
  `eqTilde` and `OneHotMirror.target`.
* `Protocol/Tables/{Public,Committed,States,Lane,Decoding}.lean`, imported by
  `Protocol/Tables.lean`: the polynomial tables as ring expressions in the committed table:
  chunk entries, address products, fetched fields, register and RAM states, router folds and
  the lane factors, with the `regVal` recursion and the one-hot decoding agreement.
* `Protocol/Routes.lean`: the lane route tensor of a layout and lowest address
  (`Routes.laneRoute`), built from the decode table as Rust's route builder builds it for RV64I,
  and the fingerprint at which `Tests/Protocol/Routes.lean` compares it with Rust. The entry
  type `Routes.Entry` is in `Protocol/Routes/Entry.lean`, which has no imports, so that the
  runtime modules of `Exec/Defs/` can take route entries.

The public bytecode sheet.

* `Protocol/Bytecode.lean`: the packed public bytecode sheet `packedSheet` (Rust
  `Codec::encode` for `rv64i`), the premise `RowsEncoded` that the public rows are what Rust's
  codec admits (including the canonical `PCImm` of `RowsEncoded.target`), and the selector
  slot map behind the bytecode folds.
* `Protocol/SheetReading.lean`: the row fields that Rust's verifier rebuilds from the packed
  sheet columns (`from_columns`), as sum and product formulas over a ring of characteristic
  two, and the theorems that on `packedSheet` they return the column fields of the public rows
  at every row index under `RowsEncoded`. The verifier obtains the geometric PC and FT from
  `pcBase` using `Exec.pcLift`. For each row `k`, the two words are the base plus
  `4 * k` and the base plus `4 * k + 4`. Admission checks alignment and the PC range.

`Protocol/Constraints.lean` and `Protocol/Constraints/`: the constraint entries and facts about the
lane witness.

* `Protocol/Constraints/{Witness,Entries,Lemmas,Equations}.lean`: the lane witness of a Boolean
  table, the constraint entries as `Prop`s, the entries that hold by definition with
  `chunksOneHot_iff_mirrorResidual`, and `ConstraintEquations` grouped by batch with `IdealTrace`.
* `Protocol/Constraints/Indices.lean`: the bounds `Obligations.pos` and `Obligations.ramIndex` on
  the decoded position and RAM index of `laneParts`, which hold on every Boolean table. On one-hot
  chunks the decoded words are the digits and the index that the position and RAM address tables
  select. The RAM byte address of `Sources.fromParts` is $8k_j+d_0$ when $k_j<2^{61}$.
* `Protocol/Constraints/Bitness.lean`: the tables up to the routed witness (column reads, chunk
  entries, address products, fetched fields, register and RAM states and reads, the successor PC,
  the router sources and selectors) commute with a ring hom. Over a field of characteristic two,
  every Boolean-cube entry of these tables is 0 or 1 on the embedding of a Boolean table.
* `Protocol/Constraints/Encoding.lean`: over Rust's field with $\theta=X$, the lane row
  `Tables.laneResidual` of a table that holds the lane witness bits on the routed columns is
  `Lane.residual`. Under `RoutedWitnessMatches` the vanishing of the lane rows is therefore
  equivalent to `LaneRowsHold` and to the per-cycle `Lane.CycleRelation`.
* `Protocol/Constraints/RowEncoding.lean`: `StoresRow`, the public fields Rust stores for one source
  row, and the theorem that at a cycle whose one-hot bytecode chunks select a row storing
  `Rv64i.rowOf lowestAddress pc i`, `laneRow` is that row. Such a row satisfies the selector, kind
  indicator, branch and store clauses of `RowsEncoded.kinds`, the field `RowsEncoded.registers` and
  the field `RowsEncoded.target` at its index. Two gaps remain. No theorem builds `StoresRow` at
  each populated index of a source table, and none proves the `invalid` field, the immediate clauses
  of `kinds` or the `window` field of `RowsEncoded` for a source table. The `window` field needs a
  bound on the bytecode exponent `b`, such as $b\le28$ from `EvalContext.dims.bytecode`. Without
  one, $\mathrm{pc}_{\rm base}=0$, $b=32$ and a `SUCCESS` row at $k=3\cdot2^{30}$ give a target high
  word of 3, outside the codec window.

`Protocol/Correspondence/`: theorems relating the Spartan member to the ideal lane relation.

* `Protocol/Correspondence/SpartanOuter.lean`: the summand of the `spartan.outer` member
  (`Batches.spartanOuterMember`), read through `Semantics`, is $\mathrm{eq}(\tau,v)$ times the lane
  residual at each Boolean point $v$, and its sum over the cube is the multilinear extension of the
  lane residual at $\tau$. Over Rust's field with $\theta=X$ and under `RoutedWitnessMatches`, the
  sum is zero at every $\tau$ exactly when `LaneRowsHold`. The specification values of `az`,
  `bz` and `cz` are the multilinear extensions of `Tables.laneA`, `Tables.laneB` and `Tables.laneC` at
  $(\rho_1,r_1)$.
* `Protocol/Correspondence/SpartanRouting.lean`: a zero residual at row 1 excludes an invalid
  selected bytecode row. Routing on the selected valid rows yields `RoutedWitnessMatches`,
  and the Spartan correspondence then gives `LaneRowsHold`.
-/
