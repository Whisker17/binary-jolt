import BinaryJoltQed.Protocol.Constraints.Witness
import BinaryJoltQed.Protocol.Constraints.Entries
import BinaryJoltQed.Protocol.Constraints.Lemmas
import BinaryJoltQed.Protocol.Constraints.Equations
import BinaryJoltQed.Protocol.Constraints.Bitness
import BinaryJoltQed.Protocol.Constraints.Encoding
import BinaryJoltQed.Protocol.Constraints.Indices
import BinaryJoltQed.Protocol.Constraints.RowEncoding

/-!
# Constraint entries as propositions

The ideal conditions on the committed table `bits : Fin T → Fin 256 → R` (cycle, column) and
the public data, one `Prop` each, using the definitions of `Protocol/Tables.lean`. The docstrings
relate these conditions to the Rust checks and table definitions. The batches, in wire order,
are `spartan.outer`,
`router.slots`, `router.cycles`, `memory.read`, `memory.value`,
`memory.bytecode` and `reduce.cycles`.

Conventions.
- **Boolean points.** Every entry is a statement at Boolean indices (cycles `Fin T`, bits
  `Fin 64`, addresses and digits as integers). The sum-checks reduce these statements to claims
  at random points; that reduction is not stated here.
- **What each entry keeps.** The virtual tables of `Protocol/Tables.lean` are polynomials in the
  committed entries. `PcSuccessor` and `InitialMemory` hold by the definitions of the virtual
  tables. The other entries are conditions on `bits`:
  one-hot selection (`ChunksOneHot`, `PositionSelected`, `RamWordSelected`,
  `BytecodeRowSelected`, `RegisterReads`, `RamAccess`), the register-zero invariant and write
  identity (`RegisterWrite`), boundary values (`EntryPc`, `OutputsAgree`), the packed lane rows
  and their routing (`LaneRowsHold`, `RoutedWitnessMatches`) and the commitment (`BitsBoolean`,
  `ColumnClaimsCorrect`). `FinalRowHalts` is a deterministic check on the public data only.
- **Lane rows on the Boolean table.** `Lane.Holds` and `Rv64i.laneWords` work on `BitVec 64`
  and `Bool`. `LaneRowsHold` and `RoutedWitnessMatches` therefore say that `bits` is the
  embedding of a Boolean table `boolBits` and state the lane relation on `laneWitness boolBits`,
  which evaluates the tables of `Protocol/Tables.lean` over `ZMod 2` and reads the results as bits.
  On Boolean inputs every table is in `{0, 1}` there, because $\mathbb{F}_2$ is closed under the
  sums and products that define the tables.
- **Route tensors.** `RoutedWitnessMatches` reads the lane route tensor of the layout and the
  lowest address, `Routes.laneRoute` (`Protocol/Routes.lean`, Rust `RouteTensors::lane`).

The files of `Protocol/Constraints/`: `Witness` (the lane witness), `Entries`, `Lemmas` (entries
that hold by definition and restatements), `Equations` (`ConstraintEquations` and `IdealTrace`),
and `Bitness`, `Encoding`, `Indices` and `RowEncoding` (facts about the lane witness).

`ConstraintEquations` groups the entries under batch names in wire order and gives the
commitment premise `BitsBoolean` its own field. The structure names organize the ideal
propositions. `IdealTrace` states four facts about a fixed committed table: one-hot chunks,
lane rows, output agreement and entry PC.
-/
