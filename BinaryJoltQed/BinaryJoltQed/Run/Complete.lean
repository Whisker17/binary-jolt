import BinaryJoltQed.Run.Complete.Decode
import BinaryJoltQed.Run.Complete.Step
import BinaryJoltQed.Run.Complete.Trace
import BinaryJoltQed.Run.Complete.Cycle
import BinaryJoltQed.Run.Complete.History
import BinaryJoltQed.Run.Complete.Entries
import BinaryJoltQed.Run.Complete.Transfer

/-!
# Completeness of whole RV64I runs

`ExtractHonest` (`extractHonest`) and `HonestComplete` (`honestComplete`) in `Run/Statements.lean`
give whole-run completeness for RV64I. Both assume `HonestPremises`. The program must list no M
instruction (`admits : prog.Admits false`), even at an unreachable PC or with destination `x0`.
The layout must fit in one sheet, the PC range must fit (`PublicRows.PcRangeFits`), and every
listed instruction must have a row (`ProgramRows`). The run of $2^{\mathit{logT}}$ cycles from
`initialState` must end at the selected halt with the declared final PC and public outputs.
`HonestComplete` follows from `RoutedWitnessMatches` on honest tables (`honestComplete_of_routes`),
over $\mathbb{F}_2$ alone (`honestComplete_of_routes_two`), and
`Protocol.Routes.routedWitnessMatches_of_rows` proves it there.

* `Run/Complete/Decode.lean`: the honest committed row `committedRow` encodes its source parts
  and bytecode row on separated one-hot chunks, so `laneParts` and `Layout.bytecodeIndex` read
  them back (`laneParts_committedRow`, `bytecodeIndex_committedRow`).
* `Run/Complete/Step.lean`: `honestCycle_spec`, the honest witness of one machine step and the
  facts about it that completeness uses (`HonestStep`).
* `Run/Complete/Trace.lean`: the honest table cycle by cycle (`honestCycle_row`,
  `honestTable_cycle`, `nextPc_honest`, `cycleState_honest`) and
  `extractHonest : ExtractHonest`.
* `Run/Complete/Cycle.lean`: `CycleFacts`, the facts of one honest cycle, and what the fetched
  and committed tables read there over any ring of characteristic two.
* `Run/Complete/History.lean`: the register and RAM histories `Sound.regAt` and `Sound.ramAt`
  of the honest table are those of the run (`regAt_honest`, `ramAt_honest`, and on the tables
  `regVal_honest`, `ramVal_honest`, `ramFinal_honest`), and `laneBase_honest`.
* `Run/Complete/Entries.lean`: every constraint entry other than `RoutedWitnessMatches` on the
  honest table, and `honestComplete_of_routes`.
* `Run/Complete/Transfer.lean`: `RoutedWitnessMatches` over $\mathbb{F}_2$ gives it over every
  field of characteristic two (`routedWitnessMatchesWith_embed`), `honestComplete_of_routes_two`,
  `honestComplete_of_rows` and `honestComplete : HonestComplete`.
-/
