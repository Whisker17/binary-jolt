import BinaryJoltQed.Run.State
import BinaryJoltQed.Run.Extract
import BinaryJoltQed.Run.Statements
import BinaryJoltQed.Run.Sound.Sound
import BinaryJoltQed.Run.Sail.Lift
import BinaryJoltQed.Run.Protection
import BinaryJoltQed.Run.Sail.Protected
import BinaryJoltQed.Run.Sail.ProtectedLift
import BinaryJoltQed.Run.Sail.Source
import BinaryJoltQed.Run.Complete
import BinaryJoltQed.Run.Complete.Protected
import BinaryJoltQed.Run.Bridge.Rows
import BinaryJoltQed.Run.Bridge.Program

/-!
# Whole runs

The whole-run layer: from the public rows and a committed table to a machine run, and back. Three
files hold the definitions and statements, and the proofs sit under `Run/Sound/`, `Run/Sail/`,
`Run/Complete/` and `Run/Bridge/`; this module imports all of them. `Run/State.lean` holds what the
public rows fix: `initialState` (whose RAM is `PublicRows.initialRam`), `windowOf`, `haltInstr`,
`OutputsMatch`, the program-row relations `ListsProgram`, `ProgramRows` and `SourceRows`, and
`programOf`, which decodes the valid public rows to a `Program` that agrees with them in both
directions (`ListsProgram` and `ProgramRows`) under `PcRangeFits` and `SourceRows`.
`Run/Extract.lean` defines the trace extractor `extract`, which applies the authenticated update
`Rv64i.post`, made total as `postTotal` (its fallback branch is never taken on a table's decoded
rows), cycle by cycle to the lane row and source parts read from a committed table, and the honest
table of a run (`honestRow`, `honestRows`, `honestTable`, `honestBits`). `Run/Statements.lean`
states the whole-run theorems, each as a `def … : Prop`: soundness (`ExtractSound` under
`SoundPremises` and a RAM window aligned to 8 bytes that does not wrap, and `RunOfTraceRuns`, which
assumes `TraceRuns`), completeness (`HonestComplete`, `ExtractHonest`) under `HonestPremises`, the
Sail lift (`SailExtractSound`, which assumes the same premises and window, a Sail state that
`Represents` the extracted initial state and `StoresRefine`), and the bridge facts about `programOf`
(`DecodeRowSound`, `DecodeRowComplete`, `StoredRowOf`, `ProgramOfAligned`, and `ProgramOfEncodes`,
which assumes `PublicRows.PcRangeFits` and `SourceRows`). `Run/Sound/` proves `ExtractSound`
(`extract_sound`) and `RunOfTraceRuns` (`runOfTraceRuns`), `Run/Sail/` proves `SailExtractSound`
(`sailExtractSound`). For a source program, `Run/Sail/Source.lean` proves
`sailExtractSound_of_source` from its lowering to the public rows, the image bytes at each
listed PC, and the stated constraints on the trace, initial state and stores.
`Run/Sail/Protected.lean` derives `StoresRefine` from `ProtectionPremises`, and
`Run/Sail/ProtectedLift.lean` proves `SailExtractSoundProtected` with those premises.
`Run/Complete/Protected.lean` proves `HonestCompleteProtected` for runs that keep protected words.
`Run/Complete/` proves `ExtractHonest` (`extractHonest`) and `HonestComplete`
(`honestComplete`), `Run/Bridge/Rows.lean` proves the row-codec bridge facts `DecodeRowSound`
(`decodeRow_sound`), `DecodeRowComplete` (`decodeRow_complete`) and `StoredRowOf` (`storedRow_of`),
and `Run/Bridge/Program.lean` proves `ProgramOfAligned` (`programOf_aligned`) and `ProgramOfEncodes`
(`programOf_encodes`), the latter from the row-codec facts (`programOfEncodes_of_codec`).
-/
