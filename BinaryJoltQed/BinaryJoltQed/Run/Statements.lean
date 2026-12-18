import BinaryJoltQed.Run.Statements.Common
import BinaryJoltQed.Run.Statements.RV64I

/-!
# Whole runs: the statements

The whole-run theorems, stated as named propositions for later proof, one file per configuration
of the decode table plus one file for what every configuration shares. This module imports all of
them, so `import BinaryJoltQed.Run.Statements` brings every statement into scope.

* `Run/Statements/Common.lean`: the definitions that every configuration states the same way,
  namely the claimed row `columnRow` of the completeness statements.
* `Run/Statements/RV64I.lean`: the statements for the RV64I configuration. These are the bridge
  facts about `programOf`, soundness (`ExtractSound` under `SoundPremises`, `RunOfTraceRuns`),
  completeness (`HonestComplete`, `ExtractHonest` under `HonestPremises`) and the Sail lift
  (`SailExtractSound`).

Each further configuration, such as M or Zicclsm, gets its own file next to `RV64I.lean`
(`M.lean`, `Zicclsm.lean`) that follows its pattern and imports `Common.lean`.
-/
