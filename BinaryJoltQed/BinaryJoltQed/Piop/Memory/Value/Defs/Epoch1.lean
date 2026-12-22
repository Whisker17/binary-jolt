import BinaryJoltQed.Piop.Memory.Value.Defs.Languages
import BinaryJoltQed.Piop.Memory.Read.Defs.Epoch1

/-!
# The epoch-1 port writes of the value evaluation

In epoch 1 the port write tables of the value evaluation are the write-address shares of the
writers' committed records: bit $z$ of the summed port write at word $k$ and cycle $j$
(`Read.Epoch1.writeBits`). The read batch opens the same tables at $r_4$, so the two batches read
one RAM history. The value identities are those of `Defs/Languages.lean` unchanged: a crossing
load adds no write and a crossing store adds its increments through $\mathrm{WA}_P$ only.

## Main definitions

* `ValueConfig.withRecords`: a value configuration whose port write tables come from committed
  records.
-/

noncomputable section

namespace BinaryJoltQed.Piop.Memory.Value

open Ports.Epoch1 (CommittedRecord)

/-- **The value configuration with committed port writes**: `config` with one port write table
per writer, each the write-address share of that writer's records.
`crates/binary-jolt-verifier/src/claims/val_evaluation.rs::RamValEvaluationSymbolic::with_port_writes` -/
def ValueConfig.withRecords (config : ValueConfig) (writers : ℕ)
    (writes : Fin writers → config.Oracle.Data → List CommittedRecord) : ValueConfig :=
  { config with
    portCount := writers
    portWrite := fun writer data k z j =>
      Read.Epoch1.writeBits (writes writer data) k.val z.val j.val }

end BinaryJoltQed.Piop.Memory.Value
