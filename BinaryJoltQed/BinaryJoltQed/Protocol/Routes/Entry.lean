/-!
# Route entries

The entry type of the lane route tensors, in its own module with no imports. `Protocol/Routes.lean`
builds the canonical entry lists from the decode table, and imports Mathlib through the tables;
the runtime router functions of `Exec/Defs/Routers.lean` take the entries as a parameter and
import only this module.
-/

namespace BinaryJoltQed.Protocol.Routes

/-- A route entry: source index `source` under selector index `selector` into lane column
`column` (Rust `RouteEntry`). -/
structure Entry where
  column : Nat
  source : Nat
  selector : Nat
  deriving DecidableEq, Repr

end BinaryJoltQed.Protocol.Routes
