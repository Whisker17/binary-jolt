import BinaryJoltQed.Verifier.Commitment.Whir.Defs.Tables
import BinaryJoltQed.Verifier.Commitment.Interface

/-!
# Public trace schedule lookup

The verifier selects a trace schedule by parameter set and row exponent. Admission supplies
the set for the execution stream. The standalone reader recovers it from the commitment.
The lookup covers sets 1 through 6 and row exponents 1 through 32.

## Main definitions

* `publicTrace`: the schedule of a parameter set and a table geometry, if both are in range.

## Main results

This module states no theorems. `Commitment/Whir/Schedule.lean` proves that every schedule it
returns is valid.
-/

namespace BinaryJoltQed.Verifier.Whir

/-- The public trace schedule for `parameterSet` at the row exponent of `geometry`. The result
is `none` unless the set lies in 1 through 6 and the exponent in 1 through 32. The bounds
check comes first and makes both table indices valid.
`crates/binary-jolt-verifier/src/whir/params.rs::ParameterSet::trace`,
`crates/binary-jolt-verifier/src/whir/johnson.rs::Schedule::public_trace` -/
def publicTrace (parameterSet : UInt8) (geometry : BitsGeometry) : Option Schedule :=
  if hBounds : 1 ≤ parameterSet.toNat ∧ parameterSet.toNat ≤ 6 ∧
      1 ≤ geometry.logRows ∧ geometry.logRows ≤ 32 then
    some ((traceRows[parameterSet.toNat - 1]'(by omega))[geometry.logRows - 1]'(by omega))
  else none

end BinaryJoltQed.Verifier.Whir
