import BinaryJoltQed.Piop.Ports.Write

/-!
# The RAM history from authenticated increments

The RAM value check describes RAM before cycle $j$ as the initial RAM plus every increment of a
strictly earlier cycle: the native increment $\mathrm{RamRa}\cdot\mathrm{Store}\cdot\mathrm{Inc}$
and the port write shares $\mathrm{WA}_P$. Both kinds of increment are committed, so this history
is a function of authenticated data alone. Every port read is defined from it: the word a port
sees at lane $\ell$ is the history before the record's cycle at word $A_\pi + \ell$. No record
supplies an old word, so the history never depends on a value it is later used to check.

## Main definitions

* `Epoch1.history`: the strict-prefix scan of an initial RAM and a write table.
* `Epoch1.prefixWrite`: the XOR of the writes of the cycles before `j`.
* `Epoch1.cycleWrite`: the native increment plus the port increments of a cycle.
* `PortAccess.readBefore`, `PortAccess.readAfter`: the words a port reads before
  and after its record's cycle.

## Main results

`Piop/Ports/Proofs/History.lean` states the strict-prefix identities.
-/

namespace BinaryJoltQed.Piop.Ports.Epoch1

open Rv64i (Word)

/-- **The RAM history**: RAM before cycle `j`. It is `initial` before cycle 0, and before cycle
`j + 1` it is the RAM before `j` with the writes `write j` of cycle `j` XORed in. A write is
visible from the next cycle on.
`crates/binary-jolt-verifier/src/claims/val_evaluation.rs::RamValEvaluationSymbolic::output_expression`,
`crates/binary-jolt-prover/src/plane/replay.rs::ReplayEffects::apply` -/
def history (initial : Ram) (write : ℕ → Ram) : ℕ → Ram
  | 0 => initial
  | j + 1 => fun k => history initial write j k ^^^ write j k

/-- The XOR of the writes at word `k` of every cycle below `j`.
`crates/binary-jolt-verifier/src/claims/val_evaluation.rs::RamValEvaluationSymbolic::output_expression` -/
def prefixWrite (write : ℕ → Ram) (j k : ℕ) : Word :=
  (List.range j).foldl (fun sum cycle => sum ^^^ write cycle k) 0

/-- **The writes of one cycle**: the native increment of the cycle plus the port increment of
every committed record naming it. Aliased contributions at one word add.
`crates/binary-jolt-verifier/src/claims/val_evaluation.rs::RamValEvaluationSymbolic::with_port_writes`,
`crates/binary-jolt-prover/src/plane/replay.rs::ReplayEffects::apply` -/
def cycleWrite (native : ℕ → Ram) (records : List CommittedRecord) : ℕ → Ram :=
  fun j k => native j k ^^^ portWrite records j k

/-- **The word a port reads** at lane `lane`, from the RAM history `ram` before cycle `cycle`.
A port's input view and its old-word routes see this word.
`crates/binary-jolt-verifier/src/bitz/bridge/ports.rs::PortView::includes`,
`crates/binary-jolt-verifier/src/stages/reduce/ports/direction.rs::PortLowering::old_word` -/
def _root_.BinaryJoltQed.Piop.Ports.PortAccess.readBefore (ram : ℕ → Ram) (cycle : ℕ)
    (access : PortAccess) (lane : ℕ) : Word :=
  ram cycle (access.base + lane)

/-- The word a port's output view sees at lane `lane`: the word it reads plus its own increment.
This word is port-local. When another port or record of the same cycle writes the same word, it
differs from the history after the cycle.
`crates/binary-jolt-verifier/src/bitz/bridge/ports.rs::PortView::includes` -/
def _root_.BinaryJoltQed.Piop.Ports.PortAccess.readAfter (ram : ℕ → Ram) (cycle : ℕ)
    (access : PortAccess) (lane : ℕ) : Word :=
  access.readBefore ram cycle lane ^^^ access.increment lane

end BinaryJoltQed.Piop.Ports.Epoch1
