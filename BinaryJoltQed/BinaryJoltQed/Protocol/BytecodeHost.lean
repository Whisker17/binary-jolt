import BinaryJoltQed.Protocol.Catalogue.Batches

/-!
# The fixed Bytecode host

The memory driver appends record and port reductions to the native address member in
`memory.bytecode` (`crates/binary-jolt-verifier/src/verifier/memory/stream.rs::verify`,
`crates/binary-jolt-verifier/src/verifier/memory.rs::BytecodeHosts::members`).
The same order determines the input claims, batching coefficients and output blocks.
This module models placement given the member degrees. The family relations themselves
remain abstract. The public RV64I verifier uses the empty list of additional members.
-/

namespace BinaryJoltQed.Protocol

/-- Each group preserves the order of its own members, including scalar records. -/
structure BytecodeHost (α : Type) where
  keccak : List α := []
  integer : List α := []
  binary : List α := []
  bigint : List α := []
  ports : List α := []

namespace BytecodeHost

/-- The member order of `crates/binary-jolt-verifier/src/stages/hosted.rs::reduce` and
`crates/binary-jolt-verifier/src/stages/hosted.rs::append_outputs`. -/
def ordered {α : Type} (h : BytecodeHost α) (address : α) : List α :=
  address :: (h.keccak ++ h.integer ++ h.binary ++ h.bigint ++ h.ports)

/-- Merge the round degrees in reverse order to align the ends of the windows
(`crates/binary-jolt-verifier/src/stages/hosted.rs::HostSchedule::merge_widths`).
All supplied degrees are positive. An empty list is a scalar member. -/
private def merge : List Nat → List Nat → List Nat
  | [], ys => ys
  | xs, [] => xs
  | x :: xs, y :: ys => max x y :: merge xs ys

/-- One width per round, starting from the native address schedule. -/
def widths (h : BytecodeHost (List Nat)) (b : Nat) : List Nat :=
  ((h.ordered (List.replicate b 2)).foldl (fun acc ds => merge acc ds.reverse) []).reverse

/-- With no family members the widths are exactly those of the base catalogue. -/
theorem native_widths (w : Layout.ChunkWidths) :
    widths {} (Tables.logKBytecode w) =
      List.replicate (Batches.memoryBytecode w).rounds (Batches.memoryBytecode w).degree := by
  rw [(Batches.rounds_memoryBytecode w).1, (Batches.rounds_memoryBytecode w).2]
  simp [widths, ordered, merge]

/-- The endpoint is the suffix of the batch point. Each idle coordinate contributes a
factor to the terminal claim (`crates/binary-jolt-verifier/src/stages/hosted.rs::HostedRounds::check_terminal`). -/
def terminal {F : Type} [CommRing F] (point : List F) (rounds : Nat)
    (coefficient : F) (evaluate : List F → F) : F :=
  let offset := point.length - rounds
  coefficient * ((point.take offset).map (1 - ·)).prod * evaluate (point.drop offset)

/-- A zero-round record uses the empty point and every idle factor. -/
theorem terminal_scalar {F : Type} [CommRing F] (point : List F) (c : F) (eval : List F → F) :
    terminal point 0 c eval = c * (point.map (1 - ·)).prod * eval [] := by
  simp [terminal]

end BytecodeHost

end BinaryJoltQed.Protocol
