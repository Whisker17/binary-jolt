import BinaryJoltQed.Verifier.Commitment.Whir.Defs.Hash

/-!
# The Merkle multiproof check

Each WHIR level opens its leaves at a list of positions against the level's Merkle root. This
module gives the executable check of such a multiproof. It mirrors Rust's
`crates/binary-jolt-verifier/src/whir/merkle.rs::verify_multiproof`. It checks the leaf width
and count and the positions. Then it climbs from the leaf digests to the root one layer at a
time. In each layer it pairs the known nodes from left to right. A node whose sibling is not
known takes the next supplied digest as its sibling. After the climb the check requires every
supplied digest used, no sibling missing, and the root alone at index 0.

`Commitment/Whir/Merkle.lean` proves that the check succeeds exactly when `Opens` holds.

## Main definitions

* `positionsValid`: the positions are nonempty, strictly ascending and inside the tree.
* `Supply`, `Supply.take`: the walk through the supplied sibling digests.
* `parentOf`, `hashLayer`, `climb`: one layer of the climb, and the whole climb.
* `verifyMultiproof`: the multiproof check with Rust's errors.

## Main results

This module states no theorems.
-/

namespace BinaryJoltQed.Verifier.Whir

/-- Each element of the list is below the next. -/
def strictlyAscending : List Nat → Bool
  | first :: second :: rest => decide (first < second) && strictlyAscending (second :: rest)
  | _ => true

/-- The positions are nonempty, strictly ascending, and the last one is below `2 ^ depth`.
Rust also rejects a depth whose `2 ^ depth` overflows `usize`, with a length overflow. Lean has
no such error. Its callers take the depth from a valid schedule, which keeps it at most 32.
`crates/binary-jolt-verifier/src/whir/merkle.rs::check_positions` -/
def positionsValid (depth : Nat) (positions : Array Nat) : Bool :=
  match positions.back? with
  | none => false
  | some last => decide (last < 2 ^ depth) && strictlyAscending positions.toList

/-- The progress of a multiproof climb through the supplied sibling digests. -/
structure Supply where
  /-- The index of the next unused supplied digest. -/
  next : Nat
  /-- The number of siblings the climb needed after the supplied digests ran out. -/
  missing : Nat
  deriving DecidableEq, Repr

/-- The next sibling digest and the supply after it. When the supplied digests have run out,
the sibling reads as the zero digest and the supply counts it as missing. The check then
rejects the proof before it compares roots.
`crates/binary-jolt-verifier/src/whir/merkle.rs::verify_multiproof_in` -/
def Supply.take (supply : Supply) (digests : Array Digest) : Digest × Supply :=
  match digests[supply.next]? with
  | some sibling => (sibling, { supply with next := supply.next + 1 })
  | none => (Vector.replicate 32 0, { supply with missing := supply.missing + 1 })

/-- The parent of the node at `index` with digest `digest`, given its sibling's digest
`sibling`. The low bit of `index` says whether the node is the left or the right child. -/
def parentOf (suite : HashSuite) (index : Nat) (digest sibling : Digest) : Nat × Digest :=
  (index / 2,
    if index % 2 = 0 then hashNode suite digest sibling else hashNode suite sibling digest)

/-- One layer of the climb. The known nodes `known`, each an index with its digest, are paired
left to right. A left child whose right sibling comes next in `known` pairs with it. Every other
node takes its sibling from `Supply.take`. The result is the parent layer and the supply after
the layer.

Rust pairs a node at `index` with the next known node when that node's index is `index ^ 1`.
The positions are strictly ascending. Only a left child can therefore meet its sibling next.
The two tests agree on every input that reaches the climb.
`crates/binary-jolt-verifier/src/whir/merkle.rs::verify_multiproof_in` -/
def hashLayer (suite : HashSuite) (digests : Array Digest) :
    List (Nat × Digest) → Supply → List (Nat × Digest) × Supply
  | [], supply => ([], supply)
  | (index, left) :: (next, right) :: known, supply =>
    if index % 2 = 0 ∧ next = index + 1 then
      let (parents, supply) := hashLayer suite digests known supply
      ((index / 2, hashNode suite left right) :: parents, supply)
    else
      let (sibling, supply) := supply.take digests
      let (parents, supply) := hashLayer suite digests ((next, right) :: known) supply
      (parentOf suite index left sibling :: parents, supply)
  | [(index, digest)], supply =>
    let (sibling, supply) := supply.take digests
    ([parentOf suite index digest sibling], supply)

/-- The climb of `height` layers from the known nodes `known`, with `hashLayer` at each layer.
The result is the top layer and the supply after the climb. -/
def climb (suite : HashSuite) (digests : Array Digest) :
    Nat → List (Nat × Digest) → Supply → List (Nat × Digest) × Supply
  | 0, known, supply => (known, supply)
  | height + 1, known, supply =>
    let (parents, supply) := hashLayer suite digests known supply
    climb suite digests height parents supply

/-- The check that the sibling digests `digests` open `leaves` at `positions` against `root`, in
a tree of depth `depth` with leaves of `width` bytes. The checks run in Rust's order. Each
failure returns Rust's error.

1. A nonempty set of leaves must have the scheduled width: `shape`.
2. There must be one leaf per position: `countMismatch` of the leaves.
3. The positions must pass `positionsValid`: `merkleAuthentication`.
4. The climb must use every supplied digest and miss none: `countMismatch` of the digests.
   The expected count is the number of siblings the climb asked for.
5. The top layer must start with the root at index 0: `merkleAuthentication`.

`level` is the level index that the errors report.
`crates/binary-jolt-verifier/src/whir/merkle.rs::verify_multiproof` -/
def verifyMultiproof (suite : HashSuite) (root : Digest) (depth width : Nat)
    (positions : Array Nat) (leaves : Leaves) (digests : Array Digest) (level : Nat) :
    Except Error Unit := do
  if leaves.count ≠ 0 ∧ leaves.width ≠ width then
    throw (.shape .leaves width leaves.width)
  if leaves.count ≠ positions.size then
    throw (.countMismatch level .leaves positions.size leaves.count)
  unless positionsValid depth positions do
    throw (.merkleAuthentication level)
  let known := positions.toList.zipIdx.map fun (position, leaf) =>
    (position, hashLeaf suite leaves leaf)
  let (top, supply) := climb suite digests depth known ⟨0, 0⟩
  if supply.missing ≠ 0 ∨ supply.next ≠ digests.size then
    throw (.countMismatch level .digests (supply.next + supply.missing) digests.size)
  unless top.head? = some (0, root) do
    throw (.merkleAuthentication level)

end BinaryJoltQed.Verifier.Whir
