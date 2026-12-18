import BinaryJoltQed.Verifier.HashSuite
import BinaryJoltQed.Verifier.Commitment.Whir.Defs.Messages

/-!
# Merkle multiproofs

Each WHIR level commits to its leaves with a binary Merkle tree. A leaf digest is the suite's
hash of the leaf bytes. A node digest is the hash of 64 bytes: its left child digest followed by its
right child digest. Neither hash has a domain prefix.

A multiproof opens several leaves at once. The verifier starts from the opened leaves and
climbs one layer at a time. In each layer it pairs the known nodes with their siblings from
left to right. When a sibling is not known, it takes the next digest from the proof. The proof
is valid when the climb ends at the root with every digest used.

This module states that climb as an inductive relation. It also gives authentication paths for
a single leaf.

## Main definitions

* `leafInput`, `nodeInput`, `leafSpec`, `nodeSpec`: the hashed bytes and their digests.
* `HashRow`, `leafInputs`: the bytes hashed at each index of one layer.
* `Layer`: one layer of the climb.
* `Frontier`: the whole climb from a layer to the root.
* `Hashed`, `Opens`: a byte string is hashed in the climb, and a multiproof opens the leaves.
* `PathTo`: an authentication path of one node.

## Main results

This module states no theorems.
-/

namespace BinaryJoltQed.Verifier.Whir

/-- The bytes of leaf `leaf`: bytes `leaf * width` up to `(leaf + 1) * width`. -/
def leafInput (leaves : Leaves) (leaf : Nat) : ByteArray :=
  leaves.bytes.extract (leaf * leaves.width) (leaf * leaves.width + leaves.width)

/-- The 64 bytes a node hashes: the left child digest, then the right child digest. -/
def nodeInput (left right : Digest) : ByteArray := ⟨left.toArray⟩ ++ ⟨right.toArray⟩

/-- The digest of leaf `leaf` under `suite`.
`crates/binary-jolt-verifier/src/whir/merkle.rs::hash_leaf` -/
def leafSpec (suite : HashSuite) (leaves : Leaves) (leaf : Nat) : Digest :=
  suite.digest (leafInput leaves leaf)

/-- The digest of the node with children `left` and `right` under `suite`.
`crates/binary-jolt-verifier/src/whir/merkle.rs::hash_node` -/
def nodeSpec (suite : HashSuite) (left right : Digest) : Digest :=
  suite.digest (nodeInput left right)

/-- The known nodes of one tree layer, each an index with the bytes its digest hashes, in
ascending index order. -/
abbrev HashRow := List (Nat × ByteArray)

/-- The leaf layer of a multiproof: each opened position with the bytes of its leaf. -/
def leafInputs (positions : Array Nat) (leaves : Leaves) : HashRow :=
  positions.toList.zipIdx.map fun (position, leaf) => (position, leafInput leaves leaf)

/-- One layer of a multiproof climb. `Layer known supply parents rest` says this: the known
nodes `known`, each an index with its digest, take siblings from the front of `supply`. They
produce the parent layer `parents` and leave `rest` unused. The nodes are paired left to
right. -/
inductive Layer : List (Nat × Digest) → List Digest → HashRow → List Digest → Prop
  /-- An empty layer produces no parents and takes no siblings. -/
  | nil {supply} : Layer [] supply [] supply
  /-- A left child whose right sibling is also known: both make one parent. -/
  | pair {index left right known supply parents rest}
      (hEven : index % 2 = 0)
      (tail : Layer known supply parents rest) :
      Layer ((index, left) :: (index + 1, right) :: known) supply
        ((index / 2, nodeInput left right) :: parents) rest
  /-- A left child whose right sibling is not known: the sibling comes from the proof. -/
  | left {index left sibling known supply parents rest}
      (hEven : index % 2 = 0)
      (hAlone : ∀ next ∈ known.head?, next.1 ≠ index + 1)
      (tail : Layer known supply parents rest) :
      Layer ((index, left) :: known) (sibling :: supply)
        ((index / 2, nodeInput left sibling) :: parents) rest
  /-- A right child whose left sibling is not known: the sibling comes from the proof. A known
  left sibling would have formed a `pair` already. -/
  | right {index right sibling known supply parents rest}
      (hOdd : index % 2 = 1)
      (tail : Layer known supply parents rest) :
      Layer ((index, right) :: known) (sibling :: supply)
        ((index / 2, nodeInput sibling right) :: parents) rest

/-- The climb of a multiproof from a layer `depth` edges below the root, with `depth` steps up
left. `Frontier suite root depth supply rows` says this: the layers `rows`, first the current
one, reach `root` after `depth` steps. The steps use the digests `supply` exactly. Each layer
records the bytes it hashes. The last layer is the root alone, at index 0.
`crates/binary-jolt-verifier/src/whir/merkle.rs::verify_multiproof_view` -/
inductive Frontier (suite : HashSuite) (root : Digest) :
    Nat → List Digest → List HashRow → Prop
  /-- At the root: one node at index 0 whose bytes hash to `root`, and no digest left over. -/
  | root {bytes} (hRoot : suite.digest bytes = root) : Frontier suite root 0 [] [[(0, bytes)]]
  /-- One step up: hash the layer `row` and climb it with `Layer`. Then continue from the parents
    with the digests left over. -/
  | step {depth supply parents rest rows} {row : HashRow}
      (hLayer :
        Layer (row.map fun (index, bytes) => (index, suite.digest bytes)) supply parents rest)
      (hAbove : Frontier suite root depth rest (parents :: rows)) :
      Frontier suite root (depth + 1) supply (row :: parents :: rows)

/-- The bytes `bytes` are hashed at index `index` and height `height` of a multiproof climb.
Height 0 is the leaf layer. The climb starts from the opened leaves, uses the digests
`digests`, and reaches `root` after `depth` steps. -/
def Hashed (suite : HashSuite) (root : Digest) (depth : Nat) (positions : Array Nat)
    (leaves : Leaves) (digests : Array Digest) (height index : Nat) (bytes : ByteArray) : Prop :=
  ∃ rows row, Frontier suite root depth digests.toList (leafInputs positions leaves :: rows) ∧
    (leafInputs positions leaves :: rows)[height]? = some row ∧ (index, bytes) ∈ row

/-- The multiproof `digests` opens `leaves` at `positions` against `root` in a tree of depth
`depth`. The checks follow Rust's order: leaf width, leaf count, positions, then the climb.
`crates/binary-jolt-verifier/src/whir/merkle.rs::verify_multiproof_view` -/
structure Opens (suite : HashSuite) (root : Digest) (depth width : Nat) (positions : Array Nat)
    (leaves : Leaves) (digests : Array Digest) : Prop where
  /-- Every leaf is `width` bytes long. -/
  width : leaves.width = width
  /-- There is one leaf per position. -/
  count : leaves.count = positions.size
  /-- At least one position is opened. -/
  nonempty : 0 < positions.size
  /-- The positions are strictly ascending. -/
  ascending : positions.toList.Pairwise (· < ·)
  /-- Every position lies in the tree. -/
  bounded : ∀ position ∈ positions, position < 2 ^ depth
  /-- The climb from the leaves reaches the root and uses every digest. -/
  frontier :
    ∃ rows, Frontier suite root depth digests.toList (leafInputs positions leaves :: rows)

/-- The authentication path `path`, bottom sibling first, leads the digest `digest` at index
`index` to `root`. At each step the low bit of the index says whether the node is a left or a
right child. -/
def PathTo (suite : HashSuite) (root : Digest) :
    (path : List Digest) → (index : Nat) → (digest : Digest) → Prop
  | [], index, digest => index = 0 ∧ digest = root
  | sibling :: rest, index, digest =>
    PathTo suite root rest (index / 2)
      (if index % 2 = 0 then nodeSpec suite digest sibling else nodeSpec suite sibling digest)

end BinaryJoltQed.Verifier.Whir
