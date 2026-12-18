import BinaryJoltQed.Tests.Verifier.Fixtures
import BinaryJoltQed.Verifier.Commitment.Whir.Defs.Merkle
import BinaryJoltQed.Verifier.Commitment.Whir.Defs.Positions

/-! # Compiled comparisons with Rust's WHIR tree vectors -/

open Lean (Json)
open BinaryJoltQed.Verifier BinaryJoltQed.Verifier.Whir BinaryJoltQed.Tests.Verifier.Fixtures

namespace TreeCases

/-- Decode the suite number in a tree case. -/
private def suite (input : Json) : Except String HashSuite := do
  match ← nat input "suite" with
  | 1 => pure .sha3
  | 2 => pure .keccak
  | n => throw s!"unknown suite {n}"

/-- Check the digest length before constructing the vector. -/
private def digest (bytes : ByteArray) : Except String Digest :=
  if h : bytes.data.size = 32 then .ok ⟨bytes.data, h⟩ else .error "wrong digest size"

/-- Read an ordered list of positions, preserving duplicates. -/
private def indices (j : Json) (key : String) : Except String (Array Nat) := do
  (← arr j key).mapM Json.getNat?

-- keep: (c) Exact levels and sampled levels use different position rules.
/-- Check the level dispatch and the projection of the drawn words. -/
private def checkPositions (input rust : Json) : Except String Unit := do
  let d ← nat input "d"
  let draws ← (← arr input "draws").mapM fun j => do field (← j.getStr?)
  let kind ← match ← get input "count" with
    | .null => do
      unless draws.isEmpty do throw "draws for exact level"
      pure LevelKind.exact
    | count => do
      let q ← count.getNat?
      unless q > 0 && d ≤ 32 && draws.size == (q + 3) / 4 do throw "invalid query shape"
      pure (.johnson q 0)
  let level : Level := { (default : Level) with kind, d }
  unless level.positions draws == (← indices rust "value") do throw "positions differ"

-- keep: (c) Both padding domains must agree at and around the rate boundary.
/-- Hash the range in place, as a single leaf, and as two child digests when applicable. -/
private def checkHash (input rust : Json) : Except String Unit := do
  let s ← suite input
  let bytes ← ofHex (← str input "bytes")
  let start ← nat input "offset"
  let len ← nat input "length"
  unless start + len ≤ bytes.size do throw "range past input"
  let expected ← digest (← ofHex (← str rust "value"))
  unless s.digestRange bytes start len == expected do throw "range digest differs"
  let chunk := bytes.extract start (start + len)
  let leaf : Leaves := ⟨chunk.size, 1, chunk, by simp⟩
  unless hashLeaf s leaf 0 == expected do throw "leaf digest differs"
  if len == 64 then
    let left ← digest (chunk.extract 0 32)
    let right ← digest (chunk.extract 32 64)
    unless hashNode s left right == expected do throw "node digest differs"

/-- Preserve the level, part and both counts in the Rust error. -/
private def verdictOf (rust : Json) : Except String (Option Error) := do
  if let .ok value := get rust "value" then
    unless value == .null do throw "unexpected multiproof result"
    return none
  match ← str rust "error" with
  | "MerkleAuthentication" => return some (.merkleAuthentication (← nat rust "level"))
  | "Shape" =>
    unless (← str rust "part") == "Leaves" do throw "unexpected shape error"
    return some (.shape .leaves (← nat rust "expected") (← nat rust "actual"))
  | "CountMismatch" =>
    let part ← match ← str rust "part" with
      | "Leaves" => pure Part.leaves
      | "Digests" => pure Part.digests
      | p => throw s!"unknown part {p}"
    return some (.countMismatch (← nat rust "level") part (← nat rust "expected")
      (← nat rust "actual"))
  | e => throw s!"unknown verdict {e}"

-- keep: (e) A later root failure must not mask a missed position or supply check.
/-- Check positions independently and compare the complete verifier verdict. -/
private def checkMultiproof (input rust : Json) : Except String Unit := do
  let depth ← nat input "depth"
  let ps ← indices input "positions"
  let valid := decide (0 < ps.size ∧ ps.toList.Pairwise (· < ·) ∧ ∀ p ∈ ps.toList, p < 2 ^ depth)
  unless positionsValid depth ps == valid do throw "position check differs"
  let width ← nat input "width"
  let bytes ← ofHex (← str input "leaves")
  let count := bytes.size / width
  let leaves : Leaves ← if h : bytes.size = count * width then pure ⟨width, count, bytes, h⟩
    else throw "incomplete leaf"
  let root ← digest (← ofHex (← str input "root"))
  let siblings ← (← arr input "siblings").mapM fun j => do digest (← ofHex (← j.getStr?))
  let result := verifyMultiproof (← suite input) root depth (← nat input "leaf_bytes")
    ps leaves siblings (← nat input "level")
  let actual := match result with | .ok () => none | .error e => some e
  let expected ← verdictOf rust
  unless actual == expected do throw s!"expected {repr expected}, got {repr actual}"

/-- Dispatch every record, including the rejected proofs. -/
def run (text : String) : Except String Nat := do
  let records ← arr (← body text) "cases"
  unless records.size == 45 do throw s!"expected 45 cases, got {records.size}"
  for record in records do
    let id ← str record "id"
    let input ← get record "input"
    let rust ← get record "rust"
    let check ← match ← str record "op" with
      | "positions" => pure checkPositions
      | "hash" => pure checkHash
      | "multiproof" => pure checkMultiproof
      | op => throw s!"unknown operation {op}"
    (check input rust).mapError fun e => s!"{id}: {e}"
  return records.size

end TreeCases

def main : IO Unit := do
  let localPath : System.FilePath := "fixtures/whir/tree.json"
  let path := if ← localPath.pathExists then localPath else "BinaryJoltQed" / localPath
  match TreeCases.run (← IO.FS.readFile path) with
  | .error e => throw (IO.userError e)
  | .ok n => IO.println s!"WHIR passed {n} position, hash and multiproof cases."
