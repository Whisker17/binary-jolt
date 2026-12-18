import BinaryJoltQed.Tests.Verifier.Fixtures
import BinaryJoltQed.Verifier.Commitment.Whir.Defs.Batch
import BinaryJoltQed.Verifier.Commitment.Whir.Defs.Code
import BinaryJoltQed.Verifier.Commitment.Whir.Defs.Fold

/-!
# Compiled WHIR arithmetic checks

Replay the Rust arithmetic vectors. Invalid inputs with only a Rust guard are classified
before calling any field-valued kernel.
-/

open Lean BinaryJoltQed.Verifier.Transcript BinaryJoltQed.Verifier.Whir
open BinaryJoltQed.Tests.Verifier.Fixtures

namespace ArithmeticCases

private def scalar (j : Json) (key : String) : Except String F128 := do
  field (← str j key)

private def fields (j : Json) (key : String) : Except String (Array F128) := do
  (← arr j key).mapM fun x => do field (← x.getStr?)

private def positions (j : Json) : Except String (Array Nat) := do
  (← arr j "positions").mapM Json.getNat?

private def checkFields (j : Json) (key : String) (xs : Array F128) : Except String Unit := do
  unless xs == (← fields j key) do throw s!"{key} mismatch"

private def checkField (j : Json) (key : String) (x : F128) : Except String Unit := do
  unless x == (← scalar j key) do throw s!"{key} mismatch"

private def shape (rust : Json) (part : String) (expected actual : Nat) : Except String Unit := do
  unless rust == Json.mkObj [("error", .str "Shape"), ("part", .str part),
      ("expected", toJson expected), ("actual", toJson actual)] do throw s!"wrong {part} guard"

private def roundOf (j : Json) : Except String (Round × Challenge) := do
  let a ← scalar j "a"
  let challenge ← match ← get j "b" with
    | .null => pure (Challenge.scalar a)
    | b => do pure (Challenge.affine a (← field (← b.getStr?)))
  match (← fields j "message").toList with
  | [u₀, u₂] => pure (.scalar u₀ u₂, challenge)
  | [u₀, u₂, e₀, e₁] => pure (.affine u₀ u₂ e₀ e₁, challenge)
  | _ => throw "wrong round length"

-- keep: (c) Check every intermediate claim and the low-first fold of the encoded leaf.
private def checkFold (input value : Json) : Except String Unit := do
  let form ← str input "form"
  unless form == "scalar" || form == "affine" do throw "unknown form"
  let mut sigma ← scalar input "sigma"
  let mut claims := #[]
  let mut rounds := #[]
  for msg in ← arr input "rounds" do
    let (r, c) ← roundOf msg
    unless c.isAffine == (form == "affine") do throw "challenge form"
    let some next := nextClaim sigma r c | throw "rejected matching round"
    sigma := next
    claims := claims.push next
    rounds := rounds.push c
  checkFields value "claims" claims
  let lanes ← fields input "lanes"
  let bytes := lanes.foldl (fun acc v => acc ++ le128 v) ByteArray.empty
  let leaves : Leaves := ⟨bytes.size, 1, bytes, by simp⟩
  unless lanes.size == 2 ^ rounds.size && leaves.width == 16 * 2 ^ rounds.size do
    throw "wrong leaf width"
  checkField value "leaf" (foldLeaf rounds leaves 0 (ofRaw (← nat input "x")))

-- keep: (c) Empty overflow is defined even at dimension 32.
private def checkOverflow (input rust : Json) : Except String Unit := do
  let c ← nat input "c"
  let h ← fields input "h"
  let z := ofRaw (← nat input "x")
  if !h.isEmpty && (c ≥ 32 || h.size > min 64 (2 ^ c)) then
    shape rust "Overflow" (min 64 (2 ^ c)) h.size
  else
    checkField rust "value" (overflowAt c h (coordinates z (c + 1)))

/-- Evaluate the novel-basis sum directly, without pairing coefficients. -/
private def directCode (c : Nat) (values : Array F128) (x : Nat) : F128 := Id.run do
  let mut sum : F128 := 0
  for j in [:values.size] do
    let mut term := values[j]!
    for i in [:c] do
      if j.testBit i then term := term * wHat i (ofRaw x)
    sum := sum + term
  return sum

-- keep: (c) Preserve repeated and unordered positions and compare with a direct sum.
private def checkCode (input rust : Json) : Except String Unit := do
  let c ← nat input "c"
  let d ← nat input "d"
  let xs ← positions input
  let values ← fields input "values"
  if c > d then shape rust "Levels" d c
  else if d > 32 then shape rust "Levels" 32 d
  else if values.size != 2 ^ c then shape rust "FinalValues" (2 ^ c) values.size
  else if let some x := xs.find? (· ≥ 2 ^ d) then
    unless rust == Json.mkObj [("error", .str "FinalCodeMismatch"), ("position", toJson x)] do
      throw "wrong position guard"
  else
    let actual := finalCode c d values xs
    checkFields rust "value" actual
    unless actual == xs.map (directCode c values) do throw "direct code sum"

-- keep: (c) The sample limit includes 33 coordinates and excludes 34.
private def checkSample (input rust : Json) : Except String Unit := do
  let q ← fields input "q"
  let z ← scalar input "z"
  if q.size > 33 then
    unless rust == Json.mkObj [("error", .str "None")] do throw "wrong sample guard"
  else
    let value ← get rust "value"
    let coords := coordinates z q.size
    checkFields value "coordinates" coords
    checkField value "weight" (pointWeight coords q)

private def suffixOf (q : Array F128) (offset : Nat) : Except String (Array F128) := do
  unless offset ≤ q.size do throw "offset beyond point"
  return q.extract offset q.size

-- keep: (c) Compare both sets of powers and weights separately before their combinations.
private def checkBatch (input value : Json) : Except String Unit := do
  let q ← fields input "q"
  let offset ← nat input "offset"
  let suffix ← suffixOf q offset
  let xs ← positions input
  let values ← fields input "values"
  let z ← fields input "z"
  let y ← fields input "y"
  unless q.size ≤ 33 && (xs.isEmpty || suffix.size ≤ 32) && xs.size == values.size &&
      z.size == y.size do throw "batch dimensions"
  let batch : Batch := ⟨← scalar input "lambda", ← scalar input "gamma", offset, xs, values,
    z.zip y⟩
  let weight := fun t => pointWeight (coordinates t suffix.size) suffix
  checkFields value "suffix" suffix
  checkFields value "lambda_powers" ((Array.range xs.size).map fun i => batch.lam ^ (i + 1))
  checkFields value "gamma_powers" ((Array.range z.size).map fun i => batch.gam ^ (i + 1))
  checkFields value "query_weights" (xs.map fun x => weight (ofRaw x))
  checkFields value "sample_weights" (z.map weight)
  checkField value "claim" batch.claim
  checkField value "weight" (batch.eval q)

-- keep: (d) Mismatched rounds have a checked Lean result. Wrong lane counts are Rust-only.
private def checkCase (op : String) (input rust : Json) : Except String Unit := do
  match op with
  | "fold" => checkFold input (← get rust "value")
  | "next_claim" =>
    let (r, c) ← roundOf input
    shape rust "Rounds" (if c.isAffine then 4 else 2) r.fields.size
    unless (nextClaim (← scalar input "sigma") r c).isNone do throw "accepted mismatched round"
  | "fold_leaf" =>
    let n := (← fields input "lanes").size
    unless n != 2 do throw "expected wrong lane count"
    shape rust "LaneValues" 2 n
  | "overflow" => checkOverflow input rust
  | "final_code" => checkCode input rust
  | "sample" => checkSample input rust
  | "batch" => checkBatch input (← get rust "value")
  | "closing" =>
    let q ← suffixOf (← fields input "q") (← nat input "offset")
    let values ← fields input "values"
    unless values.size == 2 ^ q.size do throw "wrong closing length"
    checkField rust "value" (evalFinal values q)
  | _ => throw "unknown operation"

/-- Check every arithmetic record and reject missing or duplicate cases. -/
def run (text : String) : Except String Unit := do
  let fixtures ← body text
  unless (← nat fixtures "schema") == 1 && (← nat fixtures "epoch") == 1 do throw "wrong schema"
  let mut seen := #[]
  for record in ← arr fixtures "cases" do
    let op ← str record "op"
    if op == "bridge" || op == "partials" then continue
    let id ← str record "id"
    if seen.contains (op, id) then throw s!"duplicate {op}/{id}"
    seen := seen.push (op, id)
    (checkCase op (← get record "input") (← get record "rust")).mapError fun e => s!"{op}/{id}: {e}"
  for (op, count) in [("fold", 12), ("next_claim", 2), ("fold_leaf", 1), ("overflow", 9),
      ("final_code", 9), ("sample", 4), ("batch", 4), ("closing", 4)] do
    unless (seen.filter (·.1 == op)).size == count do throw s!"wrong {op} case count"

end ArithmeticCases

def main : IO Unit := do
  let path : System.FilePath := "fixtures/whir/arithmetic.json"
  let file := if ← path.pathExists then path else "BinaryJoltQed" / path
  fixtureCheck (ArithmeticCases.run (← IO.FS.readFile file))
  IO.println "WHIR passed 45 arithmetic cases, including 2 round rejections and 9 Rust-only guards."
