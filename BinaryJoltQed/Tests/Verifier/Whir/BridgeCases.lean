import BinaryJoltQed.Tests.Verifier.Fixtures
import BinaryJoltQed.Verifier.Commitment.Whir.Defs.Bridge
import BinaryJoltQed.Verifier.Commitment.Whir.Spec.Formulas

/-!
# Compiled WHIR bridge checks

Check every partial, transpose word, claim and bridge weight against the Rust arithmetic vectors.
The small bridge cases also permit direct summation over the Boolean cube.
-/

open Lean BinaryJoltQed.Verifier.Transcript BinaryJoltQed.Verifier.Whir
open BinaryJoltQed.Tests.Verifier.Fixtures

/-- Read an array of raw polynomial words from a fixture. -/
private def fields (j : Json) (key : String) : Except String (Array F128) := do
  (← arr j key).mapM fun x => do field (← x.getStr?)

-- keep: (c) The full transpose distinguishes bit order even when the final claim agrees.
private def checkPartials (input value : Json) : Except String Unit := do
  let columns ← fields input "columns"
  let rho ← fields input "rho"
  unless columns.size == 256 && rho.size == 8 do throw "invalid column request"
  let slices := partials columns rho[7]!
  unless slices.toArray == (← fields value "partials") do throw "partial mismatch"
  unless (transpose slices).toArray == (← fields value "transpose") do throw "transpose mismatch"
  let alpha ← field (← str input "alpha")
  unless tau slices alpha == (← field (← str value "tau")) do throw "tau mismatch"

-- keep: (c) Direct evaluation also covers the challenge at a conjugate.
private def checkBridge (input value : Json) : Except String Unit := do
  let r ← fields input "r"
  let q ← fields input "q"
  unless r.size == q.size do throw "unequal bridge dimensions"
  let alpha ← field (← str input "alpha")
  let expected ← field (← value.getStr?)
  unless bridgeWeight r q alpha == expected do throw "bridge weight mismatch"
  unless bridgeSpec r q alpha == expected do throw "direct sum mismatch"

/-- Require the full set of bridge cases and check each recorded output. -/
private def run (text : String) : Except String Unit := do
  let mut checked := #[]
  for c in ← arr (← body text) "cases" do
    let op ← str c "op"
    if op == "bridge" || op == "partials" then
      let name := op ++ "/" ++ (← str c "id")
      let input ← get c "input"
      let value ← get (← get c "rust") "value"
      let check := if op == "bridge" then checkBridge else checkPartials
      (check input value).mapError fun e => s!"{name}: {e}"
      checked := checked.push name
  unless checked == #["partials/transpose", "bridge/random", "bridge/boolean", "bridge/mixed",
      "bridge/conjugate"] do throw s!"unexpected WHIR bridge cases {checked}"

def main : IO Unit := do
  let path := (← IO.appDir) / "../../../fixtures/whir/arithmetic.json"
  match run (← IO.FS.readFile path) with
  | .error e => throw (IO.userError e)
  | .ok () => IO.println "WHIR passed 128 partials, 128 transpose words, tau and 4 bridge weights."
