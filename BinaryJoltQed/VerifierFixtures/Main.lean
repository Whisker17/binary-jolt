import BinaryJoltQed.Tests.Verifier.Runs
import BinaryJoltQed.Verifier.Chain.Defs.Run

/-!
# Native acceptance tests

The runner checks the verdict for each Rust fixture, its recorded tamper, seven later tampers and five wire mutations.
-/

open Lean BinaryJoltQed.Verifier BinaryJoltQed.Tests.Verifier.Fixtures
open BinaryJoltQed.Tests.Verifier.Runs

private def reject (s : Statement) (label : String) (b : ByteArray) (want : VerifierError) :
    Except String Unit := do
  match verify s b with
  | .ok _ => throw s!"accepted {label}"
  | .error got =>
    match got, want with
    | .decode x, .decode y => if x = y then return
    | .admission x, .admission y => if x = y then return
    | _, _ => pure ()
    throw s!"{label} returned {repr got}, expected {repr want}"

/-- The recorded tampers reach only `spartan.outer`. These sections cover the later batches and the opening. -/
private def laterSections : List String :=
  ["router.slots", "router.cycles", "memory.read", "memory.value", "memory.bytecode",
    "reduce.cycles", "opening"]

-- keep: (d) The fixed-width stream rejects a nonce word added or removed after the `F2` nonce, an
-- out-of-range nonce word, a trailing byte and a misaligned final PC.
private def checkRunBytes (name : String) (record run : Json) : Except String Unit := do
  let s ← statement record
  let b ← ofHex (← str run "proof")
  let t ← nat run "log_T"
  (verify s b).mapError fun e => s!"log_T {t} rejected with {repr e}"
  let tamper ← get run "tampered"
  let k ← nat tamper "offset"
  unless k < b.size do throw "tamper outside proof"
  let flipped := b.set! k (b[k]! ^^^ (← byte tamper "xor"))
  reject s "recorded tamper" flipped (.decode .proofShape)
  match Chain.check s flipped with
  | .error (.batch (.transcript .grindRejected)) =>
    unless (← str tamper "rust").contains "proof of work rejected" do throw "wrong rejection"
  | .error (.batch (.stage (.outputMismatch 1))) =>
    unless (← str tamper "rust").contains "TerminalMismatch" do throw "wrong terminal rejection"
  | _ => throw s!"{name} log_T {t} failed outside Spartan"
  for section_ in laterSections do
    let (_, hi) ← sectionRange run section_
    let bad := b.set! (hi - 1) (b[hi - 1]! ^^^ 1)
    reject s s!"tamper in {section_}" bad (.decode .proofShape)
    let caught := match section_, Chain.check s bad with
      | "reduce.cycles", .error (.scheme (.stage .evaluation)) => true
      | "opening", .error (.scheme (.stage .digest)) => true
      | "reduce.cycles", _ | "opening", _ => false
      | _, .error (.batch _) => true
      | _, _ => false
    unless caught do throw s!"{name} log_T {t} tamper in {section_} failed at the wrong check"
  let (first, stop) ← sectionRange run "front_end_nonces"
  unless first + Decode.nonceBytes = stop && stop < b.size do
    throw "expected one eight-byte F2 nonce word"
  reject s "trailing byte" (b.push 0) (.decode .trailingBytes)
  let word := ByteArray.mk (Array.replicate Decode.nonceBytes 0)
  let leftover := b.extract 0 stop ++ word ++ b.extract stop b.size
  reject s "leftover nonce" leftover (.decode .proofShape)
  let missing := b.extract 0 first ++ b.extract stop b.size
  reject s "missing nonce" missing (.decode .proofShape)
  let wide := b.extract 0 first ++ ByteArray.mk (Array.replicate Decode.nonceBytes 0xff) ++
    b.extract stop b.size
  reject s "out-of-range nonce" wide (.decode .proofShape)
  for (label, bad) in [("leftover nonce", leftover), ("missing nonce", missing),
      ("out-of-range nonce", wide)] do
    unless Chain.check s bad matches .error (.front (.decode .proofShape)) do
      throw s!"{name} log_T {t}: the {label} passed decoding"
  let pc := Decode.prefixBytes + 32 + 3
  reject s "misaligned final PC" (b.set! pc (b[pc]! ^^^ 1)) (.admission .finalPcMisaligned)

/-- The runner exits with an error on the first mismatch or missing run. -/
def main : IO Unit := do
  fixtureCheck (checkStages "native verdicts" checkRunBytes)
  IO.println "Accepted 16 proofs and rejected 16 recorded tampers, 112 later tampers and 80 wire mutants."
