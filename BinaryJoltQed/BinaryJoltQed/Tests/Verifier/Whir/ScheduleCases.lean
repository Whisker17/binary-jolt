import BinaryJoltQed.Tests.Verifier.LayoutWidths
import BinaryJoltQed.Verifier.Admit
import BinaryJoltQed.Verifier.Commitment.Whir.Draws
import BinaryJoltQed.Verifier.Commitment.Whir.WHat
import BinaryJoltQed.Verifier.Defs.RegistrationData

/-!
# Compiled WHIR schedule checks

`whir-schedule-cases` checks every public lookup, the normalized basis, offsets and draw order. It
also compares the registered layouts with Rust's ordered chunk widths.
-/

open BinaryJoltQed.Protocol BinaryJoltQed.Verifier BinaryJoltQed.Verifier.Transcript
open BinaryJoltQed.Verifier.Whir BinaryJoltQed.Tests.Verifier.LayoutWidths

namespace BinaryJoltQed.Tests.Verifier.Whir.ScheduleCases

private def block (start count : Nat) : Array F128 :=
  ((List.range' start count).map ofRaw).toArray

-- keep: (c) Distinct draws expose swaps, repeated fields and incorrect point coordinates.
private def checkDraws (s : Schedule) : Except String Unit := do
  let gamma := if s.levels[0]!.isJohnson then some (ofRaw 1) else none
  unless s.commitSamples == (if gamma.isSome then 2 else 0) do throw "commit sample count"
  let mut cursor := if gamma.isSome then 2 else 1
  let mut levels := #[]
  let mut point := #[]
  for i in [:s.levels.size] do
    let l := s.levels[i]!
    unless s.offset i == point.size do throw s!"offset before level {i}"
    let seeds := if i == 0 then none else
      some (ofRaw cursor, if l.isJohnson then some (ofRaw (cursor + 1)) else none)
    if i > 0 then cursor := cursor + (if l.isJohnson then 2 else 1)
    let mut rounds := #[]
    for _ in [:l.k] do
      let a := ofRaw cursor
      point := point.push a
      if l.isJohnson then
        rounds := rounds.push (Challenge.affine a (ofRaw (cursor + 1)))
        cursor := cursor + 2
      else
        rounds := rounds.push (.scalar a)
        cursor := cursor + 1
    unless s.offset (i + 1) + l.c == s.mu do throw s!"dimension after level {i}"
    let samples := if s.levels[i + 1]?.any Level.isJohnson then 2 else 0
    let words := match l.kind with
      | .exact => 0
      | .johnson q _ => (q - 1) / 4 + 1
    unless s.samplesBefore (i + 1) == samples && l.wordDraws == words do
      throw s!"draw counts at level {i}"
    levels := levels.push
      (LevelDraws.mk seeds rounds (block cursor samples) (block (cursor + samples) words))
    cursor := cursor + samples + words
  unless s.offset levels.size + s.res == s.mu do throw "closing offset"
  let closing := block cursor s.res
  let draws : Draws := ⟨ofRaw 0, gamma, levels, closing⟩
  unless draws.flatten == (block 0 (cursor + s.res)).toList do throw "draw partition"
  unless draws.point.size == s.logRows + 1 && draws.point == point ++ closing do
    throw "fold and closing point"

-- keep: (d) The first two-level schedule charges the batch to the level it enters.
/-- Checks the queries and every enabled site for set 1 at 15 and the registered set at 12. -/
private def checkSites : Except String Unit := do
  let some s := publicTrace 1 ⟨15⟩ | throw "missing two-level schedule"
  unless s.levels.map Level.kind == #[.johnson 241 12, .johnson 82 12] do
    throw "two-level queries"
  let closing (levels : Nat) : List (Site × Nat) :=
    ((List.range 7).map fun j => (⟨.closing, levels, j⟩, 1)) ++ [(⟨.closing, levels, 7⟩, 4)]
  let sites : List (Site × Nat) :=
    [(⟨.bridge, 0, 0⟩, 8)] ++
    ((List.range 5).map fun j => (⟨.fold, 0, j⟩, 6)) ++
    [(⟨.positions, 0, 0⟩, 12), (⟨.batch, 1, 0⟩, 9)] ++
    ((List.range 3).map fun j => (⟨.fold, 1, j⟩, 6)) ++
    [(⟨.positions, 1, 0⟩, 12)] ++ closing 2
  unless s.grindSites == sites do throw "two-level work sites"
  for suite in [HashSuite.sha3, .keccak] do
    let set := (whirRow suite).parameterSet
    unless set == 5 do throw "registered WHIR set"
    let some row := publicTrace set ⟨12⟩ | throw "missing registered schedule"
    unless row.levels.map Level.kind == #[.johnson 270 12] do throw "registered queries"
    let expected : List (Site × Nat) :=
      [(⟨.bridge, 0, 0⟩, 8)] ++
      ((List.range 5).map fun j => (⟨.fold, 0, j⟩, 5)) ++
      [(⟨.positions, 0, 0⟩, 12)] ++ closing 1
    unless row.grindSites == expected do throw "registered work sites"

-- keep: (c) Adjacent paths share siblings and a full tree needs none.
/-- Checks exact sibling counts and rejects invalid position lists. -/
private def checkSiblings : Except String Unit := do
  unless siblingCount 3 #[2] == some 3 && siblingCount 3 #[0, 1, 6] == some 3 &&
      siblingCount 3 (Array.range 8) == some 0 do throw "stream sibling count"
  for invalid in [#[], #[1, 1], #[2, 1], #[0, 8]] do
    unless (siblingCount 3 invalid).isNone do throw "invalid stream positions"

-- keep: (d) The lookup uses one-based trace ids and exponents, including both boundaries.
private def checkSchedules : Except String Unit := do
  for id in [:256] do
    let set := id.toUInt8
    for t in [:34] do
      let result := publicTrace set ⟨t⟩
      if h : 1 ≤ id ∧ id ≤ 6 ∧ 1 ≤ t ∧ t ≤ 32 then
        let some s := result | throw s!"missing schedule {id}/{t}"
        let expected := (traceRows[id - 1]'(by omega))[t - 1]'(by omega)
        unless s == expected && s.logRows == t && s.valid do throw s!"wrong schedule {id}/{t}"
        unless s.closingBits.back? == some 4 && s.samplesBefore s.levels.size == 0 do
          throw s!"terminal site {id}/{t}"
        checkDraws s |>.mapError fun e => s!"schedule {id}/{t}: {e}"
      else unless result.isNone do throw s!"unexpected schedule {id}/{t}"

-- keep: (c) Rust compiled every registered triple with these same ordered widths on one sheet.
private def checkLayouts : Except String Unit := do
  let rows := expectedLayouts.filter fun (b, r, _) =>
    decide (rv64iLimits.bytecode.Has b ∧ rv64iLimits.ram.Has r)
  let span (range : SizeRange) := List.range' range.lo (range.hi + 1 - range.lo)
  let pairs := (span rv64iLimits.bytecode).flatMap fun b =>
    (span rv64iLimits.ram).map fun r => (b, r)
  unless rows.map (fun (b, r, _) => (b, r)) == pairs do throw "incomplete layout fixture"
  for (b, r, expected) in rows do
    let some w := layoutOf b r | throw s!"missing layout {b}/{r}"
    unless decide (w = expected ∧ LayoutFacts b r w) do throw s!"layout mismatch {b}/{r}"
    for t in [1:(whirRow .sha3).traceMax + 1] do
      unless decide (ExponentRange t w ∧ rv64iLimits.committedRows.Has t) do
        throw s!"unsupported geometry {t}/{b}/{r}"

-- keep: (c) Compiled field multiplication must reproduce the kernel normalization check.
private def checkBasis : Except String Unit := do
  for i in [:33] do
    unless wHat i (rawBasis i) == 1 do throw s!"normalization at {i}"

/-- Checks all public schedules, the two worked lists of grinding sites, sibling counts,
registered layouts and basis normalization. -/
def run : Except String Unit :=
  checkSchedules *> checkSites *> checkSiblings *> checkLayouts *> checkBasis

end BinaryJoltQed.Tests.Verifier.Whir.ScheduleCases
