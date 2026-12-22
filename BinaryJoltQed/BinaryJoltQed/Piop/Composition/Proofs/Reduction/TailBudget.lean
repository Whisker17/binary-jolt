import Batteries.Tactic.OpenPrivate
import BinaryJoltQed.Piop.Composition.Proofs.Reduction.CompressedRows
import BinaryJoltQed.Piop.Composition.Proofs.Reduction.MemoryBudget
import BinaryJoltQed.Piop.Composition.Proofs.Reduction.OpeningRows

/-!
# The compressed public budget from memory to the original opening

The joint reduction receiver uses the native row. The optional family row
remains in the public ledger, so later lookups use the representative of
the compressed position. The schedules below start at fixed cuts and do
not require any earlier transcript or a successful verifier check.
-/

noncomputable section

namespace BinaryJoltQed.Piop.Composition.Epoch1.TailBudget

open scoped ENNReal
open Interactive Interaction PFunctor FreeM Verifier Verifier.Transcript
open Ledger Ledger.Epoch1 Openings
open PathBudget (Fits atNode)
open BinaryDraws (price)
open PublicRows (Row rows_nodes)
open CrossingRegistration (originalFinishMoves originalFinishErrors placedFinishErrors)
open CrossingRegistration.AdmittedShape (Auxiliary)
open CrossingRegistration.ResumeCycles (memoryTail placement oracles)
open Commitment (reader)
open ReductionRows (view batch)
open OpeningRows (finishRows memoryRows)
open BytecodeRows (selected)
open Memory.Bytecode.HostComposition (errors)
open private CrossingRegistration.columnCount from
  BinaryJoltQed.Piop.Composition.Proofs.Reduction.UniformSchedule
open private CrossingRegistration.last_moves from
  BinaryJoltQed.Piop.Composition.Proofs.Reduction.OriginalFinishChecked

local notation "replay" => CrossingRegistration.AdmittedShape.replay
local notation "rows" => PublicRows.rows

variable {s : Spec.Epoch1.Shape} (i : Spec.Epoch1.Instance s) (u : Auxiliary)

/-- The cut immediately before the joint coefficient draw. -/
def finishNodes : List Ledger.Epoch1.Node :=
  (RowBlocks.selected s).compressed.drop (RowBlocks.preceding s (replay i u)).length

def bytecodeNodes : List Ledger.Epoch1.Node :=
  (replay i u).bytecodeEvents.flatMap Event.nodes ++ finishNodes i u

def memoryNodes : List Ledger.Epoch1.Node :=
  let r := replay i u
  (r.readEvents ++ r.imageEvents ++ r.valueEvents).flatMap Event.nodes ++ bytecodeNodes i u

theorem finish_projection (off : s.placement.integer = none) :
    finishNodes i u = (finishRows i u).map Prod.snd := by
  rw [finishNodes, finishRows, CompressedRows.compressed i u off, List.drop_left]

theorem bytecode_projection (off : s.placement.integer = none) :
    bytecodeNodes i u = (rows (replay i u).bytecodeEvents ++ finishRows i u).map Prod.snd := by
  rw [bytecodeNodes, List.map_append, rows_nodes, finish_projection i u off]

theorem memory_projection (off : s.placement.integer = none) :
    memoryNodes i u = (memoryRows i u).map Prod.snd := by
  rw [memoryNodes, bytecode_projection i u off]
  simp only [memoryRows, List.map_append, rows_nodes, List.flatMap_append, List.append_assoc]

/-- The terminal return is part of the wire. Direct closure consumes no
row. On growth, the trace vector, scale and committed-height rounds are
exactly the opening rows.
`crates/binary-jolt-verifier/src/verifier/openings.rs::verify_stream` -/
theorem opening (off : s.placement.integer = none)
    (w : Choreo.UniformChallenges (OpeningRows.discard i)) :
    let ns := (rows (replay i u).openingEvents).map Prod.snd
    Fits w ns ∧ atNode w ns =
      errors (q := OracleProtocolSpec.done)
        (openingRoundError (view i) (OpeningRows.deferred i)) (fun _ => 0) := by
  intro ns
  have draws := OpeningRows.discard_draws i u off
  exact ⟨PathBudget.binary_fits w draws,
    (PathBudget.binary_price w draws).trans (OpeningRows.discard_price i u off)⟩

private abbrev lastBatch := (Moves.batch (OpeningRows.opening i)).followedBy .done

/-- Restart the compressed lookup at the reduction and close its continuation
on the actual original sheets, including the deterministic discard. -/
theorem original (off : s.placement.integer = none)
    (w : Choreo.UniformChallenges (originalFinishMoves (view i) (batch i)).spec) :
    Fits w (finishNodes i u) ∧
    atNode w (finishNodes i u) = originalFinishErrors (view i) (batch i) := by
  have close := opening i u off (lastBatch i).uniform
  have step := CompressedRows.suffix i u off (lastBatch i).uniform w
  refine ⟨step.1 close.1, step.2.trans ?_⟩
  exact congrArg (errors (q := OpeningRows.discard i)
    (Reduce.Cycles.reduceCyclesRoundError (view i) (batch i))) close.2

/-- Transport the indexed row function, independently of the choice of
uniform witness at the destination. -/
private theorem carry {p q : OracleProtocolSpec} (eq : p = q)
    (v : Choreo.UniformChallenges p) (w : Choreo.UniformChallenges q)
    (ns : List Ledger.Epoch1.Node) (rs : List Row)
    (fit : Fits v ns) (paid : atNode v ns = price rs) :
    Fits w ns ∧ atNode w ns = price rs := by
  obtain ⟨fits, same, _⟩ := CompressedRows.cast_budget eq v w ns
  rw [paid] at same
  exact ⟨fits.mp fit, same.symm.trans (BinaryDraws.price_cast eq rs)⟩

variable (off : s.placement.integer = none) (route : Straddle.Family → ℕ → ℕ)
    (xs : CrossingRegistration.Selections i.frame)

private theorem last_window :
    originalFinishMoves (view i) (batch i) = BytecodeFinish.lastWindow (selected i off route xs) :=
  CrossingRegistration.last_moves (reader i).program (view i)
    (portGeometry i.frame) (CrossingRegistration.columnCount i.frame) (ReductionRows.tensors i)

/-- The selected source uses the checked finish price cast along the column
schedule equality. -/
theorem placed (w : Choreo.UniformChallenges
    (BytecodeFinish.lastWindow (selected i off route xs)).spec) :
    Fits w (finishNodes i u) ∧
    atNode w (finishNodes i u) =
      placedFinishErrors (o := oracles i) (selected i off route xs).native (placement i) := by
  let m := originalFinishMoves (view i) (batch i)
  have last := last_window i off route xs
  have paid := original i u off m.uniform
  have moved := carry (congrArg Moves.spec last) m.uniform w (finishNodes i u) (finishRows i u)
    paid.1 (paid.2.trans (OpeningRows.original_price i u off).symm)
  exact ⟨moved.1, moved.2.trans (OpeningRows.last_price i u off route xs)⟩

private abbrev beforeCast :=
  (BytecodeRows.moves i).followedBy (originalFinishMoves (view i) (batch i))

/-- Prepending bytecode before transport leaves the reduction cut at the
same public identifier for every choice of registered routes. -/
private theorem before_cast (absent : s.placement.integer = none)
    (r : Straddle.Family → ℕ → ℕ) (sel : CrossingRegistration.Selections i.frame)
    (w : Choreo.UniformChallenges (beforeCast i).spec) :
    Fits w (bytecodeNodes i u) ∧
    atNode w (bytecodeNodes i u) = price (rows (replay i u).bytecodeEvents ++ finishRows i u) := by
  have close := opening i u absent (lastBatch i).uniform
  have step := CompressedRows.prepend_bytecode i u absent r sel (lastBatch i).uniform w
  refine ⟨step.1 close.1, step.2.trans ?_⟩
  have split := BytecodeRows.price_append i u absent r sel
    (originalFinishMoves (view i) (batch i)).spec (finishRows i u)
  rw [OpeningRows.original_price i u absent] at split
  refine Eq.trans ?_ split.symm
  exact congrArg (fun e : Router.Slots.Errors (OpeningRows.discard i) =>
    errors (CheckedPorts.bytecodeErrors (selected i absent r sel))
      (errors (Reduce.Cycles.reduceCyclesRoundError (view i) (batch i)) e)) close.2

/-- The complete bytecode schedule has a fitting budget. The lookup, the
width-bearing table and the checked error function agree pointwise. -/
theorem bytecode (w : Choreo.UniformChallenges
    (BytecodeFinish.schedule (selected i off route xs)).spec) :
    Fits w (bytecodeNodes i u) ∧
    atNode w (bytecodeNodes i u) = price (rows (replay i u).bytecodeEvents ++ finishRows i u) ∧
    atNode w (bytecodeNodes i u) = BytecodeFinish.combinedErrors (selected i off route xs) := by
  have last := last_window i off route xs
  have schedule : beforeCast i = BytecodeFinish.schedule (selected i off route xs) :=
    congrArg (Moves.followedBy (BytecodeRows.moves i)) last
  have first := before_cast i u off route xs (beforeCast i).uniform
  have moved := carry (congrArg Moves.spec schedule) (beforeCast i).uniform w (bytecodeNodes i u)
    (rows (replay i u).bytecodeEvents ++ finishRows i u) first.1 first.2
  exact ⟨moved.1, moved.2, moved.2.trans (OpeningRows.combined_price i u off route xs)⟩

open MemoryBudget (plan ram time readSpec valueSpec afterValue)

/-- The two configured memory prices followed by the checked bytecode and
original finish. There is no image window for this public reader. -/
def memoryErrors : Router.Slots.Errors (memoryTail i).spec :=
  errors (Memory.Read.configuredRoundError (plan i) (ram i) (time i))
    (errors (Memory.Value.valueEvaluationRoundError (time i) (Memory.Read.writerCount (plan i)))
      (BytecodeFinish.combinedErrors (selected i off route xs)))

/-- The two drops in the staged price table reach exactly the same bytecode
cut, also when the terminal column window is empty. -/
theorem memory_price :
    price (s := (memoryTail i).spec) (memoryRows i u) = memoryErrors i off route xs := by
  let rs := memoryRows i u
  let ys := rs.drop (3 + (ram i + time i))
  let src := selected i off route xs
  have split : price (s := (memoryTail i).spec) rs =
      errors (price (s := readSpec i) rs) (errors (price (s := valueSpec i) ys)
        (price (s := (BadCycle.remaining src).spec) (ys.drop (2 + time i)))) :=
    BadCycle.memory_price src rs
  have windows := MemoryBudget.memory_prices i u
    (rows (replay i u).bytecodeEvents ++ finishRows i u)
  have rd : price (s := readSpec i) rs =
      Memory.Read.configuredRoundError (plan i) (ram i) (time i) := windows.1
  have val : price (s := valueSpec i) ys =
      Memory.Value.valueEvaluationRoundError (time i) (Memory.Read.writerCount (plan i)) :=
    windows.2.2.1
  have later : price (s := (BadCycle.remaining src).spec) (ys.drop (2 + time i)) =
      BytecodeFinish.combinedErrors src := OpeningRows.aligned i u off route xs
  rw [rd, val, later] at split
  exact split

/-- Every read and value challenge precedes the same bytecode continuation.
This statement is about pricing on all paths, without a read truth premise.
`crates/binary-jolt-verifier/src/verifier/memory/stream.rs::verify` -/
theorem memory_tail (w : Choreo.UniformChallenges (memoryTail i).spec) :
    Fits w (memoryNodes i u) ∧
    atNode w (memoryNodes i u) = price (memoryRows i u) ∧
    atNode w (memoryNodes i u) = memoryErrors i off route xs := by
  let v := (Moves.batch (valueSpec i)).followedBy (afterValue i)
  have tail := bytecode i u off route xs (afterValue i).uniform
  have step := MemoryBudget.prepend_memory i u (afterValue i).uniform v.uniform w
    (bytecodeNodes i u)
  have paid : atNode w (memoryNodes i u) = memoryErrors i off route xs := by
    refine step.2.trans ?_
    exact congrArg (fun e : Router.Slots.Errors (afterValue i).spec =>
      errors (Memory.Read.configuredRoundError (plan i) (ram i) (time i))
        (errors (Memory.Value.valueEvaluationRoundError (time i)
          (Memory.Read.writerCount (plan i))) e)) tail.2.2
  exact ⟨step.1 tail.1, paid.trans (memory_price i u off route xs).symm, paid⟩

/-- The rows before memory are precisely the outer, slot and checked cycle
windows. The unreserved coverage check adds no draw. -/
def beforeMemory : List Ledger.Epoch1.Node :=
  (PublicRows.outerRows s ++ PublicRows.slotRows s).map Prod.snd ++
    (cycleRows (checkedCycleEvents (replay i u))).map Prod.snd

theorem public_cut (absent : s.placement.integer = none) :
    (RowBlocks.selected s).compressed = beforeMemory i u ++ memoryNodes i u := by
  have cut := MemoryBudget.memory_cut i u absent
  dsimp only [PublicRows.later] at cut
  rw [MemoryBudget.image_empty i u, List.append_nil] at cut
  simp only [List.flatMap_append, rows_nodes, List.append_assoc] at cut
  have cycles : (replay i u).cycleEvents.flatMap Event.nodes =
      (cycleRows (checkedCycleEvents (replay i u))).map Prod.snd :=
    List.append_cancel_right cut
  rw [CompressedRows.compressed i u absent, memoryNodes, bytecodeNodes,
    finish_projection i u absent]
  simp only [RowBlocks.preceding, beforeMemory, finishRows, List.flatMap_append,
    cycles, List.append_assoc]

/-- A local position refers to the full node, including its public identifier,
after advancing past the prefix and accounting for the optional family row. -/
theorem public_index (absent : s.placement.integer = none) (j : ℕ) :
    (Configured.publicNodes s)[(RowBlocks.selected s).rep ((beforeMemory i u).length + j)]? =
      (memoryNodes i u)[j]? := by
  obtain ⟨_, _, full⟩ := RowBlocks.selection i u absent
  rw [full, RowBlocks.Cut.representative, public_cut i u absent,
    List.getElem?_append_right (Nat.le_add_right _ _), Nat.add_sub_cancel_left]

/-- Reindex the whole memory error function by public positions. A singleton
challenge still has zero cost and does not advance the position. -/
theorem public_price (w : Choreo.UniformChallenges (memoryTail i).spec) :
    memoryErrors i off route xs = PathBudget.onDraw w (fun j =>
      PathBudget.lookup (Configured.publicNodes s)
        ((RowBlocks.selected s).rep ((beforeMemory i u).length + j))) := by
  rw [← (memory_tail i u off route xs w).2.2]
  funext c
  simp only [atNode, PathBudget.onDraw, PathBudget.lookup, public_index i u off]

/-- Every charged receiver has a row in the original replay and the matching
entry in the width-bearing table. No default price is used. -/
theorem public_lookup (w : Choreo.UniformChallenges (memoryTail i).spec)
    (c : ChallengeNode oracleRoles (memoryTail i).spec)
    (charged : ¬ Subsingleton ((challengeSpec oracleRoles (memoryTail i).spec).Range c)) :
    let j := phasePosition w c
    ∃ row, (memoryRows i u)[j]? = some row ∧
      (Configured.publicNodes s)[(RowBlocks.selected s).rep ((beforeMemory i u).length + j)]? =
        some row.2 ∧
      memoryErrors i off route xs c = row.2.price.error := by
  intro j
  obtain ⟨fit, _, paid⟩ := memory_tail i u off route xs w
  obtain ⟨node, found, cost⟩ := PathBudget.lookup_safe fit c charged
  have projected := found
  rw [memory_projection i u off, List.getElem?_map] at projected
  obtain ⟨row, entry, rfl⟩ := Option.map_eq_some_iff.mp projected
  exact ⟨row, entry, (public_index i u off j).trans found, (congrFun paid c).symm.trans cost⟩

end BinaryJoltQed.Piop.Composition.Epoch1.TailBudget
