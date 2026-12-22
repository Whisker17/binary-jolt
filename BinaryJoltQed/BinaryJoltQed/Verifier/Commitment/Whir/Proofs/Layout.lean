import BinaryJoltQed.Verifier.Commitment.Whir.Bound
import BinaryJoltQed.Verifier.Commitment.Whir.Spec.Accepts
import BinaryJoltQed.Verifier.Commitment.Whir.Spec.Events

/-!
# Transcript events in stream order

Each level contributes its batch, rounds, message and positions. The verifier performs no
transcript operation between the rows and siblings or after either read.
-/

namespace BinaryJoltQed.Verifier.Whir

open Transcript

/-- The stream reads of an opening under the state's schedule, at the positions that the draws
`drawn` give each level.
`crates/binary-jolt-verifier/src/whir/verify/body/ordered.rs::Messages::run` -/
def drawnLayout (state : State) (drawn : Draws) : List Message :=
  layout state.schedule ((Array.range state.schedule.levels.size).map (positionsAt state drawn))

/-- The transcript events that the walk performs after the read `message` and before the next
read, for the opening `proof` and the draws `drawn`. A nonce read is followed by its proof of
work and the draws after it, and a fold or closing read by its absorb, proof of work and draws.
The level message's events follow its last read: the sample values before the last level and the
overflow at the last level. The root, final values, rows and siblings reads have no events after
them. `layout_events` shows that the reads' events, in order, are `openingEvents`.
`crates/binary-jolt-verifier/src/whir/verify/body/ordered.rs::Messages::run`,
`crates/binary-jolt-verifier/src/whir/verify/body.rs::Walk` -/
def Message.events (schedule : Schedule) (proof : Opening) (drawn : Draws) (message : Message) :
    List Event :=
  let i := message.level
  let j := message.round
  -- Closing rounds use the number of levels as their index.
  let levelProof := proof.levels.getD i default
  let draws := drawn.levels.getD i default
  let round (difficulties : Array Nat) (rounds : Array Round) (nonces : Array (Option UInt32))
      (challenges : Array Challenge) : List Event :=
    fieldsEvent ((rounds[j]?.map Round.fields).getD #[]) ++
      grindEvent difficulties[j]! nonces[j]! ++
      drawEvents ((challenges[j]?.map Challenge.toList).getD [])
  let levelMessage : List Event := match levelProof.message with
    | .next root overflow samples =>
      .absorb (.digest root) :: fieldsEvent overflow ++ drawEvents draws.points.toList ++
        fieldsEvent samples
    | .final values overflow => fieldsEvent values ++ fieldsEvent overflow
  match message.kind with
  | .bridge =>
    grindEvent schedule.bridgeBits proof.bridgeNonce ++ drawEvents [drawn.alpha] ++
      drawEvents drawn.gamma₀.toList
  | .batch =>
    let seeds := match draws.seeds with
      | none => []
      | some (lambda, gamma) => lambda :: gamma.toList
    grindEvent (schedule.batchBits i) levelProof.batchNonce ++ drawEvents seeds
  | .fold =>
    round schedule.levels[i]!.foldBits levelProof.rounds levelProof.roundNonces draws.rounds
  | .root => []
  | .overflow => if i + 1 = schedule.levels.size then levelMessage else []
  | .samples => levelMessage
  | .finalValues => []
  | .positions =>
    grindEvent schedule.levels[i]!.positionBits levelProof.positionNonce ++
      drawEvents draws.words.toList
  | .rows => []
  | .siblings => []
  | .closing =>
    round schedule.closingBits proof.closingRounds proof.closingNonces
      (drawn.closing.map .scalar)

private theorem indexed {α β : Type} (a : Array α) (f : α × Nat → List β)
    (g : Nat → List β) (h : ∀ i (hi : i < a.size), f (a[i], i) = g i) :
    a.toList.zipIdx.flatMap f = (List.range a.size).flatMap g := by
  have indices : a.toList.zipIdx.map Prod.snd = List.range a.size := by
    rw [List.zipIdx_map_snd, ← List.range_eq_range', Array.length_toList]
  rw [← indices, List.flatMap_map]
  apply List.flatMap_congr
  intro t ht
  obtain ⟨i, hi, rfl⟩ := List.getElem_of_mem ht
  rw [List.getElem_zipIdx, Nat.zero_add]
  exact h i (by simpa using hi)

private theorem read_default {α : Type} [Inhabited α] (a : Array α) (i : Nat)
    (hi : i < a.size) : a.getD i default = a[i]! := by
  simp [Array.getD, hi]

private theorem level_events {s : Schedule} {p : Opening} {d : Draws}
    (hv : s.valid) (hp : p.Shaped s) (hd : d.Shaped s) (i : Nat) (hi : i < s.levels.size)
    (positions : Array Nat) :
    (levelLayout s i s.levels[i] positions).flatMap (Message.events s p d) =
      levelEvents s i p.levels[i]! d.levels[i]! := by
  have pi : i < p.levels.size := by rw [hp.levels]; exact hi
  have di : i < d.levels.size := by rw [hd.levels]; exact hi
  have count : p.levels[i]!.rounds.size = s.levels[i].foldBits.size := by
    rw [getElem!_pos p.levels i pi, Schedule.fold_count hv (by simp [Array.getElem_mem])]
    exact (hp.level i hi).rounds
  have folds :
      (s.levels[i].foldBits.toList.zipIdx.map fun (b,j) =>
        (⟨.fold, i, j, if s.levels[i].isJohnson then 4 else 2, 16, b⟩ : Message)).flatMap
          (Message.events s p d) =
        roundEvents s.levels[i]!.foldBits p.levels[i]!.rounds p.levels[i]!.roundNonces
          d.levels[i]!.rounds := by
    rw [List.flatMap_map, roundEvents, count]
    apply indexed
    intro j _
    simp only [Message.events, read_default p.levels i pi,
      read_default d.levels i di]
  have batch :
      (if i = 0 then [] else [⟨.batch, i, 0, 0, 0, s.batchBits i⟩]).flatMap
        (Message.events s p d) =
      grindEvent (s.batchBits i) p.levels[i]!.batchNonce ++ drawEvents
        (match d.levels[i]!.seeds with
         | none => []
         | some (lam, gam) => lam :: gam.toList) := by
    by_cases hz : i = 0
    · have none : d.levels[i]!.seeds = Option.none := by
        rw [getElem!_pos d.levels i di]
        have h := (hd.level i hi).lam
        simpa [hz] using h
      rw [none]
      simp [Schedule.batchBits, hz, grindEvent, drawEvents]
    · simp [hz, Message.events, read_default p.levels i pi, read_default d.levels i di]
  simp only [levelLayout, List.flatMap_append, batch, folds, levelEvents]
  by_cases last : i + 1 = s.levels.size <;>
    simp only [last, ↓reduceIte, List.flatMap_cons, List.flatMap_nil, Message.events,
      read_default p.levels i pi, read_default d.levels i di, List.append_nil, List.nil_append,
      List.append_assoc] <;> cases p.levels[i]!.message <;> rfl

/-- For a valid schedule, a shaped proof and shaped draws, the events of the reads, in read
order, are `openingEvents`. The positions do not matter, since the rows and siblings reads have
no events after them.
`crates/binary-jolt-verifier/src/whir/verify/body/ordered.rs::Messages::run` -/
theorem layout_events {schedule : Schedule} {proof : Opening} {drawn : Draws}
    {positions : Array (Array Nat)} (hValid : schedule.valid) (hProof : proof.Shaped schedule)
    (hDrawn : drawn.Shaped schedule) :
    (layout schedule positions).flatMap (Message.events schedule proof drawn) =
      openingEvents schedule proof drawn := by
  have closing :
      (schedule.closingBits.toList.zipIdx.map fun (bits, j) =>
        (⟨.closing, schedule.levels.size, j, 2, 16, bits⟩ : Message)).flatMap
          (Message.events schedule proof drawn) =
        roundEvents schedule.closingBits proof.closingRounds proof.closingNonces
          (drawn.closing.map .scalar) := by
    rw [List.flatMap_map, roundEvents, hProof.closing, Schedule.res]
    apply indexed
    intro j _
    rfl
  have levels :
      (schedule.levels.toList.zipIdx.flatMap fun (level, i) =>
        levelLayout schedule i level (positions[i]?.getD #[])).flatMap
          (Message.events schedule proof drawn) =
        (List.range schedule.levels.size).flatMap fun i =>
          levelEvents schedule i proof.levels[i]! drawn.levels[i]! := by
    rw [List.flatMap_assoc]
    apply indexed
    intro i hi
    exact level_events hValid hProof hDrawn i hi _
  simp only [layout, List.flatMap_append, List.flatMap_cons, closing, levels, openingEvents,
    Message.events, List.append_assoc]

end BinaryJoltQed.Verifier.Whir
