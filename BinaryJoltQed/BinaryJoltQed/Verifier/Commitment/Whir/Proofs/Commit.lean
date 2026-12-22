import BinaryJoltQed.Verifier.Commitment.Whir.Proofs.Checks
import BinaryJoltQed.Verifier.Commitment.Whir.Proofs.Trace

/-!
# The WHIR commitment

The root precedes the sample challenges. Pairing those challenges with the sample values
gives the state that the verifier retains for the opening.
-/

namespace BinaryJoltQed.Verifier.Whir

open Transcript

private theorem replay_elements {n : Nat} {xs rest : List F128} {points : Array F128}
    (h : (drawElements n).runReplay xs = .ok (points, rest)) :
    xs = points.toList ++ rest ∧ points.size = n := by
  induction n generalizing xs points rest with
  | zero =>
    change Except.ok (#[], xs) = (Except.ok (points, rest) : Except (Failure Error) _) at h
    cases h
    simp
  | succ n ih =>
    rw [drawElements, FS.runReplay_bind] at h
    cases xs with
    | nil => contradiction
    | cons a xs =>
      have step : (challenge (ε := Error)).runReplay (a :: xs) = .ok (a, xs) := rfl
      rw [step] at h
      simp only [FS.runReplay_bind] at h
      split at h
      · rename_i ps ys hp
        obtain ⟨rfl, size⟩ := ih hp
        change Except.ok (#[a] ++ ps, ys) = (Except.ok (points, rest) : Except (Failure Error) _) at h
        cases h
        simp [size, Nat.add_comm]
      · contradiction

private theorem commit_path {suite : HashSuite} {g : BitsGeometry} {c : Commitment} {s : Schedule}
    {points : Array F128} (h : checkCommitment g c = .ok s) (hn : points.size = c.samples.size) :
    Path (commit suite g c) (commitEvents c points) points.toList
      ⟨suite, g, c.root, points.zip c.samples, s, c.parameters⟩ := by
  have path := Path.elements points
  rw [hn] at path
  have samples := path.bind (k := fun ps => do
    absorbFields c.samples
    pure (ps.zip c.samples)) ((Path.fields c.samples).bind
      (k := fun _ => pure (points.zip c.samples)) (.pure _))
  have state := samples.bind (k := fun ps =>
    pure (⟨suite, g, c.root, ps, s, c.parameters⟩ : State)) (.pure _)
  simp only [List.append_nil] at state
  rw [commit, h]
  exact .absorb state

/-- A commit that replays successfully finds a schedule, takes one draw per commit sample and
leaves a well-formed state with the drawn points paired with the claimed values.
`crates/binary-jolt-verifier/src/whir/verify.rs::WhirBits::commit_with_context` -/
theorem commit_sound {suite : HashSuite} {geometry : BitsGeometry} {commitment : Commitment}
    {draws rest : List F128} {state : State}
    (hRun : (commit suite geometry commitment).runReplay draws = .ok (state, rest)) :
    ∃ (schedule : Schedule) (points : Array F128),
      publicTrace commitment.parameters geometry = some schedule ∧
      draws = points.toList ++ rest ∧ points.size = commitment.samples.size ∧
      commitment.samples.size = schedule.commitSamples ∧ state.WellFormed ∧
      state = ⟨suite, geometry, commitment.root, points.zip commitment.samples, schedule,
        commitment.parameters⟩ := by
  unfold commit at hRun
  cases h : checkCommitment geometry commitment with
  | error e => rw [h] at hRun; contradiction
  | ok s =>
    obtain ⟨lookup, count⟩ := checkCommitment_eq_ok_iff.mp h
    obtain ⟨valid, rows, _⟩ := publicTrace_valid lookup
    rw [h] at hRun
    have original := hRun
    change (drawSamples commitment.samples >>= fun ps =>
      pure (⟨suite, geometry, commitment.root, ps, s, commitment.parameters⟩ : State)).runReplay
        draws = .ok (state, rest) at hRun
    rw [drawSamples, FS.runReplay_bind, FS.runReplay_bind] at hRun
    cases hd : (drawElements commitment.samples.size).runReplay draws with
    | error => rw [hd] at hRun; contradiction
    | ok pair =>
      obtain ⟨points, suffix⟩ := pair
      obtain ⟨drawn, size⟩ := replay_elements hd
      have good := (commit_path (suite := suite) h size).replay suffix
      rw [← drawn, commit, h] at good
      have eq := Prod.mk.inj (Except.ok.inj (original.symm.trans good))
      obtain ⟨rfl, rfl⟩ := eq
      exact ⟨s, points, lookup, drawn, size, count,
        ⟨lookup, valid, rows, by simp [size, count]⟩, rfl⟩

/-- The commit program accepts on the duplex exactly when the lookup finds a schedule with the
commitment's sample count and the transcript follows `commitEvents`. The draws are the sample
points.
`crates/binary-jolt-verifier/src/whir/verify.rs::WhirBits::commit_with_context` -/
theorem commit_iff {suite : HashSuite} {geometry : BitsGeometry} {commitment : Commitment}
    {state : State} {start finish : Duplex} {draws : Array F128} :
    (commit suite geometry commitment).runDuplex start = .ok (state, finish, draws) ↔
      ∃ schedule, publicTrace commitment.parameters geometry = some schedule ∧
        commitment.samples.size = schedule.commitSamples ∧
        draws.size = commitment.samples.size ∧
        state = ⟨suite, geometry, commitment.root, draws.zip commitment.samples, schedule,
          commitment.parameters⟩ ∧
        Follows start (commitEvents commitment draws) finish := by
  constructor
  · intro hRun
    obtain ⟨s, points, lookup, eq, size, count, _, rfl⟩ :=
      commit_sound (FS.runReplay_of_runDuplex _ [] hRun)
    have same : draws = points := Array.toList_inj.mp (by simpa using eq)
    subst points
    have path := commit_path (suite := suite)
      (checkCommitment_eq_ok_iff.mpr ⟨lookup, count⟩) size
    exact ⟨s, lookup, count, size, rfl, ((path.duplex rfl).mp hRun).1⟩
  · rintro ⟨s, lookup, count, size, rfl, hf⟩
    exact (commit_path (checkCommitment_eq_ok_iff.mpr ⟨lookup, count⟩) size).run rfl hf

/-- An accepted commit performs exactly the events of `commitEvents`.
`crates/binary-jolt-verifier/src/whir/verify.rs::WhirBits::commit_with_context` -/
theorem commit_trace {suite : HashSuite} {geometry : BitsGeometry} {commitment : Commitment}
    {state : State} {start finish : Duplex} {draws : Array F128}
    (hRun : (commit suite geometry commitment).runDuplex start = .ok (state, finish, draws)) :
    observed (commit suite geometry commitment) start = commitEvents commitment draws := by
  obtain ⟨s, lookup, count, size, rfl, _⟩ := commit_iff.mp hRun
  have path := commit_path (suite := suite)
    (checkCommitment_eq_ok_iff.mpr ⟨lookup, count⟩) size
  exact ((path.duplex rfl).mp hRun).2

end BinaryJoltQed.Verifier.Whir
