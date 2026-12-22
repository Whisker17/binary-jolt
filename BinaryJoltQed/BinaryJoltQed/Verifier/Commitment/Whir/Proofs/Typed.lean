import BinaryJoltQed.Verifier.Commitment.Whir.Proofs.Fill
import BinaryJoltQed.Verifier.Commitment.Whir.Proofs.Sites
import BinaryJoltQed.Verifier.Commitment.Whir.Proofs.Walk

/-!
# The typed opening

The branch for a prescribed draw list determines the accepted value and the events
of a run. On rejection, the active events identify the last attempted site.
-/

namespace BinaryJoltQed.Verifier.Whir

open Transcript

/-- On a well-formed state, an opening that replays successfully consumes the draws of some
`Draws`, accepts for them and returns `openedOf`.
`crates/binary-jolt-verifier/src/whir/verify.rs::WhirBits::opening_body` -/
theorem opening_sound {state : State} {request : BitsOpening} {typed : TypedOpening}
    {opened : Opened} {draws rest : List F128} (hState : state.WellFormed)
    (hRun : (opening state request typed).runReplay draws = .ok (opened, rest)) :
    ∃ drawn : Draws, draws = drawn.flatten ++ rest ∧ Accepts state request typed.proof drawn ∧
      opened = openedOf state request typed.proof drawn := by
  obtain ⟨d, pad, extra, hd, agree⟩ := Draws.complete state.schedule draws
  obtain ⟨ok, eq, consumed⟩ :=
    (WalkProof.opening_branch hState request typed hd).replay agree hRun
  exact ⟨d, consumed, ok, eq⟩

/-- On a well-formed state, the typed opening accepts on the duplex exactly when its draws parse
as some `Draws` for which the opening is accepted. It must return `openedOf`, and the transcript
must follow `openingEvents`.
`crates/binary-jolt-verifier/src/whir/verify.rs::WhirBits::opening_body` -/
theorem opening_iff {state : State} {request : BitsOpening} {typed : TypedOpening}
    {opened : Opened} {start finish : Duplex} {draws : Array F128} (hState : state.WellFormed) :
    (opening state request typed).runDuplex start = .ok (opened, finish, draws) ↔
      ∃ drawn : Draws, draws.toList = drawn.flatten ∧ Accepts state request typed.proof drawn ∧
        opened = openedOf state request typed.proof drawn ∧
        Follows start (openingEvents state.schedule typed.proof drawn) finish := by
  constructor
  · intro run
    obtain ⟨d, eq, acc, rfl⟩ := opening_sound hState (FS.runReplay_of_runDuplex _ [] run)
    simp only [List.append_nil] at eq
    have path := (WalkProof.opening_branch hState request typed acc.draws).path acc
    exact ⟨d, eq, acc, rfl, ((path.duplex eq).mp run).1⟩
  · rintro ⟨d, eq, acc, rfl, follows⟩
    exact ((WalkProof.opening_branch hState request typed acc.draws).path acc).run eq follows

/-- An accepted typed opening performs exactly the events of `openingEvents` for its draws.
`crates/binary-jolt-verifier/src/whir/verify/body.rs::Walk` -/
theorem opening_trace {state : State} {request : BitsOpening} {typed : TypedOpening}
    {opened : Opened} {start finish : Duplex} {draws : Array F128} {drawn : Draws}
    (hState : state.WellFormed)
    (hRun : (opening state request typed).runDuplex start = .ok (opened, finish, draws))
    (hShaped : drawn.Shaped state.schedule) (hDraws : draws.toList = drawn.flatten) :
    observed (opening state request typed) start =
      openingEvents state.schedule typed.proof drawn := by
  obtain ⟨d, eq, acc, rfl, _⟩ := (opening_iff hState).mp hRun
  have same := (Draws.flatten_inj (suffix := []) (otherSuffix := []) acc.draws hShaped
    (by simp only [List.append_nil, ← eq, ← hDraws])).1
  subst drawn
  have path := (WalkProof.opening_branch hState request typed acc.draws).path acc
  exact ((path.duplex eq).mp hRun).2

/-- On a well-formed state, the events of any typed opening run, accepted or not, are a prefix
of `openingEvents` for some shaped draws. For the streaming walk, `openingStream_failed_site`
in `Sound.lean` shows that the last observed event records the rejected nonce when a proof
of work fails.
`crates/binary-jolt-verifier/src/whir/verify/body.rs::Walk` -/
theorem opening_observed_prefix {state : State} {request : BitsOpening} {typed : TypedOpening}
    {start : Duplex} (hState : state.WellFormed) :
    ∃ drawn : Draws, drawn.Shaped state.schedule ∧
      observed (opening state request typed) start <+:
        openingEvents state.schedule typed.proof drawn := by
  obtain ⟨d, pad, extra, hd, agree⟩ := Draws.complete state.schedule
    (answers (observed (opening state request typed) start))
  exact ⟨d, hd, ((WalkProof.opening_branch hState request typed hd).observe agree).1⟩

/-- On a well-formed state, the only transcript failure of the typed opening is a rejected proof
of work, which Rust reports as `PhaseProofOfWork`. Every draw fits, and every difficulty is at
most `maxScheduleBits`, so every checked nonce has the right shape.
`crates/binary-jolt-verifier/src/whir/verify.rs::check_site` -/
theorem opening_transcript_error {state : State} {request : BitsOpening} {typed : TypedOpening}
    {start : Duplex} {error : TranscriptError} (hState : state.WellFormed)
    (hRun : (opening state request typed).runDuplex start = .error (.transcript error)) :
    error = .grindRejected := by
  obtain ⟨d, pad, extra, hd, agree⟩ := Draws.complete state.schedule
    (answers (observed (opening state request typed) start))
  have run := (WalkProof.opening_branch hState request typed hd).observe agree
  exact (run.2 #[] error hRun).1

/-- On a well-formed state, a rejected proof of work in the typed opening is Rust's
`PhaseProofOfWork` at the last active site. The active events are the first `n` sites of
`Schedule.grindSites`, each with its difficulty and the proof's nonce at that site, and the
failed site is site `n - 1`.
`crates/binary-jolt-verifier/src/whir/verify.rs::check_site`,
`crates/binary-jolt-verifier/src/whir/params.rs::Schedule::grind_sites` -/
theorem opening_failed_site {state : State} {request : BitsOpening} {typed : TypedOpening}
    {start : Duplex} (hState : state.WellFormed)
    (hRun : (opening state request typed).runDuplex start = .error (.transcript .grindRejected)) :
    ∃ n, 0 < n ∧ n ≤ state.schedule.grindSites.length ∧
      (∀ site ∈ state.schedule.grindSites.take n, (typed.proof.nonceAt site.1).isSome) ∧
      active (observed (opening state request typed) start) =
        (state.schedule.grindSites.take n).map fun site =>
          (site.2, ((typed.proof.nonceAt site.1).getD 0).toUInt64) := by
  obtain ⟨d, pad, extra, hd, agree⟩ := Draws.complete state.schedule
    (answers (observed (opening state request typed) start))
  obtain ⟨pre, err⟩ := (WalkProof.opening_branch hState request typed hd).observe agree
  have ne := (err #[] _ hRun).2
  cases ht : checkTyped state typed with
  | error e =>
    rw [opening, ht] at ne
    exact (ne rfl).elim
  | ok u =>
    cases u
    exact Sites.active_prefix hState.valid ((checkTyped_eq_ok_iff hState).mp ht).2 pre ne

end BinaryJoltQed.Verifier.Whir
