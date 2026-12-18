import BinaryJoltQed.Verifier.Chain.Proofs.Aliases
import BinaryJoltQed.Verifier.Chain.Proofs.Producer

/-!
# Executable verifier for public RV64I proofs

`verify` checks a standalone proof against a statement with a trusted public program.
`Chain.verify_sound` relates acceptance to the seven batch replays and the transparent opening at the late column draw.

`Decode.fixtureHeader` supplies the offset for `Decode.body`, which reads the whole execution stream, each nonce at its draw or round, before the stages run.
The stage tests also use `SpartanOuter.decode`, `Slots.decode` and `Stages.readStage`. The chain uses only `Decode.Body` and earlier outputs.

`Chain.run_sound_prefix` proves the stage conclusions for every completed prefix.
`Chain.producer_point_eq` covers every flow edge. `Chain.alias_point_eq` identifies the canonical producer within its batch.
-/

namespace BinaryJoltQed.Verifier.Chain

open BinaryJoltQed.Protocol Stages Transcript

variable {a : Admitted}

private theorem bind_ok {α β ε : Type} {x : Except ε α} {f : α → Except ε β} {b : β}
    (h : (x >>= f) = .ok b) : ∃ y, x = .ok y ∧ f y = .ok b := by
  cases x with
  | error => cases h
  | ok y => exact ⟨y, rfl, h⟩

private theorem map_ok {α ε ε' : Type} {x : Except ε α} {f : ε → ε'} {y : α}
    (h : x.mapError f = .ok y) : x = .ok y := by
  cases x with
  | error => cases h
  | ok => cases h; rfl

/-- The late draw starts from the state after reduction. The scheme checks all folded partials with the retained digest. -/
theorem finish_ok {m : Decode.Body a} {t : Trace a} {st : Transparent.State}
    {d d' : Duplex} {draws : Array F128}
    (h : (finish st m t).runDuplex d = .ok ((), d', draws)) :
    ∃ ρ, drawDuplex 8 d = .ok (ρ, d') ∧
      Transparent.checkOpening st (t.reduce.2.opening ρ.toArray) m.opening = .ok () := by
  change (FS.draw 8 fun ρ => Transparent.verifyOpening () st (t.reduce.2.opening ρ.toArray)
    m.opening).runDuplexFrom d #[] = .ok ((), d', draws) at h
  rw [FS.runDuplexFrom] at h
  split at h
  · cases h
  · rename_i ρ next hd
    unfold Transparent.verifyOpening at h
    split at h
    · cases h
    · rename_i he
      rw [FS.runDuplexFrom] at h
      cases h
      exact ⟨ρ, hd, he⟩

/-- Every accepted proof has an admitted body and seven accepting stages at the duplex challenges.
The verifier checks the transparent table against the same commitment at the final column draw. -/
theorem verify_sound {s : Statement} {proof : ByteArray} (h : verify s proof = .ok ()) :
    ∃ (header : Decode.Header) (off : Nat) (a : Admitted) (m : Decode.Body a)
        (cm : Vector UInt8 32) (init after stop : Duplex) (t : Trace a) (draws : Array F128)
        (cs : Cuts) (ρ : Vector F128 8),
      Decode.fixtureHeader proof = .ok (header, off) ∧ admitChecks s header = .ok a ∧
      Decode.body a proof off = .ok m ∧ Transparent.readCommitment header.commitment ⟨a.logT⟩ = some cm ∧
      a.preamble = .ok init ∧
      (run a m).runDuplex (init.absorb (Msg.digest cm).encode) = .ok (t, after, draws) ∧
      cs.start = draws.toList ∧ cs.reduce = [] ∧ Prefix m t 7 cs ∧ Sound m t 7 cs ∧
      drawDuplex 8 after = .ok (ρ, stop) ∧
      Transparent.checkOpening (⟨a.logT⟩, cm) (t.reduce.2.opening ρ.toArray) m.opening = .ok () ∧
      t.read.2.vectors.finish = .ok () := by
  unfold verify at h
  have h := map_ok h
  unfold check at h
  obtain ⟨⟨header, off⟩, hh, h⟩ := bind_ok h
  obtain ⟨a, ha, h⟩ := bind_ok h
  obtain ⟨m, hm, h⟩ := bind_ok h
  dsimp only at h
  split at h
  · rename_i cm hcm
    obtain ⟨init, hi, h⟩ := bind_ok h
    obtain ⟨⟨st, start, _⟩, hc, h⟩ := bind_ok h
    have hc := map_ok hc
    rw [Transparent.runDuplex_verifyCommit] at hc
    split at hc
    · cases hc
      obtain ⟨⟨t, after, draws⟩, hr, h⟩ := bind_ok h
      obtain ⟨⟨⟨⟩, stop, _⟩, hf, h⟩ := bind_ok h
      have hr := map_ok hr
      obtain ⟨cuts, hstart, hend, hp, hs⟩ := run_sound hr
      obtain ⟨ρ, hd, ho⟩ := finish_ok (map_ok hf)
      exact ⟨header, off, a, m, cm, init, after, stop, t, draws, cuts, ρ, map_ok hh,
        map_ok ha, map_ok hm, hcm, map_ok hi, hr, hstart, hend, hp, hs, hd, ho, map_ok h⟩
    · cases hc
  · cases h

end BinaryJoltQed.Verifier.Chain
