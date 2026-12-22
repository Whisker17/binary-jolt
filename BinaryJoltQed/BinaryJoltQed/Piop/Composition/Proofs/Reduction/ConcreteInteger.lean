import Batteries.Tactic.OpenPrivate
import BinaryJoltQed.Piop.Composition.Proofs.Reduction.EnclosingInteger
import BinaryJoltQed.Piop.Composition.Proofs.Reduction.OuterRegistration

/-!
# Independent reserved M builders on one transcript

Reindexing the five native routers changes only the gather index of their
slot statement. This identifies the transported pieces with the second
builder before running either script. Coverage supplies one response and
datum to the load and store reader, including on a rejected registration.
-/

noncomputable section

namespace BinaryJoltQed.Piop.Composition.Epoch1.CrossingRegistration

open Interactive Interaction PFunctor Verifier Verifier.Transcript Router.Cycles
open Integer.Bridge
open Router.Slots.Virtual (RoutedGather)
open Straddle (Family)
open Choreo (VerifierCheck)
open private readBoth both_eval from
  BinaryJoltQed.Piop.Composition.Proofs.Reduction.OuterRegistration
open private Aligned unprefix from
  BinaryJoltQed.Piop.Composition.Proofs.Reduction.PairedInteger

namespace IntegerHost

open private forGathers configurationAt targets from
  BinaryJoltQed.Piop.Composition.Proofs.Reduction.IntegerHost
open private enclosingMoves paired_scripts from
  BinaryJoltQed.Piop.Composition.Proofs.Reduction.EnclosingInteger

variable {B : OracleBundle} {b : BridgeView B} {p : Placement (committedTable b)}

private theorem pieces_ext {gs : List (RoutedGather B)}
    (x y : CycleParts (cycleOracles b) p.frame gs)
    (native : x.native = y.native) (ports : x.ports = y.ports)
    (keys : x.straddles = y.straddles) : x = y := by
  cases x
  cases y
  dsimp only at native ports keys
  cases native
  cases ports
  cases keys
  rfl

-- On the nonempty branch the slot projection is always VirtualOutput.toOutput.
-- Split the optional link phase separately from the gather list.
set_option maxHeartbeats 800000 in
private theorem transport_gathers (b : BridgeView B) (p : Placement (committedTable b))
    {gs hs : List (RoutedGather B)} (len : gs.length = hs.length) :
    (forGathers b p gs).transport len = forGathers b p hs := by
  cases gs <;> cases hs
  · rfl
  · simp at len
  · simp at len
  · rename_i g gs h hs
    have links (phase : Option LinkPhase) :
        targets b p (g :: gs) phase = targets b p (h :: hs) phase := by
      cases phase <;> rfl
    have native : configurationAt b p (g :: gs) = configurationAt b p (h :: hs) :=
      congrArg (fun t => { configurationAt b p (g :: gs) with linkClaimsAt := t })
        (links (families p.frame).phase)
    exact pieces_ext (p := p) ((forGathers b p (g :: gs)).transport len)
      (forGathers b p (h :: hs)) native rfl rfl

set_option maxRecDepth 16384 in
set_option maxHeartbeats 1200000 in
private theorem concrete_aligned (front : IntegerLayout p) (fit : BridgeShape p)
    (pointer : ℕ → ℕ) (certificate : PointerCertificateView b) (access : FrontAccess front)
    (cov : Coverage b) (xs : Selections p.frame) (ρ σ : Family → ℕ → ℕ) (d : B.Data) :
    let batch := fun route => withM front pointer fit certificate access
      (Placed.fixed p b.bytecode route) cov xs (parts front pointer route cov xs)
    Aligned (enclosingMoves front 5).spec [] [] d d (batch ρ) (batch σ) := by
  intro batch
  let first := fromM front pointer cov
  let left := parts front pointer ρ cov xs
  let right := Placed.fixed p b.bytecode σ
  have same : transportParts (oracles := cycleOracles b) p b.bytecode first xs ρ σ left =
      parts front pointer σ cov xs :=
    transport_gathers b p (register_observables p b.bytecode first xs ρ σ).2.2.2.1
  let compareRight := fun pieces : CycleParts (cycleOracles b) p.frame
      (register first right xs).gathers =>
    Aligned (enclosingMoves front 5).spec [] [] d d (batch ρ)
      (withM front pointer fit certificate access right cov xs pieces)
  exact (congrArg compareRight same).mp
    (paired_scripts front access fit pointer cov xs ρ σ left certificate d)

set_option maxHeartbeats 800000 in
/-- On the common five-router wire both routes use their own builder. The
schedule witnesses work for every coverage return and selection. The evaluation
includes all checks even when a prefix rejects. Only the crossing pointers vary.
`crates/binary-jolt-verifier/src/verifier/lanes.rs::RouterSession::read_cycles` -/
theorem concrete_integer (front : IntegerLayout p) (fit : BridgeShape p)
    (pointer : ℕ → ℕ) (certificate : PointerCertificateView b) (access : FrontAccess front)
    (d : B.Data) :
    let wire := (enclosingMoves front 5).spec
    let batch := fun ρ cov xs => withM front pointer fit certificate access
      (Placed.fixed p b.bytecode ρ) cov xs (parts front pointer ρ cov xs)
    ∃ runs : ∀ ρ cov xs, (batch ρ cov xs).Follows wire,
      ∀ (ρ σ : Family → ℕ → ℕ) (cov : Coverage b) (xs : Selections p.frame)
        (data : B.Data) (tr : OracleTranscript wire),
        ((batch ρ cov xs).run wire (runs ρ cov xs)).eval data tr =
          ((batch σ cov xs).run wire (runs σ cov xs)).eval data tr := by
  intro wire batch
  let runs : ∀ ρ cov xs, (batch ρ cov xs).Follows wire :=
    (enclosing_integer front d).1 fit pointer certificate access
  refine ⟨runs, ?_⟩
  intro ρ σ cov xs data tr
  have same := concrete_aligned front fit pointer certificate access cov xs ρ σ data
  exact (unprefix (prior := []) (prior' := []) rfl
    (same (runs ρ cov xs) (runs σ cov xs) tr)).1

private theorem coverage_keeps (b : BridgeView B) (d : B.Data)
    (tr : OracleTranscript (coverageProtocolSpec b.logRecords b.registration.endpointCount)) :
    let q := (coverageProtocol b b.registration.endpointValues).eval d tr
    q.1 = [] ∧ q.2.2 = d := by
  obtain ⟨point, coefficients, ⟨⟩⟩ := tr
  exact ⟨rfl, rfl⟩

private theorem registration_eval {X : Type} {s tail : OracleProtocolSpec}
    (p : Placement (committedTable b)) (src : Sources B) (first : Script B B X s)
    (next : X → Selections p.frame → Script B .empty Unit tail) (d : B.Data)
    (tr : OracleTranscript (FreeM.append s fun _ => bothSpec p.frame tail)) :
    let split := Generic.Transcript.split s (fun _ => bothSpec p.frame tail) tr
    let q := first.eval d split.1
    let reply := readBoth p.frame tail split.2
    let stop := Batches.discard B ()
    let last := reply.toOption.elim
      ((Choreo.check "misaligned value identity" false stop).eval q.2.2 ⟨⟩)
      (fun path => (next q.2.1 path.1).eval q.2.2 path.2)
    (first.bind fun x => both p src stop (next x)).eval d tr = (q.1 ++ last.1, last.2) := by
  intro split q reply stop last
  conv_lhs => rw [← Generic.Transcript.append_split s (fun _ => bothSpec p.frame tail) tr]
  refine (Choreo.eval_bind first (fun x => both p src stop (next x)) d split.1 split.2).trans ?_
  exact congrArg (fun u : List VerifierCheck × Unit × OracleBundle.empty.Data =>
    (q.1 ++ u.1, u.2)) (both_eval p src stop (next q.2.1) q.2.2 split.2)

private theorem m_first (front : IntegerLayout p) (pointer : ℕ → ℕ) (cov : Coverage b)
    (src : Sources B) (xs : Selections p.frame) :
    let first := fromM front pointer cov
    let weights := gatherWeight b.registration b.live cov.membershipPoint cov.coefficients
    (register first src xs).gathers =
      mGathers b weights cov.gatherValues pointer ++
        ((xs.load.entry src).toList ++ (xs.store.entry src).toList).flatMap
          (fun c => [c.gather, c.ram]) := by
  intro first weights
  have prefixEq : first.provider.toList.flatMap Join.Provider.gathers =
      mGathers b weights cov.gatherValues pointer :=
    List.append_nil (mGathers b weights cov.gatherValues pointer)
  exact (gather_order src first xs).trans
    (congrArg (fun gs => gs ++ (register first src xs).crossings.flatMap
      (fun c => [c.gather, c.ram])) prefixEq)

set_option maxRecDepth 16384 in
set_option maxHeartbeats 1200000 in
/-- Coverage uses the registered endpoints. Its return fixes the M gathers
before load and store, independently of the crossing routes. A bad message
stops before its coefficients. On success the two concrete builders run on
the same checked selections, returned datum and unread five-router wire.
The complete typed evaluations agree, including the ordered failure checks.
`crates/binary-jolt-verifier/src/verifier/commitments/stream.rs::read_body`,
`crates/binary-jolt-verifier/src/bitz/bridge/coverage.rs::RegisteredCoverage::register`,
`crates/binary-jolt-verifier/src/bitz/bridge/straddle.rs::ValuePoint::register` -/
theorem registered_integer (front : IntegerLayout p) (fit : BridgeShape p)
    (pointer : ℕ → ℕ) (certificate : PointerCertificateView b) (access : FrontAccess front)
    (d : B.Data) :
    let wire := (enclosingMoves front 5).spec
    let src := fun ρ => Placed.fixed p b.bytecode ρ
    let batch := fun ρ cov xs => withM front pointer fit certificate access
      (src ρ) cov xs (parts front pointer ρ cov xs)
    let s := coverageProtocolSpec b.logRecords b.registration.endpointCount
    ∃ runs : ∀ ρ cov xs, (batch ρ cov xs).Follows wire,
      let registered := fun ρ => fromCoverage front pointer fit certificate access
        (src ρ) (parts front pointer ρ) wire (runs ρ)
      ∀ tr : OracleTranscript (FreeM.append s fun _ => bothSpec p.frame wire),
        let split := Generic.Transcript.split s (fun _ => bothSpec p.frame wire) tr
        let q := (coverageProtocol b b.registration.endpointValues).eval d split.1
        let cov := q.2.1
        let reply := readBoth p.frame wire split.2
        let stop := (Choreo.check "misaligned value identity" false
          (Batches.discard B ())).eval q.2.2 ⟨⟩
        let last := fun ρ => reply.toOption.elim stop fun path =>
          ((batch ρ cov path.1).run wire (runs ρ cov path.1)).eval q.2.2 path.2
        (q.1 = [] ∧ q.2.2 = d) ∧
        (∀ ρ (xs : Selections p.frame),
          let weights := gatherWeight b.registration b.live cov.membershipPoint cov.coefficients
          (register (fromM front pointer cov) (src ρ) xs).gathers =
            mGathers b weights cov.gatherValues pointer ++
              ((xs.load.entry (src ρ)).toList ++ (xs.store.entry (src ρ)).toList).flatMap
                (fun c => [c.gather, c.ram])) ∧
        (∀ ρ, (registered ρ).eval d tr = (q.1 ++ (last ρ).1, (last ρ).2)) ∧
        ∀ ρ σ, (registered ρ).eval d tr = (registered σ).eval d tr := by
  intro wire src batch s
  obtain ⟨runs, agree⟩ := concrete_integer front fit pointer certificate access d
  refine ⟨runs, ?_⟩
  intro registered tr split q cov reply stop last
  have evaluate (ρ : Family → ℕ → ℕ) :
      (registered ρ).eval d tr = (q.1 ++ (last ρ).1, (last ρ).2) :=
    registration_eval (s := s) (tail := wire) p (src ρ)
      (coverageProtocol b b.registration.endpointValues)
      (fun c xs => (batch ρ c xs).run wire (runs ρ c xs)) d tr
  refine ⟨coverage_keeps b d split.1, fun ρ xs => m_first front pointer cov (src ρ) xs,
    evaluate, ?_⟩
  intro ρ σ
  have equal : last ρ = last σ := by
    unfold last
    cases reply.toOption with
    | none => rfl
    | some path => exact agree ρ σ cov path.1 q.2.2 path.2
  exact (evaluate ρ).trans ((congrArg
    (fun u : List VerifierCheck × Unit × OracleBundle.empty.Data => (q.1 ++ u.1, u.2))
    equal).trans (evaluate σ).symm)

end IntegerHost

end BinaryJoltQed.Piop.Composition.Epoch1.CrossingRegistration
