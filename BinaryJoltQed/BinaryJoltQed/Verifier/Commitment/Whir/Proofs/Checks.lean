import Batteries.Tactic.OpenPrivate
import BinaryJoltQed.Verifier.Commitment.Whir.Defs.Run
import BinaryJoltQed.Verifier.Commitment.Whir.Series
import BinaryJoltQed.Verifier.Commitment.Whir.Schedule

/-!
# Checks before a WHIR walk

The checks on the two arrays in each loop cover exactly the scheduled indices.
-/

namespace BinaryJoltQed.Verifier.Whir

open Transcript
open private checkRowExponent columnHigh from BinaryJoltQed.Verifier.Commitment.Whir.Defs.Check

/-- `nonceOk` decides `NonceOk`.
`crates/binary-jolt-verifier/src/whir/wire.rs::validate_nonce` -/
theorem nonceOk_iff {bits : Nat} {nonce : Option UInt32} :
    nonceOk bits nonce = true ↔ NonceOk bits nonce := by
  cases nonce <;> simp [nonceOk, NonceOk]

private theorem ok_bind {α β : Type} {x : α} {f : α → Except Error β} :
    (Except.ok x >>= f) = f x := rfl

private theorem unit_bind {α : Type} {x : Except Error Unit} {f : Unit → Except Error α}
    {a : α} : (x >>= f) = .ok a ↔ x = .ok () ∧ f () = .ok a := by
  cases x with
  | error => simp [Bind.bind, Except.bind]
  | ok u => cases u; simp [Bind.bind, Except.bind]

private theorem nonce_check {b : Nat} {n : Option UInt32} {site : Site} :
    checkNonce b n site = .ok () ↔ NonceOk b n := by
  by_cases h : nonceOk b n = true <;> simp [checkNonce, h, ← nonceOk_iff, pure, Except.pure, throw, throwThe, MonadExceptOf.throw]

private theorem length_check {part : Part} {n m : Nat} :
    checkLength part n m = .ok () ↔ m = n := by
  rw [show (m = n) = (n = m) from propext eq_comm]
  by_cases h : n = m <;>
    simp [checkLength, h, pure, Except.pure, throw, throwThe, MonadExceptOf.throw]

private theorem zip_indices {α β : Type} {a : Array α} {b : Array β} (h : a.size = b.size)
    (P : α → β → Nat → Prop) :
    (∀ t ∈ (a.toList.zip b.toList).zipIdx.map (fun ((x, y), i) => (x, y, i)),
      P t.1 t.2.1 t.2.2) ↔ ∀ i (hi : i < a.size), P a[i] (b[i]'(by omega)) i := by
  rw [List.forall_mem_iff_getElem]
  simp only [List.getElem_map, List.getElem_zipIdx, List.getElem_zip, Array.getElem_toList,
    Nat.zero_add]
  constructor
  · intro all i hi
    exact all i (by simp [← h, hi])
  · intro all i hi
    exact all i (by simpa [← h] using hi)

private theorem loop_ok {α : Type} (xs : List α) (c : α → Except Error Unit) :
    (forIn xs PUnit.unit fun x _ => do
      c x
      pure (ForInStep.yield PUnit.unit)) = .ok PUnit.unit ↔ ∀ x ∈ xs, c x = .ok () := by
  induction xs with
  | nil => simp [pure, Except.pure]
  | cons x xs ih =>
    rw [List.forIn_cons, List.forall_mem_cons]
    cases h : c x with
    | error e => simp [Bind.bind, Except.bind]
    | ok u =>
      cases u
      simp only [true_and]
      exact ih

private theorem nonce_loop {bits : Array Nat} {nonces : Array (Option UInt32)}
    (h : bits.size = nonces.size) (site : Nat → Site) :
    (forIn ((bits.toList.zip nonces.toList).zipIdx.map (fun ((b, n), j) => (b, n, j)))
      PUnit.unit fun (t : Nat × Option UInt32 × Nat) _ => do
        checkNonce t.1 t.2.1 (site t.2.2)
        pure (ForInStep.yield PUnit.unit)) = .ok PUnit.unit ↔
      ∀ j (hj : j < bits.size), NonceOk bits[j] (nonces[j]'(by omega)) := by
  have e := loop_ok ((bits.toList.zip nonces.toList).zipIdx.map (fun ((b, n), j) => (b, n, j)))
    (fun t => checkNonce t.1 t.2.1 (site t.2.2))
  simp only [nonce_check] at e
  exact e.trans (zip_indices h (fun b n _ => NonceOk b n))

private theorem message_ok (s : Schedule) (i : Nat) (l : Level) (m : LevelMessage)
    (hi : i < s.levels.size) (tail : Except Error Unit) :
    (match m, (i + 1 == s.levels.size) with
      | .next _ overflow samples, false => do
        checkLength .overflow l.overflowLen overflow.size
        checkLength .laneValues (s.samplesBefore (i + 1)) samples.size
        tail
      | .final values overflow, true => do
        checkLength .overflow l.overflowLen overflow.size
        checkLength .finalValues (2 ^ s.res) values.size
        tail
      | .next .., true => do throw (.shape .levels 1 0); tail
      | .final .., false => do throw (.shape .levels 0 1); tail : Except Error Unit) = .ok () ↔
      Codec.MessageOk s i l m ∧ tail = .ok () := by
  have e : (i + 1 < s.levels.size) ↔ i + 1 ≠ s.levels.size := by omega
  cases hb : i + 1 == s.levels.size with
  | false =>
    have h : i + 1 ≠ s.levels.size := by simpa using hb
    cases m <;> simp [h, e, Codec.MessageOk, LevelMessage.overflow, unit_bind,
      length_check, throw, throwThe, MonadExceptOf.throw, and_assoc]
  | true =>
    have h := beq_iff_eq.mp hb
    cases m <;> simp [h, Codec.MessageOk, LevelMessage.overflow, unit_bind,
      length_check, throw, throwThe, MonadExceptOf.throw, and_assoc]

private theorem level_ok {s : Schedule} {l : Level} {i : Nat} {p : LevelProof}
    (hi : i < s.levels.size) (hk : l.foldBits.size = l.k) :
    p.check s i l = .ok () ↔ p.Shaped s i l := by
  have forms : p.rounds.find? (·.isAffine != l.isJohnson) = none ↔
      ∀ r ∈ p.rounds, r.isAffine = l.isJohnson := by
    simp [Array.find?_eq_none]
  have width : (if p.leaves.count ≠ 0 then
        checkLength .leaves l.leafBytes p.leaves.width else pure ()) = .ok () ↔
      (p.leaves.count ≠ 0 → p.leaves.width = l.leafBytes) := by
    by_cases hc : p.leaves.count ≠ 0 <;> simp [hc, length_check, pure, Except.pure]
  unfold LevelProof.check
  by_cases hn : p.roundNonces.size = l.k
  · have ns := nonce_loop (hk.trans hn.symm) (fun j => ⟨.fold, i, j⟩)
    cases hf : p.rounds.find? (·.isAffine != l.isJohnson) with
    | some r =>
      have bad : ¬ p.Shaped s i l := fun h => by
        have := forms.mpr h.forms
        rw [hf] at this
        contradiction
      simp [unit_bind, length_check, bad, throw, throwThe, MonadExceptOf.throw]
    | none =>
      simp only [unit_bind, length_check, nonce_check, hn, true_and]
      erw [ns, message_ok s i l p.message hi]
      rw [unit_bind, nonce_check, width]
      unfold Codec.MessageOk
      constructor
      · rintro ⟨hr, hround, hb, ⟨ho, hm'⟩, hp, hw⟩
        refine ⟨hr, forms.mp hf, hn, ?_, hb, ho, hm', hp, hw⟩
        intro j hj
        rw [getElem!_pos l.foldBits j (by omega)]
        exact hround j (by omega)
      · intro h
        refine ⟨h.rounds, ?_, h.batchNonce, ⟨h.overflow, h.message⟩, h.positionNonce, h.width⟩
        intro j hj
        have hj' := h.roundNonce j (by omega)
        rw [getElem!_pos l.foldBits j hj] at hj'
        exact hj'
  · have bad : ¬ p.Shaped s i l := fun h => hn h.nonces
    cases p.rounds.find? (·.isAffine != l.isJohnson) <;>
      simp [unit_bind, length_check, hn, bad, throw, throwThe, MonadExceptOf.throw]

private theorem level_loop {s : Schedule} {p : Opening} (hv : s.valid)
    (hs : p.levels.size = s.levels.size) :
    (forIn ((p.levels.toList.zip s.levels.toList).zipIdx.map (fun ((x,l),i) => (x,l,i)))
      PUnit.unit fun (t : LevelProof × Level × Nat) _ => do
        LevelProof.check s t.2.2 t.2.1 t.1
        pure (ForInStep.yield PUnit.unit)) = .ok PUnit.unit ↔
      ∀ i (hi : i < s.levels.size), LevelProof.Shaped s i s.levels[i] (p.levels[i]'(by omega)) := by
  have e := (loop_ok ((p.levels.toList.zip s.levels.toList).zipIdx.map
    (fun ((x,l),i) => (x,l,i))) (fun t => t.1.check s t.2.2 t.2.1)).trans
    (zip_indices hs (fun x l i => x.check s i l = .ok ()))
  apply e.trans
  constructor <;> intro h i hi
  · exact (level_ok (l := s.levels[i]) hi (Schedule.fold_count hv (by simp [Array.getElem_mem]))).mp
      (h i (by omega))
  · exact (level_ok (s := s) (i := i) (l := s.levels[i]'(by omega)) (by omega)
      (Schedule.fold_count hv (by simp [Array.getElem_mem]))).mpr
      (h i (by omega))

/-- Under a valid schedule, the typed proof check passes on a proof with scalar closing rounds
exactly when the proof has the schedule's shape.
`crates/binary-jolt-verifier/src/whir/wire.rs::WhirOpeningProof::validate` -/
theorem Opening.check_eq_ok_iff {schedule : Schedule} {proof : Opening}
    (hValid : schedule.valid) (hClosing : proof.closingRounds.all (!·.isAffine) = true) :
    proof.check schedule = .ok () ↔ proof.Shaped schedule := by
  have forms : ∀ r ∈ proof.closingRounds, r.isAffine = false := by
    simp at hClosing
    intro r hr
    obtain ⟨i, hi, rfl⟩ := Array.getElem_of_mem hr
    exact hClosing i hi
  unfold Opening.check
  by_cases hl : proof.levels.size = schedule.levels.size
  · by_cases hn : proof.closingNonces.size = schedule.res
    · have ns := nonce_loop (bits := schedule.closingBits) hn.symm
        (fun j => ⟨.closing, schedule.levels.size, j⟩)
      simp only [unit_bind, length_check, nonce_check, hl, hn, true_and, and_true,
        show (pure () : Except Error Unit) = .ok () from rfl]
      erw [level_loop hValid hl, ns]
      exact ⟨fun ⟨hb, h, hc, hc'⟩ => ⟨hl, hb, h, hc, forms, hn, hc'⟩,
        fun h => ⟨h.bridgeNonce, h.level, h.closing, h.closingNonce⟩⟩
    · have bad : ¬ proof.Shaped schedule := fun h => hn h.closingNonces
      simp only [unit_bind, length_check, hn, bad, false_and, and_false]
  · have bad : ¬ proof.Shaped schedule := fun h => hl h.levels
    simp only [unit_bind, length_check, hl, bad, false_and]

set_option maxHeartbeats 4000000 in
private theorem public_dimensions : ∀ set : Fin 6, ∀ row : Fin 32,
    let s := traceRows[set][row]
    (checkLevels s.levels[0]! s).toOption = some () := by
  decide +kernel

private theorem levels_ok {p : UInt8} {g : BitsGeometry} {s : Schedule}
    (h : publicTrace p g = some s) : checkLevels s.levels[0]! s = .ok () := by
  unfold publicTrace at h
  split at h
  · rename_i bounds
    obtain rfl := Option.some.inj h
    have good := public_dimensions ⟨p.toNat - 1, by omega⟩ ⟨g.logRows - 1, by omega⟩
    generalize traceRows[p.toNat - 1][g.logRows - 1] = t at good ⊢
    cases he : checkLevels t.levels[0]! t with
    | ok u => cases u; rfl
    | error =>
      change (checkLevels t.levels[0]! t).toOption = some () at good
      rw [he] at good
      contradiction
  · contradiction

/-- Public schedules have a representable row exponent. -/
theorem Schedule.rows {s : Schedule} (h : s.valid) :
    1 ≤ s.logRows ∧ s.logRows ≤ 32 := by
  simp only [Schedule.valid, Bool.and_eq_true, decide_eq_true_eq, and_assoc] at h
  exact ⟨h.1, h.2.1⟩

private theorem geometry_ok {g : BitsGeometry} {s : Schedule} (swap : Bool)
    (hv : s.valid) (he : s.logRows = g.logRows) :
    checkGeometry swap s g = .ok s.levels[0]! := by
  have hr := Schedule.rows hv
  have pos := Schedule.valid_pos hv
  simp [checkGeometry, checkRowExponent, ← he, hr.1, hr.2, Schedule.mu,
    Array.getElem?_eq_getElem pos, getElem!_pos s.levels 0 pos, pure, Except.pure, bind, Except.bind]

/-- On a well-formed state, the typed path's checks pass exactly on a shaped proof that names
the state's parameter set.
`crates/binary-jolt-verifier/src/whir/verify/body.rs::OpeningBody::new` -/
theorem checkTyped_eq_ok_iff {state : State} {typed : TypedOpening} (hState : state.WellFormed) :
    checkTyped state typed = .ok () ↔
      typed.proof.parameters = state.parameters ∧ typed.proof.Shaped state.schedule := by
  have hc := length_check (part := .commitSamples) |>.mpr hState.samples
  rw [checkTyped, geometry_ok true hState.valid hState.geometry]
  by_cases h : typed.proof.parameters = state.parameters
  · simp only [h, ↓reduceIte, ok_bind, hc, levels_ok hState.lookup, unit_bind,
      Opening.check_eq_ok_iff hState.valid typed.scalar, true_and, and_true]
  · simp [h, bind, Except.bind, throw, throwThe, MonadExceptOf.throw]

/-- On a well-formed state, the streaming path's checks pass.
`crates/binary-jolt-verifier/src/whir/verify/body.rs::OpeningBody::streamed` -/
theorem checkStreamed_ok {state : State} (hState : state.WellFormed) :
    checkStreamed state = .ok () := by
  have hc := length_check (part := .commitSamples) |>.mpr hState.samples
  rw [checkStreamed, geometry_ok false hState.valid hState.geometry, ok_bind, hc, ok_bind]
  exact levels_ok hState.lookup

private theorem row_check {n : Nat} :
    checkRowExponent n = .ok () ↔ 1 ≤ n ∧ n ≤ 32 := by
  by_cases h : 1 ≤ n ∧ n ≤ 32
  · simp [checkRowExponent, h.1, h.2, pure, Except.pure]
  · simp only [checkRowExponent, h, ↓reduceIte, throw, throwThe, MonadExceptOf.throw, reduceCtorEq]

/-- The request check passes exactly on a request with the retained geometry, a row exponent in
1 through 32 and the three lengths, and it returns the partials at the last column coordinate.
`crates/binary-jolt-verifier/src/whir/bridge.rs::slice_claims` -/
theorem checkRequest_eq_ok_iff {state : State} {request : BitsOpening}
    {slices : Vector F128 128} :
    checkRequest state request = .ok slices ↔
      request.geometry = state.geometry ∧
        1 ≤ request.geometry.logRows ∧ request.geometry.logRows ≤ 32 ∧
        request.columnPoint.size = 8 ∧
        request.rowPoint.size = state.geometry.logRows ∧ request.columns.size = 256 ∧
        slices = partials request.columns request.columnPoint[7]! := by
  by_cases hg : request.geometry = state.geometry
  · by_cases hc : request.columnPoint.size = 8
    · have high : columnHigh request = .ok request.columnPoint[7]! := by
        simp [columnHigh, Array.back?_eq_getElem?, hc]
      simp only [checkRequest, hg, ↓reduceIte, high, ok_bind, unit_bind, length_check,
        row_check, hc, pure, Except.pure, Except.ok.injEq, true_and, and_assoc]
      rw [eq_comm (a := slices)]
      tauto
    · simp only [checkRequest, hg, ↓reduceIte, unit_bind, length_check, hc,
        false_and, and_false]
  · simp [checkRequest, hg, bind, Except.bind, throw, throwThe, MonadExceptOf.throw]

/-- A commitment passes exactly when the lookup succeeds and the sample count agrees. -/
theorem checkCommitment_eq_ok_iff {g : BitsGeometry} {c : Commitment} {s : Schedule} :
    checkCommitment g c = .ok s ↔
      publicTrace c.parameters g = some s ∧ c.samples.size = s.commitSamples := by
  by_cases hp : 1 ≤ c.parameters ∧ c.parameters ≤ 6
  · cases he : publicTrace c.parameters g with
    | none =>
      simp only [checkCommitment, hp, true_and, ↓reduceIte, unit_bind, he,
        throw, throwThe, MonadExceptOf.throw, reduceCtorEq, and_false, false_and]
    | some t =>
      obtain ⟨hv, hg, _⟩ := publicTrace_valid he
      have hr := (row_check (n := g.logRows)).mpr (hg ▸ Schedule.rows hv)
      simp only [checkCommitment, hp, ↓reduceIte, ok_bind, hr, he,
        geometry_ok false hv hg, levels_ok he, unit_bind, length_check, pure, Except.pure,
        Except.ok.injEq, Option.some.injEq, true_and]
      constructor
      · rintro ⟨hc, rfl⟩
        exact ⟨rfl, hc⟩
      · rintro ⟨rfl, hc⟩
        exact ⟨hc, rfl⟩
  · have no : publicTrace c.parameters g ≠ some s := fun he => hp (publicTrace_valid he).2.2
    simp only [checkCommitment, hp, ↓reduceIte, no, false_and, throw, throwThe,
      MonadExceptOf.throw, bind, Except.bind, reduceCtorEq]

/-- A set id outside 1 through 6 fails at once, before any transcript event.
`crates/binary-jolt-verifier/src/whir/params.rs::ParameterSet::trace` -/
theorem commit_unsupported {suite : HashSuite} {geometry : BitsGeometry} {commitment : Commitment}
    (hSet : ¬(1 ≤ commitment.parameters ∧ commitment.parameters ≤ 6)) :
    commit suite geometry commitment = .fail (.unsupportedParameterSet commitment.parameters) := by
  simp only [commit, checkCommitment, hSet, ↓reduceIte, throw, throwThe, MonadExceptOf.throw,
    bind, Except.bind, liftCheck, failWith, FS.bind]

end BinaryJoltQed.Verifier.Whir
