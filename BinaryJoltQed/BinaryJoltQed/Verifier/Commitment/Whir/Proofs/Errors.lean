import BinaryJoltQed.Verifier.Commitment.Whir.Proofs.Authentication
import BinaryJoltQed.Verifier.Commitment.Whir.Proofs.Closing
import BinaryJoltQed.Verifier.Commitment.Whir.Proofs.Hints

/-!
# Check failures after successful reads

The stream shape fixes the dimensions of each check. Only the comparisons with the
root, the final code and the closing claim can fail.
-/

namespace BinaryJoltQed.Verifier.Whir.OrderedProof

open Transcript

variable {st : State} {p : Opening} {d : Draws} {i : Nat} {e : Error}

/-- Authentication returns the prescribed fold or fails at this level's root.
`crates/binary-jolt-verifier/src/whir/verify/body.rs::Walk::authenticate` -/
theorem authentication (hs : st.WellFormed)
    (h : p.StreamShaped st.schedule d) (hi : i < st.schedule.levels.size) (root : Digest) :
    let l := st.schedule.levels[i]
    let m := p.levels[i]!
    let result := authenticate st.suite root i l (positionsAt st d i) m.leaves m.digests
      d.levels[i]!.rounds m.message.overflow
    result = .ok (foldedAt st p d i) ∨ result = .error (.merkleAuthentication i) := by
  have pi : i < p.levels.size := by rw [h.shape.levels]; exact hi
  have di : i < d.levels.size := by rw [h.drawn.levels]; exact hi
  have hl := Schedule.limits hs.valid i hi
  have a := h.drawn.level i hi
  have m := h.shape.level i hi
  obtain ⟨width,count,kind⟩ := h.hints i hi
  let l := st.schedule.levels[i]
  let ws := d.levels[i].words
  let ps := l.positionsSpec ws
  have digests : hintSiblings l ps = some p.levels[i].digests.size := by
    have pos := (Level.hints hl a.words).1
    have cap := l.positions_capacity ws
    change 0 < ps.size at pos
    change ps.size ≤ Wire.capacity l at cap
    rw [hintSiblings,ite_eq_right (by omega)]
    cases hk : l.kind with
    | exact =>
      change st.schedule.levels[i].kind = .exact at hk
      rw [hk] at kind
      simp [ps,l,ws,kind.1,kind.2,Wire.capacity,hk]
    | johnson q b =>
      change st.schedule.levels[i].kind = .johnson q b at hk
      rw [hk] at kind
      exact kind.2
  simp only [foldedAt,positionsAt,getElem!_pos st.schedule.levels i hi,
    getElem!_pos d.levels i di,getElem!_pos p.levels i pi]
  cases hv : verifyMultiproof st.suite root l.d l.leafBytes ps p.levels[i].leaves
      p.levels[i].digests i with
  | ok u =>
    cases u
    exact .inl ((authenticate_ok_iff hl a.rounds m.overflow).mpr ⟨verifyMultiproof_ok.mp hv,rfl⟩)
  | error e =>
    have eq := stream_merkle_error hl a.words width count digests hv
    right
    subst e
    change authenticate st.suite root i l ps p.levels[i].leaves p.levels[i].digests
      d.levels[i].rounds p.levels[i].message.overflow = _
    rw [authenticate,hv]
    rfl

/-- Once the coefficient count and dimensions are fixed, only a code mismatch can fail.
`crates/binary-jolt-verifier/src/whir/verify/body.rs::Walk::complete` -/
theorem final_error {l : Level} {ps : Array Nat} {vs fs : Array F128}
    (hl : l.Limits) (hv : vs.size = 2 ^ l.c) (hp : ∀ x ∈ ps, x < 2 ^ l.d)
    (h : checkFinal l ps vs fs = .error e) : ∃ j, e = .finalCodeMismatch j := by
  have dim : checkDimensions l.c l.d = .ok () := by
    have hd : ¬ maxDomainVariables < l.d := Nat.not_lt.mpr hl.domain
    have hc := Nat.not_lt.mpr hl.dimensions.le
    simp [checkDimensions,hd,hc,pure,Except.pure]
  have size : checkLength .finalValues (2 ^ l.c) vs.size = .ok () := by
    simp [checkLength,hv,pure,Except.pure]
  have all : ps.find? (fun x => decide (2 ^ l.d ≤ x)) = none := by
    rw [Array.find?_eq_none]
    intro x hx
    simp [hp x hx]
  simp only [checkFinal,dim,size,all,Bind.bind,Except.bind,pure,Except.pure] at h
  split at h <;> cases h
  exact ⟨_,rfl⟩

/-- The closing suffix and final values have matching dimensions.
`crates/binary-jolt-verifier/src/whir/verify/body/ordered.rs::Messages::run` -/
theorem closing_error {r : BitsOpening} {w : Walk} (hs : st.WellFormed)
    (hp : p.Shaped st.schedule) (hd : d.Shaped st.schedule)
    (hq : w.q = d.point) (hv : w.finalValues = finalValues st p)
    (h : closingIdentity st.schedule r d.alpha w = .error e) :
    e = .closingIdentityMismatch := by
  have size := Draws.point_size hs.valid hd
  have start : ¬d.point.size < st.schedule.mu - st.schedule.res := by omega
  have small : ¬64 < d.closing.size := by
    have total := Schedule.valid_total hs.valid
    have bound := (Schedule.rows hs.valid).2
    unfold Schedule.mu at total
    rw [hd.closing]
    omega
  have count : (finalValues st p).size = 2 ^ d.closing.size := by
    rw [hd.closing,finalValues_size hs hp]
  have ne : (finalValues st p).isEmpty = false := by simp [Array.isEmpty,count]
  have no : ¬(d.closing.size < 64 ∧ 2 ^ d.closing.size < (finalValues st p).size) := by
    rw [count]; simp
  simp only [closingIdentity,hq,hv,start,↓reduceIte,Draws.closing_suffix hs hd,
    ne,Bool.not_false,small,no,pure,Except.pure,Bind.bind,Except.bind] at h
  split at h <;> cases h
  rfl

end BinaryJoltQed.Verifier.Whir.OrderedProof
