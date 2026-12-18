import BinaryJoltQed.Piop.Composition.Configured.Proofs.Integer.CycleResiduals.Restriction

/-!
# Pointer certificates for an arbitrary live prefix

The certificate reads the allocated indicators even when the prefix is empty.
Changing the prefix changes only the coefficient of the last read. That read
is constant in the cycle coordinates, so every mirror still has degree at most two.
-/

noncomputable section

namespace BinaryJoltQed.Piop.Composition.Configured.CycleResiduals

open Interactive Router Reduce.Ports Verifier.Transcript Integer Integer.Bridge MvPolynomial
open LinkProof CertificateProofs OneHotMirror
open private mass test entries read_eq mirror_eval coeff draw draw_inj mass_eq narrow wide
  coordinates chunk_eq test_zero from BinaryJoltQed.Piop.Integer.Bridge.Proofs.Certificate

variable {B : OracleBundle} {v : BridgeView B} (cert : PointerCertificateView v)
  (d : B.Data) (live : ℕ) (r : Fin (2 ^ v.logRecords))
  (y : Fin v.logT → F128) (m : Fin cert.mirrorCount → F128)

/-- Evaluate the certificate with a separate prefix length. At `v.live` this is
definitionally `pointerResidual`, including when the whole reservation is padding.
`crates/binary-jolt-verifier/src/stages/link/pointer.rs::MirrorCertificate::residual` -/
def maskedResidual : F128 :=
  eval (fun read : Option (Fin cert.readCount) => read.elim (if r.val < live then 1 else 0)
    fun i => cert.readTable d y m i r) (cert.residual y m)

/-- The last affine read sums the nonzero indicators with their padding coefficients.
`read_eq` restores digit zero, which has coefficient zero in this read. -/
private theorem padding_read :
    cert.readTable d y m (Fin.last cert.mirrorCount) r =
      ∑ k, cert.coefficient m k true * mass d r k := by
  rw [read_eq]
  simp only [PointerCertificateView.valueWeight, ite_true, mass, Finset.mul_sum,
    ite_mul, zero_mul, mul_ite, mul_zero]

/-- Only the padding term changes when the live prefix changes. Its independence
of the cycle point follows from `padding_read`. -/
private theorem split_mask :
    maskedResidual cert d live r y m =
      (1 + (if r.val < live then 1 else 0)) * (∑ k, cert.coefficient m k true * mass d r k) +
      ∑ j : Fin cert.mirrored.length, cert.coefficient m (cert.mirrored.get j) false *
        eval (cert.chunkPoint y (cert.mirrored.get j)) (test d r (cert.mirrored.get j)) := by
  simp only [maskedResidual, PointerCertificateView.residual, map_add, map_mul, map_sum,
    map_one, eval_X, eval_C, Option.elim, padding_read, mirror_eval]

/-- The cycle degree bound in M step 3 holds for every mask, rank and coefficient
vector, including all padding. The original bound comes from `pointer_residual_degrees`. -/
theorem pointer_degree :
    ∃ q : MvPolynomial (Fin v.logT) F128, (∀ i, q.degreeOf i ≤ 2) ∧
      ∀ point, eval point q = maskedResidual cert d live r point m := by
  obtain ⟨p, deg, value⟩ := ((Bridge.pointer_residual_degrees v cert d).2 r).1 m
  let pad := fun n : ℕ => (1 + (if r.val < n then 1 else 0)) *
    (∑ k, cert.coefficient m k true * mass d r k)
  refine ⟨C (pad live - pad v.live) + p, fun i =>
    (degreeOf_add_le i _ _).trans (max_le (by rw [degreeOf_C]; exact Nat.zero_le _) (deg i)),
    fun point => ?_⟩
  rw [map_add, eval_C, value]
  change _ + maskedResidual cert d v.live r point m = _
  rw [split_mask, split_mask, ← add_assoc, sub_add_cancel]

/-- A unit coefficient isolates either the nonzero mass or a reflected product.
M step 3 gets the all-coefficient equation from `recordPreparationInputLanguage`
after restriction, using one draw for the padding read and the residual. -/
private theorem isolated (vanish : ∀ draws, maskedResidual cert d live r y draws = 0)
    (k : Fin cert.digitCount ⊕ Fin cert.mirrored.length) :
    Sum.elim (fun i => (1 + (if r.val < live then 1 else 0)) * mass d r i)
      (fun j => eval (cert.chunkPoint y (cert.mirrored.get j))
        (test d r (cert.mirrored.get j))) k = 0 := by
  let checks : Fin cert.digitCount ⊕ Fin cert.mirrored.length → F128 :=
    Sum.elim (fun i => (1 + (if r.val < live then 1 else 0)) * mass d r i)
      (fun j => eval (cert.chunkPoint y (cert.mirrored.get j))
        (test d r (cert.mirrored.get j)))
  have dot (z) : (∑ i, checks i * z (draw cert i)) = maskedResidual cert d live r y z := by
    rw [split_mask, Fintype.sum_sum_type, Finset.mul_sum]
    simp only [coeff, checks, draw, Sum.elim_inl, Sum.elim_inr]
    apply congrArg₂ (· + ·)
    · exact Finset.sum_congr rfl fun _ _ => by rw [mul_comm, mul_left_comm]
    · exact Finset.sum_congr rfl fun _ _ => mul_comm _ _
  have eq := (dot (fun i => if i = draw cert k then 1 else 0)).trans (vanish _)
  simpa only [mul_ite, mul_one, mul_zero, (draw_inj cert).eq_iff, Finset.sum_ite_eq',
    Finset.mem_univ, ite_true] using eq

/-- Every wide digit has zero mirror polynomial. `isolated` supplies the sampled
identity, and the pointer layout embeds all local coordinates into the cycle. -/
private theorem mirror_zero
    (vanish : ∀ point draws, maskedResidual cert d live r point draws = 0)
    (i : Fin cert.digitCount) (hw : v.pointer.width i ≠ 1) : test d r i = 0 := by
  obtain ⟨j, hj⟩ := List.mem_iff_get.mp ((wide cert i).mpr hw)
  subst i
  apply eq_zero_of_degreeOf_lt_card_of_eval_eq_zero_of_fin (fun _ => Finset.univ)
  · intro k
    refine (degreeOf_mirrorResidual_le _ k).trans_lt ?_
    rw [Finset.card_univ, show Fintype.card F128 = 2 ^ 128 from field_card_eq_two_pow_128]
    decide
  intro q _
  let f := fun k : Fin (v.pointer.width (cert.mirrored.get j)) =>
    coordinates (v := v) ⟨cert.mirrored.get j, k⟩
  have inj : Function.Injective f := fun _ _ he =>
    eq_of_heq (Sigma.mk.inj ((coordinates (v := v)).injective he)).2
  let x := Function.extend f q 0
  have point : cert.chunkPoint x (cert.mirrored.get j) = q :=
    funext fun k => (chunk_eq cert _ _ k).trans (inj.extend_apply q 0 k)
  have eq := isolated cert d live r x (vanish x) (.inr j)
  simpa only [Sum.elim_inr, point] using eq

/-- The restricted equations select one value per live digit and value zero on
each padding digit. The proof uses `mirror_zero` for wide digits and the Boolean
commitment for one-bit digits. No lower bound on the prefix or height is needed.
`crates/binary-jolt-verifier/src/bitz/bridge/certificate.rs::PointerCertificate::new` -/
theorem one_hot (vanish : ∀ point draws rank, maskedResidual cert d live rank point draws = 0) :
    v.pointer.OneHot live d := by
  intro rank i
  have hot : ∃ u, ∀ j, entries d rank i j = if j = u then 1 else 0 := by
    by_cases hw : v.pointer.width i = 1
    · apply narrow hw (v.pointer.stored d rank i)
      intro k
      unfold PointerLayout.stored
      split <;> (try split_ifs) <;> simp
    exact (test_zero cert d rank i).mp (mirror_zero cert d live rank
      (fun x z => vanish x z rank) i hw)
  obtain ⟨u, hu⟩ := hot
  refine ⟨u, fun dead => ?_, hu⟩
  by_contra ne
  have eq := isolated cert d live rank 0 (fun z => vanish 0 z rank) (.inl i)
  simp [not_lt.mpr dead, mass_eq cert d rank i hu, ne] at eq

/-- Conversely, valid digits pass for every choice of cycle point and coefficients.
`one_hot` supplies the premise on verified data. Even at zero live count the
last read checks every rank, and padding selects the omitted digit zero.
`crates/binary-jolt-verifier/src/stages/link/pointer.rs::MirrorCertificate::residual` -/
theorem certificate (hot : v.pointer.OneHot live d) :
    maskedResidual cert d live r y m = 0 := by
  rw [split_mask]
  refine (congrArg₂ (· + ·) ?_ ?_).trans (zero_add (0 : F128))
  · by_cases active : r.val < live
    · simp [active, CharTwo.add_self_eq_zero]
    refine mul_eq_zero_of_right _ (Finset.sum_eq_zero fun k _ => ?_)
    obtain ⟨u, dead, entry⟩ := hot r k
    rw [mass_eq cert d r k entry, ite_eq_left (dead (Nat.le_of_not_lt active)), mul_zero]
  · refine Finset.sum_eq_zero fun j _ => ?_
    obtain ⟨u, _, entry⟩ := hot r (cert.mirrored.get j)
    rw [(test_zero cert d r _).mpr ⟨u, entry⟩, map_zero, mul_zero]

/-- With no live records the certificate is equivalent to zero stored indicators,
including on a singleton table. M step 3 obtains the left side by restricting the
preparation equations. The converse verifies the padding of an empty reservation.
`crates/binary-jolt-verifier/src/stages/link/pointer.rs::AuxRead::add_padding` -/
theorem all_padding :
    (∀ point draws rank, maskedResidual cert d 0 rank point draws = 0) ↔
      ∀ rank i k, v.pointer.stored d rank i k = 0 := by
  constructor
  · intro vanish rank i k
    obtain ⟨u, pad, entry⟩ := one_hot cert d 0 vanish rank i
    let j : Fin (2 ^ v.pointer.width i) := ⟨k.val + 1, by omega⟩
    have ne : j ≠ u := by
      intro eq
      have h := (congrArg Fin.val eq).trans (pad (Nat.zero_le _))
      exact Nat.succ_ne_zero k.val h
    have eq := entry j
    rw [ite_eq_right ne] at eq
    simpa [PointerLayout.entryAt, j, Fin.val_inj] using eq
  · intro zero point draws rank
    apply certificate
    intro r i
    refine ⟨⟨0, Nat.two_pow_pos _⟩, fun _ => rfl, fun j => ?_⟩
    rw [PointerLayout.entryAt]
    simp only [zero, ite_self, Finset.sum_const_zero, add_zero]
    split
    · exact (ite_eq_left (Fin.ext ‹_›)).symm
    · exact (ite_eq_right (fun h => ‹j.val ≠ 0› (congrArg Fin.val h))).symm

variable {shape : Spec.Shape} {g : PortGeometry}

/-- The configured router checks all ranks with the same cycle challenges.
`gatherHost_stage` gives the contract, `LivePlan.Matches.native` and `header_ports`
give the dimensions, and M step 2 retains `PointerCertified` for the actual prefix.
A failed certificate fixes a point, coefficient vector and rank before the draw. -/
theorem pointer_restrict
    (batch : Cycles.NativeConfiguration v.admitted ⟨B, v.trace⟩ Unit (linkPhase g))
    (contract : batch.OutputContract) (ht : v.logT = shape.logT) (hg : g = headerPorts shape)
    (rest : batch.batch.Out → Batches B)
    (tail : ∀ l point o, (rest (batch.batch.output l point o)).Proves shape d
      (∀ draws rank, maskedResidual cert d live rank point draws = 0)) :
    (cycleRun v.trace batch rest).Proves shape d (v.pointer.OneHot live d) := by
  by_cases valid : ∀ point draws rank, maskedResidual cert d live rank point draws = 0
  · exact (restrict batch contract ht hg d rest 0 (by simp)
      (fun l point o => (tail l point o).mono (fun _ => map_zero _))).mono
        (fun _ => one_hot cert d live valid)
  push Not at valid
  obtain ⟨point, draws, rank, bad⟩ := valid
  obtain ⟨q, deg, value⟩ := pointer_degree cert d live rank draws
  refine (restrict batch contract ht hg d rest q deg (fun l x o =>
    (tail l x o).mono fun h => (value x).trans (h draws rank))).mono fun eq => ?_
  exact (bad ((value point).symm.trans (by rw [eq, map_zero]))).elim

/-- A reservation tests the masked count and all certificate equations together.
The host premises are those of `pointer_restrict`. `prepared` supplies the
continuation checks at `live = v.live`. The reservation must be positive, but
`v.live` may be zero. A shorter prefix needs its own count and certificate
equations. The certificate still checks every rank with zero record coordinates.
`crates/binary-jolt-verifier/src/bitz/bridge/coverage.rs::check_coverage` -/
theorem reserved (within : live ≤ v.live)
    (batch : Cycles.NativeConfiguration v.admitted ⟨B, v.trace⟩ Unit (linkPhase g))
    (contract : batch.OutputContract) (ht : v.logT = shape.logT) (hg : g = headerPorts shape)
    (rest : batch.batch.Out → Batches B)
    (tail : ∀ l point o, (rest (batch.batch.output l point o)).Proves shape d
      ((∑ rank : Fin (2 ^ v.logRecords), if rank.val < live then digitProduct cert d point rank
        else 0) = multilinearAt point (v.adviceTable d) ∧
      ∀ draws rank, maskedResidual cert d live rank point draws = 0)) :
    (cycleRun v.trace batch rest).Proves shape d
      ((∀ j, (∑ r : Fin (2 ^ v.logRecords), if r.val < live then v.pointerIndicator d r j
        else 0) = v.adviceTable d j) ∧ v.pointer.OneHot live d) := by
  refine Batches.Proves.and ?_ (pointer_restrict cert d live batch contract ht hg rest
    (fun l y o => (tail l y o).mono And.right))
  apply count_restrict batch contract ht hg d rest live (v.pointerIndicator d) (v.adviceTable d)
  intro l y o
  apply (tail l y o).mono
  intro h
  refine Eq.trans (Finset.sum_congr rfl fun i _ => ?_) h.1
  split
  · rename_i active
    exact ((Bridge.pointer_residual_degrees v cert d).1 y i (active.trans_le within)).symm
  · rfl

end BinaryJoltQed.Piop.Composition.Configured.CycleResiduals
