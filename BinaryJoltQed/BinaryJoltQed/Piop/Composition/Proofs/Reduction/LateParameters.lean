import BinaryJoltQed.Piop.Integer.Records.Proofs.DrawTests
import BinaryJoltQed.Piop.Reduce.Ports.Defs.Epoch1.Protocol
import BinaryJoltQed.Piop.Reduce.Ports.Proofs.Epoch1.Certificates
import BinaryJoltQed.Piop.Reduce.Ports.Proofs.ZicclsmDecode
import BinaryJoltQed.Piop.Router.Slots.Proofs.GatherSoundness

/-!
# The late parameter draw of the epoch-1 port batch

The input fixes the earlier points and claims. Each occupied family can specialize
its five groups independently within the same vector. A failed universal equation
fixes a single discrepancy polynomial before that vector is sampled.
-/

noncomputable section

namespace BinaryJoltQed.Piop.Composition.Epoch1

open Interactive Interaction OracleComp Verifier.Transcript
open scoped ENNReal
open Router.Slots (Checked Errors)
open Reduce.Ports (StraddleFamily occupiedFamilies certifiedWeight equalityWeight vertexPoint
  pointerWidth pointerChunks StoreWriteClaims)
open Reduce.Ports.Epoch1
open Integer.Records.DrawProof (Low)

variable {G : Geometry} {f : StraddleFamily} {O : OracleBundle} {d : O.Data}

/-- The actual list of member equations at one late vector. -/
def EqAt (I : Input G) (T : Tables G) (z : Draws G) : Prop :=
  ∀ f ∈ occupiedFamilies G.ports, ∀ k ∈ kinds f,
    (k.member G f I (parameters G z f)).sum T =
      k.target G f I (parameters G z f)

/-- One relation per occupied family, with its five epoch-1 groups. -/
def lateLoss (G : Geometry) : ℕ :=
  if (occupiedFamilies G.ports).isEmpty then 0
  else Ledger.phaseLoss (Ledger.parameterGroups
    ((occupiedFamilies G.ports).map (Reduce.Ports.Epoch1.parameterGroups G)))

/-- A nonempty phase has a single challenge node. -/
def parameterErrors (G : Geometry) : Errors (portDrawSpec G) :=
  fun _ => Ledger.nodeError (lateLoss G)

namespace LateParameters

section Indexing

open Reduce.Ports
open private digit_weights padding_lt put put_left put_right put_last expand from
  BinaryJoltQed.Piop.Reduce.Ports.Proofs.ZicclsmDecode

variable {g : Geometry}

/-- Even a lone store starts at zero. An occupied load precedes any store. -/
theorem family_span (occ : f ∈ occupiedFamilies g.ports) :
    g.familyOffset f + g.familyDrawCount f ≤ g.drawCount := by
  cases f <;> cases h : g.ports.occupied .load <;> cases k : g.ports.occupied .store <;>
    simp [Geometry.familyOffset, Geometry.drawCount, occupiedFamilies, h, k,
      StraddleFamily.load, StraddleFamily.store] at occ ⊢

private theorem slices (g : Geometry) (v : StraddleFamily → ℕ → F128) :
    ∃ z : Draws g, ∀ f ∈ occupiedFamilies g.ports, ∀ i < g.familyDrawCount f,
      drawOf z (g.familyOffset f + i) = v f i := by
  refine ⟨fun j => if j.val < g.familyOffset .store then v .load j.val
    else v .store (j.val - g.familyOffset .store), fun f occ i hi => ?_⟩
  have inside := Nat.lt_of_lt_of_le (Nat.add_lt_add_left hi _) (family_span occ)
  rw [drawOf, dite_eq_left inside]
  change (if g.familyOffset f + i < g.familyOffset .store then v .load (g.familyOffset f + i)
    else v .store (g.familyOffset f + i - g.familyOffset .store)) = v f i
  cases f with
  | load =>
    have present : g.ports.occupied .load = true := (List.mem_filter.mp occ).2
    have below : g.familyOffset .load + i < g.familyOffset .store := by
      change 0 + i < (if g.ports.occupied .load then g.familyDrawCount .load else 0)
      rw [ite_eq_left present, Nat.zero_add]
      exact hi
    rw [ite_eq_left below]
    exact congrArg (v .load) (Nat.zero_add i)
  | store =>
    have above := Nat.le_add_right (g.familyOffset .store) i
    rw [ite_eq_right (Nat.not_lt.mpr above), Nat.add_sub_cancel_left]

/-- Lay out the local slice, omitting the mirror slot of a one-bit digit.
Every use of the slice carries a strict bound on its local index. -/
private theorem encode (p : Parameters g f) (μ : F128) :
    ∃ v : ℕ → F128, ∀ z : Draws g,
      (∀ i < g.familyDrawCount f, drawOf z (g.familyOffset f + i) = v i) →
      parameters g z f =
        {p with protectionWeight := if g.ports.protects f then some μ else none} := by
  obtain ⟨c, cm, cp⟩ := digit_weights _ p.cycleMirror p.cyclePadding
  obtain ⟨b, bm, bp⟩ := digit_weights _ p.baseMirror p.basePadding
  let v := put (g.ports.cycleDrawCount f) c <|
    put (g.ports.protects f).toNat (fun _ => μ) <|
    put (g.recordBits f) (expand p.recordPoint) <|
    put 1 (fun _ => p.boundWeight) b
  refine ⟨v, fun z hd => ?_⟩
  unfold parameters
  congr 1
  · funext i
    have lt : chunkStart (g.shape f).cycleMirrored i.val < g.ports.cycleDrawCount f :=
      lt_of_le_of_lt (Nat.le_add_right _ _) (padding_lt _ _)
    rw [hd]
    · simp only [v, put_left _ _ lt, cm]
    unfold Geometry.familyDrawCount Geometry.baseMirrorStart
      Geometry.recordPointStart Geometry.protectionStart
    omega
  · funext i
    have lt := padding_lt (g.shape f).cycleMirrored i
    change _ < g.ports.cycleDrawCount f at lt
    rw [Nat.add_assoc, hd]
    · simp only [v, put_left _ _ lt, cp]
    unfold Geometry.familyDrawCount Geometry.baseMirrorStart
      Geometry.recordPointStart Geometry.protectionStart
    omega
  · split
    · rename_i enabled
      rw [hd]
      · simp [v, Geometry.protectionStart, enabled, put]
      · unfold Geometry.familyDrawCount Geometry.baseMirrorStart
          Geometry.recordPointStart
        omega
    · rfl
  · funext i
    rw [Nat.add_assoc, hd]
    · simp only [v, Geometry.recordPointStart, Geometry.protectionStart,
        Nat.add_assoc, put_right, put_left _ _ i.isLt]
      simp [expand]
    · unfold Geometry.familyDrawCount Geometry.baseMirrorStart
      omega
  · rw [Nat.add_assoc, hd]
    · simp only [v, Geometry.recordPointStart, Geometry.protectionStart,
        Nat.add_assoc, put_right, put_last]
      rfl
    · unfold Geometry.familyDrawCount Geometry.baseMirrorStart
      omega
  · funext i
    have lt : chunkStart (g.shape f).baseMirrored i.val < g.ports.baseDrawCount f :=
      lt_of_le_of_lt (Nat.le_add_right _ _) (padding_lt _ _)
    rw [Nat.add_assoc, hd]
    · simp only [v, Geometry.baseMirrorStart, Geometry.recordPointStart,
        Geometry.protectionStart, Nat.add_assoc, put_right, bm]
    · unfold Geometry.familyDrawCount
      omega
  · funext i
    have lt := padding_lt (g.shape f).baseMirrored i
    change _ < g.ports.baseDrawCount f at lt
    rw [Nat.add_assoc, Nat.add_assoc, hd]
    · simp only [v, Geometry.baseMirrorStart, Geometry.recordPointStart,
        Geometry.protectionStart, Nat.add_assoc, put_right, bp]
    · unfold Geometry.familyDrawCount
      omega

end Indexing

/-- Simultaneous specialization. The absent family has no constraint, and
only a protected writer receives a protection weight. -/
theorem exists_parameters (p : (f : StraddleFamily) → Parameters G f) (μ : F128) :
    ∃ z : Draws G, ∀ f ∈ occupiedFamilies G.ports,
      parameters G z f =
        {p f with protectionWeight := if G.ports.protects f then some μ else none} := by
  choose v hv using fun f => encode (p f) μ
  obtain ⟨z, hz⟩ := slices G v
  exact ⟨z, fun f occ => hv f z (hz f occ)⟩

variable {I : Input G} {T : Tables G}

/-- Specialize just one family without varying any earlier claim or point. -/
theorem family_checks (all : ∀ z, EqAt I T z) (occ : f ∈ occupiedFamilies G.ports)
    (p : Parameters G f) (μ : F128) :
    let q := {p with protectionWeight := if G.ports.protects f then some μ else none}
    ∀ k ∈ kinds f, (k.member G f I q).sum T = k.target G f I q := by
  obtain ⟨z, hz⟩ := exists_parameters (Function.update (parameters G 0) f p) μ
  have eq := hz f occ
  rw [Function.update_self] at eq
  have h := all z f occ
  rw [eq] at h
  exact h

/-- The store contribution at a fixed cycle point, directly on the committed rows. -/
def writeAt (I : Input G) (T : Tables G) (r : Fin G.ports.logCycles → F128) : F128 :=
  ∑ lane : Fin 2, ∑ g, selector G .store g *
    (T .store g).deltaAt I.shared.wordBits lane * (T .store g).cycleAt r *
      (T .store g).headAt I.shared.address lane

/-- The protection coefficient multiplies exactly the read-point contribution. -/
theorem write_affine (I : Input G) (T : Tables G) (p : Parameters G .store) :
    (portWriteMember G .store I p).sum T =
      writeAt I T I.shared.value + p.protectionWeight.getD 0 * writeAt I T I.shared.read := by
  rw [portWrite_sum]
  simp only [writeAt, Finset.mul_sum, ← Finset.sum_add_distrib]
  refine Finset.sum_congr rfl fun lane _ => Finset.sum_congr rfl fun g _ => ?_
  rw [mul_add, add_mul]
  exact congrArg₂ (· + ·) rfl (by ac_rfl)

/-- Apply the same two specializations to the raw rows or to a proved
interpretation of the write member. A single sampled equation would not suffice. -/
theorem separate_write (all : ∀ z, EqAt I T z)
    (occ : StraddleFamily.store ∈ occupiedFamilies G.ports) (value read : F128)
    (interpret : ∀ p : Parameters G .store, (portWriteMember G .store I p).sum T =
      value + p.protectionWeight.getD 0 * read) :
    let claims : StoreWriteClaims := (I.family .store).memory.writeClaims
    value = claims.written ∧ read = claims.protectedShare := by
  let claims : StoreWriteClaims := (I.family .store).memory.writeClaims
  have eq (μ : F128) : value + μ * read = claims.written + μ * claims.protectedShare := by
    let p := parameters G 0 .store
    let q := {p with protectionWeight := some μ}
    have h := family_checks all occ p μ .portWrite (by simp [kinds])
    exact (interpret q).symm.trans h
  have h₀ := eq 0
  have h₁ := eq 1
  simp only [zero_mul, add_zero] at h₀
  rw [one_mul, one_mul, h₀] at h₁
  exact ⟨h₀, add_left_cancel h₁⟩

/-- No decoding assumption is needed for separation at the two original points. -/
theorem write_claims (all : ∀ z, EqAt I T z)
    (occ : StraddleFamily.store ∈ occupiedFamilies G.ports) :
    let claims : StoreWriteClaims := (I.family .store).memory.writeClaims
    writeAt I T I.shared.value = claims.written ∧
      writeAt I T I.shared.read = claims.protectedShare :=
  separate_write all occ _ _ (write_affine I T)

section Degrees

open private cycle_certificate base_certificate from
  BinaryJoltQed.Piop.Reduce.Ports.Proofs.Epoch1.Certificates

private theorem coordinate (G : Geometry) (i : ℕ) :
    Low 1 (fun z : Draws G => drawOf z i) :=
  Low.draw (n := G.drawCount) i

private theorem weight_low (G : Geometry) (f : StraddleFamily)
    (y : Fin (G.recordBits f) → F128) :
    Low (G.recordBits f) (fun z : Draws G =>
      equalityWeight (parameters G z f).recordPoint y) := by
  unfold equalityWeight Protocol.eq
  refine Low.product fun i => ?_
  have h : Low 1 (fun z : Draws G => (parameters G z f).recordPoint i) :=
    coordinate G (G.familyOffset f + G.recordPointStart f + i.val)
  exact ((Low.const 1).add h).add (Low.const (y i))

private theorem certified_low {n c : ℕ} {m : Fin c → Bool}
    {w : (Fin n → F128) → {i // m i = true} → F128}
    (hw : ∀ i, Low 1 (fun z => w z i)) (i : Fin c) :
    Low 1 (fun z => certifiedWeight (w z) i) := by
  by_cases h : m i = true
  · simp only [certifiedWeight, dite_eq_left h]
    exact hw ⟨i, h⟩
  · simp only [certifiedWeight, dite_eq_right h]
    exact Low.const 0

section Certificate

open Reduce.Ports
open private certificate needsMirror from BinaryJoltQed.Piop.Reduce.Ports.Proofs.DecodeChecks

private theorem certificate_low {n bits : ℕ}
    (a : Fin (pointerWidth bits) → Bool) (s : F128) (p : Fin bits → F128)
    (w : (Fin n → F128) → {i // needsMirror bits i = true} → F128)
    (b : (Fin n → F128) → Fin (pointerChunks bits) → F128)
    (hw : ∀ i, Low 1 (fun z => w z i)) (hb : ∀ i, Low 1 (fun z => b z i)) :
    Low 1 (fun z => certificate a s p (w z) (b z)) := by
  unfold certificate
  refine Low.add ?_ ?_
  · refine Low.sum _ fun i => ?_
    exact (certified_low hw i).scale _
  · refine Low.scale (Low.sum _ fun i => ?_) _
    exact (hb i).scale _

end Certificate

private theorem cycle_low (I : Input G) (T : Tables G) (f : StraddleFamily) :
    Low 1 (fun z : Draws G => (oneHotMember G f I (parameters G z f)).sum T) := by
  simp only [cycle_certificate]
  refine Low.sum _ fun g => ?_
  have h := certificate_low (bits := G.ports.logCycles)
    (T f g).cycleAux (selector G f g) I.shared.link
    (fun z : Draws G => (parameters G z f).cycleMirror)
    (fun z : Draws G => (parameters G z f).cyclePadding)
    (fun i => coordinate G (G.familyOffset f + Reduce.Ports.chunkStart
      (G.shape f).cycleMirrored i.val))
    (fun i => coordinate G (G.familyOffset f + Reduce.Ports.chunkStart
      (G.shape f).cycleMirrored i + ((G.shape f).cycleMirrored i).toNat))
  exact (Low.const (d := 0) _).mul h

private theorem base_low (I : Input G) (T : Tables G) (f : StraddleFamily) :
    Low (G.recordBits f + 1) (fun z : Draws G =>
      (portOneHotMember G f I (parameters G z f)).sum T) := by
  simp only [base_certificate]
  refine Low.sum _ fun g => (weight_low G f (vertexPoint g)).mul ?_
  exact certificate_low (bits := G.ports.logRamWords)
    (T f g).baseAux (selector G f g) I.shared.address
    (fun z : Draws G => (parameters G z f).baseMirror)
    (fun z : Draws G => (parameters G z f).basePadding)
    (fun i => coordinate G (G.familyOffset f + G.baseMirrorStart f +
      Reduce.Ports.chunkStart (G.shape f).baseMirrored i.val))
    (fun i => coordinate G (G.familyOffset f + G.baseMirrorStart f +
      Reduce.Ports.chunkStart (G.shape f).baseMirrored i + ((G.shape f).baseMirrored i).toNat))

private theorem bounds_low (I : Input G) (T : Tables G) (f : StraddleFamily) :
    Low (G.recordBits f + 1) (fun z : Draws G =>
      (portBoundsMember G f I (parameters G z f)).sum T) := by
  simp only [portBounds_sum]
  have eta : Low 1 (fun z : Draws G => (parameters G z f).boundWeight) :=
    coordinate G (G.familyOffset f + G.recordPointStart f + G.recordBits f)
  rw [Nat.add_comm (G.recordBits f) 1]
  refine Low.sum _ fun g => ?_
  exact ((eta.mul (weight_low G f (vertexPoint g))).scale _).scale _

private theorem store_low (I : Input G) (T : Tables G) :
    Low 1 (fun z : Draws G =>
      (portWriteMember G .store I (parameters G z .store)).sum T) ∧
    Low 1 (fun z : Draws G =>
      MemberKind.portWrite.target G .store I (parameters G z .store)) := by
  have μ := coordinate G (G.familyOffset .store + G.protectionStart .store)
  let claims : StoreWriteClaims := (I.family .store).memory.writeClaims
  simp only [write_affine]
  exact ⟨(Low.const (writeAt I T I.shared.value)).add (μ.scale (writeAt I T I.shared.read)),
    (Low.const claims.written).add (μ.scale claims.protectedShare)⟩

/-- Both sides are evaluated on the full late vector. Only the base
certificate and bounds multiply a fresh point weight by a coefficient. -/
theorem member_low (I : Input G) (T : Tables G) (k : MemberKind) (hk : k ∈ kinds f) :
    Low (G.recordBits f + 1) (fun z : Draws G =>
      (k.member G f I (parameters G z f)).sum T) ∧
    Low (G.recordBits f + 1) (fun z : Draws G => k.target G f I (parameters G z f)) := by
  cases k with
  | linkWeights =>
    constructor
    · change Low (G.recordBits f + 1) (fun z : Draws G =>
        (linkWeightsMember G f I (parameters G z f)).sum T)
      simp only [linkWeights_sum]
      exact Low.const _
    · simp only [MemberKind.target]
      exact Low.const _
  | linkCount =>
    constructor
    · change Low (G.recordBits f + 1) (fun z : Draws G =>
        (linkCountMember G f I (parameters G z f)).sum T)
      simp only [linkCount_sum]
      exact Low.const _
    · simp only [MemberKind.target]
      exact Low.const _
  | linkTable =>
    constructor
    · change Low (G.recordBits f + 1) (fun z : Draws G =>
        (linkTableMember G f I (parameters G z f)).sum T)
      simp only [linkTable_sum]
      exact Low.const _
    · simp only [MemberKind.target]
      exact Low.const _
  | oneHot => exact ⟨(cycle_low I T f).mono (by omega), Low.const 0⟩
  | portAccess =>
    constructor
    · change Low (G.recordBits f + 1) (fun z : Draws G =>
        (portAccessMember G f I (parameters G z f)).sum T)
      simp only [portAccess_sum]
      exact Low.const _
    · simp only [MemberKind.target]
      exact Low.const _
  | portWrite =>
    cases f with
    | load => simp [kinds] at hk
    | store =>
      obtain ⟨lhs, rhs⟩ := store_low I T
      exact ⟨lhs.mono (by omega), rhs.mono (by omega)⟩
  | portBounds => exact ⟨bounds_low I T f, Low.const 0⟩
  | portOneHot => exact ⟨base_low I T f, Low.const 0⟩

end Degrees

section LedgerBound

open Ledger Reduce.Ports.Parameters
open private charged charged_append charged_le point_charge from
  BinaryJoltQed.Piop.Reduce.Ports.Proofs.Parameters

/-- The point and the single bound weight are in the same relation. This
still pays for an affine check when the record dimension is zero. -/
theorem degree_le_loss (hf : f ∈ occupiedFamilies G.ports) :
    G.recordBits f + 1 ≤ lateLoss G := by
  let groups := (occupiedFamilies G.ports).map (Reduce.Ports.Epoch1.parameterGroups G)
  have h : Reduce.Ports.Epoch1.parameterGroups G f ∈ groups.zipIdx.map Prod.fst := by
    rw [List.zipIdx_map_fst]
    exact List.mem_map_of_mem hf
  obtain ⟨⟨l, r⟩, hm, he⟩ := List.mem_map.mp h
  change l = _ at he
  subst l
  obtain ⟨s, t, hst⟩ := List.mem_iff_append.mp hm
  have hn : (occupiedFamilies G.ports).isEmpty ≠ true :=
    fun he => by simp [List.isEmpty_iff.mp he] at hf
  unfold lateLoss
  rw [ite_eq_right hn]
  change _ ≤ phaseLoss (Ledger.parameterGroups groups)
  unfold Ledger.parameterGroups
  rw [hst, List.flatMap_append, List.flatMap_cons]
  refine le_trans ?_ (charged_le (r := r) ?_)
  · simp only [Reduce.Ports.Epoch1.parameterGroups, List.flatMap_cons, charged_append, point_charge]
    have hw : charged r (Ledger.group (.linear 1) r) = 1 := by
      simp [charged, Ledger.group, GroupKind.len, GroupKind.loss]
    omega
  · simp [Reduce.Ports.Epoch1.parameterGroups, Ledger.group, GroupKind.len]

end LedgerBound

/-- Choose a failed vector, family and member before sampling. All successful
vectors are zeros of this one nonzero polynomial. -/
theorem parameter_bound (I : Input G) (T : Tables G) (bad : ¬ ∀ z, EqAt I T z) :
    Pr{let z ← $ᵗ (Draws G)}[EqAt I T z] ≤ Ledger.nodeError (lateLoss G) := by
  obtain ⟨y, failed⟩ := not_forall.mp bad
  unfold EqAt at failed
  obtain ⟨f, h⟩ := not_forall.mp failed
  obtain ⟨occ, miss⟩ := not_imp.mp h
  obtain ⟨k, h⟩ := not_forall.mp miss
  obtain ⟨hk, mismatch⟩ := not_imp.mp h
  obtain ⟨lhs, rhs⟩ := member_low I T k hk
  obtain ⟨p, deg, heval⟩ := lhs.sub rhs
  have nz : p ≠ 0 := by
    rintro rfl
    exact mismatch (sub_eq_zero.mp ((heval y).symm.trans (map_zero _)))
  have bound := deg.trans (degree_le_loss occ)
  refine le_trans ?_ (prEvent_eval_eq_zero_univ_le_div p nz bound)
  exact prEvent_mono _ _ _ fun z hz => (heval z).trans (sub_eq_zero.mpr (hz f occ k hk))

/-- Transport the script and the sampler through the same branch of the spec. -/
private theorem checkedCast {X : Type} {p q : OracleProtocolSpec}
    (hp : p = q) {s : Choreo.OracleScript Unit O X O q Unit Unit}
    {u : Choreo.HasUniformChallenges q} {state : Prop} {post : X → O.Data → Prop}
    {error : ℝ≥0∞} (v : Choreo.HasUniformChallenges p)
    (heq : v = Eq.mpr (congrArg Choreo.HasUniformChallenges hp) u)
    (hs : @Checked O O X q u (s ()) d state post (fun _ => error)) :
    @Checked O O X p v
      ((Eq.mpr (congrArg (fun r => Choreo.OracleScript Unit O X O r Unit Unit) hp) s) ())
      d state post (fun _ => error) := by
  subst q
  subst v
  exact hs

/-- Keep any earlier obligation fixed. The postcondition need only imply the
sampled equation and the earlier obligation at the unchanged oracle datum. -/
theorem checked_with (I : Input G) (T : Tables G) (keep : Prop)
    (post : Draws G → O.Data → Prop) (finish : ∀ z, post z d → keep ∧ EqAt I T z) :
    Checked (portDrawProtocol (O := O) G ()) d (keep ∧ ∀ z, EqAt I T z)
      post (parameterErrors G) := by
  unfold portDrawProtocol parameterErrors
  split
  · rename_i h
    apply checkedCast (X := Draws G) (O := O) (d := d) (p := portDrawSpec G)
      (state := keep ∧ ∀ z, EqAt I T z) (post := post)
      (q := OracleProtocolSpec.done) (u := inferInstance) (error := Ledger.nodeError (lateLoss G))
      (by simp [portDrawSpec, h]) (portDrawUniform G)
      (by unfold portDrawUniform; split <;> rfl)
    refine ⟨.done fun bad accepted => bad ⟨(finish 0 accepted.2).1, ?_⟩⟩
    intro z f occ
    simp [List.isEmpty_iff.mp h] at occ
  · rename_i h
    apply checkedCast (X := Draws G) (O := O) (d := d) (p := portDrawSpec G)
      (state := keep ∧ ∀ z, EqAt I T z) (post := post)
      (q := OracleProtocolSpec.challenge (Draws G) OracleProtocolSpec.done)
      (u := inferInstance) (error := Ledger.nodeError (lateLoss G))
      (by simp [portDrawSpec, h]) (portDrawUniform G)
      (by unfold portDrawUniform; split <;> first | rfl | contradiction)
    refine ⟨.oracleChallenge (fun z : Draws G => keep ∧ EqAt I T z)
      (fun bad => ?_) fun z => .done fun hn accepted => hn (finish z accepted.2)⟩
    change Pr{let z ← $ᵗ (Draws G)}[keep ∧ EqAt I T z] ≤ Ledger.nodeError (lateLoss G)
    by_cases held : keep
    · exact (prEvent_mono _ (fun z => keep ∧ EqAt I T z) (EqAt I T) fun _ ok => ok.2).trans
        (parameter_bound I T fun all => bad ⟨held, all⟩)
    · exact (prEvent_eq_zero_of_forall_not _ _ (fun _ ok => held ok.1)).trans_le bot_le

end LateParameters

/-- The single optional late parameter draw reduces the universal obligation
to the equations at the sampled vector. -/
theorem checked_parameters (I : Input G) (T : Tables G) :
    Checked (portDrawProtocol (O := O) G ()) d
      (∀ z, EqAt I T z) (fun z _ => EqAt I T z) (parameterErrors G) :=
  (LateParameters.checked_with (O := O) (d := d) I T True (fun z _ => EqAt I T z)
    (fun _ h => ⟨trivial, h⟩)).weaken And.right (fun _ _ h => h)

end BinaryJoltQed.Piop.Composition.Epoch1
