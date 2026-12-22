import BinaryJoltQed.Piop.Reduce.Ports.Defs.Epoch1.Members
import BinaryJoltQed.Piop.Reduce.Ports.Proofs.CarryPath
import BinaryJoltQed.Piop.Reduce.Ports.Proofs.RowDecode

/-!
# Decoding the epoch-1 crossing rows

A row that decodes to a projected record reads, through its pointer indicators, the equality
weight of its cycle, the lift of its aligned byte address and the equality weight of each of its
two words, and it never carries out of RAM. A store row reads its increment by lane.

A table decodes exactly when every row passes the mirror and padding checks of both pointers
with the live selector as its `used` value, and every live row passes the overflow check.

## Main results

* `RowDecodes.cycleAt_eq`, `RowDecodes.baseAt_eq`, `RowDecodes.headAt_eq`,
  `RowDecodes.carryAt_eq`, `RowDecodes.deltaAt_eq`: the reads of a decoded row.
* `ranksDecode_iff_checks`: the row checks hold exactly when the table decodes.
* `RanksDecode.pastCapacity`: a decoded table is unused past the capacity.
-/

noncomputable section

namespace BinaryJoltQed.Piop.Reduce.Ports.Epoch1

open BinaryJoltQed.Verifier.Transcript (F128)
open BinaryJoltQed.Piop.Straddle (Projected)
open BinaryJoltQed.Piop.Ports.Epoch1 (deltaLane)
open private pointer_zero inactive_pointer live_pointer from
  BinaryJoltQed.Piop.Reduce.Ports.Proofs.RowDecode

variable {geometry : Geometry} {family : StraddleFamily} {row : Row geometry family}
  {p : Projected}

/-- A decoded row's cycle read at $r$ is $\mathrm{eq}(r, \sigma)$. -/
theorem RowDecodes.cycleAt_eq (decodes : RowDecodes row p)
    (point : Fin geometry.ports.logCycles → F128) :
    row.cycleAt point = equalityWeight point (indexPoint geometry.ports.logCycles p.cycle) := by
  simp only [Row.cycleAt, decodes.cycle, PointerReads.cycleRead, directRead, digit_eval]
  exact factor_digits point p.cycle

/-- A decoded row's base read at $b$ is $\mathrm{lift}_b(8A)$. -/
theorem RowDecodes.baseAt_eq (decodes : RowDecodes row p) (bitPoint : Fin 6 → F128) :
    row.baseAt bitPoint = wordLift bitPoint (BitVec.ofNat 64 (8 * p.baseWord)) := by
  rw [Row.baseAt, decodes.base]
  exact base_lift _ _ (by have := decodes.baseBound; omega) bitPoint

/-- A decoded row's RAM head at $a$ for lane $\ell$ is $\mathrm{eq}(a, A + \ell)$. -/
theorem RowDecodes.headAt_eq (decodes : RowDecodes row p)
    (address : Fin geometry.ports.logRamWords → F128) (lane : Fin 2) :
    row.headAt address lane =
      equalityWeight address (indexPoint geometry.ports.logRamWords (p.baseWord + lane.val)) := by
  rw [Row.headAt, decodes.base]
  exact head_encoded _ address lane decodes.baseBound

/-- A decoded row never carries out of RAM: its overflow product is zero. -/
theorem RowDecodes.carryAt_eq (decodes : RowDecodes row p) : row.carryAt = 0 := by
  rw [Row.carryAt, decodes.base]
  exact (overflow_check geometry.ports family p.baseWord
    (by have := decodes.baseBound; omega)).mpr decodes.baseBound

/-- A decoded store row reads the increment of each lane of its record. -/
theorem RowDecodes.deltaAt_eq (decodes : RowDecodes row p) (store : family = .store)
    (bitPoint : Fin 6 → F128) (lane : Fin 2) :
    row.deltaAt bitPoint lane = wordLift bitPoint (deltaLane p lane.val) := by
  subst store
  have delta : p.delta = some row.delta := by simpa using decodes.delta
  rw [Row.deltaAt, deltaLane, delta]
  fin_cases lane <;> simp

variable (geometry family)

/-- **A table decodes exactly when its rows pass their checks**: both pointers of every row pass
their mirror and padding checks with the live selector as `used`, a live row has no overflow, and a
store row off the live prefix has a zero increment, which the store's value check forces. A live
row then decodes to the cycle and first word that its indicators encode, and any other row is
unused.
`crates/binary-jolt-verifier/src/stages/link/pointer.rs::mirror_summand`,
`crates/binary-jolt-verifier/src/stages/reduce/ports/members.rs::PortFamily::plan_bounds`,
`crates/binary-jolt-verifier/src/bitz/bridge/straddle.rs::delta_claim` -/
theorem ranksDecode_iff_checks (table : Vertex (geometry.recordBits family) → Row geometry family) :
    (∀ g, CheckedPointer (bits := geometry.ports.logCycles) (table g).cycleAux
        (selector geometry family g) ∧
      CheckedPointer (bits := geometry.ports.logRamWords) (table g).baseAux
        (selector geometry family g) ∧
      selector geometry family g * (table g).carryAt = 0 ∧
      (family = .store → selector geometry family g = 0 → (table g).delta = 0)) ↔
    ∃ decoded, RanksDecode geometry family table decoded := by
  constructor
  · intro checks
    have existsRow (g : Vertex (geometry.recordBits family)) :
        ∃ p : Projected, if vertexIndex g < geometry.live family then RowDecodes (table g) p
          else (table g).Unused := by
      obtain ⟨hc, hb, noCarry, delta⟩ := checks g
      by_cases live : vertexIndex g < geometry.live family
      · have sel : selector geometry family g = 1 := by simp [selector, bitValue, live]
        obtain ⟨cycle, hcBound, hcBits⟩ := (mirror_digits_iff (table g).cycleAux).mp hc.1
        obtain ⟨base, hbBound, hbBits⟩ := (mirror_digits_iff (table g).baseAux).mp hb.1
        refine ⟨⟨cycle, base, if family = .store then some (table g).delta else none⟩, ?_⟩
        rw [ite_eq_left live]
        refine ⟨hcBound, ?_, hcBits, hbBits, rfl⟩
        apply (overflow_check geometry.ports family base hbBound).mp
        simpa only [sel, one_mul, Row.carryAt, hbBits] using noCarry
      · have sel : selector geometry family g = 0 := by simp [selector, bitValue, live]
        rw [sel] at hc hb
        refine ⟨Projected.blank family, ?_⟩
        rw [ite_eq_right live]
        exact ⟨pointer_zero hc, pointer_zero hb, fun store => delta store sel⟩
    choose rowAt hrow using existsRow
    refine ⟨fun i => rowAt (recordVertex (geometry.recordBits family) i), fun g => ?_⟩
    have recover : recordVertex (geometry.recordBits family) (vertexIndex g) = g :=
      vertex_recovered g
    simp only [recover]
    exact hrow g
  · rintro ⟨decoded, decodes⟩ g
    have h := decodes g
    by_cases live : vertexIndex g < geometry.live family
    · rw [ite_eq_left live] at h
      rw [show selector geometry family g = 1 by simp [selector, bitValue, live], one_mul]
      exact ⟨live_pointer h.cycleBound h.cycle,
        live_pointer (by have := h.baseBound; omega) h.base, h.carryAt_eq,
        fun _ eq => (one_ne_zero eq).elim⟩
    · rw [ite_eq_right live] at h
      rw [show selector geometry family g = 0 by simp [selector, bitValue, live], zero_mul]
      exact ⟨inactive_pointer h.1, inactive_pointer h.2.1, rfl, fun store _ => h.2.2 store⟩

/-- A live rank within the Boolean cube has the decoded row at that rank. -/
theorem RanksDecode.atRank {table : Vertex (geometry.recordBits family) → Row geometry family}
    {decoded : ℕ → Projected} (decodes : RanksDecode geometry family table decoded)
    {i : ℕ} (live : i < geometry.live family) (bound : i < 2 ^ geometry.recordBits family) :
    ∃ g, RowDecodes (table g) (decoded i) := by
  let g : Vertex (geometry.recordBits family) := finFunctionFinEquiv.symm ⟨i, bound⟩
  have index : vertexIndex g = i :=
    congrArg Fin.val (finFunctionFinEquiv.apply_symm_apply (⟨i, bound⟩ : Fin (2 ^ geometry.recordBits family)))
  exact ⟨g, by simpa only [index, live, ↓reduceIte] using decodes g⟩

/-- **A decoded table is unused past the capacity**, since the live prefix fits in the capacity. -/
theorem RanksDecode.pastCapacity {table : Vertex (geometry.recordBits family) → Row geometry family}
    {decoded : ℕ → Projected} (fits : geometry.Fits family)
    (decodes : RanksDecode geometry family table decoded) :
    PastCapacityUnused geometry family table := by
  intro g past
  have inactive : ¬ vertexIndex g < geometry.live family := by
    unfold Geometry.Fits at fits
    omega
  simpa only [inactive, ↓reduceIte] using decodes g

end BinaryJoltQed.Piop.Reduce.Ports.Epoch1
