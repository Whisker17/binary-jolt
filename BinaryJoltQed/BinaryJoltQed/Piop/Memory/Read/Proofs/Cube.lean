import BinaryJoltQed.Piop.Memory.Read.Proofs.Factors
import BinaryJoltQed.Exec.SparseIo

/-!
# Sums of the memory read members on the Boolean cube

The placement indicators remove the unused coordinates of the register and output
members. The RAM member sums native and port reads, with a common coefficient for
native and port protection.
-/

noncomputable section

namespace BinaryJoltQed.Piop.Memory.Read

open Interactive BinaryJoltQed.Protocol BinaryJoltQed.Verifier.Transcript
open BinaryJoltQed.Protocol.EvalContext (mleAt)

/-- The address and cycle indices enumerate the product of their two domains. -/
private theorem sum_cells (config : ReadConfig)
    (f : Fin (2 ^ config.logKRam) → Fin (2 ^ config.logT) → F128) :
    ∑ point : BooleanPoint config, f (addressIndex point) (cycleIndex point) =
      ∑ k, ∑ j, f k j := by
  rw [← (Fin.appendEquiv config.logKRam config.logT).sum_comp, Fintype.sum_prod_type,
    ← finFunctionFinEquiv.sum_comp]
  refine Finset.sum_congr rfl fun a _ => ?_
  rw [← finFunctionFinEquiv.sum_comp]
  simp only [addressIndex, cycleIndex, Fin.appendEquiv_apply, Fin.append_left, Fin.append_right]

/-- The low-address indicator leaves just one copy of every high address. -/
private theorem sum_high {m n a : ℕ} (split : m + n = a) (f : Fin (2 ^ n) → F128) :
    ∑ x : Fin a → Fin 2, (if ∀ i : Fin a, i.val < m → x i = 0 then (1 : F128) else 0) *
        f (finFunctionFinEquiv fun i => x (Fin.cast split (Fin.natAdd m i))) =
      ∑ k, f k := by
  subst a
  have low (u : Fin m → Fin 2) (v : Fin n → Fin 2) :
      (∀ i : Fin (m + n), i.val < m → Fin.append u v i = 0) ↔ u = 0 := by
    constructor
    · intro h
      funext i
      exact (Fin.append_left u v i).symm.trans (h (Fin.castAdd n i) i.isLt)
    · rintro rfl i hi
      exact Fin.append_left (0 : Fin m → Fin 2) v ⟨i.val, hi⟩
  rw [← (Fin.appendEquiv m n).sum_comp, Fintype.sum_prod_type, Finset.sum_comm,
    ← finFunctionFinEquiv.sum_comp]
  simp [Fin.appendEquiv_apply, low, Fin.append_right, ite_mul]

/-- Placement at low address zero leaves a sum over registers and cycles. -/
private theorem sum_register_cells (config : ReadConfig)
    (f : Fin 32 → Fin (2 ^ config.logT) → F128) :
    ∑ point : BooleanPoint config,
        lowAddressZero point * f (registerIndex point) (cycleIndex point) =
      ∑ k, ∑ j, f k j := by
  rw [← (Fin.appendEquiv config.logKRam config.logT).sum_comp, Fintype.sum_prod_type,
    Finset.sum_comm, Finset.sum_comm (f := f), ← finFunctionFinEquiv.sum_comp]
  simp only [lowAddressZero, registerIndex, cycleIndex, Fin.appendEquiv_apply,
    Fin.append_left, Fin.append_right]
  exact Finset.sum_congr rfl fun j _ =>
    sum_high (Nat.sub_add_cancel config.ramBound) (fun k => f k (finFunctionFinEquiv j))

/-- Placement at cycle zero leaves one copy of every address. -/
private theorem sum_output_cells (config : ReadConfig) (f : Fin (2 ^ config.logKRam) → F128) :
    ∑ point : BooleanPoint config, cycleZero point * f (addressIndex point) =
      ∑ k, f k := by
  rw [← (Fin.appendEquiv config.logKRam config.logT).sum_comp, Fintype.sum_prod_type,
    ← finFunctionFinEquiv.sum_comp]
  have zero (v : Fin config.logT → Fin 2) : (∀ i, v i = 0) ↔ v = 0 := funext_iff.symm
  simp [cycleZero, addressIndex, Fin.appendEquiv_apply, Fin.append_left, Fin.append_right,
    zero, ite_mul]

/-- Summing selected states commutes with extending the bit and cycle variables. -/
private theorem read_sum {m n : ℕ} (p : Fin 6 → F128) (r : Fin n → F128)
    (selector : Fin m → Fin (2 ^ n) → F128)
    (state : Fin m → Fin 64 → Fin (2 ^ n) → F128) :
    ∑ k, ∑ j, Protocol.eq r (Protocol.bits j) * selector k j *
        mleAt p (fun i => state k i j) =
      twoPartValue p r (fun i j => ∑ k, selector k j * state k i j) := by
  simp only [mleAt, twoPartValue, Finset.mul_sum]
  rw [Finset.sum_comm, Finset.sum_comm (f := fun i j =>
    ∑ k, Protocol.eq p (Protocol.bits i) * Protocol.eq r (Protocol.bits j) *
      (selector k j * state k i j))]
  refine Finset.sum_congr rfl fun j _ => ?_
  rw [Finset.sum_comm]
  exact Finset.sum_congr rfl fun i _ => Finset.sum_congr rfl fun k _ => by ring

/-- Three selectors of the same state can be combined before the bit and cycle sums.
The weights do not depend on the selected register, bit or cycle. -/
private theorem combined_reads {n : ℕ} (p : Fin 6 → F128) (r : Fin n → F128)
    (weights : Fin 3 → F128) (first second destination : Fin 32 → Fin (2 ^ n) → F128)
    (state : Fin 32 → Fin 64 → Fin (2 ^ n) → F128) :
    twoPartValue p r (fun i j => ∑ k,
      (weights 0 * first k j + weights 1 * second k j + weights 2 * destination k j) *
        state k i j) =
      weights 0 * twoPartValue p r (fun i j => ∑ k, first k j * state k i j) +
      weights 1 * twoPartValue p r (fun i j => ∑ k, second k j * state k i j) +
      weights 2 * twoPartValue p r (fun i j => ∑ k, destination k j * state k i j) := by
  simp only [twoPartValue, add_mul, Finset.sum_add_distrib, mul_add, Finset.mul_sum, mul_assoc]
  simp only [mul_left_comm]

variable (config : ReadConfig) {oracle : OracleBundle} {plan : PortPlan}
  (hooks : PortHooks config oracle plan) (bits : ReadBits config) (data : oracle.Data)
  (p : Fin 6 → F128) (r₃ : Fin config.logT → F128) (τ : Fin config.logKRam → F128)
  (γ : Fin 3 → F128) (draws : PortDraws config.logKRam plan)

/-- The register member sums to the linear combination of the three register reads. -/
theorem registers_cube_sum :
    ∑ point : BooleanPoint config, memberValue (fun f => f point)
        (readFactors config hooks bits data p r₃ τ γ draws 0) =
      γ 0 * twoPartValue p r₃ (Tables.rs1 config.widths (readFieldTable bits) config.pub) +
      γ 1 * twoPartValue p r₃ (Tables.rs2 config.widths (readFieldTable bits) config.pub) +
      γ 2 * twoPartValue p r₃ (Tables.rdPre config.widths (readFieldTable bits) config.pub) := by
  let table := readFieldTable bits
  let selectors := fun k j =>
    γ 0 * Tables.rs1Ra config.widths table config.pub k j +
    γ 1 * Tables.rs2Ra config.widths table config.pub k j +
    γ 2 * Tables.rdWa config.widths table config.pub k j
  let state := Tables.regVal config.widths table config.pub
  have placed := sum_register_cells config (fun k j =>
    Protocol.eq r₃ (Protocol.bits j) * selectors k j * mleAt p (fun i => state k i j))
  refine Eq.trans ?_ (placed.trans ((read_sum p r₃ selectors state).trans ?_))
  · refine Finset.sum_congr rfl fun point _ => ?_
    rw [memberValue, Fin.sum_univ_succ]
    simp [readFactors, portMemberFactors, registersFactors, selectors, table, state, mul_assoc]
  · exact combined_reads p r₃ γ (Tables.rs1Ra config.widths table config.pub)
      (Tables.rs2Ra config.widths table config.pub) (Tables.rdWa config.widths table config.pub)
      state

/-- The output member sums to the output residual at the address challenge. -/
theorem outputs_cube_sum :
    ∑ point : BooleanPoint config, memberValue (fun f => f point)
        (readFactors config hooks bits data p r₃ τ γ draws 2) =
      mleAt τ (portOutputResidual config hooks bits data p) := by
  refine Eq.trans ?_ (sum_output_cells config (fun k =>
    Protocol.eq τ (Protocol.bits k) * portOutputResidual config hooks bits data p k))
  refine Finset.sum_congr rfl fun point _ => ?_
  rw [memberValue, Fin.sum_univ_succ]
  simp [readFactors, portMemberFactors, portOutputFactors, portOutputResidual,
    mul_assoc, mul_left_comm]

/-- Selecting the protected state gives the native read plus the native protection term. -/
private theorem native_ram_sum (γp : F128) :
    ∑ k, ∑ j, Protocol.eq r₃ (Protocol.bits j) *
        Tables.ramRa config.widths (readFieldTable bits) k j *
        mleAt p (fun i => portProtectedRamVal config hooks bits data γp k i j) =
      twoPartValue p r₃ (portRamRead config hooks bits data) +
        γp * twoPartValue p r₃ (protectedResidual config bits) := by
  rw [read_sum]
  simp only [twoPartValue, portProtectedRamVal, portRamRead, protectedResidual, mul_add,
    Finset.sum_add_distrib, Finset.sum_mul, Finset.mul_sum]
  refine congrArg₂ (· + ·) rfl ?_
  exact Finset.sum_congr rfl fun i _ => Finset.sum_congr rfl fun j _ =>
    Finset.sum_congr rfl fun k _ => by ring

/-- Disjointness removes the protection increment from every port read. -/
private theorem accessor_sum (active : PortReadsDisjoint config hooks bits data)
    (γp : F128) (k : Fin (2 ^ config.logKRam)) (j : Fin (2 ^ config.logT)) :
    ∑ accessor, hooks.readTable draws accessor data k j *
        mleAt p (fun i => portProtectedRamVal config hooks bits data γp k i j) =
      (∑ accessor, hooks.readTable draws accessor data k j) *
        mleAt p (fun i => portRamVal config hooks bits data k i j) := by
  rw [Finset.sum_mul]
  refine Finset.sum_congr rfl fun accessor _ => ?_
  simp only [mleAt, Finset.mul_sum]
  refine Finset.sum_congr rfl fun i _ => ?_
  have increment := active draws accessor k i j
  unfold portProtectedRamVal
  rw [mul_add, mul_add, add_eq_left]
  calc
    _ = Protocol.eq p (Protocol.bits i) * γp * Tables.protectedMask config.protectedWords k *
        (hooks.readTable draws accessor data k j *
          (Tables.store config.widths (readFieldTable bits) config.pub j *
            Tables.incTable (readFieldTable bits) i j)) := by ring
    _ = 0 := by rw [increment, mul_zero]

/-- The writers' terms sum to the extension of the address-separated port residual. -/
private theorem writer_sum (γp : F128) (q : Fin config.logKRam → F128) :
    ∑ k, ∑ j, ∑ writer,
        γp * Protocol.eq r₃ (Protocol.bits j) * Protocol.eq q (Protocol.bits k) *
          Tables.protectedMask config.protectedWords k *
          mleAt p (fun i => hooks.writeTable writer data k i j) =
      γp * mleAt q (portWriteResidual config hooks data p r₃) := by
  simp only [mleAt, portWriteResidual, twoPartValue, portWrites, Finset.mul_sum]
  refine Finset.sum_congr rfl fun k _ => ?_
  conv_rhs => rw [Finset.sum_comm]
  refine Finset.sum_congr rfl fun j _ => ?_
  rw [Finset.sum_comm]
  exact Finset.sum_congr rfl fun i _ => Finset.sum_congr rfl fun writer _ => by ring

/-- The native residual is constant across addresses and shares the writers' coefficient. -/
private theorem combined_protection (q : Fin config.logKRam → F128) :
    mleAt q (combinedProtectionResidual config hooks bits data p r₃) =
      twoPartValue p r₃ (protectedResidual config bits) +
        mleAt q (portWriteResidual config hooks data p r₃) := by
  have weights := Exec.mleAt_one q
  simp only [mleAt, mul_one] at weights
  simp only [mleAt, combinedProtectionResidual, mul_add, Finset.sum_add_distrib,
    ← Finset.sum_mul, weights, one_mul]

/-- The RAM member sums to the native read, the folded port reads and the protection test. -/
theorem ram_cube_sum (active : PortReadsDisjoint config hooks bits data) :
    ∑ point : BooleanPoint config, memberValue (fun f => f point)
        (readFactors config hooks bits data p r₃ τ γ draws 1) =
      twoPartValue p r₃ (portRamRead config hooks bits data) +
        (∑ k, ∑ cycle, (∑ accessor, hooks.readTable draws accessor data k cycle) *
          mleAt p (fun bit => portRamVal config hooks bits data k bit cycle)) +
        protectionCoefficient plan draws.2 * mleAt (writerAddress plan draws.2)
          (combinedProtectionResidual config hooks bits data p r₃) := by
  let γp := protectionCoefficient plan draws.2
  let q := writerAddress plan draws.2
  let protectedState := fun k j =>
    mleAt p (fun i => portProtectedRamVal config hooks bits data γp k i j)
  let native := fun k j => Protocol.eq r₃ (Protocol.bits j) *
    Tables.ramRa config.widths (readFieldTable bits) k j * protectedState k j
  let reads := fun k j =>
    ∑ accessor, hooks.readTable draws accessor data k j * protectedState k j
  let writes := fun k j => ∑ writer,
    γp * Protocol.eq r₃ (Protocol.bits j) * Protocol.eq q (Protocol.bits k) *
      Tables.protectedMask config.protectedWords k *
      mleAt p (fun i => hooks.writeTable writer data k i j)
  have cells := sum_cells config (fun k j => native k j + (reads k j + writes k j))
  refine Eq.trans ?_ (cells.trans ?_)
  · refine Finset.sum_congr rfl fun point _ => ?_
    rw [memberValue, Fin.sum_univ_succ]
    simp only [readFactors, Fin.cons_succ]
    erw [Fin.sum_univ_add (a := accessorCount plan) (b := writerCount plan)]
    simp [portMemberFactors, portRamReadFactors, portRamTerms,
      native, reads, writes, protectedState, γp, q]
  · simp only [Finset.sum_add_distrib, native, reads, writes, protectedState,
      accessor_sum config hooks bits data p draws active, native_ram_sum, writer_sum,
      combined_protection, γp, q]
    ring

end BinaryJoltQed.Piop.Memory.Read
