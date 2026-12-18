import BinaryJoltQed.Cycle.Access.Decode

/-!
# Soundness of one load or store cycle

For a listed load or store in an aligned program, `cycle_sound_access` proves that `post`
is the machine's next state given the lane relation and the cycle obligations.
This is the analogue of `cycle_sound` for
the eleven instructions with `Instr.isAccess = true`.
-/

namespace BinaryJoltQed.Rv64i

open BinaryJoltQed.Bytecode

variable {K : Nat}

/-- The authenticated update always installs the authenticated successor PC. -/
theorem post_pc (σ : State K) (row : BytecodeRow) (base : BaseWords) (parts : SourceParts)
    (h : parts.ramIndex.toNat < K) : (post σ row base parts h).pc = base.nextPc := by
  unfold post
  split <;> simp [write_pc]

/-- Writing a register's own architectural value back leaves the state unchanged. -/
theorem write_read_self (σ : State K) (r : Reg) : σ.write r (σ.read r) = σ := by
  unfold State.write State.read
  by_cases hr : r = 0
  · simp [hr]
  · simp only [hr, ↓reduceIte]
    congr
    funext r'
    by_cases h : r' = r
    · subst h; simp
    · simp [h]

/-- A routed register index survives the round trip through the row's eight-bit field. -/
@[simp] theorem reg_setWidth_roundtrip (r : Reg) : (r.setWidth 8).setWidth 5 = r := by
  apply BitVec.eq_of_toNat_eq
  simp only [BitVec.toNat_setWidth]
  have := r.isLt
  omega

/-- A load row reads the base register through its `rs2` field. -/
@[simp] theorem rowOf_load_rs2 (lowestAddress pc : Word) (op : LoadOp) (rd rs1 : Reg)
    (imm : BitVec 12) :
    (rowOf lowestAddress pc (.load op rd rs1 imm)).rs2.setWidth 5 = rs1 := by
  cases op <;> simp [rowOf, sourceRow]

/-- A load row writes its destination register. -/
@[simp] theorem rowOf_load_rd (lowestAddress pc : Word) (op : LoadOp) (rd rs1 : Reg)
    (imm : BitVec 12) :
    (rowOf lowestAddress pc (.load op rd rs1 imm)).rd.setWidth 5 = rd := by
  cases op <;> simp [rowOf, sourceRow]

/-- A load row does not select a store. -/
@[simp] theorem rowOf_load_stores (lowestAddress pc : Word) (op : LoadOp) (rd rs1 : Reg)
    (imm : BitVec 12) : stores (rowOf lowestAddress pc (.load op rd rs1 imm)) = false := by
  cases op <;> simp [rowOf, stores_sourceRow]

/-- A store row reads the base register through its `rs2` field. -/
@[simp] theorem rowOf_store_rs2 (lowestAddress pc : Word) (op : StoreOp) (rs2 rs1 : Reg)
    (imm : BitVec 12) : (rowOf lowestAddress pc (.store op rs2 rs1 imm)).rs2.setWidth 5 = rs1 := by
  cases op <;> simp [rowOf, sourceRow]

/-- A store row carries the data register in its `rd` field. -/
@[simp] theorem rowOf_store_rd (lowestAddress pc : Word) (op : StoreOp) (rs2 rs1 : Reg)
    (imm : BitVec 12) : (rowOf lowestAddress pc (.store op rs2 rs1 imm)).rd.setWidth 5 = rs2 := by
  cases op <;> simp [rowOf, sourceRow]

/-- A store row selects a store. -/
@[simp] theorem rowOf_store_stores (lowestAddress pc : Word) (op : StoreOp) (rs2 rs1 : Reg)
    (imm : BitVec 12) : stores (rowOf lowestAddress pc (.store op rs2 rs1 imm)) = true := by
  cases op <;> simp [rowOf, stores_sourceRow]

/-- The decoded equations of a load row, under the obligations, execute the machine's load. -/
private theorem load_exec (prog : Program) (w : Window K) (σ : State K)
    (op : LoadOp) (rd rs1 : Reg) (imm : BitVec 12) (base : BaseWords) (parts : SourceParts)
    (hob : Obligations prog w σ (rowOf w.lowestAddress σ.pc (.load op rd rs1 imm)) base parts)
    (hrel : DecodedRelation w.lowestAddress
      (rowOf w.lowestAddress σ.pc (.load op rd rs1 imm)) base parts) :
    exec w (.load op rd rs1 imm) σ =
      some (post σ (rowOf w.lowestAddress σ.pc (.load op rd rs1 imm)) base parts hob.ramIndex) := by
  obtain ⟨haddr, hrd, hnpc, hal⟩ := (load_decoded _ _ _ _ _ _ _ _).mp hrel
  have hw : op.width = 1 ∨ op.width = 2 ∨ op.width = 4 ∨ op.width = 8 := by
    cases op <;> simp [LoadOp.width]
  have h2 : base.rs2Value = σ.read rs1 := by rw [hob.rs2, rowOf_load_rs2]
  have hloc := access_locate w (σ.read rs1 + sext imm) op.width hw _ base parts hob.ramIndex
    (by rw [haddr, h2, add_sub_lowestAddress]) hal
  have hContained := aligned_access_contained (Nat.mod_lt _ (by decide : 0 < 8)) hw hal
  have hrdf := rowOf_load_rd w.lowestAddress σ.pc op rd rs1 imm
  have hst := rowOf_load_stores w.lowestAddress σ.pc op rd rs1 imm
  simp only [exec, hloc, ite_eq_left hContained, Option.bind_eq_bind, Option.bind_some, post, hst, State.loadAt, Bool.false_eq_true,
    ↓reduceIte, hrdf, write_set_pc, State.next, hnpc, hrd, Option.some.injEq]
  by_cases hd : rd = 0
  · subst hd; simp
  · rw [ite_eq_right hd, hob.ramRead]

/-- The decoded equations of a store row, under the obligations, execute the machine's store. -/
private theorem store_exec (prog : Program) (w : Window K) (σ : State K)
    (op : StoreOp) (rs2 rs1 : Reg) (imm : BitVec 12) (base : BaseWords) (parts : SourceParts)
    (hob : Obligations prog w σ (rowOf w.lowestAddress σ.pc (.store op rs2 rs1 imm)) base parts)
    (hrel : DecodedRelation w.lowestAddress
      (rowOf w.lowestAddress σ.pc (.store op rs2 rs1 imm)) base parts) :
    exec w (.store op rs2 rs1 imm) σ =
      some (post σ (rowOf w.lowestAddress σ.pc (.store op rs2 rs1 imm)) base parts
        hob.ramIndex) := by
  obtain ⟨haddr, hrd, hinc, hnpc, hal⟩ := (store_decoded _ _ _ _ _ _ _ _).mp hrel
  have hw : op.width = 1 ∨ op.width = 2 ∨ op.width = 4 ∨ op.width = 8 := by
    cases op <;> simp [StoreOp.width]
  have h2 : base.rs2Value = σ.read rs1 := by rw [hob.rs2, rowOf_store_rs2]
  have hpre : base.rdPreValue = σ.read rs2 := by rw [hob.rdPre, rowOf_store_rd]
  have hloc := access_locate w (σ.read rs1 + sext imm) op.width hw _ base parts hob.ramIndex
    (by rw [haddr, h2, add_sub_lowestAddress]) hal
  have hContained := aligned_access_contained (Nat.mod_lt _ (by decide : 0 < 8)) hw hal
  have hrdf := rowOf_store_rd w.lowestAddress σ.pc op rs2 rs1 imm
  have hst := rowOf_store_stores w.lowestAddress σ.pc op rs2 rs1 imm
  have hself : ({ σ with pc := σ.pc + 4 } : State K).write rs2 base.rdWriteValue =
      { σ with pc := σ.pc + 4 } := by
    rw [hrd, hpre]
    exact write_read_self { σ with pc := σ.pc + 4 } rs2
  simp only [exec, hloc, ite_eq_left hContained, Option.bind_eq_bind, Option.bind_some, post, hst, ↓reduceIte, hrdf,
    Option.some.injEq, hinc, ← hob.ramRead, hpre, hnpc]
  rw [hself]
  congr 1
  funext j
  simp only [Function.update_apply]

/-- The decoded equations of an access row, under the obligations, execute the instruction:
`exec` returns the authenticated update `post`. -/
theorem access_exec (prog : Program) (w : Window K) (σ : State K)
    (i : Instr) (hi : i.isAccess = true) (base : BaseWords) (parts : SourceParts)
    (hob : Obligations prog w σ (rowOf w.lowestAddress σ.pc i) base parts)
    (hrel : DecodedRelation w.lowestAddress (rowOf w.lowestAddress σ.pc i) base parts) :
    exec w i σ = some (post σ (rowOf w.lowestAddress σ.pc i) base parts hob.ramIndex) := by
  cases i with
  | load op rd rs1 imm => exact load_exec prog w σ op rd rs1 imm base parts hob hrel
  | store op rs2 rs1 imm => exact store_exec prog w σ op rs2 rs1 imm base parts hob hrel
  | _ => simp [Instr.isAccess] at hi

/-- Every authenticated lane cycle of a load or store (`Instr.isAccess`) is one machine step. -/
theorem cycle_sound_access (prog : Program) (hprog : prog.Aligned) (w : Window K) (σ : State K)
    (i : Instr) (hi : i.isAccess = true) (hfetch : prog σ.pc = some i)
    (base : BaseWords) (parts : SourceParts)
    (hob : Obligations prog w σ (rowOf w.lowestAddress σ.pc i) base parts)
    (hrel : Lane.CycleRelation
      (laneWords w.lowestAddress (rowOf w.lowestAddress σ.pc i) base parts)) :
    step prog w σ = some (post σ (rowOf w.lowestAddress σ.pc i) base parts hob.ramIndex) := by
  obtain ⟨j, hj⟩ := Option.isSome_iff_exists.mp hob.succ
  have he := access_exec prog w σ i hi base parts hob
    ((laneWords_relation _ _ _ _ hob.pos).mp hrel)
  apply (step_eq_some_iff prog w σ _).mpr
  refine ⟨(hprog _ i hfetch).1, i, hfetch, he, ?_⟩
  rw [post_pc]
  exact ⟨(hprog _ j hj).1, hob.succ⟩

end BinaryJoltQed.Rv64i
