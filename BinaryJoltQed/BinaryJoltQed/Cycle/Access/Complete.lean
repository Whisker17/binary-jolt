import BinaryJoltQed.Cycle.Access.Sound

/-!
# Completeness of one load or store cycle

For a nonempty window that requires alignment (`zicclsm` false), `cycle_complete_access`
gives each successful load or store step an honest witness (`accessBase`, `accessParts`).
The honest RAM index and byte offset are the doubleword
and offset that `Window.locate` returns. A load's increment is the XOR difference of the destination, and a
store's increment is the XOR difference of the RAM word. This is the analogue of `cycle_complete`
for the eleven instructions with `Instr.isAccess = true`.
-/

namespace BinaryJoltQed.Rv64i

open BinaryJoltQed.Bytecode

variable {K : Nat}

/-- The honest source parts of an access located at doubleword `idx` and byte offset `off`.
Rust's witness builder splits the relative address into the RAM index `relative_address / 8`
and the position `relative_address % 8`
(`crates/binary-jolt-arith/src/cycle.rs::sheet_row_with_parts`), and `locate_spec` shows that
`Window.locate` returns the same pair. The increment `inc` is `CycleFacts::increment`
(`crates/binary-jolt-arith/src/cycle.rs::increment`): the RAM word's XOR difference for a store and
the destination's XOR difference otherwise. The three flags are false because access rows have no
comparison or JALR bit. -/
def accessParts (inc : Word) (idx off : Nat) : SourceParts :=
  { inc := inc, ramIndex := BitVec.ofNat 64 idx, pos := BitVec.ofNat 8 off
    keysDiffer := false, shouldBranch := false, jalrLowBit := false }

/-- The honest base words of an access cycle, as `BaseWords::from_facts` builds them
(`crates/binary-jolt-arith/src/words.rs::from_facts`): the routed register reads, the given
destination write, the RAM word at `idx` as the RAM pre-value, and the fall-through successor.
The two history fields `prevAddress` and `prevFT2` are zero because the decoded equations of
RV64I load and store rows never read `PrevAddress` or `PrevFT2` (`load_decoded` and
`store_decoded` in `Cycle/Access/Decode.lean` do not mention them). -/
def accessBase (σ : State K) (row : BytecodeRow) (rdWrite : Word) (idx : Fin K) : BaseWords :=
  { rs1Value := σ.read (row.rs1.setWidth 5), rs2Value := σ.read (row.rs2.setWidth 5)
    rdWriteValue := rdWrite, rdPreValue := σ.read (row.rd.setWidth 5)
    ramReadValue := σ.ram idx, nextPc := σ.pc + 4, prevAddress := 0, prevFT2 := 0 }

/-- A located access gives honest parts whose RAM index is the doubleword, whose position is
the byte offset, whose decoded address offset is the address minus `lowestAddress`, and whose byte
offset is aligned to the width.
The window must require alignment (`w.zicclsm = false`). Otherwise the byte offset need not be
a multiple of the width, and the access may span two doublewords. -/
theorem accessParts_of_locate (w : Window K)
    (hRequiresAlignment : w.zicclsm = false) (a : Word) (width : Nat)
    (hw : width = 1 ∨ width = 2 ∨ width = 4 ∨ width = 8) (idx : Fin K) (off : Nat)
    (hl : w.locate a width = some (idx, off)) (inc : Word) (row : BytecodeRow)
    (base : BaseWords) :
    (accessParts inc idx.val off).ramIndex.toNat = idx.val ∧
      (accessParts inc idx.val off).pos.toNat % 8 = off ∧
      Sources.fromParts row base (accessParts inc idx.val off) w.lowestAddress .RamAddress =
        a - w.lowestAddress ∧ off % width = 0 := by
  have hsum := ((locate_spec w a width idx off hw).mp hl).1
  obtain ⟨hfit, hal⟩ := locate_contained w a width idx off hw hRequiresAlignment hl
  have hK := w.fits
  have hlow := w.aligned
  have hidx := idx.isLt
  have hi : (accessParts inc idx.val off).ramIndex.toNat = idx.val := by
    simp only [accessParts, BitVec.toNat_ofNat]
    omega
  have hp : (accessParts inc idx.val off).pos.toNat = off := by
    simp only [accessParts, BitVec.toNat_ofNat]
    omega
  refine ⟨hi, by rw [hp]; omega, ?_, ?_⟩
  · apply BitVec.eq_of_toNat_eq
    rw [ramAddress_toNat _ _ _ _ (by omega), hi, hp, BitVec.toNat_sub]
    have := a.isLt
    have := w.lowestAddress.isLt
    omega
  · rcases hw with rfl | rfl | rfl | rfl <;> omega

/-- The honest witness of a machine step of a load located at doubleword `idx` and byte offset
`off`: `accessBase` with the loaded value (zero for destination `x0`) and `accessParts` with the
destination's XOR difference satisfy the obligations and the lane relation, and their update
`post` is the step's result.
The window must require alignment (`w.zicclsm = false`): the RV64I access lines check that the
address is a multiple of the width, so they reject a misaligned access, which a window with
`zicclsm` true allows. -/
theorem load_complete_honest (prog : Program) (w : Window K)
    (hRequiresAlignment : w.zicclsm = false) (σ σ' : State K)
    (op : LoadOp) (rd rs1 : Reg) (imm : BitVec 12) (hs : (prog σ'.pc).isSome)
    (hexec : exec w (.load op rd rs1 imm) σ = some σ') {idx : Fin K} {off : Nat}
    (hl : w.locate (σ.read rs1 + sext imm) op.width = some (idx, off)) :
    let row := rowOf w.lowestAddress σ.pc (.load op rd rs1 imm)
    let value : Word := if rd = 0 then 0 else op.extend (σ.ram idx >>> (8 * off))
    let base := accessBase σ row value idx
    let parts := accessParts (base.rdPreValue ^^^ value) idx.val off
    ∃ hob : Obligations prog w σ row base parts,
      Lane.CycleRelation (laneWords w.lowestAddress row base parts) ∧
      post σ row base parts hob.ramIndex = σ' := by
  intro row value base parts
  have hw : op.width = 1 ∨ op.width = 2 ∨ op.width = 4 ∨ op.width = 8 := by
    cases op <;> simp [LoadOp.width]
  have hσ' : σ' = σ.next rd (op.extend (σ.ram idx >>> (8 * off))) := by
    have hContained := (locate_contained w _ _ idx off hw hRequiresAlignment hl).1
    simp only [exec, hl, Option.bind_eq_bind, Option.bind_some, Option.some.injEq,
      State.loadAt, ite_eq_left hContained] at hexec
    exact hexec.symm
  obtain ⟨hi, hp, haddr, hal⟩ :=
    accessParts_of_locate w hRequiresAlignment _ _ hw idx off hl (base.rdPreValue ^^^ value) row base
  have hpc : σ'.pc = σ.pc + 4 := by rw [hσ']; rfl
  have hob : Obligations prog w σ row base parts :=
    { rs1 := rfl, rs2 := rfl, rdPre := rfl
      rdWrite := by
        simp only [row, rowOf_load_stores, Bool.false_eq_true, ↓reduceIte, parts, accessParts,
          xor_cancel_left]
        rfl
      ramIndex := by rw [hi]; exact idx.isLt
      ramRead := by
        change σ.ram idx = σ.ram ⟨(accessParts _ idx.val off).ramIndex.toNat, _⟩
        congr 1
        exact Fin.ext hi.symm
      succ := by change (prog (σ.pc + 4)).isSome; rw [← hpc]; exact hs
      pos := by
        have : (accessParts (base.rdPreValue ^^^ value) idx.val off).pos.toNat < 2 ^ 8 :=
          BitVec.isLt _
        change (accessParts (base.rdPreValue ^^^ value) idx.val off).pos.toNat < 64
        have hoff : off < 8 := by
          obtain ⟨-, h, -⟩ := (locate_spec w _ _ idx off hw).mp hl
          omega
        simp only [accessParts, BitVec.toNat_ofNat]
        omega }
  have hdec : DecodedRelation w.lowestAddress row base parts := by
    apply (load_decoded _ _ _ _ _ _ _ _).mpr
    refine ⟨?_, ?_, rfl, ?_⟩
    · refine haddr.trans ?_
      rw [add_sub_lowestAddress]
      simp [base, accessBase, row]
    · have hp' : parts.pos.toNat % 8 = off := hp
      change value = _
      rw [hp']
      rfl
    · rw [hp]; exact hal
  refine ⟨hob, (laneWords_relation _ _ _ _ hob.pos).mpr hdec, ?_⟩
  have he := access_exec prog w σ (.load op rd rs1 imm) rfl base parts hob hdec
  rw [hexec] at he
  exact (Option.some.inj he).symm

/-- Every machine step of a load has a lane witness whose update is the step.
The window must require alignment (`w.zicclsm = false`): the RV64I access lines check that the
address is a multiple of the width, so they reject a misaligned access, which a window with
`zicclsm` true allows. -/
private theorem load_complete (prog : Program) (w : Window K)
    (hRequiresAlignment : w.zicclsm = false) (σ σ' : State K)
    (op : LoadOp) (rd rs1 : Reg) (imm : BitVec 12) (hs : (prog σ'.pc).isSome)
    (hexec : exec w (.load op rd rs1 imm) σ = some σ') :
    ∃ base parts, ∃ hob : Obligations prog w σ (rowOf w.lowestAddress σ.pc (.load op rd rs1 imm))
        base parts,
      Lane.CycleRelation
        (laneWords w.lowestAddress (rowOf w.lowestAddress σ.pc (.load op rd rs1 imm))
          base parts) ∧
      post σ (rowOf w.lowestAddress σ.pc (.load op rd rs1 imm)) base parts hob.ramIndex = σ' := by
  cases hl : w.locate (σ.read rs1 + sext imm) op.width with
  | none => simp [exec, hl] at hexec
  | some p => exact ⟨_, _, load_complete_honest prog w hRequiresAlignment σ σ' op rd rs1 imm hs hexec hl⟩

/-- The honest witness of a machine step of a store located at doubleword `idx` and byte offset
`off`: `accessBase` and `accessParts` with the RAM word's XOR difference satisfy the
obligations and the lane relation, and their update `post` is the step's result.
The window must require alignment (`w.zicclsm = false`): the RV64I access lines check that the
address is a multiple of the width, so they reject a misaligned access, which a window with
`zicclsm` true allows. -/
theorem store_complete_honest (prog : Program) (w : Window K)
    (hRequiresAlignment : w.zicclsm = false) (σ σ' : State K)
    (op : StoreOp) (rs2 rs1 : Reg) (imm : BitVec 12) (hs : (prog σ'.pc).isSome)
    (hexec : exec w (.store op rs2 rs1 imm) σ = some σ') {idx : Fin K} {off : Nat}
    (hl : w.locate (σ.read rs1 + sext imm) op.width = some (idx, off)) :
    let row := rowOf w.lowestAddress σ.pc (.store op rs2 rs1 imm)
    let base := accessBase σ row (σ.read rs2) idx
    let parts := accessParts (σ.ram idx ^^^ storeBytes (σ.ram idx) (σ.read rs2) op.width off)
      idx.val off
    ∃ hob : Obligations prog w σ row base parts,
      Lane.CycleRelation (laneWords w.lowestAddress row base parts) ∧
      post σ row base parts hob.ramIndex = σ' := by
  intro row base parts
  have hw : op.width = 1 ∨ op.width = 2 ∨ op.width = 4 ∨ op.width = 8 := by
    cases op <;> simp [StoreOp.width]
  have hpc : σ'.pc = σ.pc + 4 := by
    have hContained := (locate_contained w _ _ idx off hw hRequiresAlignment hl).1
    simp only [exec, hl, Option.bind_eq_bind, Option.bind_some, Option.some.injEq,
      ite_eq_left hContained] at hexec
    rw [← hexec]
  obtain ⟨hi, hp, haddr, hal⟩ := accessParts_of_locate w hRequiresAlignment _ _ hw idx off hl
    (σ.ram idx ^^^ storeBytes (σ.ram idx) (σ.read rs2) op.width off) row base
  have hob : Obligations prog w σ row base parts :=
    { rs1 := rfl, rs2 := rfl, rdPre := rfl
      rdWrite := by
        simp only [row, base, accessBase, rowOf_store_stores, ↓reduceIte, rowOf_store_rd]
        simp
      ramIndex := by rw [hi]; exact idx.isLt
      ramRead := by
        change σ.ram idx = σ.ram ⟨(accessParts _ idx.val off).ramIndex.toNat, _⟩
        congr 1
        exact Fin.ext hi.symm
      succ := by change (prog (σ.pc + 4)).isSome; rw [← hpc]; exact hs
      pos := by
        have hoff : off < 8 := by
          obtain ⟨-, h, -⟩ := (locate_spec w _ _ idx off hw).mp hl
          omega
        change (accessParts _ idx.val off).pos.toNat < 64
        simp only [accessParts, BitVec.toNat_ofNat]
        omega }
  have hdec : DecodedRelation w.lowestAddress row base parts := by
    apply (store_decoded _ _ _ _ _ _ _ _).mpr
    refine ⟨?_, ?_, ?_, rfl, ?_⟩
    · refine haddr.trans ?_
      rw [add_sub_lowestAddress]
      simp [base, accessBase, row]
    · simp [base, accessBase, row]
    · have hp' : parts.pos.toNat % 8 = off := hp
      rw [hp']
      simp only [base, accessBase, parts, accessParts, xor_cancel_left, row, rowOf_store_rd]
    · rw [hp]; exact hal
  refine ⟨hob, (laneWords_relation _ _ _ _ hob.pos).mpr hdec, ?_⟩
  have he := access_exec prog w σ (.store op rs2 rs1 imm) rfl base parts hob hdec
  rw [hexec] at he
  exact (Option.some.inj he).symm

/-- Every machine step of a store has a lane witness whose update is the step.
The window must require alignment (`w.zicclsm = false`): the RV64I access lines check that the
address is a multiple of the width, so they reject a misaligned access, which a window with
`zicclsm` true allows. -/
private theorem store_complete (prog : Program) (w : Window K)
    (hRequiresAlignment : w.zicclsm = false) (σ σ' : State K)
    (op : StoreOp) (rs2 rs1 : Reg) (imm : BitVec 12) (hs : (prog σ'.pc).isSome)
    (hexec : exec w (.store op rs2 rs1 imm) σ = some σ') :
    ∃ base parts, ∃ hob : Obligations prog w σ (rowOf w.lowestAddress σ.pc (.store op rs2 rs1 imm))
        base parts,
      Lane.CycleRelation
        (laneWords w.lowestAddress (rowOf w.lowestAddress σ.pc (.store op rs2 rs1 imm))
          base parts) ∧
      post σ (rowOf w.lowestAddress σ.pc (.store op rs2 rs1 imm)) base parts hob.ramIndex = σ' := by
  cases hl : w.locate (σ.read rs1 + sext imm) op.width with
  | none => simp [exec, hl] at hexec
  | some p => exact ⟨_, _, store_complete_honest prog w hRequiresAlignment σ σ' op rs2 rs1 imm hs hexec hl⟩

/-- Every machine step of a load or store (`Instr.isAccess`) has a lane witness that satisfies
the obligations and the lane relation, and whose authenticated update is the step.
The window must require alignment (`w.zicclsm = false`): the RV64I access lines check that the
address is a multiple of the width, so they reject a misaligned access, which a window with
`zicclsm` true allows. -/
theorem cycle_complete_access (prog : Program) (w : Window K)
    (hRequiresAlignment : w.zicclsm = false) (hK : 0 < K) (σ σ' : State K)
    (i : Instr) (hi : i.isAccess = true) (hfetch : prog σ.pc = some i)
    (hstep : step prog w σ = some σ') :
    ∃ base parts, ∃ hob : Obligations prog w σ (rowOf w.lowestAddress σ.pc i) base parts,
      Lane.CycleRelation (laneWords w.lowestAddress (rowOf w.lowestAddress σ.pc i) base parts) ∧
      post σ (rowOf w.lowestAddress σ.pc i) base parts hob.ramIndex = σ' := by
  -- `hK` keeps the shape of `cycle_complete`. An access locates its own RAM word, which
  -- already shows `0 < K`.
  have _ := hK
  obtain ⟨-, j, hj, hexec, -, hs⟩ := (step_eq_some_iff prog w σ σ').mp hstep
  rw [hfetch, Option.some.injEq] at hj
  subst hj
  cases i with
  | load op rd rs1 imm => exact load_complete prog w hRequiresAlignment σ σ' op rd rs1 imm hs hexec
  | store op rs2 rs1 imm => exact store_complete prog w hRequiresAlignment σ σ' op rs2 rs1 imm hs hexec
  | _ => simp [Instr.isAccess] at hi

end BinaryJoltQed.Rv64i
