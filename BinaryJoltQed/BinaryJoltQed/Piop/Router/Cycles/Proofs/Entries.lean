import BinaryJoltQed.Exec.Bridge
import BinaryJoltQed.Piop.Router.Cycles.Statements
import BinaryJoltQed.Protocol.Constraints.Encoding
import BinaryJoltQed.Protocol.Routes.Correct.Invalid
import BinaryJoltQed.Run.Sound.Transfer

/-!
# The machine entries of the router cycle batch

## Main statements

* `registerReads_of_oneHot`: proof of `RegisterReadsOfOneHot`.
* `registerZero_stays_zero`: proof of `RegisterZeroStaysZero`.
* `ramAccess_of_wordSelected`: proof of `RamAccessOfWordSelected`.
* `routerCyclesEntries_of_constraints`: proof of `RouterCyclesEntriesOfConstraints`.
-/

namespace BinaryJoltQed.Piop.Router.Cycles

open BinaryJoltQed.Protocol BinaryJoltQed.Verifier BinaryJoltQed.Verifier.Transcript
open BinaryJoltQed.Bytecode (BytecodeRow Configuration)
open BinaryJoltQed.Run.Sound

variable {admitted : Admitted} {witness : BitTable admitted}

/-- The restored indicators over the opening field select the same digits over the bit field. -/
private theorem witness_oneHot (hot : ChunksOneHot admitted.widths (fieldTable witness)) :
    ∀ j, ∀ c ∈ Layout.constraintChunks admitted.widths, Tables.OneHot (witness j) c.1 c.2 := by
  apply oneHot_of_chunksOneHot
  intro c j
  obtain ⟨v, hv⟩ := hot c j
  refine ⟨v, fun w => bitHom_injective (F := F128) ?_⟩
  rw [← Tables.mirrorChunk_map, ← Tables.embed_eq_mapTable, Tables.map_indicator]
  exact hv w

/-- A valid fetch reads the same source row for the register selectors and the lane equations. -/
private theorem selectedSource (R : Type) [CommRing R] [CharP R 2]
    (hot : ChunksOneHot admitted.widths (fieldTable witness))
    (rows : LaneRowsHold admitted.widths (fieldTable witness) admitted.pub
      admitted.lowestAddress.toBitVec) (j : Fin (2 ^ admitted.logT)) :
    ∃ (k : Fin (2 ^ admitted.logKBytecode)) (instr : Rv64i.Instr),
      (∀ f : Fin (2 ^ admitted.logKBytecode) → R,
        Tables.fetch admitted.widths (fun t y => Tables.ofBool (witness t y)) f j = f k) ∧
      StoresRow admitted.pub k (laneRow witness admitted.widths admitted.pub j) ∧
      laneRow witness admitted.widths admitted.pub j =
        Rv64i.rowOf admitted.lowestAddress.toBitVec (admitted.pub.pc k) instr := by
  obtain ⟨b, hb, holds⟩ := rows
  obtain rfl := boolBits_eq_of_embed (R := F128) (b₁ := witness) hb
  have bcHot : ∀ c ∈ Layout.bytecodeChunks admitted.widths, Tables.OneHot (witness j) c.1 c.2 :=
    fun c hc => witness_oneHot hot j c (by simp [Layout.constraintChunks, hc])
  obtain ⟨bound, fetch⟩ :=
    bytecodeRowSelected_bytecodeIndex (R := R) admitted.widths witness j bcHot
  let k : Fin (2 ^ admitted.logKBytecode) := ⟨_, bound⟩
  have valid : admitted.pub.valid k = true := by
    cases h : admitted.pub.valid k with
    | true => rfl
    | false => exact False.elim (Routes.not_laneHolds_invalid admitted.widths witness
        admitted.pub admitted.encoded j bcHot (k := k) rfl h (holds j))
  obtain ⟨instr, -, -, stored⟩ := admitted.sourceRows k valid
  have row := laneRow_rowOf witness admitted.widths admitted.pub admitted.lowestAddress.toBitVec
    j bcHot bound instr stored
  exact ⟨k, instr, fetch, row.symm ▸ stored, row⟩

/-- One-hot chunks and `LaneRowsHold` give the register reads. -/
theorem registerReads_of_oneHot : RegisterReadsOfOneHot := by
  intro admitted witness hot rows
  rw [registerReads_iff_oneHot]
  intro j
  obtain ⟨k, _, fetch, stored, -⟩ := selectedSource F128 hot rows j
  change ∀ f : Fin (2 ^ admitted.logKBytecode) → F128,
    Tables.fetch admitted.widths (fieldTable witness) f j = f k at fetch
  refine ⟨⟨_, stored.rs1_lt⟩, ⟨_, stored.rs2_lt⟩, ⟨_, stored.rd_lt⟩,
    fun u => ?_, fun u => ?_, fun u => ?_⟩
  · simp [Tables.rs1Ra, fetch, stored.rs1, Tables.ofBool, Fin.ext_iff]
  · simp [Tables.rs2Ra, fetch, stored.rs2, Tables.ofBool, Fin.ext_iff]
  · simp [Tables.rdWa, fetch, stored.rd, Tables.ofBool, Fin.ext_iff]

/-- A non-store source row targeting x0 has no register output on any of the three routes. -/
private theorem rdExpected_zero {lowestAddress pc : Rv64i.Word} {instr : Rv64i.Instr}
    {row : BytecodeRow} (source : row = Rv64i.rowOf lowestAddress pc instr)
    (dest : row.rd.toNat = 0) (nonstore : row.variant.any isStore = false)
    (dense : ∀ v, row.variant = some v → v ∈ Configuration.rv64i.variants)
    (s : Bytecode.Sources) : (row.outputs .rv64i s).rdExpected = 0 := by
  obtain ⟨imm, v, rs1, rs2, rd, hrow⟩ := rowOf_eq_sourceRow lowestAddress pc instr
  rw [hrow] at source
  subst row
  have hrd : rd = 0 := by
    change (rd.setWidth 8).toNat = 0 at dest
    rw [BitVec.toNat_setWidth] at dest
    apply BitVec.eq_of_toNat_eq
    have := rd.isLt
    change rd.toNat = 0
    omega
  subst rd
  have mem := dense (Rv64i.withRdX0 v) rfl
  change isStore (Rv64i.withRdX0 v) = false at nonstore
  have lines : ∀ u ∈ Configuration.rv64i.variants, Rv64i.withRdX0 u = u → isStore u = false →
      (u.lineFor .rv64i).rdExpected = [] ∧ (u.lineFor .rv64i).shift = none ∧
        (u.lineFor .rv64i).access.bind (·.kind) = none := by decide
  have fixed : Rv64i.withRdX0 (Rv64i.withRdX0 v) = Rv64i.withRdX0 v := by cases v <;> rfl
  obtain ⟨output, shift, access⟩ := lines _ mem fixed nonstore
  simp only [Rv64i.sourceRow, ↓reduceIte, BytecodeRow.outputs, Bytecode.shiftOutput,
    Bytecode.loadOutput, output, shift, access]
  simp [Bytecode.Form.eval]

/-- Every bit of a zero lane word is zero in the bit field. -/
private theorem bit_zero_of_wordOf_zero {f : Fin 64 → ZMod 2} (h : wordOf f = 0) (i : Fin 64) :
    f i = 0 := by
  have bit := getLsbD_wordOf f i
  simp [h] at bit
  generalize f i = b at bit ⊢
  revert b
  decide

/-- The register-zero update either has a closed gate or is the lane's zero write. -/
private theorem regZero_step (hot : ChunksOneHot admitted.widths (fieldTable witness))
    (rows : LaneRowsHold admitted.widths (fieldTable witness) admitted.pub
      admitted.lowestAddress.toBitVec) (i : Fin 64) (j : Fin (2 ^ admitted.logT))
    (before : Tables.regVal admitted.widths (boolTable witness) admitted.pub 0 i j = 0) :
    regAt admitted.widths (boolTable witness) admitted.pub 0 i (j.val + 1) = 0 := by
  obtain ⟨k, instr, fetch, stored, source⟩ := selectedSource (ZMod 2) hot rows j
  change ∀ f : Fin (2 ^ admitted.logKBytecode) → ZMod 2,
    Tables.fetch admitted.widths (boolTable witness) f j = f k at fetch
  let row := laneRow witness admitted.widths admitted.pub j
  have rdWa (u : Fin 32) : Tables.rdWa admitted.widths (boolTable witness) admitted.pub u j =
      if u.val = row.rd.toNat then 1 else 0 := by
    simp [Tables.rdWa, fetch, stored.rd, Tables.ofBool, row]
  rw [regAt_succ _ _ _ _ _ _ j.isLt, ← regVal_eq_regAt _ _ _ _ _ j]
  by_cases dest : row.rd.toNat = 0
  · have selects (u : Fin 32) : Tables.rdWa admitted.widths (boolTable witness) admitted.pub u j =
        if u = 0 then 1 else 0 := by
      simp only [rdWa, dest, Fin.ext_iff, Fin.val_zero]
    rw [selects, ite_eq_left rfl, one_mul]
    cases store : row.variant.any isStore with
    | true =>
      have gate : Tables.store admitted.widths (boolTable witness) admitted.pub j = 1 := by
        rw [Tables.store, fetch, stored.store]
        change Tables.ofBool (row.variant.any isStore) = (1 : ZMod 2)
        rw [store]
        rfl
      rw [gate, CharTwo.add_self_eq_zero, zero_mul, add_zero, before]
    | false =>
      have cycle := (laneRowsHold_iff_cycleRelation (R := F128) witness admitted.widths
        admitted.pub admitted.lowestAddress.toBitVec).mp rows j
      have decoded := (Rv64i.laneWords_relation _ _ _ _
        (laneParts_pos_lt witness admitted.widths j)).mp cycle
      obtain ⟨_, v, _, hv, _⟩ := stored.variant
      unfold Rv64i.DecodedRelation Rv64i.Configured.DecodedRelation at decoded
      rw [hv] at decoded
      have write := decoded.2.1.trans (rdExpected_zero source dest store
        (laneRow_variant_mem witness admitted.widths admitted.pub j) _)
      have pre : Tables.rdPre admitted.widths (boolTable witness) admitted.pub i j =
          Tables.regVal admitted.widths (boolTable witness) admitted.pub 0 i j := by
        simp [Tables.rdPre, selects]
      rw [← pre]
      exact bit_zero_of_wordOf_zero write i
  · simp [rdWa, Ne.symm dest, before]

/-- One-hot chunks and `LaneRowsHold` keep register zero at zero. -/
theorem registerZero_stays_zero : RegisterZeroStaysZero := by
  intro admitted witness hot rows i j
  have history (n : ℕ) (hn : n < 2 ^ admitted.logT) :
      regAt admitted.widths (boolTable witness) admitted.pub 0 i n = 0 := by
    induction n with
    | zero => exact regAt_zero _ _ _ _ _
    | succ n ih =>
      have lt := Nat.lt_of_succ_lt hn
      apply regZero_step hot rows i ⟨n, lt⟩
      rw [regVal_eq_regAt]
      exact ih lt
  have embed : fieldTable witness = Tables.mapTable Tables.bitHom (boolTable witness) :=
    Tables.embed_eq_mapTable witness
  rw [embed, Tables.regVal_map, regVal_eq_regAt,
    history j.val j.isLt, map_zero]

/-- One selected RAM word per cycle gives the RAM access entry. -/
theorem ramAccess_of_wordSelected : RamAccessOfWordSelected := by
  intro admitted witness selected j
  obtain ⟨k, hk⟩ := selected j
  refine ⟨k, hk, fun i => ⟨?_, ?_⟩⟩
  · simp [Tables.ramRead, hk]
  · intro h k'
    rw [ramVal_eq_ramAt, ramVal_eq_ramAt, ramAt_succ (h := j.isLt), hk]
    split <;> simp

/-- ArkLib's multilinear extension agrees with the low-bit-first table extension. -/
private theorem evalMLE_eq_extension {F : Type} [Field F] [CharP F 2]
    (table : BooleanTable F) (point : Fin table.arity → F) :
    MvPolynomial.eval point (MvPolynomial.MLE table.eval) =
      Exec.BooleanTable.extension table point := by
  rw [MvPolynomial.MLE_eval, Exec.BooleanTable.extension, EvalContext.mleAt,
    ← finFunctionFinEquiv.sum_comp]
  refine Finset.sum_congr rfl fun vertex _ => ?_
  have coords : (Protocol.bits (finFunctionFinEquiv vertex) : Fin table.arity → F) =
      fun i => ((vertex i : ℕ) : F) := funext (Exec.bits_finFunctionFinEquiv vertex)
  rw [Equiv.symm_apply_apply, coords, eq_eq_eqTilde]
  exact congrArg (· * table.eval vertex) (MvPolynomial.eqPolynomial_symm _ _)

/-- A Boolean column point selects that column's extension in the remaining cycle coordinates. -/
private theorem idealRow_correct (witness : BitTable admitted) (r₆ : Fin admitted.logT → F128) :
    ColumnClaimsCorrect (fieldTable witness) r₆ (idealRow witness r₆) := by
  intro (column : Fin (2 ^ 8))
  have opening := bits_answer admitted witness (Protocol.bits (n := 8) column) r₆
  erw [evalMLE_eq_extension, Exec.BooleanTable.extension_ofTwo] at opening
  refine opening.trans ?_
  rw [EvalContext.mleAt]
  simp only [eq_bits, ite_mul, one_mul, zero_mul, Finset.sum_ite_eq, Finset.mem_univ, ite_true]
  simp only [EvalContext.mleAt, Tables.column,
    dite_eq_left (show column.val < 256 from column.isLt)]
  rfl

/-- One-hot chunks, `LaneRowsHold` and the ideal opening give the router cycle entries. -/
theorem routerCyclesEntries_of_constraints : RouterCyclesEntriesOfConstraints := by
  intro admitted witness r₆ hot rows
  have chunks := witness_oneHot hot
  have reads := registerReads_of_oneHot admitted witness hot rows
  have zero := registerZero_stays_zero admitted witness hot rows
  have ram : RamWordSelected admitted.widths (fieldTable witness) := by
    intro j
    obtain ⟨_, selected⟩ := ramWordSelected_ramIndex (R := F128) admitted.widths witness j
      (fun c hc => chunks j c (by simp [Layout.constraintChunks, hc]))
    exact ⟨_, selected⟩
  refine
    { position := positionSelected_of_oneHot witness ?_
      bytecodeRow := ?_
      registerReads := reads
      registerWrite := ?_
      ramAccess := ramAccess_of_wordSelected admitted witness ram
      pcSuccessor := pcSuccessor_holds _ _ _
      columnClaims := idealRow_correct witness r₆ }
  · intro j d
    exact chunks j (Layout.posChunkStart d, 3)
      (by fin_cases d <;> simp [Layout.constraintChunks])
  · intro j
    obtain ⟨k, _, fetch, -⟩ := selectedSource F128 hot rows j
    exact ⟨k, fetch⟩
  · intro j
    refine ⟨fun i => zero i j, fun h i => ?_⟩
    obtain ⟨_, _, rd, -, -, selects, values⟩ := reads j
    rw [(values i).2.2]
    simp only [selects, ite_mul, one_mul, zero_mul, Finset.sum_ite_eq', Finset.mem_univ, ite_true]
    rw [Tables.regVal_succ _ _ _ rd i j h, selects, ite_eq_left rfl, one_mul]

end BinaryJoltQed.Piop.Router.Cycles
