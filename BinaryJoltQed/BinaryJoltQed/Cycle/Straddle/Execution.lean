import BinaryJoltQed.Cycle.Statements.Zicclsm
import BinaryJoltQed.Cycle.Access.Sound
import Batteries.Data.BitVec.Lemmas

/-!
# Execution across a RAM word boundary

A straddle record describes an access that continues into the next 64-bit word.
We compare its bit equations with the machine's operations on a 128-bit pair.

## Main definitions

* `StraddleRecord.loadResult` reads and extends a subword of the pair.
* `StraddleRecord.applyIncrements` applies one XOR increment per word.

## Main results

* `exec_of_straddle_load` and `exec_of_straddle_store` identify the machine updates.
* `StraddleObligations.increments_and_results_eq_of_mem` lets RAM history use any
  record naming the checked cycle.
-/

namespace BinaryJoltQed.Rv64i

open BinaryJoltQed.Bytecode StraddleRecord

variable {memorySize : Nat}

/-- Two records naming the same checked cycle have equal increments in both words
and equal results. Membership lets us use agreement with the same row and pre-cycle
RAM. Only a store needs equality of the source words, since loads never change RAM. -/
theorem StraddleObligations.increments_and_results_eq_of_mem
    {config : Configuration} {state : State memorySize} {row : BytecodeRow}
    {base : BaseWords} {parts : SourceParts} {records : List StraddleRecord} {cycle : Nat}
    (checked : StraddleObligations config state row base parts records cycle)
    {first second : StraddleRecord} (hFirst : first ∈ recordsAt records cycle)
    (hSecond : second ∈ recordsAt records cycle) :
    first.increment = second.increment ∧ first.loadResult = second.loadResult := by
  have left := checked.agrees first hFirst
  have right := checked.agrees second hSecond
  have hKind := Option.some.inj (left.kind.symm.trans right.kind)
  have hBase := left.baseWord.trans right.baseWord.symm
  have hOffset := left.offset.trans right.offset.symm
  have hPair : first.oldPair = second.oldPair := by
    unfold oldPair
    rw [left.oldLow, left.oldHigh, right.oldLow, right.oldHigh]
    congr 2 <;> exact Fin.ext (by simp [hBase])
  constructor
  · funext lane
    cases hStore : second.kind.isStore with
    | false => simp [increment, hKind, hStore]
    | true =>
      have hSource := (left.source (hKind.symm ▸ hStore)).trans (right.source hStore).symm
      simp only [increment, hKind, hPair, hSource, hOffset]
  · simp only [loadResult, hKind, hPair, hOffset]

namespace Configured

/-- An ordinary load record returns the machine's extended subword. Its kind fixes the
width and extension rule. Agreement on the offset and the two old words identifies
the bits to read, and the record itself certifies the crossing. -/
theorem load_result_eq_of_kind (state : State memorySize) (first : Fin memorySize)
    (offset : Nat) (operation : LoadOp) (record : StraddleRecord)
    (hKind : record.kind = operation.accessKind) (hOffset : record.offset = offset)
    (hLow : record.oldLow = state.ram first) (hHigh : record.oldHigh = state.nextWord first) :
    record.loadResult = operation.extend (state.loadAt first offset operation.width) := by
  have hCross := record.straddling
  have hWidth : operation.accessKind.width = operation.width := by cases operation <;> rfl
  simp only [hKind, hWidth, hOffset, straddles, decide_eq_true_eq] at hCross
  have hPair : record.oldPair = state.pairAt first := by simp [oldPair, State.pairAt, hLow, hHigh]
  rw [State.loadAt, ite_eq_right (Nat.not_le.mpr hCross.2)]
  apply BitVec.eq_of_getLsbD_eq
  intro bit hBit
  cases operation <;> simp only [LoadOp.width] at hCross <;> try omega
  all_goals
    simp only [loadResult, hKind, hOffset, hPair, LoadOp.accessKind, AccessKind.discards,
      AccessKind.width, AccessKind.signExtends, LoadOp.extend, BitVec.getLsbD_ofFnLE,
      BitVec.getLsbD_signExtend, BitVec.msb_eq_getLsbD_last, BitVec.getLsbD_setWidth,
      BitVec.getLsbD_ushiftRight, hBit, ↓reduceIte, Bool.false_eq_true]
    simp
  all_goals split <;> simp_all

/-- A located straddling load advances by four and writes the record result, with
writes to the zero register ignored. The ordinary kind and authenticated words in
`ExecOfStraddleLoad` determine the value independently of the record's base index. -/
theorem exec_of_straddle_load : ExecOfStraddleLoad := by
  intro memorySize window state operation destination base immediate first offset hLocate
    record hKind hOffset hLow hHigh
  rw [load_result_eq_of_kind state first offset operation record hKind hOffset hLow hHigh]
  simp [exec, hLocate]

/-- Each bit of a stored pair is the old bit XOR the corresponding increment bit.
The store selector enables the increment and the lane and bit bounds place the bit
in the pair. Inside the store mask the two copies of the old bit cancel. -/
private theorem store_pair_bit (record : StraddleRecord) (hStore : record.kind.isStore = true)
    (lane : Fin 2) (bit : Nat) (hBit : bit < 64) :
    let position := 64 * lane.val + bit
    (storePair record.oldPair record.source record.kind.width record.offset).getLsbD position =
      (record.oldPair.getLsbD position ^^ (record.increment lane).getLsbD bit) := by
  intro position
  have hWidth : record.kind.width ≤ 8 := by cases record.kind <;> decide
  have hPosition : position < 128 := by omega
  simp only [storePair, increment, hStore, ↓reduceIte, BitVec.getLsbD_ofFnLE, hBit,
    BitVec.getLsbD_or, BitVec.getLsbD_and, BitVec.getLsbD_not, BitVec.getLsbD_shiftLeft,
    BitVec.getLsbD_ushiftRight, BitVec.getLsbD_allOnes, BitVec.getLsbD_setWidth,
    hPosition, decide_true, Bool.true_and]
  dsimp only [position] at *
  by_cases hBefore : 64 * lane.val + bit < 8 * record.offset
  · simp [hBefore, show ¬8 * record.offset ≤ 64 * lane.val + bit by omega]
  by_cases hInside : 64 * lane.val + bit < 8 * record.offset + 8 * record.kind.width
  · have hMask : 128 - 8 * record.kind.width + (64 * lane.val + bit - 8 * record.offset) < 128 := by omega
    have hSource : 64 * lane.val + bit - 8 * record.offset < 64 := by omega
    simp [hBefore, hMask, hSource, show 8 * record.offset ≤ 64 * lane.val + bit by omega,
      hInside]
    omega
  · have hMask : ¬128 - 8 * record.kind.width + (64 * lane.val + bit - 8 * record.offset) < 128 := by omega
    simp [hBefore, hMask, show ¬64 * lane.val + bit < 8 * record.offset + 8 * record.kind.width by omega]

/-- The low and high halves of the machine store are the two updated words. The
store hypothesis selects the record's masked XOR increments. -/
private theorem store_pair_halves (record : StraddleRecord) (hStore : record.kind.isStore = true) :
    let updated := storePair record.oldPair record.source record.kind.width record.offset
    updated.setWidth 64 = record.oldLow ^^^ record.increment 0 ∧
      updated.extractLsb' 64 64 = record.oldHigh ^^^ record.increment 1 := by
  have hPair (position : Nat) : record.oldPair.getLsbD position =
      if position < 64 then record.oldLow.getLsbD position
      else record.oldHigh.getLsbD (position - 64) :=
    BitVec.getLsbD_append (x := record.oldHigh) (y := record.oldLow)
  intro updated
  constructor <;> apply BitVec.eq_of_getLsbD_eq <;> intro bit hBit
  · simpa [updated, BitVec.getLsbD_setWidth, BitVec.getLsbD_xor, hPair, hBit] using
      store_pair_bit record hStore 0 bit hBit
  · simpa [updated, BitVec.getLsbD_extractLsb', BitVec.getLsbD_xor, hPair, hBit,
      show ¬64 + bit < 64 by omega] using
      store_pair_bit record hStore 1 bit hBit

/-- A located straddling store advances by four and applies both record increments.
In `ExecOfStraddleStore` the base and offset locate the two writes, and the old
words and source identify the inputs to the machine store. -/
theorem exec_of_straddle_store : ExecOfStraddleStore := by
  intro memorySize window state operation source base immediate first offset hLocate
    record hKind hOffset hBase hLow hHigh hSource
  have hWidth : record.kind.width = operation.width := by rw [hKind]; cases operation <;> rfl
  have hStore : record.kind.isStore = true := by rw [hKind]; cases operation <;> rfl
  have hCross := record.straddling
  simp only [hWidth, hOffset, straddles, decide_eq_true_eq] at hCross
  have hHalves := store_pair_halves record hStore
  simp only [hWidth, hOffset, oldPair, hHigh, hLow, hSource] at hHalves
  simp only [exec, hLocate, Option.bind_eq_bind, Option.bind_some, ite_eq_right (Nat.not_le.mpr hCross.2),
    Option.some.injEq, State.pairAt, hHalves.1, hHalves.2]
  congr 1
  funext index
  unfold applyIncrements
  simp only [hBase, ← Fin.ext_iff]
  by_cases hFirst : index = first
  · simp [hFirst]
  by_cases hNext : index.val = first.val + 1
  · have hWord : state.nextWord first = state.ram index := by
      rw [State.nextWord, dite_eq_left (by omega)]
      exact congrArg state.ram (Fin.ext hNext.symm)
    simp [hFirst, hNext, hWord]
  · simp [hFirst, hNext]

end Configured
end BinaryJoltQed.Rv64i
