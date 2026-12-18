import BinaryJoltQed.Verifier.Types

/-!
# The memory layout checks of admission

Ports of the `common` and `jolt-program` functions that admission calls on the statement's
memory layout, with Rust's errors in Rust's order: `MemoryLayout.canonical`
(`MemoryLayout::try_new`), `validateIoSegments`, `maxRamK` (`max_ram_k`), `remapped`
(`remapped_word_address`) and `PublicIo.of` (`PublicIoMemory::new`). Addresses and sizes are
natural numbers here; every `checked_add` and `checked_sub` of Rust is a comparison against
$2^{64}$ or zero. The ports agree with Rust on a 64-bit host, where `usize` has 64 bits;
`MemoryLayout.maxRamK` says where a 32-bit host differs.

- `MemoryLayout.canonical`: `MemoryLayout::try_new` (`common/src/jolt_device.rs::try_new`) on the
  layout's own sizes, which admission compares with the layout
  (`check_public_memory_bounds`,
  `crates/binary-jolt-verifier/src/statement.rs::check_public_memory_bounds`).
- `MemoryLayout.validateIoSegments` and `MemoryLayout.maxRamK`: `validate_io_segments` and
  `max_ram_k` (`jolt_device.rs::max_ram_k`, `jolt_device.rs::validate_io_segments`).
  `compute_max_ram_k` (`crates/jolt-program/src/preprocess/ram.rs::compute_max_ram_k`) only renames
  three of their errors, and `AdmissionError.ramBound` keeps the layout error.
- `MemoryLayout.remapped`: `remapped_word_address` (`jolt_device.rs::remap_word_address`,
  `jolt_device.rs::remapped_word_address`).
- `PublicIo.of`: `PublicIoMemory::new` (`crates/jolt-program/src/preprocess/public_io.rs::new`,
  `crates/jolt-program/src/preprocess/public_io.rs::io_num_vars`), keeping the word indices of the
  I/O mask and of the two segments.
- `adviceRegionsCheck` and `protectedWordsOf`: the advice check of `RamProtection::draw` and
  `ProtectedWords::new` (`common/src/protected_words.rs::ProtectedWords::new`), which admission
  runs to fix the protected words of `memory.read`.
- `PublicIo.of_facts`: the layout of a record that `PublicIo.of` accepts. The mask start is at
  most its end, and each nonempty segment's words lie inside the mask, the input's before the
  output's start.
-/

namespace BinaryJoltQed.Verifier

open Transcript


/-- `STACK_CANARY_SIZE` (`common/src/constants.rs::STACK_CANARY_SIZE`). -/
def stackCanarySize : Nat := 128

/-- The least power of two at or above `n`, and 1 for `n = 0` (`checked_next_power_of_two`,
whose overflow case no caller here reaches). -/
def nextPow2 (n : Nat) : Nat := if n ≤ 1 then 1 else 2 ^ (Nat.log2 (n - 1) + 1)

/-- `n` is a power of two (`is_power_of_two`). -/
def IsPow2 (n : Nat) : Prop := n ≠ 0 ∧ 2 ^ Nat.log2 n = n

instance (n : Nat) : Decidable (IsPow2 n) := by unfold IsPow2; infer_instance

/-- `align_up` of `try_new`: round up to a multiple of 8, or `SizeOverflow`. -/
def alignUp (v : Nat) : Except MemoryLayoutError Nat :=
  if v % 8 = 0 then .ok v
  else if v + (8 - v % 8) < 2 ^ 64 then .ok (v + (8 - v % 8)) else .error .sizeOverflow

/-- A `checked_add` chain: the sum if it fits in `u64`, else `SizeOverflow`. Every summand is a
natural number, so the chain fails exactly when the total does. -/
def checkedSum (xs : List Nat) : Except MemoryLayoutError Nat :=
  if xs.sum < 2 ^ 64 then .ok xs.sum else .error .sizeOverflow

/-- `validate_advice_sizes` (`common/src/jolt_device.rs::validate_advice_sizes`). -/
def validateAdviceSizes (trusted untrusted : Nat) : Except MemoryLayoutError Unit := do
  if trusted ≠ 0 ∧ ¬IsPow2 trusted then throw .invalidTrustedAdviceSize
  if untrusted ≠ 0 ∧ ¬IsPow2 untrusted then throw .invalidUntrustedAdviceSize

namespace Transcript.MemoryLayout

variable (m : MemoryLayout)

/-- `get_lowest_address`: the lower advice start. -/
def lowestAddress : Nat := min m.trustedAdviceStart.toNat m.untrustedAdviceStart.toNat

/-- `remap_word_address` followed by `remapped_word_address`: the RAM word index of a nonzero
address at or above the lowest address. -/
def remapped (address : Nat) : Except MemoryLayoutError Nat :=
  if address = 0 then .error .zeroAddress
  else if m.lowestAddress ≤ address then .ok ((address - m.lowestAddress) / 8)
  else .error .addressBelowLowest

/-- The contiguity loop of `validate_io_segments`: each segment `(start, end, size)` starts where
the previous one ends, is doubleword aligned and spans exactly `size` bytes. Returns the last
end. -/
def chainSegments : Nat → List (Nat × Nat × Nat) → Except MemoryLayoutError Nat
  | previous, [] => .ok previous
  | previous, (start, stop, size) :: rest =>
    if start ≠ previous ∨ start % 8 ≠ 0 ∨ size % 8 ≠ 0 ∨ ¬(start ≤ stop ∧ stop - start = size) then
      .error .ioSegmentMisplaced
    else chainSegments stop rest

/-- The two advice segments `(start, end, size)` sorted by `(start, end)`, as
`sort_unstable_by_key` orders them. -/
def adviceSegments : List (Nat × Nat × Nat) :=
  let t := (m.trustedAdviceStart.toNat, m.trustedAdviceEnd.toNat, m.maxTrustedAdviceSize.toNat)
  let u := (m.untrustedAdviceStart.toNat, m.untrustedAdviceEnd.toNat,
    m.maxUntrustedAdviceSize.toNat)
  if u.1 < t.1 ∨ (u.1 = t.1 ∧ u.2.1 < t.2.1) then [u, t] else [t, u]

/-- `validate_io_segments` (`common/src/jolt_device.rs::validate_io_segments`). -/
def validateIoSegments : Except MemoryLayoutError Unit := do
  validateAdviceSizes m.maxTrustedAdviceSize.toNat m.maxUntrustedAdviceSize.toNat
  let last ← chainSegments m.lowestAddress (m.adviceSegments ++
    [(m.inputStart.toNat, m.inputEnd.toNat, m.maxInputSize.toNat),
      (m.outputStart.toNat, m.outputEnd.toNat, m.maxOutputSize.toNat)])
  if m.ioEnd.toNat ≠ last ∨ ramStart < m.ioEnd.toNat then throw .ioSegmentMisplaced
  for (start, _, size) in m.adviceSegments do
    if size ≠ 0 ∧ (start - m.lowestAddress) % size ≠ 0 then throw .ioSegmentMisplaced

/-- `max_ram_k` (`common/src/jolt_device.rs::max_ram_k`): the number of RAM words up to the heap
end, rounded up to a power of two, after `validate_heap_end` and `validate_io_segments`. This
assumes a 64-bit `usize`. There the `RamDomainTooLarge` overflows of `usize::try_from` and
`checked_next_power_of_two` (`jolt_device.rs::max_ram_k`) need more than $2^{61}$ words, which a
`u64` heap end does not reach. On a 32-bit host Rust returns `RamDomainTooLarge` once the word
count exceeds $2^{31}$, where Lean returns a size. -/
def maxRamK : Except MemoryLayoutError Nat := do
  if 2 ^ 64 - 8 < m.heapEnd.toNat then throw .heapEndTooHigh
  if m.heapEnd.toNat % 8 ≠ 0 then throw .heapEndUnaligned
  m.validateIoSegments
  if m.heapEnd.toNat < m.lowestAddress then throw .heapBelowLowest
  let k := nextPow2 ((m.heapEnd.toNat - m.lowestAddress) / 8)
  if 2 ^ 64 < m.lowestAddress + 8 * k then throw .ramAddressSpaceOverflow
  pure k

/-- `MemoryLayout::try_new` (`common/src/jolt_device.rs::try_new`) on the sizes of `m`: the
canonical layout of its program, stack, heap, advice, input and output sizes. -/
def canonical : Except MemoryLayoutError MemoryLayout := do
  let trusted ← alignUp m.maxTrustedAdviceSize.toNat
  let untrusted ← alignUp m.maxUntrustedAdviceSize.toNat
  let input ← alignUp m.maxInputSize.toNat
  let output ← alignUp m.maxOutputSize.toNat
  let stack ← alignUp m.stackSize.toNat
  let heap ← alignUp m.heapSize.toNat
  validateAdviceSizes trusted untrusted
  let ioRegion ← checkedSum [input, trusted, untrusted, output, 8]
  let ioBytes ← checkedSum [8 * nextPow2 (ioRegion / 8)]
  if ramStart ≤ ioBytes then throw .ioRegionTooLarge
  let ioStart := ramStart - ioBytes
  let (trustedStart, trustedEnd, untrustedStart, untrustedEnd) ←
    if untrusted ≤ trusted then do
      let te ← checkedSum [ioStart, trusted]
      let ue ← checkedSum [te, untrusted]
      pure (ioStart, te, te, ue)
    else do
      let ue ← checkedSum [ioStart, untrusted]
      let te ← checkedSum [ue, trusted]
      pure (ue, te, ioStart, ue)
  let inputStart := max untrustedEnd trustedEnd
  let inputEnd ← checkedSum [inputStart, input]
  let outputEnd ← checkedSum [inputEnd, output]
  let stackEnd ← checkedSum [ramStart, m.programSize.toNat]
  let stackStart ← checkedSum [stackEnd, stackCanarySize, stack]
  let heapEnd ← checkedSum [stackStart, heap] >>= alignUp
  let layout : MemoryLayout :=
    { programSize := m.programSize, maxTrustedAdviceSize := trusted.toUInt64,
      trustedAdviceStart := trustedStart.toUInt64, trustedAdviceEnd := trustedEnd.toUInt64,
      maxUntrustedAdviceSize := untrusted.toUInt64,
      untrustedAdviceStart := untrustedStart.toUInt64,
      untrustedAdviceEnd := untrustedEnd.toUInt64, maxInputSize := input.toUInt64,
      maxOutputSize := output.toUInt64, inputStart := inputStart.toUInt64,
      inputEnd := inputEnd.toUInt64, outputStart := inputEnd.toUInt64,
      outputEnd := outputEnd.toUInt64, stackSize := stack.toUInt64,
      stackEnd := stackEnd.toUInt64, heapSize := heap.toUInt64, heapEnd := heapEnd.toUInt64,
      ioEnd := outputEnd.toUInt64 }
  let _ ← layout.maxRamK
  pure layout

end Transcript.MemoryLayout

/-- `PublicIoMemory` as admission keeps it: the I/O mask $[\mathrm{maskStart},
\mathrm{maskEnd})$ and the first word index of each segment, in RAM words. -/
structure PublicIo where
  /-- `io_mask_start`, the input start's word. -/
  maskStart : Nat
  /-- `io_mask_end`, the output end's word. -/
  maskEnd : Nat
  /-- The input segment's first word (`start_index`); unused when there are no inputs. -/
  inputIndex : Nat
  /-- The output segment's first word; unused when there are no outputs. -/
  outputIndex : Nat
  deriving DecidableEq, Repr

/-- `PublicIoMemory::new` (`crates/jolt-program/src/preprocess/public_io.rs::new`,
`crates/jolt-program/src/preprocess/public_io.rs::io_num_vars`): checks the segments, remaps the
mask ends, then per segment rejects a body longer than its maximum and remaps a nonempty segment's
start.
-/
def PublicIo.of (m : MemoryLayout) (inputs outputs : ByteArray) :
    Except MemoryLayoutError PublicIo := do
  m.validateIoSegments
  let maskStart ← m.remapped m.inputStart.toNat
  let maskEnd ← m.remapped m.outputEnd.toNat
  if m.maxInputSize.toNat < inputs.size then throw .ioTooLong
  let inputIndex ← if inputs.size = 0 then pure 0 else m.remapped m.inputStart.toNat
  if m.maxOutputSize.toNat < outputs.size then throw .ioTooLong
  let outputIndex ← if outputs.size = 0 then pure 0 else m.remapped m.outputStart.toNat
  pure ⟨maskStart, maskEnd, inputIndex, outputIndex⟩

/-- The advice check of `RamProtection::draw`
(`crates/binary-jolt-verifier/src/stages/memory/read/verify.rs::RamProtection::draw`): each advice
region with a nonzero capacity remaps, its capacity is a power of two of at least 8 bytes, its
start word is a multiple of its capacity in words
(`crates/binary-jolt-verifier/src/advice/mod.rs::aligned_capacity_words`), and it ends by the
`domainWords` words. `none` passes; `some none` is `AdviceError::Region`; `some (some e)` is a
layout error. Cost: two regions, each at most one `remapped` and a constant number of comparisons
and divisions on numbers below $2^{64}$, $O(1)$. -/
def adviceRegionsCheck (m : MemoryLayout) (domainWords : Nat) :
    Option (Option MemoryLayoutError) :=
  [(m.trustedAdviceStart.toNat, m.maxTrustedAdviceSize.toNat),
    (m.untrustedAdviceStart.toNat, m.maxUntrustedAdviceSize.toNat)].findSome? fun (a, bytes) =>
    if bytes = 0 then none
    else match m.remapped a with
      | .error e => some (some e)
      | .ok start =>
        if bytes < 8 ∨ ¬IsPow2 bytes then some none
        else if start % (bytes / 8) ≠ 0 then some none
        else if domainWords < start + bytes / 8 then some none
        else none

/-- Merges sorted half-open intervals that overlap or touch, left to right, as Rust's
`dedup_by` in `ProtectedWords::new` does (`common/src/protected_words.rs::ProtectedWords::new`).
Cost: one fold over `l` with one comparison and one `max` per interval, and one reversal, $O(|l|)$;
`protectedWordsOf` calls it on at most five intervals. -/
def mergeRanges (l : List (Nat × Nat)) : List (Nat × Nat) :=
  (l.foldl (fun acc r => match acc with
    | c :: cs => if r.1 ≤ c.2 then (c.1, max c.2 r.2) :: cs else r :: acc
    | [] => [r]) []).reverse

/-- `ProtectedWords::new` (`common/src/protected_words.rs::ProtectedWords::new`): the RAM words of
the code ($4\cdot$`extent` bytes from `pcBase`), the stack canary (`STACK_CANARY_SIZE` bytes from
`stack_end`), the input and the two advice regions, as word intervals $[s,e)$ above the lowest
address, clipped to the `domainWords` words, sorted by start and merged. Cost: five regions, one
sort and one merge, $O(1)$. -/
def protectedWordsOf (m : MemoryLayout) (pcBase extent domainWords : Nat) :
    Except MemoryLayoutError (List (Nat × Nat)) := do
  let lowest := m.lowestAddress
  let domainEnd := lowest + 8 * domainWords
  if lowest % 8 ≠ 0 ∨ ¬IsPow2 domainWords ∨ 2 ^ 64 < domainEnd then throw .ramDomainTooLarge
  let codeEnd := pcBase + 4 * extent
  let canaryEnd := m.stackEnd.toNat + stackCanarySize
  if 2 ^ 64 < codeEnd ∨ 2 ^ 64 < canaryEnd then throw .sizeOverflow
  let regions := [(pcBase, codeEnd), (m.stackEnd.toNat, canaryEnd),
    (m.inputStart.toNat, m.inputEnd.toNat),
    (m.trustedAdviceStart.toNat, m.trustedAdviceEnd.toNat),
    (m.untrustedAdviceStart.toNat, m.untrustedAdviceEnd.toNat)]
  if regions.any (fun r => decide (r.2 < r.1)) then throw .sizeOverflow
  let clipped := regions.filterMap fun r =>
    let s := max r.1 lowest
    let e := min r.2 domainEnd
    if s < e then some ((s - lowest) / 8, (e - lowest + 7) / 8) else none
  pure (mergeRanges (clipped.mergeSort fun x y => decide (x.1 ≤ y.1)))

/-- Little-endian word `i` of `bytes`, zero-padded past the end (`bytes_to_words_le`,
`common/src/jolt_device.rs::bytes_to_words_le`). -/
def wordLE (bytes : ByteArray) (i : Nat) : UInt64 :=
  (List.range 8).foldl
    (fun acc j => acc ||| ((bytes[8 * i + j]?.getD 0).toUInt64 <<< (8 * j).toUInt64)) 0

/-- The number of words of `bytes`, the last one zero-padded. -/
def wordCount (bytes : ByteArray) : Nat := (bytes.size + 7) / 8

/-! ## The layout of an accepted record -/

namespace Transcript.MemoryLayout

/-- A contiguity chain that accepts a list accepts its tail from some start. -/
theorem chainSegments_append : ∀ {prev last : Nat} (l rest : List (Nat × Nat × Nat)),
    chainSegments prev (l ++ rest) = .ok last → ∃ p, chainSegments p rest = .ok last
  | prev, _, [], rest, h => ⟨prev, h⟩
  | prev, _, (s, e, z) :: l, rest, h => by
    rw [List.cons_append, chainSegments] at h
    split at h
    · cases h
    · exact chainSegments_append l rest h

/-- The facts the contiguity loop checks for its last two segments: each is doubleword sized
and spans its size, and the second starts where the first ends. -/
theorem chainSegments_two {p last iS iE iZ oS oE oZ : Nat}
    (h : chainSegments p [(iS, iE, iZ), (oS, oE, oZ)] = .ok last) :
    iZ % 8 = 0 ∧ iS ≤ iE ∧ iE - iS = iZ ∧ oS = iE ∧ oZ % 8 = 0 ∧ oS ≤ oE ∧ oE - oS = oZ := by
  simp only [chainSegments] at h
  split at h
  · cases h
  · split at h
    · cases h
    · omega

/-- An address that `remapped` accepts is at or above the lowest address, and its index is its
offset from there in words. -/
theorem remapped_ok {m : MemoryLayout} {a r : Nat} (h : m.remapped a = .ok r) :
    m.lowestAddress ≤ a ∧ r = (a - m.lowestAddress) / 8 := by
  unfold remapped at h
  split at h
  · cases h
  · split at h
    · cases h; exact ⟨by assumption, rfl⟩
    · cases h

/-- An accepted `validate_io_segments` ran its contiguity loop to the end. -/
theorem validateIoSegments_ok {m : MemoryLayout} (h : m.validateIoSegments = .ok ()) :
    ∃ last, chainSegments m.lowestAddress (m.adviceSegments ++
      [(m.inputStart.toNat, m.inputEnd.toNat, m.maxInputSize.toNat),
        (m.outputStart.toNat, m.outputEnd.toNat, m.maxOutputSize.toNat)]) = .ok last := by
  unfold validateIoSegments at h
  cases hv : validateAdviceSizes m.maxTrustedAdviceSize.toNat m.maxUntrustedAdviceSize.toNat with
  | error e => simp [hv, bind, Except.bind] at h
  | ok u =>
    cases hc : chainSegments m.lowestAddress (m.adviceSegments ++
      [(m.inputStart.toNat, m.inputEnd.toNat, m.maxInputSize.toNat),
        (m.outputStart.toNat, m.outputEnd.toNat, m.maxOutputSize.toNat)]) with
    | error e => simp [hv, hc, bind, Except.bind] at h
    | ok last => exact ⟨last, rfl⟩

end Transcript.MemoryLayout

/-- **The I/O layout of an accepted record.** For a record that `PublicIo.of` returns, with
$o$ the output start's word, $(\mathrm{outputStart} - \mathrm{lowestAddress})/8$: the mask start is
at most its end; nonempty inputs start at the mask start and their words end by $o$; nonempty
outputs start at $o$ and their words end by the mask end; and the mask start is at most $o$,
which is at most the mask end. They follow from the contiguity of the input and output regions,
their doubleword sizes, and the size checks of `PublicIo.of`. -/
theorem PublicIo.of_facts {m : MemoryLayout} {inputs outputs : ByteArray} {io : PublicIo}
    (h : PublicIo.of m inputs outputs = .ok io) :
    io.maskStart ≤ io.maskEnd ∧
      (inputs.size ≠ 0 → io.maskStart = io.inputIndex ∧
        io.inputIndex + wordCount inputs ≤ (m.outputStart.toNat - m.lowestAddress) / 8) ∧
      (outputs.size ≠ 0 → (m.outputStart.toNat - m.lowestAddress) / 8 = io.outputIndex ∧
        io.outputIndex + wordCount outputs ≤ io.maskEnd) ∧
      io.maskStart ≤ (m.outputStart.toNat - m.lowestAddress) / 8 ∧
      (m.outputStart.toNat - m.lowestAddress) / 8 ≤ io.maskEnd := by
  unfold PublicIo.of at h
  cases hv : m.validateIoSegments with
  | error e => simp [hv, bind, Except.bind] at h
  | ok u =>
  obtain ⟨last, hc⟩ := MemoryLayout.validateIoSegments_ok hv
  obtain ⟨_, hiS, hiE, hoS, _, hoE, hoZ⟩ :=
    MemoryLayout.chainSegments_two (MemoryLayout.chainSegments_append _ _ hc).choose_spec
  cases hs : m.remapped m.inputStart.toNat with
  | error e => simp [hv, hs, bind, Except.bind] at h
  | ok ms =>
  cases he : m.remapped m.outputEnd.toNat with
  | error e => simp [hv, hs, he, bind, Except.bind] at h
  | ok me =>
  obtain ⟨hls, rfl⟩ := MemoryLayout.remapped_ok hs
  obtain ⟨hle, rfl⟩ := MemoryLayout.remapped_ok he
  by_cases hI : m.maxInputSize.toNat < inputs.size
  · simp [hv, hs, he, hI, bind, Except.bind, throw, throwThe, MonadExceptOf.throw] at h
  by_cases hO : m.maxOutputSize.toNat < outputs.size
  · by_cases hi0 : inputs.size = 0 <;>
      simp [hv, hs, he, hI, hO, hi0, bind, Except.bind, pure, Except.pure, throw, throwThe,
        MonadExceptOf.throw] at h
  have bounds :
      (m.inputStart.toNat - m.lowestAddress) / 8 + wordCount inputs ≤
        (m.outputStart.toNat - m.lowestAddress) / 8 ∧
      (m.outputStart.toNat - m.lowestAddress) / 8 + wordCount outputs ≤
        (m.outputEnd.toNat - m.lowestAddress) / 8 := by
    unfold wordCount
    omega
  have left := (Nat.le_add_right _ _).trans bounds.1
  have right := (Nat.le_add_right _ _).trans bounds.2
  cases hr : m.remapped m.outputStart.toNat
  case' error e =>
    by_cases hi0 : inputs.size = 0 <;> by_cases ho0 : outputs.size = 0 <;>
      simp [hv, hs, he, hI, hO, hi0, ho0, hr, bind, Except.bind, pure, Except.pure] at h
  case' ok mo =>
    obtain ⟨_, rfl⟩ := MemoryLayout.remapped_ok hr
    by_cases hi0 : inputs.size = 0 <;> by_cases ho0 : outputs.size = 0 <;>
      simp [hv, hs, he, hI, hO, hi0, ho0, hr, bind, Except.bind, pure, Except.pure] at h
  all_goals
    subst h
    simp only [hi0, ho0, ne_eq, not_true_eq_false, not_false_eq_true, false_implies,
      true_implies, and_true, bounds.1, bounds.2, left, right, left.trans right]

end BinaryJoltQed.Verifier
