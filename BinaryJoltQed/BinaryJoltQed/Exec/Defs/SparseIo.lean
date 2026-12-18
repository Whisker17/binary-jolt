import BinaryJoltQed.Exec.Defs.Kernels
import BinaryJoltQed.Exec.Defs.Input

/-!
# The public RAM values from sparse inputs

The runtime values `IoMask`, `ValIo` and `RamInitialInput` at the address point $a_{\rm ram}$ and the
bit point $p$, from the public I/O and the input words in Rust's sparse form (`IoMemory`,
`Inputs.inputWords` in `Exec/Defs/Input.lean`; Rust's
`crates/jolt-program/src/preprocess/public_io.rs::PublicIoMemory`,
`crates/jolt-program/src/preprocess/public_io.rs::PublicMemorySegment` and
`crates/binary-jolt-verifier/src/statement.rs::CheckedInputs::input_words`), with no table over
the $2^a$ RAM words.
`Exec/SparseIo.lean` proves each equal to the spec's extension of the dense table.

- `maskBelow u e`: the extension of $[k<e]$ at `u`, which is $\mathrm{lt}(u,e)$ for $e<2^{|u|}$
  and one from $2^{|u|}$ on.
- `ioMaskEval u io`: the extension of $[\mathrm{maskStart}\le k<\mathrm{maskEnd}]$, the sum of
  `maskBelow` at the two ends (`io_mask`,
  `crates/binary-jolt-verifier/src/public/io.rs::io_mask`).
- `protectionMask u ws`: the same two-ended sum over each protected word interval of `ws`
  (`crates/binary-jolt-arith/src/word_mask.rs::WordMask`).
- `wordSum n w tab acc l`: `acc` plus $\sum w(k)\,\mathrm{lift}(v)$ over the (word, index)
  entries $(v,k)$ of `l` with $k<2^n$, the lift read through the byte tables `tab`.
- `valIoEval n w tab io`: `wordSum` over the words of every segment at their indices (`val_io`,
  `public/io.rs::val_io`).
- `inputWordsEval n w tab l`: the same sum over (index, word) pairs
  (`InputEvaluation::evaluate`, `public/ram_init.rs::InputEvaluation::evaluate`).

The weight `w` is a parameter; `derivedValue` passes $k\mapsto\mathrm{eq}(a_{\rm ram},k)$ as
`eqIndex`. Cost, for $a=|a_{\rm ram}|$, $S$ segments and $W$ words: `ioMaskEval` takes two
$O(a)$ passes. With `eqIndex` as the weight, `valIoEval` and `inputWordsEval` scan every word
and take $O(a)$ field operations and one `liftFast` per word below $2^a$; `valIoEval` also
computes $2^a$ once per segment. That is $O((a+1)W+S)$ and $O((a+1)W)$ in all, where the $+1$
counts the scan at $a=0$; the factor $a$ comes from evaluating $\mathrm{eq}$ afresh at each index,
and it matters only when $W$ approaches $2^a$, where the dense fold over all $2^a$ words would cost
$O(2^a)$. These bounds count each computation of $2^a$ and each comparison of an index with it as
one machine-word operation, which holds while $2^a$ and the indices fit in a machine word, as on an
admitted layout ($a \le 32$); on larger `Nat` values each costs $O(a)$ bit operations.

This module imports only the kernels and the runtime inputs.
-/

namespace BinaryJoltQed.Exec

variable {α : Type} [Add α] [Mul α] [Zero α] [One α] [Inhabited α]

/-- The extension of the indicator $[k<e]$ of $2^{|u|}$ indices at `u`: $\mathrm{lt}(u,e)$ at the
low-first bits of `e` when $e<2^{|u|}$, and one otherwise, when every index is below `e`. Rust's
`io_mask` (`crates/binary-jolt-verifier/src/public/io.rs::io_mask`) rejects an end past
$2^{|u|}$ through `validate_io` (`public/io.rs::validate_io`) before it calls `below`
(`public/io.rs::below`). `below` does not enforce the domain bound itself; on an end inside the
domain it returns one at $e=2^{|u|}$, zero at $e=0$, and $\mathrm{lt}$ after skipping the trailing
zero bits of `e` otherwise. On every end that `validate_io` accepts, `maskBelow` and `below`
agree; that skipping the trailing zero bits gives $\mathrm{lt}$ at the full bits of `e` is checked
on the two records of `fixtures/derived_values.json` (`Tests/Exec/SparseIoValues.lean`) and not
proved. Cost: $O(|u|)$, one pass to build the bits of `e` and one `ltFast` pass of $O(|u|)$ field
operations. -/
def maskBelow (u : Array α) (e : Nat) : α :=
  if e < 2 ^ u.size then
    ltFast u.toList (List.ofFn (n := u.size) fun i => if e.testBit i.val then 1 else 0)
  else 1

/-- `IoMask` at `u`: the extension of $[\mathrm{maskStart}\le k<\mathrm{maskEnd}]$, which for
$\mathrm{maskStart}\le\mathrm{maskEnd}$ is the sum of the two `maskBelow` values in
characteristic two (`io_mask`, `crates/binary-jolt-verifier/src/public/io.rs::io_mask`). Rust's
`validate_io` (`public/io.rs::validate_io`) rejects a start after the end; here the order is the
caller's premise (`PublicData.Sized`). Cost: two `maskBelow` passes, $O(|u|)$. -/
def ioMaskEval (u : Array α) (io : IoMemory) : α :=
  maskBelow u io.maskEnd + maskBelow u io.maskStart

/-- The protected-word mask $C$ at `u`: over the word intervals $[s,e)$ of `ws`, the sum of the
two `maskBelow` values, as `WordMask::at_suffix` sums its two bounds per interval
(`crates/binary-jolt-arith/src/word_mask.rs::WordMask::at_suffix`, called by
`crates/binary-jolt-verifier/src/stages/memory/read/verify.rs::RamProtection::output`). On
disjoint intervals with $s\le e$ this is the extension of their union. Cost: two `maskBelow`
passes per interval, $O(|u|)$ each. -/
def protectionMask (u : Array α) (ws : List (Nat × Nat)) : α :=
  (ws.map fun w => maskBelow u w.2 + maskBelow u w.1).sum

/-- `acc` plus the weighted lifts $w(k)\,\mathrm{lift}(v)$ of the (word, index) entries $(v,k)$ of
`l` with $k<2^n$; entries at or past $2^n$ are skipped. Cost: computing $2^n$ once, then one
comparison per entry of `l`, every entry scanned even at $n=0$; an entry below $2^n$ adds one call
of `w`, one `liftFast` (eight lookups and seven additions), one multiplication and one addition.
With `eqIndex` as `w`, the call of `w` is one $O(n)$ pass. -/
def wordSum (n : Nat) (w : Nat → α) (tab : Array α) (acc : α) (l : List (UInt64 × Nat)) :
    α :=
  let N := 2 ^ n
  l.foldl (fun a e => if e.2 < N then a + w e.2 * liftFast tab e.1 else a) acc

/-- `ValIo`: `wordSum` over the words of every segment at their RAM word indices (`val_io`,
`crates/binary-jolt-verifier/src/public/io.rs::val_io`). Rust rejects a segment that runs past
$2^n$ through `validate_io` (`public/io.rs::validate_io`); here its words past $2^n$ are skipped.
Cost: one `wordSum` per segment, each computing $2^n$ afresh, the $O(W)$ lists of (word, index)
pairs, and `wordSum`'s cost per word. -/
def valIoEval (n : Nat) (w : Nat → α) (tab : Array α) (io : IoMemory) : α :=
  io.segments.foldl (fun acc s => wordSum n w tab acc (s.words.toList.zipIdx s.start)) 0

/-- `RamInitialInput`: the weighted lifts of the (index, word) pairs with index below $2^n$
(`InputEvaluation::evaluate`,
`crates/binary-jolt-verifier/src/public/ram_init.rs::InputEvaluation::evaluate`, which rejects an
index at or past $2^n$; Lean skips it). Cost: computing $2^n$ once, then per pair what `wordSum`
costs per entry. -/
def inputWordsEval (n : Nat) (w : Nat → α) (tab : Array α) (l : Array (UInt64 × UInt64)) :
    α :=
  let N := 2 ^ n
  l.foldl (fun a e => if e.1.toNat < N then a + w e.1.toNat * liftFast tab e.2 else a) 0

end BinaryJoltQed.Exec
