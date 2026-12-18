module

public import BinaryJoltQed.Protocol.Tables.Committed

/-!
# Protocol tables: register and RAM states

The public initial RAM and I/O tables, the register and RAM states as XOR sums of earlier
increments, the final RAM, the base words read from them, and `NextPC`.

The conventions are those of `Protocol/Tables.lean`.
-/

@[expose] public section

open scoped BigOperators

namespace BinaryJoltQed.Protocol.Tables

open Layout (ChunkWidths ChunkIndex)

variable {R : Type*} [CommRing R] [CharP R 2] {T : ℕ}

/-! ## Register and RAM states -/

section States

variable (widths : ChunkWidths) (bits : Fin T → Fin 256 → R) (pub : PublicRows (logKRam widths) (logKBytecode widths))

/-- $M_0[k,i]$, bit `i` of the public initial RAM word `k`. -/
def initialRam (k : Fin (2 ^ logKRam widths)) (i : Fin 64) : R := wordBit (pub.initialRam k) i

/-- $\mathrm{IoMask}[k]=[k\in I]$. -/
def ioMask (k : Fin (2 ^ logKRam widths)) : R := ofBool (pub.ioMask k)

/-- $\mathrm{ValIo}[k,i]$, bit `i` of the prescribed I/O word `k`. -/
def valIo (k : Fin (2 ^ logKRam widths)) (i : Fin 64) : R := wordBit (pub.valIo k) i

/-- $\mathrm{RegVal}[k,i,j]=\sum_{\ell<T}[\ell<j]\mathrm{RdWa}[k,\ell](1+\mathrm{Store}[\ell])
\mathrm{Inc}[i,\ell]$, the register state before cycle `j` (the genesis term is zero). -/
def regVal (k : Fin 32) (i : Fin 64) (j : Fin T) : R :=
  ∑ l : Fin T, (if l < j then 1 else 0) * rdWa widths bits pub k l * (1 + store widths bits pub l) *
    incTable bits i l

/-- $\mathrm{RamVal}[k,i,j]=M_0[k,i]+\sum_{\ell<T}[\ell<j]\mathrm{RamRa}[k,\ell]
\mathrm{Store}[\ell]\mathrm{Inc}[i,\ell]$, the RAM state before cycle `j`. -/
def ramVal (k : Fin (2 ^ logKRam widths)) (i : Fin 64) (j : Fin T) : R :=
  initialRam widths pub k i +
    ∑ l : Fin T, (if l < j then 1 else 0) * ramRa widths bits k l * store widths bits pub l *
      incTable bits i l

/-- $\mathrm{RamFinal}[k,i]=M_0[k,i]+\sum_{\ell<T}\mathrm{RamRa}[k,\ell]\mathrm{Store}[\ell]
\mathrm{Inc}[i,\ell]$, the final RAM state (Rust `RamFinal`). -/
def ramFinal (k : Fin (2 ^ logKRam widths)) (i : Fin 64) : R :=
  initialRam widths pub k i +
    ∑ l : Fin T, ramRa widths bits k l * store widths bits pub l * incTable bits i l

/-- $C[k]=\sum_{[s,e)}\bigl([k<e]+[k<s]\bigr)$ over the protected word intervals `ws`, the sum
that `WordMask` evaluates per interval (`crates/binary-jolt-arith/src/word_mask.rs::WordMask`,
called by `stages/memory/read/verify.rs::RamProtection::output`). In characteristic two each
summand with $s\le e$ is the indicator of $[s,e)$, so on the disjoint intervals of
`common/src/protected_words.rs::ProtectedWords::ranges` $C$ is the protected-word mask.
The map and sum take $O(|ws|)$ operations, with two comparisons per interval. -/
def protectedMask {n : ℕ} (ws : List (ℕ × ℕ)) (k : Fin (2 ^ n)) : R :=
  (ws.map fun w => (if k.val < w.2 then 1 else 0) + (if k.val < w.1 then 1 else 0)).sum

/-- $\mathrm{RamVal}[k,i,j]+\gamma\,C[k]\,\mathrm{Store}[j]\,\mathrm{Inc}[i,j]$, the table Rust
opens as `RamVal`: on a store cycle every protected word gains $\gamma$ times the increment
(`crates/binary-jolt-kernels/src/ram/protection.rs::Protection::new`, with the ranges and
$\gamma$ of `stages/memory/read/verify.rs::RamProtection::draw`). The machine history stays
`ramVal`. For one cell the cost is one `ramVal` evaluation (one initial-word lookup and $T$
summands with `ramRa`, `store` and `incTable`), one `protectedMask` evaluation, one extra
`store` and `incTable` evaluation, and a constant number of field operations. -/
def protectedRamVal (ws : List (ℕ × ℕ)) (γ : R) (k : Fin (2 ^ logKRam widths)) (i : Fin 64)
    (j : Fin T) : R :=
  ramVal widths bits pub k i j +
    γ * protectedMask ws k * store widths bits pub j * incTable bits i j

/-- $\mathrm{Rs1}[i,j]=\sum_{k<32}\mathrm{Rs1Ra}[k,j]\mathrm{RegVal}[k,i,j]$. -/
def rs1 (i : Fin 64) (j : Fin T) : R :=
  ∑ k : Fin 32, rs1Ra widths bits pub k j * regVal widths bits pub k i j

/-- $\mathrm{Rs2}[i,j]=\sum_{k<32}\mathrm{Rs2Ra}[k,j]\mathrm{RegVal}[k,i,j]$. -/
def rs2 (i : Fin 64) (j : Fin T) : R :=
  ∑ k : Fin 32, rs2Ra widths bits pub k j * regVal widths bits pub k i j

/-- $\mathrm{RdPre}[i,j]=\sum_{k<32}\mathrm{RdWa}[k,j]\mathrm{RegVal}[k,i,j]$. -/
def rdPre (i : Fin 64) (j : Fin T) : R :=
  ∑ k : Fin 32, rdWa widths bits pub k j * regVal widths bits pub k i j

/-- $\mathrm{RamRead}[i,j]=\sum_{k<K}\mathrm{RamRa}[k,j]\mathrm{RamVal}[k,i,j]$. -/
def ramRead (i : Fin 64) (j : Fin T) : R :=
  ∑ k, ramRa widths bits k j * ramVal widths bits pub k i j

/-- $\mathrm{NextPC}[i,j]=\mathrm{PC}[i,j+1]$ for $j<T-1$ and $\mathrm{NextPC}[i,T-1]=
\mathrm{final}_i$. -/
def nextPC (i : Fin 64) (j : Fin T) : R :=
  if h : j.val + 1 < T then pc widths bits pub i ⟨j.val + 1, h⟩ else wordBit pub.final i

end States

end BinaryJoltQed.Protocol.Tables
