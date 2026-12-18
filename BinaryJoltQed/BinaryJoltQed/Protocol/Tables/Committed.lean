module

public import BinaryJoltQed.Protocol.Tables.Public

/-!
# Protocol tables: committed functionals and fetched fields

The column reads, chunk entries and stored digits of the committed row, the position, `SB`, `Inc`
and `VariantBits` tables, the address products and per-chunk tables, the fields fetched from the
public rows, and the bytecode address claim with its cycle weights.

The conventions are those of `Protocol/Tables.lean`.
-/

@[expose] public section

open scoped BigOperators

namespace BinaryJoltQed.Protocol.Tables

open Layout (ChunkWidths ChunkIndex)

variable {R : Type*} [CommRing R] [CharP R 2] {T : ℕ}

/-! ## Committed functionals -/

section Committed

/-- $\mathrm{Bits}[j,y]$, column `y` of the committed row at cycle `j`; columns at or above
`Layout.width = 256` read as zero (as `Layout.readColumn` does). -/
def column (bits : Fin T → Fin 256 → R) (j : Fin T) (y : ℕ) : R :=
  if h : y < 256 then bits j ⟨y, h⟩ else 0

/-- The restored entry $e_{c,v}[j]$ of a chunk with `k` index bits whose stored digit `v`
($1\le v<2^k$) sits at column `col v`:
$e_{c,v}[j]=\mathrm{Bits}[j,\mathrm{col}(v)]$ for $v\ge1$ and
$e_{c,0}[j]=1+\sum_{v=1}^{2^k-1}e_{c,v}[j]$. Callers pass `v < 2^k`. -/
def restoredEntry (bits : Fin T → Fin 256 → R) (col : ℕ → ℕ) (k v : ℕ) (j : Fin T) : R :=
  if v = 0 then 1 + ∑ w ∈ Finset.Ico 1 (2 ^ k), column bits j (col w) else column bits j (col v)

/-- The restored chunk entry $e_{c,v}[j]$ for chunk `c` in placement order
(RAM chunks, then bytecode chunks), with stored digit `v` at `Layout.chunkColumn widths c v`
$=s_c+v-1$. Its multilinear extension in `v` is $A_c(u,j)$ (`Protocol.chunkEval` on
`chunkStored`). -/
def chunkEntry (widths : ChunkWidths) (bits : Fin T → Fin 256 → R) (c : ChunkIndex widths)
    (v : Fin (2 ^ Layout.chunkWidth widths c)) (j : Fin T) : R :=
  restoredEntry bits (Layout.chunkColumn widths c) (Layout.chunkWidth widths c) v j

/-- The stored entries $e_{c,w+1}[j]$ of chunk `c` at cycle `j`, indexed as
`Protocol.chunkEval` expects, so that `Protocol.chunkEval (chunkStored widths bits c j) u` is the
scalar evaluation $A_c(u,j)$. -/
def chunkStored (widths : ChunkWidths) (bits : Fin T → Fin 256 → R) (c : ChunkIndex widths)
    (j : Fin T) :
    Fin (2 ^ Layout.chunkWidth widths c - 1) → R :=
  fun w => column bits j (Layout.chunkColumn widths c (w.val + 1))

/-- The position chunk table $\mathrm{Pos}_d[v,j]=e_{\mathrm{Pos}_d,v}[j]$ for `d : Fin 2` and
the 3-bit digit `v`: stored digit `v ≥ 1` sits at column
`Layout.posChunkStart d + v - 1 = Layout.posColumn d (v - 1)`. Its extension in `v` is
$\mathrm{Pos}_d(u,j)=A_c(u,j)$. -/
def posTable (bits : Fin T → Fin 256 → R) (d : Fin 2) (v : Fin (2 ^ 3)) (j : Fin T) : R :=
  restoredEntry bits (fun w => Layout.posChunkStart d + w - 1) 3 v j

/-- $\mathrm{SB}[j]=\mathrm{Bits}[j,64]$, the `ShouldBranch` column. -/
def sbTable (bits : Fin T → Fin 256 → R) (j : Fin T) : R :=
  column bits j Layout.shouldBranchColumn

/-- $\mathrm{Inc}[i,j]=\mathrm{Bits}[j,i]$ for $i<64$, the increment word; its
extension is $\mathrm{Inc}(p,j)=\sum_{y<64}\mathrm{eq}(p,y)\mathrm{Bits}(y,j)$. -/
def incTable (bits : Fin T → Fin 256 → R) (i : Fin 64) (j : Fin T) : R :=
  column bits j (Layout.incColumn i)

/-- The end of the Variant router's committed columns: the column after the last RAM chunk,
or `fixedColumns = 81` without RAM chunks. Without sheet padding this is $81+n_a$, with $n_a$
the number of RAM chunk indicator columns. Rust computes it as the last RAM chunk's start plus
its indicators (`Layout::variant_columns`,
`crates/binary-jolt-arith/src/layout.rs::variant_columns`), which this follows, including any sheet
padding. On an admissible layout the two agree. -/
def variantEnd
    (widths : ChunkWidths) : ℕ := Layout.startAt Layout.fixedColumns widths.ram widths.ram.length

/-- $\mathrm{VariantBits}[z,j]$ on a 10-bit index `z`: column $y=z-512$ when
$512\le z$ and $y<\mathrm{end}$, with $\mathrm{end}$ = `variantEnd widths`, zero otherwise. Its
extension is $\mathrm{VariantBits}(z,j)=\sum_{y<\mathrm{end}}\mathrm{eq}(z,512+y)
\mathrm{Bits}(y,j)$. Rust:
`VARIANT_BITS_SOURCE + y` in `stages/reduce/cycles/bits_reduction.rs::new_shared`, with
`VARIANT_BITS_SOURCE` $=512$ at
`crates/binary-jolt-verifier/src/public/routes/source_list.rs::VARIANT_BITS_SOURCE`,
`crates/binary-jolt-verifier/src/public/routes/source_list.rs::_`; the ten index bits are Variant's
six bit slots and four word slots (`public/routes.rs::VARIANT_WORD_BITS`,
`public/routes.rs::word_start`, `public/routes.rs::RouterSlots::new`). -/
def variantBits (widths : ChunkWidths) (bits : Fin T → Fin 256 → R) (z : Fin (2 ^ 10))
    (j : Fin T) : R :=
  if 512 ≤ z.val ∧ z.val - 512 < variantEnd widths then column bits j (z.val - 512) else 0

end Committed

/-! ## Address products and per-chunk tables -/

section Products

/-- The product of restored chunk entries over a list of chunks given as `(start, width)` pairs,
least significant first, at the digits of the index `k`: chunk `(s, w)` reads digit
`k % 2^w` and the rest read `k / 2^w`. Each factor is the entry $e_{c,v}[j]$ with stored digit
`v` at column `s + v - 1`. This is $\prod_c A_c(k^{(c)},j)$ at a Boolean index
`k`. -/
def chunkProduct (bits : Fin T → Fin 256 → R) : List (ℕ × ℕ) → ℕ → Fin T → R
  | [], _, _ => 1
  | (s, w) :: cs, k, j =>
      restoredEntry bits (fun v => s + v - 1) w (k % 2 ^ w) j * chunkProduct bits cs (k / 2 ^ w) j

/-- $\mathrm{BcRa}[k,j]=\prod_c A_c(k^{(c)},j)$, over the bytecode chunks `c`, at a Boolean
bytecode address `k`: the product of the bytecode chunk entries at the digits of `k`, chunks in
`Layout.bytecodeChunks` order (least significant first). -/
def bcRa (widths : ChunkWidths) (bits : Fin T → Fin 256 → R) (k : Fin (2 ^ logKBytecode widths))
    (j : Fin T) : R :=
  chunkProduct bits (Layout.bytecodeChunks widths) k j

/-- $\mathrm{RamRa}[k,j]=\prod_c A_c(k^{(c)},j)$, over the RAM chunks `c`, at a Boolean RAM
word index `k`: the product of the RAM chunk entries at the digits of `k`, chunks in
`Layout.ramChunks` order (least significant first). -/
def ramRa (widths : ChunkWidths) (bits : Fin T → Fin 256 → R) (k : Fin (2 ^ logKRam widths))
    (j : Fin T) : R :=
  chunkProduct bits (Layout.ramChunks widths) k j

/-- The table behind `BytecodeRaChunk i`: the entry $e_{c,v}[j]$ of bytecode chunk `i` (least
significant first). Its extension at $(a_{\rm bc}^{(c)},r_6)$ is the opening
$A_c(a_{\rm bc}^{(c)},r_6)$ of `BytecodeReadCycle`. -/
def bytecodeRaChunk (widths : ChunkWidths) (bits : Fin T → Fin 256 → R)
    (i : Fin widths.bytecode.length)
    (v : Fin (2 ^ Layout.chunkWidth widths (Layout.bytecodeChunk widths i))) (j : Fin T) : R :=
  chunkEntry widths bits (Layout.bytecodeChunk widths i) v j

/-- The table behind `RamRaChunk i`: the entry $e_{c,v}[j]$ of RAM chunk `i` (least
significant first). Its extension at $(a_{\rm ram}^{(c)},r_6)$ is the opening
$A_c(a_{\rm ram}^{(c)},r_6)$ of `RamRaProduct`. -/
def ramRaChunk (widths : ChunkWidths) (bits : Fin T → Fin 256 → R) (i : Fin widths.ram.length)
    (v : Fin (2 ^ Layout.chunkWidth widths (Layout.ramChunk widths i))) (j : Fin T) : R :=
  chunkEntry widths bits (Layout.ramChunk widths i) v j

/-- The table behind `MirrorChunk c`: the entry $e_{c,v}[j]$ of chunk `c` in Rust's
`Layout::chunks()` order (`Layout.constraintChunks`: bytecode, RAM, then the two position
chunks). Its extension at $(m_c,r_6)$, where $m_c$ is the mirror point of chunk `c` in
batch `reduce.cycles`, is $\mathrm{Chunk}_c(m_c,r_6)=A_c(m_c,r_6)$ (`ChunkMirror`,
`claims/chunk_mirror.rs::output_expression`; the chunk order at
`crates/binary-jolt-arith/src/layout.rs::chunks` and
`stages/reduce/cycles/chunk_mirror.rs::new_shared`, the point $(m_c,r_6)$ at
`stages/reduce/cycles/chunk_mirror.rs::derive_opening_points`). -/
def mirrorChunk (widths : ChunkWidths) (bits : Fin T → Fin 256 → R)
    (c : Fin (Layout.constraintChunks widths).length)
    (v : Fin (2 ^ ((Layout.constraintChunks widths)[c]).2)) (j : Fin T) : R :=
  restoredEntry bits (fun w => ((Layout.constraintChunks widths)[c]).1 + w - 1)
    ((Layout.constraintChunks widths)[c]).2 v j

/-- The table behind `MirrorFlip c`: the entry of chunk `c` at the complemented digit,
$e_{c,\bar v}[j]$ with $\bar v=2^{k_c}-1-v$ (`Fin.rev`). Complementing every Boolean coordinate
of the index substitutes $1+u$ for $u$ in the extension, so its extension at $(m_c,r_6)$ is
$A_c(1+m_c,r_6)$. -/
def mirrorFlip (widths : ChunkWidths) (bits : Fin T → Fin 256 → R)
    (c : Fin (Layout.constraintChunks widths).length)
    (v : Fin (2 ^ ((Layout.constraintChunks widths)[c]).2)) (j : Fin T) : R :=
  mirrorChunk widths bits c v.rev j

end Products

/-! ## Fetched fields -/

section Fetched

variable (widths : ChunkWidths) (bits : Fin T → Fin 256 → R)

/-- The fetched value of a public row function $f$: $\sum_{k<2^b}\mathrm{BcRa}[k,j]f(k)$. -/
def fetch (f : Fin (2 ^ logKBytecode widths) → R) (j : Fin T) : R :=
  ∑ k, bcRa widths bits k j * f k

variable (pub : PublicRows (logKRam widths) (logKBytecode widths))

/-- $\mathrm{PC}[i,j]=\sum_k\mathrm{BcRa}[k,j](\mathrm{pc}_k)_i$. -/
def pc (i : Fin 64) (j : Fin T) : R := fetch widths bits (fun k => wordBit (pub.pc k) i) j

/-- $\mathrm{FT}[i,j]=\sum_k\mathrm{BcRa}[k,j](\mathrm{ft}_k)_i$. -/
def ft (i : Fin 64) (j : Fin T) : R := fetch widths bits (fun k => wordBit (pub.ft k) i) j

/-- $\mathrm{Imm}[i,j]=\sum_k\mathrm{BcRa}[k,j](\mathrm{imm}_k)_i$. -/
def imm (i : Fin 64) (j : Fin T) : R := fetch widths bits (fun k => wordBit (pub.imm k) i) j

/-- $\mathrm{PCImm}[i,j]=\sum_k\mathrm{BcRa}[k,j]\,\mathrm{PCImm}_k[i]$. -/
def pcImm (i : Fin 64) (j : Fin T) : R := fetch widths bits (fun k => wordBit (pub.pcImm k) i) j

/-- $\mathrm{Variant}[q,j]=\sum_k\mathrm{BcRa}[k,j][q=v_k]$ on six selector bits. -/
def variant (q : Fin (2 ^ 6)) (j : Fin T) : R := fetch widths bits (fun k => ofBool (pub.variant k q)) j

/-- $\mathrm{ShiftKind}[q,j]=\sum_k\mathrm{BcRa}[k,j]\,\mathrm{ShiftKind}_k[q]$ on 3 bits. -/
def shiftKind (q : Fin (2 ^ 3)) (j : Fin T) : R :=
  fetch widths bits (fun k => ofBool (pub.shiftKind k q)) j

/-- $\mathrm{AccessKind}[q,j]=\sum_k\mathrm{BcRa}[k,j]\,\mathrm{AccessKind}_k[q]$ on 4 bits. -/
def accessKind (q : Fin (2 ^ 4)) (j : Fin T) : R :=
  fetch widths bits (fun k => ofBool (pub.accessKind k q)) j

/-- $\mathrm{KeyKind}[q,j]=\sum_k\mathrm{BcRa}[k,j]\,\mathrm{KeyKind}_k[q]$ on 3 bits. -/
def keyKind (q : Fin (2 ^ 3)) (j : Fin T) : R := fetch widths bits (fun k => ofBool (pub.keyKind k q)) j

/-- $\mathrm{Branch}[j]=\sum_k\mathrm{BcRa}[k,j]\,\mathrm{Branch}_k$. -/
def branch (j : Fin T) : R := fetch widths bits (fun k => ofBool (pub.branch k)) j

/-- $\mathrm{Store}[j]=\sum_k\mathrm{BcRa}[k,j]\,\mathrm{Store}_k$. -/
def store (j : Fin T) : R := fetch widths bits (fun k => ofBool (pub.store k)) j

/-- $\mathrm{Rs1Ra}[u,j]=\sum_k\mathrm{BcRa}[k,j][u=\mathrm{rs1}_k]$ for a register `u`. -/
def rs1Ra (u : Fin 32) (j : Fin T) : R := fetch widths bits (fun k => ofBool (pub.rs1Ra k u)) j

/-- $\mathrm{Rs2Ra}[u,j]=\sum_k\mathrm{BcRa}[k,j][u=\mathrm{rs2}_k]$ for a register `u`. -/
def rs2Ra (u : Fin 32) (j : Fin T) : R := fetch widths bits (fun k => ofBool (pub.rs2Ra k u)) j

/-- $\mathrm{RdWa}[u,j]=\sum_k\mathrm{BcRa}[k,j][u=\mathrm{rd}_k]$ for a register `u`. -/
def rdWa (u : Fin 32) (j : Fin T) : R := fetch widths bits (fun k => ofBool (pub.rdWa k u)) j

/-! ### The bytecode address claim -/

/-- The five cycle-weight groups of `BytecodeReadAddress`, in Rust's
`CycleWeight` order: router, read, value, entry, next. -/
inductive BytecodeGroup
  /-- Weight $E_{\rm router}(j)=\mathrm{eq}(r_3,j)$. -/
  | router
  /-- Weight $E_{\rm read}(j)=\mathrm{eq}(r_4,j)$. -/
  | read
  /-- Weight $E_{\rm value}(j)=\mathrm{eq}(r_5,j)$. -/
  | value
  /-- Weight $E_{\rm entry}(j)=\mathrm{eq}(0,j)$. -/
  | entry
  /-- Weight $E_{\rm next}(j)=\mathrm{next}(r_3,j)$. -/
  | next
  deriving DecidableEq, Repr

/-- The five groups form a finite type. -/
instance : Fintype BytecodeGroup where
  elems := {.router, .read, .value, .entry, .next}
  complete := by intro x; cases x <;> simp

/-- The weighted bytecode table $R_e[k]=\sum_{j<T}E_e(j)\mathrm{BcRa}[k,j]$ for a
cycle weight `E`. -/
def bytecodeWeighted (E : Fin T → R) (k : Fin (2 ^ logKBytecode widths)) : R :=
  ∑ j, E j * bcRa widths bits k j

/-- The table behind `BytecodeAddressClaim`: $\sum_e h_e R_e[k]$ for the public folds
$h_e=H_e(a_{\rm bc})$ and cycle weights $E_e$. Its extension at $a_{\rm bc}$ is
the claim $z_{\rm bc}=\sum_e h_e R_e(a_{\rm bc})$ that `BytecodeReadAddress` passes to
`BytecodeReadCycle` (`claims/bytecode_read.rs::BytecodeReadCycleInputClaims`,
`claims/bytecode_read.rs::BytecodeReadCycleSymbolic::input_expression`). The prover computes the sum
in `crates/binary-jolt-prover/src/optimized/address.rs::AddressKernel::output_claims`. -/
def bytecodeAddressClaim (h : BytecodeGroup → R) (E : BytecodeGroup → Fin T → R)
    (k : Fin (2 ^ logKBytecode widths)) : R :=
  ∑ e, h e * bytecodeWeighted widths bits (E e) k

end Fetched

/-- The cycle weights $E_e$ of the five groups at Boolean cycles `j < 2^logT`, for the cycle points
$r_3,r_4,r_5$ of batches `router.cycles`, `memory.read` and `memory.value`. -/
def bytecodeCycleWeight {logT : ℕ} (r₃ r₄ r₅ : Fin logT → R) : BytecodeGroup → Fin (2 ^ logT) → R
  | .router, j => Protocol.eq r₃ (Protocol.bits j)
  | .read, j => Protocol.eq r₄ (Protocol.bits j)
  | .value, j => Protocol.eq r₅ (Protocol.bits j)
  | .entry, j => Protocol.eq (fun _ => 0) (Protocol.bits j)
  | .next, j => Protocol.next r₃ (Protocol.bits j)

end BinaryJoltQed.Protocol.Tables
