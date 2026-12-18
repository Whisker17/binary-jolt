module

public import BinaryJoltQed.Protocol.Tables.Layout
public import BinaryJoltQed.Protocol.Tables.Succinct
public import BinaryJoltQed.Protocol.Tables.OneHotMirror
public import BinaryJoltQed.Protocol.Tables.Public
public import BinaryJoltQed.Protocol.Tables.Committed
public import BinaryJoltQed.Protocol.Tables.States
public import BinaryJoltQed.Protocol.Tables.Lane
public import BinaryJoltQed.Protocol.Tables.Decoding

/-!
# Protocol tables as polynomials in the committed entries

The tables that the protocol reads (committed functionals, address products, fetched fields,
register and RAM states, router sources and selectors, the routed witness and the lane factors),
as functions of the committed bit table `bits : Fin T → Fin 256 → R` (cycle, column) and the
public data. Every table is a polynomial in the committed entries: the definitions use only
ring operations on `bits`, and branch only on indices and on public `Bool` data. Instantiating
`R` with `MvPolynomial (Fin T × Fin 256) F` gives literal polynomials, and instantiating it with
a field gives values.

Conventions.
- **Boolean indices are integers.** A table is a function of integer indices `Fin (2 ^ n)`
  (cycles `Fin T`, word bits `Fin 64`, registers `Fin 32`, selectors `Fin (2 ^ m)`), each
  standing for its Boolean vector, low bit first. The multilinear extension of a table is
  ArkLib's `MvPolynomial.MLE` of the table composed with `finFunctionFinEquiv`; it is not
  redefined here. For a Boolean vector `x`, $x_{l:h}$ is the slice of coordinates
  $l,\ldots,h-1$ (`slice`), and $x\Vert y$ is the concatenation with `x` in the low coordinates
  (`concat`).
- **Index order.** The bit coordinate of a word table comes first (`rs1 widths bits pub i j` is
  $\mathrm{Rs1}[i,j]$), and memory states use address, bit, cycle (`regVal widths bits pub k i j` is
  $\mathrm{RegVal}[k,i,j]$).
- **Characteristic two.** We write `1 + x` for `1 - x`, which agree in characteristic two. The
  definitions are stated over any commutative ring (Lean drops the unused `[CharP R 2]` section
  variable), but they are the protocol's tables only in characteristic two; the theorems that
  need it assume `[CharP R 2]`.
- **Public data** (`PublicRows`) is `Bool` and `BitVec 64`, embedded with `ofBool` and
  `wordBit`, so that it contributes constants 0 and 1 only.
- **Chunk order.** The chunks are addressed in placement order (`Layout.ChunkIndex`, RAM chunks then
  bytecode chunks) except for the mirror tables, which use Rust's `Layout::chunks()` order
  (`Layout.constraintChunks`), as `MirrorChunk(c)` does.
- **Notation.** $\mathrm{Bits}[j,y]$ is column `y` at cycle `j` (`column`). A chunk `c` has
  $k_c$ index bits, and its stored digits $v\ge1$ sit at columns $s_c+v-1$. Its restored entry
  $e_{c,v}[j]$ is defined in `restoredEntry`, and $A_c(u,j)$ is the multilinear extension of
  $e_{c,v}[j]$ in the digit $v$, evaluated at $u$ (`Protocol.chunkEval`). For an address `k`,
  $k^{(c)}$ is the digit of `k` that chunk `c` reads. $\mathrm{eq}$ is `Protocol.eq`, and
  $\mathrm{next}(x,y)$, which is $[y=x+1]$ on Boolean inputs, is `Protocol.next`. The cycle
  points $r_3$, $r_4$, $r_5$ and $r_6$ are the challenge points at the ends of batches
  `router.cycles`, `memory.read`, `memory.value` and `reduce.cycles`. The address points
  $a_{\rm ram}$ and $a_{\rm bc}$ are the RAM address point of batch `memory.read` and the bytecode
  address point of batch `memory.bytecode`.

The route tensors, which say which router source and selector pairs feed each witness column,
are a parameter of `routedWitness` (`RouteTensor`). `Protocol/Routes.lean` builds the tensor
that the protocol uses (`Routes.laneRoute`).

The files of `Protocol/Tables/`: `Layout` (the committed column map), `Succinct` (the succinct
polynomials), `OneHotMirror` (the mirror lemma), `Public`, `Committed`, `States` and `Lane` (the
tables, in that order) and `Decoding` (the theorems below).

Theorems: `regVal_succ` (the register-history recursion); `ramRa_oneHot` and `bcRa_oneHot` (on
one-hot chunks the address products select exactly the index that `Layout.ramIndex` and
`Layout.bytecodeIndex` decode, which makes the polynomial tables agree with Rust's decoding);
and `PublicRows.pc_finalRow` (the checked final row has PC $\mathrm{final}$).
-/

@[expose] public section
