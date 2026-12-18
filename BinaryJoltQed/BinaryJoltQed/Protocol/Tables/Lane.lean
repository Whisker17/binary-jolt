module

public import BinaryJoltQed.Lane.Table
public import BinaryJoltQed.Protocol.Tables.States

/-!
# Protocol tables: routers and lane factors

The five lane routers with their source and selector tables and slot folds, the routed witness,
and the lane factors `A`, `B′` and `C″` with their residual.

The conventions are those of `Protocol/Tables.lean`.
-/

@[expose] public section

open scoped BigOperators

namespace BinaryJoltQed.Protocol.Tables

open Layout (ChunkWidths ChunkIndex)

variable {R : Type*} [CommRing R] [CharP R 2] {T : ℕ}

/-! ## Routers, the routed witness and their folds -/

/-- The five lane routers, in Rust's `Router` order. -/
inductive LaneRouter
  /-- The Variant router. -/
  | variant
  /-- The Shift router. -/
  | shift
  /-- The Memory router. -/
  | memory
  /-- The Compare router. -/
  | compare
  /-- The Branch router. -/
  | branch
  deriving DecidableEq, Repr

/-- The five routers form a finite type. -/
instance : Fintype LaneRouter where
  elems := {.variant, .shift, .memory, .compare, .branch}
  complete := by intro x; cases x <;> simp

/-- Number of source bits of a router: the number of coordinates of the 17-coordinate slot
point $u$ that its source projection reads (`sourceSlot`: $u_{0:10}$, $u_{0:6}$,
$u_{0:6}\Vert u_9$, $u_{0:6}\Vert u_{12:14}$, $u_{0:7}$). -/
def LaneRouter.sourceBits : LaneRouter → ℕ
  | .variant => 10
  | .shift => 6
  | .memory => 7
  | .compare => 8
  | .branch => 7

/-- Number of selector bits of a router: the number of coordinates of the 17-coordinate slot
point $u$ that its selector projection reads (`selectSlot`: $u_{10:16}$, $u_{6:15}$,
$u_{6:9}\Vert u_{11:15}$, $u_{6:12}\Vert u_{14:17}$, empty). An empty projection has one
Boolean index, `Fin (2 ^ 0)`. -/
def LaneRouter.selectBits : LaneRouter → ℕ
  | .variant => 6
  | .shift => 9
  | .memory => 7
  | .compare => 9
  | .branch => 0

/-- The slot of each source bit of router `r`: its source projection, as one typed slot map
into the 17 coordinates of the slot point $u$: Variant $u_{0:10}$, Shift $u_{0:6}$, Memory
$u_{0:6}\Vert u_9$, Compare $u_{0:6}\Vert u_{12:14}$, Branch $u_{0:7}$ (Rust `source_slots_for`).
The slot points of
`Semantics` (`EvalContext.sourcePoint`, and the router weight and fold opening point built on it)
read it. -/
def LaneRouter.sourceSlot : (r : LaneRouter) → Fin r.sourceBits → Fin 17
  | .variant => ![0, 1, 2, 3, 4, 5, 6, 7, 8, 9]
  | .shift => ![0, 1, 2, 3, 4, 5]
  | .memory => ![0, 1, 2, 3, 4, 5, 9]
  | .compare => ![0, 1, 2, 3, 4, 5, 12, 13]
  | .branch => ![0, 1, 2, 3, 4, 5, 6]

/-- The slot of each selector bit of router `r`, its selector projection:
Variant $u_{10:16}$, Shift $u_{6:15}$, Memory $u_{6:9}\Vert u_{11:15}$, Compare
$u_{6:12}\Vert u_{14:17}$, Branch empty (Rust `selector_slots_for`). `EvalContext.selectPoint`
and the kind-factor points of the bytecode folds (`KindFactor.slot`) read it. -/
def LaneRouter.selectSlot : (r : LaneRouter) → Fin r.selectBits → Fin 17
  | .variant => ![10, 11, 12, 13, 14, 15]
  | .shift => ![6, 7, 8, 9, 10, 11, 12, 13, 14]
  | .memory => ![6, 7, 8, 11, 12, 13, 14]
  | .compare => ![6, 7, 8, 9, 10, 11, 14, 15, 16]
  | .branch => ![]

section Routers

variable (widths : ChunkWidths) (bits : Fin T → Fin 256 → R) (pub : PublicRows (logKRam widths) (logKBytecode widths))

/-- The eight Variant source words $D_n$, in order Rs1, Rs2, RdPre, Imm, FT,
PCImm, PC, NextPC. -/
def variantWord : Fin 8 → Fin 64 → Fin T → R :=
  ![rs1 widths bits pub, rs2 widths bits pub, rdPre widths bits pub, imm widths bits pub, ft widths bits pub,
    pcImm widths bits pub, pc widths bits pub, nextPC widths bits pub]

/-- The three raw Compare words $U_0,U_1,U_2=\mathrm{Rs1},\mathrm{Rs2},\mathrm{Imm}$. -/
def compareWord : Fin 3 → Fin 64 → Fin T → R :=
  ![rs1 widths bits pub, rs2 widths bits pub, imm widths bits pub]

/-- The source table $\mathrm{Source}_r[s,j]$ of router `r`, the source factor that its
`router.cycles` member reads, on Boolean source indices `s`:
- Variant: $\sum_{n<8}[s_{6:10}=n]D_n[s_{0:6},j]+\mathrm{VariantBits}[s,j]+[s=768]$;
- Shift: $\mathrm{Rs2}[s,j]$;
- Memory: $(1+s_6)\mathrm{RamRead}[s_{0:6},j]+s_6\mathrm{RdPre}[s_{0:6},j]$;
- Compare: $\sum_{n<3}[s_{6:8}=n]U_n[s_{0:6},j]+[s_{6:8}=3][s_{0:6}=0]$;
- Branch: $(1+s_6)\mathrm{FT}[s_{0:6},j]+s_6\mathrm{PCImm}[s_{0:6},j]$. -/
def source : (r : LaneRouter) → Fin (2 ^ r.sourceBits) → Fin T → R
  | .variant, s, j =>
      (∑ n : Fin 8, (if (slice s 6 4).val = n.val then 1 else 0) *
        variantWord widths bits pub n (slice s 0 6) j) +
      variantBits widths bits s j + (if s.val = 768 then 1 else 0)
  | .shift, s, j => rs2 widths bits pub s j
  | .memory, s, j =>
      let x : R := ofBool ((slice s 6 1).val = 1)
      (1 + x) * ramRead widths bits pub (slice s 0 6) j + x * rdPre widths bits pub (slice s 0 6) j
  | .compare, s, j =>
      (∑ n : Fin 3, (if (slice s 6 2).val = n.val then 1 else 0) *
        compareWord widths bits pub n (slice s 0 6) j) +
      (if (slice s 6 2).val = 3 ∧ (slice s 0 6).val = 0 then 1 else 0)
  | .branch, s, j =>
      let x : R := ofBool ((slice s 6 1).val = 1)
      (1 + x) * ft widths bits pub (slice s 0 6) j + x * pcImm widths bits pub (slice s 0 6) j

/-- The selector table $\mathrm{Select}_r[h,j]$ of router `r`, the selector factor that its
batch `router.cycles` member reads, on Boolean selector indices `h`:
- Variant: $\mathrm{Variant}[h,j]$;
- Shift: $\mathrm{Pos}_0[h_{0:3},j]\mathrm{Pos}_1[h_{3:6},j]\mathrm{ShiftKind}[h_{6:9},j]$;
- Memory: $\mathrm{Pos}_0[h_{0:3},j]\mathrm{AccessKind}[h_{3:7},j]$;
- Compare: $\mathrm{Pos}_0[h_{0:3},j]\mathrm{Pos}_1[h_{3:6},j]\mathrm{KeyKind}[h_{6:9},j]$;
- Branch: $\mathrm{Branch}[j]\mathrm{SB}[j]$. -/
def select : (r : LaneRouter) → Fin (2 ^ r.selectBits) → Fin T → R
  | .variant, h, j => variant widths bits pub h j
  | .shift, h, j =>
      posTable bits 0 (slice h 0 3) j * posTable bits 1 (slice h 3 3) j *
        shiftKind widths bits pub (slice h 6 3) j
  | .memory, h, j => posTable bits 0 (slice h 0 3) j * accessKind widths bits pub (slice h 3 4) j
  | .compare, h, j =>
      posTable bits 0 (slice h 0 3) j * posTable bits 1 (slice h 3 3) j *
        keyKind widths bits pub (slice h 6 3) j
  | .branch, _, j => branch widths bits pub j * sbTable bits j

/-- The fold $\mathrm{Fold}_r$ behind `RouterFold r`, on Boolean source and
selector indices `s`, `h` and a cycle weight `E`:
$\sum_{j<T}E[j]\,\mathrm{Source}_r[s,j]\,\mathrm{Select}_r[h,j]$. The bridge returns it as the
table of `VirtualPolynomial.routerFold r`: with $E[j]=\mathrm{eq}(r_1,j)$, a table on the
`r.sourceBits` source variables followed by the `r.selectBits` selector variables. Rust opens it
at `restriction_for(r, x)`, the slot point read at the source slots and then the selector slots
(`public/routes.rs::restriction_for`); the extension of the table there is $\mathrm{Fold}_r(x)$, and
the router's idle slots do not enter it. The fold has no route tensor parameter: the tensor
enters only the routed witness $Z$ (`routedWitness`) and the public weight $W_r$ that the
router sum-check pairs with the fold. -/
def routerFold (E : Fin T → R) (r : LaneRouter) (s : Fin (2 ^ r.sourceBits))
    (h : Fin (2 ^ r.selectBits)) : R :=
  ∑ j, E j * (source widths bits pub r s j * select widths bits pub r h j)

/-- A route tensor: $\mathrm{Route}_r[c,s,h]\in\{0,1\}$, the public coefficient of source bit
`s` under selector index `h` into witness column `c` for router `r`. The tables here take one
as a parameter; `Protocol/Routes.lean` builds the tensor of a layout (`Routes.laneRoute`, Rust
`RouteTensors::lane`). -/
abbrev RouteTensor : Type :=
  (r : LaneRouter) → Fin 448 → Fin (2 ^ r.sourceBits) → Fin (2 ^ r.selectBits) → Bool

/-- The routed Boolean-index witness $Z[c,j]$, for witness column `c < 448`:
$Z[c,j]+[c=1]=\sum_r\sum_{s,h}\mathrm{Route}_r[c,s,h]\mathrm{Source}_r[s,j]
\mathrm{Select}_r[h,j]$, written with `+` for the correction because the characteristic is
two. The route tensor is a parameter (`RouteTensor`). -/
def routedWitness (route : RouteTensor) (c : Fin 448) (j : Fin T) : R :=
  (∑ r, ∑ s, ∑ h, ofBool (route r c s h) * source widths bits pub r s j * select widths bits pub r h j) +
    (if c.val = Lane.controlResidualColumn then 1 else 0)

end Routers

/-! ## Lane factor tables

The three lane factors are functions of a witness table
`routedWitness : Fin 448 → Fin T → R` (column, cycle), normally the table `routedWitness route`
that the routers produce. The docstrings write $Z$ for it. Blocks $Z[64q+i,j]$ for $q=1,\ldots,6$
are LaneA, LaneB, LaneC, RdRes, RamRes and NextPCRes. The small block holds LessThan at
column 0, the control residual at columns 1–11, and RightKeyBit at column 12. The parameter
`θ` combines the residual blocks of a row into one value. Rust uses $\theta=X$, the class of the
polynomial variable in $\mathbb F_{2^{128}}$. -/

section Lane

/-- The C-side small component reads LessThan at row 0 and control bits at rows 1–11. -/
def laneSmallC (routedWitness : Fin 448 → Fin T → R) (i : Fin 64) (j : Fin T) : R :=
  if i.val < Lane.rightKeyBitColumn then routedWitness ⟨i.val, by omega⟩ j else 0

/-- The lane factor $A[i,j]=\mathrm{LaneA}[i,j]=Z[64+i,j]$ (Rust `Az`). -/
def laneA (routedWitness : Fin 448 → Fin T → R) (i : Fin 64) (j : Fin T) : R :=
  routedWitness ⟨64 + i.val, by omega⟩ j

/-- The lane factor $B[i,j]=\mathrm{LaneB}[i,j]+\theta^4[i=0]\mathrm{RightKeyBit}[j]$ with
the block $\mathrm{LaneB}[i,j]=Z[128+i,j]$ and $\mathrm{RightKeyBit}[j]=Z[12,j]$ (Rust `Bz`). -/
def laneB (θ : R) (routedWitness : Fin 448 → Fin T → R) (i : Fin 64) (j : Fin T) : R :=
  routedWitness ⟨128 + i.val, by omega⟩ j +
    θ ^ 4 * (if i.val = 0 then 1 else 0) * routedWitness ⟨Lane.rightKeyBitColumn, by decide⟩ j

/-- The lane factor
$C[i,j]=\mathrm{LaneC}[i,j]+\theta\,\mathrm{RdRes}[i,j]+\theta^2\mathrm{RamRes}[i,j]
+\theta^3\mathrm{NextPCRes}[i,j]+\theta^4\mathrm{Small_C}[i,j]$,
with the blocks at $Z[192+i]$, $Z[256+i]$, $Z[320+i]$ and $Z[384+i]$,
and the small component from `laneSmallC` (Rust `Cz`). -/
def laneC (θ : R) (routedWitness : Fin 448 → Fin T → R) (i : Fin 64) (j : Fin T) : R :=
  routedWitness ⟨192 + i.val, by omega⟩ j + θ * routedWitness ⟨256 + i.val, by omega⟩ j +
    θ ^ 2 * routedWitness ⟨320 + i.val, by omega⟩ j + θ ^ 3 * routedWitness ⟨384 + i.val, by omega⟩ j +
    θ ^ 4 * laneSmallC routedWitness i j

/-- The lane residual $A[i,j]B[i,j]+C[i,j]$ of lane row `i` at cycle `j`. -/
def laneResidual (θ : R) (routedWitness : Fin 448 → Fin T → R) (i : Fin 64) (j : Fin T) : R :=
  laneA routedWitness i j * laneB θ routedWitness i j + laneC θ routedWitness i j

end Lane

end BinaryJoltQed.Protocol.Tables
