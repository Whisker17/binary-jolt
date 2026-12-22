import BinaryJoltQed.Piop.Ledger.Defs.Epoch1.Schedule

/-!
# Prices and coordinate counts of the epoch-1 schedule

The ledger charges one node per nonempty part of a priced draw, one node per phase entry and one
node per Sum-check round. A part or a phase costs its `phaseLoss` over its field, and a round
costs its degree. Opening draws have no node, because the trace opening's analysis prices them,
and covered draws have none, because their phase entry charges them. Nonces and coordinate counts
come from the same events.

## Main definitions

* `NodeId`, `Node`: the identifier and price of one ledger node.
* `Step`: an event with its groups and degrees forgotten, for comparing orders.
* `ReplayShape.nodes`, `ReplayShape.ledgerError`: the ledger of a shape and its total error.
* `ReplayShape.squeezes`, `ReplayShape.squeezeAt`: the draws of a shape and the one at a site.
* `ReplayShape.nonces`: the grinding nonces in schedule order.
* `baseShape`: the base path without extensions.
-/

noncomputable section

namespace BinaryJoltQed.Piop.Ledger.Epoch1

open scoped ENNReal

/-- The identifier of a ledger node: part `part` of the draw at `site`, or round `index` of a
batch. -/
inductive NodeId
  /-- A part of a draw. -/
  | draw (site : Site) (part : ℕ)
  /-- A Sum-check round. -/
  | round (stage : Stage) (index : ℕ)
  deriving DecidableEq, Repr

/-- One ledger node: its identifier and its price. -/
structure Node where
  /-- The identifier. -/
  id : NodeId
  /-- The price. -/
  price : Price

/-- The loss of a binary-field price, and 0 for a prime-field price. -/
def binaryLoss : Price → ℕ
  | .binary loss => loss
  | .prime .. | .primeSample .. => 0

/-- The nonempty parts of a priced draw, each a node priced at its own loss. An opening or covered
draw has no node. -/
def Squeeze.nodes (squeeze : Squeeze) : List Node :=
  if !squeeze.guard.priced then [] else
    (squeeze.parts.filter (Epoch1.coordinates · ≠ 0)).zipIdx.map fun (part, index) =>
      ⟨.draw squeeze.site index, squeeze.field.price (phaseLoss part)⟩

/-- The nodes of a window, one per round priced at its degree. -/
def Window.nodes (window : Window) : List Node :=
  window.degrees.zipIdx.map fun (degree, index) =>
    ⟨.round window.stage index, window.field.price degree⟩

/-- The nonces of the rounds of a window: over $\mathbb{F}_{2^{128}}$ the positive bits at a loss
of the round degree, over $\mathbb{F}_q$ one nonce per round over the selected modulus.
`crates/binary-jolt-verifier/src/grinding.rs::phase_bits` -/
def Window.nonces (window : Window) : List Nonce :=
  window.degrees.filterMap fun degree =>
    match window.field with
    | .binary =>
      let bits := nonceBits (max degree 1)
      if bits = 0 then none else some (.binary bits)
    | .prime _ q => some (.modulus q degree)
    | .sampler .. => none

/-- The ledger nodes of one event. A phase entry is one binary node at the loss of the groups
its nonce covers. -/
def Event.nodes : Event → List Node
  | .absorb _ | .check _ => []
  | .squeeze draw => draw.nodes
  | .phase site groups => [⟨.draw site 0, .binary (phaseLoss groups)⟩]
  | .rounds window => window.nodes

/-- The draw of an event, if it is one. -/
def Event.squeeze? : Event → Option Squeeze
  | .squeeze draw => some draw
  | .absorb _ | .check _ | .phase .. | .rounds _ => none

/-- The window of an event, if it is one. -/
def Event.window? : Event → Option Window
  | .rounds window => some window
  | .absorb _ | .check _ | .squeeze _ | .phase .. => none

/-- The nonces of an event in order: one before a guarded draw, one for a phase entry of
positive difficulty, and one per round of positive difficulty.
`crates/binary-jolt-verifier/src/bitz/sparse.rs::SparseGeometry::prologue_bits` -/
def Event.nonces : Event → List Nonce
  | .absorb _ | .check _ => []
  | .squeeze draw => draw.nonce.toList
  | .phase _ groups =>
    let bits := nonceBits (phaseLoss groups)
    if bits = 0 then [] else [.binary bits]
  | .rounds window => window.nonces

/-- An event with its groups and degrees forgotten. -/
inductive Step
  /-- An absorb. -/
  | absorb (item : Absorb)
  /-- A check. -/
  | check (check : Check)
  /-- A draw at a site. -/
  | draw (site : Site)
  /-- The nonce of a phase entry at a site. -/
  | phase (site : Site)
  /-- The window of a batch. -/
  | rounds (stage : Stage)
  deriving DecidableEq, Repr

/-- The step of an event. -/
def Event.step : Event → Step
  | .absorb item => .absorb item
  | .check test => .check test
  | .squeeze draw => .draw draw.site
  | .phase site _ => .phase site
  | .rounds window => .rounds window.stage

namespace ReplayShape

variable (shape : ReplayShape)

/-- **The epoch-1 ledger of a shape**: the nodes of its events in order. -/
def nodes : List Node := shape.schedule.flatMap Event.nodes

/-- The total error of the ledger. -/
def ledgerError : ℝ≥0∞ := (shape.nodes.map (·.price.error)).sum

/-- The total loss of the binary-field nodes of the ledger. -/
def binaryLossSum : ℕ := (shape.nodes.map (binaryLoss ·.price)).sum

/-- The steps of a shape in order. -/
def steps : List Step := shape.schedule.map Event.step

/-- The draws of a shape in order. -/
def squeezes : List Squeeze := shape.schedule.filterMap Event.squeeze?

/-- The sites of the draws in order. -/
def sites : List Site := shape.squeezes.map (·.site)

/-- The windows of a shape in order. -/
def windows : List Window := shape.schedule.filterMap Event.window?

/-- The draw at `site`, if the shape reaches it. -/
def squeezeAt (site : Site) : Option Squeeze := shape.squeezes.find? (·.site = site)

/-- The window of `stage`, if the shape reaches it. -/
def windowAt (stage : Stage) : Option Window := shape.windows.find? (·.stage = stage)

/-- The nonces of the shape, in order. -/
def nonces : List Nonce := shape.schedule.flatMap Event.nonces

/-- The number of field elements drawn outside the rounds. -/
def drawCoordinates : ℕ := (shape.squeezes.map Squeeze.coordinates).sum

end ReplayShape

/-- The family claim lengths of a shape without records. -/
def FamilyClaims.empty : FamilyClaims := ⟨0, 0, 0⟩

/-- **The base shape**: no extension, a public program and one trace sheet. -/
def baseShape (logT logKRam logKBytecode : ℕ) (widths : Protocol.Layout.ChunkWidths) :
    ReplayShape where
  logT := logT
  logKRam := logKRam
  logKBytecode := logKBytecode
  widths := widths
  xgf128 := false
  zbc := false
  zicclsm := false
  m := .absent
  gf := none
  cl := none
  load := none
  store := none
  logImageWords := 0
  committed := false
  logSheets := 0
  logCommittedSheets := 0
  families := .empty

end BinaryJoltQed.Piop.Ledger.Epoch1
