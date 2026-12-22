import BinaryJoltQed.Piop.Ledger.Defs.Epoch1.Coverage

/-!
# Examples of the epoch-1 schedule

Concrete shapes check the transcript order, the derived counts, the site prices and Rust's
BitZ coverage rows by evaluation: a full shape with a reserved M table on the plan Rust selects
(a sampled prime), the GF product, both crossing families, a committed program and one grown
sheet; the same shape with the fixed prime of the word classes; a synthetic auxiliary opening;
the empty-M path with one load family; and the base path with and without Zbc.
-/

namespace BinaryJoltQed.Piop.Ledger.Epoch1


/-- The declared capacities of the full front: four records each of `MUL` and `DIVW`. -/
def fullCapacities : Fin Verifier.mClassCount → ℕ :=
  fun mClass => if mClass.val = 0 ∨ mClass.val = 9 then 4 else 0

/-- The declared capacities of the fixed front: four records each of `MULW` and `DIVW`, whose
64-bit defect admits the fixed prime. -/
def wordCapacities : Fin Verifier.mClassCount → ℕ :=
  fun mClass => if mClass.val = 8 ∨ mClass.val = 9 then 4 else 0

/-- The plan Rust selects for the full capacities: the primary layout with $2^3$ slots of
$2^{11}$ bits, one level with row exponent 8, and a prime sampled from the first interval,
because `MUL`'s 128-bit defect exceeds the fixed prime's bits. -/
def sampledPlan : Spec.BitzPlan :=
  ⟨.primary, 3, 11, [⟨11, 8⟩], 7, .sampled 0, 8101, none⟩

/-- The plan Rust selects for the word capacities: the same geometry with the fixed prime. -/
def fixedPlan : Spec.BitzPlan :=
  ⟨.primary, 3, 11, [⟨11, 8⟩], 7, .fixed, 8100, none⟩

/-- The full front: the sampler accepts the candidate at offset 12, $2^{118} + 25$, which is
prime, after its 71 draws. The candidates at smaller offsets have small factors or fail. -/
def fullFront : FrontShape where
  plan := sampledPlan
  capacities := fullCapacities
  sampler := ⟨12, 0⟩
  commitSamples := 0
  opening := []

/-- The fixed front over the word capacities. -/
def fixedFront : FrontShape where
  plan := fixedPlan
  capacities := wordCapacities
  sampler := ⟨0, 0⟩
  commitSamples := 0
  opening := []

/-- A synthetic front with a second level, so that it has an auxiliary commitment and opening.
Only its opening rows are checked: a bridge draw, one fold round, the samples after level 0,
the queries of level 0 and a batching draw without grind bits, and a closing round. -/
def auxiliaryFront : FrontShape :=
  { fullFront with
    plan := { sampledPlan with levels := [⟨11, 8⟩, ⟨7, 4⟩] }
    commitSamples := 2
    opening := [⟨.bridge, 2, 3⟩, ⟨.fold 0 0, 1, 4⟩, ⟨.samples 0, 2, 0⟩, ⟨.queries 0, 5, 6⟩,
      ⟨.batch 0, 2, 0⟩, ⟨.closing 0, 1, 2⟩] }

/-- A full shape: $t = 10$, $a = 8$, $b = 9$, four RAM and three program chunks of two and three
bits (so $D = 5$), a reserved M table with three record bits and two pointer digits, the GF
product with four record bits and a two-digit pointer over the ten cycle bits, a load family
with two record bits, a store family with three, a committed program, and records that grow
from one trace sheet to two. -/
def fullShape : ReplayShape where
  logT := 10
  logKRam := 8
  logKBytecode := 9
  widths := ⟨[2, 2, 2, 2], [3, 3, 3]⟩
  xgf128 := true
  zbc := false
  zicclsm := true
  m := .reserved ⟨3, [2, 2], 10, 6, 4⟩ fullFront
  gf := some ⟨4, 2⟩
  cl := none
  load := some 2
  store := some 3
  logImageWords := 4
  committed := true
  logSheets := 0
  logCommittedSheets := 1
  families := ⟨7, 4, 1⟩

/-- The full shape with the fixed front. -/
def fixedShape : ReplayShape :=
  { fullShape with m := .reserved ⟨3, [2, 2], 10, 6, 4⟩ fixedFront }

/-- The full shape with the synthetic auxiliary front. -/
def auxiliaryShape : ReplayShape :=
  { fullShape with m := .reserved ⟨3, [2, 2], 10, 6, 4⟩ auxiliaryFront }

/-- The empty-M path with one load family of two record bits, the same dimensions, and no
growth. -/
def emptyLoadShape : ReplayShape where
  logT := 10
  logKRam := 8
  logKBytecode := 9
  widths := ⟨[2, 2, 2, 2], [3, 3, 3]⟩
  xgf128 := false
  zbc := false
  zicclsm := true
  m := .empty
  gf := none
  cl := none
  load := some 2
  store := none
  logImageWords := 0
  committed := false
  logSheets := 0
  logCommittedSheets := 0
  families := ⟨0, 2, 0⟩

/-- The base path at the full shape's dimensions. -/
def plainBase : ReplayShape := baseShape 10 8 9 ⟨[2, 2, 2, 2], [3, 3, 3]⟩

/-- The base path with M configured but empty. -/
def emptyBase : ReplayShape := { plainBase with m := .empty }

/-- The base path with Zbc and no occupied CL product (configuration mask 4). -/
def zbcBase : ReplayShape := { plainBase with zbc := true }

/-- The base path with Zbc and M configured but empty. -/
def zbcEmptyBase : ReplayShape := { zbcBase with m := .empty }

/-! ### Plans and coverage rows -/

#guard decide (Spec.selectedPlan fullCapacities = some sampledPlan)
#guard decide (Spec.selectedPlan wordCapacities = some fixedPlan)
#guard fullFront.selected == 2^118 + 25
#guard fullFront.primeDraws == 71

-- A single MUL block needs no comparison, decoder or sign extension.
#guard
  let front := { fullFront with capacities := fun i => if i.val = 0 then 8 else 0 }
  let shape := { fullShape with m := .reserved ⟨3, [2, 2], 10, 6, 4⟩ front }
  front.prologueGroups.isEmpty &&
    !(shape.coverageRows.any fun row => row.site == .sparsePrologue) &&
    shape.scheduleRows == shape.coverageRows.filter CoverageRow.live

#guard !decide (Integer.HasSmallPrimeFactor fullFront.selected)
#guard [fullShape, fixedShape, auxiliaryShape, emptyLoadShape, plainBase].all fun shape =>
  decide (shape.scheduleRows = shape.coverageRows.filter CoverageRow.live)
#guard decide (auxiliaryFront.openingRows =
  [drawRow .auxiliaryBridge 2, drawRow (.auxiliaryFold 0) 1, drawRow (.auxiliarySamples 1) 2,
    drawRow (.auxiliaryQueries 0) 7 [(.auxiliaryBatch 0, 2)], drawRow .auxiliaryClosing 1])
#guard (emptyLoadShape.steps.dropWhile (· != .absorb (.outputs .value))).take 3 ==
  [.absorb (.outputs .value), .check .publicHalt, .draw (.challenges .bytecode)]
#guard !fullShape.steps.contains (.check .publicHalt)
#guard (fullShape.steps.dropWhile (· != .rounds .columns)).take 3 ==
  [.rounds .columns, .absorb .columnPartials, .check .columnEndpoint]
#guard fullShape.closure .reduction == .deferred
#guard emptyLoadShape.closure .reduction == .checked
#guard fullFront.plan.toExponentSchedule.isSome
#guard (fullShape.windowAt .bytecode).map (·.degrees) == some [2, 2, 2, 2, 2, 3, 7, 7, 7]
#guard (fullShape.squeezeAt (.productReads .gf)).map (·.coordinates) == some 1

/-! ### Site order -/

#guard fullShape.sites ==
  [.primeSampler, .fqJoint, .fqLambda, .exponentColumn, .exponentChild 0, .exponentChild 1,
    .exponentChild 2, .exponentChild 3, .combination,
    .sparsePrologue, .f2, .batching .outer, .membership, .gather, .binaryGather .gf,
    .straddleValue .load, .straddleGather .load, .straddleValue .store, .straddleGather .store,
    .link, .batching .cycles, .straddleWeights, .productReads .gf, .pointerCertificate, .output,
    .ramProtect, .batching .read, .batching .image, .staticColumns .image, .challenges .value,
    .batching .value, .challenges .bytecode, .binaryRecords .gf, .ports, .batching .bytecode,
    .staticColumns .bytecode, .challenges .reduction, .familyGammas .gf, .familyGammas .integer,
    .familyGammas .straddle, .batching .reduction, .challenges .columns, .batching .columns]

#guard emptyLoadShape.sites ==
  [.f2, .batching .outer, .straddleValue .load, .straddleGather .load, .link, .batching .cycles,
    .straddleWeights, .output, .ramProtect, .batching .read, .challenges .value, .batching .value,
    .challenges .bytecode, .ports, .batching .bytecode, .challenges .reduction,
    .familyGammas .straddle, .batching .reduction, .rho]

/-! ### Batch exits -/

#guard [Stage.outer, .slots, .cycles, .read, .image, .value, .bytecode, .reduction].all
  fun stage => (fullShape.steps.dropWhile (· != .rounds stage)).take 3 ==
    [.rounds stage, .check (.terminal stage (fullShape.closure stage)), .absorb (.outputs stage)]
#guard (fullShape.steps.dropWhile (· != .rounds .outer)).take 4 ==
  [.rounds .outer, .check (.terminal .outer .checked), .absorb (.outputs .outer), .draw .membership]

/-! ### The read window -/

#guard (fullShape.windowAt .read).map (·.degrees.sum) == some 69
#guard (emptyLoadShape.windowAt .read).map (·.degrees.sum) == some 54
#guard (fullShape.windowAt .read).map (·.degrees) ==
  some (List.replicate 3 3 ++ List.replicate 15 4)

/-! ### Native challenges and batching coefficients -/

-- keep: (b) A capacity-one reservation has dimension `some 0`. Only a load owns IncLink.
#guard [plainBase, emptyBase].all fun base =>
  let enabled := { base with zicclsm := true }
  let fits (shape : ReplayShape) (n : ℕ) :=
    shape.reduceChallenges == n &&
      (shape.squeezeAt (.challenges .reduction)).map (fun d => (d.coordinates, d.loss)) ==
        some (n, 1)
  fits base 16 && fits enabled 16 &&
    fits { enabled with load := some 2 } 18 &&
    fits { enabled with store := some 3 } 17 &&
    fits { enabled with load := some 2, store := some 3 } 18 &&
    fits { enabled with load := some 0 } 18 &&
    fits { enabled with store := some 0 } 17

#guard (fullShape.squeezeAt (.challenges .cycles)).isNone
#guard (fullShape.squeezeAt (.batching .cycles)).map (·.coordinates) == some 8
#guard (fullShape.squeezeAt (.challenges .bytecode)).map (·.coordinates) == some 25
#guard (fullShape.squeezeAt (.challenges .reduction)).map (·.coordinates) == some 19
#guard (fullShape.squeezeAt (.batching .reduction)).map (·.coordinates) == some 5
#guard (fullShape.squeezeAt (.batching .read)).map (·.coordinates) == some 3
#guard (fullShape.squeezeAt (.challenges .value)).map (·.coordinates) == some 2

/-! ### Empty M and Zbc -/

#guard (emptyBase.squeezeAt (.challenges .bytecode)).map (·.coordinates) == some 18
#guard (plainBase.squeezeAt (.challenges .bytecode)).map (·.coordinates) == some 17
#guard (zbcBase.squeezeAt (.challenges .bytecode)).map (·.coordinates) == some 18
#guard (zbcEmptyBase.squeezeAt (.challenges .bytecode)).map (·.coordinates) == some 18
#guard emptyBase.steps == (.check .noPointer : Step) :: plainBase.steps
#guard emptyBase.binaryLossSum == plainBase.binaryLossSum

/-! ### Family coefficients of the cycle reduction -/

#guard fullShape.familyGroups == [(.gf, 9, 0), (.integer, 7, 0), (.straddle, 5, 1)]
#guard (fullShape.squeezeAt (.familyGammas .straddle)).map (fun s => (s.loss, s.coordinates)) ==
  some (1, 6)
#guard (emptyLoadShape.squeezeAt (.familyGammas .straddle)).map (·.coordinates) == some 2

/-! ### The trace opening -/

#guard (fullShape.squeezeAt (.challenges .columns)).map (·.coordinates) == some 256
#guard (fullShape.squeezeAt (.batching .columns)).map (·.coordinates) == some 1
#guard (fullShape.windowAt .columns).map (·.rounds) == some 9
#guard (fullShape.squeezeAt .rho).isNone
#guard (emptyLoadShape.squeezeAt .rho).map (fun s => (s.coordinates, s.nodes.length)) ==
  some (8, 0)
#guard (emptyLoadShape.squeezeAt .sheetFold).isNone

/-! ### The front -/

#guard fullFront.equations == 4
#guard fixedShape.steps.take 39 ==
  [.check .workReservation, .draw .fqJoint, .rounds .fqOuter, .absorb .fqClaims,
    .check .fqResidual, .draw .fqLambda, .rounds .fqInner, .absorb .fqValue, .check .fqInner,
    .check .exponentTarget, .absorb .exponentPartials, .draw .exponentColumn,
    .rounds (.exponentLayer 0), .absorb (.exponentChildren 0), .check (.layerProduct 0),
    .draw (.exponentChild 0), .rounds (.exponentLayer 1), .absorb (.exponentChildren 1),
    .check (.layerProduct 1), .draw (.exponentChild 1), .rounds (.exponentLayer 2), .absorb (.exponentChildren 2),
    .check (.layerProduct 2), .draw (.exponentChild 2), .rounds (.exponentLayer 3),
    .absorb (.exponentChildren 3), .check (.layerProduct 3), .draw (.exponentChild 3),
    .absorb .leaves, .check .leafClaim,
    .check .combinationGrind, .draw .combination, .absorb .splits, .check .splitSum,
    .phase .sparsePrologue, .absorb .prologueTag, .check .prologueGrind, .check .sparseInputs,
    .draw .sparsePrologue]
#guard !fullShape.steps.contains (.check .auxiliaryTerms)
#guard (fullShape.squeezeAt .fqJoint).map (fun s => (s.loss, s.coordinates)) == some (4, 6)
#guard (fullShape.squeezeAt .fqLambda).map (·.coordinates) == some 12
#guard fixedShape.nonces.head? == some (.modulus fixedFront.selected 4)
#guard (fixedShape.nonces.take 2).map Nonce.difficulty == [some 11, some 10]
#guard (fullShape.squeezeAt .sparsePrologue).map (fun s => (s.coordinates, s.nonce,
  s.nodes.length)) == some (18, none, 0)
#guard (fullShape.nodes.filter (·.id == .draw .sparsePrologue 0)).map (binaryLoss ·.price) == [9]
#guard fullShape.nonces.contains (.binary 4)
#guard (fullShape.squeezeAt .exponentColumn).map (fun s => (s.loss, s.nonce)) ==
  some (3, some (.binary 2))
#guard (fullShape.windowAt (.exponentLayer 3)).map (·.rounds) == some 9
#guard (fullShape.squeezeAt (.exponentChild 0)).map (fun s => (s.loss, s.nonce)) ==
  some (2, some (.binary 1))
#guard (fullShape.squeezeAt .combination).map (fun s => (s.coordinates, s.nonce)) ==
  some (2, none)

/-! ### A sampled prime -/

#guard fullShape.steps.take 3 ==
  [.check .workReservation, .draw .primeSampler, .draw .fqJoint]
#guard (fullShape.squeezeAt .primeSampler).map (fun s => (s.coordinates, s.nonce,
  s.nodes.length)) == some (71, some (.projection 15), 1)
#guard fullShape.nonces.take 2 == [.projection 15, .modulus fullFront.selected 4]
#guard (fullShape.nonces.take 2).all (·.difficulty.isSome)

/-! ### Transcript boundaries -/

#guard (fullShape.steps.dropWhile (· != .draw (.straddleValue .store))).take 4 ==
  [.draw (.straddleValue .store), .check (.valueIdentity .store),
    .absorb (.straddleTerms .store), .draw (.straddleGather .store)]
#guard (fullShape.windowAt .slots).map (·.exits) == some [(6, [.slotExit, .slotMemory])]
#guard (fullShape.steps.dropWhile (· != .absorb (.productCount .gf))).take 3 ==
  [.absorb (.productCount .gf), .check (.productAdvice .gf), .draw (.productReads .gf)]

/-! ### Site prices -/

#guard (fullShape.squeezeAt .f2).map (·.loss) == some 16
#guard (fullShape.squeezeAt (.binaryGather .gf)).map (fun s => (s.loss, s.coordinates, s.nonce))
  == some (5, 9, some (.binary 3))
#guard (fullShape.squeezeAt (.straddleValue .store)).map (·.loss) == some 10
#guard (fullShape.squeezeAt (.straddleGather .load)).map (fun s => (s.loss, s.coordinates))
  == some (1, 3)
#guard (fullShape.squeezeAt (.straddleGather .store)).map (fun s => (s.loss, s.coordinates))
  == some (2, 7)
#guard (fullShape.squeezeAt (.straddleGather .store)).map (fun s => s.nodes.map (binaryLoss ·.price))
  == some [1, 1]
#guard (fullShape.squeezeAt .link).map (fun s => (s.loss, s.coordinates)) == some (4, 9)
#guard (fullShape.squeezeAt .pointerCertificate).map (fun s => (s.loss, s.coordinates, s.shared))
  == some (6, 18, [(.recordCoefficients, 7), (.columnReads, 4)])
#guard (fullShape.squeezeAt .output).map (fun s => (s.loss, s.coordinates)) == some (8, 14)
#guard (fullShape.squeezeAt .ramProtect).map (·.loss) == some 10
#guard (fullShape.squeezeAt (.binaryRecords .gf)).map (·.loss) == some 6
#guard (fullShape.squeezeAt .ports).map (·.loss) == some 7
#guard (emptyLoadShape.squeezeAt (.straddleGather .load)).map (·.loss) == some 2
#guard (emptyLoadShape.squeezeAt .ramProtect).map (·.loss) == some 1
#guard (emptyLoadShape.squeezeAt .link).map (·.loss) == some 3

/-! ### The base path -/

#guard (baseShape 3 2 4 ⟨[2], [1, 1, 1, 1]⟩).binaryLossSum == 149

end BinaryJoltQed.Piop.Ledger.Epoch1
