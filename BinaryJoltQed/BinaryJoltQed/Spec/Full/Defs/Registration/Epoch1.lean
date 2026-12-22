import BinaryJoltQed.Spec.Full.Defs.Registration
import BinaryJoltQed.Piop.Straddle.Defs.Family

/-!
# Epoch-1 record classes, descriptor keys and registrations

Epoch 1 gives every binary and crossing family public classes. The header lists one entry per
present class in wire order, and the descriptor bounds each class by its own domain. The two
orders differ: the wire order keeps the first class of each binary and crossing family at its
epoch-5 ID and appends the other classes after Xbigint, while the descriptor orders the domains by
component slot and class. Both Keccak partitions still share one domain.

The epoch-5 definitions in `Spec/Full/Defs/Registration.lean` stay in place until their
consumers switch to these.

## Main definitions

* `RecordType`, `RecordType.id`, `RecordType.ofId`, `RecordType.all`: the 68 wire types.
* `RecordType.hasCount`, `RecordType.isInteger`: count presence and the staged native filter.
* `DomainKey`, `DomainKey.position`, `domainKeys`: the 67 descriptor domains.
* `Registration`, `Registration.valid`, `Registration.route`, `nodeFields`: the descriptor.
-/

namespace BinaryJoltQed.Full.Epoch1

open Bytecode Piop.Ports

/-! ### Record types -/

/-- A record type of the epoch-1 header, with its family-local class ordinal. The wire order is
global and does not depend on the configuration. The finite ordinals exclude the classes that
Rust rejects when it computes an ID.
`crates/binary-jolt-arith/src/family/capacity/entries.rs::RecordType` -/
inductive RecordType
  /-- Fmul128, Fmacc128 and Fhorner128, in that order. -/
  | gfMultiply (op : Fin 3)
  /-- A Keccak partition: short when `sponge` is false. -/
  | keccak (sponge : Bool)
  /-- CLMUL, CLMULH and CLMULR, in that order. -/
  | carrylessMultiply (op : Fin 3)
  /-- A crossing load class, the position of its pair in `Piop.Straddle.Family.load.pairs`. -/
  | straddleLoad (pair : Fin 26)
  /-- A crossing store class, the position of its pair in `Piop.Straddle.Family.store.pairs`. -/
  | straddleStore (pair : Fin 11)
  /-- An M class by `MOpcode` index. -/
  | m (opcode : Fin 13)
  /-- An Xbigint class by flavour index. -/
  | bigint (flavour : Fin 10)
  deriving DecidableEq, Repr

/-- The global wire ID. The first class of each binary and crossing family keeps its epoch-5 ID,
and the remaining classes follow Xbigint.
`crates/binary-jolt-arith/src/family/capacity/entries.rs::RecordType::id` -/
def RecordType.id : RecordType → ℕ
  | .gfMultiply op => if op.val = 0 then 0 else 28 + op.val
  | .keccak sponge => if sponge then 2 else 1
  | .carrylessMultiply op => if op.val = 0 then 3 else 30 + op.val
  | .straddleLoad pair => if pair.val = 0 then 4 else 32 + pair.val
  | .straddleStore pair => if pair.val = 0 then 5 else 57 + pair.val
  | .m opcode => 6 + opcode.val
  | .bigint flavour => 19 + flavour.val

/-- The record type of a global ID, `none` from ID 68 on.
`crates/binary-jolt-arith/src/family/capacity/entries.rs::RecordType::from_id` -/
def RecordType.ofId (id : ℕ) : Option RecordType :=
  if id = 0 then some (.gfMultiply 0)
  else if id = 1 then some (.keccak false)
  else if id = 2 then some (.keccak true)
  else if id = 3 then some (.carrylessMultiply 0)
  else if id = 4 then some (.straddleLoad 0)
  else if id = 5 then some (.straddleStore 0)
  else if h : id < 19 then some (.m ⟨id - 6, by omega⟩)
  else if h : id < 29 then some (.bigint ⟨id - 19, by omega⟩)
  else if h : id < 31 then some (.gfMultiply ⟨id - 28, by omega⟩)
  else if h : id < 33 then some (.carrylessMultiply ⟨id - 30, by omega⟩)
  else if h : id < 58 then some (.straddleLoad ⟨id - 32, by omega⟩)
  else if h : id < 68 then some (.straddleStore ⟨id - 57, by omega⟩)
  else none

/-- The 68 record types in wire order.
`crates/binary-jolt-arith/src/family/capacity/entries.rs::RecordType::COUNT` -/
def RecordType.all : List RecordType :=
  (List.range 68).filterMap RecordType.ofId

/-- The catalogue row whose reservation includes the type.
`crates/binary-jolt-arith/src/family/capacity/entries.rs::RecordType::family` -/
def RecordType.family : RecordType → FamilyKind
  | .gfMultiply _ => .gfMultiply
  | .keccak _ => .keccak
  | .carrylessMultiply _ => .carrylessMultiply
  | .straddleLoad _ => .straddleLoad
  | .straddleStore _ => .straddleStore
  | .m _ => .integerM
  | .bigint _ => .bigint

/-- The entry carries a live count besides its capacity. Every public class does, and only the
Keccak partitions do not.
`crates/binary-jolt-arith/src/family/capacity/entries.rs::RecordType::has_count` -/
def RecordType.hasCount : RecordType → Bool
  | .keccak _ => false
  | _ => true

/-- The type belongs to M or Xbigint. The staged native block omits exactly these types. This
differs from count presence, which the binary and crossing classes also have.
`crates/binary-jolt-arith/src/family/capacity/entries.rs::RecordType::is_integer`,
`crates/binary-jolt-verifier/src/format.rs::RecordBlock::write` -/
def RecordType.isInteger : RecordType → Bool
  | .m _ => true
  | .bigint _ => true
  | _ => false

/-- The RAM port family of a record type, `none` for a type without memory ports. All classes of
a crossing family share the family's port. -/
def RecordType.portId? : RecordType → Option PortId
  | .keccak sponge => some (.keccak sponge)
  | .bigint flavour => some (.bigint flavour)
  | .straddleLoad _ => some .straddleLoad
  | .straddleStore _ => some .straddleStore
  | _ => none

/-- The access kind and byte offset of a crossing class.
`crates/binary-jolt-arith/src/family/capacity/entries.rs::RecordType::from_straddle_index`,
`crates/binary-jolt-arith/src/straddle.rs::Family::pairs` -/
def RecordType.straddlePair? : RecordType → Option Piop.Reduce.Ports.StraddlePair
  | .straddleLoad pair => Piop.Straddle.Family.load.pairs[pair.val]?
  | .straddleStore pair => Piop.Straddle.Family.store.pairs[pair.val]?
  | _ => none

/-- The record types of a family in wire order, which is the family's class order.
`crates/binary-jolt-arith/src/family/capacity/entries.rs::RecordEntries::class_tiles` -/
def familyTypes (kind : FamilyKind) : List RecordType :=
  RecordType.all.filter (·.family == kind)

/-! ### Record domains -/

/-- The key of one record domain of a descriptor. One Keccak key covers both partitions.
`crates/binary-jolt-verifier/src/admission/descriptor/mod.rs::RecordKey` -/
inductive DomainKey
  /-- An M class: component slot 3 and class `opcode`. -/
  | m (opcode : Fin 13)
  /-- An Xbigint class: component slot 3 and class `13 + flavour`. -/
  | bigint (flavour : Fin 10)
  /-- The Keccak calls: component slot 4 and class 0. -/
  | keccak
  /-- A crossing load class: component slot 5 and class `pair`. -/
  | straddleLoad (pair : Fin 26)
  /-- A crossing store class: component slot 5 and class `26 + pair`. -/
  | straddleStore (pair : Fin 11)
  /-- An Xgf128 class: component slot 6. -/
  | gfMultiply (op : Fin 3)
  /-- A Zbc class: component slot 7. -/
  | carrylessMultiply (op : Fin 3)
  deriving DecidableEq, Repr

/-- The component slot and class ID of a key.
`crates/binary-jolt-verifier/src/admission/descriptor/versions.rs::ADDONS` -/
def DomainKey.position : DomainKey → ℕ × ℕ
  | .m opcode => (3, opcode.val)
  | .bigint flavour => (3, 13 + flavour.val)
  | .keccak => (4, 0)
  | .straddleLoad pair => (5, pair.val)
  | .straddleStore pair => (5, 26 + pair.val)
  | .gfMultiply op => (6, op.val)
  | .carrylessMultiply op => (7, op.val)

/-- The record types that one domain bounds: both partitions for Keccak, short first, and
otherwise one class.
`crates/binary-jolt-verifier/src/admission/descriptor/capacity.rs::RecordKey::partitions`,
`crates/binary-jolt-verifier/src/admission/descriptor/capacity.rs::RecordKey::record_type` -/
def DomainKey.recordTypes : DomainKey → List RecordType
  | .m opcode => [.m opcode]
  | .bigint flavour => [.bigint flavour]
  | .keccak => [.keccak false, .keccak true]
  | .straddleLoad pair => [.straddleLoad pair]
  | .straddleStore pair => [.straddleStore pair]
  | .gfMultiply op => [.gfMultiply op]
  | .carrylessMultiply op => [.carrylessMultiply op]

/-- The key whose domain bounds a record type. -/
def RecordType.domainKey : RecordType → DomainKey
  | .m opcode => .m opcode
  | .bigint flavour => .bigint flavour
  | .keccak _ => .keccak
  | .straddleLoad pair => .straddleLoad pair
  | .straddleStore pair => .straddleStore pair
  | .gfMultiply op => .gfMultiply op
  | .carrylessMultiply op => .carrylessMultiply op

/-- The epoch-5 key of the same family. All classes in a family have the same catalogue domain.
`crates/binary-jolt-verifier/src/admission/descriptor/versions.rs::Component::record_domain` -/
def DomainKey.family : DomainKey → Full.DomainKey
  | .m opcode => .m opcode
  | .bigint flavour => .bigint flavour
  | .keccak => .keccak
  | .straddleLoad _ => .straddleLoad
  | .straddleStore _ => .straddleStore
  | .gfMultiply _ => .gfMultiply
  | .carrylessMultiply _ => .carrylessMultiply

/-- The 67 keys of every add-on in descriptor order: M, Xbigint, Xkeccak, Zicclsm loads then
stores, Xgf128, then Zbc.
`crates/binary-jolt-verifier/src/admission/descriptor/versions.rs::ADDONS`,
`crates/binary-jolt-verifier/src/admission/descriptor/mod.rs::MAX_RECORD_DOMAINS` -/
def DomainKey.all : List DomainKey :=
  (List.finRange 13).map DomainKey.m ++ (List.finRange 10).map DomainKey.bigint ++
    [DomainKey.keccak] ++ (List.finRange 26).map DomainKey.straddleLoad ++
    (List.finRange 11).map DomainKey.straddleStore ++ (List.finRange 3).map DomainKey.gfMultiply ++
    (List.finRange 3).map DomainKey.carrylessMultiply

/-- The record keys of a configuration in descriptor order: the keys of its enabled add-ons.
`crates/binary-jolt-verifier/src/admission/descriptor/mod.rs::record_keys` -/
def domainKeys (cfg : Configuration) : List DomainKey :=
  DomainKey.all.filter fun key => key.family.recordTypes.all (·.family.enabled cfg)

/-! ### Descriptor fields -/

/-- An epoch-1 registration descriptor. It has the epoch-5 fields, with one record domain per key
of `domainKeys configuration`. The format epoch is always 1 and has no field.
`crates/binary-jolt-verifier/src/admission/descriptor/mod.rs::DescriptorFields` -/
structure Registration where
  /-- The hash suite of the transcript and the digests. -/
  hashSuite : HashSuite
  /-- The commitment backend: 1 for WHIR. Backend 2 exists only in tests. -/
  commitmentBackend : ℕ
  /-- The WHIR trace parameter set. -/
  parameterSet : ℕ
  /-- The configuration: the instruction extensions the program may use. -/
  configuration : Configuration
  /-- The one program mode of the row. -/
  programMode : ProgramMode
  /-- The exponent masks. -/
  sizes : SizeMasks
  /-- The record domain of each key. -/
  domain : DomainKey → RecordDomain
  /-- The native layout limits. -/
  nativePolicy : NativePolicy
  /-- The resource caps. -/
  caps : ResourceCaps
  /-- The statement caps. -/
  statementCaps : StatementCaps
  /-- The continuation scope. -/
  continuationScope : ContinuationScope

/-- The row accepts the record roles of continuation chunks.
`crates/binary-jolt-verifier/src/admission/descriptor/route.rs::DescriptorFields::permits_chunk_roles` -/
def Registration.permitsChunkRoles (r : Registration) : Bool :=
  match r.continuationScope with
  | .advised => true
  | .singleOnly => r.configuration.m || r.configuration.xbigint
  | .singleAdvised => false

/-- The WHIR parameter set is 1, or the backend is WHIR and the set is the registered set 5.
`crates/binary-jolt-verifier/src/admission/descriptor/mod.rs::supported_set` -/
def Registration.supportedSet (r : Registration) : Bool :=
  r.parameterSet == 1 || (r.commitmentBackend == 1 && r.parameterSet == registeredSet)

/-- One record domain passes the descriptor checks. Crossing classes have the trace ceiling.
`crates/binary-jolt-verifier/src/admission/descriptor/mod.rs::RegistrationDescriptor::check_parameters` -/
def Registration.domainValid (r : Registration) (key : DomainKey) : Bool :=
  let d := r.domain key
  d.keyLogRowsMax ≤ (if key.family.isStraddle then logTMax else 32) &&
    d.presentLogRows == exponentMask 0 d.keyLogRowsMax &&
    (!r.permitsChunkRoles || d.allowAbsent) &&
    0 < d.maxRealRecords &&
    d.maxRealRecords ≤ 2 ^ d.keyLogRowsMax

/-- The native policy is within the implementation limit of the row.
`crates/binary-jolt-verifier/src/admission/descriptor/mod.rs::RegistrationDescriptor::check_parameters` -/
def Registration.nativeValid (r : Registration) : Bool :=
  match NativePolicy.implementationLimit r.configuration r.sizes with
  | none => false
  | some limit =>
    let policy := r.nativePolicy
    1 ≤ policy.digitWidthMax && policy.digitWidthMax ≤ limit.digitWidthMax &&
      1 ≤ policy.digitCountMax && policy.digitCountMax ≤ limit.digitCountMax &&
      isPow2 policy.nativeSheetsMax && policy.nativeSheetsMax ≤ limit.nativeSheetsMax

/-- How the record domains compare with the catalogue domains of the largest trace.
`crates/binary-jolt-verifier/src/admission/descriptor/route.rs::DescriptorFields::record_form` -/
def Registration.recordForm (r : Registration) : RecordForm :=
  let keys := domainKeys r.configuration
  if keys.isEmpty then
    .empty
  else if r.sizes.traceBits = 0 then
    .declared
  else
    let traceMax := Nat.log2 r.sizes.traceBits
    if keys.all fun key =>
        Full.recordDomain key.family traceMax == some (r.domain key) then
      .exact
    else
      .declared

/-- `DescriptorFields::classify_route`. `none` rejects the descriptor.
`crates/binary-jolt-verifier/src/admission/descriptor/route.rs::DescriptorFields::classify_route` -/
def Registration.route (r : Registration) : Option Route :=
  match r.continuationScope with
  | .singleOnly => some .single
  | .advised =>
    if r.programMode = .committed ∧ r.configuration.zicclsm = true ∧ r.recordForm = .exact then
      some .advisedChunks
    else
      none
  | .singleAdvised =>
    if r.programMode ≠ .committed then
      none
    else if r.configuration.xbigint = true ∧ r.recordForm = .exact then
      some .advisedSingle
    else
      some .singleAdvice

/-- The route admits one execution with untrusted advice.
`crates/binary-jolt-verifier/src/admission/descriptor/route.rs::RegistrationDescriptor::supports_single_advice` -/
def Registration.supportsSingleAdvice (r : Registration) : Bool :=
  match r.route with
  | some .advisedChunks => true
  | some .advisedSingle => true
  | some .singleAdvice => true
  | some .single => r.programMode == .committed && r.configuration.xbigint
  | none => false

/-- The route requires a proof to carry advice.
`crates/binary-jolt-verifier/src/admission/descriptor/route.rs::RegistrationDescriptor::requires_advice_envelope` -/
def Registration.requiresAdvice (r : Registration) : Bool :=
  r.route == some .advisedChunks || r.route == some .advisedSingle

/-- The route is the Node route `AdvisedSingle`.
`crates/binary-jolt-verifier/src/admission/descriptor/route.rs::RegistrationDescriptor::is_advised_single` -/
def Registration.isAdvisedSingle (r : Registration) : Bool :=
  r.route == some .advisedSingle

/-- The parameter checks of `RegistrationDescriptor::new` on an epoch-1 descriptor.
`crates/binary-jolt-verifier/src/admission/descriptor/mod.rs::RegistrationDescriptor::new`,
`crates/binary-jolt-verifier/src/admission/descriptor/mod.rs::RegistrationDescriptor::check_parameters` -/
def Registration.valid (r : Registration) : Bool :=
  r.commitmentBackend == 1 &&
    r.supportedSet &&
    r.statementCaps.valid &&
    r.sizes.valid &&
    (domainKeys r.configuration).all r.domainValid &&
    r.nativeValid &&
    r.caps.valid &&
    r.route.isSome

/-- The descriptor passes `RegistrationDescriptor::new`. -/
def Registration.Valid (r : Registration) : Prop :=
  r.valid = true

/-- The Node row in epoch 1: the epoch-5 Node fields, with the catalogue domain of trace exponent
26 at every class key.
`crates/binary-jolt-verifier/src/admission/descriptor/rows.rs::node`,
`crates/binary-jolt-verifier/src/admission/descriptor/rows.rs::fields` -/
def nodeFields : Registration where
  hashSuite := .sha3_256
  commitmentBackend := 1
  parameterSet := registeredSet
  configuration := nodeConfiguration
  programMode := .committed
  sizes := nodeSizes
  domain key := (Full.recordDomain key.family nodeTraceMax).get
    (by cases key <;> rfl)
  nativePolicy := { digitWidthMax := 5, digitCountMax := maxChunks, nativeSheetsMax := 1 }
  caps :=
    { tiles := maxCompilationTiles
      expandedCoefficients := maxCoefficientEntries
      pointerReadEntries := maxPointerReadEntries }
  statementCaps := StatementCaps.node
  continuationScope := .singleAdvised

end BinaryJoltQed.Full.Epoch1
