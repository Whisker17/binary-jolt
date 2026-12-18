use super::*;
use crate::public::routes::ROUTERS;
use binary_jolt_arith::Layout;
use jolt_protocol_traits::ids::composed::{
    ComposedOpeningId, ExternalId, VerifierChallengeId, VerifierDerivedId,
};
use jolt_protocol_traits::ids::jolt::{
    JoltChallengeId, JoltDerivedId, JoltOpeningId, JoltRelationId, JoltVirtualPolynomial,
    RamReadWriteChallenge, RamReadWritePublic,
};
use std::collections::BTreeSet;
use std::fmt::Debug;

mod ports {
    use crate::proof::{stream::Stream, ReadPortValues};
    use crate::stages::link::keccak_port::tests::key::ZeroBodyKey;
    use crate::statement::tests::fixture_header;
    use jolt_field::{One, F128};

    // keep: (e) an absent port family cannot consume an extra address
    #[test]
    fn empty_port_plan_leaves_extra_addresses_unconsumed() {
        let key = ZeroBodyKey::new();
        let empty = fixture_header()
            .checked(&key.preprocessing, &key.statement)
            .unwrap();
        let plan = empty.port_plan();
        assert!(plan.is_empty());
        let fields = plan.fields(true);
        let mut ports = ReadPortValues::default();
        assert!(ports.fits(fields));
        ports.ra.push(F128::one());
        assert!(!ports.fits(fields));
        let bytes = F128::one().to_raw().to_le_bytes();
        let mut stream = Stream::new(&bytes, 0);
        assert_eq!(stream.vector(fields.read()).unwrap(), Vec::<F128>::new());
        assert!(stream.finish().is_err());
    }
}

struct Enumerated {
    relations: [RelationId; 25],
    virtuals: Vec<VirtualPolynomial>,
    committed: Vec<CommittedPolynomial>,
    derived: Vec<DerivedId>,
    challenges: Vec<ChallengeId>,
}

fn enumerated() -> Enumerated {
    Enumerated {
        relations: enumerated_relations(),
        virtuals: enumerated_virtuals(),
        committed: enumerated_committed(),
        derived: enumerated_derived(),
        challenges: enumerated_challenges(),
    }
}

fn enumerated_relations() -> [RelationId; 25] {
    [
        RelationId::SpartanOuter,
        RelationId::RouterShort,
        RelationId::RouterCycleVariant,
        RelationId::RouterCycleShift,
        RelationId::RouterCycleMemory,
        RelationId::RouterCycleCompare,
        RelationId::RouterCycleBranch,
        RelationId::RegistersReadChecking,
        RelationId::RamReadChecking,
        RelationId::RamOutputCheck,
        RelationId::RegistersValEvaluation,
        RelationId::RamValEvaluation,
        RelationId::BytecodeReadAddress,
        RelationId::BytecodeReadCycle,
        RelationId::RamRaProduct,
        RelationId::BitsReduction,
        RelationId::ImageInitEval,
        RelationId::LinkCycleInc,
        RelationId::LinkCycleGf,
        RelationId::LinkCycleCl,
        RelationId::LinkCycleKeccak,
        RelationId::ChunkMirror,
        RelationId::BitzBridge,
        RelationId::RegistersReadReflected,
        RelationId::RegistersValReflected,
    ]
}

const ENUMERATED_ROUTERS: [Router; 5] = [
    Router::Variant,
    Router::Shift,
    Router::Memory,
    Router::Compare,
    Router::Branch,
];

fn enumerated_virtuals() -> Vec<VirtualPolynomial> {
    let mut virtuals = vec![
        VirtualPolynomial::Az,
        VirtualPolynomial::Bz,
        VirtualPolynomial::Cz,
        VirtualPolynomial::Rs1Value,
        VirtualPolynomial::Rs2Value,
        VirtualPolynomial::RdPreValue,
        VirtualPolynomial::Rs1HiValue,
        VirtualPolynomial::Rs2HiValue,
        VirtualPolynomial::RdHiPreValue,
        VirtualPolynomial::RamReadValue,
        VirtualPolynomial::NextPC,
        VirtualPolynomial::PC,
        VirtualPolynomial::Imm,
        VirtualPolynomial::FallThroughPC,
        VirtualPolynomial::PCPlusImm,
        VirtualPolynomial::Variant,
        VirtualPolynomial::ShiftKind,
        VirtualPolynomial::AccessKind,
        VirtualPolynomial::KeyKind,
        VirtualPolynomial::Branch,
        VirtualPolynomial::Store,
        VirtualPolynomial::Rs1Ra,
        VirtualPolynomial::Rs2Ra,
        VirtualPolynomial::RdWa,
        VirtualPolynomial::RegistersVal,
        VirtualPolynomial::RamVal,
        VirtualPolynomial::RamFinal,
        VirtualPolynomial::RamRa,
        VirtualPolynomial::BytecodeAddressClaim,
        VirtualPolynomial::RamInitialImage,
        VirtualPolynomial::Exit,
        VirtualPolynomial::Capture,
        VirtualPolynomial::RamAddress,
        VirtualPolynomial::Advice,
    ];
    virtuals.extend((0..4).map(VirtualPolynomial::LinkWeight));
    virtuals.push(VirtualPolynomial::Tag);
    virtuals.extend([VirtualPolynomial::LinkCount, VirtualPolynomial::LinkTable]);
    virtuals.extend((0..2).map(VirtualPolynomial::StraddleCount));
    virtuals.extend(
        ENUMERATED_ROUTERS
            .into_iter()
            .map(VirtualPolynomial::RouterFold),
    );
    virtuals.extend((0..12).map(VirtualPolynomial::BytecodeRaChunk));
    virtuals.extend((0..16).map(VirtualPolynomial::RamRaChunk));
    virtuals.extend((0..26).map(VirtualPolynomial::MirrorChunk));
    virtuals.extend((0..26).map(VirtualPolynomial::MirrorFlip));
    virtuals
}

fn enumerated_committed() -> Vec<CommittedPolynomial> {
    let mut committed = vec![
        CommittedPolynomial::VariantBits,
        CommittedPolynomial::PosRa0,
        CommittedPolynomial::PosRa1,
        CommittedPolynomial::ShouldBranch,
        CommittedPolynomial::Inc,
        CommittedPolynomial::BridgeColumns,
    ];
    committed.extend((0..512).map(CommittedPolynomial::Column));
    committed
}

fn enumerated_derived() -> Vec<DerivedId> {
    let mut derived = vec![
        DerivedId::RegistersReadChecking(ReadCheckingDerived::EqCycle),
        DerivedId::RegistersReadChecking(ReadCheckingDerived::Rs1Domain),
        DerivedId::RamReadChecking(ReadCheckingDerived::EqCycle),
        DerivedId::RamOutputCheck(OutputCheckDerived::EqTau),
        DerivedId::RamOutputCheck(OutputCheckDerived::IoMask),
        DerivedId::RamOutputCheck(OutputCheckDerived::ValIo),
        DerivedId::RegistersValEvaluation(ValEvaluationDerived::Lt),
        DerivedId::RegistersValEvaluation(ValEvaluationDerived::RegistersInitial),
        DerivedId::RegistersValEvaluation(ValEvaluationDerived::RegistersFinal),
        DerivedId::RamValEvaluation(RamValEvaluationDerived::Lt),
        DerivedId::RamValEvaluation(RamValEvaluationDerived::RamInitialInput),
        DerivedId::RamValEvaluation(RamValEvaluationDerived::RamInitialSnapshot),
        DerivedId::RamValEvaluation(RamValEvaluationDerived::RamFinalSnapshot),
        DerivedId::RamValEvaluation(RamValEvaluationDerived::ProtectionWeight),
        DerivedId::RamValEvaluation(RamValEvaluationDerived::EqReadCycle),
        DerivedId::BytecodeReadAddress(BytecodeAddressDerived::EntryPc),
        DerivedId::BytecodeReadAddress(BytecodeAddressDerived::FinalPc),
        DerivedId::BytecodeReadAddress(BytecodeAddressDerived::EqFinal),
        DerivedId::BytecodeReadAddress(BytecodeAddressDerived::StraddleFold),
        DerivedId::RamRaProduct(RamRaProductDerived::EqRead),
        DerivedId::RamRaProduct(RamRaProductDerived::EqVal),
        DerivedId::SpartanOuter(OuterDerived::EqTau),
    ];
    derived.extend((1..=95).map(|weight| {
        DerivedId::BytecodeReadAddress(BytecodeAddressDerived::HaltCoefficient(weight))
    }));
    derived.push(DerivedId::ImageInitEval(ImageInitDerived::ShiftEq));
    derived.extend(
        [ChunkMirrorDerived::MirrorInput, ChunkMirrorDerived::EqCycle]
            .into_iter()
            .chain((0..26).map(ChunkMirrorDerived::MirrorWeight))
            .map(DerivedId::ChunkMirror),
    );
    for flavour in 0..3 {
        derived.push(DerivedId::LinkCycleGf(LinkDerived::Code(flavour)));
        derived.push(DerivedId::LinkCycleCl(LinkDerived::Code(flavour)));
    }
    derived.extend(
        [
            ReadCheckingDerived::PortTargets,
            ReadCheckingDerived::PortProtect,
        ]
        .map(DerivedId::RamReadChecking),
    );
    derived.push(DerivedId::RouterShort(RouterShortDerived::ControlOne));
    derived.extend((0..256).map(|i| DerivedId::ImageInitEval(ImageInitDerived::WordWeight(i))));
    for router in ENUMERATED_ROUTERS {
        derived.push(DerivedId::RouterShort(RouterShortDerived::RouteWeight(
            router,
        )));
        for term in [RouterCycleDerived::EqCycle, RouterCycleDerived::OneWeight]
            .into_iter()
            .chain((0..8).map(RouterCycleDerived::WordWeight))
        {
            derived.push(DerivedId::RouterCycle(router, term));
        }
    }
    derived.extend((0..2).map(|family| {
        DerivedId::RouterCycle(Router::Variant, RouterCycleDerived::CountWeight(family))
    }));
    for weight in [
        CycleWeight::Router,
        CycleWeight::Read,
        CycleWeight::Val,
        CycleWeight::Entry,
        CycleWeight::Next,
    ] {
        derived.push(DerivedId::BytecodeReadCycle(
            BytecodeCycleDerived::BytecodeFold(weight),
        ));
        derived.push(DerivedId::BytecodeReadCycle(BytecodeCycleDerived::Weight(
            weight,
        )));
    }
    derived.extend(
        [
            BytecodeCycleDerived::CaptureFold,
            BytecodeCycleDerived::CaptureWeight,
            BytecodeCycleDerived::AddressFold,
            BytecodeCycleDerived::AddressWeight,
        ]
        .map(DerivedId::BytecodeReadCycle),
    );
    derived.extend((0..2).map(|i| DerivedId::BitsReduction(BitsReductionDerived::PosZero(i))));
    derived
        .extend((0..512).map(|i| DerivedId::BitsReduction(BitsReductionDerived::ColumnWeight(i))));
    derived.push(DerivedId::BitsReduction(
        BitsReductionDerived::StraddleColumns,
    ));
    derived
}

fn enumerated_challenges() -> Vec<ChallengeId> {
    let mut challenges = vec![
        ChallengeId::RouterShort(RouterShortChallenge::LaneA),
        ChallengeId::RouterShort(RouterShortChallenge::LaneB),
        ChallengeId::RegistersReadChecking(RegistersReadChallenge::Rs1),
        ChallengeId::RegistersReadChecking(RegistersReadChallenge::Rs2),
        ChallengeId::RegistersReadChecking(RegistersReadChallenge::Rd),
        ChallengeId::RegistersReadChecking(RegistersReadChallenge::Rs1Hi),
        ChallengeId::RegistersReadChecking(RegistersReadChallenge::Rs2Hi),
        ChallengeId::RegistersReadChecking(RegistersReadChallenge::RdHi),
        ChallengeId::RegistersValEvaluation(RegistersValChallenge::Val),
        ChallengeId::RegistersValEvaluation(RegistersValChallenge::Final),
        ChallengeId::RamValEvaluation(RamValChallenge::Val),
        ChallengeId::RamValEvaluation(RamValChallenge::Final),
        ChallengeId::BytecodeReadAddress(BytecodeChallenge::Imm),
        ChallengeId::BytecodeReadAddress(BytecodeChallenge::FallThroughPC),
        ChallengeId::BytecodeReadAddress(BytecodeChallenge::PCPlusImm),
        ChallengeId::BytecodeReadAddress(BytecodeChallenge::PC),
        ChallengeId::BytecodeReadAddress(BytecodeChallenge::Variant),
        ChallengeId::BytecodeReadAddress(BytecodeChallenge::ShiftKind),
        ChallengeId::BytecodeReadAddress(BytecodeChallenge::AccessKind),
        ChallengeId::BytecodeReadAddress(BytecodeChallenge::KeyKind),
        ChallengeId::BytecodeReadAddress(BytecodeChallenge::Branch),
        ChallengeId::BytecodeReadAddress(BytecodeChallenge::Rs1Ra),
        ChallengeId::BytecodeReadAddress(BytecodeChallenge::Rs2Ra),
        ChallengeId::BytecodeReadAddress(BytecodeChallenge::RdWaRead),
        ChallengeId::BytecodeReadAddress(BytecodeChallenge::RdWaWrite),
        ChallengeId::BytecodeReadAddress(BytecodeChallenge::Store),
        ChallengeId::BytecodeReadAddress(BytecodeChallenge::Entry),
        ChallengeId::BytecodeReadAddress(BytecodeChallenge::Next),
        ChallengeId::BytecodeReadAddress(BytecodeChallenge::Kappa),
        ChallengeId::BytecodeReadAddress(BytecodeChallenge::Capture),
        ChallengeId::RamRaProduct(RamRaChallenge::Read),
        ChallengeId::RamRaProduct(RamRaChallenge::Val),
        ChallengeId::BitsReduction(BitsReductionChallenge::VariantBits),
        ChallengeId::BitsReduction(BitsReductionChallenge::PosRa0),
        ChallengeId::BitsReduction(BitsReductionChallenge::PosRa1),
        ChallengeId::BitsReduction(BitsReductionChallenge::ShouldBranch),
        ChallengeId::BitsReduction(BitsReductionChallenge::Inc),
        ChallengeId::BitsReduction(BitsReductionChallenge::IncLink),
        ChallengeId::BitsReduction(BitsReductionChallenge::Bridge),
    ];
    for link in [
        LinkChallenge::Rs1,
        LinkChallenge::Rs2,
        LinkChallenge::Out,
        LinkChallenge::Lane,
        LinkChallenge::Code,
    ] {
        challenges.push(ChallengeId::LinkCycleGf(link));
        challenges.push(ChallengeId::LinkCycleCl(link));
    }
    challenges.extend(
        [LinkChallenge::A1, LinkChallenge::B1, LinkChallenge::E].map(ChallengeId::LinkCycleGf),
    );
    challenges.extend((0..12).map(ChallengeId::LinkCycleKeccak));
    challenges.extend(
        (17..64).map(|tag| ChallengeId::BytecodeReadAddress(BytecodeChallenge::Consumer(tag))),
    );
    challenges
}

fn openings(enumerated: &Enumerated, relation: RelationId) -> Vec<OpeningId> {
    enumerated
        .virtuals
        .iter()
        .copied()
        .map(|p| OpeningId::virtual_polynomial(p, relation))
        .chain(
            enumerated
                .committed
                .iter()
                .copied()
                .map(|p| OpeningId::committed(p, relation)),
        )
        .chain(
            (0..256)
                .map(StaticPolynomial::BytecodeColumn)
                .chain((0..256).map(StaticPolynomial::ImageColumn))
                .filter(|polynomial| {
                    matches!(
                        (relation, polynomial),
                        (
                            RelationId::BytecodeReadAddress,
                            StaticPolynomial::BytecodeColumn(_)
                        ) | (RelationId::ImageInitEval, StaticPolynomial::ImageColumn(_))
                    )
                })
                .map(|p| OpeningId::static_polynomial(p, relation)),
        )
        .collect()
}

// keep: (c) injective composite IDs across supported layouts
#[test]
fn identifiers_round_trip_without_collisions_at_all_layouts() {
    let enumerated = enumerated();
    for (b, a) in [(4, 5), (8, 10), (20, 20), (20, 27)] {
        let layout = Layout::new(b, a, 0).unwrap();
        assert!(layout.used_columns() <= 256);
        let mut indices = BTreeSet::new();
        for &relation in &enumerated.relations {
            for id in openings(&enumerated, relation) {
                let composite = ComposedOpeningId::from(id);
                assert_eq!(OpeningId::try_from(composite), Ok(id));
                assert!(indices.insert(composite));
            }
        }
        let mut indices = BTreeSet::new();
        for id in &enumerated.derived {
            let composite = VerifierDerivedId::from(*id);
            assert_eq!(DerivedId::try_from(composite), Ok(*id));
            assert!(indices.insert(composite));
        }
        let mut indices = BTreeSet::new();
        for &id in &enumerated.challenges {
            let composite = VerifierChallengeId::from(id);
            assert_eq!(ChallengeId::try_from(composite), Ok(id));
            assert!(indices.insert(composite));
        }
    }
    assert_eq!(
        ComposedOpeningId::from(OpeningId::static_polynomial(
            StaticPolynomial::BytecodeColumn(229),
            RelationId::BytecodeReadAddress
        )),
        ComposedOpeningId::External(ExternalId {
            family: FAMILY,
            index: 0xe500_020e
        })
    );
    let inc = ComposedOpeningId::from(OpeningId::committed(
        CommittedPolynomial::Inc,
        RelationId::RegistersValEvaluation,
    ));
    assert_eq!(
        inc,
        ComposedOpeningId::External(ExternalId {
            family: FAMILY,
            index: 0x5_010c
        })
    );
    let column = ComposedOpeningId::from(OpeningId::committed(
        CommittedPolynomial::Column(64),
        RelationId::BitsReduction,
    ));
    assert_eq!(
        column,
        ComposedOpeningId::External(ExternalId {
            family: FAMILY,
            index: 0x4006_0111
        })
    );
}

// keep: (e) Keccak ID decoders reject malformed components
#[test]
fn keccak_identifiers_are_append_only_and_reject_each_malformed_component() {
    for (polynomial, tag, payload) in [
        (VirtualPolynomial::Tag, 0x27, 0),
        (VirtualPolynomial::LinkWeight(3), 0x23, 0x03),
    ] {
        let opening = OpeningId::virtual_polynomial(polynomial, RelationId::LinkCycleKeccak);
        let composite = ComposedOpeningId::External(ExternalId {
            family: FAMILY,
            index: 0x19 | tag << 16 | payload << 24,
        });
        assert_eq!(ComposedOpeningId::from(opening), composite);
        assert_eq!(OpeningId::try_from(composite), Ok(opening));
        for invalid in [
            ExternalId {
                family: "foreign-keccak",
                index: 0x19 | tag << 16 | payload << 24,
            },
            ExternalId {
                family: FAMILY,
                index: 0x1e | tag << 16 | payload << 24,
            },
            ExternalId {
                family: FAMILY,
                index: 0x19 | 0x03 << 8 | tag << 16 | payload << 24,
            },
            ExternalId {
                family: FAMILY,
                index: 0x19 | 0xff << 16,
            },
            ExternalId {
                family: FAMILY,
                index: 0x19 | tag << 16 | (if tag == 0x23 { 0x04 } else { 0x01 }) << 24,
            },
        ] {
            let mutated = ComposedOpeningId::External(invalid);
            assert_eq!(OpeningId::try_from(mutated), Err(mutated));
        }
    }
    for index in 0..12u8 {
        let challenge = ChallengeId::LinkCycleKeccak(index);
        let composite = VerifierChallengeId::External(ExternalId {
            family: FAMILY,
            index: 0x19 | u64::from(index) << 8,
        });
        assert_eq!(VerifierChallengeId::from(challenge), composite);
        assert_eq!(ChallengeId::try_from(composite), Ok(challenge));
        for invalid in [
            ExternalId {
                family: "foreign-keccak",
                index: 0x19 | u64::from(index) << 8,
            },
            ExternalId {
                family: FAMILY,
                index: 0x1e | u64::from(index) << 8,
            },
            ExternalId {
                family: FAMILY,
                index: 0x19 | 0x0c << 8,
            },
            ExternalId {
                family: FAMILY,
                index: 0x19 | u64::from(index) << 8 | 0x01 << 16,
            },
        ] {
            let mutated = VerifierChallengeId::External(invalid);
            assert_eq!(ChallengeId::try_from(mutated), Err(mutated));
        }
    }
}

fn decodes_exactly<C, I>(
    accepted: &BTreeSet<u64>,
    fields: usize,
    external: impl Fn(ExternalId) -> C,
    decode: impl Fn(C) -> Result<I, C>,
    encode: impl Fn(I) -> C,
) where
    C: Copy + PartialEq + Debug,
{
    let field = |index: u64, at: usize| {
        let value = index >> (8 * at);
        if at + 1 < fields {
            value & 0xff
        } else {
            value
        }
    };
    let mut indices = vec![0_u64];
    for at in 0..fields {
        let bound = accepted
            .iter()
            .map(|&index| field(index, at))
            .max()
            .unwrap()
            + 1;
        indices = indices
            .into_iter()
            .flat_map(|low| (0..=bound).map(move |value| low | value << (8 * at)))
            .collect();
    }
    for index in indices {
        let composite = external(ExternalId {
            family: FAMILY,
            index,
        });
        match decode(composite) {
            Ok(id) => {
                assert!(accepted.contains(&index), "{index:#x}");
                assert_eq!(encode(id), composite);
            }
            Err(rejected) => {
                assert!(!accepted.contains(&index), "{index:#x}");
                assert_eq!(rejected, composite);
            }
        }
    }
}

// keep: (e) proof ID decoders reject out-of-domain tag and payload combinations
#[test]
fn identifier_decoders_enforce_every_syntactic_domain() {
    let enumerated = enumerated();
    let openings: BTreeSet<u64> = enumerated
        .relations
        .iter()
        .flat_map(|&relation| openings(&enumerated, relation))
        .filter_map(|id| match ComposedOpeningId::from(id) {
            ComposedOpeningId::External(external) => Some(external.index),
            ComposedOpeningId::Jolt(_) | ComposedOpeningId::FieldInline(_) => None,
        })
        .collect();
    decodes_exactly(
        &openings,
        4,
        ComposedOpeningId::External,
        |id| match id {
            // Port share tags accept every u16 payload; see the port opening test below.
            ComposedOpeningId::External(external)
                if external.index & 0xff00 == 0
                    && matches!((external.index >> 16) & 255, 43 | 44) =>
            {
                Err(id)
            }
            ComposedOpeningId::Jolt(_)
            | ComposedOpeningId::FieldInline(_)
            | ComposedOpeningId::External(_) => OpeningId::try_from(id),
        },
        ComposedOpeningId::from,
    );
    let derived: BTreeSet<u64> = enumerated
        .derived
        .iter()
        .filter_map(|&id| match VerifierDerivedId::from(id) {
            VerifierDerivedId::External(external) => Some(external.index),
            VerifierDerivedId::Jolt(_) | VerifierDerivedId::FieldInline(_) => None,
        })
        .collect();
    decodes_exactly(
        &derived,
        3,
        VerifierDerivedId::External,
        DerivedId::try_from,
        VerifierDerivedId::from,
    );
    let challenges: BTreeSet<u64> = enumerated
        .challenges
        .iter()
        .filter_map(|&id| match VerifierChallengeId::from(id) {
            VerifierChallengeId::External(external) => Some(external.index),
            VerifierChallengeId::Jolt(_) | VerifierChallengeId::FieldInline(_) => None,
        })
        .collect();
    decodes_exactly(
        &challenges,
        3,
        VerifierChallengeId::External,
        ChallengeId::try_from,
        VerifierChallengeId::from,
    );
}

// keep: (d) router opening and derived wire tags
#[test]
fn router_indices_and_wire_payloads_are_frozen() {
    let cases = [
        (Router::Variant, 0, 0x0004_0003, 0x0000_0003),
        (Router::Shift, 1, 0x0104_0003, 0x0001_0003),
        (Router::Memory, 2, 0x0204_0003, 0x0002_0003),
        (Router::Compare, 3, 0x0304_0003, 0x0003_0003),
        (Router::Branch, 4, 0x0404_0003, 0x0004_0003),
    ];
    for (router, index, opening, derived) in cases {
        assert_eq!(router.index(), index);
        // Tables built in `ROUTERS` order are indexed by `Router::index`.
        assert_eq!(ROUTERS.get(index), Some(&router));
        let fold = OpeningId::virtual_polynomial(
            VirtualPolynomial::RouterFold(router),
            RelationId::RouterShort,
        );
        assert_eq!(
            ComposedOpeningId::from(fold),
            ComposedOpeningId::External(ExternalId {
                family: FAMILY,
                index: opening,
            })
        );
        assert_eq!(
            VerifierDerivedId::from(DerivedId::RouterShort(RouterShortDerived::RouteWeight(
                router
            ))),
            VerifierDerivedId::External(ExternalId {
                family: FAMILY,
                index: derived,
            })
        );
    }
}

// keep: (e) proof ID decoders reject foreign and reserved composites
#[test]
fn identifier_decoders_preserve_foreign_and_reserved_composites() {
    let foreign = ExternalId {
        family: "another-binary-family",
        index: 0,
    };
    let opening = ComposedOpeningId::External(foreign);
    assert_eq!(OpeningId::try_from(opening), Err(opening));
    let derived = VerifierDerivedId::External(foreign);
    assert_eq!(DerivedId::try_from(derived), Err(derived));
    let challenge = VerifierChallengeId::External(foreign);
    assert_eq!(ChallengeId::try_from(challenge), Err(challenge));
    let opening = ComposedOpeningId::Jolt(JoltOpeningId::virtual_polynomial(
        JoltVirtualPolynomial::RamRa,
        JoltRelationId::RamReadWriteChecking,
    ));
    assert_eq!(OpeningId::try_from(opening), Err(opening));
    let derived = VerifierDerivedId::Jolt(JoltDerivedId::RamReadWrite(RamReadWritePublic::EqCycle));
    assert_eq!(DerivedId::try_from(derived), Err(derived));
    let challenge =
        VerifierChallengeId::Jolt(JoltChallengeId::RamReadWrite(RamReadWriteChallenge::Gamma));
    assert_eq!(ChallengeId::try_from(challenge), Err(challenge));
    for bit in 10..16 {
        let opening = ComposedOpeningId::External(ExternalId {
            family: FAMILY,
            index: 1 << bit,
        });
        assert_eq!(OpeningId::try_from(opening), Err(opening));
    }
    for bit in 16..64 {
        let challenge = VerifierChallengeId::External(ExternalId {
            family: FAMILY,
            index: 0x11 | 1 << bit,
        });
        assert_eq!(ChallengeId::try_from(challenge), Err(challenge));
    }
    let huge = ComposedOpeningId::from(OpeningId::committed(
        CommittedPolynomial::Column(usize::MAX),
        RelationId::BitsReduction,
    ));
    assert_eq!(OpeningId::try_from(huge), Err(huge));
    let huge = VerifierDerivedId::from(DerivedId::BitsReduction(
        BitsReductionDerived::ColumnWeight(usize::MAX),
    ));
    assert_eq!(DerivedId::try_from(huge), Err(huge));
}

// keep: (e) the port share openings decode at any u16 payload
#[test]
fn port_opening_ids_decode_at_any_u16_payload() {
    for relation in [RelationId::RamReadChecking, RelationId::RamValEvaluation] {
        for payload in [0, 8, usize::from(u16::MAX)] {
            for polynomial in [
                VirtualPolynomial::RamPortRa(payload),
                VirtualPolynomial::RamPortWa(payload),
            ] {
                let id = OpeningId::virtual_polynomial(polynomial, relation);
                let composite = ComposedOpeningId::from(id);
                let decoded = OpeningId::try_from(composite);
                assert_eq!(decoded, Ok(id));
            }
        }
        for tag in [43_u64, 44] {
            let composite = ComposedOpeningId::External(ExternalId {
                family: FAMILY,
                index: relation.parts().0 | tag << 16 | (u64::from(u16::MAX) + 1) << 24,
            });
            assert_eq!(OpeningId::try_from(composite), Err(composite));
        }
    }
}

// keep: (d) the port links add no identifier; the ids PR15 selects keep their wire tags
#[test]
fn port_link_ids_keep_their_wire_tags() {
    assert_eq!(RelationId::LinkCycleGf.parts(), (23, 0));
    assert_eq!(RelationId::LinkCycleCl.parts(), (24, 0));
    assert_eq!(RelationId::LinkCycleKeccak.parts(), (25, 0));
    assert_eq!(VirtualPolynomial::LinkCount.parts(), (36, 0));
    assert_eq!(BitsReductionChallenge::IncLink.parts(), (6, 0));
}

// keep: (e) the retired lane-selector ids (38, 0) and (42, 0) never decode as live openings
#[test]
fn retired_lane_selector_ids_stay_reserved() {
    for tag in [38, 42] {
        let composite = ComposedOpeningId::External(ExternalId {
            family: FAMILY,
            index: 0x19 | tag << 16,
        });
        assert_eq!(OpeningId::try_from(composite), Err(composite));
    }
}
