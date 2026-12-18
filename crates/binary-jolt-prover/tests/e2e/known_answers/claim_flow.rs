//! Canonical claim identifiers, aliases and terminal projections across all eight batches.

use super::labels::BATCHES;
use binary_jolt_arith::Layout;
use binary_jolt_verifier::{
    claims::{
        image_init::ImageInitEvalSymbolic, router_short_lane::RouterShortLaneSymbolic,
        spartan_outer::SpartanOuterSymbolic,
    },
    ids::{
        CommittedPolynomial, OpeningId, PolynomialId, RelationId, StaticPolynomial,
        VirtualPolynomial,
    },
    stages::{
        memory::bytecode::{BytecodeReadAddress, MemoryBytecodeBatchSumchecks},
        memory::image::ImageInitEval,
        memory::read::{
            MemoryReadBatchSumchecks, RamOutputCheck, RamReadChecking, RegistersReadChecking,
        },
        memory::value::{MemoryValueBatchSumchecks, RamValEvaluation, RegistersValEvaluation},
        reduce::cycles::{
            BitsReduction, BytecodeReadCycle, ChunkMirror, RamRaProduct, ReduceCyclesBatchSumchecks,
        },
        router::cycles::{
            RouterCycleBranch, RouterCycleCompare, RouterCycleMemory, RouterCycleShift,
            RouterCycleVariant, RouterCyclesBatchSumchecks,
        },
        router::slots::RouterShortLane,
        spartan::lane::{SpartanOuter, LANE_ROW_VARIABLES},
    },
};
use jolt_field::{Zero, F128};
use jolt_protocol_traits::claims::{InputClaims, OutputClaims};
use jolt_protocol_traits::expr::SymbolicSumcheck;
use jolt_verifier::stages::relations::{
    ConcreteSumcheck, SumcheckInputClaims, SumcheckOutputClaims,
};
use std::collections::{BTreeMap, BTreeSet};
use std::fmt::Write;

struct Member {
    relation: RelationId,
    inputs: Vec<OpeningId>,
    outputs: Vec<OpeningId>,
    aliases: Vec<(OpeningId, OpeningId)>,
}
fn member<R>(symbolic: &R::Symbolic, wire_outputs: BTreeSet<OpeningId>) -> Member
where
    R: ConcreteSumcheck<F128>,
    R::Symbolic: SymbolicSumcheck<RelationId = RelationId, OpeningId = OpeningId>,
    SumcheckInputClaims<F128, R>: Default + InputClaims<F128, OpeningId>,
    SumcheckOutputClaims<F128, R>: OutputClaims<F128, OpeningId>,
{
    let mut expected = symbolic.expected_output_openings::<F128>();
    expected.extend(wire_outputs);
    expected.extend(
        R::aliased_output_openings()
            .into_iter()
            .map(|(alias, _)| alias),
    );
    let outputs = SumcheckOutputClaims::<F128, R>::from_opening_values(|id| {
        expected.contains(id).then(F128::zero)
    })
    .unwrap();
    Member {
        relation: R::Symbolic::id(),
        inputs: SumcheckInputClaims::<F128, R>::default().canonical_order(),
        outputs: outputs.canonical_order(),
        aliases: R::aliased_output_openings(),
    }
}
macro_rules! snapshot {
    ($function:ident, batch=$batch:ident,label=$label:literal,aggregates={$($aggregates:tt)*},shape=$shape:ident,
     members=[$({name:$field:ident,relation:$relation:ident,presence:$presence:ident},)+]) => {
        fn $function(batch:&$batch<F128>)->Vec<Member> {
            [$(snapshot!(@member batch, $field, $relation, $presence)),+].into_iter().flatten().collect()
        }
    };
    (@member $batch:ident, $field:ident, $relation:ident, required) => {
        Some(member::<$relation<F128>>($batch.$field.symbolic(), $batch.$field.wire_output_openings()))
    };
    (@member $batch:ident, $field:ident, $relation:ident, optional) => {
        $batch.$field.as_ref().map(|present| member::<$relation<F128>>(present.symbolic(), present.wire_output_openings()))
    };
}
binary_jolt_verifier::router_cycles_batch_sumchecks_members!(snapshot router_cycles,);
binary_jolt_verifier::memory_read_batch_sumchecks_members!(snapshot memory_read,);
binary_jolt_verifier::memory_value_batch_sumchecks_members!(snapshot memory_value,);
binary_jolt_verifier::memory_bytecode_batch_sumchecks_members!(snapshot memory_bytecode,);
binary_jolt_verifier::reduce_cycles_batch_sumchecks_members!(snapshot reduce_cycles,);

fn is_projection(id: &OpeningId) -> bool {
    matches!(
        id.polynomial,
        PolynomialId::Virtual(
            VirtualPolynomial::BytecodeRaChunk(_)
                | VirtualPolynomial::RamRaChunk(_)
                | VirtualPolynomial::MirrorChunk(_)
                | VirtualPolynomial::MirrorFlip(_)
        )
    )
}
fn is_column(id: &OpeningId) -> bool {
    matches!(
        id.polynomial,
        PolynomialId::Committed(CommittedPolynomial::Column(_))
    )
}

const FLOW: &str = "\
spartan.outer SpartanOuter.V:Az -> RouterShort
spartan.outer SpartanOuter.V:Bz -> RouterShort
spartan.outer SpartanOuter.V:Cz -> RouterShort
router.slots RouterShort.V:RouterFold(Variant) -> RouterCycleVariant
router.slots RouterShort.V:RouterFold(Shift) -> RouterCycleShift
router.slots RouterShort.V:RouterFold(Memory) -> RouterCycleMemory
router.slots RouterShort.V:RouterFold(Compare) -> RouterCycleCompare
router.slots RouterShort.V:RouterFold(Branch) -> RouterCycleBranch
router.cycles RouterCycleVariant.V:Rs1Value -> RegistersReadChecking
router.cycles RouterCycleVariant.V:Rs2Value -> RegistersReadChecking
router.cycles RouterCycleVariant.V:RdPreValue -> RegistersReadChecking
router.cycles RouterCycleVariant.V:Imm -> BytecodeReadAddress
router.cycles RouterCycleVariant.V:FallThroughPC -> BytecodeReadAddress
router.cycles RouterCycleVariant.V:PCPlusImm -> BytecodeReadAddress
router.cycles RouterCycleVariant.V:PC -> BytecodeReadAddress
router.cycles RouterCycleVariant.V:NextPC -> BytecodeReadAddress
router.cycles RouterCycleVariant.C:VariantBits -> BitsReduction
router.cycles RouterCycleVariant.V:Variant -> BytecodeReadAddress
router.cycles RouterCycleShift.V:ShiftKind -> BytecodeReadAddress
router.cycles RouterCycleShift.C:PosRa0 -> BitsReduction
router.cycles RouterCycleShift.C:PosRa1 -> BitsReduction
router.cycles RouterCycleMemory.V:RamReadValue -> RamReadChecking
router.cycles RouterCycleMemory.V:AccessKind -> BytecodeReadAddress
router.cycles RouterCycleCompare.V:KeyKind -> BytecodeReadAddress
router.cycles RouterCycleBranch.V:Branch -> BytecodeReadAddress
router.cycles RouterCycleBranch.C:ShouldBranch -> BitsReduction
memory.read RegistersReadChecking.V:Rs1Ra -> BytecodeReadAddress
memory.read RegistersReadChecking.V:Rs2Ra -> BytecodeReadAddress
memory.read RegistersReadChecking.V:RdWa -> BytecodeReadAddress
memory.read RegistersReadChecking.V:RegistersVal -> RegistersValEvaluation
memory.read RamReadChecking.V:RamRa -> RamRaProduct
memory.read RamReadChecking.V:RamVal -> RamValEvaluation
memory.read RamOutputCheck.V:RamFinal -> RamValEvaluation
memory.image ImageInitEval.V:RamInitialImage -> RamValEvaluation
memory.value RegistersValEvaluation.V:RdWa -> BytecodeReadAddress
memory.value RegistersValEvaluation.V:Store -> BytecodeReadAddress
memory.value RegistersValEvaluation.C:Inc -> BitsReduction
memory.value RamValEvaluation.V:RamRa -> RamRaProduct
memory.bytecode BytecodeReadAddress.V:BytecodeAddressClaim -> BytecodeReadCycle
memory.image ImageInitEval.S:ImageColumn(0..256) -> StaticOpening
memory.bytecode BytecodeReadAddress.S:BytecodeColumn(0..256) -> StaticOpening
reduce.cycles BitsReduction.C:Column(0..256) -> Opening
";

// keep: (c) every opening is produced once and consumed by the cell the protocol table names
#[test]
fn canonical_claim_flow_is_the_protocol_table_at_two_layouts() {
    for (b, a) in [(20, 20), (20, 23)] {
        let layout = Layout::new(b, a, 0).unwrap();
        let batches = [
            vec![member::<SpartanOuter<F128>>(
                &SpartanOuterSymbolic::new(LANE_ROW_VARIABLES + 22),
                BTreeSet::new(),
            )],
            vec![member::<RouterShortLane<F128>>(
                &RouterShortLaneSymbolic::new(()),
                BTreeSet::new(),
            )],
            router_cycles(&RouterCyclesBatchSumchecks::for_geometry(22, &layout).unwrap()),
            memory_read(&MemoryReadBatchSumchecks::<F128>::for_geometry(22, &layout).unwrap()),
            vec![member::<ImageInitEval<F128>>(
                &ImageInitEvalSymbolic::new(20),
                BTreeSet::new(),
            )],
            memory_value(&MemoryValueBatchSumchecks::<F128>::for_geometry(22, &layout).unwrap()),
            memory_bytecode(
                &MemoryBytecodeBatchSumchecks::<F128>::for_geometry(22, &layout).unwrap(),
            ),
            reduce_cycles(&ReduceCyclesBatchSumchecks::<F128>::for_geometry(22, &layout).unwrap()),
        ];
        let mut produced = BTreeMap::new();
        let mut consumed: BTreeMap<OpeningId, Vec<RelationId>> = BTreeMap::new();
        let mut wire_order = Vec::new();
        let mut aliases = 0;
        let mut projections = 0;
        for (batch, members) in batches.iter().enumerate() {
            for relation in members {
                for &id in &relation.inputs {
                    if relation.relation == RelationId::ImageInitEval {
                        assert_eq!(
                            id,
                            OpeningId::virtual_polynomial(
                                VirtualPolynomial::RamInitialImage,
                                RelationId::ImageInitEval
                            )
                        );
                        assert!(produced.insert(id, batch).is_none());
                        wire_order.push((batch, id));
                        continue;
                    }
                    let source = *produced.get(&id).unwrap();
                    assert!(source < batch, "{id:?} consumed before its producing batch");
                    consumed.entry(id).or_default().push(relation.relation);
                }
            }
            let batch_wires: BTreeSet<_> = members
                .iter()
                .flat_map(|member| {
                    member
                        .outputs
                        .iter()
                        .filter(|id| {
                            !is_projection(id)
                                && !member.aliases.iter().any(|(alias, _)| alias == *id)
                        })
                        .copied()
                })
                .collect();
            for relation in members {
                for &(alias, source) in &relation.aliases {
                    assert!(relation.outputs.contains(&alias));
                    assert!(batch_wires.contains(&source));
                    assert_eq!(alias.polynomial, source.polynomial);
                    aliases += 1;
                }
                for &id in &relation.outputs {
                    if relation.aliases.iter().any(|(alias, _)| *alias == id) {
                        continue;
                    }
                    if is_projection(&id) {
                        assert_eq!(batch, 7);
                        match id.polynomial {
                            PolynomialId::Virtual(VirtualPolynomial::BytecodeRaChunk(chunk)) => {
                                assert!(chunk < layout.bytecode_ra().len());
                            }
                            PolynomialId::Virtual(VirtualPolynomial::RamRaChunk(chunk)) => {
                                assert!(chunk < layout.ram_ra().len());
                            }
                            PolynomialId::Virtual(
                                VirtualPolynomial::MirrorChunk(chunk)
                                | VirtualPolynomial::MirrorFlip(chunk),
                            ) => {
                                assert!(chunk < layout.chunks().count());
                            }
                            _ => unreachable!(),
                        }
                        projections += 1;
                        continue;
                    }
                    assert!(produced.insert(id, batch).is_none());
                    wire_order.push((batch, id));
                }
            }
        }
        assert_eq!(aliases, 12);
        // `BytecodeRaChunk`, `RamRaChunk`, then `MirrorChunk` and `MirrorFlip` per chunk.
        assert_eq!(
            projections,
            layout.bytecode_ra().len() + layout.ram_ra().len() + 2 * layout.chunks().count()
        );
        let columns: Vec<_> = wire_order
            .iter()
            .filter(|(_, id)| is_column(id))
            .map(|(_, id)| *id)
            .collect();
        assert_eq!(
            columns,
            (0..256)
                .map(|column| OpeningId::committed(
                    CommittedPolynomial::Column(column),
                    RelationId::BitsReduction
                ))
                .collect::<Vec<_>>()
        );
        let mut table = String::new();
        for &(batch, id) in &wire_order {
            if is_column(&id) || matches!(id.polynomial, PolynomialId::Static(_)) {
                assert!(!consumed.contains_key(&id));
                continue;
            }
            let consumers = consumed.get(&id).unwrap();
            assert_eq!(consumers.len(), 1, "{id:?} has several consuming cells");
            let polynomial = match id.polynomial {
                PolynomialId::Virtual(p) => format!("V:{p:?}"),
                PolynomialId::Committed(p) => format!("C:{p:?}"),
                PolynomialId::Static(_) => unreachable!(),
            };
            writeln!(
                table,
                "{} {:?}.{} -> {:?}",
                BATCHES[batch], id.relation, polynomial, consumers[0]
            )
            .unwrap();
        }
        for (relation, column) in [
            (
                RelationId::ImageInitEval,
                StaticPolynomial::ImageColumn as fn(usize) -> StaticPolynomial,
            ),
            (
                RelationId::BytecodeReadAddress,
                StaticPolynomial::BytecodeColumn,
            ),
        ] {
            let actual = wire_order.iter().map(|(_, id)| *id).filter(|id| {
                id.relation == relation && matches!(id.polynomial, PolynomialId::Static(_))
            });
            let expected =
                (0..256).map(|index| OpeningId::static_polynomial(column(index), relation));
            assert!(actual.eq(expected), "{relation:?} static columns");
        }
        table.push_str("memory.image ImageInitEval.S:ImageColumn(0..256) -> StaticOpening\nmemory.bytecode BytecodeReadAddress.S:BytecodeColumn(0..256) -> StaticOpening\nreduce.cycles BitsReduction.C:Column(0..256) -> Opening\n");
        assert_eq!(
            table, FLOW,
            "canonical ids differ from the claim-flow table"
        );
    }
}
