#![expect(
    clippy::indexing_slicing,
    clippy::unwrap_used,
    reason = "the test fixtures have fixed header offsets"
)]

use super::{
    decode_output, encode_output, ChildKind, NodeChild, NodeChildren, NodeContext, NodeJoin,
    NodeProof, NodePublicInput, RootRequest, MAX_CHUNK_CHILDREN, MAX_NODE_CHILDREN,
    NODE_OUTPUT_BYTES,
};
use crate::{
    admission::Admission,
    advice::AdvicePolicy,
    commitment::StaticGeometry,
    continuation::{Continuation, Role},
    format::{FormatError, FORMAT_EPOCH},
    join::{
        compose,
        group::{
            ContextKeys, GroupContext, InteriorPort, IntervalReceipt, NativeAdmission, NodeKind,
            Port, PredecessorPort, VerifiedInterval,
        },
        ExecutionStatement, JoinError, NoObserver,
    },
    key::{ProgramKey, ProgramMetadata, StaticProfile},
    preprocessing::VerifierPreprocessing,
    program::ProgramMode,
    snapshot::{SnapshotIdentity, SnapshotRequest},
    statement::{
        tests::{EmptyWire, FixtureScheme},
        Statement,
    },
};
use binary_jolt_arith::{TraceExponent, TraceExponentError};
use common::jolt_device::JoltDevice;
use jolt_field::F128;

fn receipt(context: &[u8], kind: NodeKind) -> IntervalReceipt {
    IntervalReceipt {
        context: context.to_vec(),
        start: 0,
        end: 2,
        kind,
        left: Port::Genesis { entry_pc: 16 },
        right: Port::Completion { final_pc: 20 },
    }
}

// keep: (e) recursive receipt decoder rejects invalid padding and ports
#[test]
fn recursive_node_output_has_exact_zero_padding() {
    let receipt = receipt(b"x", NodeKind::Group);
    let encoded = encode_output(&receipt).unwrap();
    assert_eq!(decode_output(&encoded).unwrap(), receipt);
    let (last, truncated) = encoded.split_last().unwrap();
    assert_eq!(*last, 0);
    assert!(matches!(
        decode_output(truncated),
        Err(JoinError::NodeOutput)
    ));
    let mut changed = truncated.to_vec();
    changed.push(1);
    assert!(matches!(
        decode_output(&changed),
        Err(JoinError::NodeOutput)
    ));
    let mut trailing = encoded.clone();
    trailing.extend([0; 8]);
    assert!(matches!(
        decode_output(&trailing),
        Err(JoinError::NodeOutput)
    ));
    let mut unfinished = encoded;
    unfinished[8] = 5;
    assert!(matches!(
        decode_output(&unfinished),
        Err(JoinError::NodeOutput)
    ));
}

// keep: (e) union input rejects extra bytes and inconsistent advice length
#[test]
fn union_input_binds_the_exact_context_and_advice_length() {
    let mut wire = Vec::new();
    for word in [25_u64, 7, 1] {
        wire.extend(word.to_le_bytes());
    }
    wire.push(b'x');
    let input = NodePublicInput::parse(&wire).unwrap();
    assert_eq!(input.context, b"x");
    assert_eq!(input.advice_bytes, 7);
    assert_eq!(input.to_bytes().unwrap(), wire);
    let mut trailing = wire.clone();
    trailing.push(0);
    assert!(matches!(
        NodePublicInput::parse(&trailing),
        Err(JoinError::NodeStatement)
    ));
    wire[8] = 0;
    assert!(matches!(
        NodePublicInput::parse(&wire),
        Err(JoinError::NodeStatement)
    ));
}

fn execution() -> ExecutionStatement {
    ExecutionStatement {
        statement: Statement {
            device: JoltDevice::default(),
            continuation: None,
        },
        n_max: 2,
    }
}

fn node_gamma(preprocessing: &VerifierPreprocessing<FixtureScheme>, key: &[u8; 32]) -> Vec<u8> {
    context(preprocessing, ContextKeys::Node(key))
}

fn context<const REGISTERED: bool>(
    preprocessing: &VerifierPreprocessing<FixtureScheme<REGISTERED>>,
    keys: ContextKeys<'_>,
) -> Vec<u8> {
    GroupContext {
        preprocessing,
        execution: &execution(),
        chunk_count: 2,
        genesis_log_T: TraceExponent::literal::<1>(),
        genesis_log_ram: 5,
        keys,
        policy: AdvicePolicy::Forbid,
        expected_halt_pc: Some(20),
    }
    .canonical_context(0, None)
    .unwrap()
}

fn base_gamma() -> Vec<u8> {
    node_gamma(&preprocessing(7), &[8; 32])
}

fn start_node(gamma: &[u8], kind: ChildKind, children: usize) -> NodeJoin<'_> {
    NodeContext::from_bytes(gamma)
        .unwrap()
        .join(NodeChildren::new(kind, children).unwrap())
}

type BaseInterval = VerifiedInterval<NativeAdmission<FixtureScheme>>;

fn base_children(gamma: &[u8]) -> [BaseInterval; 2] {
    let seam = Port::Interior(Box::new(InteriorPort {
        pc: 18,
        registers: vec![0; 32],
        predecessor: PredecessorPort {
            index: 0,
            role: Role::First,
            log_ram: 14,
            request: SnapshotRequest {
                chunk: 0,
                snapshot: SnapshotIdentity::new(14, [0; 32], Some([F128::from_raw(0); 2])).unwrap(),
                row_point: vec![F128::from_raw(0); 12],
                column_point: [F128::from_raw(0); 8],
                columns: Box::new([F128::from_raw(0); 256]),
            },
            seal: [0; 32],
        },
    }));
    [
        IntervalReceipt {
            end: 1,
            right: seam.clone(),
            ..receipt(gamma, NodeKind::Group)
        },
        IntervalReceipt {
            start: 1,
            left: seam,
            ..receipt(gamma, NodeKind::Group)
        },
    ]
    .map(BaseInterval::bare_for_test)
}

fn recursive_statement(gamma: &[u8]) -> Statement {
    let mut statement = execution().statement;
    statement.device.inputs = NodePublicInput {
        context: gamma,
        advice_bytes: 8,
    }
    .to_bytes()
    .unwrap();
    statement.device.outputs = encode_output(&receipt(gamma, NodeKind::Upper)).unwrap();
    statement
}

// keep: (a) the node joins two adjacent authenticated intervals under its base context
#[test]
fn node_accepts_base_children_under_the_trusted_base_key() {
    use crate::{
        admission::{descriptor::rows, DescriptorPolicy},
        key::FamilyEntry,
    };
    use binary_jolt_arith::Configuration;

    let node = rows::node().unwrap();
    assert_eq!(node.fields().configuration.mask(), 63);
    for mask in [0, 25, 63] {
        let configuration = Configuration::from_mask(mask).unwrap();
        let row = rows::fixture(configuration, 2).unwrap();
        let admission = Admission::admit(DescriptorPolicy::release(), &row.encode()).unwrap();
        let mut metadata = preprocessing(7).program().metadata().clone();
        metadata.profile = StaticProfile::new(configuration);
        metadata.geometry = StaticGeometry::configured(configuration, 12, 2).unwrap();
        metadata.families = FamilyEntry::of(configuration);
        let key = ProgramKey::<FixtureScheme<true>>::new_descriptor(
            &(),
            row.digest(),
            [7; 32],
            metadata,
            EmptyWire,
            &admission,
        )
        .unwrap();
        let base = VerifierPreprocessing::committed(key, (), &admission);
        let gamma = context(&base, ContextKeys::Node(&node.digest().0));
        let mut join = start_node(&gamma, ChildKind::Base, 2);
        for child in base_children(&gamma) {
            join.push(NodeChild::<_, fn()>::Base(child)).unwrap();
        }
        assert_eq!(
            join.finish().unwrap().receipt(),
            &receipt(&gamma, NodeKind::Upper)
        );
    }
}

// `checks_network_proofs_before_assembling_advice` in the prover verifies authentic children.
// keep: (a) the node admits its own key and context to advised Single proof verification
#[test]
fn node_accepts_node_children_under_its_own_key() {
    let own = preprocessing(8);
    let gamma = node_gamma(&preprocessing(7), own.key().unwrap().digest());
    let mut node = start_node(&gamma, ChildKind::Recursive, 2);
    assert!(matches!(
        node.push(NodeChild::Recursive {
            proof: NodeProof {
                preprocessing: &own,
                statement: &recursive_statement(&gamma),
                proof: &[],
            },
            on_decoded: || {}
        }),
        Err(JoinError::Chunk { chunk: 0, .. })
    ));
}

// keep: (a) one authenticated base interval produces a recursive receipt without padding
#[test]
fn node_accepts_one_base_child() {
    let gamma = base_gamma();
    let mut node = start_node(&gamma, ChildKind::Base, 1);
    let [child, _] = base_children(&gamma);
    let upper = IntervalReceipt {
        kind: NodeKind::Upper,
        ..child.receipt().clone()
    };
    node.push(NodeChild::<_, fn()>::Base(child)).unwrap();
    assert_eq!(node.finish().unwrap().receipt(), &upper);
}

// keep: (e) the node rejects a foreign base context and a foreign recursive key
#[test]
fn node_rejects_a_child_under_a_foreign_key() {
    let own = preprocessing(8);
    let key = own.key().unwrap().digest();
    let trusted = node_gamma(&preprocessing(7), key);
    let foreign = preprocessing(9);
    let foreign_gamma = node_gamma(&foreign, key);
    let context = NodeContext::from_bytes(&trusted).unwrap();
    let mut base = context.join(NodeChildren::new(ChildKind::Base, 1).unwrap());
    assert!(matches!(
        base.push(NodeChild::<_, fn()>::Base(BaseInterval::bare_for_test(
            receipt(&foreign_gamma, NodeKind::Group)
        ))),
        Err(JoinError::NodeContext)
    ));
    let mut recursive = context.join(NodeChildren::new(ChildKind::Recursive, 2).unwrap());
    assert!(matches!(
        recursive.push(NodeChild::Recursive {
            proof: NodeProof {
                preprocessing: &foreign,
                statement: &recursive_statement(&trusted),
                proof: &[],
            },
            on_decoded: || {}
        }),
        Err(JoinError::NodeKey)
    ));
}

// keep: (e) the node refuses to join authenticated intervals in reverse order
#[test]
fn node_rejects_non_adjacent_children() {
    let gamma = base_gamma();
    let mut node = start_node(&gamma, ChildKind::Base, 2);
    let [left, right] = base_children(&gamma);
    node.push(NodeChild::<_, fn()>::Base(right)).unwrap();
    assert!(matches!(
        node.push(NodeChild::<_, fn()>::Base(left)),
        Err(JoinError::Shape)
    ));
}

// keep: (e) adjacency alone cannot wire different authenticated interior ports
#[test]
fn node_rejects_every_changed_interior_port_field() {
    let gamma = base_gamma();
    let change_cases: [fn(&mut InteriorPort); 12] = [
        |port| port.pc ^= 4,
        |port| port.registers[1] ^= 1,
        |port| port.predecessor.index ^= 1,
        |port| port.predecessor.role = Role::Middle,
        |port| port.predecessor.log_ram += 1,
        |port| port.predecessor.request.chunk ^= 1,
        |port| {
            let snapshot = &mut port.predecessor.request.snapshot;
            *snapshot = SnapshotIdentity::new(snapshot.n(), [1; 32], snapshot.samples()).unwrap();
        },
        |port| {
            let snapshot = &mut port.predecessor.request.snapshot;
            let [_, second] = snapshot.samples().unwrap();
            *snapshot = SnapshotIdentity::new(
                snapshot.n(),
                snapshot.root(),
                Some([F128::from_raw(1), second]),
            )
            .unwrap();
        },
        |port| port.predecessor.request.row_point[0] = F128::from_raw(1),
        |port| port.predecessor.request.column_point[7] = F128::from_raw(1),
        |port| port.predecessor.request.columns[0] = F128::from_raw(1),
        |port| port.predecessor.seal[0] ^= 1,
    ];
    for (field, change) in change_cases.into_iter().enumerate() {
        let [left, right] = base_children(&gamma);
        let mut altered = right.receipt().clone();
        let Port::Interior(port) = &mut altered.left else {
            unreachable!()
        };
        change(port);
        let mut node = start_node(&gamma, ChildKind::Base, 2);
        node.push(NodeChild::<_, fn()>::Base(left)).unwrap();
        assert!(
            matches!(
                node.push(NodeChild::<_, fn()>::Base(BaseInterval::bare_for_test(
                    altered
                ))),
                Err(JoinError::Seam { cut: 1 })
            ),
            "changed field {field}"
        );
    }
}

// keep: (e) the recursive root checks both interval bounds and the two exterior ports
#[test]
fn root_rejects_each_incomplete_exterior() {
    let base = preprocessing(7);
    let context = GroupContext {
        preprocessing: &base,
        execution: &execution(),
        chunk_count: 2,
        genesis_log_T: TraceExponent::literal::<1>(),
        genesis_log_ram: 5,
        keys: ContextKeys::Node(&[8; 32]),
        policy: AdvicePolicy::Forbid,
        expected_halt_pc: Some(20),
    };
    let gamma = context.canonical_context(0, None).unwrap();
    let honest = receipt(&gamma, NodeKind::Upper);
    assert!(context.check_root_receipt(&honest).is_ok());
    for altered in [
        IntervalReceipt {
            start: 1,
            ..honest.clone()
        },
        IntervalReceipt {
            end: 1,
            ..honest.clone()
        },
        IntervalReceipt {
            left: Port::Genesis { entry_pc: 20 },
            ..honest.clone()
        },
        IntervalReceipt {
            right: Port::Genesis { entry_pc: 20 },
            ..honest.clone()
        },
        IntervalReceipt {
            context: node_gamma(&preprocessing(9), &[8; 32]),
            ..honest.clone()
        },
    ] {
        assert!(matches!(
            context.check_root_receipt(&altered),
            Err(JoinError::Shape)
        ));
    }
    let wrong_halt = IntervalReceipt {
        right: Port::Completion { final_pc: 24 },
        ..honest
    };
    assert!(matches!(
        context.check_root_receipt(&wrong_halt),
        Err(JoinError::HaltPc {
            expected: 20,
            actual: 24
        })
    ));
}

// keep: (e) the node checks slot kind before count and count before proofs
#[test]
fn node_rejects_more_children_than_its_arity() {
    let gamma = base_gamma();
    let context = NodeContext::from_bytes(&gamma).unwrap();
    assert!(matches!(
        NodeChildren::new(ChildKind::Base, MAX_CHUNK_CHILDREN + 1),
        Err(JoinError::Shape)
    ));
    assert!(matches!(
        NodeChildren::new(ChildKind::Recursive, MAX_NODE_CHILDREN + 1),
        Err(JoinError::Shape)
    ));
    let [left, right] = base_children(&gamma);
    let mut node = context.join(NodeChildren::new(ChildKind::Base, 1).unwrap());
    node.push(NodeChild::<_, fn()>::Base(left)).unwrap();
    assert!(matches!(
        node.push(NodeChild::<_, fn()>::Base(right)),
        Err(JoinError::Shape)
    ));
    assert!(matches!(
        node.push(NodeChild::Recursive {
            proof: NodeProof {
                preprocessing: &preprocessing(8),
                statement: &recursive_statement(&gamma),
                proof: &[],
            },
            on_decoded: || {},
        }),
        Err(JoinError::NodeStatement)
    ));
}

// keep: (e) an admitted recursive node must aggregate at least two node proofs
#[test]
fn node_rejects_a_single_node_child() {
    assert!(matches!(
        NodeChildren::new(ChildKind::Recursive, 1),
        Err(JoinError::Shape)
    ));
}

// keep: (e) the node context must contain the base and node key digests
#[test]
fn node_rejects_a_context_without_both_keys() {
    let base = preprocessing(7);
    let gamma = node_gamma(&base, &[8; 32]);
    let skip_frame = |at: usize| {
        let len = u32::from_le_bytes(gamma[at..at + 4].try_into().unwrap()) as usize;
        at + 4 + len
    };
    let node_end = skip_frame(0);
    let key_frame = skip_frame(skip_frame(4)) + 4 + 5;
    let key_start = key_frame + 4;
    let keys = NodeContext::from_bytes(&gamma).unwrap().keys();
    assert_eq!(&keys.base, base.key().unwrap().digest());
    assert_eq!(keys.node, [8; 32]);
    for length in (0..=128).chain([u32::MAX]) {
        let mut declared = gamma.clone();
        declared[key_frame..key_start].copy_from_slice(&length.to_le_bytes());
        assert_eq!(NodeContext::from_bytes(&declared).is_ok(), length == 64);
    }
    for start in [key_start, key_start + 32] {
        let mut truncated = gamma.clone();
        drop(truncated.drain(start..start + 32));
        let base_len = u32::try_from(node_end - 4 - 32).unwrap();
        truncated[..4].copy_from_slice(&base_len.to_le_bytes());
        truncated[key_frame..key_start].copy_from_slice(&32_u32.to_le_bytes());
        assert!(matches!(
            NodeContext::from_bytes(&truncated),
            Err(JoinError::NodeContext)
        ));
    }
    let legacy = context(&base, ContextKeys::Legacy(&[[8; 32]; 2]));
    assert!(matches!(
        NodeContext::from_bytes(&legacy),
        Err(JoinError::NodeContext)
    ));
}

// keep: (e) a declared recursive node rejects base evidence and a partial base node cannot finish
#[test]
fn node_rejects_mixed_or_incomplete_children() {
    let gamma = base_gamma();
    let context = NodeContext::from_bytes(&gamma).unwrap();
    let [left, right] = base_children(&gamma);
    let mut recursive = context.join(NodeChildren::new(ChildKind::Recursive, 2).unwrap());
    assert!(matches!(
        recursive.push(NodeChild::<_, fn()>::Base(right)),
        Err(JoinError::NodeStatement)
    ));
    let mut base = context.join(NodeChildren::new(ChildKind::Base, 2).unwrap());
    base.push(NodeChild::<_, fn()>::Base(left)).unwrap();
    assert!(matches!(base.finish(), Err(JoinError::Shape)));
}

// keep: (a) the child admission limit applies to all declared counts
#[test]
fn node_admission_handles_arbitrary_arity_and_child_counts() {
    let values = (0..=usize::from(u8::MAX))
        .chain((0..usize::BITS).flat_map(|shift| [1usize << shift, usize::MAX >> shift]));
    for value in values {
        for (kind, bounds) in [
            (ChildKind::Base, 1..=MAX_CHUNK_CHILDREN),
            (ChildKind::Recursive, 2..=MAX_NODE_CHILDREN),
        ] {
            let result = NodeChildren::new(kind, value);
            if bounds.contains(&value) {
                assert_eq!(result.unwrap().get(), value);
            } else {
                assert!(matches!(result, Err(JoinError::Shape)));
            }
        }
    }
}

// keep: (e) NodeContext, NodeJoin and RootRequest reject invalid keys, kind, context and statements
#[test]
fn node_context_and_root_reject_invalid_keys_kind_context_and_statement() {
    let base = preprocessing(7);
    let node = preprocessing(8);
    let foreign = preprocessing(9);
    let node_key = *node.key().unwrap().digest();
    let execution = execution();
    let statement = execution.statement.clone();
    let group_context = GroupContext {
        preprocessing: &base,
        execution: &execution,
        chunk_count: 2,
        genesis_log_T: TraceExponent::literal::<1>(),
        genesis_log_ram: 5,
        keys: ContextKeys::Node(&node_key),
        policy: AdvicePolicy::Forbid,
        expected_halt_pc: Some(20),
    };
    let gamma = group_context.canonical_context(0, None).unwrap();
    let chunked = ExecutionStatement {
        statement: Statement {
            continuation: Some(Continuation::First {
                pc_in: 16,
                t_c: 2,
                pc_out: 16,
                r_out: vec![0; 32],
                snapshot_out: SnapshotIdentity::new(5, [0; 32], None).unwrap(),
            }),
            ..statement
        },
        n_max: 2,
    };
    assert!(matches!(
        GroupContext {
            execution: &chunked,
            ..group_context
        }
        .canonical_context(0, None),
        Err(JoinError::Shape)
    ));
    let zero = GroupContext {
        genesis_log_T: TraceExponent::literal::<0>(),
        ..group_context
    }
    .canonical_context(0, None)
    .unwrap();
    let differing: Vec<_> = (0..gamma.len()).filter(|&i| gamma[i] != zero[i]).collect();
    assert_eq!(differing.len(), 1);
    let exponent = differing[0];
    assert_eq!(
        (zero.len(), gamma[exponent], zero[exponent]),
        (gamma.len(), 1, 0)
    );
    let mut oversized_exponent = gamma.clone();
    oversized_exponent[exponent] = 32;
    assert!(matches!(
        NodeContext::from_bytes(&oversized_exponent),
        Err(JoinError::TraceExponentTooLarge(TraceExponentError {
            log_t: 32
        }))
    ));
    assert!(matches!(
        NodeContext::from_bytes(&vec![0; NODE_OUTPUT_BYTES + 1]),
        Err(JoinError::NodeContext)
    ));
    let tag_bytes = u32::from_le_bytes(gamma[4..8].try_into().unwrap()) as usize;
    let suite = 8 + tag_bytes;
    let suite_bytes = u32::from_le_bytes(gamma[suite..suite + 4].try_into().unwrap()) as usize;
    let epoch = suite + 4 + suite_bytes;
    let foreign_epoch = FORMAT_EPOCH ^ 0x0100_0000;
    let mut foreign_context = gamma.clone();
    foreign_context[epoch..epoch + 4].copy_from_slice(&foreign_epoch.to_le_bytes());
    assert!(matches!(
        NodeContext::from_bytes(&foreign_context),
        Err(JoinError::Format(FormatError::WrongEpoch { expected: FORMAT_EPOCH, received }))
            if received == foreign_epoch
    ));
    foreign_context.push(0);
    assert!(matches!(
        NodeContext::from_bytes(&foreign_context),
        Err(JoinError::Format(FormatError::WrongEpoch { expected: FORMAT_EPOCH, received }))
            if received == foreign_epoch
    ));
    let mut trailing = gamma.clone();
    trailing.push(0);
    assert!(matches!(
        NodeContext::from_bytes(&trailing),
        Err(JoinError::NodeContext)
    ));

    let context = NodeContext::from_bytes(&gamma).unwrap();
    assert!(matches!(
        context
            .join(NodeChildren::new(ChildKind::Recursive, 2).unwrap())
            .finish(),
        Err(JoinError::Shape)
    ));
    let mut base_join = context.join(NodeChildren::new(ChildKind::Base, 1).unwrap());
    assert!(matches!(
        base_join.push(NodeChild::<_, fn()>::Base(BaseInterval::bare_for_test(
            receipt(&gamma, NodeKind::Upper)
        ))),
        Err(JoinError::NodeContext)
    ));

    let verify = |preprocessing, statement| {
        context.verify_child(
            NodeProof {
                preprocessing,
                statement,
                proof: &[],
            },
            || {},
        )
    };
    let child = recursive_statement(&gamma);
    assert!(matches!(verify(&foreign, &child), Err(JoinError::NodeKey)));
    assert!(matches!(verify(&base, &child), Err(JoinError::NodeKey)));
    assert!(matches!(
        verify(&node, &child),
        Err(JoinError::Chunk { chunk: 0, .. })
    ));

    let mut wrong_kind = child.clone();
    wrong_kind.device.outputs = encode_output(&receipt(&gamma, NodeKind::Group)).unwrap();
    assert!(matches!(
        verify(&node, &wrong_kind),
        Err(JoinError::NodeStatement)
    ));
    let mut chunked_child = child.clone();
    chunked_child.continuation = chunked.statement.continuation;
    assert!(matches!(
        verify(&node, &chunked_child),
        Err(JoinError::NodeStatement)
    ));
    let mut panicking = child.clone();
    panicking.device.panic = true;
    assert!(matches!(
        verify(&node, &panicking),
        Err(JoinError::NodeStatement)
    ));
    let mut with_trusted_advice = child.clone();
    with_trusted_advice.device.trusted_advice.push(1);
    assert!(matches!(
        verify(&node, &with_trusted_advice),
        Err(JoinError::NodeStatement)
    ));
    let mut with_advice = child.clone();
    with_advice.device.untrusted_advice.push(1);
    assert!(matches!(
        verify(&node, &with_advice),
        Err(JoinError::NodeStatement)
    ));
    let mut missing_input = child.clone();
    missing_input.device.inputs.clear();
    assert!(matches!(
        verify(&node, &missing_input),
        Err(JoinError::NodeStatement)
    ));

    let other = GroupContext {
        chunk_count: 1,
        ..group_context
    }
    .canonical_context(0, None)
    .unwrap();
    let mut wrong_input_context = child.clone();
    wrong_input_context.device.inputs = NodePublicInput {
        context: &other,
        advice_bytes: 8,
    }
    .to_bytes()
    .unwrap();
    assert!(matches!(
        verify(&node, &wrong_input_context),
        Err(JoinError::NodeContext)
    ));
    let mut wrong_receipt_context = child.clone();
    wrong_receipt_context.device.outputs =
        encode_output(&receipt(&other, NodeKind::Upper)).unwrap();
    assert!(matches!(
        verify(&node, &wrong_receipt_context),
        Err(JoinError::NodeContext)
    ));
    let mut malformed_receipt_context = child.clone();
    malformed_receipt_context.device.outputs =
        encode_output(&receipt(b"foreign", NodeKind::Upper)).unwrap();
    assert!(matches!(
        verify(&node, &malformed_receipt_context),
        Err(JoinError::NodeOutput)
    ));
    let mut foreign_receipt = receipt(&gamma, NodeKind::Upper);
    foreign_receipt.context[epoch..epoch + 4].copy_from_slice(&foreign_epoch.to_le_bytes());
    let mut foreign_child = child.clone();
    foreign_child.device.outputs = encode_output(&foreign_receipt).unwrap();
    assert!(matches!(
        verify(&node, &foreign_child),
        Err(JoinError::Format(FormatError::WrongEpoch { expected: FORMAT_EPOCH, received }))
            if received == foreign_epoch
    ));

    let root = |ctx: &GroupContext<'_, FixtureScheme>, keys, pp, statement| {
        compose(
            RootRequest {
                context: ctx,
                expected_gamma: &gamma,
                keys,
                proof: NodeProof {
                    preprocessing: pp,
                    statement,
                    proof: &[],
                },
            },
            NoObserver,
        )
    };
    let other_key = *foreign.key().unwrap().digest();
    assert!(matches!(
        root(&group_context, other_key, &node, &child),
        Err(JoinError::NodeContext)
    ));
    let mismatched_ctx = GroupContext {
        keys: ContextKeys::Node(&other_key),
        ..group_context
    };
    assert!(matches!(
        root(&mismatched_ctx, node_key, &node, &child),
        Err(JoinError::NodeContext)
    ));
    assert!(matches!(
        root(&group_context, node_key, &foreign, &child),
        Err(JoinError::NodeKey)
    ));
    assert!(matches!(
        root(&group_context, node_key, &node, &wrong_kind),
        Err(JoinError::NodeStatement)
    ));
    assert!(matches!(
        root(&group_context, node_key, &node, &child),
        Err(JoinError::Chunk { chunk: 0, .. })
    ));
}

fn preprocessing(id: u8) -> VerifierPreprocessing<FixtureScheme> {
    let metadata = ProgramMetadata {
        pad_index: None,
        profile: StaticProfile::RV64I,
        pc_base: 16,
        entry_pc: 16,
        geometry: StaticGeometry::new(1, 2).unwrap(),
        extent: 1,
        lowest_address: 0,
        image_start: 2,
        families: Vec::new(),
    };
    let admission = Admission::fixture::<FixtureScheme>(
        metadata.profile.configuration(),
        ProgramMode::Committed,
    );
    let key = ProgramKey::new_descriptor(
        &(),
        admission.selected_row().digest(),
        [id; 32],
        metadata,
        EmptyWire,
        &admission,
    )
    .unwrap();
    VerifierPreprocessing::committed(key, (), &admission)
}
