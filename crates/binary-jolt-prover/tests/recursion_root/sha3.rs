#[path = "../support/advised_trace.rs"]
mod advised_trace;
#[path = "../../../binary-jolt-verifier/tests/support/allocation_watch.rs"]
mod allocation_watch;
#[expect(
    dead_code,
    reason = "the shared assembler covers more than the CPU fixture"
)]
#[path = "../../../binary-jolt-arith/tests/suite/common/asm.rs"]
mod asm;
#[path = "../rest/p1_count_header/wire.rs"]
mod class_wire;
#[expect(
    dead_code,
    reason = "fresh.rs retains legacy group fixtures that this suite does not run"
)]
#[path = "fresh.rs"]
mod fresh;
use binary_jolt_recursion::recursion_root;
use keccak_rv_verifier_guest::outer;

use aggregator::{AdviceChild, NodeRoute, NodeScopes};
use binary_jolt_arith::integer::MOpcode;
use binary_jolt_verifier::admission::{
    descriptor::admission::CONTINUATION_ADVICE_CHUNK_CAP, DescriptorPolicy,
};
use binary_jolt_verifier::join::{compose, union::RootRequest, NoObserver};
use binary_jolt_verifier::proof::header_probe::Entries;
use binary_jolt_verifier::verifier::{
    verify as verify_execution, ByteAdmission, Chunk, Single, VerifyRequest,
};
use binary_jolt_verifier::{
    admission::{
        descriptor::{envelope::REGISTERED_PREFIX_BYTES, rows, DomainError},
        Admission,
    },
    advice::{AdviceError, AdvicePolicy},
    bitz::piop::BIGINT_CLASSES,
    continuation::Role,
    error::{BinaryJoltVerifierError, ProofDecodeError},
    format::{FormatError, ProofKind, FORMAT_EPOCH, PREFIX_BYTES},
    join::{
        group::{
            AdmittedChunk, AuthenticatedNode, ContextKeys, GroupContext, GroupRequest, Incoming,
            InteriorPort, NodeKind, PinnedSuccessor, Port, VerifiedInterval,
        },
        union::{
            decode_output, encode_output, CheckedNodeReceipt, ChildKind, NodeChildren, NodeContext,
            NodeProof, NodePublicInput, RecursiveKeys,
        },
        ExecutionStatement, JoinError,
    },
    key::{registered_key_prefix, ProgramKey},
    proof::{
        header_probe,
        stream::{list::List, ProofReads, ReadSection},
    },
    snapshot::{SnapshotCertificateBytes, SnapshotError},
    whir::{error::WhirError, WhirBits},
};
use continuation::KeyRoute;

/// Unscoped fixtures verify base children on the benchmark route.
const POLICY: DescriptorPolicy = DescriptorPolicy::experimental();
const BENCHMARK: KeyRoute<'static> = KeyRoute::Benchmark(POLICY);

use class_wire::{advised_native_start, class_count_start};
use continuation::Request;
use envelope::{FrameError, Reader};
use fresh::Root;
use recursion_root::{verify, RootError, RootInputs, RootKeys};
use recursion_union::{encode_child, node_descriptor, node_row, Child, Phase, FRAME};

fn embedded_offset(container: &[u8], object: &[u8]) -> usize {
    container
        .windows(object.len())
        .position(|window| window == object)
        .unwrap()
}

fn with_old_joint_count_buckets(request: &Request<'_>) -> Vec<u8> {
    let wire = request.proof;
    let configuration = request.configuration();
    let role = request.statement.continuation.as_ref().unwrap().role();
    assert_ne!(role, Role::Single);
    assert!(configuration.m() && configuration.xbigint());
    let native = advised_native_start(wire, request.identity.commitment().samples.len());
    let log_t = native + REGISTERED_PREFIX_BYTES - PREFIX_BYTES;
    let start = class_count_start(log_t, 0);
    let end = start + 10;
    assert_eq!(&wire[start..end], &[1, 6, 1, 0, 0, 0, 1, 0, 0, 0]);
    // The old MUL bucket, M total and empty Xbigint buckets now displace final_pc.
    let mut old = wire.to_vec();
    let mut buckets = [0; MOpcode::ALL.len() + 1 + BIGINT_CLASSES];
    buckets[MOpcode::MUL as usize] = 1;
    buckets[MOpcode::ALL.len()] = 1;
    drop(old.splice(end..end, buckets));
    old
}

// keep: (d, e) rejects an old joint bucket copy before decoding the proof body
#[test]
fn rejects_old_joint_count_bucket_copy() {
    let (context, frame) = fresh::joint_requests().first().unwrap();
    let request = Request::parse(frame, context).unwrap();
    let _ = request.verify_native(BENCHMARK).unwrap();
    request
        .with_admission(BENCHMARK, |preprocessing, common| {
            let unpack = |bytes| {
                verify_execution(VerifyRequest::chunk_bytes(
                    &preprocessing,
                    &request.statement,
                    bytes,
                    Chunk(Some(common)),
                ))
                .map(drop)
            };
            let reads = ProofReads::capture(|| unpack(request.proof)).unwrap();
            reads
                .replay(request.proof, || {
                    Ok(binary_jolt_verifier::proof::admit_integer_chunk(
                        request.proof,
                        &preprocessing,
                        &request.statement,
                        Some(common),
                        None,
                    )?
                    .header()
                    .body_offset())
                })
                .unwrap();

            let alias = with_old_joint_count_buckets(&request);
            let (result, entries) = header_probe::observe(|| unpack(&alias));
            assert_eq!(entries, Entries::default());
            assert!(matches!(
                result,
                Err(BinaryJoltVerifierError::ContinuationStatement { check: 6 })
            ));
            let (result, entries) = header_probe::observe(|| {
                AdmittedChunk::pinned(&alias, &preprocessing, &request.statement, common, None)
            });
            assert_eq!(entries, Entries::default());
            assert!(matches!(
                result,
                Err(BinaryJoltVerifierError::ContinuationStatement { check: 6 })
            ));
        })
        .unwrap();
}

// keep: (e) checks a joint Xbigint chunk before packing its aligned advice
#[test]
fn validates_joint_xbigint_before_packing_network_advice() {
    let (context, frame) = fresh::joint_requests().first().unwrap();
    let request = Request::parse(frame, context).unwrap();
    assert!(request.configuration().xbigint());
    assert!(aggregator::encode_advice(&[AdviceChild::Base(frame)], POLICY).is_ok());

    let mut proof = request.proof.to_vec();
    let half = proof.len() / 2;
    proof[half] ^= 1;
    let changed = request.replace_proof(&proof).unwrap();
    assert!(Request::parse(&changed, context).is_ok());
    assert!(aggregator::encode_produced_advice(&[AdviceChild::Base(&changed)], POLICY).is_ok());
    assert!(aggregator::encode_advice(&[AdviceChild::Base(&changed)], POLICY).is_err());
}

// keep: (a, e) a shared key admits two base proofs and leaves the second child's checks intact
#[test]
fn node_verifies_both_base_children_with_a_shared_key() {
    let [(first_context, first), (second_context, second)]: &[_; 2] =
        fresh::joint_requests().try_into().unwrap();
    let first_request = Request::parse(first, first_context).unwrap();
    let second_request = Request::parse(second, second_context).unwrap();
    assert_eq!(first_request.key, second_request.key);
    let base = aggregator::verify_base(first, [0; 32], POLICY, |_| {}).unwrap();
    let context = &base.receipt().context;
    let verify = |advice: &[u8]| {
        let public = NodePublicInput {
            context,
            advice_bytes: advice.len() as u64,
        };
        aggregator::verify(&public.to_bytes().unwrap(), advice, POLICY, |_| {})
    };
    let encode = |second: &[u8]| {
        aggregator::encode_produced_advice(
            &[
                AdviceChild::Base(first.as_slice()),
                AdviceChild::Base(second),
            ],
            POLICY,
        )
        .unwrap()
    };
    let advice = encode(second);
    let verified = verify(&advice).unwrap();
    assert_eq!(verified.children.kind(), ChildKind::Base);
    assert_eq!(verified.children.get(), 2);
    assert_eq!((verified.receipt().start, verified.receipt().end), (0, 2));

    let mut proof = second_request.proof.to_vec();
    let half = proof.len() / 2;
    proof[half] ^= 1;
    let corrupted = second_request.replace_proof(&proof).unwrap();
    assert!(matches!(verify(&encode(&corrupted)), Err(82 | 84)));

    // The second key's metadata profile starts after the prefix and program digest.
    let key = second_request.key;
    let (_, payload) = registered_key_prefix(key).unwrap();
    let profile = key.len() - payload.len() + 32;
    let offset = embedded_offset(&advice, second_context) + embedded_offset(second_context, key);
    let mut changed_key = advice;
    changed_key[offset + profile] ^= 1;
    assert_eq!(verify(&changed_key).err(), Some(74));
}

fn tamper_node_successor(change: impl FnOnce(&Request<'_>, &mut [u8]), status: u64) {
    let [(_, first), (_, last)]: &[_; 2] = fresh::joint_requests().try_into().unwrap();
    let base = aggregator::verify_base(first, [0; 32], POLICY, |_| {}).unwrap();
    let mut advice = aggregator::encode_produced_advice(
        &[
            AdviceChild::Base(first.as_slice()),
            AdviceChild::Base(last.as_slice()),
        ],
        POLICY,
    )
    .unwrap();
    let public = NodePublicInput {
        context: &base.receipt().context,
        advice_bytes: advice.len() as u64,
    }
    .to_bytes()
    .unwrap();
    assert!(aggregator::verify(&public, &advice, POLICY, |_| {}).is_ok());
    let (packed, at) = {
        let mut items = List::read(&advice, 0, 2, advice.len()).unwrap();
        assert_eq!(items.remaining(), 2);
        let _ = items.item().unwrap();
        let mut stream = Reader::new(items.item().unwrap().1);
        let _ = stream.word().unwrap();
        let packed = recursion_union::padded_blob(&mut stream).unwrap();
        (packed.to_vec(), embedded_offset(&advice, packed))
    };
    let request = Request::parse_embedded(&packed, |_| Ok(())).unwrap();
    let at = at + embedded_offset(&packed, request.context);
    change(&request, &mut advice[at..at + request.context.len()]);
    assert_eq!(
        aggregator::verify(&public, &advice, POLICY, |_| {}).err(),
        Some(status)
    );
}

fn predecessor_start(request: &Request<'_>) -> usize {
    let port = request.incoming.as_ref().unwrap();
    let fields =
        port.request.row_point.len() + port.request.column_point.len() + port.request.columns.len();
    let samples = port
        .request
        .snapshot
        .samples()
        .map_or(0, |samples| size_of_val(&samples));
    request.context.len()
        - (1 + 8 + 8 * port.registers.len() + 1 + 32 + 1 + samples + 16 * fields + 32)
}

// keep: (e) the guest rejects an incoming port whose PC differs from the chunk's entry
#[test]
fn node_rejects_wrong_predecessor_pc() {
    tamper_node_successor(
        |request, context| context[predecessor_start(request) + 1] ^= 4,
        73,
    );
}

// keep: (e) the guest rejects an incoming port whose registers differ from the chunk's input
#[test]
fn node_rejects_wrong_predecessor_register() {
    tamper_node_successor(
        |request, context| context[predecessor_start(request) + 1 + 8 + 8] ^= 1,
        73,
    );
}

// keep: (e) the guest rejects an incoming port for a different snapshot
#[test]
fn node_rejects_wrong_predecessor_snapshot() {
    tamper_node_successor(
        |request, context| {
            let port = request.incoming.as_ref().unwrap();
            let root = predecessor_start(request) + 1 + 8 + 8 * port.registers.len() + 1;
            assert_eq!(&context[root..root + 32], port.request.snapshot.root());
            context[root] ^= 1;
        },
        73,
    );
}

// keep: (e) the guest checks incoming snapshot geometry before opening the seam
#[test]
fn node_rejects_wrong_predecessor_ram_size() {
    tamper_node_successor(
        |request, context| {
            let port = request.incoming.as_ref().unwrap();
            context[predecessor_start(request)] = port.request.snapshot.n() - 1;
        },
        73,
    );
}

// keep: (e) the guest verifies the incoming seam with the predecessor's actual seal
#[test]
fn node_rejects_wrong_predecessor_seal() {
    tamper_node_successor(
        |request, context| {
            let seal = context.last_chunk_mut::<32>().unwrap();
            assert_eq!(*seal, request.incoming.as_ref().unwrap().seal);
            seal[0] ^= 1;
        },
        84,
    );
    let [_, (context, frame)]: &[_; 2] = fresh::joint_requests().try_into().unwrap();
    let request = Request::parse(frame, context).unwrap();
    let incoming = request.incoming.as_ref().unwrap();
    let mut port = continuation_group::predecessor_port(incoming);
    let mut statement = request.statement.clone();
    statement.continuation = None;
    request
        .with_admission(BENCHMARK, |preprocessing, common| {
            let execution = ExecutionStatement {
                statement,
                n_max: request.chunk_cap,
            };
            let context = GroupContext {
                preprocessing: &preprocessing,
                execution: &execution,
                chunk_count: request.chunk_count,
                genesis_log_T: request.log_T,
                genesis_log_ram: request.genesis_log_ram,
                keys: ContextKeys::Node(&[0; 32]),
                policy: AdvicePolicy::Require,
                expected_halt_pc: None,
            };
            let chunk = AdmittedChunk::pinned(
                request.proof,
                &preprocessing,
                &request.statement,
                common,
                None,
            )
            .unwrap();
            let verify = |port: &InteriorPort| {
                compose(
                    GroupRequest {
                        context: &context,
                        group: PinnedSuccessor {
                            start: 1,
                            chunk: &chunk,
                            incoming: Incoming {
                                port,
                                certificate: SnapshotCertificateBytes::new(incoming.certificate),
                            },
                        },
                    },
                    NoObserver,
                )
            };
            assert!(verify(&port).is_ok());
            port.predecessor.seal[0] ^= 1;
            assert!(matches!(
                verify(&port),
                Err(JoinError::Certificate {
                    cut: 1,
                    source: SnapshotError::Whir(_)
                })
            ));
        })
        .unwrap();
}

// keep: (c) sibling proofs under one key reuse equal shapes and admit different MUL populations
#[test]
fn recursive_child_decode_reuses_only_matching_shapes() {
    use binary_jolt_arith::family::work::WorkScope;

    let configuration = Configuration::ALL_ON.with(Addon::Xbigint);
    let base = rows::scoped_eth_block(configuration).unwrap();
    let row = rows::node().unwrap();
    assert_eq!(row.fields().configuration, configuration);
    let admission = Admission::admit(
        DescriptorPolicy::with_continuations(CONTINUATION_ADVICE_CHUNK_CAP),
        &base.encode(),
    )
    .unwrap();
    let admitted = NodeScopes::new(&admission, &row).unwrap();
    let scopes = NodeRoute::Admitted(&admitted);
    for distinct in [false, true] {
        let (context, frames) = fresh::prove_node_pair(&row, distinct);
        let children = frames.each_ref().map(AdviceChild::Recursive);
        let advice = aggregator::encode(&children, true, scopes).unwrap();
        let public = NodePublicInput {
            context: &context,
            advice_bytes: advice.len() as u64,
        }
        .to_bytes()
        .unwrap();
        let work = WorkScope::new();
        let mut searches = Vec::new();
        let verified = aggregator::verify_using(&public, &advice, scopes, |phase| {
            if let Phase::Verify(_) = phase {
                searches.push(work.unified_layout_searches());
            }
        })
        .unwrap();
        assert_eq!(verified.receipt().end, 2);
        assert!(searches[0] > 0);
        assert_eq!(searches[1] > searches[0], distinct);
    }
}

fn check_framed_children(advice: &[u8], requests: &[&[u8]], base: bool) {
    let mut items = List::read(advice, 0, requests.len(), advice.len()).unwrap();
    for (index, &expected) in requests.iter().enumerate() {
        let mut reader = Reader::new(items.item().unwrap().1);
        assert_eq!(reader.word().unwrap(), if base { 1 } else { 2 });
        if base && index == 0 {
            let _descriptor = recursion_union::padded_blob(&mut reader).unwrap();
        }
        let raw = recursion_union::padded_blob(&mut reader).unwrap();
        assert_eq!(raw, expected);
        assert!((raw.as_ptr().addr() - advice.as_ptr().addr()).is_multiple_of(8));
        let _prime = recursion_union::padded_blob(&mut reader).unwrap();
        assert!(reader.empty());
    }
    items.finish().unwrap();
}

// keep: (a, e) nodes accept adjacent proofs under their own key and reject corrupted base advice
#[test]
fn checks_network_proofs_before_assembling_advice() {
    let (_, base) = fresh::joint_requests().first().unwrap();
    let [network, produced] =
        aggregator::encode_both(&[AdviceChild::Base(base.as_slice())], POLICY);
    assert!(network.is_ok());
    assert_eq!(network, produced);
    check_framed_children(&network.unwrap(), &[base], true);
    let (context, frames) = fresh::prove_node_pair(&node_descriptor().unwrap(), false);
    let children = frames
        .each_ref()
        .map(|frame| AdviceChild::Recursive(frame.as_slice()));
    let [network, produced] = aggregator::encode_both(&children, POLICY);
    assert_eq!(network, produced);
    let advice = network.unwrap();
    check_framed_children(&advice, &[&frames[0], &frames[1]], false);
    let public = NodePublicInput {
        context: &context,
        advice_bytes: advice.len() as u64,
    };
    let mut admitted = Vec::new();
    let verified = aggregator::verify(&public.to_bytes().unwrap(), &advice, POLICY, |phase| {
        if let Phase::Admission(index) = phase {
            admitted.push(index);
        }
    })
    .unwrap();
    assert_eq!(admitted, [0]);
    assert_eq!(verified.children.kind(), ChildKind::Recursive);
    assert_eq!(verified.children.get(), 2);
    let receipt = verified.receipt();
    assert_eq!(
        (receipt.start, receipt.end, receipt.kind),
        (0, 2, NodeKind::Upper)
    );
    assert_eq!(receipt.context, context);
    assert!(matches!(receipt.left, Port::Genesis { .. }));
    assert!(matches!(receipt.right, Port::Completion { .. }));

    let request = Request::parse_embedded(base, |_| Ok(())).unwrap();
    let corrupt = |offset: usize, mask: u8| {
        let mut malformed = base.clone();
        malformed[offset] ^= mask;
        aggregator::encode_advice(&[AdviceChild::Base(malformed.as_slice())], POLICY)
    };
    // `Request::parse_checked` reads the proof format prefix, so a corrupt first
    // byte fails framing with `INVALID_FRAME` before the network proof check.
    assert_eq!(corrupt(request.proof_offset(), 0xff), Err(70));
    assert_eq!(
        corrupt(request.proof_offset() + request.proof.len() / 2, 1),
        Err(FRAME)
    );
}

// keep: (e) a recursive child authenticates outer rounds and genesis Merkle siblings
#[test]
fn scoped_root_rounds_and_openings_verify_from_aligned_advice() {
    let root = fresh::aggregate_root();
    assert!(aggregator::encode_advice(
        &[
            AdviceChild::Recursive(&root.frame),
            AdviceChild::Recursive(&root.frame)
        ],
        POLICY,
    )
    .is_ok());
    with_root_node(root, |node| {
        assert_eq!(node.preprocessing.key().unwrap().to_bytes(), root.upper_key);
        let declared = NodePublicInput::parse(&node.statement.device.inputs)
            .unwrap()
            .advice_bytes;
        let verify = |proof: &[u8]| {
            verify_execution(VerifyRequest::required_bytes(
                node.preprocessing,
                node.statement,
                proof,
            ))
        };
        let reads =
            ProofReads::capture(|| verify(node.proof).map(|length| assert_eq!(length, declared)))
                .unwrap();
        assert!(verify(&node.proof[..node.proof.len() - 8]).is_err());
        let round = root
            .items
            .iter()
            .find(|item| item.label == "spartan.outer" && item.kind == "fields")
            .unwrap();
        let mut changed = node.proof.to_vec();
        changed[round.range.start] ^= 1;
        assert!(matches!(
            verify(&changed),
            Err(BinaryJoltVerifierError::Batch {
                batch: "spartan.outer",
                ..
            })
        ));

        let advice = reads.section_start(ReadSection::AdviceOpening).unwrap();
        let index = root
            .items
            .iter()
            .find(|item| item.range.start >= advice && item.label == "whir.siblings")
            .unwrap()
            .range
            .start;
        let sibling_bytes = &node.proof[index..index + 32];
        let mut changed_proof = node.proof.to_vec();
        changed_proof[index] ^= 1;
        let changed_frame = encode_child(&root.upper_key, node.statement, &changed_proof).unwrap();
        let children = [
            AdviceChild::Recursive(&root.frame),
            AdviceChild::Recursive(&changed_frame),
        ];
        assert!(aggregator::encode_produced_advice(&children, POLICY).is_ok());
        assert!(aggregator::encode_advice(&children, POLICY).is_err());
        assert_eq!(
            node.proof
                .windows(sibling_bytes.len())
                .filter(|window| *window == sibling_bytes)
                .count(),
            1
        );
        assert!(matches!(
            verify(&changed_proof),
            Err(BinaryJoltVerifierError::Advice(AdviceError::Opening(
                WhirError::MerkleAuthentication { level: 0 }
            )))
        ));
    });
}

// keep: (e) the base loader rejects a current key and proof prefix from a foreign registration
#[test]
fn fresh_root_refuses_foreign_base_registration_at_admission() {
    let root = fresh::root();
    let inputs = root.inputs(&root.frame);
    let request = Request::parse(inputs.request, inputs.context).unwrap();
    let foreign_key = fresh::foreign_base_key();
    let row = rows::advice_fixture(request.configuration()).unwrap();
    let admission = Admission::admit(DescriptorPolicy::experimental(), &row.encode()).unwrap();
    assert!(ProgramKey::<WhirBits>::from_bytes_descriptor(
        &(),
        row.digest(),
        foreign_key,
        &admission,
    )
    .is_ok());
    let mut context = inputs.context.to_vec();
    let key_at = embedded_offset(inputs.context, request.key);
    context[key_at - 8..key_at].copy_from_slice(&(foreign_key.len() as u64).to_le_bytes());
    let _ = context.splice(
        key_at..key_at + request.key.len(),
        foreign_key.iter().copied(),
    );
    let mut changed = request.replace_context(&context).unwrap();
    let expected = registered_key_prefix(request.key).unwrap().0;
    let registration_at =
        embedded_offset(&changed, request.proof) + embedded_offset(request.proof, &expected.0);
    changed[registration_at..registration_at + row.digest().0.len()]
        .copy_from_slice(&row.digest().0);
    assert!(Request::parse(&changed, &context).is_ok());
    assert!(matches!(
        verify(&RootInputs {
            context: &context,
            request: &changed,
            ..inputs
        }),
        Err(RootError::Admission(74))
    ));
}

// keep: (e) replayed Node counts must agree with the proof before decoding
#[test]
fn canonical_advised_single_rejects_an_off_shape_header() {
    let root = fresh::aggregate_root();
    assert!(verify(&root.inputs(&root.frame)).is_ok());
    let row = node_descriptor().unwrap();
    let admission = Admission::admit(DescriptorPolicy::release(), &row.encode()).unwrap();
    Child::parse(&root.frame)
        .unwrap()
        .with_node_using(
            &admission,
            |pp| {
                pp.with_required_scoped_node_counts(
                    [0; MOpcode::ALL.len()],
                    row.fields().sizes.trace_bits,
                )
            },
            |node| {
                let receipt = decode_output(&node.statement.device.outputs).unwrap();
                let context = NodeContext::from_bytes(&receipt.context).unwrap();
                let mut decoded = false;
                let result = context.verify_child(node, || decoded = true);
                assert!(!decoded, "decoded a mismatched MUL count");
                assert!(matches!(
                    result,
                    Err(JoinError::Chunk { source, .. })
                        if matches!(
                            *source,
                            BinaryJoltVerifierError::InvalidHeader(DomainError::Context(
                                "canonical node shape"
                            ))
                        )
                ));
                Ok(())
            },
        )
        .unwrap();
}

fn verify_two_key_root(
    root: &Root,
    keys: RecursiveKeys,
) -> Result<VerifiedInterval<AuthenticatedNode>, JoinError> {
    let inputs = root.inputs(&root.frame);
    let request = Request::parse(inputs.request, inputs.context).unwrap();
    with_root_node(root, |node| {
        recursion_root::with_group_context(
            &request,
            ContextKeys::Legacy(&keys.as_array()),
            |group, common, parameters| {
                let gamma = group.canonical_context(parameters, Some(common)).unwrap();
                Ok(compose(
                    RootRequest {
                        context: group,
                        expected_gamma: &gamma,
                        keys,
                        proof: node,
                    },
                    NoObserver,
                ))
            },
        )
        .unwrap()
    })
}

// keep: (a) the shared root verifier binds independently trusted key slots and the full interval
#[test]
fn shared_root_verifies_with_distinct_group_and_upper_keys() {
    let root = fresh::root();
    let verified = verify_two_key_root(root, root.legacy_keys()).unwrap();
    let receipt = verified.receipt();
    assert_eq!((receipt.start, receipt.end), (0, 2));
    assert_ne!(root.legacy_keys().group, root.legacy_keys().upper);
    // The two programs now share a registration. The context still binds each key.
    assert_eq!(
        registered_key_prefix(root.group_key()).unwrap().0,
        registered_key_prefix(&root.upper_key).unwrap().0
    );
    let inputs = RootInputs {
        keys: RootKeys::GroupAndUnion {
            group: &root.upper_key,
            upper: &root.upper_key,
        },
        ..root.inputs(&root.frame)
    };
    assert!(matches!(verify(&inputs), Err(RootError::Verify(92))));
}

#[test]
fn refuses_the_root_with_one_proof_bit_flipped() {
    let root = &fresh::aggregate_root();
    assert!(verify(&root.inputs(&root.frame)).is_ok());
    let changed = change_root(root, |node| {
        let mut proof = node.proof.to_vec();
        let middle = proof.len() / 2;
        proof[middle] ^= 1;
        encode_child(&root.upper_key, node.statement, &proof).unwrap()
    });
    assert!(matches!(
        verify(&root.inputs(&changed)),
        Err(RootError::Verify(92))
    ));
}

#[test]
fn refuses_the_two_chunk_root_under_a_different_current_key() {
    let root = fresh::root();
    let row = node_row(NodeKind::Upper).unwrap();
    let admission = Admission::admit(DescriptorPolicy::experimental(), &row.encode()).unwrap();
    let other = ProgramKey::<WhirBits>::from_bytes_descriptor(
        &(),
        row.digest(),
        &root.other_upper_key,
        &admission,
    )
    .unwrap();
    assert_ne!(&root.legacy_keys().upper, other.digest());
    let keys = RecursiveKeys {
        upper: *other.digest(),
        ..root.legacy_keys()
    };
    assert!(matches!(
        verify_two_key_root(root, keys),
        Err(JoinError::NodeKey)
    ));
}

// keep: (e) the root must bind the trusted node key
#[test]
fn refuses_the_aggregate_root_under_a_different_current_aggregate_key() {
    let root = fresh::aggregate_root();
    assert!(verify(&root.inputs(&root.frame)).is_ok());
    assert_ne!(root.upper_key, root.other_upper_key);
    let inputs = RootInputs {
        keys: RootKeys::Node {
            key: &root.other_upper_key,
        },
        ..root.inputs(&root.frame)
    };
    assert!(matches!(verify(&inputs), Err(RootError::Verify(92))));
}

fn with_root_node<T>(root: &Root, run: impl FnOnce(NodeProof<'_, WhirBits>) -> T) -> T {
    let row = match root.inputs(&root.frame).keys {
        RootKeys::Node { .. } => node_descriptor(),
        RootKeys::GroupAndUnion { .. } => node_row(NodeKind::Upper),
    }
    .unwrap();
    let admission = Admission::admit(DescriptorPolicy::release(), &row.encode()).unwrap();
    Child::parse(&root.frame)
        .unwrap()
        .with_node_using(&admission, |pp| pp, |node| Ok(run(node)))
        .unwrap()
}

fn change_root(root: &Root, change: impl FnOnce(NodeProof<'_, WhirBits>) -> Vec<u8>) -> Vec<u8> {
    with_root_node(root, change)
}

// keep: (e) a valid recursive proof cannot authenticate a child under a different context
#[test]
fn node_rejects_authentic_child_under_another_context() {
    let root = fresh::aggregate_root();
    with_root_node(root, |node| {
        let mut receipt = decode_output(&node.statement.device.outputs).unwrap();
        let input = NodePublicInput::parse(&node.statement.device.inputs).unwrap();
        assert_eq!(input.context, receipt.context);
        let trusted = NodeContext::from_bytes(input.context).unwrap();
        let verify = |statement| {
            trusted.verify_child(
                NodeProof {
                    preprocessing: node.preprocessing,
                    statement,
                    proof: node.proof,
                },
                || {},
            )
        };
        assert!(verify(node.statement).is_ok());
        let mut foreign = receipt.context.clone();
        // The base frame ends with the advice policy and the absent halt flag.
        let base_len = u32::from_le_bytes(*foreign.first_chunk().unwrap()) as usize;
        assert_eq!(&foreign[base_len + 2..base_len + 4], &[1, 0]);
        foreign[base_len + 2] = 2;
        assert_eq!(
            NodeContext::from_bytes(&foreign).unwrap().keys(),
            trusted.keys()
        );
        let mut wrong_input = node.statement.clone();
        wrong_input.device.inputs = NodePublicInput {
            context: &foreign,
            ..input
        }
        .to_bytes()
        .unwrap();
        assert!(matches!(verify(&wrong_input), Err(JoinError::NodeContext)));
        let mut wrong_receipt = node.statement.clone();
        receipt.context = foreign;
        wrong_receipt.device.outputs = encode_output(&receipt).unwrap();
        assert!(matches!(
            verify(&wrong_receipt),
            Err(JoinError::NodeContext)
        ));
    });
}

// keep: (e) checks the key and context epochs independently at the root boundary
#[test]
fn root_rejects_foreign_key_and_receipt_context_epochs() {
    let root = fresh::aggregate_root();
    assert!(verify(&root.inputs(&root.frame)).is_ok());
    let foreign = (FORMAT_EPOCH ^ 0x0100_0000).to_le_bytes();
    let mut key = root.upper_key.clone();
    key[PREFIX_BYTES - 5..PREFIX_BYTES - 1].copy_from_slice(&foreign);
    let changed = change_root(root, |node| {
        encode_child(&key, node.statement, node.proof).unwrap()
    });
    assert_eq!(
        verify(&root.inputs(&changed)).err(),
        Some(RootError::Frame(FrameError::Format {
            status: 91,
            error: FormatError::WrongEpoch {
                expected: FORMAT_EPOCH,
                received: u32::from_le_bytes(foreign),
            },
        }))
    );
    assert!(matches!(
        verify(&RootInputs {
            keys: RootKeys::Node { key: &key },
            ..root.inputs(&root.frame)
        }),
        Err(RootError::Key(NodeKind::Upper))
    ));

    let mut context = None;
    let changed = change_root(root, |node| {
        let mut receipt = decode_output(&node.statement.device.outputs).unwrap();
        let expected = receipt.context.clone();
        // Skip the base length and the two length-prefixed context tags.
        let skip = |bytes: &[u8]| {
            let len = u32::from_le_bytes(*bytes.first_chunk().unwrap()) as usize;
            size_of::<u32>() + len
        };
        let protocol_at = size_of::<u32>() + skip(&receipt.context[size_of::<u32>()..]);
        let epoch_at = protocol_at + skip(&receipt.context[protocol_at..]);
        receipt.context[epoch_at..epoch_at + foreign.len()].copy_from_slice(&foreign);
        let mut statement = node.statement.clone();
        statement.device.outputs = encode_output(&receipt).unwrap();
        assert!(matches!(
            NodeContext::from_bytes(&expected).unwrap().verify_child(
                NodeProof {
                    statement: &statement,
                    ..node
                },
                || {},
            ),
            Err(JoinError::Format(FormatError::WrongEpoch { expected: FORMAT_EPOCH, received }))
                if received == u32::from_le_bytes(foreign)
        ));
        context = Some(expected);
        encode_child(&root.upper_key, &statement, node.proof).unwrap()
    });
    let frame_error = || FrameError::Format {
        status: 90,
        error: FormatError::WrongEpoch {
            expected: FORMAT_EPOCH,
            received: u32::from_le_bytes(foreign),
        },
    };
    let keys = RootKeys::Node { key: &[] };
    let (result, allocations) = watch(|| {
        verify(&RootInputs {
            keys,
            ..root.inputs(&changed)
        })
    });
    assert_eq!(result.err(), Some(RootError::Frame(frame_error())));
    assert_eq!(allocations, 0, "foreign receipt allocated");

    let advice = recursion_union::encode_stream(&[&changed]).unwrap();
    let public = NodePublicInput {
        context: &context.unwrap(),
        advice_bytes: advice.len() as u64,
    }
    .to_bytes()
    .unwrap();
    let (result, allocations) = watch(|| recursion_union::verify_child(&public, &advice, |_| {}));
    assert_eq!(result.err(), Some(frame_error().status()));
    assert_eq!(allocations, 0, "foreign child receipt allocated");
}

include!("preflight.rs");
include!("group.rs");
