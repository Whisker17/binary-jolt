use std::marker::PhantomData;

use binary_jolt_arith::keccak::KeccakPartition;
use binary_jolt_arith::LOG_SHEET_COLUMNS;
use binary_jolt_prover::prover::FrontTicketKey;
use binary_jolt_verifier::bitz::auxiliary::AuxSource;
use binary_jolt_verifier::bitz::bridge::ports::PortProvider;
use binary_jolt_verifier::bitz::plan::{AuxRoot, BitzVersion, Levels};
use binary_jolt_verifier::commitment::BitsWire;
use binary_jolt_verifier::stages::reduce::cycles::columns::ColumnsClaim;
use binary_jolt_verifier::transcript::recorded_fixture;
use binary_jolt_verifier::whir::wire::WhirCommitment;
use jolt_field::F128;

use super::sample_plan_and_placement;
use crate::backend::bitz::AbsenceReceipt;
use crate::backend::front::setup::{
    ArithmeticRoute, AuxProofRanges, BridgeExit, ByteRange, ComposeHandoff, EventId, FrontError,
    IssuedFrontSpec, Lease, MainOpenReceipt, NativeAndTicks, ProofArena, ProofRanges,
    ProviderCheck, RawArithmeticSpec, RawAuxSpec, RawLease, ReceiptId, RegisteredRam, RegisteredX,
    RegistrationReceipt, ResidentFront, ResidentFrontAdapter, TicketRegistry, VerifiedAuxOpening,
    ZHistoryExpectation,
};
use crate::backend::outer::ResidentOuterAdapter;

fn sample_key(arena: u64, generation: u64) -> FrontTicketKey {
    FrontTicketKey {
        descriptor: [1; 32],
        statement: [2; 32],
        program: [3; 32],
        suite: 1,
        placement: [4; 32],
        plan: 11,
        proof: 7,
        cut: 1,
        arena,
        generation,
    }
}

fn raw_lease(region: &'static str, offset: u64, len: u64) -> RawLease {
    RawLease {
        region,
        offset,
        len,
        ready: EventId(1),
        last_reader: EventId(9),
    }
}

fn sample_spec(key: FrontTicketKey, with_arith: bool) -> IssuedFrontSpec {
    let arithmetic = with_arith.then(|| RawArithmeticSpec {
        plan_id: 11,
        route: ArithmeticRoute::Integer,
        wire: ProofRanges {
            arithmetic: ByteRange { offset: 0, len: 64 },
            ticks: Some(ByteRange {
                offset: 64,
                len: 32,
            }),
        },
        records: raw_lease("records", 512, 256),
        decoder: raw_lease("decoder", 768, 256),
        native: raw_lease("native", 1024, 256),
        bigint_native: None,
        auxiliary: None,
        sparse: raw_lease("sparse", 1280, 256),
        advice: raw_lease("advice", 1536, 256),
        normalized_identities: vec![10, 20],
        decoder_separated: true,
    });
    IssuedFrontSpec {
        key,
        ready: EventId(1),
        duplex: raw_lease("duplex", 256, 256),
        writer_ranges: ProofRanges {
            arithmetic: ByteRange { offset: 0, len: 64 },
            ticks: Some(ByteRange {
                offset: 64,
                len: 32,
            }),
        },
        arithmetic,
        aux: RawAuxSpec::Absent,
    }
}

pub(super) fn check_transitions() {
    let arena = ProofArena::new(42, 64 * 1024).unwrap();
    let registry = TicketRegistry::new(42);
    let (_, plan) = sample_plan_and_placement();
    let key = sample_key(42, 1);

    // Dropped ticket invalidates its slot without leaking writer ownership.
    let dropped = registry.issue(sample_spec(key, false)).unwrap();
    drop(dropped);
    assert_eq!(registry.invalidated_slots(), 1);

    // Foreign registry/arena rejection.
    let foreign_arena = ProofArena::new(99, 64 * 1024).unwrap();
    let ticket = registry.issue(sample_spec(key, false)).unwrap();
    assert_eq!(
        ResidentFrontAdapter::resolve(&registry, ticket, &foreign_arena).unwrap_err(),
        FrontError::ForeignArena
    );

    // K-only empty arithmetic front lifecycle through open.
    let ticket = registry.issue(sample_spec(key, false)).unwrap();
    let front = ResidentFrontAdapter::resolve(&registry, ticket, &arena).unwrap();
    let validated = ResidentFrontAdapter::validate_front(front, None, None).unwrap();
    let provider = ProviderCheck {
        provider: PortProvider::Keccak(KeccakPartition::Sponge),
        words: 25,
        log_records: 9,
        live: 5,
        max_cycle: 100,
    };
    let z_hist = ZHistoryExpectation {
        trace_len: 512,
        providers: vec![provider],
    };
    let k_ram = RegisteredRam {
        key,
        gathers: [
            Lease::new(key, &arena, "k.g0", 2048, 256, EventId(2), EventId(8)).unwrap(),
            Lease::new(key, &arena, "k.g1", 2304, 256, EventId(2), EventId(8)).unwrap(),
        ],
        geometry: Lease::new(key, &arena, "k.geom", 2560, 256, EventId(2), EventId(8)).unwrap(),
        providers: Lease::new(key, &arena, "k.prov", 2816, 256, EventId(2), EventId(8)).unwrap(),
        bigint_ported: 0,
        trace: 512,
        claims: Lease::new(key, &arena, "k.claims", 3072, 256, EventId(2), EventId(8)).unwrap(),
        receipt: ReceiptId {
            id: 2,
            generation: 1,
        },
    };
    let ready = ResidentFrontAdapter::compose(
        validated,
        ComposeHandoff {
            bridge: None,
            keccak: Some(NativeAndTicks {
                key,
                native_range: ByteRange {
                    offset: 128,
                    len: 16,
                },
                ticks_range: ByteRange {
                    offset: 144,
                    len: 16,
                },
                pending_split_consumed: true,
                providers: vec![provider],
                completion: ReceiptId {
                    id: 1,
                    generation: 1,
                },
                _arena: PhantomData,
            }),
            ram: Some((k_ram, BridgeExit::Absent(AbsenceReceipt::new(1)))),
            z_history: Some(z_hist.clone()),
            vector_delta: 2,
            shared_ticks: false,
            registration_scheduled: false,
        },
    )
    .unwrap();
    let outer_adapter = ResidentOuterAdapter::new(0, None).unwrap();
    let mut reduced = ready
        .finish_outer_hosted(
            outer_adapter,
            &[],
            ReceiptId {
                id: 3,
                generation: 1,
            },
        )
        .unwrap();
    reduced.record_batch_receipt("router.slots").unwrap();
    reduced.record_batch_receipt("reduce.cycles").unwrap();
    let (writer, arith_ranges) = ResidentFrontAdapter::open(
        reduced,
        MainOpenReceipt {
            key,
            receipt: ReceiptId {
                id: 4,
                generation: 1,
            },
            auxiliary_opening: None,
            auxiliary_proof_ranges: None,
            required_batches: vec!["router.slots", "reduce.cycles"],
        },
    )
    .unwrap();
    assert!(arith_ranges.is_none());
    assert!(writer.has_receipt("open.sealed"));
    drop(writer);

    // Different generations cannot acquire writers over overlapping arena ranges.
    let g_a = sample_key(42, 20);
    let g_b = sample_key(42, 21);
    let ta = registry.issue(sample_spec(g_a, false)).unwrap();
    let tb = registry.issue(sample_spec(g_b, false)).unwrap();
    let fa = ResidentFrontAdapter::resolve(&registry, ta, &arena).unwrap();
    assert_eq!(
        ResidentFrontAdapter::resolve(&registry, tb, &arena).unwrap_err(),
        FrontError::LeaseOverlap
    );
    drop(fa);

    // Malformed hosted outer outcomes poison the generation before releasing the writer.
    let g_bad_outer = sample_key(42, 22);
    let t_bo = registry.issue(sample_spec(g_bad_outer, false)).unwrap();
    let f_bo = ResidentFrontAdapter::resolve(&registry, t_bo, &arena).unwrap();
    let v_bo = ResidentFrontAdapter::validate_front(f_bo, None, None).unwrap();
    let r_bo = ResidentFrontAdapter::compose(
        v_bo,
        ComposeHandoff {
            bridge: None,
            keccak: None,
            ram: None,
            z_history: None,
            vector_delta: 0,
            shared_ticks: false,
            registration_scheduled: false,
        },
    )
    .unwrap();
    let expect_one = ResidentOuterAdapter::new(1, None).unwrap();
    assert_eq!(
        r_bo.finish_outer_hosted(
            expect_one,
            &[],
            ReceiptId {
                id: 30,
                generation: 22,
            },
        )
        .unwrap_err(),
        FrontError::OuterOutcomeCount
    );
    assert!(arena.is_poisoned(22));

    // Occupied arithmetic + Xbigint bridge + outer adapter + missing batch receipt check.
    let key2 = sample_key(42, 2);
    let ticket2 = registry.issue(sample_spec(key2, true)).unwrap();
    let front2 = ResidentFrontAdapter::resolve(&registry, ticket2, &arena).unwrap();
    let validated2 = ResidentFrontAdapter::validate_front(front2, Some(&plan), None).unwrap();
    let reg_x = RegisteredX {
        key: key2,
        placement: [4; 32],
        gathers: Lease::new(key2, &arena, "x.g", 4096, 256, EventId(2), EventId(8)).unwrap(),
        coefficients: Lease::new(key2, &arena, "x.c", 4352, 256, EventId(2), EventId(8)).unwrap(),
        tensors: Lease::new(key2, &arena, "x.t", 4608, 256, EventId(2), EventId(8)).unwrap(),
        completion: ReceiptId {
            id: 5,
            generation: 2,
        },
    };
    let ready2 = ResidentFrontAdapter::compose(
        validated2,
        ComposeHandoff {
            bridge: Some((reg_x, RegistrationReceipt::new(2))),
            keccak: None,
            ram: None,
            z_history: None,
            vector_delta: 1,
            shared_ticks: false,
            registration_scheduled: true,
        },
    )
    .unwrap();
    let mut outer2 = ResidentOuterAdapter::new(1, None).unwrap();
    outer2.consume_borrows().unwrap();
    let outcomes2 = outer2
        .into_point_claims(
            &[(vec![F128::from_raw(3); 4], vec![F128::from_raw(5); 3])],
            ReceiptId {
                id: 6,
                generation: 2,
            },
        )
        .unwrap();
    let reduced2 = ResidentFrontAdapter::finish_outer(ready2, outcomes2).unwrap();
    assert_eq!(reduced2.sparse_outcomes().len(), 1);
    assert_eq!(
        reduced2.sparse_outcomes()[0].output_claims,
        vec![F128::from_raw(5); 3]
    );
    assert_eq!(
        ResidentFrontAdapter::open(
            reduced2,
            MainOpenReceipt {
                key: key2,
                receipt: ReceiptId {
                    id: 7,
                    generation: 2,
                },
                auxiliary_opening: None,
                auxiliary_proof_ranges: None,
                required_batches: vec!["reduce.cycles"],
            },
        )
        .unwrap_err(),
        FrontError::MissingBatchReceipt("reduce.cycles")
    );
    assert!(arena.is_poisoned(2));

    // Invalid sparse endpoint count (outside {3, 7, 8}) fails finish_outer and poisons generation.
    let key_bad_sparse = sample_key(42, 23);
    let t_bs = registry.issue(sample_spec(key_bad_sparse, true)).unwrap();
    let f_bs = ResidentFrontAdapter::resolve(&registry, t_bs, &arena).unwrap();
    let v_bs = ResidentFrontAdapter::validate_front(f_bs, Some(&plan), None).unwrap();
    let r_bs = ResidentFrontAdapter::compose(
        v_bs,
        ComposeHandoff {
            bridge: None,
            keccak: None,
            ram: None,
            z_history: None,
            vector_delta: 0,
            shared_ticks: false,
            registration_scheduled: false,
        },
    )
    .unwrap();
    let mut outer_bs = ResidentOuterAdapter::new(1, None).unwrap();
    outer_bs.consume_borrows().unwrap();
    let bad_sparse = outer_bs
        .into_point_claims(
            &[(vec![F128::from_raw(3); 4], vec![F128::from_raw(5); 2])],
            ReceiptId {
                id: 31,
                generation: 23,
            },
        )
        .unwrap();
    assert_eq!(
        ResidentFrontAdapter::finish_outer(r_bs, bad_sparse).unwrap_err(),
        FrontError::OuterOutcomeCount
    );
    assert!(arena.is_poisoned(23));

    // Occupied Bigint + Keccak native (9) -> Xbigint (10) -> Keccak RAM (11) shared registration order check.
    let key_shared = sample_key(42, 4);
    let mut shared_spec = sample_spec(key_shared, true);
    shared_spec.arithmetic.as_mut().unwrap().route = ArithmeticRoute::Bigint;
    let ticket_s = registry.issue(shared_spec).unwrap();
    let front_s = ResidentFrontAdapter::resolve(&registry, ticket_s, &arena).unwrap();
    let val_s = ResidentFrontAdapter::validate_front(front_s, Some(&plan), None).unwrap();
    let reg_x_s = RegisteredX {
        key: key_shared,
        placement: [4; 32],
        gathers: Lease::new(key_shared, &arena, "x.g", 4096, 256, EventId(2), EventId(8)).unwrap(),
        coefficients: Lease::new(key_shared, &arena, "x.c", 4352, 256, EventId(2), EventId(8))
            .unwrap(),
        tensors: Lease::new(key_shared, &arena, "x.t", 4608, 256, EventId(2), EventId(8)).unwrap(),
        completion: ReceiptId {
            id: 10,
            generation: 4,
        },
    };
    let k_ram_s = RegisteredRam {
        key: key_shared,
        gathers: [
            Lease::new(
                key_shared,
                &arena,
                "k.g0",
                2048,
                256,
                EventId(2),
                EventId(8),
            )
            .unwrap(),
            Lease::new(
                key_shared,
                &arena,
                "k.g1",
                2304,
                256,
                EventId(2),
                EventId(8),
            )
            .unwrap(),
        ],
        geometry: Lease::new(
            key_shared,
            &arena,
            "k.geom",
            2560,
            256,
            EventId(2),
            EventId(8),
        )
        .unwrap(),
        providers: Lease::new(
            key_shared,
            &arena,
            "k.prov",
            2816,
            256,
            EventId(2),
            EventId(8),
        )
        .unwrap(),
        bigint_ported: 1,
        trace: 512,
        claims: Lease::new(
            key_shared,
            &arena,
            "k.claims",
            3072,
            256,
            EventId(2),
            EventId(8),
        )
        .unwrap(),
        receipt: ReceiptId {
            id: 11,
            generation: 4,
        },
    };
    let reg_receipt = RegistrationReceipt::new(4);
    let ready_s = ResidentFrontAdapter::compose(
        val_s,
        ComposeHandoff {
            bridge: Some((reg_x_s, reg_receipt)),
            keccak: Some(NativeAndTicks {
                key: key_shared,
                native_range: ByteRange {
                    offset: 128,
                    len: 16,
                },
                ticks_range: ByteRange {
                    offset: 144,
                    len: 16,
                },
                pending_split_consumed: true,
                providers: vec![provider],
                completion: ReceiptId {
                    id: 9,
                    generation: 4,
                },
                _arena: PhantomData,
            }),
            ram: Some((k_ram_s, BridgeExit::Registered(reg_receipt))),
            z_history: Some(z_hist.clone()),
            vector_delta: 3,
            shared_ticks: true,
            registration_scheduled: true,
        },
    )
    .unwrap();
    assert!(ready_s.writer.has_receipt("x.registered"));
    assert!(ready_s.writer.has_receipt("k.ram_registered"));
    drop(ready_s);

    // Out-of-order Keccak native (11) -> Xbigint (9) -> Keccak RAM (10) in shared mode fails closed and poisons.
    let key_ooo = sample_key(42, 5);
    let mut ooo_spec = sample_spec(key_ooo, true);
    ooo_spec.arithmetic.as_mut().unwrap().route = ArithmeticRoute::Bigint;
    let t_ooo = registry.issue(ooo_spec).unwrap();
    let f_ooo = ResidentFrontAdapter::resolve(&registry, t_ooo, &arena).unwrap();
    let v_ooo = ResidentFrontAdapter::validate_front(f_ooo, Some(&plan), None).unwrap();
    let reg_x_ooo = RegisteredX {
        key: key_ooo,
        placement: [4; 32],
        gathers: Lease::new(key_ooo, &arena, "x.g", 4096, 256, EventId(2), EventId(8)).unwrap(),
        coefficients: Lease::new(key_ooo, &arena, "x.c", 4352, 256, EventId(2), EventId(8))
            .unwrap(),
        tensors: Lease::new(key_ooo, &arena, "x.t", 4608, 256, EventId(2), EventId(8)).unwrap(),
        completion: ReceiptId {
            id: 9,
            generation: 5,
        },
    };
    let k_ram_ooo = RegisteredRam {
        key: key_ooo,
        gathers: [
            Lease::new(key_ooo, &arena, "k.g0", 2048, 256, EventId(2), EventId(8)).unwrap(),
            Lease::new(key_ooo, &arena, "k.g1", 2304, 256, EventId(2), EventId(8)).unwrap(),
        ],
        geometry: Lease::new(key_ooo, &arena, "k.geom", 2560, 256, EventId(2), EventId(8)).unwrap(),
        providers: Lease::new(key_ooo, &arena, "k.prov", 2816, 256, EventId(2), EventId(8))
            .unwrap(),
        bigint_ported: 1,
        trace: 512,
        claims: Lease::new(
            key_ooo,
            &arena,
            "k.claims",
            3072,
            256,
            EventId(2),
            EventId(8),
        )
        .unwrap(),
        receipt: ReceiptId {
            id: 10,
            generation: 5,
        },
    };
    let rr_ooo = RegistrationReceipt::new(5);
    assert_eq!(
        ResidentFrontAdapter::compose(
            v_ooo,
            ComposeHandoff {
                bridge: Some((reg_x_ooo, rr_ooo)),
                keccak: Some(NativeAndTicks {
                    key: key_ooo,
                    native_range: ByteRange {
                        offset: 128,
                        len: 16,
                    },
                    ticks_range: ByteRange {
                        offset: 144,
                        len: 16,
                    },
                    pending_split_consumed: true,
                    providers: vec![provider],
                    completion: ReceiptId {
                        id: 11,
                        generation: 5,
                    },
                    _arena: PhantomData,
                }),
                ram: Some((k_ram_ooo, BridgeExit::Registered(rr_ooo))),
                z_history: Some(z_hist.clone()),
                vector_delta: 3,
                shared_ticks: true,
                registration_scheduled: true,
            },
        )
        .unwrap_err(),
        FrontError::RegistrationOrder
    );
    assert!(arena.is_poisoned(5));

    // Missing Z history with Keccak, wrong bridge placement, and foreign nested lease fail closed.
    let key_noz = sample_key(42, 24);
    let t_noz = registry.issue(sample_spec(key_noz, false)).unwrap();
    let f_noz = ResidentFrontAdapter::resolve(&registry, t_noz, &arena).unwrap();
    let v_noz = ResidentFrontAdapter::validate_front(f_noz, None, None).unwrap();
    let k_ram_noz = RegisteredRam {
        key: key_noz,
        gathers: [
            Lease::new(key_noz, &arena, "k.g0", 2048, 256, EventId(2), EventId(8)).unwrap(),
            Lease::new(key_noz, &arena, "k.g1", 2304, 256, EventId(2), EventId(8)).unwrap(),
        ],
        geometry: Lease::new(key_noz, &arena, "k.geom", 2560, 256, EventId(2), EventId(8)).unwrap(),
        providers: Lease::new(key_noz, &arena, "k.prov", 2816, 256, EventId(2), EventId(8))
            .unwrap(),
        bigint_ported: 0,
        trace: 512,
        claims: Lease::new(
            key_noz,
            &arena,
            "k.claims",
            3072,
            256,
            EventId(2),
            EventId(8),
        )
        .unwrap(),
        receipt: ReceiptId {
            id: 41,
            generation: 24,
        },
    };
    assert_eq!(
        ResidentFrontAdapter::compose(
            v_noz,
            ComposeHandoff {
                bridge: None,
                keccak: Some(NativeAndTicks {
                    key: key_noz,
                    native_range: ByteRange {
                        offset: 128,
                        len: 16,
                    },
                    ticks_range: ByteRange {
                        offset: 144,
                        len: 16,
                    },
                    pending_split_consumed: true,
                    providers: vec![provider],
                    completion: ReceiptId {
                        id: 40,
                        generation: 24,
                    },
                    _arena: PhantomData,
                }),
                ram: Some((k_ram_noz, BridgeExit::Absent(AbsenceReceipt::new(24)))),
                z_history: None,
                vector_delta: 0,
                shared_ticks: false,
                registration_scheduled: false,
            },
        )
        .unwrap_err(),
        FrontError::ProviderMismatch
    );
    assert!(arena.is_poisoned(24));

    // A matching history cannot authorize a record exponent above the local limit.
    let key_bad_exp = sample_key(42, 28);
    let t_be = registry.issue(sample_spec(key_bad_exp, false)).unwrap();
    let f_be = ResidentFrontAdapter::resolve(&registry, t_be, &arena).unwrap();
    let v_be = ResidentFrontAdapter::validate_front(f_be, None, None).unwrap();
    let bad_provider = ProviderCheck {
        log_records: 33,
        ..provider
    };
    let bad_hist = ZHistoryExpectation {
        trace_len: 512,
        providers: vec![bad_provider],
    };
    let k_ram_be = RegisteredRam {
        key: key_bad_exp,
        gathers: [
            Lease::new(
                key_bad_exp,
                &arena,
                "k.g0",
                2048,
                256,
                EventId(2),
                EventId(8),
            )
            .unwrap(),
            Lease::new(
                key_bad_exp,
                &arena,
                "k.g1",
                2304,
                256,
                EventId(2),
                EventId(8),
            )
            .unwrap(),
        ],
        geometry: Lease::new(
            key_bad_exp,
            &arena,
            "k.geom",
            2560,
            256,
            EventId(2),
            EventId(8),
        )
        .unwrap(),
        providers: Lease::new(
            key_bad_exp,
            &arena,
            "k.prov",
            2816,
            256,
            EventId(2),
            EventId(8),
        )
        .unwrap(),
        bigint_ported: 0,
        trace: 512,
        claims: Lease::new(
            key_bad_exp,
            &arena,
            "k.claims",
            3072,
            256,
            EventId(2),
            EventId(8),
        )
        .unwrap(),
        receipt: ReceiptId {
            id: 42,
            generation: 28,
        },
    };
    assert_eq!(
        ResidentFrontAdapter::compose(
            v_be,
            ComposeHandoff {
                bridge: None,
                keccak: Some(NativeAndTicks {
                    key: key_bad_exp,
                    native_range: ByteRange {
                        offset: 128,
                        len: 16,
                    },
                    ticks_range: ByteRange {
                        offset: 144,
                        len: 16,
                    },
                    pending_split_consumed: true,
                    providers: vec![bad_provider],
                    completion: ReceiptId {
                        id: 41,
                        generation: 28,
                    },
                    _arena: PhantomData,
                }),
                ram: Some((k_ram_be, BridgeExit::Absent(AbsenceReceipt::new(28)))),
                z_history: Some(bad_hist),
                vector_delta: 0,
                shared_ticks: false,
                registration_scheduled: false,
            },
        )
        .unwrap_err(),
        FrontError::ProviderMismatch
    );
    assert!(arena.is_poisoned(28));

    let key_bad_x = sample_key(42, 25);
    let t_bx = registry.issue(sample_spec(key_bad_x, true)).unwrap();
    let f_bx = ResidentFrontAdapter::resolve(&registry, t_bx, &arena).unwrap();
    let v_bx = ResidentFrontAdapter::validate_front(f_bx, Some(&plan), None).unwrap();
    let bad_reg_x = RegisteredX {
        key: key_bad_x,
        placement: [9; 32],
        gathers: Lease::new(key_bad_x, &arena, "x.g", 4096, 256, EventId(2), EventId(8)).unwrap(),
        coefficients: Lease::new(key_bad_x, &arena, "x.c", 4352, 256, EventId(2), EventId(8))
            .unwrap(),
        tensors: Lease::new(key_bad_x, &arena, "x.t", 4608, 256, EventId(2), EventId(8)).unwrap(),
        completion: ReceiptId {
            id: 42,
            generation: 25,
        },
    };
    assert_eq!(
        ResidentFrontAdapter::compose(
            v_bx,
            ComposeHandoff {
                bridge: Some((bad_reg_x, RegistrationReceipt::new(25))),
                keccak: None,
                ram: None,
                z_history: None,
                vector_delta: 0,
                shared_ticks: false,
                registration_scheduled: true,
            },
        )
        .unwrap_err(),
        FrontError::FrontMismatch
    );
    assert!(arena.is_poisoned(25));

    // Nested bridge lease from a distinct ProofArena with the SAME numeric id (42)
    // and larger capacity fails closed with ForeignArena (instance identity check).
    let same_id_arena = ProofArena::new(42, 128 * 1024).unwrap();
    let key_fl = sample_key(42, 27);
    let t_fl = registry.issue(sample_spec(key_fl, true)).unwrap();
    let f_fl = ResidentFrontAdapter::resolve(&registry, t_fl, &arena).unwrap();
    let v_fl = ResidentFrontAdapter::validate_front(f_fl, Some(&plan), None).unwrap();
    let foreign_reg_x = RegisteredX {
        key: key_fl,
        placement: [4; 32],
        gathers: Lease::new(
            key_fl,
            &same_id_arena,
            "x.g",
            96 * 1024,
            256,
            EventId(2),
            EventId(8),
        )
        .unwrap(),
        coefficients: Lease::new(key_fl, &arena, "x.c", 4352, 256, EventId(2), EventId(8)).unwrap(),
        tensors: Lease::new(key_fl, &arena, "x.t", 4608, 256, EventId(2), EventId(8)).unwrap(),
        completion: ReceiptId {
            id: 45,
            generation: 27,
        },
    };
    assert_eq!(
        ResidentFrontAdapter::compose(
            v_fl,
            ComposeHandoff {
                bridge: Some((foreign_reg_x, RegistrationReceipt::new(27))),
                keccak: None,
                ram: None,
                z_history: None,
                vector_delta: 0,
                shared_ticks: false,
                registration_scheduled: true,
            },
        )
        .unwrap_err(),
        FrontError::ForeignArena
    );
    assert!(arena.is_poisoned(27));

    // Overlapping Keccak proof range against arith.wire fails closed with LeaseOverlap.
    let key_ov = sample_key(42, 26);
    let t_ov = registry.issue(sample_spec(key_ov, false)).unwrap();
    let f_ov = ResidentFrontAdapter::resolve(&registry, t_ov, &arena).unwrap();
    let v_ov = ResidentFrontAdapter::validate_front(f_ov, None, None).unwrap();
    let k_ram_ov = RegisteredRam {
        key: key_ov,
        gathers: [
            Lease::new(key_ov, &arena, "k.g0", 2048, 256, EventId(2), EventId(8)).unwrap(),
            Lease::new(key_ov, &arena, "k.g1", 2304, 256, EventId(2), EventId(8)).unwrap(),
        ],
        geometry: Lease::new(key_ov, &arena, "k.geom", 2560, 256, EventId(2), EventId(8)).unwrap(),
        providers: Lease::new(key_ov, &arena, "k.prov", 2816, 256, EventId(2), EventId(8)).unwrap(),
        bigint_ported: 0,
        trace: 512,
        claims: Lease::new(
            key_ov,
            &arena,
            "k.claims",
            3072,
            256,
            EventId(2),
            EventId(8),
        )
        .unwrap(),
        receipt: ReceiptId {
            id: 44,
            generation: 26,
        },
    };
    assert_eq!(
        ResidentFrontAdapter::compose(
            v_ov,
            ComposeHandoff {
                bridge: None,
                keccak: Some(NativeAndTicks {
                    key: key_ov,
                    native_range: ByteRange { offset: 0, len: 16 },
                    ticks_range: ByteRange {
                        offset: 16,
                        len: 16,
                    },
                    pending_split_consumed: true,
                    providers: vec![provider],
                    completion: ReceiptId {
                        id: 43,
                        generation: 26,
                    },
                    _arena: PhantomData,
                }),
                ram: Some((k_ram_ov, BridgeExit::Absent(AbsenceReceipt::new(26)))),
                z_history: Some(z_hist),
                vector_delta: 0,
                shared_ticks: false,
                registration_scheduled: false,
            },
        )
        .unwrap_err(),
        FrontError::LeaseOverlap
    );
    assert!(arena.is_poisoned(26));

    // Auxiliary point split check at LOG_SHEET_COLUMNS rejects bad auxiliary root/point.
    let key3 = sample_key(42, 3);
    let levels = Levels::checked(16, &[8, 8], &BitzVersion::DEFAULT).unwrap();
    let aux_root = AuxRoot::planned(&levels, &BitzVersion::DEFAULT)
        .unwrap()
        .unwrap();
    let aux_source = AuxSource::new(&levels, Some(&aux_root)).unwrap().unwrap();
    let mut bad_aux_spec = sample_spec(key3, true);
    bad_aux_spec.arithmetic.as_mut().unwrap().auxiliary = Some(raw_lease("aux.t", 1792, 256));
    let commit_samples = aux_source.schedule().unwrap().commit_samples();
    let fake_root = WhirCommitment {
        parameters: aux_source.parameters(),
        root: [0x11; 32],
        samples: vec![F128::from_raw(0); commit_samples],
    };
    let mut root_bytes = Vec::new();
    BitsWire::write(&fake_root, &mut root_bytes);
    bad_aux_spec.aux = RawAuxSpec::Committed {
        source: aux_source.clone(),
        root_bytes,
        state: raw_lease("aux.whir", 2048, 256),
    };
    let ticket3 = registry.issue(bad_aux_spec).unwrap();
    let front3 = ResidentFrontAdapter::resolve(&registry, ticket3, &arena).unwrap();
    let validated3 =
        ResidentFrontAdapter::validate_front(front3, Some(&plan), Some(&aux_source)).unwrap();
    // Valid commitment shape passes validation; bad outer auxiliary point fails finish_outer.
    {
        let ready3 = ResidentFrontAdapter::compose(
            validated3,
            ComposeHandoff {
                bridge: None,
                keccak: None,
                ram: None,
                z_history: None,
                vector_delta: 0,
                shared_ticks: false,
                registration_scheduled: false,
            },
        )
        .unwrap();
        let aux_ranges = AuxProofRanges {
            commitment: ByteRange {
                offset: 256,
                len: 32,
            },
            partials: ByteRange {
                offset: 288,
                len: 64,
            },
            opening: ByteRange {
                offset: 352,
                len: 64,
            },
        };
        let mut outer3 = ResidentOuterAdapter::new(0, Some(aux_ranges)).unwrap();
        outer3.consume_borrows().unwrap();
        let outcomes3 = outer3
            .into_point_claims(
                &[(
                    vec![F128::from_raw(1); LOG_SHEET_COLUMNS + 1],
                    vec![F128::from_raw(0); 128],
                )],
                ReceiptId {
                    id: 8,
                    generation: 3,
                },
            )
            .unwrap();
        assert_eq!(
            ResidentFrontAdapter::finish_outer(ready3, outcomes3).unwrap_err(),
            FrontError::OuterPointShape
        );
    }

    // VerifiedAuxOpening rejects bogus opening bytes against a real committed root + ColumnsClaim.
    let mut c_tape = recorded_fixture(b"i3 aux commit");
    let mut o_tape = recorded_fixture(b"i3 aux open");
    let bad_claim = ColumnsClaim::new(
        vec![F128::from_raw(1); LOG_SHEET_COLUMNS],
        vec![F128::from_raw(2); aux_source.geometry().log_rows],
        [F128::from_raw(0); 128],
    );
    let mut fake_root_bytes = Vec::new();
    BitsWire::write(&fake_root, &mut fake_root_bytes);
    assert_eq!(
        VerifiedAuxOpening::verify(
            &aux_source,
            &fake_root_bytes,
            &bad_claim,
            &[0u8; 8],
            &mut c_tape,
            &mut o_tape,
        )
        .unwrap_err(),
        FrontError::OpeningInvalid
    );
}
