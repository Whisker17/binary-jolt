use super::ends_with_success;
#[cfg(all(unix, any(target_arch = "aarch64", target_arch = "x86_64")))]
use super::{GuestImage, HostNode, NodeKind};
use crate::{
    block_stream::tests::Child,
    node_rows::{host_row_cap, node_exponent, NodeRowsError},
};

#[test]
fn node_accepts_only_a_success_halt() {
    for (child, accepted) in [(Child::success(), true), (Child::ebreak(), false)] {
        let chunk = child.assemble();
        let bytecode = child.preprocessing.bytecode();
        let device = &chunk.statement().device;
        let final_pc = chunk.witness().final_pc();
        assert_eq!(
            ends_with_success(bytecode, device, final_pc, &[], &[]),
            accepted
        );
        assert!(!ends_with_success(bytecode, device, final_pc - 4, &[], &[]));
        let mut flipped = device.clone();
        flipped.panic ^= true;
        assert!(!ends_with_success(bytecode, &flipped, final_pc, &[], &[]));
    }
}

// keep: (b) a short Node takes the natural trace exponent even below T23
#[test]
fn node_exponent_follows_executed_rows() {
    for (rows, log_t) in [(5_202_583, 23), (3_758_780, 22), ((1 << 24) + 1, 25)] {
        assert_eq!(node_exponent(rows, host_row_cap()), Ok(log_t));
    }
}

// keep: (a) the protocol and host caps both apply after trace rounding
#[test]
fn node_exponent_refuses_trace_above_largest_accepted() {
    assert_eq!(
        node_exponent((1 << 26) + 1, usize::MAX),
        Err(NodeRowsError::AboveShape {
            log_T: 27,
            largest: 26
        })
    );
    assert_eq!(
        node_exponent((1 << 23) + 1, 1 << 23),
        Err(NodeRowsError::AboveCap {
            rows: 1 << 24,
            cap: 1 << 23
        })
    );
    for rows in [0, 1, usize::MAX / 2, usize::MAX / 2 + 2, usize::MAX] {
        let _ = node_exponent(rows, usize::MAX);
    }
}

// keep: (d) the node key binds a registration distinct from the archived registrations
#[test]
fn node_descriptor_is_its_own_registration_row() {
    use super::NodeKind;
    use crate::recursion_union::{node_descriptor, node_row};
    use binary_jolt_verifier::admission::descriptor::{rows, RegistrationDescriptor};

    let row = node_descriptor().unwrap();
    assert!(rows::is_node(&row));
    for kind in [NodeKind::Group, NodeKind::Upper] {
        assert_ne!(row.digest(), node_row(kind).unwrap().digest());
    }
    assert_eq!(RegistrationDescriptor::decode(&row.encode()).unwrap(), row);
}

// keep: (d) callers can distinguish the node guest's failure codes
#[test]
fn node_statuses_are_distinct() {
    use crate::recursion_union::Status;

    let statuses = [
        Status::Output,
        Status::Frame,
        Status::Admission,
        Status::Verification,
        Status::BlobPadding,
        Status::Context,
    ];
    let codes = statuses.map(|status| status as u64);
    for (index, code) in codes.iter().enumerate() {
        assert!(!codes.iter().skip(index + 1).any(|other| code == other));
    }
    assert!(!codes.contains(&94));
}

#[cfg(all(unix, any(target_arch = "aarch64", target_arch = "x86_64")))]
fn synthetic_host_node(salt: i32) -> HostNode {
    use binary_jolt_verifier::admission::descriptor::rows;
    HostNode::load(
        synthetic_image(salt, false),
        NodeKind::Upper,
        rows::node().unwrap(),
        None,
    )
    .unwrap()
    .prepared
}

#[cfg(all(unix, any(target_arch = "aarch64", target_arch = "x86_64")))]
pub(super) fn synthetic_image(salt: i32, copy_receipt: bool) -> GuestImage {
    use crate::{
        memory::{NODE_ADVICE_BYTES, UNION_PUBLIC_BYTES},
        provenance::sha256,
    };
    use binary_jolt_arith::KeccakCall;
    use binary_jolt_arith_test_support::asm;
    use binary_jolt_verifier::join::{
        group::{IntervalReceipt, Port},
        union::{encode_output, NODE_OUTPUT_BYTES},
    };
    use common::{
        constants::RAM_START_ADDRESS,
        jolt_device::{MemoryConfig, MemoryLayout},
    };
    use jolt_riscv::JOLT_SUCCESS_WORD;
    use serde_json::json;
    use tracer::emulator::elf_analyzer::test_elf::{build_elf64, StrtabOrder, TestSymbol};

    const ENTRY: u64 = RAM_START_ADDRESS;
    let imm = |op: u32, f3: u32, rd: u32, rs1: u32, v: i32| {
        (((v as u32) & 0xfff) << 20) | (rs1 << 15) | (f3 << 12) | (rd << 7) | op
    };
    let reg = |op: u32, f3: u32, f7: u32, rd: u32, rs1: u32, rs2: u32| {
        (f7 << 25) | (rs2 << 20) | (rs1 << 15) | (f3 << 12) | (rd << 7) | op
    };
    let st = |f3: u32, rs1: u32, rs2: u32, v: i32| {
        let v = v as u32;
        (((v >> 5) & 0x7f) << 25)
            | (rs2 << 20)
            | (rs1 << 15)
            | (f3 << 12)
            | ((v & 0x1f) << 7)
            | 0x23
    };
    let load_const = |words: &mut Vec<u32>, rd: u32, value: u64| {
        words.push(imm(0x13, 0, rd, 0, ((value >> 55) & 0x7ff) as i32));
        for shift in [44_u32, 33, 22, 11, 0] {
            words.push(imm(0x13, 1, rd, rd, 11));
            words.push(imm(0x13, 6, rd, rd, ((value >> shift) & 0x7ff) as i32));
        }
    };

    let layout = MemoryLayout::try_new(&MemoryConfig {
        max_input_size: UNION_PUBLIC_BYTES as u64,
        max_trusted_advice_size: 0,
        max_untrusted_advice_size: NODE_ADVICE_BYTES as u64,
        max_output_size: NODE_OUTPUT_BYTES as u64,
        stack_size: 0,
        heap_size: 0,
        program_size: Some(0),
    })
    .unwrap();
    let scratch = ENTRY + 0x40_000;
    let state = ENTRY + 0x40_200;
    let receipt = IntervalReceipt {
        kind: NodeKind::Upper,
        start: 0,
        end: 2,
        context: vec![0x5a; 32],
        left: Port::Genesis { entry_pc: ENTRY },
        right: Port::Completion { final_pc: ENTRY },
    };
    let output_bytes = encode_output(&receipt).unwrap();
    let mut words = vec![imm(0x13, 0, 25, 0, salt)];
    load_const(&mut words, 10, state);
    load_const(&mut words, 11, scratch);
    load_const(&mut words, 12, layout.input_start);
    load_const(&mut words, 13, layout.untrusted_advice_start);
    load_const(&mut words, 14, layout.output_start);
    words.extend([
        imm(3, 3, 16, 12, 0),           // ld public word 0
        imm(3, 3, 17, 13, 0),           // ld advice word 0
        reg(0x33, 0, 1, 18, 16, 17),    // mul
        st(3, 11, 18, 0),               // sd aligned
        st(3, 11, 17, 8),               // sd aligned
        st(3, 11, 18, 5),               // sd Zicclsm straddle
        imm(3, 3, 19, 11, 5),           // ld Zicclsm straddle
        reg(0x33, 1, 5, 20, 18, 19),    // clmul (Zbc)
        reg(0x0b, 0, 0x60, 22, 16, 18), // fmul128 (Xgf128)
        KeccakCall::KeccakF.word(),     // Xkeccak port call
    ]);
    if copy_receipt {
        // A receipt containing this ELF's key digest must be supplied after loading.
        words.extend([
            asm::ld(23, 12, 8),
            asm::ld(24, 13, 0),
            asm::sd(14, 24, 0),
            asm::addi(13, 13, 8),
            asm::addi(14, 14, 8),
            asm::addi(23, 23, -8),
            asm::bne(23, 0, -20),
        ]);
    } else {
        for (index, chunk) in output_bytes.chunks(8).enumerate() {
            let mut buf = [0_u8; 8];
            buf[..chunk.len()].copy_from_slice(chunk);
            load_const(&mut words, 24, u64::from_le_bytes(buf));
            words.push(st(3, 14, 24, (index * 8) as i32));
        }
    }
    words.push(JOLT_SUCCESS_WORD);

    let program_end = ENTRY + (words.len() as u64) * 4;
    let sym = |name, value| TestSymbol {
        name,
        value,
        info: 0x10,
        size: 0,
    };
    let symbols = [
        sym("__census_node", 1),
        sym("__census_input_bytes", UNION_PUBLIC_BYTES as u64),
        sym("__census_output_bytes", NODE_OUTPUT_BYTES as u64),
        sym("__census_advice_bytes", NODE_ADVICE_BYTES as u64),
        sym("__census_input_address", layout.input_start),
        sym("__census_advice_address", layout.untrusted_advice_start),
        sym("__census_output_address", layout.output_start),
        sym("__program_end", program_end),
        sym("__stack_top", program_end + 0x2000),
    ];
    let elf = build_elf64(&words, &symbols, StrtabOrder::GnuLd);
    let traps = json!({ "elf_sha256": sha256(&elf), "sites": [] }).to_string();
    GuestImage { elf, traps }
}

#[cfg(all(unix, any(target_arch = "aarch64", target_arch = "x86_64")))]
// keep: (c) native and interpreted HostNode prepare/prove produce bit-identical proofs and cap refusals
#[test]
fn native_and_interpreted_host_node_match_statement_witness_proof_and_cap() {
    let node = synthetic_host_node(1);
    let public = 0x1122_3344_5566_7788_u64.to_le_bytes();
    let advice = 0x8877_6655_4433_2211_u64.to_le_bytes();
    let cap = host_row_cap();

    let native = node
        .prepare_witness_with_mode(&public, &advice, cap, true)
        .unwrap();
    let interp = node
        .prepare_witness_with_mode(&public, &advice, cap, false)
        .unwrap();
    assert_eq!(native.statement, interp.statement);
    assert_eq!(native.advice, interp.advice);
    assert_eq!(native.expanded_rows, interp.expanded_rows);
    assert_eq!(native.final_pc, interp.final_pc);
    assert_eq!(native.log_trace, interp.log_trace);
    assert_eq!(native.log_ram, interp.log_ram);

    let rows = native.expanded_rows;
    let native_proof = node.dispatch(native.into_request()).unwrap();
    let interp_proof = node.dispatch(interp.into_request()).unwrap();
    assert_eq!(native_proof.wire, interp_proof.wire);
    let native_frame = node.frame_proved(native_proof).unwrap().frame;
    let interp_frame = node.frame_proved(interp_proof).unwrap().frame;
    assert_eq!(native_frame, interp_frame);

    let small_cap = rows - 1;
    for use_native in [true, false] {
        let error = node
            .prepare_witness_with_mode(&public, &advice, small_cap, use_native)
            .err()
            .unwrap();
        assert_eq!(
            error.downcast_ref::<NodeRowsError>(),
            Some(&NodeRowsError::AboveCap {
                rows,
                cap: small_cap,
            })
        );
    }
    let exact_cap = rows.next_power_of_two();
    for use_native in [true, false] {
        let ok = node
            .prepare_witness_with_mode(&public, &advice, exact_cap, use_native)
            .unwrap();
        assert_eq!(ok.expanded_rows, rows);
    }
}

#[cfg(all(unix, any(target_arch = "aarch64", target_arch = "x86_64")))]
// keep: (b) concurrent HostNode::prepare across main thread and a 1-worker global Rayon pool never deadlocks
#[test]
fn host_node_cold_prepare_does_not_deadlock_a_one_worker_global_pool() {
    use rayon::ThreadPoolBuilder;
    use std::{
        sync::{mpsc, Arc, Barrier},
        time::Duration,
    };

    let _ = ThreadPoolBuilder::new().num_threads(1).build_global();
    let node = Arc::new(synthetic_host_node(2));
    let public = 0x1122_3344_5566_7788_u64.to_le_bytes();
    let advice = 0x8877_6655_4433_2211_u64.to_le_bytes();
    let barrier = Arc::new(Barrier::new(2));
    let (tx, rx) = mpsc::channel();

    let worker_node = Arc::clone(&node);
    let worker_barrier = Arc::clone(&barrier);
    rayon::spawn(move || {
        let _ = worker_barrier.wait();
        let result = worker_node
            .prepare(&public, &advice, |_, _| {})
            .map(|prepared| (prepared.statement, prepared.expanded_rows));
        let _ = tx.send(result);
    });

    let _ = barrier.wait();
    let main = node.prepare(&public, &advice, |_, _| {}).unwrap();
    let (worker_statement, worker_rows) =
        rx.recv_timeout(Duration::from_secs(30)).unwrap().unwrap();
    assert_eq!(main.statement, worker_statement);
    assert_eq!(main.expanded_rows, worker_rows);
}

#[cfg(all(unix, any(target_arch = "aarch64", target_arch = "x86_64")))]
// keep: (b) same-key rayon::join on a shared HostNode inside a 1-worker global pool never deadlocks
#[test]
fn host_node_same_key_join_does_not_deadlock_a_one_worker_global_pool() {
    use rayon::ThreadPoolBuilder;
    use std::{
        sync::{mpsc, Arc},
        time::Duration,
    };

    let _ = ThreadPoolBuilder::new().num_threads(1).build_global();
    let node = Arc::new(synthetic_host_node(3));
    let public = 0x1122_3344_5566_7788_u64.to_le_bytes();
    let advice = 0x8877_6655_4433_2211_u64.to_le_bytes();
    let (tx, rx) = mpsc::sync_channel(1);
    rayon::spawn(move || {
        let (left, right) = rayon::join(
            || {
                let prepared = node.prepare(&public, &advice, |_, _| {}).unwrap();
                (prepared.statement, prepared.expanded_rows)
            },
            || {
                let prepared = node.prepare(&public, &advice, |_, _| {}).unwrap();
                (prepared.statement, prepared.expanded_rows)
            },
        );
        let _ = tx.send((left, right));
    });
    let ((left_stmt, left_rows), (right_stmt, right_rows)) =
        rx.recv_timeout(Duration::from_secs(30)).unwrap();
    assert_eq!(left_stmt, right_stmt);
    assert_eq!(left_rows, right_rows);
}
