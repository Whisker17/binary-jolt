//! Keccak port calls and RAM state cross authenticated chunk boundaries.
use binary_jolt_arith::{family::capacity::RecordType, keccak::KeccakPartition, KeccakCall};
use binary_jolt_isa::{PortCall, Stride};
use binary_jolt_prover::continuation::chunk_execution_with_ports;
use sha3::{Digest, Keccak256, Sha3_256};

use super::*;
use crate::keccak_chunks::Fixture;

pub(super) const K5: &[u8] =
    include_bytes!("../../../../binary-jolt-trace/tests/fixtures/keccak.elf");
const HASH: &[u8] = include_bytes!("../../../../binary-jolt-trace/tests/fixtures/keccak-hash.elf");

fn has_keccak(run: &Run<'_>, index: usize) -> bool {
    let chunk = &run.chunks[index];
    !inspect_checked(&chunk.proof, run.p, &chunk.statement)
        .unwrap()
        .families()
        .keccak_ports()
        .is_empty()
}

fn prove_chunks(fixture: &Fixture) -> Run<'_> {
    let p = &fixture.preprocessing;
    let configuration = p.bytecode().configuration();
    assert!(!configuration
        .register_names()
        .any(|register| register == 33));
    let prepared = fixture.chunks();
    assert!((2..=8).contains(&prepared.chunks.len()));
    for chunk in &prepared.chunks {
        for registers in [
            chunk.witness.initial_registers(),
            chunk.witness.final_registers(),
        ] {
            assert_eq!(registers.len(), configuration.register_count());
        }
    }
    let run = Run::prove(p, &fixture.statement, prepared);
    let mut consumed = 0;
    for (index, chunk) in run.chunks.iter().enumerate() {
        let block = chunk.statement.continuation.as_ref().unwrap();
        let end = block
            .t_c()
            .map_or(fixture.facts.len(), |t| consumed + t as usize);
        assert!(Stride::FULL.is_text_pc(block.pc_in()));
        assert!(block.pc_out().is_none_or(|pc| Stride::FULL.is_text_pc(pc)));
        let called = fixture
            .ports
            .iter()
            .any(|call| (consumed..end).contains(&call.cycle));
        assert_eq!(has_keccak(&run, index), called);
        consumed = end;
    }
    run
}

// keep: (c) compiled Keccak guests prove and join through their port calls
#[test]
fn keccak_k5_and_hash_guests_prove_and_join_through_ports() {
    let k5 = Fixture::compiled(K5, 7, ProgramMode::Committed);
    let calls = KeccakCall::ALL.map(PortCall::Keccak);
    assert!(k5.ports.iter().map(|record| record.call).eq(calls));
    assert_eq!(
        k5.statement.device.outputs,
        0x7b17_e827_d294_fa3eu64.to_le_bytes()
    );
    let _ = prove_chunks(&k5);
    for selector in 0..4 {
        let fixture = Fixture::compiled(HASH, selector, ProgramMode::Public);
        let words = if selector < 2 { 8 } else { 64 };
        let source = (0..words)
            .flat_map(|index: u64| (index.rotate_left(17) ^ 0xa5a5_5a5a_1234_5678).to_le_bytes())
            .collect::<Vec<_>>();
        let digest: [u8; 32] = if selector % 2 == 0 {
            Sha3_256::digest(source).into()
        } else {
            Keccak256::digest(source).into()
        };
        let [a, b, c, d] = std::array::from_fn::<_, 4, _>(|index| {
            u64::from_le_bytes(digest[8 * index..8 * (index + 1)].try_into().unwrap())
        });
        assert_eq!(
            fixture.statement.device.outputs,
            (a ^ b.rotate_left(13) ^ c.rotate_left(29) ^ d.rotate_left(47)).to_le_bytes()
        );
        let _ = prove_chunks(&fixture);
    }
}

// keep: (c) a call just before, at or after a cut stays whole in one chunk
#[test]
fn keccak_calls_cut_before_at_and_after_complete_sequences() {
    for start in [63, 64, 65] {
        let fixture = Fixture::literal(start, KeccakCall::KeccakFXor);
        assert_eq!(fixture.ports[0].cycle, start);
        let mut run = prove_chunks(&fixture);
        assert_eq!(*t_c(&mut run.chunks[0].statement), 64);
        assert_eq!(has_keccak(&run, 0), start < 64);
        let active = (0..run.chunks.len()).filter(|&index| has_keccak(&run, index));
        assert_eq!(active.count(), 1);
    }
}

// keep: (e) joins bind the registers, port calls, record count and certificate of a Keccak chunk
#[test]
fn keccak_cut_tampering_rejects_register_port_count_and_certificate_links() {
    let fixture = Fixture::literal(63, KeccakCall::KeccakFXor);
    let p = &fixture.preprocessing;
    let mut run = prove_chunks(&fixture);
    let active = (0..run.chunks.len())
        .find(|&index| has_keccak(&run, index))
        .unwrap();
    let cut = active + 1;
    let error = run.rejected(|c| r_in(&mut c[cut].statement)[10] ^= 1);
    assert!(matches!(error, JoinError::Seam { cut: actual } if actual == cut));
    let error = run.rejected(|c| {
        r_in(&mut c[cut].statement)[10] ^= 1;
        r_out(&mut c[active].statement)[10] ^= 1;
    });
    assert!(matches!(error, JoinError::Chunk { .. }));

    let doubled = [fixture.ports.as_slice(), fixture.ports.as_slice()].concat();
    for ports in [Vec::new(), doubled] {
        let replay = chunk_execution_with_ports(
            p,
            &fixture.statement,
            fixture.log_t,
            &fixture.facts,
            &ports,
            None,
            &PARAMETERS,
        );
        if let Ok(replay) = replay {
            let incomplete = &replay.chunks[active];
            assert!(prove(p, &incomplete.statement, &incomplete.witness, backend()).is_err());
        }
    }

    let proof = &run.chunks[active].proof;
    let header = run.header(active);
    let block = RecordBlock::read(proof, REGISTERED_PREFIX_BYTES + 2, header.records());
    assert!(block.end < header.body_offset());
    let ty = RecordType::Keccak(KeccakPartition::of(KeccakCall::KeccakFXor));
    let offset = block.capacity(ty.id()).unwrap().start;
    assert_eq!(proof[offset], 1);
    let _ = run.rejected(|c| c[active].proof[offset] += 1);

    let mut seals = [active, cut].map(|index| run.receipts[index].seal().unwrap());
    seals[0][0] ^= 1;
    assert!(verify_certificate(
        &SnapshotContext {
            identity: run.identity(),
            key_digest: p.verifier().snapshot_key_digest(),
            cut: cut as u32
        },
        run.receipts[active].request_out().unwrap(),
        run.receipts[cut].request_in().unwrap(),
        &seals,
        &run.certificates[active]
    )
    .is_err());
}
