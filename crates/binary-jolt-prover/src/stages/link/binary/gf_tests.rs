//! The gather record member against trace-side coverage and register claims.

use super::adversarial::point;
use super::adversarial::Fixture;
use super::{gf, BinaryRecordShape, BinaryRecordTable};
use crate::stages::hosted::prove_standalone;
use binary_jolt_arith::family::binary::{CarrylessRecord, GfRecord};
use binary_jolt_arith::family::capacity::RecordType;
use binary_jolt_arith::family::dyadic_tiles::DyadicTiledTable;
use binary_jolt_verifier::bitz::bridge::weights::Omega;
use binary_jolt_verifier::points;
use binary_jolt_verifier::stages::hosted::{verify_standalone, HostSchedule};
use binary_jolt_verifier::stages::link::binary::gf::RecordReduction;
use binary_jolt_verifier::stages::link::pointer::MirrorCoefficients;
use jolt_field::{One, Zero, F128};
use jolt_sumcheck::CompressedSumcheckProof;
use jolt_transcript::{protocol_tag, prover_transcript, FieldTranscript, Keccak};

pub(super) fn class_allowed(shape: &BinaryRecordShape, cycle: u64, class: u8, mask: u8) -> bool {
    let tiles = |class| DyadicTiledTable::from_counts(&[class], &[1]).unwrap();
    if shape.is_gf() {
        let mut record = GfRecord::new(cycle, class, [3, 5], 0).unwrap();
        record.class_mask = mask;
        BinaryRecordTable::gf_tiled(&[record], shape, &tiles(RecordType::GfMultiply(class))).is_ok()
    } else {
        let mut record = CarrylessRecord::new(cycle, class, 3, 5).unwrap();
        record.class_mask = mask;
        BinaryRecordTable::carryless_tiled(
            &[record],
            shape,
            &tiles(RecordType::CarrylessMultiply(class)),
        )
        .is_ok()
    }
}

impl Fixture {
    fn record_reduction(&self, live: usize, cycles: &[u64], high: F128) -> RecordReduction {
        let count: F128 = cycles
            .iter()
            .map(|&cycle| points::eq_index(&self.r_3, cycle as usize).unwrap())
            .sum();
        let rects = self.descriptor.binary()[0].rects.clone();
        let write = F128::from_raw(103);
        RecordReduction::new(
            self.shape.clone(),
            rects,
            live,
            (&self.r_bit, &self.r_3, &self.r_3),
            (Omega::default(), F128::one(), write),
            count + write * high,
            point(self.shape.rounds(), 31),
            &point(MirrorCoefficients::draws(self.shape.pointer()), 59),
        )
        .unwrap()
    }

    pub(super) fn record_proof(
        &self,
        table: &BinaryRecordTable,
        live: usize,
        cycles: &[u64],
        high: F128,
    ) -> (bool, CompressedSumcheckProof<F128>, Vec<F128>, F128) {
        let reduction = self.record_reduction(live, cycles, high);
        let schedule = HostSchedule::standalone(&[reduction.degrees()])
            .unwrap()
            .into_schedule();
        let transcript = || prover_transcript::<Keccak>(&protocol_tag(b"gf-record"), b"");
        let mut prover = transcript();
        let (proof, outcomes) = prove_standalone(
            vec![gf::member(&reduction, table).unwrap()],
            schedule.clone(),
            &mut prover,
        )
        .unwrap();
        let outputs = outcomes[0].output_claims.clone();
        let verify = |outputs| {
            let check = reduction.member(outputs).unwrap();
            verify_standalone("gf", &[&check], &schedule, &proof.proof, &mut transcript())
        };
        let result = verify(outputs.clone());
        if let Ok(endpoints) = &result {
            let claims = reduction.claims(&endpoints[0].point, &outputs).unwrap();
            for (read, claim) in reduction.reads().iter().zip(claims) {
                let group = &table.groups[read.group];
                let rect = self.descriptor.binary()[0].rects[read.group];
                let mut actual = F128::zero();
                for rank in 0..group.len() {
                    for col in 0..group.width() {
                        if group.bit(rank, col).unwrap() {
                            let (x, y) = rect.cell((rank * group.width() + col) as u64);
                            actual += claim.lifted_at_cell(x, y);
                        }
                    }
                }
                assert_eq!(actual, claim.value);
            }
        }
        (
            result.is_ok(),
            proof.proof,
            outputs,
            prover.challenge().unwrap(),
        )
    }

    pub(super) fn gf_batch(&self) -> (BinaryRecordTable, Vec<u64>, F128) {
        let rows = 1usize << self.shape.rounds();
        let records = (0..if rows == 4 { 3 } else { rows })
            .map(|i| {
                GfRecord::new(
                    (2 * i + 1) as u64,
                    (i % 3) as u8,
                    [((i as u128 + 1) << 64) + 2, 7],
                    11,
                )
                .unwrap()
            })
            .collect::<Vec<_>>();
        let table = BinaryRecordTable::gf(&records, &self.shape).unwrap();
        let cycles = records.iter().map(|r| r.cycle).collect();
        let high = records
            .iter()
            .map(|r| {
                let word = r.high_increment();
                let value = (0..64)
                    .filter(|&bit| word >> bit & 1 != 0)
                    .map(|bit| points::eq_index(&self.r_bit, bit).unwrap())
                    .sum::<F128>();
                value * points::eq_index(&self.r_3, r.cycle as usize).unwrap()
            })
            .sum();
        (table, cycles, high)
    }

    pub(super) fn check_gf_mutations(&self) {
        let (table, cycles, high) = self.gf_batch();
        let live = cycles.len();
        assert!(self.record_proof(&table, live, &cycles, high).0);
        assert!(
            !self
                .record_proof(&table, live, &cycles, high + F128::one())
                .0
        );
        for bit in [0, 63] {
            let mut forged = table.clone();
            let changed = !forged.groups[0].bit(0, bit).unwrap();
            forged.groups[0].set(0, bit, changed).unwrap();
            assert!(!self.record_proof(&forged, live, &cycles, high).0);
        }
        for cycle in [0, 7] {
            let mut forged = table.clone();
            for (column, value) in self
                .shape
                .pointer()
                .encode(cycle)
                .unwrap()
                .into_iter()
                .enumerate()
            {
                forged.groups[1].set(0, column, value.is_one()).unwrap();
            }
            assert!(!self.record_proof(&forged, live, &cycles, high).0);
        }
        for class in 0..3 {
            for mask in 0..8 {
                assert_eq!(
                    class_allowed(&self.shape, 0, class, mask),
                    mask == 1 << class
                );
            }
        }
    }
}

// keep: (c) public tiles interleave class fragments in decreasing size and keep call order within each class
#[test]
fn gf_records_follow_public_class_tiles_with_canonical_padding() {
    let fixture = Fixture::new(true, 3, 5);
    let shape = &fixture.shape;
    let classes = [0, 1, 2, 1, 1, 2];
    let calls = classes
        .into_iter()
        .enumerate()
        .map(|(i, class)| {
            let cycle = (i + 1) as u64;
            GfRecord::new(cycle, class, [u128::from(cycle) << 64, 1], 0).unwrap()
        })
        .collect::<Vec<_>>();
    let order = [0, 1, 2].map(RecordType::GfMultiply);
    let tiles = DyadicTiledTable::from_counts(&order, &[1, 3, 2]).unwrap();
    let table = BinaryRecordTable::gf_tiled(&calls, shape, &tiles).unwrap();
    for (rank, cycle) in [2, 4, 3, 6, 1, 5, 0, 0].into_iter().enumerate() {
        assert_eq!(table.cycle(rank, shape).unwrap(), cycle);
        let high = if cycle == 0 {
            0
        } else {
            calls[cycle - 1].high_increment()
        };
        assert_eq!(table.inc_hi(rank).unwrap(), high);
    }
    let relabelled = DyadicTiledTable::from_counts(&order, &[1, 5, 0]).unwrap();
    assert!(BinaryRecordTable::gf_tiled(&calls, shape, &relabelled).is_err());
}
