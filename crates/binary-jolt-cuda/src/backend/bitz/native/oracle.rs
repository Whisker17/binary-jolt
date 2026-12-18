use super::writer::Scatter;
use std::error::Error;

use super::{BitzError, BitzLayouts, CompactSource, ProofContext};
use crate::device::encoding::from_limbs;
use binary_jolt_arith::integer::{MOpcode, Record};
use binary_jolt_arith::{Addon, BitsRow, Configuration, Layout};
use binary_jolt_prover::bitz::{
    front::IntegerRun,
    piop::{logical_words, BigintRows, Witness},
    witness::prove_bigint_fixture,
};
use binary_jolt_verifier::{
    bitz::{
        auxiliary::AuxSource,
        front::plan_records,
        piop::IntegerLayout,
        plan::{plan_bigint_records, AuxRoot, BitzPlan, BitzVersion, Levels, PrimeSource},
        prime::{prove_planned_with_search, PrimeError},
    },
    transcript::{recorded_fixture, BinaryJoltTranscript},
};
use jolt_field::F128;

use crate::bitz::compact::{
    folded::RecordMetadata, BigintPayloadLayout, CompactClassInput, PayloadLayout,
};

pub(in crate::backend) struct Case {
    pub log_t: u8,
    pub plan: BitzPlan,
    pub layout: IntegerLayout,
    pub source: Option<AuxSource>,
    pub primary: Vec<u64>,
    pub wide: Option<Vec<u64>>,
    pub native: Vec<Record>,
    #[cfg(feature = "cuda")]
    pub witness: Witness,
    pub metadata: RecordMetadata,
    pub seed: BinaryJoltTranscript,
    pub final_state: BinaryJoltTranscript,
    pub run: IntegerRun,
    pub retry: bool,
}

fn words(bytes: &[u8]) -> Vec<u64> {
    let (whole, tail) = bytes.as_chunks::<8>();
    assert_eq!(tail, [] as [u8; 0]);
    whole.iter().copied().map(u64::from_le_bytes).collect()
}

// keep: (d) A retry must discard a real passing nonce before the CPU and device agree.
pub(super) fn fixtures() -> Result<Vec<Case>, Box<dyn Error>> {
    [
        (3, false, false, 2),
        (2, true, false, 2),
        (3, false, true, 2),
        (1, false, false, 1),
    ]
    .into_iter()
    .map(|(count, mixed, retry, levels)| case(count, mixed, retry, levels))
    .chain([node()])
    .collect()
}

// keep: (b) gpu_node_matches_cpu has one MUL at log_T = 9 and no wide records.
fn node() -> Result<Case, Box<dyn Error>> {
    let mut witness = Witness::default();
    witness.records[MOpcode::MUL as usize] = vec![MOpcode::MUL.encode(12347, 71)];
    let log_t = 9;
    let plan = plan_records(&witness.counts(), log_t)?.ok_or("missing node plan")?;
    build(witness, [0; 10], log_t, plan, false)
}

pub(in crate::backend) fn case(
    count: u64,
    mixed: bool,
    retry: bool,
    levels: usize,
) -> Result<Case, Box<dyn Error>> {
    let mut witness = Witness::default();
    if mixed {
        for op in [MOpcode::DIV, MOpcode::REM] {
            witness.records[op as usize] = vec![op.encode(12347, (-71i64) as u64)];
        }
    }
    let counts = witness.counts();
    let mut sizes = [0; 10];
    sizes[0] = count;
    let log_t = 16;
    let mut plan = plan_bigint_records(&counts, &sizes, log_t)?.ok_or("missing bigint plan")?;
    // Keep the table chain small and vary only the P5 reservation on the retry.
    let version = BitzVersion::XBIGINT;
    let schedule = &mut plan.schedule;
    schedule.levels = Levels::checked(plan.layout.log_N, &vec![8; levels], &version)?;
    schedule.aux = AuxRoot::planned(&schedule.levels, &version)?;
    schedule.prime = PrimeSource::Sampled {
        r_max: 8,
        eighths: 4,
        low: 1 << 119,
        high: 1 << 120,
        projection_grind: 1,
    };
    if retry {
        schedule.work = version.work_budget - 20_000 + schedule.sampler_work;
    }
    let case = build(witness, sizes, log_t, plan, retry)?;
    assert_eq!(case.source.is_some(), levels > 1);
    Ok(case)
}

fn build(
    witness: Witness,
    sizes: [u64; 10],
    log_t: u8,
    plan: BitzPlan,
    retry: bool,
) -> Result<Case, Box<dyn Error>> {
    let mut rows = BigintRows::fixture_classes();
    let counts = witness.counts();
    let layout = IntegerLayout::from_bigint_plan(&counts, &sizes, &plan.layout)?;
    let mut packed = Vec::new();
    let wide_layout = BigintPayloadLayout::new(&sizes)?;
    for (class, block) in layout.bigint_blocks() {
        let ordinal = class.ordinal();
        let records = &mut rows[ordinal];
        for i in 0..block.records {
            let row = class.encode_mulmod_words(&[u64::MAX - i, 7, 0, 0], &[9 + i, 3, 0, 0])?;
            records.push(row.logical_words())?;
        }
        let columns = (0..records.stride())
            .map(|j| records.iter().map(|r| r[j]).collect())
            .collect::<Vec<_>>();
        let cycles = (4..4 + records.len() as u32).collect::<Vec<_>>();
        let _ = wide_layout.append_class(ordinal, &columns, &cycles, &mut packed)?;
    }
    let mut native = Vec::new();
    let (primary, wide) = if layout.has_m_blocks() {
        let slab = PayloadLayout::from_counts(layout.m_blocks().map(|(op, b)| (op, b.records)))?;
        let entries = layout
            .m_blocks()
            .enumerate()
            .map(|(i, (opcode, _))| {
                let r = witness.records[opcode as usize][0];
                native.push(r);
                let class = opcode.class();
                let bytes = logical_words(class, &r)
                    .into_iter()
                    .flat_map(u64::to_le_bytes)
                    .take(class.logical_bits().div_ceil(8) as usize)
                    .collect::<Vec<_>>();
                (opcode, bytes, [i as u32])
            })
            .collect::<Vec<_>>();
        let inputs = entries
            .iter()
            .map(|(op, bytes, cycles)| CompactClassInput {
                opcode: *op,
                logical: bytes,
                cycles,
            })
            .collect::<Vec<_>>();
        let m = slab.pack(1 << log_t, &inputs)?;
        (words(&m), (!packed.is_empty()).then(|| words(&packed)))
    } else {
        (words(&packed), None)
    };
    let version = BitzVersion::XBIGINT;
    let schedule = &plan.schedule;
    let source = AuxSource::new(&schedule.levels, schedule.aux.as_ref())?;
    let (tape, selected) = (0..32)
        .find_map(|suffix| {
            let tape = recorded_fixture(&[b'X', b'2', suffix]);
            let mut retried = false;
            let flag = &mut retried;
            let selected = prove_planned_with_search(
                &mut tape.inner_at(0),
                schedule,
                &version,
                |pow, bits| {
                    Ok(move |first| {
                        *flag |= first > 0;
                        pow.search_from(u32::from(bits.get()), first)
                            .map_err(|_| PrimeError::Transcript)
                    })
                },
            );
            (retried == retry).then_some((tape, selected))
        })
        .ok_or("missing retry fixture")?;
    let selected = selected?;
    let metadata = selected
        .modulus
        .with_proof_prime(|fq| RecordMetadata::new(&fq, &layout))?;
    let mut final_state = tape.inner_at(0);
    let run = prove_bigint_fixture(&layout, &plan, &rows, &witness, &mut final_state)?;
    assert_eq!(run.fixture_arithmetic()?.prime_nonce, selected.nonce);
    Ok(Case {
        log_t,
        plan,
        layout,
        source,
        primary,
        wide,
        native,
        #[cfg(feature = "cuda")]
        witness,
        metadata,
        seed: tape.inner_at(0),
        final_state,
        run,
        retry,
    })
}

pub(in crate::backend) fn packed(words: &[u64], fields: usize) -> Vec<F128> {
    assert!(words.len() <= fields * 2);
    let mut padded = words.to_vec();
    padded.resize(fields * 2, 0);
    padded
        .as_chunks::<2>()
        .0
        .iter()
        .copied()
        .map(from_limbs)
        .collect()
}

impl Case {
    pub(in crate::backend) fn sheet(&self) -> Result<(Layout, Vec<BitsRow>), Box<dyn Error>> {
        let layout = Layout::new_with_configuration(4, 5, 0, Configuration::RV64I.with(Addon::M))?;
        let mut rows = vec![[0; 4]; self.native.len()];
        for (r, row) in self.native.iter().zip(&mut rows) {
            layout.write_pos(row, r.position)?;
            for (column, flag) in [
                (layout.should_branch(), r.zero_divisor),
                (layout.jalr_low_bit(), r.overflow),
                (layout.keys_differ(), r.keys_differ),
            ] {
                row[column / 64] |= u64::from(flag) << (column % 64);
            }
        }
        Ok((layout, rows))
    }

    pub(in crate::backend) fn scatter(
        &self,
        layouts: &BitzLayouts,
        ctx: &ProofContext,
        source: CompactSource,
    ) -> Result<(usize, Box<Scatter<'static>>), BitzError> {
        let mut primary = self.primary.clone();
        let mut advice = 0;
        if !self.native.is_empty() {
            advice = layouts
                .piop
                .records
                .placed_advice(source.trace_rows)
                .map_err(super::device_error)?;
            assert!(primary.len() <= advice / 8);
            primary.resize(advice / 8, 0);
            primary.extend(self.native.iter().map(|r| r.advice));
        }
        let wide = self.wide.clone();
        let proof = ctx.clone();
        Ok((
            advice,
            Box::new(move |p, s| {
                let fields = p.capacity();
                p.write_payload(&proof, source, &packed(&primary, fields))?;
                if let Some(s) = s {
                    let fields = s.capacity();
                    s.write_payload(
                        &proof,
                        source,
                        &packed(wide.as_deref().ok_or(BitzError::Shape)?, fields),
                    )?;
                }
                Ok(())
            }),
        ))
    }
}
