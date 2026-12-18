#![expect(
    clippy::expect_used,
    clippy::unwrap_used,
    reason = "fixture failures fail the test"
)]

use super::*;
use binary_jolt_arith::family::capacity::{RecordEntries, RecordEntry, RecordType};
use binary_jolt_arith::{Addon, Configuration, TraceExponent};
use binary_jolt_isa::{BigintFlavour, PortCall};
use binary_jolt_prover::state::ProofScope;
use binary_jolt_prover::test_programs::{program_fixture_under, Program};
use binary_jolt_verifier::bitz::bigint::{BigintClassPlacement, BigintHeader};
use binary_jolt_verifier::bitz::piop::BIGINT_CLASSES;
use binary_jolt_verifier::points::{eq_index, equality_table};
use binary_jolt_verifier::program::ProgramMode;
use binary_jolt_verifier::stages::memory::read::RamPortPlan;
use binary_jolt_verifier::stages::router::cycles::ports::PortLinkValues;
use binary_jolt_verifier::statement::CheckedInputs;
use binary_jolt_verifier::HashSuite;
use jolt_field::One;

use crate::device::schedule::ram::ports::indexed::FamilyHistory;
use crate::device::schedule::router_cycles::SCANNED_FIELDS;
#[cfg(feature = "cuda")]
use crate::device::{Device, DeviceTelemetry};

fn test_context(shape: &Shape) -> ProofContext {
    #[cfg(not(feature = "cuda"))]
    {
        ProofContext::backed(shape).expect("backed ctx")
    }
    #[cfg(feature = "cuda")]
    {
        Device::new(0, shape).expect("device").begin().expect("ctx")
    }
}

fn f(raw: u128) -> F128 {
    F128::from_raw(raw)
}

fn mix(seed: u64) -> F128 {
    let a = seed.wrapping_mul(0x9E37_79B9_7F4A_7C15).rotate_left(29) ^ seed;
    let b = (!seed).wrapping_mul(0xBF58_476D_1CE4_E5B9).rotate_left(17) ^ !seed;
    F128::from_raw((u128::from(a) << 64) | u128::from(b))
}

fn test_identity(log_t: u32, address_bits: u32) -> HistoryIdentity {
    HistoryIdentity {
        proof: ProofScope::fixture().expect("scope"),
        cut: 1,
        generation: 1,
        statement: [0x01; 32],
        program: [0x11; 32],
        descriptor: [0x22; 32],
        suite: HashSuite::Sha3_256,
        incoming: [0; 32],
        lowest_address: 0x8000_0000,
        address_bits,
        log_t,
    }
}

fn lift_word(r_bit_weights: &[F128; 64], word: u64) -> F128 {
    let mut acc = F128::zero();
    for (b, &w) in r_bit_weights.iter().enumerate() {
        if ((word >> b) & 1) != 0 {
            acc += w;
        }
    }
    acc
}

fn build_byte_table(r_bit_weights: &[F128; 64]) -> Vec<F128> {
    let mut out = vec![F128::zero(); 8 * 256];
    for byte_idx in 0..8usize {
        for v in 0..256usize {
            let mut acc = F128::zero();
            for bit in 0..8usize {
                if ((v >> bit) & 1) != 0 {
                    acc += r_bit_weights[byte_idx * 8 + bit];
                }
            }
            out[byte_idx * 256 + v] = acc;
        }
    }
    out
}

fn eval_mle(col: &[F128], point: &[F128]) -> F128 {
    let eq = equality_table(point).expect("eq");
    col.iter()
        .zip(&eq)
        .fold(F128::zero(), |acc, (&v, &w)| acc + v * w)
}

fn fold_col(col: &[F128], r: F128) -> Vec<F128> {
    let half = col.len() / 2;
    let mut out = Vec::with_capacity(half);
    for i in 0..half {
        let lo = col[2 * i];
        let hi = col[2 * i + 1];
        out.push(lo + r * (lo + hi));
    }
    out
}

struct ClassFixture {
    flavour_idx: u8,
    capacity: u64,
    cycles: Vec<u32>,
    bases: Vec<[u32; 3]>,
    has_link: bool,
    seed: u64,
}

impl ClassFixture {
    fn occupied(flavour_idx: u8, cycles: Vec<u32>, has_link: bool, seed: u64) -> Self {
        let bases = cycles
            .iter()
            .enumerate()
            .map(|(i, &c)| {
                let b = ((i as u32 * 13 + c * 3 + u32::from(flavour_idx) * 7) % 100) * 4;
                [b, b + 8, b + 16]
            })
            .collect();
        let cap = (cycles.len() as u64).max(1);
        Self {
            flavour_idx,
            capacity: cap,
            cycles,
            bases,
            has_link,
            seed,
        }
    }

    fn occupied_with_capacity(
        flavour_idx: u8,
        capacity: u64,
        cycles: Vec<u32>,
        has_link: bool,
        seed: u64,
    ) -> Self {
        assert!(capacity >= (cycles.len() as u64).max(1));
        let mut cf = Self::occupied(flavour_idx, cycles, has_link, seed);
        cf.capacity = capacity;
        cf
    }

    fn empty(flavour_idx: u8, capacity: u64, has_link: bool, seed: u64) -> Self {
        Self {
            flavour_idx,
            capacity: capacity.max(1),
            cycles: Vec::new(),
            bases: Vec::new(),
            has_link,
            seed,
        }
    }
}

struct TraceFixture {
    log_t: usize,
    prefix: usize,
    row_count: usize,
    words: [Vec<u64>; 4],
    indices: Vec<u32>,
    row_imm: Vec<u64>,
    row_advice: Vec<bool>,
    r_bit: [F128; 64],
    r_bit_pt: [F128; 6],
    r_3: Vec<F128>,
}

impl TraceFixture {
    fn new(log_t: usize, prefix: usize, seed: u64) -> Self {
        let cycles = 1usize << log_t;
        let row_count = 13usize;
        let r_bit_pt: [F128; 6] = std::array::from_fn(|i| mix(seed + 10 + i as u64));
        let r_bit: [F128; 64] = equality_table(&r_bit_pt)
            .expect("eq")
            .try_into()
            .expect("64");
        let r_3: Vec<F128> = (0..log_t).map(|i| mix(seed + 50 + i as u64)).collect();

        // Populate every cycle; indices >= prefix clamp to `prefix` in trace source lookups.
        let mut words: [Vec<u64>; 4] = std::array::from_fn(|_| vec![0u64; cycles]);
        let mut indices = vec![0u32; cycles];
        for c in 0..cycles {
            for (w_idx, col) in words.iter_mut().enumerate() {
                let raw = ((c as u64 + 1).wrapping_mul(0x1000_0001_0001_0003 + w_idx as u64 * 97)
                    ^ (seed.wrapping_mul(17)))
                .rotate_left((w_idx * 11 + c) as u32 & 63);
                col[c] = raw;
            }
            indices[c] = ((c + (seed as usize)) % row_count) as u32;
        }
        let row_imm: Vec<u64> = (0..row_count)
            .map(|r| (r as u64 + 3).wrapping_mul(0x0101_0203_0405_0607) ^ seed)
            .collect();
        let row_advice: Vec<bool> = (0..row_count).map(|r| (r % 3) == 1).collect();
        Self {
            log_t,
            prefix,
            row_count,
            words,
            indices,
            row_imm,
            row_advice,
            r_bit,
            r_bit_pt,
            r_3,
        }
    }

    fn source_cols(&self) -> [Vec<F128>; NUM_SOURCES] {
        let cycles = 1usize << self.log_t;
        let mut cols: [Vec<F128>; NUM_SOURCES] =
            std::array::from_fn(|_| vec![F128::zero(); cycles]);
        for c in 0..cycles {
            let eff = c.min(self.prefix);
            for (col, words) in cols.iter_mut().zip(&self.words).take(4) {
                col[c] = lift_word(&self.r_bit, words[eff]);
            }
            let row = self.indices[eff] as usize;
            cols[4][c] = if self.row_advice[row] {
                F128::one()
            } else {
                F128::zero()
            };
            cols[5][c] = lift_word(&self.r_bit, self.row_imm[row]);
        }
        cols
    }
}

fn placed_classes_for(log_t: usize, classes: &[ClassFixture]) -> Vec<BigintClassPlacement> {
    let config = Configuration::RV64I.with(Addon::Xbigint);
    let total_cap: u64 = classes.iter().map(|c| c.capacity).sum();
    let cap_log = total_cap.max(1).next_power_of_two().trailing_zeros() as u8;
    let fixture_log_t = (log_t as u8).max(6).max(cap_log);
    let (statement, pp, witness) =
        program_fixture_under(Program::CountingLoop, 6, ProgramMode::Committed, config);
    let mut counts = [0u64; BIGINT_CLASSES];
    for c in classes {
        counts[usize::from(c.flavour_idx)] = c.capacity;
    }
    let header = BigintHeader {
        counts,
        integer_counts: Default::default(),
    };
    let entries: Vec<RecordEntry> = classes
        .iter()
        .map(|c| {
            let fl = BigintFlavour::from_index(c.flavour_idx).expect("flavour");
            RecordEntry::new(
                RecordType::Bigint(fl),
                c.capacity as u32,
                Some(c.cycles.len() as u32),
            )
            .expect("record entry")
        })
        .collect();
    let checked = CheckedInputs::of_statement(
        pp.verifier(),
        &statement,
        TraceExponent::try_from(u64::from(fixture_log_t)).expect("exp"),
        witness.layout().log_K_ram() as u8,
        witness.final_pc(),
    )
    .expect("checked")
    .with_key_bigint_counts(header)
    .expect("with key bigint counts")
    .with_record_entries(RecordEntries::new(entries).expect("entries"))
    .expect("with record entries");
    checked
        .families()
        .bigint_placement()
        .expect("placement")
        .ported()
        .cloned()
        .collect()
}

mod parity;
use parity::assert_group_parity;

fn run_parity_log_t_2_to_7_matrix() {
    for log_t in 2..=7usize {
        let cycles = 1u32 << log_t;
        let prefixes: &[usize] = if log_t == 2 { &[4] } else { &[4, 8] };
        for &prefix in prefixes {
            let trace = TraceFixture::new(log_t, prefix, 100 + log_t as u64 * 17 + prefix as u64);
            let mut c0_cycles = Vec::new();
            let mut c1_cycles = Vec::new();
            let mut c2_cycles = Vec::new();
            for t in 0..cycles {
                match t % 7 {
                    0 | 3 => c0_cycles.push(t),
                    1 | 4 => c1_cycles.push(t),
                    2 => c2_cycles.push(t),
                    _ => {}
                }
            }
            if c0_cycles.is_empty() {
                c0_cycles.push(0);
            }
            if c1_cycles.is_empty() {
                c1_cycles.push(1.min(cycles - 1));
            }
            if c2_cycles.is_empty() {
                c2_cycles.push(2.min(cycles - 1));
            }
            let classes = vec![
                ClassFixture::occupied(0, c0_cycles, true, 1000),
                ClassFixture::occupied(1, c1_cycles, true, 2000),
                ClassFixture::occupied(2, c2_cycles, true, 3000),
            ];
            assert_group_parity(&trace, &classes, true, true);
        }
    }
}

fn run_parity_warp_block_superblock_boundary() {
    let log_t = 8usize;
    let trace = TraceFixture::new(log_t, 128, 777);
    // 170+ total records across 3 classes sharing blocks and crossing ranks 31/32, 127/128,
    // and superblock boundaries (15/16, 31/32, 63/64, 127/128) plus clamped suffix >= 128.
    let c0: Vec<u32> = (0u32..256).filter(|&t| t % 3 == 0).collect(); // 86 records
    let c1: Vec<u32> = (0u32..256).filter(|&t| t % 3 == 1).collect(); // 85 records
    let c2: Vec<u32> = vec![0, 1, 15, 16, 17, 31, 32, 63, 64, 127, 128, 129, 254, 255];
    assert!(c0.len() + c1.len() + c2.len() > 140);
    let classes = vec![
        ClassFixture::occupied(0, c0, true, 4100),
        ClassFixture::occupied(1, c1, true, 4200),
        ClassFixture::occupied(2, c2, true, 4300),
    ];
    assert_group_parity(&trace, &classes, true, true);
}

fn run_parity_empty_unlinked_and_singleton() {
    // Mixed: class 0 occupied+linked, class 1 empty+linked, class 2 occupied+unlinked (gather-only).
    let trace6 = TraceFixture::new(6, 8, 555);
    let mixed = vec![
        ClassFixture::occupied(0, vec![0, 7, 15, 16, 42, 63], true, 5100),
        ClassFixture::empty(1, 4, true, 5200),
        ClassFixture::occupied(2, vec![1, 16, 31, 48], false, 5300),
    ];
    assert_group_parity(&trace6, &mixed, true, true);

    // Entirely empty placed classes (`total_live == 0`).
    let trace5 = TraceFixture::new(5, 4, 666);
    let all_empty = vec![
        ClassFixture::empty(0, 2, true, 6100),
        ClassFixture::empty(1, 1, true, 6200),
    ];
    assert_group_parity(&trace5, &all_empty, true, true);

    // Singleton `live = 1, record_bits = 0` crossing the round-4 dense switch (`log_t = 6`).
    let singleton = vec![ClassFixture::occupied(1, vec![37], true, 6300)];
    assert_group_parity(&trace6, &singleton, true, true);
}

fn run_parity_nonzero_flavours_and_mixed_capacities() {
    let trace7 = TraceFixture::new(7, 32, 888);
    let classes = vec![
        ClassFixture::occupied_with_capacity(
            3,
            32,
            vec![0, 5, 15, 16, 20, 31, 32, 47, 64, 95, 127],
            true,
            7100,
        ),
        ClassFixture::occupied_with_capacity(4, 8, vec![2, 17, 33, 65, 126], true, 7200),
        ClassFixture::empty(7, 16, false, 7300),
        ClassFixture::occupied_with_capacity(8, 1, vec![63], true, 7400),
    ];
    assert_group_parity(&trace7, &classes, true, true);

    // Link-only batch (`include_cycle_join = false`) on nonzero flavours with distinct capacities.
    let trace6 = TraceFixture::new(6, 16, 889);
    let link_only = vec![
        ClassFixture::occupied_with_capacity(5, 16, vec![1, 15, 16, 40, 62], true, 7500),
        ClassFixture::occupied_with_capacity(6, 4, vec![3, 31, 48], true, 7600),
    ];
    assert_group_parity(&trace6, &link_only, false, true);
}

fn run_fault_latch_cases() {
    let run_case = |bad_headers: &[u32],
                    oob_row: Option<u32>|
     -> Result<Vec<F128>, ScheduleError> {
        let log_t = 5usize;
        let cycles = 1usize << log_t;
        let id = test_identity(log_t as u32, 12);
        let trace = TraceFixture::new(log_t, 8, 999);
        let cf = ClassFixture::occupied(1, vec![2, 5], true, 9000);
        let placed = placed_classes_for(log_t, &[cf]);
        let pc = &placed[0];
        let tiles = pc.ports().expect("ports");
        let rec_log = tiles.capacity_log() as usize;

        let mut shape = Shape::new(log_t as u32, 1, Vec::new());
        let layout =
            BigintCyclesLayout::declare(&mut shape, log_t, &[(rec_log, true)], 0).expect("declare");
        let id_w = shape.table::<u64>(cycles, 0..=0).expect("w");
        let id_idx = shape.table::<u32>(cycles, 0..=0).expect("idx");
        let img_len = 8 * 256 + 1 + trace.row_count * 5;
        let id_img = shape.table::<F128>(img_len, 0..=0).expect("img");
        let id_h = shape.table::<u32>(8, 0..=0).expect("h");
        let id_o = shape
            .table::<u64>(2 * tiles.bases().len() * tiles.words(), 0..=0)
            .expect("o");
        let id_d = shape.table::<u64>(2 * tiles.words(), 0..=0).expect("d");
        let id_f = shape.table::<u32>(2, 0..=0).expect("f");
        let id_draws = shape.table::<F128>(2 + log_t, 0..=0).expect("draws");
        let id_out = shape.table::<F128>(6, 0..=0).expect("out");
        let ctx = test_context(&shape);

        let w = DeviceTable::from_host(&ctx, id_w, &trace.words[0]).expect("w");
        let mut indices = trace.indices.clone();
        if let Some(row) = oob_row {
            indices[2] = row;
            indices[3] = row;
        }
        let idx_dev = DeviceTable::from_host(&ctx, id_idx, &indices).expect("idx");
        let mut img_host = vec![F128::zero(); img_len];
        for r in 0..trace.row_count {
            let base = 8 * 256 + 1 + r * 5;
            img_host[base] = mix(300 + r as u64);
            img_host[base + 4] = pack_u64(0, 2);
        }
        let img_dev = DeviceTable::from_host(&ctx, id_img, &img_host).expect("img");
        let h_dev = DeviceTable::from_host(&ctx, id_h, bad_headers).expect("h");
        let o_dev = ctx
            .reserve(id_o, 2 * tiles.bases().len() * tiles.words())
            .expect("o");
        let d_dev = ctx.reserve(id_d, 2 * tiles.words()).expect("d");
        let f_dev = DeviceTable::from_host(&ctx, id_f, &[0u32, 0]).expect("f");
        let view = ResidentBigintPortView::from_history(
            id,
            1,
            pc,
            FamilyHistory::Bigint {
                headers: h_dev,
                old: o_dev,
                deltas: d_dev,
            },
            f_dev,
        )
        .expect("view");
        let family_id = view.family_id();
        let spec = StagedClassSpec {
            view,
            family_id,
            tau: vec![f(3); rec_log],
            s_adv: f(5),
            s_imm: f(7),
            link: Some(StagedClassLinkSpec {
                r_link: vec![f(11); rec_log],
                alpha_inc: f(13),
                reg_alphas: vec![f(17), f(19)],
                reg_mask: 3,
                wire_fields: 4,
            }),
        };
        let admitted = [
            (
                ResidentCycleKind::PortLink {
                    family_id,
                    rounds: log_t,
                    output_slots: 4,
                },
                4,
            ),
            (
                ResidentCycleKind::BigintCycle {
                    log_t,
                    ported_classes: 1,
                    sends_scalar_cells: false,
                },
                4,
            ),
        ];
        let (group, roles) =
            BigintCyclesGroup::stage_group(&ctx, &layout, &[spec], f(29), f(31), true, &admitted)
                .expect("stage");
        group.bind_draw(roles[0], 0).expect("bind link");
        group.bind_draw(roles[1], 1).expect("bind cyc");
        let draws_dev =
            DeviceTable::from_host(&ctx, id_draws, &vec![f(23); 2 + log_t]).expect("draws");
        let out_dev = DeviceTable::from_host(&ctx, id_out, &[F128::zero(); 6]).expect("out");
        let mut words_addrs = [0u64; 8];
        for i in [0, 1, 2, 5] {
            words_addrs[i] = w.device().addr() as u64;
        }
        let resident = RouterCyclesResident {
            words: words_addrs,
            index: idx_dev.device().addr() as u64,
            rows: 0,
            image: img_dev.device().addr() as u64,
            image_bytes: 0,
            image_endpoints: (8 * 256) as u64,
            row_count: trace.row_count as u64,
            endpoint: 0,
            cycles,
            prefix: 8,
            word_count: 6,
            sheets: 0,
            crossings: [0; 2],
            history_fault: 0,
        };
        let mut round_tables = vec![
            group.banks[0].clone(),
            group.banks[1].clone(),
            group.split_eq.clone(),
            group.partials.clone(),
            group.config.clone(),
            group.fault_ordered.clone(),
            w.ordered_fields(),
            idx_dev.ordered_fields(),
            img_dev.clone(),
            draws_dev.clone(),
            out_dev.clone(),
        ];
        round_tables.extend(group.header_tables.iter().cloned());
        dispatch_kernel(
            &ctx,
            "bjg_bigint_cycles_round",
            round_tables.iter(),
            |stream| {
                group
                    .enqueue_group_round_with(
                        out_dev.device_mut(),
                        stream,
                        |table| Ok(table.device().addr() as u64),
                        |slot| {
                            Ok(draws_dev
                                .device()
                                .wrapping_byte_add(slot * size_of::<F128>())
                                .addr() as u64)
                        },
                        resident,
                        0,
                        2,
                    )
                    .expect("round 0")
            },
        )
        .expect("dispatch round 0");
        group.check_fault()?;
        assert_eq!(group.fault.to_host().expect("fault")[0], 0);
        Ok(out_dev.to_host().expect("read out"))
    };

    let run_z_link_case = |bad_headers: &[u32]| -> Result<F128, BigintScheduleError> {
        let log_t = 5usize;
        let id = test_identity(log_t as u32, 12);
        let cf = ClassFixture::occupied(1, vec![2, 5], true, 9100);
        let placed = placed_classes_for(log_t, &[cf]);
        let pc = &placed[0];
        let tiles = pc.ports().expect("ports");
        let rec_log = tiles.capacity_log() as usize;

        let mut shape = Shape::new(log_t as u32, 1, Vec::new());
        let id_h = shape.table::<u32>(8, 0..=0).expect("h");
        let id_o = shape
            .table::<u64>(2 * tiles.bases().len() * tiles.words(), 0..=0)
            .expect("o");
        let id_d = shape.table::<u64>(2 * tiles.words(), 0..=0).expect("d");
        let id_f = shape.table::<u32>(2, 0..=0).expect("f");
        let id_rbit = shape.table::<F128>(6, 0..=0).expect("rbit");
        let id_rlink = shape.table::<F128>(rec_log.max(1), 0..=0).expect("rlink");
        let id_ralpha = shape.table::<F128>(2, 0..=0).expect("ralpha");
        let id_zeq = shape
            .table::<F128>(split_eq_fields(rec_log), 0..=0)
            .expect("zeq");
        let id_zpart = shape.table::<F128>(MAX_ROUND_BLOCKS, 0..=0).expect("zpart");
        let id_zout = shape.table::<F128>(1, 0..=0).expect("zout");
        let ctx = test_context(&shape);

        let h_dev = DeviceTable::from_host(&ctx, id_h, bad_headers).expect("h");
        let o_dev = ctx
            .reserve(id_o, 2 * tiles.bases().len() * tiles.words())
            .expect("o");
        let d_dev = ctx.reserve(id_d, 2 * tiles.words()).expect("d");
        let f_dev = DeviceTable::from_host(&ctx, id_f, &[0u32, 0]).expect("f");
        let view = ResidentBigintPortView::from_history(
            id,
            1,
            pc,
            FamilyHistory::Bigint {
                headers: h_dev,
                old: o_dev,
                deltas: d_dev,
            },
            f_dev.clone(),
        )
        .expect("view");
        let rbit = DeviceTable::from_host(&ctx, id_rbit, &[f(3); 6]).expect("rbit");
        let rlink = DeviceTable::from_host(&ctx, id_rlink, &vec![f(5); rec_log]).expect("rlink");
        let ralpha = DeviceTable::from_host(&ctx, id_ralpha, &[f(7), f(11)]).expect("ralpha");
        let res = eval_class_link_target(
            &ctx,
            id,
            1,
            &view,
            &rbit,
            Some(&rlink),
            &ralpha,
            id_zeq,
            id_zpart,
            id_zout,
        );
        if res.is_ok() {
            assert_eq!(f_dev.to_host().expect("fault")[0], 0);
        } else {
            assert_ne!(f_dev.to_host().expect("fault")[0], 0);
        }
        res
    };

    let fl1 = 1u32 << 26;
    let valid = [2 | fl1, 8, 16, 0, 5 | fl1, 24, 32, 0];
    let oob_cycle = [2 | fl1, 8, 16, 0, 32 | fl1, 24, 32, 0];
    let eq_cycle = [5 | fl1, 8, 16, 0, 5 | fl1, 24, 32, 0];
    let desc_cycle = [6 | fl1, 8, 16, 0, 5 | fl1, 24, 32, 0];
    let wrong_flavour = [2, 8, 16, 0, 5 | fl1, 24, 32, 0];
    let oob_base = [2 | fl1, 4094, 16, 0, 5 | fl1, 24, 32, 0];

    // Control: valid headers & valid row pass with clear fault latch.
    let control = run_case(&valid, None).expect("control");
    assert!(run_z_link_case(&valid).is_ok());

    // Bad headers set the device fault latch and surface the typed error.
    for bad in [
        &oob_cycle,
        &eq_cycle,
        &desc_cycle,
        &wrong_flavour,
        &oob_base,
    ] {
        assert!(matches!(
            run_case(bad, None),
            Err(ScheduleError::Op {
                op_index: 0,
                kind: Failure::TableShape
            })
        ));
    }
    for bad in [&oob_cycle, &wrong_flavour, &oob_base] {
        assert!(matches!(
            run_z_link_case(bad),
            Err(BigintScheduleError::DeviceFault)
        ));
    }

    // Out-of-range bytecode row index (`row == row_count` and `u32::MAX`) preserves native
    // `router_cycles.cu` bounds check: clamps Advice and Imm to zero without faulting or OOB read.
    let oob_eq = run_case(&valid, Some(13)).expect("oob eq");
    let oob_max = run_case(&valid, Some(u32::MAX)).expect("oob max");
    assert_eq!(oob_eq, oob_max);
    assert_ne!(oob_eq, control);
}

// keep: (c) sparse-to-compact round polynomials, terminal openings, final claims, and z_link match dense CPU across log_t 2..=7 and prefixes 4 and 8
#[cfg(not(feature = "cuda"))]
#[test]
fn parity_log_t_2_to_7_prefixes_4_and_8_and_superblock_crossings() {
    run_parity_log_t_2_to_7_matrix();
}

// keep: (c) sparse leader scan and round-4 dense switch match CPU on runs crossing warp (31/32), block (127/128), and superblock boundaries
#[cfg(not(feature = "cuda"))]
#[test]
fn parity_warp_block_superblock_boundary_runs() {
    run_parity_warp_block_superblock_boundary();
}

// keep: (c) mixed empty/unlinked classes, entirely empty classes, and singleton record_bits=0 through dense switch match CPU
#[cfg(not(feature = "cuda"))]
#[test]
fn parity_empty_unlinked_and_singleton_dense_switch() {
    run_parity_empty_unlinked_and_singleton();
    run_parity_nonzero_flavours_and_mixed_capacities();
}

// keep: (e) validate latches device fault on OOB cycle, non-monotonic cycle, wrong flavour, or OOB port base; OOB bytecode row clamps to zero without faulting
#[cfg(not(feature = "cuda"))]
#[test]
fn fault_latch_rejects_bad_headers_and_oob_row_clamps_to_zero() {
    run_fault_latch_cases();
}

#[cfg(feature = "cuda")]
mod device {
    use super::*;

    // keep: (c) CUDA sparse-to-compact kernels match dense CPU across log_t 2..=7, prefixes 4 and 8, and superblock crossings
    #[test]
    #[ignore = "device suite: requires CUDA GPU"]
    fn device_parity_log_t_2_to_7_and_superblock_crossings() {
        let before = DeviceTelemetry::local();
        run_parity_log_t_2_to_7_matrix();
        assert!(DeviceTelemetry::local().since(before).launches > 0);
    }

    // keep: (c) CUDA sparse-to-compact kernels match dense CPU across warp/block/superblock boundaries, empty/unlinked/singleton classes, nonzero flavours, and mixed capacities
    #[test]
    #[ignore = "device suite: requires CUDA GPU"]
    fn device_parity_boundary_empty_flavours_and_capacities() {
        let before = DeviceTelemetry::local();
        run_parity_warp_block_superblock_boundary();
        run_parity_empty_unlinked_and_singleton();
        run_parity_nonzero_flavours_and_mixed_capacities();
        assert!(DeviceTelemetry::local().since(before).launches > 0);
    }

    // keep: (c) CUDA sparse-to-compact kernels match dense CPU on a multi-block, multi-superblock log_t=15 shape (blocks > 1 on every sparse, scatter, materialize, dense, terminal, and z_link kernel)
    #[test]
    #[ignore = "device suite: requires CUDA GPU"]
    fn device_large_multi_block_superblock_matches_cpu() {
        let log_t = 15usize;
        let cycles = 1u32 << log_t;
        let prefix = 1usize << 13;
        let trace = TraceFixture::new(log_t, prefix, 15_001);

        let c0: Vec<u32> = (0..cycles).filter(|&t| t % 15 == 0).collect();
        let c1: Vec<u32> = (0..cycles).filter(|&t| t % 29 == 1).collect();
        let c2: Vec<u32> = (0..cycles).filter(|&t| t % 41 == 3).collect();
        let c3: Vec<u32> = (0..cycles).filter(|&t| t % 67 == 5).collect();
        let total_live = c0.len() + c1.len() + c2.len() + c3.len();
        let bank_a_stride = 1usize << (log_t - DENSE_ROUND);
        // Verify the shape drives blocks > 1 on sparse, scatter, validate, materialize, dense,
        // terminal, and z_link kernels, with 2048 superblocks and layout well under 1 GiB.
        assert!(bank_a_stride > 1);
        assert!(grid_128(total_live, MAX_ROUND_BLOCKS) > 1);
        assert!(grid_128(total_live, TERM_BLOCKS) > 1);
        assert!(materialize_blocks(bank_a_stride) > 1);
        assert!(grid_128(bank_a_stride >> 2, MAX_ROUND_BLOCKS) > 1);
        assert!(grid_128(split_eq_fields(13), MAX_ROUND_BLOCKS) > 1);
        assert!(grid_128(c0.len(), MAX_ROUND_BLOCKS) > 1);
        let mut check_shape = Shape::new(log_t as u32, 1, Vec::new());
        let check_layout = BigintCyclesLayout::declare(
            &mut check_shape,
            log_t,
            &[(13, true), (11, true), (10, false), (9, true)],
            0,
        )
        .expect("declare");
        assert!(check_layout.total_bytes() < (1usize << 30));

        let classes = vec![
            ClassFixture::occupied_with_capacity(0, 4097, c0, true, 15_100),
            ClassFixture::occupied_with_capacity(3, 2048, c1, true, 15_200),
            ClassFixture::occupied_with_capacity(4, 1024, c2, false, 15_300),
            ClassFixture::occupied_with_capacity(7, 512, c3, true, 15_400),
        ];
        let before = DeviceTelemetry::local();
        assert_group_parity(&trace, &classes, true, true);
        assert!(DeviceTelemetry::local().since(before).launches > 0);
    }

    // keep: (e) CUDA fault latch rejects bad headers with typed errors, clamps OOB bytecode rows to zero without faulting, and stays clear on clean runs
    #[test]
    #[ignore = "device suite: requires CUDA GPU"]
    fn device_fault_latch_rejects_bad_headers_and_oob_row_clamps_to_zero() {
        let before = DeviceTelemetry::local();
        run_fault_latch_cases();
        assert!(DeviceTelemetry::local().since(before).launches > 0);
    }
}
