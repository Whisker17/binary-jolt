use super::*;
use crate::claims::bytecode_read::FamilyOccupancy;
use crate::points::eq_index;
use binary_jolt_arith::bytecode::LoweringInstruction;
use binary_jolt_arith::integer::MOpcode;
use binary_jolt_arith::{Addon, BytecodeColumn, LaneTag, Layout, MemoryFamily, Mode};
use jolt_field::{Ring, Zero, F128};
use jolt_program::image::decode::decode_instruction;
use jolt_riscv::RV64IMAC_JOLT;

struct Draws(u64);
impl Draws {
    fn next(&mut self) -> F128 {
        let mut word = || {
            self.0 = self
                .0
                .wrapping_mul(6_364_136_223_846_793_005)
                .wrapping_add(1);
            u128::from(self.0 >> 1)
        };
        F128::from_raw(word() << 64 | word())
    }
    fn point(&mut self, n: usize) -> Vec<F128> {
        (0..n).map(|_| self.next()).collect()
    }
}

fn lift(word: u64, point: &[F128]) -> F128 {
    (0..64)
        .filter(|bit| (word >> bit) & 1 == 1)
        .map(|bit| eq_index(point, bit).unwrap())
        .fold(F128::zero(), |sum, weight| sum + weight)
}

fn consumer(
    claim: BytecodeConsumer,
    row: &BytecodeRow,
    points: &BytecodeReadPoints<F128>,
) -> (usize, F128) {
    let bit = |value| F128::from_u64(u64::from(value));
    let register = |point: &[F128], name: u8| eq_index(point, usize::from(name ^ 1)).unwrap();
    match claim {
        BytecodeConsumer::Exit => (0, bit(row.exit)),
        BytecodeConsumer::Advice => (0, bit(row.variant == Some(Variant::ADVICE))),
        BytecodeConsumer::Pair => (1, bit(row.pair)),
        BytecodeConsumer::Rs1Reflected => (1, register(&points.a_reg[..5], row.rs1)),
        BytecodeConsumer::Rs2Reflected => (1, register(&points.a_reg, row.rs2)),
        BytecodeConsumer::RdReadReflected => (1, register(&points.a_reg, row.rd)),
        BytecodeConsumer::RdWriteReflected => (2, register(&points.a_reg, row.rd)),
    }
}

/// `[H_Router, H_Read, H_Val, H_Entry, H_Next]` on one row from its decoded
/// fields: native Rs1 reads the five-coordinate prefix of `a_reg`.
fn dense_row(
    configuration: Configuration,
    row: &BytecodeRow,
    pc: u64,
    p: &BytecodeReadPoints<F128>,
    c: &BytecodeReadAddressChallenges<F128>,
    consumers: &[(BytecodeConsumer, F128)],
) -> [F128; 5] {
    let geometry =
        c.fall_through_pc * lift(pc.wrapping_add(4), &p.r_bit) + c.pc * lift(pc, &p.r_bit);
    let pc_lift = lift(pc, &p.r_bit);
    let Some(v) = row.variant else {
        return [
            geometry,
            F128::zero(),
            F128::zero(),
            c.entry * pc_lift,
            c.next * pc_lift,
        ];
    };
    let digit = |selector, point: &[F128]| {
        configuration
            .kind_digit(v, selector)
            .map_or(F128::zero(), |digit| eq_index(point, digit).unwrap())
    };
    let mut router = c.imm * lift(row.imm, &p.r_bit)
        + c.pc_plus_imm * lift(row.pc_plus_imm, &p.r_bit)
        + geometry
        + c.variant * eq_index(&p.q_variant, configuration.selector(v).unwrap()).unwrap()
        + c.shift_kind * digit(KindSelector::Shift, &p.q_shift)
        + c.access_kind * digit(KindSelector::Access, &p.q_access)
        + c.key_kind * digit(KindSelector::Key, &p.q_key);
    if configuration.kind_digit(v, KindSelector::Branch).is_some() {
        router += c.branch;
    }
    let read = c.rs1_ra * eq_index(&p.a_reg[..5], usize::from(row.rs1)).unwrap()
        + c.rs2_ra * eq_index(&p.a_reg, usize::from(row.rs2)).unwrap()
        + c.rd_wa_read * eq_index(&p.a_reg, usize::from(row.rd)).unwrap();
    let mut val = c.rd_wa_write * eq_index(&p.a_reg, usize::from(row.rd)).unwrap();
    if v.is_store() {
        val += c.store;
    }
    let mut weights = [router, read, val, c.entry * pc_lift, c.next * pc_lift];
    for &(claim, coefficient) in consumers {
        let (output, value) = consumer(claim, row, p);
        weights[output] += coefficient * value;
    }
    weights
}

fn instructions(configuration: Configuration) -> Vec<LoweringInstruction> {
    let decode = |word, pc| {
        LoweringInstruction::Source(decode_instruction(word, pc, false, RV64IMAC_JOLT).unwrap())
    };
    // LD, LW, SH, LD x0, ADD and SUB, then each family's flavours.
    let mut list = vec![
        decode(0x0002_b183, 0x100),
        decode(0x0002_a203, 0x104),
        decode(0x0062_9023, 0x108),
        decode(0x0002_b003, 0x10c),
        decode(0x0062_81b3, 0x110),
        decode(0x4062_81b3, 0x114),
    ];
    let mut modes = Vec::new();
    if configuration.m() {
        modes.extend(MOpcode::ALL.map(Mode::Mul));
    }
    if configuration.zbc() {
        modes.extend((0..3).map(Mode::Cl));
    }
    if configuration.xgf128() {
        modes.extend((0..9).map(|f| Mode::Gf(f % 3)));
    }
    for (index, mode) in modes.into_iter().enumerate() {
        list.push(LoweringInstruction::Family {
            pc: 0x118 + 4 * index as u64,
            mode,
            rs1: 4,
            rs2: 6,
            rd: 2,
        });
    }
    list
}

/// The column reconstruction against a dense oracle built from the
/// decoded `BytecodeRow` fields, with every consumer coefficient present.
// keep: (c) configured column weights agree with the decoded-row evaluation
#[test]
fn configured_weights_from_columns_match_the_decoded_rows() {
    let mut draws = Draws(7);
    for (configuration, log_k) in [
        (Configuration::RV64I.with(Addon::M), 6),
        (Configuration::RV64I.with(Addon::Zicclsm), 11),
        (Configuration::RV64I.with(Addon::Zbc), 6),
        (Configuration::RV64I.with(Addon::Xgf128), 6),
        (Configuration::RV64I.with(Addon::Zbc).with(Addon::Xgf128), 6),
        (
            Configuration::RV64I
                .with(Addon::M)
                .with(Addon::Zicclsm)
                .with(Addon::Zbc),
            11,
        ),
        (
            Configuration::RV64I
                .with(Addon::M)
                .with(Addon::Zicclsm)
                .with(Addon::Xgf128),
            11,
        ),
        (
            Configuration::RV64I
                .with(Addon::M)
                .with(Addon::Zicclsm)
                .with(Addon::Zbc)
                .with(Addon::Xgf128),
            11,
        ),
    ] {
        let log_ram = configuration.min_log_ram().max(6);
        let layout = Layout::new_with_configuration(log_k, log_ram, 0x1000, configuration).unwrap();
        let code = Bytecode::preprocess_descriptors(&instructions(configuration), &layout).unwrap();
        let extent = code.extent();
        assert!(!extent.is_power_of_two(), "{configuration}");
        let rows_past_text = code.rows().len() as u64 - extent;
        if configuration.ap() {
            assert!(
                code.rows()[extent as usize..]
                    .iter()
                    .all(|row| row.variant.is_none()),
                "{configuration}: {rows_past_text} invalid rows past the text"
            );
        }
        let code = if configuration.ap() {
            code.with_continuations().unwrap()
        } else {
            code
        };
        let points = BytecodeReadPoints::configured(
            configuration,
            &draws.point(SHORT_VARIABLES),
            draws.point(configuration.log_register_count()),
            draws.point(3),
            draws.point(3),
            draws.point(3),
        )
        .unwrap();
        let c = BytecodeReadAddressChallenges {
            straddle: None,
            imm: draws.next(),
            fall_through_pc: draws.next(),
            pc_plus_imm: draws.next(),
            pc: draws.next(),
            variant: draws.next(),
            shift_kind: draws.next(),
            access_kind: draws.next(),
            key_kind: draws.next(),
            branch: draws.next(),
            rs1_ra: draws.next(),
            rs2_ra: draws.next(),
            rd_wa_read: draws.next(),
            rd_wa_write: draws.next(),
            store: draws.next(),
            entry: draws.next(),
            next: draws.next(),
            kappa: draws.next(),
            exit: None,
            family: Vec::new(),
            capture: None,
        };
        let occupancy = FamilyOccupancy {
            advice: configuration.adv(),
            bigint: false,
            pair: configuration.xgf128(),
        };
        let consumers = BytecodeConsumer::present(configuration, occupancy)
            .into_iter()
            .map(|(_, claim)| (claim, draws.next()))
            .collect::<Vec<_>>();
        for (claim, _) in &consumers {
            assert!(
                code.rows()
                    .iter()
                    .any(|row| row.variant.is_some() && !consumer(*claim, row, &points).1.is_zero()),
                "{configuration}: {claim:?} is zero on every row"
            );
        }
        let weights =
            BytecodeWeights::configured(configuration, extent, &points, &c, consumers.clone())
                .unwrap();
        let a_bc = draws.point(log_k);
        let mut dense = [F128::zero(); 5];
        for (k, row) in code.rows().iter().enumerate() {
            let pc = code.pc_at_index(k).unwrap();
            let eq = eq_index(&a_bc, k).unwrap();
            let values = dense_row(configuration, row, pc, &points, &c, &consumers);
            assert_eq!(
                weights.row(row, pc).unwrap(),
                values,
                "{configuration} row {k}"
            );
            for (sum, value) in dense.iter_mut().zip(values) {
                *sum += eq * value;
            }
        }
        let codec = Codec::for_configuration(configuration, code.lowest_address(), code.pc_base());
        let mut rows = vec![BitsRow::default(); code.rows().len()];
        crate::program::encode_bytecode(&code, &mut rows).unwrap();
        let columns = packed_bytecode_columns(&rows, &a_bc, configuration).unwrap();
        assert_eq!(
            weights.from_columns(&columns, &codec, &a_bc).unwrap(),
            dense,
            "{configuration}"
        );
        let rv64i = Codec::new(code.lowest_address(), code.pc_base());
        assert!(weights.from_columns(&columns, &rv64i, &a_bc).is_err());
    }
}

/// RAM and `pc_base` pairs: the first table branches below address zero,
/// the middle one has rows on both sides of 2^32, and the last one's
/// `AUIPC` values wrap past 2^64.
const BASES: [(u64, u64); 3] = [
    (0, 0),
    ((1 << 31) - (1 << 16), (1 << 32) - (1 << 20)),
    (u64::MAX - (1 << 22) + 1, 0_u64.wrapping_sub(1 << 30)),
];

#[derive(Clone, Copy, Debug)]
enum Target {
    Column(BytecodeColumn),
    Consumer(BytecodeConsumer),
}

/// Weights whose one nonzero coefficient weighs one column or claim.
struct Probe {
    weights: BytecodeWeights<F128>,
    target: Target,
    coefficient: F128,
}

type Coefficient = fn(&mut BytecodeReadAddressChallenges<F128>) -> &mut F128;

fn probes(
    configuration: Configuration,
    extent: u64,
    points: &BytecodeReadPoints<F128>,
    draws: &mut Draws,
) -> Vec<Probe> {
    let zero = F128::zero();
    let none = BytecodeReadAddressChallenges {
        straddle: None,
        imm: zero,
        fall_through_pc: zero,
        pc_plus_imm: zero,
        pc: zero,
        variant: zero,
        shift_kind: zero,
        access_kind: zero,
        key_kind: zero,
        branch: zero,
        rs1_ra: zero,
        rs2_ra: zero,
        rd_wa_read: zero,
        rd_wa_write: zero,
        store: zero,
        entry: zero,
        next: zero,
        kappa: zero,
        exit: None,
        family: Vec::new(),
        capture: None,
    };
    let columns: [(BytecodeColumn, Coefficient); 8] = [
        (BytecodeColumn::Imm, |c| &mut c.imm),
        (BytecodeColumn::PCPlusImm, |c| &mut c.pc_plus_imm),
        (BytecodeColumn::PC, |c| &mut c.pc),
        (BytecodeColumn::FallThroughPC, |c| &mut c.fall_through_pc),
        (BytecodeColumn::Variant, |c| &mut c.variant),
        (BytecodeColumn::Rs1Ra, |c| &mut c.rs1_ra),
        (BytecodeColumn::Rs2Ra, |c| &mut c.rs2_ra),
        (BytecodeColumn::RdWa, |c| &mut c.rd_wa_read),
    ];
    let occupancy = FamilyOccupancy {
        advice: configuration.adv(),
        bigint: false,
        pair: false,
    };
    let mut probes = Vec::new();
    for (column, field) in columns {
        let coefficient = draws.next();
        let mut challenges = none.clone();
        *field(&mut challenges) = coefficient;
        probes.push((Target::Column(column), coefficient, challenges, Vec::new()));
    }
    for (_, claim) in BytecodeConsumer::present(configuration, occupancy) {
        let coefficient = draws.next();
        probes.push((
            Target::Consumer(claim),
            coefficient,
            none.clone(),
            vec![(claim, coefficient)],
        ));
    }
    probes
        .into_iter()
        .map(|(target, coefficient, challenges, consumers)| Probe {
            weights: BytecodeWeights::configured(
                configuration,
                extent,
                points,
                &challenges,
                consumers,
            )
            .unwrap(),
            target,
            coefficient,
        })
        .collect()
}

/// Encodes a valid `row` and checks each probe's production fold of its
/// lanes, at the Boolean point of row `k`, against `column_for` (or the
/// decoded claim value). Returns the `PCPlusImm` high-word flag, 0 for none.
fn check_row(
    configuration: Configuration,
    codec: &Codec,
    probes: &[Probe],
    points: &BytecodeReadPoints<F128>,
    (row, k, log_k): (&BytecodeRow, usize, usize),
) -> usize {
    let bits = codec.encode(row).unwrap();
    let bit = |lane: usize| (bits[lane / 64] >> (lane % 64)) & 1;
    let lanes = LaneLayout::new(configuration);
    assert!((lanes.used()..SHEET_COLUMNS).all(|lane| bit(lane) == 0));
    let columns: Vec<_> = (0..SHEET_COLUMNS)
        .map(|lane| F128::from_u64(bit(lane)))
        .collect();
    let a_bc: Vec<_> = (0..log_k)
        .map(|i| F128::from_u64(((k >> i) & 1) as u64))
        .collect();
    let names: Vec<_> = configuration.register_names().map(usize::from).collect();
    for probe in probes {
        let (output, value) = match probe.target {
            Target::Consumer(claim) => consumer(claim, row, points),
            Target::Column(column) => {
                // Rs2 and Rd one-hot bits are positions among the register names.
                let (output, point, named): (_, &[F128], _) = match column {
                    BytecodeColumn::Rs1Ra => (1, &points.a_reg[..RS1_VARIABLES], false),
                    BytecodeColumn::Rs2Ra | BytecodeColumn::RdWa => (1, &points.a_reg, true),
                    BytecodeColumn::Variant => (0, &points.q_variant, false),
                    BytecodeColumn::Valid
                    | BytecodeColumn::PC
                    | BytecodeColumn::Imm
                    | BytecodeColumn::FallThroughPC
                    | BytecodeColumn::PCPlusImm => (0, &points.r_bit, false),
                };
                let word = row.column_for(column, configuration);
                let value = (0..64)
                    .filter(|b| (word >> b) & 1 == 1)
                    .map(|b| eq_index(point, if named { names[b] } else { b }).unwrap())
                    .fold(F128::zero(), |sum, weight| sum + weight);
                (output, value)
            }
        };
        assert_eq!(
            probe.weights.from_columns(&columns, codec, &a_bc).unwrap()[output],
            probe.coefficient * value,
            "{configuration} row {k} {:?}",
            probe.target
        );
    }
    lanes
        .pc_plus_imm_high
        .clone()
        .position(|lane| bit(lane) == 1)
        .map_or(0, |d| d + 1)
}

/// Two `AUIPC` rows at the offsets `-2^31` and `2^31 - 2^12` at each end,
/// an access, a branch 4 KiB back and a jump 1 MiB ahead to the family
/// rows, which with the middle base lie above 2^32.
fn boundary_corpus(configuration: Configuration, pc_base: u64) -> Vec<LoweringInstruction> {
    let decode = |word, pc| {
        LoweringInstruction::Source(decode_instruction(word, pc, false, RV64IMAC_JOLT).unwrap())
    };
    let auipc = [0x8000_0297, 0x7fff_f317];
    // auipc x5, auipc x6, ld x3, 0(x5), beq x5, x6, -4096, jal x1, 2^20 - 16
    let mut list = auipc
        .into_iter()
        .chain([0x0002_b183, 0x8062_8063, 0x7f1f_f0ef])
        .zip((pc_base..).step_by(4))
        .map(|(word, pc)| decode(word, pc))
        .collect::<Vec<_>>();
    let mut pc = pc_base + (1 << 20);
    let mut next = || {
        pc += 4;
        pc - 4
    };
    if configuration.m() {
        for word in [
            0x0262_81b3,
            0x0262_b1b3,
            0x0262_81bb,
            0x0262_91b3,
            0x0262_a1b3,
            0x0262_c1b3,
            0x0262_d1b3,
            0x0262_e1b3,
            0x0262_f1b3,
            0x0262_c1bb,
            0x0262_d1bb,
            0x0262_e1bb,
            0x0262_f1bb,
            0x0262_c033,
        ] {
            list.push(decode(word, next()));
        }
    }
    for (present, mode, (rs1, rs2, rd)) in [
        (configuration.zbc(), Mode::Cl as fn(u8) -> Mode, (3, 5, 7)),
        (configuration.xgf128(), Mode::Gf, (4, 6, 2)),
    ] {
        if present {
            for flavour in 0..3 {
                list.push(LoweringInstruction::Family {
                    pc: next(),
                    mode: mode(flavour),
                    rs1,
                    rs2,
                    rd,
                });
            }
        }
    }
    if configuration.xkeccak() {
        for flavour in 0..3 {
            list.push(LoweringInstruction::Call {
                family: MemoryFamily::Keccak,
                pc: next(),
                flavour,
            });
        }
    }
    for word in auipc {
        list.push(decode(word, next()));
    }
    list
}

/// Lanes AC4: over the honest corpus at each base, the verifier's
/// fold of `Codec::encode` lanes equals `column_for` on every valid row,
/// and the rows use every `PCPlusImm` high word but `H + 2`.
// keep: (c) honest bytecode reads reconstruct PCs across the 32-bit boundary
#[test]
fn codec_lanes_fold_to_column_for_across_the_high_word_boundaries() {
    let mut draws = Draws(11);
    for configuration in Configuration::ALL {
        let mut windows = [false; 4];
        for (lowest, pc_base) in BASES {
            let layout = Layout::new_with_configuration(19, 6, lowest, configuration).unwrap();
            let code =
                Bytecode::preprocess_descriptors(&boundary_corpus(configuration, pc_base), &layout)
                    .unwrap();
            assert_eq!(code.pc_base(), pc_base);
            let last = code.decoded_rows().last().unwrap().pc;
            assert_eq!(last >> 32 != pc_base >> 32, pc_base == BASES[1].1);
            let points = BytecodeReadPoints::configured(
                configuration,
                &draws.point(SHORT_VARIABLES),
                draws.point(configuration.log_register_count()),
                draws.point(3),
                draws.point(3),
                draws.point(3),
            )
            .unwrap();
            let probes = probes(configuration, code.extent(), &points, &mut draws);
            let codec =
                Codec::for_configuration(configuration, code.lowest_address(), code.pc_base());
            for (k, row) in code.rows().iter().enumerate() {
                if row.variant.is_some() {
                    let d = check_row(
                        configuration,
                        &codec,
                        &probes,
                        &points,
                        (row, k, code.log_K()),
                    );
                    windows[d] = true;
                }
            }
        }
        assert!(
            windows[..3].iter().all(|covered| *covered),
            "{configuration}"
        );
    }
}

/// One row of each variant per base, whose read `PCPlusImm` takes each
/// high word `H - 1 + d` in turn, folds to `column_for`; an invalid row
/// with every field set encodes to zero lanes.
// keep: (d) encoded lanes reconstruct read columns across all high-word values
#[test]
fn codec_lanes_fold_to_column_for_on_every_variant_and_high_word() {
    let mut draws = Draws(13);
    for configuration in Configuration::ALL {
        for (lowest, pc_base) in BASES {
            let points = BytecodeReadPoints::configured(
                configuration,
                &draws.point(SHORT_VARIABLES),
                draws.point(configuration.log_register_count()),
                draws.point(3),
                draws.point(3),
                draws.point(3),
            )
            .unwrap();
            let probes = probes(configuration, 1 << 9, &points, &mut draws);
            let codec = Codec::for_configuration(configuration, lowest, pc_base);
            let below = ((pc_base >> 32) as u32).wrapping_sub(1);
            let mut windows = [false; 4];
            for (index, variant) in configuration.variants().enumerate() {
                let (mode, port) = if variant != Variant::ADVICE {
                    (None, None)
                } else if configuration.m() {
                    (Some(Mode::Mul(MOpcode::MULW)), None)
                } else if configuration.zbc() {
                    (Some(Mode::Cl(1)), None)
                } else if configuration.xgf128() {
                    (Some(Mode::Gf(0)), None)
                } else {
                    let family = if configuration.xkeccak() {
                        MemoryFamily::Keccak
                    } else {
                        MemoryFamily::Bigint
                    };
                    let layout = Layout::new_with_configuration(4, 12, 0, configuration).unwrap();
                    let call = LoweringInstruction::Call {
                        pc: 0,
                        family,
                        flavour: 0,
                    };
                    let code = Bytecode::preprocess_descriptors(&[call], &layout).unwrap();
                    (None, Some(*code.decoded_rows().first().unwrap()))
                };
                // Row 0x40 of a 2^9-row text table.
                let pc = pc_base + 0x100;
                let mut row = BytecodeRow {
                    variant: Some(variant),
                    pc,
                    fall_through_pc: pc + 4,
                    pc_plus_imm: u64::from(below.wrapping_add(index as u32 % 4)) << 32
                        | 0x7654_3210,
                    imm: if variant.access().is_some() {
                        (-17_i64 as u64).wrapping_sub(lowest)
                    } else {
                        mode.map(|mode| u64::from(mode.code()))
                            .or(port.map(|row| row.imm))
                            .unwrap_or(-17_i64 as u64)
                    },
                    rs1: 7,
                    rs2: 19,
                    rd: 23,
                    mode,
                    call: port.and_then(|row| row.call),
                    ..BytecodeRow::default()
                };
                if matches!(row.mode, Some(Mode::Gf(_))) {
                    row.pair = true;
                    (row.rs1, row.rs2, row.rd) = (6, 18, 22);
                }
                if !Codec::reads_pc_plus_imm(configuration, &row) {
                    row.pc_plus_imm = pc;
                }
                let d = check_row(configuration, &codec, &probes, &points, (&row, 0x40, 9));
                windows[d] |= Codec::reads_pc_plus_imm(configuration, &row);
            }
            assert_eq!(windows, [true; 4], "{configuration}");
            let invalid = BytecodeRow {
                variant: None,
                pc: 1,
                imm: u64::MAX,
                pc_plus_imm: u64::MAX,
                fall_through_pc: u64::MAX,
                rs1: 31,
                rs2: 36,
                rd: 34,
                exit: true,
                pair: false,
                mode: Some(Mode::Cl(255)),
                call: None,
                tag: Some(LaneTag {
                    family: 255,
                    tag: u16::MAX,
                }),
            };
            assert_eq!(codec.encode(&invalid), Ok([0; 4]));
            assert_eq!(
                BytecodeColumn::ALL.map(|column| invalid.column_for(column, configuration)),
                [0; 9]
            );
        }
    }
}
