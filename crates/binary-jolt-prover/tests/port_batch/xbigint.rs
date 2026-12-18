//! Xbigint port tiles on the unified M placement: the CPU scatter writes each
//! port-mode class's records onto its placed rectangles, and the port batch's
//! tensor claims close on them through the trace opening or `open.columns`.

use crate::asm;
use crate::columns::{cell, close_claims, Rejection};
use crate::fixture::{prepare_elf_padded_with_scheme, Prepared};
use crate::key::{calls, port_code, segment_widths};
use crate::records::{self, points, After, Earlier};
use crate::stage::{Case, Ported, RecordedPortBatch};
use binary_jolt_arith::family::capacity::{ranges, RecordEntries, RecordEntry, RecordType};
use binary_jolt_arith::family::segments::Rect;
use binary_jolt_arith::integer::bigint::{BigintClass, WideViewKind};
use binary_jolt_arith::integer::MOpcode;
use binary_jolt_arith::{Addon, BitsRow, Configuration};
use binary_jolt_isa::BigintFlavour;
use binary_jolt_prover::bitz::piop::BigintRows;
use binary_jolt_prover::bitz::placement;
use binary_jolt_prover::bitz::witness::GroupedBlock;
use binary_jolt_prover::prover::bigint::ports::write;
use binary_jolt_prover::stages::link::ports::PortRecord;
use binary_jolt_prover::stages::reduce::cycles::family::evaluate;
use binary_jolt_verifier::admission::descriptor::rows;
use binary_jolt_verifier::admission::Admission;
use binary_jolt_verifier::admission::DescriptorPolicy;
use binary_jolt_verifier::bitz::bigint::{BigintClassPlacement, BigintHeader};
use binary_jolt_verifier::bitz::exponent::claims::{BitClaim, ClaimKind, TensorTerm};
use binary_jolt_verifier::bitz::leaves::compile;
use binary_jolt_verifier::bitz::piop::IntegerLayout;
use binary_jolt_verifier::bitz::plan::IntegerClass;
use binary_jolt_verifier::error::BinaryJoltVerifierError;
use binary_jolt_verifier::program::ProgramMode;
use binary_jolt_verifier::stages::reduce::cycles::family::TensorClaim;
use binary_jolt_verifier::stages::reduce::ports::{PortGeometry, WordSource};
use binary_jolt_verifier::statement::CheckedInputs;
use binary_jolt_verifier::transcript::recorded_fixture;
use binary_jolt_verifier::whir::error::WhirError;
use binary_jolt_verifier::whir::WhirBits;
use jolt_field::{Zero, F128};
use jolt_verifier::VerifierError;
use std::collections::BTreeMap;
use std::iter::once;
use tracer::emulator::elf_analyzer::test_elf::{build_elf64, StrtabOrder};

#[path = "xbigint/links.rs"]
mod links;
#[path = "xbigint/prefix.rs"]
mod prefix;

const MULMOD: usize = 0;
const INVMOD: usize = 1;
/// A second `MULMOD` class, under another prime.
const MULMOD_2: usize = 2;
/// [`MULMOD_2`]'s records write `output ⊕ TWIN`, so its `Δ_C` words differ
/// from [`MULMOD`]'s.
const TWIN: u64 = 0x9e37_79b9_7f4a_7c15;

/// `bigint_vectors.rs`'s operands.
const OPERAND: [u64; 4] = [0x0102_0304_0506_0708, 0x0910_1112_1314_1516, 17, 18];
const TWO: [u64; 4] = [2, 0, 0, 0];
const OLD_C: [u64; 4] = [19, 20, 21, 22];

/// A live class: its ordinal and live record count.
#[derive(Clone, Copy)]
struct Class {
    ordinal: usize,
    live: usize,
}

/// Call `c` writes as `records::mulmod`'s call `c mod 3`.
fn cyclic_after(call: usize, lane: usize, address: usize) -> u64 {
    records::mulmod(0).1(call % 3, lane, address)
}

fn twin_after(call: usize, lane: usize, address: usize) -> u64 {
    cyclic_after(call, lane, address) ^ TWIN
}

impl Class {
    fn flavour(self) -> BigintFlavour {
        BigintFlavour::from_index(self.ordinal as u8).unwrap()
    }

    /// `live` records, call `c` at cycle `1 + 2c` with `records::mulmod`'s
    /// call `c mod 3` bases and words; an inverse keeps two bases and writes
    /// through port 1, and [`MULMOD_2`] writes `output ⊕ TWIN`.
    fn records(self) -> (Vec<PortRecord>, After) {
        let (calls, _) = records::mulmod(3);
        let records = (0..self.live).map(|call| {
            let mut record = calls[call % 3].clone();
            record.cycle = 1 + 2 * call;
            if self.flavour().is_inverse() {
                record.bases.truncate(2);
                record.words[0].0 = WordSource::Increment(1);
            }
            if self.ordinal == MULMOD_2 {
                record.words[0].1.iter_mut().for_each(|word| *word ^= TWIN);
            }
            record
        });
        let after: After = if self.ordinal == MULMOD_2 {
            twin_after
        } else {
            cyclic_after
        };
        (records.collect(), after)
    }

    /// `live` honest arithmetic rows of the class.
    fn rows(self) -> BigintRows {
        let class = IntegerClass::bigint_arithmetic(self.ordinal).unwrap();
        let mut rows = BigintRows::fixture_classes()[self.ordinal].clone();
        for _ in 0..self.live {
            let encoded = if self.flavour().is_inverse() {
                class.encode_invmod_words(&TWO)
            } else {
                class.encode_mulmod_words(&OPERAND, &TWO)
            };
            rows.push(encoded.unwrap().logical_words()).unwrap();
        }
        rows
    }
}

/// A halting program, padded to `2^8` cycles, under the fixture row of an
/// Xbigint configuration.
struct Key {
    prepared: Prepared<WhirBits>,
    configuration: Configuration,
}

impl Key {
    fn new(configuration: Configuration) -> Self {
        let row = rows::fixture(configuration, 1).unwrap();
        let elf = build_elf64(&[asm::jolt_success()], &[], StrtabOrder::GnuLd);
        let admission = Admission::admit(DescriptorPolicy::experimental(), &row.encode()).unwrap();
        Self {
            prepared: prepare_elf_padded_with_scheme::<WhirBits>(
                &elf,
                configuration,
                ProgramMode::Public,
                &[],
                (),
                Some(8),
                &admission,
            ),
            configuration,
        }
    }

    fn xbigint() -> Self {
        Self::new(Configuration::RV64I.with(Addon::Xbigint))
    }

    /// The statement with `classes` live in port mode, in ordinal order, each
    /// planned at `e_P = m_c + 1`, beside `m` records of the first M opcode,
    /// before its port families are admitted.
    fn placed(&self, classes: &[Class], m: u64) -> CheckedInputs<'_, WhirBits> {
        let (inputs, header) = self.placement_inputs(classes, m);
        inputs.with_bigint_counts(header).unwrap()
    }

    fn placement_inputs(
        &self,
        classes: &[Class],
        m: u64,
    ) -> (CheckedInputs<'_, WhirBits>, BigintHeader) {
        let Prepared {
            preprocessing,
            statement,
            witness,
        } = &self.prepared;
        let words: Vec<_> = classes.iter().map(|class| class.flavour().word()).collect();
        let plan: Vec<_> = (calls(&words).iter().zip(classes))
            .map(|((id, _), class)| (*id, class.live.next_power_of_two().ilog2() as u8 + 1))
            .collect();
        let mut integer_counts = [0; MOpcode::ALL.len()];
        integer_counts[0] = m;
        let header = BigintHeader {
            counts: std::array::from_fn(|ordinal| {
                (classes.iter().find(|class| class.ordinal == ordinal))
                    .map_or(0, |class| class.live as u64)
            }),
            integer_counts,
        };
        let families = self.configuration.families().count();
        let inputs = CheckedInputs::of_header(
            preprocessing,
            statement,
            witness.trace_exponent().unwrap(),
            witness.layout().log_K_ram() as u8,
            &vec![0; families],
            witness.final_pc(),
        )
        .unwrap()
        .with_port_plan(&port_code(&words), &plan)
        .unwrap();
        (inputs, header)
    }

    /// [`Key::placed`] with the port families derived from the placement.
    fn checked(&self, classes: &[Class], m: u64) -> CheckedInputs<'_, WhirBits> {
        (self.placed(classes, m))
            .with_xbigint_port_families(Vec::new(), false)
            .unwrap()
    }

    /// [`Key::checked`] with each class's records bound.
    fn ported(&self, classes: &[Class], m: u64) -> Ported<'_, WhirBits> {
        Self::bind(self.checked(classes, m), classes)
    }

    fn bind<'a>(checked: CheckedInputs<'a, WhirBits>, classes: &[Class]) -> Ported<'a, WhirBits> {
        let points = points((checked.log_T(), checked.log_K_ram()), 0x5be0_cd19);
        let geometries = checked.port_families().families();
        let cases = (geometries.iter().zip(classes).enumerate())
            .map(|(index, (geometry, class))| {
                let (records, after) = class.records();
                let seed = 0x6a09_e667 + index as u128;
                let earlier = Earlier::new(&geometry.family, points.clone(), seed);
                let bound = earlier.bind(&geometry.family, &records, after, false);
                Case {
                    records: records.into(),
                    earlier,
                    bound,
                }
            })
            .collect();
        Ported {
            checked,
            points,
            cases,
            protected: false,
        }
    }

    /// The committed table, trace rows first, with `arithmetic[e]` and
    /// `records[e]` scattered onto class `e`'s tiles.
    fn scatter_rows(
        &self,
        checked: &CheckedInputs<'_, WhirBits>,
        arithmetic: &[BigintRows],
        records: &[Vec<PortRecord>],
    ) -> Vec<BitsRow> {
        let families = checked.families();
        let mut rows = self.prepared.witness.bits().to_vec();
        let committed = families.placement().committed_sheets() as usize;
        rows.resize(committed << checked.log_T(), [0; 4]);
        let placement = families.bigint_placement().unwrap();
        write(&mut rows, placement, arithmetic, records).unwrap();
        rows
    }

    /// [`Key::scatter_rows`] with `classes`' honest rows and `ported`'s records.
    fn scatter(&self, ported: &Ported<'_, WhirBits>, classes: &[Class]) -> Vec<BitsRow> {
        let mut arithmetic = BigintRows::fixture_classes();
        let mut by_class = vec![Vec::new(); arithmetic.len()];
        for (class, case) in classes.iter().zip(&ported.cases) {
            arithmetic[class.ordinal] = class.rows();
            by_class[class.ordinal] = case.records.to_vec();
        }
        self.scatter_rows(&ported.checked, &arithmetic, &by_class)
    }
}

fn bit(rows: &[BitsRow], (column, row): (usize, u64)) -> bool {
    rows[row as usize][column / 64] >> (column % 64) & 1 == 1
}

fn flip(rows: &mut [BitsRow], (column, row): (usize, u64)) {
    rows[row as usize][column / 64] ^= 1 << (column % 64);
}

/// 64 cells of `rect` from local index `first`, cell `b` at bit `b`.
fn word_at(rows: &[BitsRow], rect: Rect, first: u64) -> u64 {
    (0..64).fold(0, |word, b| {
        word | u64::from(bit(rows, rect.cell(first + b))) << b
    })
}

/// Each segment has one rectangle per set bit of the declared capacity.
fn rank_span(capacity: u64, g: u64) -> (usize, u64, u32) {
    let (span, (first, log)) = ranges(capacity)
        .enumerate()
        .find(|&(_, (first, log))| g < first + (1 << log))
        .unwrap();
    (span, g - first, log)
}

/// Record `g`'s advice, packed 64 bits per word.
fn advice_words(rows: &[BitsRow], class: &BigintClassPlacement, g: u64) -> Vec<u64> {
    let arithmetic = BigintClass::new(BigintFlavour::from_index(class.ordinal() as u8).unwrap());
    let (end, hint) = (arithmetic.logical_bits(), arithmetic.hint_bits());
    let (span, local, log) = rank_span(class.capacity(), g);
    let spans = class.capacity().count_ones() as usize;
    let mut words = vec![0; hint.div_ceil(64) as usize];
    for &(first, rect) in class.rects().iter().skip(span).step_by(spans) {
        let width = 1u64 << (rect.log_columns + rect.log_rows - log);
        for b in (0..width).filter(|&b| first as u64 + b < end as u64) {
            let logical = first as u64 + b - (end - hint) as u64;
            let set = bit(rows, rect.cell(local * width + b));
            words[logical as usize / 64] |= u64::from(set) << (logical % 64);
        }
    }
    words
}

/// Record `g`'s committed `Δ_C` lanes in its rank span.
fn delta_words(rows: &[BitsRow], geometry: &PortGeometry, g: u64) -> Vec<u64> {
    let (_, segment) = geometry.family.segments.words[0];
    let capacity = geometry.capacity().unwrap();
    let (span, local, _) = rank_span(capacity, g);
    let delta = geometry.rects[segment.segment * capacity.count_ones() as usize + span];
    (0..1u64 << segment.lane_bits)
        .map(|lane| word_at(rows, delta, 64 * (lane + (local << segment.lane_bits))))
        .collect()
}

/// Whether record `g`'s cells of every segment hold `record`.
fn holds(geometry: &PortGeometry, rows: &[BitsRow], g: usize, record: &PortRecord) -> bool {
    let capacity = geometry.capacity().unwrap();
    let (span, local, _) = rank_span(capacity, g as u64);
    let spans = capacity.count_ones() as usize;
    let widths = segment_widths(&geometry.family);
    assert_eq!(geometry.rects.len(), widths.len() * spans);
    widths.into_iter().enumerate().all(|(segment, width)| {
        let rect = geometry.rects[segment * spans + span];
        (0..1usize << width).all(|index| {
            let at = rect.cell(index as u64 | local << width);
            bit(rows, at) == cell(&geometry.family, record, segment, index)
        })
    })
}

/// Every record slot of every class holds its record or the zero padding.
fn assert_scattered(ported: &Ported<'_, WhirBits>, rows: &[BitsRow]) {
    let geometries = ported.checked.port_families().families();
    for (geometry, case) in geometries.iter().zip(&ported.cases) {
        let empty = PortRecord {
            flavour: None,
            cycle: 0,
            bases: vec![0; geometry.family.bases.len()],
            words: Vec::new(),
        };
        for g in 0..geometry.capacity().unwrap() as usize {
            let record = case.records.get(g).unwrap_or(&empty);
            assert!(
                holds(geometry, rows, g, record),
                "family {} record {g}",
                geometry.id
            );
        }
    }
}

/// The port batch's proof and tensor claims, after the proof verifies.
fn proved_claims(ported: &Ported<'_, WhirBits>) -> (RecordedPortBatch, Vec<TensorClaim>) {
    let (proof, claims) = ported.prove(&mut recorded_fixture(b"rf-xbigint")).unwrap();
    let verified = ported.verify(&proof, &mut recorded_fixture(b"rf-xbigint"));
    assert_eq!(verified.unwrap(), claims);
    (proof, [claims.keccak, claims.bigint].concat())
}

/// Closes the prover's `claims` over the honest `rows` through the shared
/// closure driver, the verifier drawing from `verified` and opening
/// `committed`.
fn close(
    checked: &CheckedInputs<'_, WhirBits>,
    (claims, rows): (&[TensorClaim], &[BitsRow]),
    verified: &[TensorClaim],
    committed: Vec<BitsRow>,
) -> Result<bool, Rejection> {
    let log_committed = checked.families().placement().log_committed_sheets();
    let shape = (checked.log_T(), log_committed, checked.layout());
    close_claims(shape, (claims, rows), verified, committed)
}

/// Proves `classes`, scatters them, checks every tensor claim against its
/// committed segment by enumeration and closes the claims. Returns whether
/// the family member grew.
fn close_honest(key: &Key, classes: &[Class]) -> bool {
    let ported = key.ported(classes, 0);
    let (_, claims) = proved_claims(&ported);
    let rows = key.scatter(&ported, classes);
    assert_scattered(&ported, &rows);
    for claim in &claims {
        assert_eq!(
            evaluate(claim, &rows),
            claim.value,
            "a claim off its segment"
        );
    }
    close(&ported.checked, (&claims, &rows), &claims, rows.clone()).unwrap()
}

/// The aliased vectors of `bigint_vectors.rs`'s `aliased_ports_use_pre_call_operands`
/// in call order: `MULMOD` with `C = A`, `MULMOD` with `B = A` and a fresh `C`,
/// and `INVMOD` with `C = A`. The bases are RAM words of buffers 0, 1 and 2,
/// four words apart.
const ALIASED_CYCLES: [usize; 3] = [0, 1, 2];
const ALIASED_BASES: [&[usize]; 3] = [&[0x10, 0x14, 0x10], &[0x10, 0x10, 0x18], &[0x10, 0x10]];
const ALIASED_WRITERS: [usize; 3] = [2, 2, 1];
/// The pre-call `C` of each vector: `A`, `OLD_C` and `A`.
const ALIASED_PRE: [[u64; 4]; 3] = [OPERAND, OLD_C, TWO];
/// Each vector's committed advice, slack then quotient.
const ALIASED_ADVICE: [&[u64]; 3] = [
    &[
        0xfdfb_f9f6_f5f3_ee1e,
        0xeddf_dddb_d9d7_d5d3,
        0xffff_ffff_ffff_ffdd,
        0xffff_ffff_ffff_ffdb,
        0,
        0,
        0,
        0,
        0,
    ],
    &[
        0xb530_0bd5_2849_3694,
        0x7b00_10f0_8220_b73f,
        0x53dd_73cd_b251_271f,
        0xa743_2cd3_59bf_0226,
        0x4642_668a_aed2_f83a,
        0x265,
        0x144,
        0,
        0,
    ],
    &[
        0xffff_ffff_7fff_fe16,
        u64::MAX,
        u64::MAX,
        0x7fff_ffff_ffff_ffff,
        1,
        0,
        0,
        0,
    ],
];
/// Each vector's `Δ_C`: pre-call `C` xor post-call `C`.
const ALIASED_DELTA: [[u64; 4]; 3] = [
    [0x0306_050c_0f0a_0918, 0x1b30_3336_353c_3f3a, 0x33, 0x36],
    [
        0x4acf_f429_d7b6_c589,
        0x84ff_ef0f_7ddf_48d4,
        0xac22_8c32_4dae_d8f5,
        0x58bc_d32c_a640_fdcf,
    ],
    [
        0xffff_ffff_7fff_fe1a,
        u64::MAX,
        u64::MAX,
        0x7fff_ffff_ffff_ffff,
    ],
];

// keep: (c) committed advice, cycles, bases and Δ_C equal bigint_vectors.rs's aliased vectors
#[test]
fn committed_port_slices_match_the_arithmetic_fixture() {
    let key = Key::xbigint();
    let classes = [
        Class {
            ordinal: MULMOD,
            live: 2,
        },
        Class {
            ordinal: INVMOD,
            live: 1,
        },
    ];
    let checked = key.checked(&classes, 0);
    let [mul, inv] = [MULMOD, INVMOD].map(|e| IntegerClass::bigint_arithmetic(e).unwrap());
    let encoded = [
        mul.encode_mulmod_words(&OPERAND, &TWO),
        mul.encode_mulmod_words(&OPERAND, &OPERAND),
        inv.encode_invmod_words(&TWO),
    ]
    .map(|encoded| encoded.unwrap());
    let slots = [(MULMOD, 0), (MULMOD, 1), (INVMOD, 0)];
    let mut arithmetic = BigintRows::fixture_classes();
    let mut records = vec![Vec::new(); arithmetic.len()];
    for (call, &(ordinal, _)) in slots.iter().enumerate() {
        let views = BigintClass::new(classes[ordinal].flavour());
        let c = (views.views().iter())
            .find(|view| view.kind == WideViewKind::C)
            .unwrap()
            .offset as usize
            / 64;
        let words = encoded[call].logical_words();
        let delta = (ALIASED_PRE[call].iter().zip(&words[c..c + 4]))
            .map(|(pre, post)| pre ^ post)
            .collect();
        arithmetic[ordinal].push(words).unwrap();
        records[ordinal].push(PortRecord {
            flavour: Some(0),
            cycle: ALIASED_CYCLES[call],
            bases: ALIASED_BASES[call].to_vec(),
            words: vec![(WordSource::Increment(ALIASED_WRITERS[call]), delta)],
        });
    }
    let rows = key.scatter_rows(&checked, &arithmetic, &records);

    let placed = checked.families().bigint_placement().unwrap().classes();
    let geometries = checked.port_families().families();
    for (call, &(ordinal, g)) in slots.iter().enumerate() {
        let geometry = &geometries[ordinal];
        assert_eq!(
            advice_words(&rows, &placed[ordinal], g),
            ALIASED_ADVICE[call],
            "advice of aliased call {call}"
        );
        assert_eq!(
            delta_words(&rows, geometry, g),
            ALIASED_DELTA[call],
            "Δ_C of aliased call {call}"
        );
        let mut record = PortRecord {
            flavour: Some(0),
            cycle: ALIASED_CYCLES[call],
            bases: ALIASED_BASES[call].to_vec(),
            words: vec![(
                WordSource::Increment(ALIASED_WRITERS[call]),
                ALIASED_DELTA[call].to_vec().into(),
            )],
        };
        assert!(holds(geometry, &rows, g as usize, &record), "call {call}");
        record.cycle += 1;
        assert!(!holds(geometry, &rows, g as usize, &record), "call {call}");
    }
}

// keep: (a) the smallest port-mode key, one record at e_P = 1, is admitted and its port batch closes
#[test]
fn single_class_minimum_width_key_is_admitted_and_proves() {
    let key = Key::xbigint();
    let classes = [Class {
        ordinal: MULMOD,
        live: 1,
    }];
    let checked = key.checked(&classes, 0);
    assert_eq!(checked.port_families().families()[0].family.records, 0);
    assert!(!close_honest(&key, &classes));
}

// keep: (b) an explicit flag declaration before placement must still bind the MULMOD class
#[test]
fn early_record_entries_preserve_mulmod_header_and_statement() {
    use binary_jolt_verifier::proof::write_header;

    let key = Key::xbigint();
    let classes = [Class {
        ordinal: MULMOD,
        live: 1,
    }];
    let produce = |early| {
        let (mut inputs, header) = key.placement_inputs(&classes, 0);
        if early {
            inputs = inputs
                .with_record_entries(RecordEntries::default())
                .unwrap();
        }
        let checked = inputs.with_bigint_counts(header).unwrap();
        let mut wire = Vec::new();
        write_header(&checked, None, &header, |_, _, bytes| {
            wire.extend_from_slice(bytes);
        })
        .unwrap();
        let words = checked
            .records()
            .unwrap()
            .statement_words()
            .collect::<Vec<_>>();
        assert_eq!(words, [1, 275, 1]);
        (wire, checked.families().words(), words)
    };
    assert_eq!(produce(true), produce(false));
}

/// The public INVMOD dummy's advice words, from the first hint bit.
const INVMOD_DUMMY_ADVICE: [u64; 8] = [
    0xffff_fffe_ffff_fc2d,
    u64::MAX,
    u64::MAX,
    u64::MAX,
    0,
    0,
    0,
    0,
];

/// The original-table position of each advice bit `(word, bit)` of record
/// `g`, through the arithmetic layout's rectangles of `class`.
fn advice_positions(
    layout: &IntegerLayout,
    class: &BigintClassPlacement,
    g: u64,
) -> Vec<((usize, u32), u64)> {
    let arithmetic = BigintClass::new(BigintFlavour::from_index(class.ordinal() as u8).unwrap());
    let (end, hint) = (arithmetic.logical_bits(), arithmetic.hint_bits());
    let block = layout
        .blocks()
        .iter()
        .position(|block| {
            block
                .bigint()
                .is_some_and(|candidate| candidate.ordinal() == class.ordinal())
        })
        .unwrap();
    (end - hint..end)
        .map(|b| {
            let rectangle = (layout.rectangles().iter())
                .find(|r| {
                    r.block == block && (r.first_bit..r.first_bit + (1 << r.log_width)).contains(&b)
                })
                .unwrap();
            let position =
                rectangle.offset + (g << rectangle.log_width) + u64::from(b - rectangle.first_bit);
            let local = b - (end - hint);
            ((local as usize / 64, local % 64), position)
        })
        .collect()
}

/// A distinct nonzero weight per original-table position.
fn weight(position: u64) -> F128 {
    F128::from_raw(u128::from(position) + 2)
}

/// `Σ weight(p)` over the advice bits of record `g` set in `words`.
fn weighted_advice(
    words: &[u64],
    layout: &IntegerLayout,
    class: &BigintClassPlacement,
    g: u64,
) -> F128 {
    (advice_positions(layout, class, g).into_iter())
        .filter(|&((word, bit), _)| words[word] >> bit & 1 == 1)
        .fold(F128::zero(), |sum, (_, position)| sum + weight(position))
}

/// The constant of a table-0 claim weighting only record `g`'s advice
/// positions, one term per column of `2^r` positions, compiled on the
/// admitted layout: the verifier's dummy-suffix contribution of a padded `g`.
fn dummy_advice_constant(
    checked: &CheckedInputs<'_, WhirBits>,
    class: &BigintClassPlacement,
    g: u64,
) -> F128 {
    let layout = checked.bigint_layout().unwrap();
    let levels = &checked.bigint_plan().unwrap().schedule.levels;
    let row_log = layout.log_bits().min(12);
    let mut columns = BTreeMap::<u64, Vec<F128>>::new();
    for (_, position) in advice_positions(layout, class, g) {
        let rows = (columns.entry(position >> row_log))
            .or_insert_with(|| vec![F128::zero(); 1 << row_log]);
        rows[(position & ((1 << row_log) - 1)) as usize] = weight(position);
    }
    let terms = (columns.into_iter())
        .map(|(column, rows)| TensorTerm {
            table: 0,
            rows,
            columns: (0..layout.log_bits() - row_log)
                .map(|bit| F128::from_raw(u128::from(column >> bit & 1)))
                .collect(),
        })
        .collect();
    let claim = BitClaim {
        kind: ClaimKind::LeftLeaf,
        level: 0,
        terms,
        value: F128::zero(),
    };
    let compiled = compile(layout, levels, &[claim]).unwrap();
    compiled.claims()[0].constant()
}

// keep: (c) inverse padding commits zero cells while its logical advice is the public dummy
#[test]
fn inverse_only_tiles_keep_the_nonzero_dummy_and_zero_port_padding() {
    let key = Key::xbigint();
    let class = Class {
        ordinal: INVMOD,
        live: 3,
    };
    let entry = RecordEntry::new(RecordType::Bigint(class.flavour()), 4, Some(3)).unwrap();
    let checked = key
        .checked(&[Class { live: 4, ..class }], 0)
        .with_record_entries(RecordEntries::new([entry]).unwrap())
        .unwrap();
    let ported = Key::bind(checked, &[class]);
    let rows = key.scatter(&ported, &[class]);
    let placed = &ported
        .checked
        .families()
        .bigint_placement()
        .unwrap()
        .classes()[0];
    let geometry = &ported.checked.port_families().families()[0];
    assert_eq!(advice_words(&rows, placed, 0), ALIASED_ADVICE[2]);
    let padding = (
        advice_words(&rows, placed, 3),
        delta_words(&rows, geometry, 3),
    );
    assert_eq!(
        padding,
        (vec![0; 8], vec![0; 4]),
        "inverse padding advice or Δ_C"
    );
    assert_scattered(&ported, &rows);
    assert_eq!(
        dummy_advice_constant(&ported.checked, placed, 3),
        weighted_advice(
            &INVMOD_DUMMY_ADVICE,
            ported.checked.bigint_layout().unwrap(),
            placed,
            3
        ),
        "the leaf compiler's dummy-suffix constant for the padded INVMOD record"
    );
    let (_, claims) = proved_claims(&ported);
    for claim in &claims {
        assert_eq!(
            evaluate(claim, &rows),
            claim.value,
            "a claim off its segment"
        );
    }
}

// keep: (c) classes with different record counts each scatter onto their own tiles
#[test]
fn unequal_class_counts_scatter_in_class_order() {
    let key = Key::xbigint();
    let classes = [
        Class {
            ordinal: MULMOD,
            live: 3,
        },
        Class {
            ordinal: INVMOD,
            live: 1,
        },
    ];
    let ported = key.ported(&classes, 0);
    let rows = key.scatter(&ported, &classes);
    assert_scattered(&ported, &rows);
    let (_, claims) = proved_claims(&ported);
    for claim in &claims {
        assert_eq!(
            evaluate(claim, &rows),
            claim.value,
            "a claim off its segment"
        );
    }
}

/// The three M records of the mixed key: cycles and advice words.
const M_CYCLES: [u32; 3] = [3, 5, 9];
const M_ADVICE: [u64; 3] = [
    0x0123_4567_89ab_cdef,
    0xfedc_ba98_7654_3210,
    0x0f0f_0f0f_f0f0_f0f0,
];

/// Every segment's `log₂` area of a placed class: advice, call pointer
/// blocks, each base's blocks, then `Δ_C`.
fn segment_areas(class: &BigintClassPlacement) -> Vec<u32> {
    let area = |rect: Rect| rect.log_columns + rect.log_rows;
    let tiles = class.ports().unwrap();
    let pointers = once(class.pointer().unwrap()).chain(tiles.bases());
    (class.rects().iter().map(|&(_, rect)| area(rect)))
        .chain(pointers.flat_map(|pointer| pointer.blocks().iter().map(|block| area(block.rect()))))
        .chain(once(area(tiles.delta())))
        .collect()
}

// keep: (c) M and Xbigint tiles share one placement, each segment at its area, M read back through M's placement
#[test]
fn mixed_m_and_xbigint_tiles_share_the_unified_placement() {
    let key = Key::new(Configuration::RV64I.with(Addon::Xbigint).with(Addon::M));
    let classes = [
        Class {
            ordinal: MULMOD,
            live: 2,
        },
        Class {
            ordinal: INVMOD,
            live: 1,
        },
    ];
    let m = M_CYCLES.len() as u64;
    let placed = key.placed(&classes, m);
    let placed = placed.families().bigint_placement().unwrap().classes();
    let base = |blocks: &[u32], ports: usize| blocks.repeat(ports);
    // The two four-bit cycle digits share 30 indicators, split as 16 + 8 + 4 + 2.
    let mulmod = [
        &[10, 1][..],
        &[5, 4, 3, 2],
        &base(&[5, 4, 3, 2, 1], 3),
        &[9],
    ]
    .concat();
    let invmod = [&[9][..], &[4, 3, 2, 1], &base(&[4, 3, 2, 1, 0], 2), &[8]].concat();
    assert_eq!(segment_areas(&placed[0]), mulmod, "segment areas of MULMOD");
    assert_eq!(segment_areas(&placed[1]), invmod, "segment areas of INVMOD");
    let ported = key.ported(&classes, m);
    let families = ported.checked.families();
    let rects = families.placement().rects();
    for (index, &rect) in rects.iter().enumerate() {
        assert!(
            (rects[index + 1..].iter()).all(|&other| !overlap(rect, other)),
            "rectangle {index} overlaps a later one"
        );
    }

    let mut rows = key.scatter(&ported, &classes);
    let m = families.integer_placement().unwrap();
    let pointer = m.pointer().unwrap().clone();
    let pointer_digits = (M_CYCLES.iter())
        .flat_map(|&cycle| {
            pointer
                .digit_iter(u64::from(cycle))
                .unwrap()
                .collect::<Vec<_>>()
        })
        .map(|digit| digit as u16)
        .collect();
    let block = GroupedBlock {
        opcode: MOpcode::MUL,
        cycles: &M_CYCLES,
        advice: &M_ADVICE,
        pointer,
        pointer_digits,
    };
    placement::write(&mut rows, m, &[block]).unwrap();
    let (advice, _) = m.record_rects().unwrap();
    for (record, &word) in M_ADVICE.iter().enumerate() {
        let (span, index) = advice.locate(record as u64, 0).unwrap();
        assert_eq!(word_at(&rows, span.rect, index), word, "M record {record}");
    }
    assert_scattered(&ported, &rows);
    let (_, claims) = proved_claims(&ported);
    for claim in &claims {
        assert_eq!(
            evaluate(claim, &rows),
            claim.value,
            "a claim off its segment"
        );
    }
}

/// Whether two rectangles share a cell.
fn overlap(a: Rect, b: Rect) -> bool {
    let span = |start: u64, log: u32| start..start + (1 << log);
    let (ac, bc) = (
        span(a.column as u64, a.log_columns),
        span(b.column as u64, b.log_columns),
    );
    let (ar, br) = (span(a.row, a.log_rows), span(b.row, b.log_rows));
    ac.start < bc.end && bc.start < ac.end && ar.start < br.end && br.start < ar.end
}

// keep: (a) port claims close in-trace on one sheet and through open.columns on a growth sheet
#[test]
fn port_tensor_claims_close_on_the_placed_rectangles() {
    let key = Key::xbigint();
    let one_sheet = [
        Class {
            ordinal: MULMOD,
            live: 3,
        },
        Class {
            ordinal: INVMOD,
            live: 2,
        },
    ];
    let growth = [Class {
        ordinal: MULMOD,
        live: 64,
    }];
    let sheets = |classes: &[Class]| {
        let checked = key.checked(classes, 0);
        checked.families().placement().log_committed_sheets()
    };
    assert_eq!((sheets(&one_sheet), sheets(&growth)), (0, 1));
    assert!(!close_honest(&key, &one_sheet));
    assert!(close_honest(&key, &growth));
}

/// Two `MULMOD` classes of three records whose `Δ_C` tiles share one shape
/// and hold different words.
fn twins() -> [Class; 2] {
    [MULMOD, MULMOD_2].map(|ordinal| Class { ordinal, live: 3 })
}

// keep: (e) verifier geometry with the twins' Δ_C rectangles swapped fails to close on honest rows
#[test]
fn a_port_tile_on_the_wrong_rectangle_fails_to_close() {
    let key = Key::xbigint();
    let classes = twins();
    let ported = key.ported(&classes, 0);
    let (proof, claims) = proved_claims(&ported);
    let honest = key.scatter(&ported, &classes);
    assert!(!close(&ported.checked, (&claims, &honest), &claims, honest.clone()).unwrap());
    let mut geometries = ported.checked.port_families().families().to_vec();
    assert_ne!(
        delta_words(&honest, &geometries[0], 0),
        delta_words(&honest, &geometries[1], 0)
    );
    let spans = geometries[0].capacity().unwrap().count_ones() as usize;
    for offset in 1..=spans {
        let [first, second] = [0, 1].map(|family| geometries[family].rects.len() - offset);
        let (a, b) = (geometries[0].rects[first], geometries[1].rects[second]);
        assert_eq!((a.log_columns, a.log_rows), (b.log_columns, b.log_rows));
        (geometries[0].rects[first], geometries[1].rects[second]) = (b, a);
    }
    let checked = (key.placed(&classes, 0))
        .with_port_families(geometries, false)
        .unwrap();
    let Ported {
        points,
        cases,
        protected,
        ..
    } = ported;
    let swapped = Ported {
        checked,
        points,
        cases,
        protected,
    };
    let verified = swapped.verify(&proof, &mut recorded_fixture(b"rf-xbigint"));
    let verified = verified.unwrap();
    let verified = [verified.keccak, verified.bigint].concat();
    let result = close(
        &swapped.checked,
        (&claims, &honest),
        &verified,
        honest.clone(),
    );
    assert!(
        matches!(
            &result,
            Err(Rejection::Cycles(BinaryJoltVerifierError::Verifier(
                VerifierError::StageClaimSumcheckFailed { stage, .. }
            ))) if stage == "reduce.cycles"
        ),
        "expected StageClaimSumcheckFailed at reduce.cycles for twin Δ_C rectangles swapped, got {result:?}"
    );
}

// keep: (e) flipping one committed Δ_C bit or moving one base indicator rejects
#[test]
fn a_changed_committed_delta_or_base_rejects() {
    let key = Key::xbigint();
    let classes = [Class {
        ordinal: MULMOD,
        live: 2,
    }];
    let ported = key.ported(&classes, 0);
    let (_, claims) = proved_claims(&ported);
    let honest = key.scatter(&ported, &classes);
    assert!(!close(&ported.checked, (&claims, &honest), &claims, honest.clone()).unwrap());
    let geometry = &ported.checked.port_families().families()[0];
    let mut changed = honest.clone();
    flip(&mut changed, geometry.rects.last().unwrap().cell(0));
    let result = close(&ported.checked, (&claims, &honest), &claims, changed);
    assert!(
        matches!(
            result,
            Err(Rejection::Opening(WhirError::ClosingIdentityMismatch))
        ),
        "expected ClosingIdentityMismatch for a flipped committed Δ_C bit, got {result:?}"
    );

    let mut moved = ported.cases[0].records.to_vec();
    moved[0].bases[1] += 1;
    let mut arithmetic = BigintRows::fixture_classes();
    let mut records = vec![Vec::new(); arithmetic.len()];
    arithmetic[MULMOD] = classes[0].rows();
    records[MULMOD] = moved;
    let rows = key.scatter_rows(&ported.checked, &arithmetic, &records);
    let result = close(&ported.checked, (&claims, &honest), &claims, rows);
    assert!(
        matches!(
            result,
            Err(Rejection::Opening(WhirError::ClosingIdentityMismatch))
        ),
        "expected ClosingIdentityMismatch for a moved committed base indicator, got {result:?}"
    );
}
