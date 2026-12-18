//! The port-mode prefix parts on the Xbigint port fixtures.
//! The production RAM-gather members bind at the fixture's `r_bit`; their
//! exit shares `c_mem` and `c_{Δ,c}` must equal literal sums over the live
//! records and port lanes. Each emitted `c_{Δ,c}` lands as its class's
//! `PortWrite` residual, and the driver's `c_mem` word weights as the
//! `memory.read` access each class's `RA_P` opens.

use super::{cyclic_after, Class, Key, ALIASED_BASES, INVMOD, MULMOD};
use crate::asm;
use crate::key::{calls, port_code};
use crate::stage::Ported;
use binary_jolt_arith::integer::bigint::{BigintClass, WideViewKind};
use binary_jolt_arith::integer::MOpcode;
use binary_jolt_arith::lanes::LaneLayout;
use binary_jolt_arith::{Addon, Configuration, PortBytecode, SHEET_COLUMNS};
use binary_jolt_kernels::memory::ports::{RamPortAccess, RamPortEvents, RamPortId, RamPortWord};
use binary_jolt_prover::bitz::bridge::{memory_words, port_prefix_exit_fields, PortedProvider};
use binary_jolt_prover::stages::link::ports::PortRecord;
use binary_jolt_verifier::bitz::bigint::BigintHeader;
use binary_jolt_verifier::bitz::bridge::claims::SourceId;
use binary_jolt_verifier::bitz::bridge::ports::{OffsetGather, PortProvider};
use binary_jolt_verifier::bitz::bridge::weights::{Omega, OmegaTensor, WORD_BITS};
use binary_jolt_verifier::claims::bytecode_read::{
    BytecodeConsumer, BytecodeReadAddressInputClaims, FamilyOccupancy,
};
use binary_jolt_verifier::points::{equality_table, lift};
use binary_jolt_verifier::proof::LinkPresence;
use binary_jolt_verifier::public::bytecode::packed_bytecode_columns;
use binary_jolt_verifier::public::routes::SHORT_VARIABLES;
use binary_jolt_verifier::stages::memory::bytecode::verify as verify6a;
use binary_jolt_verifier::stages::memory::bytecode::{
    BytecodeReadPoints, MemoryBytecodeBatchInputClaims, MemoryBytecodeBatchSumchecks,
};
use binary_jolt_verifier::stages::memory::read::ports::RamMemoryWord;
use binary_jolt_verifier::stages::memory::read::ports::RamReadPorts;
use binary_jolt_verifier::stages::reduce::ports::{OldWord, Selector, WordSource};
use binary_jolt_verifier::statement::CheckedInputs;
use binary_jolt_verifier::transcript::recorded_fixture;
use binary_jolt_verifier::whir::WhirBits;
use jolt_field::{One, Zero, F128};
use jolt_verifier::stages::relations::ConcreteSumcheck;
use std::collections::BTreeMap;

const TRACE_CYCLES: usize = 1 << 12;

/// The RAM word at `address` before any call.
fn old(address: usize) -> u64 {
    (address as u64 ^ 0x5bd1_e995).wrapping_mul(0x9e37_79b9_7f4a_7c15)
}

/// A virtual port word of a record and the prover's RAM view of it.
#[derive(Clone, Copy)]
struct Word {
    class: usize,
    id: RamPortId,
    address: usize,
    /// The family-local cycle, which `r_4` weighs.
    local: usize,
    /// The trace cycle, distinct per class, which the events carry.
    cycle: usize,
    old: u64,
    increment: Option<u64>,
    route: OldWord,
    /// `ω_{c,π}(i, ℓ) = eq(pushed[π], (ℓ, i))`.
    omega: F128,
}

fn increments(record: &PortRecord, port: usize) -> Option<&[u64]> {
    (record.words.iter())
        .find(|(source, _)| *source == WordSource::Increment(port))
        .map(|(_, words)| &**words)
}

/// The prefix's port-mode inputs on a fixture: the RAM-pre and RAM-post
/// gathers' port weights, each class's live call cycles, and the words.
pub(super) struct Staged {
    gathers: [OffsetGather; 2],
    classes: Vec<(PortedProvider, Vec<usize>)>,
    words: Vec<Word>,
}

impl Staged {
    /// Registers `ω_{c,π}` on the route-input ports in the RAM-pre gather and
    /// on the route-output ports in the RAM-post gather, as `coefficient ·
    /// records(i) · eq(r_bit, b)` with the lane factor as the coefficient.
    fn new(ported: &Ported<'_, WhirBits>) -> Self {
        let r_bit: [F128; 6] = ported.points.r_bit.clone().try_into().unwrap();
        let gathers = [SourceId::RamPre, SourceId::RamPost].map(OffsetGather::new);
        let mut staged = Self {
            gathers,
            classes: Vec::new(),
            words: Vec::new(),
        };
        let geometries = ported.checked.port_families().families();
        for (class, (geometry, case)) in geometries.iter().zip(&ported.cases).enumerate() {
            let family = &geometry.family;
            let ordinal = geometry.id % 256;
            let pushed = case.earlier.pushed_tables();
            let mut words = None;
            for (flavour, port, lowering) in family.lowering.active() {
                let route = lowering.old_word().unwrap();
                assert_eq!(*words.get_or_insert(lowering.words), lowering.words);
                let (low, high) = case.earlier.pushed[port].split_at(family.lane_bits());
                let lanes = equality_table(low).unwrap();
                let gather = &mut staged.gathers[usize::from(route == OldWord::RouteOutput)];
                for (lane, &coefficient) in lanes.iter().enumerate().take(lowering.words) {
                    let window = OmegaTensor::word_window(0, high.to_vec(), &r_bit).unwrap();
                    gather
                        .add_port_weight(
                            PortProvider::Bigint(ordinal),
                            port * lowering.words + lane,
                            coefficient,
                            &Omega::tensors(vec![window]).unwrap(),
                        )
                        .unwrap();
                }
                for (call, record) in case.records.iter().enumerate() {
                    let selected = match &family.selector {
                        Selector::Flags => record.flavour == Some(flavour),
                        Selector::Tiles(tiles) => tiles.selects(tiles.class(), call),
                    };
                    assert!(selected);
                    let written = lowering.increment.and_then(|_| increments(record, port));
                    for lane in 0..lowering.words {
                        let address = record.bases[port] + lane;
                        staged.words.push(Word {
                            class,
                            id: RamPortId {
                                family: geometry.id,
                                record: call,
                                port,
                                lane,
                            },
                            address,
                            local: record.cycle,
                            cycle: 8 * record.cycle + class,
                            old: old(address),
                            increment: written.map(|words| words[lane]),
                            route,
                            omega: pushed[port][lane + (call << family.lane_bits())],
                        });
                    }
                }
            }
            let class = PortedProvider {
                provider: PortProvider::Bigint(ordinal),
                words: words.unwrap(),
                log_records: family.records,
                live: case.records.len(),
            };
            let cycles = case
                .records
                .iter()
                .map(|record| 8 * record.cycle + staged.classes.len());
            staged.classes.push((class, cycles.collect()));
        }
        staged
    }

    /// The RAM port events of the words, as the tracer records them.
    fn events(&self) -> RamPortEvents {
        let mut events: Vec<_> = (self.words.iter())
            .map(|word| {
                let old = Some(word.old);
                let access = match word.increment {
                    Some(delta) => RamPortAccess::Write { old, delta },
                    None => RamPortAccess::Read { old },
                };
                let event = RamPortWord {
                    id: word.id,
                    address: word.address,
                    access,
                };
                (word.cycle, event)
            })
            .collect();
        events.sort_by_key(|&(cycle, _)| cycle);
        RamPortEvents::new(TRACE_CYCLES, TRACE_CYCLES, events).unwrap()
    }

    /// The exit fields the production members send after `c_native`: each
    /// gather's member binds the fixture's `r_bit` and leaves at its exit.
    fn emitted(&self, r_bit: &[F128]) -> Parts {
        let fields = port_prefix_exit_fields(
            self.gathers.iter().map(|gather| (F128::one(), gather)),
            &self.classes,
            &self.events(),
            TRACE_CYCLES,
            r_bit.try_into().unwrap(),
        )
        .unwrap();
        Parts {
            memory: fields[0],
            deltas: fields[1..].to_vec(),
        }
    }

    /// `c_mem = Σ ω lift(old)` over every live record's virtual lanes, and per
    /// class `c_{Δ,c} = Σ ω lift(Δ)` over its route-output lanes.
    pub(super) fn literal(&self, r_bit: &[F128]) -> Parts {
        let mut parts = Parts {
            memory: F128::zero(),
            deltas: vec![F128::zero(); self.classes.len()],
        };
        for word in &self.words {
            parts.memory += word.omega * lift(word.old, r_bit).unwrap();
            if let (OldWord::RouteOutput, Some(delta)) = (word.route, word.increment) {
                parts.deltas[word.class] += word.omega * lift(delta, r_bit).unwrap();
            }
        }
        parts
    }

    /// The driver's `c_mem` words, with both gathers at `α = 1`.
    fn memory_words(&self, r_bit: &[F128]) -> Vec<RamMemoryWord<F128>> {
        let classes: Vec<_> = self.classes.iter().map(|&(class, _)| class).collect();
        let gathers = self.gathers.iter().map(|gather| (F128::one(), gather));
        memory_words(gathers, &classes, r_bit).unwrap()
    }
}

// keep: (a) the prefix fixture accessor handles arbitrary trace and call geometry
#[test]
fn port_prefix_exit_fixture_geometry_never_panics() {
    let point = [F128::zero(); WORD_BITS];
    let mut seed = usize::MAX;
    for bit in 0..usize::BITS {
        let trace = 1_usize << bit;
        for (trace, cycle, ordinal, live) in [
            (trace ^ seed, 0, 0, 1),
            (trace, trace, 0, 1),
            (trace, trace - 1, seed, 1),
            (trace, 0, 0, seed),
            (trace, 0, 0, 1),
        ] {
            let class = PortedProvider {
                provider: PortProvider::Bigint(ordinal),
                words: 1,
                log_records: 0,
                live,
            };
            let actual = port_prefix_exit_fields(
                [],
                &[(class, vec![cycle])],
                &RamPortEvents::EMPTY,
                trace,
                &point,
            );
            assert_eq!(
                actual.is_ok(),
                trace.is_power_of_two()
                    && cycle < trace
                    && u8::try_from(ordinal).is_ok()
                    && live == 1
            );
        }
        seed = seed.rotate_right(7) ^ trace;
    }
}

/// The exit fields after `c_native`.
#[derive(Debug, PartialEq, Eq)]
pub(super) struct Parts {
    memory: F128,
    pub(super) deltas: Vec<F128>,
}

/// `Σ γ_v w ram(a) r_4(t)`: the `memory.read` access of `words` at their
/// addresses and local cycles, which each class's `RA_P` opens.
fn access(
    ported: &Ported<'_, WhirBits>,
    staged: &Staged,
    words: &[RamMemoryWord<F128>],
) -> Vec<F128> {
    let [ram, r_4] = [&ported.points.a_ram, &ported.points.r_4].map(|p| equality_table(p).unwrap());
    let rows: BTreeMap<_, _> = staged.words.iter().map(|word| (word.id, word)).collect();
    let mut access = vec![F128::zero(); ported.cases.len()];
    for &((family, record, port, lane), weight) in words {
        let word = rows[&RamPortId {
            family,
            record,
            port,
            lane,
        }];
        let fold = ported.cases[word.class].earlier.virtual_fold;
        access[word.class] += fold * weight * ram[word.address] * r_4[word.local];
    }
    access
}

/// Verifies the port batch with each class's `PortWrite` residual set to the
/// emitted `deltas` and its `memory.read` access to `access`.
fn land(ported: &Ported<'_, WhirBits>, deltas: &[F128], access: &[F128]) -> bool {
    let (proof, _) = ported.prove(&mut recorded_fixture(b"rf-xbigint")).unwrap();
    let mut bounds: Vec<_> = ported.cases.iter().map(|case| case.bound).collect();
    for ((bound, &delta), &access) in bounds.iter_mut().zip(deltas).zip(access) {
        bound.residual = bound.residual.map(|_| delta);
        bound.access = access;
    }
    (ported.verify_with(&proof, &bounds, &mut recorded_fixture(b"rf-xbigint"))).is_ok()
}

/// `classes` after `edit`, their staged inputs, and the honest landing: the
/// emitted parts equal the literal sums, nonzero in every class, and the
/// driver's words reproduce each class's `memory.read` access.
pub(super) fn honest<'k>(
    key: &'k Key,
    classes: &[Class],
    m: u64,
    edit: impl FnOnce(&mut Ported<'k, WhirBits>),
) -> (Ported<'k, WhirBits>, Staged, Parts) {
    let mut ported = key.ported(classes, m);
    edit(&mut ported);
    let staged = Staged::new(&ported);
    let r_bit = &ported.points.r_bit;
    let emitted = staged.emitted(r_bit);
    assert_eq!(emitted, staged.literal(r_bit));
    assert_eq!(emitted.deltas.len(), classes.len());
    assert!(!emitted.memory.is_zero() && emitted.deltas.iter().all(|delta| !delta.is_zero()));
    let access = access(&ported, &staged, &staged.memory_words(r_bit));
    let bound: Vec<_> = ported.cases.iter().map(|case| case.bound.access).collect();
    assert_eq!(access, bound);
    assert!(
        land(&ported, &emitted.deltas, &access),
        "honest prefix parts"
    );
    (ported, staged, emitted)
}

/// Whether the class deltas the prover emits from `staged` after `edit`
/// reject in the port batch beside the honest access.
fn rejects(
    ported: &Ported<'_, WhirBits>,
    mut staged: Staged,
    edit: impl FnOnce(&mut Staged),
) -> bool {
    let r_bit = &ported.points.r_bit;
    let access = access(ported, &staged, &staged.memory_words(r_bit));
    edit(&mut staged);
    !land(ported, &staged.emitted(r_bit).deltas, &access)
}

fn two_classes() -> [Class; 2] {
    [
        Class {
            ordinal: MULMOD,
            live: 3,
        },
        Class {
            ordinal: INVMOD,
            live: 1,
        },
    ]
}

fn inverse() -> Class {
    Class {
        ordinal: INVMOD,
        live: 3,
    }
}

/// The inverse dummy's `C` words, which a padded record would write.
fn dummy_c() -> Vec<u64> {
    let class = BigintClass::new(inverse().flavour());
    let c = (class.views().iter())
        .find(|view| view.kind == WideViewKind::C)
        .unwrap()
        .offset as usize
        / 64;
    class.dummy().logical_words()[c..c + 4].to_vec()
}

// keep: (a) an inverse class with a padded slot sends parts over its live records only
#[test]
fn inverse_only_prefix_with_a_nonzero_dummy_proves() {
    assert_eq!(dummy_c()[0] & 1, 1);
    let key = Key::xbigint();
    let (ported, staged, _) = honest(&key, &[inverse()], 0, |_| {});
    let family = &ported.checked.port_families().families()[0].family;
    assert_eq!((family.records, ported.cases[0].records.len()), (2, 3));
    assert!(staged.words.iter().all(|word| word.id.record < 3));
}

/// Batch `memory.bytecode`'s relation over `checked`'s bytecode view at fixed points.
fn bytecode_relation(checked: &CheckedInputs<'_, WhirBits>) -> MemoryBytecodeBatchSumchecks<F128> {
    let configuration = checked.bytecode_view().unwrap().configuration();
    let point = |n: usize, seed: u128| (0..n as u128).map(|i| F128::from_raw(seed + i)).collect();
    let log_T = checked.log_T();
    let x: Vec<_> = point(SHORT_VARIABLES, 0x31);
    let points = BytecodeReadPoints::configured(
        configuration,
        &x,
        point(configuration.log_register_count(), 0x51),
        point(log_T, 0x61),
        point(log_T, 0x71),
        point(log_T, 0x81),
    )
    .unwrap();
    let inputs = MemoryBytecodeBatchInputClaims {
        bytecode_read_address: BytecodeReadAddressInputClaims::default(),
    };
    verify6a::from_points(checked, points, inputs)
        .unwrap()
        .batch
}

/// [`Key::checked`] for the inverse class alone, attached to the port program
/// `code` in place of `port_code(&[INVMOD])`.
fn halting<'a>(key: &'a Key, code: &PortBytecode) -> CheckedInputs<'a, WhirBits> {
    let class = inverse();
    let plan = [(calls(&[class.flavour().word()])[0].0, 3)];
    let header = BigintHeader {
        counts: std::array::from_fn(|ordinal| if ordinal == INVMOD { 3 } else { 0 }),
        integer_counts: [0; MOpcode::ALL.len()],
    };
    let prepared = &key.prepared;
    CheckedInputs::of_header(
        &prepared.preprocessing,
        &prepared.statement,
        prepared.witness.trace_exponent().unwrap(),
        prepared.witness.layout().log_K_ram() as u8,
        &vec![0; key.configuration.families().count()],
        prepared.witness.final_pc(),
    )
    .unwrap()
    .with_port_plan(code, &plan)
    .unwrap()
    .with_bigint_counts(header)
    .unwrap()
    .with_xbigint_port_families(Vec::new(), false)
    .unwrap()
}

// keep: (e) an inverse-only port placement opens router Advice(r_3), and batch memory.bytecode binds the cell by its Advice coefficient
#[test]
fn an_inverse_only_port_placement_opens_router_advice() {
    let key = Key::xbigint();
    let ported = key.ported(&[inverse()], 0);
    let checked = &ported.checked;
    let presence = LinkPresence::of_families(checked.families());
    assert!(presence.advice());
    let lane = checked.families().layout().configuration();
    assert!(!LinkPresence::of_exponents(lane, &[]).advice());

    let batch = bytecode_relation(checked)
        .bytecode_read_address
        .with_occupancy(FamilyOccupancy {
            advice: presence.advice(),
            ..FamilyOccupancy::EMPTY
        });
    let challenges = batch
        .draw_challenges(&mut recorded_fixture(b"rf-advice"))
        .unwrap();
    let coefficient = (challenges.consumers().into_iter())
        .find_map(|(consumer, value)| (consumer == BytecodeConsumer::Advice).then_some(value))
        .expect("the port bytecode's Advice coefficient");
    assert!(!coefficient.is_zero());
    let claim = |advice: u128| {
        let inputs = BytecodeReadAddressInputClaims {
            exit: Some(F128::zero()),
            advice: Some(F128::from_raw(advice)),
            ..BytecodeReadAddressInputClaims::default()
        };
        batch.input_claim(&inputs, &challenges).unwrap()
    };
    assert_eq!(claim(1) - claim(0), coefficient);
}

// keep: (b) batch memory.bytecode reads the port program's packed rows under its own codec, so the public halt passes and the Advice lane holds the INVMOD row
#[test]
fn port_invmod_fixture_passes_public_halt_and_folds_its_advice_lane() {
    let key = Key::xbigint();
    // The registered program's success row is its final PC, the port program's row 0.
    let code = port_code(&[asm::jolt_success(), inverse().flavour().word()]);
    let checked = halting(&key, &code);
    verify6a::check_public_halt(&checked, &bytecode_relation(&checked)).unwrap();

    let view = checked.bytecode_view().unwrap();
    let configuration = view.configuration();
    let index = code
        .rows()
        .iter()
        .position(|row| row.call.is_some())
        .unwrap();
    let point: Vec<_> = (0..view.log_K())
        .map(|bit| F128::from_raw(((index >> bit) & 1) as u128))
        .collect();
    let columns = packed_bytecode_columns(view.rows().unwrap(), &point, configuration).unwrap();
    let packed = code.codec().encode(&code.rows()[index]).unwrap();
    let bit =
        |column: usize| F128::from_raw(u128::from((packed[column / 64] >> (column % 64)) & 1));
    assert_eq!(columns, (0..SHEET_COLUMNS).map(bit).collect::<Vec<_>>());
    let advice = BytecodeConsumer::Advice.row_value(&code.rows()[index]);
    let lanes = BytecodeConsumer::Advice.lanes(&LaneLayout::new(configuration), configuration);
    assert_eq!(advice, 1);
    assert!(!lanes.is_empty());
    for (bit, lane) in lanes.enumerate() {
        assert_eq!(
            columns[lane],
            F128::from_raw(u128::from((advice >> bit) & 1))
        );
    }
}

// keep: (a) aliased operands each contribute their own pre-call word to c_mem
#[test]
fn aliased_mulmod_and_invmod_operands_prove() {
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
    let (ported, staged, _) = honest(&key, &classes, 0, |ported| {
        let geometries = ported.checked.port_families().families();
        let calls = [&ALIASED_BASES[..2], &ALIASED_BASES[2..]];
        for ((case, geometry), bases) in ported.cases.iter_mut().zip(geometries).zip(calls) {
            let mut records = case.records.to_vec();
            for (record, bases) in records.iter_mut().zip(bases) {
                record.bases = bases.to_vec();
            }
            case.bound = (case.earlier).bind(&geometry.family, &records, cyclic_after, false);
            case.records = records.into();
        }
    });
    let bases: Vec<_> = (ported.cases.iter())
        .flat_map(|case| case.records.iter().map(|record| record.bases.clone()))
        .collect();
    assert_eq!(bases, ALIASED_BASES.map(<[usize]>::to_vec));
    let aliased = |word: &&Word| word.address == 0x10;
    assert_eq!(staged.words.iter().filter(aliased).count(), 6);
}

// keep: (a) two writing classes of different record counts each land their own c_Δ
#[test]
fn two_writing_classes_of_unequal_size_prove() {
    let key = Key::xbigint();
    let (_, _, parts) = honest(&key, &two_classes(), 0, |_| {});
    assert_ne!(parts.deltas[0], parts.deltas[1]);
}

// keep: (a) M records beside the Xbigint tiles leave the port parts unchanged
#[test]
fn mixed_m_prefix_with_nonzero_rdout_and_an_auxiliary_source_proves() {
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
    let (_, _, mixed) = honest(&key, &classes, 3, |_| {});
    let (_, _, alone) = honest(&key, &classes, 0, |_| {});
    assert_eq!(mixed, alone);
}

// keep: (e) a RAM-post view whose old word is off M moves its c_Δ, which PortWrite rejects
#[test]
fn a_wrong_memory_part_rejects() {
    let key = Key::xbigint();
    let (ported, staged, _) = honest(&key, &two_classes(), 0, |_| {});
    assert!(rejects(&ported, staged, |staged| {
        let word = (staged.words.iter_mut())
            .find(|word| word.route == OldWord::RouteOutput)
            .unwrap();
        word.old ^= 1;
        word.increment = word.increment.map(|delta| delta ^ 1);
    }));
}

// keep: (e) a class increment off its written word fails that class's PortWrite
#[test]
fn a_wrong_class_delta_rejects() {
    let key = Key::xbigint();
    let (ported, staged, _) = honest(&key, &two_classes(), 0, |_| {});
    assert!(rejects(&ported, staged, |staged| {
        let word = (staged.words.iter_mut().rev())
            .find(|word| word.route == OldWord::RouteOutput)
            .unwrap();
        word.increment = word.increment.map(|delta| delta ^ 1);
    }));
}

// keep: (e) memory.read rejects a port-mode prefix that sends no c_mem
#[test]
fn omitting_the_auxiliary_source_rejects() {
    let key = Key::xbigint();
    let (ported, _, _) = honest(&key, &two_classes(), 0, |_| {});
    let mut read = RamReadPorts::new(ported.checked.port_plan().clone());
    let error = read.read_memory(None).unwrap_err();
    assert!(error.to_string().contains("reads virtually"), "{error}");
}

// keep: (e) a RAM read that drops one of the driver's c_mem words misses that class's RA_P access
#[test]
fn omitting_a_membership_claim_rejects() {
    let key = Key::xbigint();
    let (ported, staged, parts) = honest(&key, &two_classes(), 0, |_| {});
    let words = staged.memory_words(&ported.points.r_bit);
    assert!(!land(
        &ported,
        &parts.deltas,
        &access(&ported, &staged, &words[1..])
    ));
}

// keep: (e) one changed RAM-post coefficient moves its class's c_Δ, which PortWrite rejects
#[test]
fn a_changed_prefix_coefficient_rejects() {
    let key = Key::xbigint();
    let (ported, staged, _) = honest(&key, &two_classes(), 0, |_| {});
    assert!(rejects(&ported, staged, |staged| {
        let gather = &mut staged.gathers[1];
        let (provider, offset, omega) = gather.port_weights().next().unwrap();
        let mut tensor = omega.table_tensors()[0].clone();
        tensor.coefficient = F128::one();
        let change = Omega::tensors(vec![tensor]).unwrap();
        gather
            .add_port_weight(provider, offset, F128::one(), &change)
            .unwrap();
    }));
}

// keep: (e) an inverse prefix that also gathers the padded slot's dummy C fails PortWrite
#[test]
fn a_wrong_dummy_scalar_rejects() {
    let key = Key::xbigint();
    let (ported, staged, _) = honest(&key, &[inverse()], 0, |_| {});
    let family = &ported.checked.port_families().families()[0].family;
    let pushed = ported.cases[0].earlier.pushed_tables();
    let padded = 3;
    assert!(rejects(&ported, staged, |staged| {
        let first: Vec<_> = (staged.words.iter())
            .filter(|word| word.id.record == 0)
            .copied()
            .collect();
        let mut dummy = dummy_c().into_iter();
        for mut word in first {
            word.id.record = padded;
            word.cycle += 8 * 64;
            if word.route == OldWord::RouteOutput {
                word.increment = dummy.next();
            }
            word.omega = pushed[word.id.port][word.id.lane + (padded << family.lane_bits())];
            staged.words.push(word);
        }
        let (class, cycles) = &mut staged.classes[0];
        class.live += 1;
        cycles.push(cycles[0] + 8 * 64);
    }));
}
