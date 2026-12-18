use super::*;
use crate::admission::descriptor::rows;
use crate::admission::Admission;
use crate::admission::DescriptorPolicy;
use crate::bitz::bigint::pointer::PointerBlock;
use crate::bitz::bridge::bigint::{BigintBridgeProof, BigintCycleValues};
use crate::continuation::Role;
use crate::program::PublicProgram;
use crate::stages::link::pointer::MirrorCoefficients;
use crate::stages::memory::read::RamPortPlan;
use crate::stages::reduce::ports::{Functional, PortPoints, PortReads};
use crate::whir::WhirBits;
use binary_jolt_arith::family::pointer::PointerError;
use binary_jolt_arith::{Addon, Bytecode, Configuration, PortBytecode, PortFixture};
use binary_jolt_isa::{decode_instruction, BigintFlavour};
use common::constants::RAM_START_ADDRESS;
use common::jolt_device::{JoltDevice, MemoryConfig};
use jolt_field::{Zero, F128};
use std::iter::once;
use std::panic::{catch_unwind, AssertUnwindSafe};

const LOG_K_RAM: u8 = 20;
const MULMOD: usize = 0;
const INVMOD: usize = 1;
const KECCAK: [u32; 4] = [0xc200_000b, 0xc200_100b, 0xc200_200b, 0xc200_300b];

struct Key {
    preprocessing: VerifierPreprocessing<WhirBits>,
    statement: Statement,
    log_T: TraceExponent,
    row: RegistrationDescriptor,
    log_K_ram: u8,
}

impl Key {
    fn new(log_T: u64) -> Self {
        Self::with_ram(log_T, LOG_K_RAM, 8 << 20)
    }

    /// A public halting program under the public Xbigint fixture row, with a RAM of
    /// `2^log_K_ram` words. Above `2^20` words the helper widens the fixture's RAM mask, so
    /// the row it checks against is not canonical.
    fn with_ram(log_T: u64, log_K_ram: u8, heap_size: u64) -> Self {
        let configuration = Configuration::ALL_ON.with(Addon::Xbigint);
        let mut fields = rows::fixture(configuration, 1).unwrap().fields().clone();
        if log_K_ram > 20 {
            fields.sizes.ram_bits |= 1_u64 << log_K_ram;
        }
        let row = RegistrationDescriptor::new(fields).unwrap();
        let admission = Admission::admit(DescriptorPolicy::experimental(), &row.encode()).unwrap();
        let device = JoltDevice::new(&MemoryConfig {
            max_input_size: 8,
            max_output_size: 8,
            max_trusted_advice_size: 0,
            max_untrusted_advice_size: 0,
            stack_size: 8,
            heap_size,
            program_size: Some(8),
        });
        let layout = Layout::new_with_configuration(
            11,
            usize::from(log_K_ram),
            device.memory_layout.get_lowest_address(),
            configuration,
        )
        .unwrap();
        let halt = decode_instruction(
            0x6f,
            RAM_START_ADDRESS,
            false,
            &configuration.source_profile(),
        )
        .unwrap();
        let bytecode = Bytecode::preprocess(&[halt], &layout).unwrap();
        let program = PublicProgram::new(&bytecode, Vec::new(), bytecode.pc_base()).unwrap();
        Self {
            preprocessing: VerifierPreprocessing::public(program, (), &admission)
                .with_descriptor(row.digest())
                .unwrap(),
            log_T: TraceExponent::try_from(log_T).unwrap(),
            statement: Statement {
                device,
                continuation: None,
            },
            row,
            log_K_ram,
        }
    }

    #[cfg(feature = "test-utils")]
    fn joint() -> Self {
        use crate::{
            admission::descriptor::rows::RV64IM_ZICCLSM_XKECCAK,
            commitment::StaticGeometry,
            continuation::Continuation,
            key::{ProgramKey, ProgramMetadata, StaticProfile},
            snapshot::SnapshotIdentity,
            whir::{
                params::{ParameterSet, Schedule},
                wire::WhirCommitment,
            },
        };

        let configuration = RV64IM_ZICCLSM_XKECCAK.with(Addon::Xbigint);
        let row = rows::continuation_advice_benchmark(configuration).unwrap();
        let admission = Admission::admit(DescriptorPolicy::experimental(), &row.encode()).unwrap();
        let device = JoltDevice::new(&MemoryConfig {
            max_input_size: 0,
            max_output_size: 8,
            max_trusted_advice_size: 0,
            max_untrusted_advice_size: 128,
            stack_size: 8,
            heap_size: 64,
            program_size: Some(32),
        });
        let log_K_ram = u8::try_from(device.memory_layout.max_ram_k().unwrap().ilog2()).unwrap();
        let geometry = StaticGeometry::configured(configuration, 11, 2).unwrap();
        let metadata = ProgramMetadata {
            profile: StaticProfile::new(configuration),
            pc_base: RAM_START_ADDRESS,
            entry_pc: RAM_START_ADDRESS,
            geometry,
            extent: 1,
            lowest_address: device.memory_layout.get_lowest_address(),
            image_start: device
                .memory_layout
                .remapped_word_address(RAM_START_ADDRESS)
                .unwrap(),
            families: FamilyEntry::of(configuration),
            pad_index: Some(1),
        };
        let key = ProgramKey::new_descriptor(
            &(),
            row.digest(),
            [0; 32],
            metadata,
            WhirCommitment {
                parameters: ParameterSet::UNPREFIXED,
                root: [0; 32],
                samples: vec![
                    F128::zero();
                    Schedule::static_table(geometry).unwrap().commit_samples()
                ],
            },
            &admission,
        )
        .unwrap();
        let preprocessing = VerifierPreprocessing::committed(key, (), &admission);
        let log_T = TraceExponent::literal::<6>();
        let samples = Schedule::snapshot(usize::from(log_K_ram) - 2)
            .unwrap()
            .commit_samples();
        let snapshot_out = SnapshotIdentity::new(
            log_K_ram,
            [0; 32],
            (samples == 2).then_some([F128::zero(); 2]),
        )
        .unwrap();
        let statement = Statement {
            device,
            continuation: Some(Continuation::First {
                pc_in: RAM_START_ADDRESS,
                t_c: log_T.cycles() as u64,
                pc_out: RAM_START_ADDRESS,
                r_out: vec![0; configuration.register_count()],
                snapshot_out,
            }),
        };
        Self {
            preprocessing,
            statement,
            log_T,
            row,
            log_K_ram,
        }
    }

    fn checked(&self) -> CheckedInputs<'_, WhirBits> {
        let families = self.row.fields().configuration.family_slots().count();
        CheckedInputs::of_header_with_registration(
            &self.preprocessing,
            &self.statement,
            self.log_T,
            self.log_K_ram,
            &vec![0; families],
            RAM_START_ADDRESS,
            Some(&self.row),
        )
        .unwrap()
    }

    fn ported(&self, calls: &[(u32, u8)]) -> CheckedInputs<'_, WhirBits> {
        plan(self.checked(), calls)
    }

    fn place<'a>(
        &self,
        checked: CheckedInputs<'a, WhirBits>,
        counts: &[(usize, u64)],
    ) -> Result<CheckedInputs<'a, WhirBits>, BinaryJoltVerifierError> {
        checked.with_bigint_counts_with_registration(header(counts), &self.row)
    }
}

/// `checked` with a port plan of `(word, e_P)` per call.
fn plan<'a>(
    checked: CheckedInputs<'a, WhirBits>,
    calls: &[(u32, u8)],
) -> CheckedInputs<'a, WhirBits> {
    try_plan(checked, calls).unwrap()
}

fn try_plan<'a>(
    checked: CheckedInputs<'a, WhirBits>,
    calls: &[(u32, u8)],
) -> Result<CheckedInputs<'a, WhirBits>, BinaryJoltVerifierError> {
    let configuration = Configuration::RV64I
        .with(Addon::Xkeccak)
        .with(Addon::Xbigint);
    let fixture = PortFixture::new(configuration).unwrap();
    let layout = Layout::new_with_configuration(8, 6, 0, configuration).unwrap();
    let source: Vec<_> = (0_u64..)
        .zip(calls)
        .map(|(i, &(word, _))| {
            (fixture.decoder())
                .decode_instruction(word, RAM_START_ADDRESS + 4 * i, false)
                .unwrap()
        })
        .collect();
    let code = PortBytecode::preprocess(&source, &layout, fixture).unwrap();
    let exponents: Vec<_> = (code.rows().iter().filter(|row| row.call.is_some()))
        .zip(calls)
        .map(|(row, &(_, e))| {
            let call = PortCall::from_advice_code(u32::try_from(row.imm).unwrap()).unwrap();
            (RamPortPlan::family(call), e)
        })
        .collect();
    checked.with_port_plan(&code, &exponents)
}

fn word(ordinal: usize) -> u32 {
    BigintFlavour::from_index(ordinal as u8).unwrap().word()
}

fn header(counts: &[(usize, u64)]) -> BigintHeader {
    BigintHeader {
        counts: std::array::from_fn(|class| {
            (counts.iter().find(|&&(ordinal, _)| ordinal == class)).map_or(0, |&(_, live)| live)
        }),
        integer_counts: [0; MOpcode::ALL.len()],
    }
}

/// `log_columns + log_rows` of each rect.
fn exponents(rects: impl IntoIterator<Item = Rect>) -> Vec<u32> {
    (rects.into_iter())
        .map(|rect| rect.log_columns + rect.log_rows)
        .collect()
}

/// The placed exponents of a class: advice, call pointer blocks, then each
/// base's blocks and `Δ_C` in port mode.
fn class_exponents(class: &BigintClassPlacement) -> Vec<u32> {
    let advice = class.rects().iter().map(|&(_, rect)| rect);
    let blocks = |pointer: &BigintPointer| {
        pointer
            .blocks()
            .iter()
            .map(PointerBlock::rect)
            .collect::<Vec<_>>()
    };
    let mut rects: Vec<_> = advice.chain(blocks(class.pointer().unwrap())).collect();
    if let Some(tiles) = class.ports() {
        rects.extend(tiles.bases().iter().flat_map(blocks));
        rects.extend_from_slice(tiles.deltas());
    }
    exponents(rects)
}

fn classes(checked: &CheckedInputs<'_, WhirBits>) -> Vec<BigintClassPlacement> {
    checked
        .families()
        .bigint_placement()
        .unwrap()
        .classes()
        .to_vec()
}

/// The layout's four 5-bit RAM digits of blocks `16, 8, 4, 2, 1` per port over `m_c`.
fn base_blocks(m_c: u32, ports: usize) -> Vec<u32> {
    [m_c + 4, m_c + 3, m_c + 2, m_c + 1, m_c].repeat(4 * ports)
}

/// `(exponent, packed_read)` of each prefix segment on the key layout's four
/// 5-bit RAM chunks.
fn segments_on_key_ram(prefix: &[PrefixEntry]) -> Vec<(u32, bool)> {
    (prefix_segments(prefix, &[5; 4]).unwrap().iter())
        .map(|segment| (segment.exponent, segment.packed_read))
        .collect()
}

/// Advice, the 62 affine cycle indicators, the RAM blocks, then Δ_C.
fn class_segments(advice: &[u32], ports: usize, ranks: &[u32]) -> Vec<u32> {
    advice
        .iter()
        .copied()
        .chain([5, 4, 3, 2, 1])
        .chain(base_blocks(0, ports))
        .chain([8])
        .flat_map(|width| ranks.iter().map(move |log| width + log))
        .collect()
}

// keep: (c) the per-class port segment order: advice, call pointer, bases in port order, then Δ_C
#[test]
fn port_segments_follow_the_section_1_table() {
    let key = Key::new(10);
    let checked = key.ported(&[(word(MULMOD), 4), (word(INVMOD), 2)]);
    let checked = key.place(checked, &[(MULMOD, 5), (INVMOD, 2)]).unwrap();
    let [mulmod, invmod] = &classes(&checked)[..] else {
        panic!("two live classes");
    };
    let expected = class_segments(&[9, 0], 3, &[2, 0]);
    assert_eq!(class_exponents(mulmod), expected);
    let expected = class_segments(&[9], 2, &[1]);
    assert_eq!(class_exponents(invmod), expected);

    for (ports, m_c, delta) in [(3, 3, 11), (2, 1, 9)] {
        let mut prefix = Vec::new();
        let appended = PortShape {
            ports,
            words: 4,
            lane_bits: 2,
        }
        .append(1 << m_c, usize::from(LOG_K_RAM), &mut prefix);
        assert_eq!(appended, 0..20 * ports + 1);
        let blocks = base_blocks(m_c, ports)
            .into_iter()
            .map(|exponent| (exponent, false));
        let expected: Vec<_> = blocks.chain([(delta, true)]).collect();
        assert_eq!(segments_on_key_ram(&prefix), expected);
    }
}

// keep: (c) segments reach the allocator in class order, then table order, ties included
#[test]
fn classes_append_port_segments_in_class_order_with_ties_in_table_order() {
    let key = Key::new(10);
    let mulmod_1 = 2;
    let checked = key.ported(&[(word(MULMOD), 3), (word(mulmod_1), 5)]);
    let checked = key.place(checked, &[(MULMOD, 3), (mulmod_1, 9)]).unwrap();
    let rects = checked.families().placement.rects();
    let native = key.checked().families().prefix_segments().unwrap().len();
    let mut placed = Vec::new();
    for class in classes(&checked) {
        let tiles = class.ports().unwrap();
        placed.extend(class.rects().iter().map(|&(_, rect)| rect));
        let pointers = once(class.pointer().unwrap()).chain(tiles.bases());
        placed.extend(pointers.flat_map(|pointer| pointer.blocks().iter().map(PointerBlock::rect)));
        placed.extend_from_slice(tiles.deltas());
    }
    assert_eq!(&rects[native..], &placed[..]);
    let expected = [
        class_segments(&[9, 0], 3, &[1, 0]),
        class_segments(&[9, 0], 3, &[3, 0]),
    ]
    .concat();
    assert_eq!(exponents(rects[native..].iter().copied()), expected);
}

mod endpoints;
mod geometry;

// keep: (c) each bigint block's indicators sit at the affine layout's columns after the three flags
#[test]
fn pointer_blocks_map_to_affine_columns_after_the_flags() {
    let key = Key::new(10);
    let checked = key.ported(&[(word(MULMOD), 4)]);
    let checked = key.place(checked, &[(MULMOD, 5)]).unwrap();
    let class = classes(&checked).remove(0);
    let checked = checked
        .with_xbigint_port_families(Vec::new(), false)
        .unwrap();
    let family = &checked.port_families().families()[0].family;
    let pointers = [
        (
            class.pointer().unwrap(),
            &family.cycle,
            &family.segments.cycle,
        ),
        (
            &class.ports().unwrap().bases()[0],
            &family.bases[0],
            &family.segments.bases[0],
        ),
    ];
    for (pointer, layout, segments) in pointers {
        let (mut first, mut shift) = (0, 0);
        for &width in pointer.pointer().widths() {
            for value in 1..1_usize << width {
                let indicator = first + value - 1;
                let encoded = layout.encode(value << shift).unwrap();
                let set: Vec<_> = (0..encoded.len())
                    .filter(|&column| encoded[column] != F128::zero())
                    .collect();
                let index = (pointer.blocks().iter())
                    .position(|block| block.columns().contains(&indicator))
                    .unwrap();
                assert_eq!(set, [3 + indicator]);
                assert!(
                    segments.blocks[index / pointer.capacity().count_ones() as usize]
                        .columns
                        .contains(&set[0])
                );
            }
            first += (1 << width) - 1;
            shift += width as usize;
        }
    }
}

// keep: (e) a missing Xbigint port family rejects even when unrelated ports exist
#[test]
fn admitted_keys_require_port_tiles() {
    let key = Key::new(10);
    let keccak = KECCAK[2..]
        .iter()
        .map(|&word| (word, 4))
        .collect::<Vec<_>>();
    for checked in [key.checked(), key.ported(&keccak)] {
        rejects(
            key.place(checked, &[(MULMOD, 5), (INVMOD, 2)]),
            "missing Xbigint ports",
        );
    }
}

// keep: (c) reserved six-word and four-base shapes place on unified tiles beside the ten classes
#[test]
fn reserved_d36_shapes_place_on_unified_tiles() {
    let key = Key::new(10);
    let layout = key.checked().layout().clone();
    let log_K_ram = layout.log_K_ram();
    let cycle = BigintPointer::geometry(10).unwrap();
    let mut prefix = Vec::new();
    for ordinal in 0..10 {
        let live = 1 + ordinal as u64;
        let _ = ClassShape::append(ordinal, live, &cycle, 0, &mut prefix).unwrap();
        let ports = if ordinal % 2 == 0 { 3 } else { 2 };
        let _ = PortShape {
            ports,
            words: 4,
            lane_bits: 2,
        }
        .append(live, log_K_ram, &mut prefix);
    }
    let reserved = [(3, 6, 12), (2, 6, 12), (4, 4, 11)].map(|(ports, words, delta)| {
        let first = prefix.len();
        let lane_bits = (words as u32).next_power_of_two().ilog2();
        let appended = PortShape {
            ports,
            words,
            lane_bits,
        }
        .append(8, log_K_ram, &mut prefix);
        assert_eq!(appended, first..first + 20 * ports + 1);
        (appended, ports, delta)
    });
    let (selected, placement) = BigintNativePlacement::default()
        .place(&layout, 10, &[0; MOpcode::ALL.len()], &prefix)
        .unwrap();
    let ram: Vec<_> = selected.ram_ra().iter().map(|chunk| chunk.bits()).collect();
    let segments = prefix_segments(&prefix, &ram).unwrap();
    for (appended, ports, delta) in reserved {
        let blocks = base_blocks(3, ports)
            .into_iter()
            .map(|exponent| (exponent, false));
        let expected: Vec<_> = blocks.chain([(delta, true)]).collect();
        let actual: Vec<_> = segments[appended]
            .iter()
            .map(|segment| (segment.exponent, segment.packed_read))
            .collect();
        assert_eq!(actual, expected);
    }
    assert_eq!(
        exponents(placement.geometry().rects().iter().copied()),
        segments
            .iter()
            .map(|segment| segment.exponent)
            .collect::<Vec<_>>()
    );
}

// keep: (e) reserved indices 10–12 (kept for later classes) have no flavour, advice code or arithmetic class
#[test]
fn reserved_d36_indices_stay_inactive() {
    for index in 10..=12 {
        assert_eq!(BigintFlavour::from_index(index), None);
        assert_eq!(PortCall::from_advice_code(768 + u32::from(index)), None);
        assert!(IntegerClass::bigint_arithmetic(usize::from(index)).is_none());
    }
}

/// Asserts `Descriptor(Geometry)`; `case` names the rejected input.
fn rejects<T>(result: Result<T, BinaryJoltVerifierError>, case: &str) {
    let error = result.err();
    assert!(
        matches!(
            error,
            Some(BinaryJoltVerifierError::Descriptor(DomainError::Geometry))
        ),
        "expected Descriptor(Geometry) for {case}, got {error:?}"
    );
}

// keep: (e) the cached class admits an empty prefix and rejects overflow inside the same cube
#[test]
fn bigint_rebind_checks_capacity_and_keeps_the_port_cube() {
    let key = Key::new(10);
    let placed = key
        .checked()
        .with_key_bigint_schedule(header(&[(MULMOD, 18)]), BigintSchedule::Plan, &key.row)
        .unwrap();
    let mut families = placed.families().clone();
    let mut cached = placed.port_families().clone();
    for live in [0, 1, 17, 18, 0] {
        let counts = header(&[(MULMOD, live)]);
        families.bind_bigint_counts(&counts).unwrap();
        cached.bind_bigint_counts(&counts.counts).unwrap();
        let class = &families.bigint_placement().unwrap().classes()[0];
        assert!(families.has_bigint_classes());
        assert!(families.has_bigint_records());
        assert!(families.has_live_records());
        let (plan, links, ports) = families.staged_ports().unwrap();
        assert_eq!(&plan, placed.port_plan());
        assert_eq!(&links, placed.port_links());
        assert_eq!(ports, cached);
        let digits = class.pointer().unwrap().pointer().widths().len() as u64;
        assert_eq!(
            BigintBridgeProof::wire_bound(&families).unwrap(),
            16 * (1 + 4 + 2 + digits + 1)
        );
        let fields = [F128::zero(); 4];
        assert_eq!(
            BigintCycleValues::field_count(&families).unwrap(),
            fields.len()
        );
        assert!(BigintCycleValues::from_fields(&fields, &families).is_ok());
        assert!(BigintCycleValues::from_fields(&[F128::zero(); 6], &families).is_err());
        assert_eq!((class.capacity(), class.live()), (18, live));
        assert_eq!(class.ports().unwrap().capacity_log(), 5);
    }
    for counts in [[(MULMOD, 19)], [(INVMOD, 1)]] {
        assert_eq!(
            families.bind_bigint_counts(&header(&counts)),
            Err(ProofDecodeError::RecordCountBucket)
        );
    }
}

// keep: (e) a plan e_P other than m_c + 1 rejects at placement
#[test]
fn a_plan_exponent_unequal_to_the_class_capacity_rejects() {
    let key = Key::new(10);
    for e_P in [3, 5] {
        let result = key.place(key.ported(&[(word(MULMOD), e_P)]), &[(MULMOD, 5)]);
        rejects(result, "a plan e_P other than m_c + 1");
    }
    let _ = key
        .place(key.ported(&[(word(MULMOD), 4)]), &[(MULMOD, 5)])
        .unwrap();
}

// keep: (e) every live class needs a plan family and every plan family a live class
#[test]
fn port_plan_and_live_classes_must_match() {
    let key = Key::new(10);
    let counts = [(MULMOD, 5), (INVMOD, 2)];
    let result = key.place(key.ported(&[(word(MULMOD), 4)]), &counts);
    rejects(result, "a live class without a plan family");
    let both = [(word(MULMOD), 4), (word(INVMOD), 2)];
    let result = key.place(key.ported(&both), &counts[..1]);
    rejects(result, "a plan family without a live class");
    let placed = key.place(key.ported(&both), &counts).unwrap();
    assert!(!BigintCycleValues::sends_scalar_cells(placed.families()));
    let result = plan(placed, &[(KECCAK[2], 4)]).with_xbigint_port_families(Vec::new(), false);
    rejects(result, "a removed port plan");
}

// keep: (b) both joint cut routes must refresh declarations after placing the arithmetic suffix
#[cfg(feature = "test-utils")]
#[test]
fn joint_cuts_bind_placed_classes_and_live_counts() {
    use crate::admission::descriptor::JointCut;
    let key = Key::joint();
    let row = &key.row;
    let preprocessing = &key.preprocessing;
    let implicit = key.checked();
    let explicit = key
        .checked()
        .with_record_entries(Default::default())
        .unwrap();
    let mut cut = JointCut::new(implicit.families());
    let bind = |families: &FamilyDescriptor, expected| {
        assert!(families.records().unwrap().statement_words().eq(expected));
        families.words()
    };
    let probe = |native: &FamilyDescriptor, cut: &mut JointCut| {
        let header = header(&[(MULMOD, 1)]);
        let ordinary = row
            .check_joint_budget(preprocessing, native, Role::First, &header)
            .unwrap();
        let prepared = cut
            .check(row, preprocessing, native, Role::First, &header)
            .unwrap();
        let words = bind(&ordinary.families, [1, 275, 1]);
        assert_eq!(words, bind(&prepared.families, [1, 275, 1]));
        words
    };
    assert_eq!(
        probe(implicit.families(), &mut cut),
        probe(explicit.families(), &mut cut)
    );

    let standalone = |count| {
        let native = FamilyDescriptor::new(
            implicit.layout(),
            implicit.log_T(),
            &preprocessing.program().metadata().families,
            &implicit.families().exponents(),
        )
        .unwrap();
        let placed = native
            .with_bigint_counts(
                preprocessing,
                &header(&[(MULMOD, count)]),
                Some(Role::First),
            )
            .unwrap();
        bind(&placed, [1, 19 + (count << 8), count])
    };
    assert_ne!(standalone(3), standalone(4));
}

// keep: (e) rejects an incompatible pinned schedule or joint port plan
#[test]
fn pinned_or_joint_port_placement_rejects() {
    let key = Key::new(10);
    let counts = header(&[(MULMOD, 5)]);
    let ported = || key.ported(&[(word(MULMOD), 4)]);
    let exponents = vec![0; key.row.fields().configuration.family_slots().count()];
    let recipe = PinnedIntegerRecipe::from_continuation_image(
        PinnedIntegerShape {
            key: [0; 32],
            descriptor: key.row.digest().0,
            version: 0,
            log_T: 10,
            log_K_ram: LOG_K_RAM,
            family_exponents: &exponents,
            counts: counts.integer_counts,
            bigint: Some(&counts.counts),
            rounded_shared_log_records: None,
        },
        Role::First,
        0,
        None,
        None,
    )
    .unwrap();
    let integer = IntegerHeader {
        log_T: key.log_T,
        log_K_ram: LOG_K_RAM,
        native: exponents.as_slice().into(),
        final_pc: RAM_START_ADDRESS,
        counts: &counts.integer_counts,
    };
    let pinned = Some((&recipe, &integer));
    let result = ported().with_bigint_schedule(counts, pinned, &key.row);
    rejects(result, "a pinned port schedule");
    #[cfg(feature = "test-utils")]
    {
        let joint = Key::joint();
        let admitted = joint
            .checked()
            .with_key_bigint_schedule(counts, BigintSchedule::Plan, &joint.row)
            .unwrap();
        assert!(admitted.ports_present());
        for e_P in [3, 5] {
            let result = joint.ported(&[(word(MULMOD), e_P)]).with_bigint_schedule(
                counts,
                BigintSchedule::Plan,
                &joint.row,
            );
            rejects(result, "a joint plan with a different record exponent");
        }
    }
    let _ = ported()
        .with_bigint_schedule(counts, BigintSchedule::Plan, &key.row)
        .unwrap();
}

// keep: (e) an oversized live count rejects with a typed header error before any port arithmetic
#[test]
fn an_oversized_live_count_rejects_before_port_placement() {
    let key = Key::new(10);
    let ported = key.ported(&[(word(MULMOD), 1)]);
    let result = catch_unwind(AssertUnwindSafe(|| {
        key.place(ported, &[(MULMOD, u64::MAX)])
    }))
    .expect("an oversized live count panicked port admission");
    let error = result.err();
    assert!(
        matches!(
            error,
            Some(BinaryJoltVerifierError::Descriptor(
                DomainError::Declarations
            ))
        ),
        "expected Descriptor(Declarations) for an oversized live count, got {error:?}"
    );
}

/// Places MULMOD at `live` under `e_P`, or under `m_c + 1` and then replaces
/// the plan with `e_P`, then derives the port geometry.
fn admit(key: &Key, live: u64, e_P: u8, replaced: bool) -> Result<(), BinaryJoltVerifierError> {
    let capacity = live.checked_next_power_of_two().map_or(0, u64::ilog2) as u8;
    let placed_e_P = if replaced { capacity + 1 } else { e_P };
    let checked = try_plan(key.checked(), &[(word(MULMOD), placed_e_P)])?;
    let mut checked = key.place(checked, &[(MULMOD, live)])?;
    if replaced {
        checked = try_plan(checked, &[(word(MULMOD), e_P)])?;
    }
    checked
        .with_xbigint_port_families(Vec::new(), false)
        .map(drop)
}

// keep: (e) port admission returns Ok or a typed error, never a panic, over edge counts and exponents
#[test]
fn port_admission_returns_typed_errors_on_edge_counts_and_exponents() {
    let key = Key::new(10);
    let counts = [
        0,
        1,
        2,
        3,
        5,
        (1 << 18) - 1,
        1 << 18,
        (1 << 18) + 1,
        1 << 31,
        1 << 32,
        1 << 63,
        u64::MAX - 1,
        u64::MAX,
    ];
    for live in counts {
        let m_c = live.checked_next_power_of_two().map_or(0, u64::ilog2) as u8;
        for e_P in [0, 1, 2, m_c, m_c + 1, m_c + 2, 31, 32, 63, 64, 255] {
            for replaced in [false, true] {
                let admitted = catch_unwind(AssertUnwindSafe(|| admit(&key, live, e_P, replaced)));
                assert!(
                    admitted.is_ok(),
                    "port admission panicked at live {live}, e_P {e_P}, replaced {replaced}"
                );
            }
        }
    }
}

// keep: (c) a 32-bit RAM domain places port tiles on the layout's RAM chunks. The admitted block
// caps the RAM exponent at 28, so the test widens the fixture's RAM mask to reach 32.
#[cfg(target_pointer_width = "64")]
#[test]
fn a_32_bit_ram_domain_places_port_tiles() {
    const RAM_WIDTHS: [u32; 8] = [4; 8];
    let key = Key::with_ram(10, 32, 1 << 34);
    let checked = key.place(key.ported(&[(word(MULMOD), 1)]), &[(MULMOD, 1)]);
    let checked = checked.expect("a 32-bit RAM domain failed port placement");
    let ram = checked
        .layout()
        .ram_ra()
        .iter()
        .map(|chunk| u32::from(chunk.bits()));
    assert_eq!(ram.collect::<Vec<_>>(), RAM_WIDTHS);
    let class = classes(&checked).remove(0);
    for base in class.ports().unwrap().bases() {
        assert_eq!(base.pointer().widths(), RAM_WIDTHS);
    }
    let _ = checked
        .with_xbigint_port_families(Vec::new(), false)
        .unwrap();
    assert_eq!(
        Pointer::balanced(32, 8),
        Err(PointerError::TraceExponentTooLarge { log_t: 32 })
    );
    assert_eq!(
        Pointer::from_widths(vec![6, 6, 6, 5, 5, 5]),
        Err(PointerError::Chunks {
            log_t: 33,
            chunks: 6
        })
    );
}

/// `(row, column)` of each block of the three MULMOD RAM bases on ten 2-bit
/// RAM chunks: per chunk a 2-column block, then a 1-column block, one row each.
const RESELECTED_BASES: [[(u64, usize); 20]; 3] = [
    [
        (1019, 128),
        (1022, 160),
        (1020, 128),
        (1022, 224),
        (1021, 128),
        (1023, 160),
        (1022, 128),
        (1023, 224),
        (1023, 128),
        (1014, 176),
        (1014, 192),
        (1014, 208),
        (1015, 192),
        (1014, 240),
        (1016, 192),
        (1015, 144),
        (1017, 192),
        (1015, 176),
        (1018, 192),
        (1015, 208),
    ],
    [
        (1019, 192),
        (1015, 240),
        (1020, 192),
        (1016, 144),
        (1021, 192),
        (1016, 176),
        (1022, 192),
        (1016, 208),
        (1023, 192),
        (1016, 240),
        (1014, 160),
        (1017, 144),
        (1014, 224),
        (1017, 176),
        (1015, 160),
        (1017, 208),
        (1015, 224),
        (1017, 240),
        (1016, 160),
        (1018, 144),
    ],
    [
        (1016, 224),
        (1018, 176),
        (1017, 160),
        (1018, 208),
        (1017, 224),
        (1018, 240),
        (1018, 160),
        (1019, 144),
        (1018, 224),
        (1019, 176),
        (1019, 160),
        (1019, 208),
        (1019, 224),
        (1019, 240),
        (1020, 160),
        (1020, 144),
        (1020, 224),
        (1020, 176),
        (1021, 160),
        (1020, 208),
    ],
];

// keep: (b) live M records reselect the RAM chunks; port bases take the selected widths
#[test]
fn reselected_ram_widths_admit_mixed_m_and_port_tiles() {
    let key = Key::new(10);
    let header = BigintHeader {
        integer_counts: MOpcode::ALL.map(|op| if op == MOpcode::MUL { 768 } else { 0 }),
        ..header(&[(MULMOD, 1)])
    };
    let checked = (key.ported(&[(word(MULMOD), 1)]))
        .with_bigint_counts_with_registration(header, &key.row)
        .unwrap_or_else(|error| {
            panic!("768 MUL and one MULMOD record failed placement: {error:?}")
        });
    let ram: Vec<_> = (checked.layout().ram_ra().iter())
        .map(|chunk| u32::from(chunk.bits()))
        .collect();
    let class = classes(&checked).remove(0);
    let tiles = class.ports().unwrap();
    assert_eq!(ram, [2; 10], "selected RAM widths");
    assert_eq!(checked.families().placement.committed_sheets(), 1);
    for (base, cells) in tiles.bases().iter().zip(RESELECTED_BASES) {
        assert_eq!(base.pointer().widths(), ram);
        let expected =
            (cells.iter().zip([1, 0].iter().cycle())).map(|(&(row, column), &log_columns)| Rect {
                column,
                row,
                log_columns,
                log_rows: 0,
            });
        let placed = base.blocks().iter().map(PointerBlock::rect);
        assert!(placed.eq(expected), "RAM base rectangles");
    }
    let delta = Rect {
        column: 128,
        row: 1012,
        log_columns: 7,
        log_rows: 1,
    };
    assert_eq!(tiles.delta(), delta, "Δ_C rectangle");
    let _ = checked
        .with_xbigint_port_families(Vec::new(), false)
        .unwrap_or_else(|error| panic!("the selected port geometry failed admission: {error:?}"));
}

// keep: (e) a plan replaced after placement must pair with every placed class at its e_P
#[test]
fn replacing_the_plan_after_placement_rejects_the_geometry() {
    let key = Key::new(10);
    let both = [(word(MULMOD), 4), (word(INVMOD), 2)];
    let placed = || {
        key.place(key.ported(&both), &[(MULMOD, 5), (INVMOD, 2)])
            .unwrap()
    };
    let mulmod = plan(placed(), &[(word(MULMOD), 4)]);
    let result = mulmod.with_xbigint_port_families(Vec::new(), false);
    rejects(result, "a replaced plan without INVMOD");
    let wider = plan(placed(), &[(word(MULMOD), 5), (word(INVMOD), 2)]);
    let result = wider.with_xbigint_port_families(Vec::new(), false);
    rejects(result, "a replaced plan with a wider MULMOD e_P");
}
