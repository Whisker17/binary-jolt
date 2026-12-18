use super::*;
use crate::bitz::bridge::ports::PortView;
use crate::stages::link::pointer::{MirrorCoefficients, PointerLayout};
use crate::stages::memory::read::RamPortPlan;
use binary_jolt_arith::keccak::KeccakPartition;
use binary_jolt_arith::{
    Addon, Configuration, Layout, LoweringInstruction, MemoryFamily, PortBytecode, PortFixture,
};
use binary_jolt_isa::{BigintFlavour, BigintOperation, KeccakCall, PortCall};
use common::constants::RAM_START_ADDRESS;
use jolt_field::F128;
use std::cell::OnceCell;

mod endpoint;

pub(crate) fn random_fields(mut state: u128) -> impl Iterator<Item = F128> {
    std::iter::from_fn(move || {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        Some(F128::from_raw(state))
    })
}

pub(crate) fn mulmod() -> PortCall {
    PortCall::Bigint(BigintFlavour::from_slot(0, false).unwrap())
}

const KECCAK: [KeccakCall; 4] = [
    KeccakCall::KeccakF,
    KeccakCall::KeccakFXor,
    KeccakCall::Sha3_256_64,
    KeccakCall::Keccak256_64,
];

/// The reference base: five radix-16 affine digits over a 20-bit RAM.
pub(crate) fn reference_base() -> PointerLayout {
    PointerLayout::affine_digits([4; 5].into_iter()).unwrap()
}

/// Consecutive blocks of `sizes` over `columns`, the last taking the rest.
fn blocks(first: usize, sizes: &[usize], columns: usize) -> Vec<PointerSegment> {
    let mut start = 0;
    let mut blocks = Vec::new();
    for size in sizes.iter().copied().chain([columns]) {
        let end = (start + size).min(columns);
        if start < end {
            blocks.push(PointerSegment {
                segment: first + blocks.len(),
                columns: start..end,
            });
        }
        start = end;
    }
    blocks
}

/// A pointer committed at its layout's own columns, split into `blocks`.
pub(crate) fn at_layout(layout: &PointerLayout, blocks: Vec<PointerSegment>) -> PointerSegments {
    let chunks = layout
        .chunks()
        .iter()
        .map(|chunk| chunk.columns.clone())
        .collect();
    PointerSegments { chunks, blocks }
}

/// A `MULMOD` class: three four-word ports over `base`, `L = 0x7FFF_8000`,
/// with each base's indicators split into blocks of `sizes`.
pub(crate) fn mulmod_family(base: PointerLayout, sizes: &[usize]) -> PortFamily {
    let lowering = FamilyLowering::new(&[mulmod()]).unwrap();
    let cycle = PointerLayout::new(10).unwrap();
    let per_port = sizes.len() + 1;
    let bases = (0..3)
        .map(|port| {
            at_layout(
                &base,
                blocks(2 + per_port * port, sizes, base.aux_columns()),
            )
        })
        .collect();
    let segments = PortSegments {
        words: vec![(
            WordSource::Increment(2),
            WordSegment {
                segment: 0,
                first_lane: 0,
                lane_bits: 2,
            },
        )],
        flags: None,
        cycle: at_layout(&cycle, blocks(1, &[], cycle.aux_columns())),
        bases,
    };
    let ram = Layout::new(1, base.bits(), 0x7fff_8000).unwrap();
    let tiles = Selector::Tiles(TileTable::one_class(0, 5, 3).unwrap());
    PortFamily::new(lowering, 3, tiles, cycle, vec![base; 3], ram, segments).unwrap()
}

// keep: (a) admission requires exactly one block per committed indicator even with sparse, unordered spans
#[test]
fn port_family_requires_each_indicator_to_have_one_block() {
    let mut family = mulmod_family(
        PointerLayout::affine_digits([2, 2].into_iter()).unwrap(),
        &[],
    );
    family.segments.bases[0] = PointerSegments {
        chunks: vec![8..11, 3..6],
        blocks: [9..11, 5..9, 0..5, 12..16, 13..15, 6..7]
            .into_iter()
            .enumerate()
            .map(|(segment, columns)| PointerSegment {
                segment: segment + 10,
                columns,
            })
            .collect(),
    };
    assert_eq!(family.check(), Ok(()));
    let rejected = Err(PortError::Geometry(
        "each indicator column lies in exactly one segment",
    ));
    for changed_span in [5..8, 4..9, 5..usize::MAX] {
        let mut invalid = family.clone();
        invalid.segments.bases[0].blocks[1].columns = changed_span;
        assert_eq!(invalid.check(), rejected);
    }
    let mut overlapping_chunks = family.clone();
    overlapping_chunks.segments.bases[0].chunks[0] = 3..6;
    assert_eq!(overlapping_chunks.check(), rejected);

    let blocks = &mut family.segments.bases[0].blocks;
    blocks.retain(|block| block.columns.start < 12);
    blocks[0].columns = 9..10;
    assert_eq!(family.check(), rejected);
}

/// One Keccak port partition over a six-bit cycle and a 256-word RAM.
pub(crate) fn keccak_family(calls: &[KeccakCall]) -> PortFamily {
    let partition = KeccakPartition::of(calls[0]);
    let calls: Vec<_> = calls.iter().copied().map(PortCall::Keccak).collect();
    let lowering = FamilyLowering::new(&calls).unwrap();
    let base = PointerLayout::affine(8, 2).unwrap();
    let cycle = PointerLayout::new(6).unwrap();
    let ports = lowering.ports();
    let (writer, _) = partition.writer().unwrap();
    let segments = PortSegments {
        words: vec![(
            WordSource::Increment(writer),
            WordSegment {
                segment: 0,
                first_lane: 0,
                lane_bits: lowering.lane_bits(),
            },
        )],
        flags: Some(1),
        cycle: at_layout(&cycle, blocks(2, &[], cycle.aux_columns())),
        bases: (0..ports)
            .map(|port| at_layout(&base, blocks(3 + port, &[], base.aux_columns())))
            .collect(),
    };
    let ram = Layout::new(1, 8, 0x7fff_8000).unwrap();
    PortFamily::new(
        lowering,
        3,
        Selector::Flags,
        cycle,
        vec![base; ports],
        ram,
        segments,
    )
    .unwrap()
}

pub(crate) fn random_points(family: &PortFamily, seed: u128) -> PortPoints {
    let mut random = random_fields(seed);
    let mut take = |n| random.by_ref().take(n).collect::<Vec<_>>();
    PortPoints {
        straddle: None,
        a_ram: take(family.ram.log_K_ram()),
        r_bit: take(6),
        r_4: take(family.cycle.bits()),
        r_5: take(family.cycle.bits()),
        r_3: None,
    }
}

pub(crate) fn mirrors(family: &PortFamily, seed: u128) -> Vec<Vec<MirrorCoefficients>> {
    let mut random = random_fields(seed);
    family
        .bases
        .iter()
        .map(|base| {
            let draws = random
                .by_ref()
                .take(MirrorCoefficients::draws(base))
                .collect::<Vec<_>>();
            MirrorCoefficients::split(base, &draws).unwrap()
        })
        .collect()
}

// keep: (c) the shared lowering reproduces the Keccak and Xbigint port direction tables
#[test]
fn port_directions_match_the_family_tables() {
    let lowered = |flavour: &FlavourLowering| -> Vec<_> {
        (flavour.ports.iter())
            .map(|port| (port.direction(), port.old_word(), port.increment))
            .collect()
    };
    let read = (Direction::Read, Some(OldWord::RouteInput), None);
    let write = (
        Direction::Write,
        Some(OldWord::RouteOutput),
        Some(Increment::Stored),
    );
    for flavour in BigintFlavour::all() {
        let lowering = FamilyLowering::new(&[PortCall::Bigint(flavour)]).unwrap();
        let expected = match flavour.operation() {
            BigintOperation::MulMod => vec![read, read, write],
            BigintOperation::InvMod => vec![read, write],
        };
        assert_eq!(lowering.flavours().len(), 1);
        assert_eq!(lowered(&lowering.flavours()[0]), expected, "{flavour:?}");
    }
    let state = (
        Direction::ReadWrite,
        Some(OldWord::RouteInput),
        Some(Increment::Stored),
    );
    let unused = (Direction::None, None, None);
    let tables = [
        vec![state, unused],
        vec![state, read],
        vec![read, read, write],
        vec![read, read, write],
    ];
    for (expected, call) in tables.into_iter().zip(KECCAK.map(PortCall::Keccak)) {
        let lowering = FamilyLowering::new(&[call]).unwrap();
        assert_eq!(lowering.flavours().len(), 2);
        let active: Vec<_> = lowering.active_flavours().collect();
        assert_eq!(active.len(), 1);
        let flavour = &lowering.flavours()[active[0]];
        assert_eq!(flavour.call, call);
        assert_eq!(lowered(flavour), expected, "{call:?}");
    }
    let xor = FamilyLowering::new(&[PortCall::Keccak(KeccakCall::KeccakFXor)]).unwrap();
    let state = &xor.flavours()[1].ports[0];
    assert_eq!(state.old_word(), Some(OldWord::RouteInput));
    assert_eq!(
        state.increment_forms(0),
        [WordForm {
            source: WordSource::Increment(0),
            first: 0,
            words: 25,
        }]
    );
}

/// The RAM port plan of a bytecode calling `calls`, with `e_P = 3` per family.
fn plan(calls: &[PortCall]) -> RamPortPlan {
    let configuration = Configuration::RV64I
        .with(Addon::Xkeccak)
        .with(Addon::Xbigint);
    let fixture = PortFixture::new(configuration).unwrap();
    let layout = Layout::new_with_configuration(4, 5, RAM_START_ADDRESS, configuration).unwrap();
    let rows: Vec<_> = (calls.iter().zip(0..))
        .map(|(call, pc)| {
            let (family, flavour) = match call {
                PortCall::Keccak(call) => {
                    (MemoryFamily::Keccak, u8::try_from(call.index()).unwrap())
                }
                PortCall::Bigint(flavour) => (MemoryFamily::Bigint, flavour.index()),
            };
            LoweringInstruction::Call {
                pc: RAM_START_ADDRESS + 4 * pc,
                family,
                flavour,
            }
        })
        .collect();
    let bytecode = PortBytecode::preprocess_descriptors(&rows, &layout, fixture).unwrap();
    let mut exponents: Vec<_> = calls
        .iter()
        .map(|&call| (RamPortPlan::family(call), 3))
        .collect();
    exponents.dedup();
    RamPortPlan::of_bytecode(&bytecode, &exponents).unwrap()
}

// keep: (a) the RAM port plan's virtual reads and writes come from the shared lowering
#[test]
fn ram_port_plan_reads_the_shared_lowering() {
    let invmod = PortCall::Bigint(BigintFlavour::from_slot(0, true).unwrap());
    let mut calls = KECCAK.map(PortCall::Keccak).to_vec();
    calls.extend([mulmod(), invmod]);
    let plan = plan(&calls);
    let families: Vec<_> = (plan.families().iter())
        .map(|family| (family.id, family.reads_virtually(), family.writes))
        .collect();
    let [short, sponge] = KeccakPartition::ALL.map(RamPortPlan::keccak_family);
    let classes = [RamPortPlan::family(mulmod()), RamPortPlan::family(invmod)];
    assert_ne!(classes[0], classes[1]);
    assert_eq!(
        families,
        [
            (short, true, true),
            (sponge, true, true),
            (classes[0], true, true),
            (classes[1], true, true),
        ]
    );
}

// keep: (a) an XOR-only key keeps the fixed descriptor: flag slot 1 of 2, two bases, and virtual side inputs
#[test]
fn single_flavour_keccak_key_uses_the_fixed_record_layout() {
    let xor = KeccakCall::KeccakFXor;
    let plan = plan(&[PortCall::Keccak(xor)]);
    assert!(plan.families()[0].reads_virtually());
    let family = keccak_family(&[xor]);
    assert_eq!(family.lowering.flavours().len(), 2);
    assert_eq!(family.lowering.flavours()[1].call, PortCall::Keccak(xor));
    assert_eq!(family.lowering.active_flavours().collect::<Vec<_>>(), [1]);
    assert_eq!((family.bases.len(), family.lowering.ports()), (2, 2));
    let points = random_points(&family, 0x51);
    let lane: Vec<_> = random_fields(0x52).take(family.lane_bits()).collect();
    let mirror = mirrors(&family, 0x53);
    let reads = PortReads::compile(&family, &points, &lane, Some(&mirror)).unwrap();
    let tau: Vec<_> = random_fields(0x54).take(family.records).collect();
    let flags = |member: &PortMember| -> Vec<_> {
        let flags = member.opened().filter_map(|key| {
            let Functional::Flag(flag) = key else {
                return None;
            };
            Some(flag)
        });
        flags.collect()
    };
    let access = family.access(&reads, F128::from_raw(5)).unwrap();
    assert_eq!(flags(&access), [1]);
    let one_hot = family.one_hot(&reads, &tau).unwrap();
    assert_eq!(flags(&one_hot), [1]);
    for chunk in 0..family.bases[1].chunks().len() {
        let mirror = Functional::Mirror { port: 1, chunk };
        assert!(one_hot.opened().any(|key| key == mirror));
    }
    assert!(one_hot
        .opened()
        .any(|key| matches!(key, Functional::Padding { port: 1, .. })));
    let fields = family.fields(&reads).unwrap();
    let sent: Vec<_> = fields.iter().map(|keys| keys[0]).collect();
    assert!(sent.contains(&Functional::Flag(1)));
    assert!(!sent
        .iter()
        .any(|key| matches!(key, Functional::Flag(flag) if *flag != 1)));
    assert_eq!(
        family.endpoint(&reads, &points, &lane).unwrap().len(),
        fields.len()
    );
}

// keep: (c) a one-class tile column is the live-prefix extension and its joint column the weighted prefix
#[test]
fn one_class_tile_columns_match_prefix_mass() {
    use super::check::MemberEnds;
    use crate::bitz::bridge::weights::{prefix_mass, weighted_prefix_mass};
    let mut random = random_fields(0x711e);
    let columns = [
        PortColumn::Tile { class: 4 },
        PortColumn::JointTile { class: 4 },
    ];
    let unused = |_| Err(PortError::Geometry("no committed read"));
    let pushed = |_: usize, _: PortView, _: &[F128]| Err(PortError::Geometry("no pushed weight"));
    assert!(TileTable::with_capacity(4, 0, 0).is_err());
    for capacity in [1u32, 13, 28, 64, 511] {
        assert!(TileTable::with_capacity(4, capacity + 1, capacity).is_err());
        let log = (capacity - 1).bit_width() as usize;
        for live in 0..=capacity {
            let table = TileTable::with_capacity(4, live, capacity).unwrap();
            assert_eq!(table.records(), log);
            let selector = Selector::Tiles(table);
            for _ in 0..4 {
                let u: Vec<F128> = random.by_ref().take(log).collect();
                let point: Vec<F128> = random.by_ref().take(log).collect();
                let ends = MemberEnds {
                    trace: None,
                    slots: 0,
                    selector: &selector,
                    member: &u,
                    point: &point,
                };
                let live = live as usize;
                assert_eq!(
                    ends.column_values(&columns, unused, &pushed, (&OnceCell::new(), None))
                        .unwrap(),
                    [
                        prefix_mass(&point, live).unwrap(),
                        weighted_prefix_mass(&u, &point, live).unwrap()
                    ]
                );
            }
        }
    }
}
