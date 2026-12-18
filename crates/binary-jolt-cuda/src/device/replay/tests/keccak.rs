use super::super::{Geometry, Launch};
#[cfg(feature = "cuda")]
use crate::device::ffi::binary_jolt_device_trace_expand;
#[cfg(feature = "cuda")]
use crate::device::DeviceTable;
use binary_jolt_arith::decode::{Form, Term};
use binary_jolt_arith::straddle::kind_code;
use binary_jolt_arith::{
    Addon, BitsBuilder, BranchCondition, Bytecode, Configuration, CycleFacts, Layout, Mode, Variant,
};
use binary_jolt_isa::decode_instruction;
use binary_jolt_kernels::source::layout::TraceLayout;
use binary_jolt_prover::test_programs::asm;
use std::collections::BTreeMap;
#[cfg(feature = "cuda")]
use std::ffi::c_void;

#[cfg(not(feature = "cuda"))]
unsafe extern "C" {
    fn binary_jolt_device_trace_host_expand(args: *const Launch, padding: u32);
    fn binary_jolt_device_trace_host_memory(args: *const [u64; 10]);
}

#[cfg(feature = "cuda")]
unsafe extern "C" {
    fn binary_jolt_device_trace_memory(ordinal: u32, stream: u64, args: *const [u64; 10]) -> i32;
}

pub(super) fn run<const N: usize>(
    values: [Vec<u64>; N],
    plan: impl FnOnce([u64; N]) -> (Launch, u64, Vec<[u64; 10]>),
) -> [Vec<u64>; N] {
    #[cfg(feature = "cuda")]
    let (ctx, tables) = {
        use super::Arena;
        let mut arena = Arena::new();
        let ids = values.each_ref().map(|v| arena.slot::<u64>(v.len()));
        let ctx = arena.begin();
        let tables = std::array::from_fn::<_, N, _>(|i| {
            DeviceTable::from_host(&ctx, ids[i], &values[i]).unwrap()
        });
        (ctx, tables)
    };
    #[cfg(feature = "cuda")]
    let ordered = tables.each_ref().map(DeviceTable::ordered_fields);
    #[cfg(feature = "cuda")]
    let p = tables.each_ref().map(|t| t.device_mut().addr() as u64);
    #[cfg(not(feature = "cuda"))]
    let mut values = values;
    #[cfg(not(feature = "cuda"))]
    let p = values.each_mut().map(|v| v.as_mut_ptr() as u64);
    let (mut launch, phases, ram) = plan(p);
    let mode = launch.g.mode;
    for phase in 0..phases {
        launch.g.mode = mode | phase;
        #[cfg(feature = "cuda")]
        ctx.launch("device trace replay", ordered.iter(), |stream| {
            // SAFETY: All replay inputs and outputs stay leased on this stream through readback.
            unsafe {
                binary_jolt_device_trace_expand(
                    0,
                    stream.addr() as u64,
                    (&raw const launch).cast::<c_void>(),
                    0,
                )
            }
        })
        .unwrap();
        #[cfg(not(feature = "cuda"))]
        // SAFETY: The host core runs synchronously over the same disjoint fixture buffers.
        unsafe {
            binary_jolt_device_trace_host_expand(&raw const launch, 0);
        };
    }
    for args in ram {
        #[cfg(feature = "cuda")]
        ctx.launch("device trace RAM deltas", ordered.iter(), |stream| {
            // SAFETY: The RAM and replay tables remain leased and ordered after expansion.
            unsafe { binary_jolt_device_trace_memory(0, stream.addr() as u64, &raw const args) }
        })
        .unwrap();
        #[cfg(not(feature = "cuda"))]
        // SAFETY: RAM covers all fixture addresses and replay is complete.
        unsafe {
            binary_jolt_device_trace_host_memory(&raw const args);
        };
    }
    #[cfg(feature = "cuda")]
    let values = tables.map(|t| t.to_host().unwrap());
    values
}

const META_WORDS: usize = 12;
const FORM_WORDS: usize = 1024;

fn encoded_term(term: Term) -> u64 {
    term.source() as u64
        | (u64::from(term.from()) << 8)
        | (u64::from(term.to()) << 16)
        | (u64::from(term.length()) << 24)
        | (u64::from(term.fill()) << 32)
}

fn intern(form: Form, words: &mut Vec<u64>, forms: &mut BTreeMap<Vec<u64>, usize>) -> usize {
    let encoded = form.iter().copied().map(encoded_term).collect::<Vec<_>>();
    if let Some(&offset) = forms.get(&encoded) {
        return offset;
    }
    let offset = words.len();
    words.push(encoded.len() as u64);
    words.extend_from_slice(&encoded);
    let _ = forms.insert(encoded, offset);
    offset
}

pub(super) fn metadata(bytecode: &Bytecode, raw: &[u32]) -> Vec<u64> {
    let configuration = bytecode.configuration();
    let rows = bytecode.rows();
    let count = rows.len();
    let mut code = vec![0; count * META_WORDS];
    let mut forms = BTreeMap::new();
    for (index, row) in rows.iter().enumerate() {
        assert_eq!(row.pair, matches!(row.mode, Some(Mode::Gf(_))));
        let Some(variant) = row.variant else {
            continue;
        };
        assert!(row.call.is_none());
        let line = variant.line_for(configuration);
        let keys = variant.key_kind();
        let shift = variant.shift();
        let (left, right) = keys.map_or((&[][..], &[][..]), |keys| keys.keys());
        let left = intern(left, &mut code, &mut forms);
        let right = intern(right, &mut code, &mut forms);
        let amount = intern(
            shift.map_or(&[], |shift| shift.amount),
            &mut code,
            &mut forms,
        );
        let branch = match variant.branch() {
            None => 0,
            Some(BranchCondition::Equal) => 1,
            Some(BranchCondition::NotEqual) => 2,
            Some(BranchCondition::Less) => 3,
            Some(BranchCondition::NotLess) => 4,
        };
        let kind = line
            .access
            .and_then(|access| access.kind)
            .and_then(kind_code);
        let crossing = line.crossing_control.map_or(0, |control| {
            control
                .digits()
                .fold(0_u64, |mask, digit| mask | (1 << (digit - 1)))
        });
        let flags = u64::from(line.access.is_some())
            | (crossing << 16)
            | (u64::from(kind.unwrap_or_default()) << 12)
            | (u64::from(variant.is_store()) << 1)
            | (u64::from(matches!(variant, Variant::JALR | Variant::JALR_X0)) << 3)
            | (u64::from(keys.is_some()) << 4)
            | (u64::from(shift.is_some()) << 5)
            | (1 << 7)
            | (u64::from(bytecode.pad_index() == Some(index)) << 8)
            | (row.mode.map_or(0, |mode| match mode {
                Mode::Gf(flavour) => u64::from(flavour) + 1,
                _ => 0,
            }) << 9);
        let meta = code
            .get_mut(index * META_WORDS..(index + 1) * META_WORDS)
            .unwrap();
        meta.copy_from_slice(&[
            row.imm,
            row.fall_through_pc,
            row.pc_plus_imm,
            row.pc,
            flags,
            configuration.selector(variant).unwrap() as u64,
            branch,
            shift.map_or(63, |shift| if shift.kind.is_word() { 31 } else { 63 }),
            left as u64,
            right as u64,
            amount as u64,
            line.access.map_or(0, |access| u64::from(access.width)),
        ]);
    }

    assert!(code.len() <= count * META_WORDS + FORM_WORDS);
    code.resize(count * META_WORDS + FORM_WORDS, 0);
    code.extend(raw.iter().zip(rows).map(|(&word, row)| {
        u64::from(word)
            | (u64::from(row.rs1) << 32)
            | (u64::from(row.rs2) << 38)
            | (u64::from(row.rd) << 44)
    }));
    code.resize(count * (META_WORDS + 1) + FORM_WORDS, 0);
    code
}

// keep: (c) Keccak replay with GF pairs must match the portable oracle on every Bits sheet.
#[test]
#[cfg_attr(
    feature = "cuda",
    ignore = "requires native CUDA; selected by the native inventory"
)]
fn gf_events_expand_to_canonical_replay_and_bits_on_the_device() {
    let configuration = Configuration::RV64I
        .with(Addon::Xgf128)
        .with(Addon::Xkeccak);
    let profile = configuration.source_profile();
    let raw = [
        asm::sll(6, 7, 8),
        asm::blt(7, 8, 4),
        asm::ld(6, 7, 8),
        0xc041_030b,
        asm::jal(0, 0),
    ];
    let source = raw
        .iter()
        .enumerate()
        .map(|(index, &word)| {
            decode_instruction(word, 0x1000 + 4 * index as u64, false, &profile).unwrap()
        })
        .collect::<Vec<_>>();
    let base = Layout::new_with_configuration(12, 12, 0x1_0000, configuration).unwrap();
    for layout in [base.clone(), base.with_read_address_counts(2, 2).unwrap()] {
        let bytecode = Bytecode::preprocess(&source, &layout).unwrap();
        let mut initial_ram = vec![0; 1 << layout.log_K_ram()];
        initial_ram[0] = 0x55;
        let mut ram = initial_ram.clone();
        let mut facts = Vec::new();
        for (index, row) in bytecode.rows().iter().enumerate() {
            let Some(variant) = row.variant else {
                continue;
            };
            let mut fact = CycleFacts {
                bytecode_index: index as u32,
                rs1_value: 0x4000_0000_0000_0035,
                rs2_value: 0xc000_0000_0000_0041,
                rd_pre_value: index as u64,
                rd_post_value: index as u64 + 1,
                next_pc: if row.pair {
                    row.fall_through_pc
                } else {
                    row.pc_plus_imm
                },
                ..CycleFacts::default()
            };
            if variant.access().is_some() {
                fact.rs2_value = layout.lowest_address();
                let relative = layout.lowest_address().wrapping_add(row.imm);
                fact.ram_word_index = relative / 8;
                fact.ram_pre_value = ram[fact.ram_word_index as usize];
                fact.ram_post_value = fact.ram_pre_value;
                if variant.is_store() {
                    fact.ram_post_value ^= 0xa5;
                    ram[fact.ram_word_index as usize] = fact.ram_post_value;
                }
            }
            facts.push(fact);
        }
        let terminal = bytecode
            .index_of_pc(0x1000 + 4 * (raw.len() - 1) as u64)
            .unwrap();
        let padding = CycleFacts {
            bytecode_index: terminal as u32,
            next_pc: bytecode.rows()[terminal].pc,
            ..CycleFacts::default()
        };
        facts.resize(facts.len().next_power_of_two().max(4096), padding);
        let payload = facts
            .iter()
            .flat_map(|fact| {
                [
                    u64::from(fact.bytecode_index),
                    fact.rs1_value,
                    fact.rs2_value,
                    fact.rd_pre_value,
                    fact.rd_post_value,
                    fact.ram_word_index,
                    fact.ram_pre_value,
                    fact.ram_post_value,
                    fact.next_pc,
                    fact.prev_address,
                    fact.prev_ft2,
                ]
            })
            .collect();
        let n = facts.len();
        let lanes = n.div_ceil(1024);
        let [_, _, replay, digits, bits, status, _] = run(
            [
                metadata(&bytecode, &[]),
                payload,
                vec![0; 6 * n],
                vec![0; n],
                vec![0; n * (4 << layout.log_sheets())],
                vec![0; 3 * lanes],
                initial_ram,
            ],
            |[code, payload, replay, digits, bits, status, first]| {
                let mut g = Geometry::from_layout(&layout, bytecode.pc_base(), n as u64).unwrap();
                g.mode = 1 << 63;
                (
                    Launch {
                        code,
                        payload,
                        replay,
                        digits,
                        bits,
                        status,
                        first,
                        rows: n as u64,
                        c: 1024,
                        lanes: lanes as u64,
                        log_base: layout.log_sheets() as u64,
                        logs: 0,
                        capacity: bytecode.rows().len() as u64,
                        g,
                    },
                    3,
                    vec![],
                )
            },
        );
        assert_eq!(status[..lanes], vec![0; lanes]);
        let builder = BitsBuilder::new(&layout, &bytecode).unwrap();
        let columns = TraceLayout::new(&layout);
        let packer = columns.fields().packed::<u64>().unwrap().packer();
        let mut zero = 0x55;
        for (cycle, fact) in facts.iter().enumerate() {
            let variant = bytecode.rows()[fact.bytecode_index as usize]
                .variant
                .unwrap();
            let (_, parts) = builder.bits_row_with_parts(fact, 0).unwrap();
            assert_eq!(
                digits[cycle],
                packer
                    .pack(u64::from(fact.bytecode_index), variant, &parts)
                    .unwrap()
            );
            for sheet in 0..1 << layout.log_sheets() {
                let (expected, _) = builder.bits_row_with_parts(fact, sheet).unwrap();
                let start = 4 * (sheet * facts.len() + cycle);
                assert_eq!(&bits[start..start + 4], &expected);
            }
            let ram_word = if variant.access().is_some() {
                fact.ram_pre_value
            } else {
                zero
            };
            assert_eq!(
                std::array::from_fn::<_, 6, _>(|word| replay[word * facts.len() + cycle]),
                [
                    fact.rs1_value,
                    fact.rs2_value,
                    fact.rd_pre_value,
                    ram_word,
                    fact.next_pc,
                    fact.increment(variant)
                ]
            );
            if variant.is_store() && fact.ram_word_index == 0 {
                zero = fact.ram_post_value;
            }
        }
    }
}
