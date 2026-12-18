use binary_jolt_arith::{
    straddle::{Family, Pair},
    AccessKind, BaseWords, BitsBuilder, LaneBlock, Layout, TraceExponent, Words,
};
use binary_jolt_verifier::{
    ids::Router,
    public::routes::{source_list, RouteEntry, RouteTensors, SourceWord},
};

use super::{
    asm,
    continuation::production_chunks,
    fixture::{pairs, prologue, setup, sweep, Program, Run, HEAP, M, RD_PRE},
};

fn pair(kind: AccessKind, offset: u8) -> Pair {
    Pair { kind, offset }
}

fn run(pairs: &[Pair]) -> (Program, Run) {
    let program = Program::new(&sweep(pairs.iter().copied()));
    let run = program.run(TraceExponent::literal::<9>());
    (program, run)
}

// keep: (c) fused load results against byte-level little-endian literals
#[test]
fn fused_load_results_match_the_byte_oracle() {
    let cases = [
        (pair(AccessKind::LD, 7), 0xeedd_ccbb_aa99_8888),
        (pair(AccessKind::LH, 7), 0xffff_ffff_ffff_8888),
        (pair(AccessKind::LHU, 7), 0x8888),
        (pair(AccessKind::LW, 5), 0xffff_ffff_8888_7766),
        (pair(AccessKind::LWU, 5), 0x8888_7766),
    ];
    let (program, run) = run(&cases.map(|(pair, _)| pair));
    assert_eq!(run.straddles.len(), cases.len());
    for ((pair, result), straddle) in cases.iter().zip(&run.straddles) {
        let fact = run.execution.facts[straddle.cycle];
        let pc = program.bytecode.rows()[fact.bytecode_index as usize].pc;
        assert_eq!(straddle.pair, *pair);
        assert_eq!(fact.rd_post_value, *result, "{pair:?}");
        assert_eq!(fact.next_pc, pc + 4);
        assert_eq!(straddle.words.pre_words, M);
        assert_eq!(straddle.words.xor_deltas, None);
    }
}

// keep: (c) fused store deltas against byte-level little-endian literals
#[test]
fn fused_store_deltas_match_the_byte_oracle() {
    let cases = [
        (
            pair(AccessKind::SD, 7),
            [0x6700_0000_0000_0000, 0x00ef_fe89_dc23_3245],
            Some([0xef77_6655_4433_2211, 0xff01_2345_6789_abcd]),
        ),
        (pair(AccessKind::SH, 7), [0x6700_0000_0000_0000, 0x45], None),
        (
            pair(AccessKind::SW, 5),
            [0x23ba_8900_0000_0000, 0x1],
            Some([0xabcd_ef55_4433_2211, 0xffee_ddcc_bbaa_9989]),
        ),
        (
            pair(AccessKind::SD, 1),
            [0xab32_01dc_effe_cd00, 0x89],
            Some([0x2345_6789_abcd_ef11, 0xffee_ddcc_bbaa_9901]),
        ),
    ];
    let (_, run) = run(&cases.map(|(pair, ..)| pair));
    assert_eq!(run.straddles.len(), cases.len());
    for ((pair, deltas, post), straddle) in cases.iter().zip(&run.straddles) {
        let fact = run.execution.facts[straddle.cycle];
        assert_eq!((fact.ram_pre_value, fact.ram_post_value), (M[0], M[0]));
        assert_eq!(straddle.pair, *pair);
        assert_eq!(straddle.words.pre_words, M);
        let written = straddle.words.xor_deltas.as_deref().unwrap();
        assert_eq!(written, deltas, "{pair:?}");
        if let Some(post) = post {
            assert_eq!([M[0] ^ written[0], M[1] ^ written[1]], *post);
        }
    }
}

// keep: (c) a fused load to x0 against the byte oracle: both words, no result
#[test]
fn fused_load_to_x0_reads_both_words_and_writes_nothing() {
    let cases = [pair(AccessKind::LOAD8_X0, 7), pair(AccessKind::LOAD4_X0, 5)];
    let (_, run) = run(&cases);
    assert_eq!(run.straddles.len(), cases.len());
    for (pair, straddle) in cases.iter().zip(&run.straddles) {
        assert_eq!(straddle.pair, *pair);
        assert_eq!(run.execution.facts[straddle.cycle].rd_post_value, 0);
        assert_eq!(straddle.words.pre_words, M);
        assert_eq!(straddle.words.xor_deltas, None);
    }
}

// keep: (b) a load whose destination is its base addresses with the old base
#[test]
fn fused_rd_equals_base_uses_the_pre_cycle_base() {
    let mut words = prologue();
    words.extend(setup(7));
    words.push(asm::ld(2, 2, 7));
    let program = Program::new(&words);
    let run = program.run(TraceExponent::literal::<9>());
    let [straddle] = run.straddles.as_slice() else {
        panic!("expected one straddle");
    };
    let heap = program.entry + HEAP;
    let fact = run.execution.facts[straddle.cycle];
    assert_eq!(straddle.words.first_address, heap);
    assert_eq!(fact.rd_pre_value, heap);
    assert_eq!(fact.rd_post_value, 0xeedd_ccbb_aa99_8888);
}

// keep: (c) accesses inside one word stay native with no event
#[test]
fn contained_misaligned_access_has_no_event() {
    let mut words = prologue();
    for (offset, word) in [(2, asm::lw(1, 2, 7)), (0, asm::ld(1, 2, 7))] {
        words.extend(setup(offset));
        words.push(word);
    }
    let program = Program::new(&words);
    let run = program.run(TraceExponent::literal::<9>());
    assert_eq!(run.straddles, Vec::new());
    assert_eq!(run.execution.source_rows, words.len());
    let tail = &run.execution.facts[words.len() - 6..words.len()];
    assert_eq!(tail[0].rd_post_value, 0x6655_4433);
    assert_eq!(tail[5].rd_post_value, M[0]);
}

// keep: (c) fused adapter facts satisfy the native rows on every straddling pair
#[test]
fn fused_adapter_facts_leave_only_the_straddle_bit_on_all_37_pairs() {
    let all: Vec<_> = pairs().collect();
    let (_, chunks) = production_chunks(TraceExponent::literal::<9>(), |_| {
        sweep(all.iter().copied())
    });
    assert_eq!(chunks.len(), 1);
    let (program, run) = run(&all);
    let bytecode = program.bytecode.bytecode();
    let layout = Layout::new_with_configuration(
        bytecode.log_K(),
        usize::from(run.execution.log_K_ram),
        program.lowest,
        bytecode.configuration(),
    )
    .unwrap();
    let builder = BitsBuilder::new(&layout, bytecode).unwrap();
    let variant_routes = RouteTensors::lane(&layout, false)
        .unwrap()
        .entries(Router::Variant)
        .unwrap();
    let inc_bit = 64
        * source_list(Router::Variant, &layout, false)
            .word_index(SourceWord::Inc)
            .unwrap();
    assert_eq!(run.straddles.len(), 37);
    for straddle in &run.straddles {
        let pair = straddle.pair;
        let facts = run.execution.facts[straddle.cycle];
        let row = bytecode.rows()[facts.bytecode_index as usize];
        let bits = builder.bits_row(&facts).unwrap();
        let inc = layout.inc(&bits);
        if pair.kind.is_store() {
            assert_eq!(inc, 0, "{pair:?}");
        } else if row.rd == 0 {
            assert_eq!((facts.rd_post_value, inc), (0, 0), "{pair:?}");
        } else {
            assert_eq!(facts.rd_pre_value, RD_PRE);
            assert_eq!(inc, RD_PRE ^ facts.rd_post_value, "{pair:?}");
        }
        let words = Words::compute(&layout, &row, &BaseWords::from_facts(&facts), &bits);
        assert_eq!(
            [
                words.rd_residual,
                words.ram_residual,
                words.next_pc_residual,
                words.control_residual
            ],
            [0, 0, 0, 1 << 3],
            "{pair:?}"
        );
        if pair.kind.is_store() {
            let mut changed = bits;
            changed[0] ^= 1;
            let selector = bytecode
                .configuration()
                .selector(row.variant.unwrap())
                .unwrap();
            assert!(variant_routes.contains(&RouteEntry {
                column: LaneBlock::RamResidual.start(),
                source: inc_bit,
                selector,
            }));
            assert_eq!(
                Words::compute(&layout, &row, &BaseWords::from_facts(&facts), &changed)
                    .ram_residual,
                1,
                "{pair:?}"
            );
        }
    }
}

// keep: (a) the port trace emits one fact and one event per straddle
#[test]
fn fused_fact_count_equals_source_rows() {
    let all: Vec<_> = pairs().collect();
    let (program, run) = run(&all);
    assert_eq!(run.execution.source_rows, program.words.len() - 1);
    assert_eq!(run.execution.slow_path_cycles, 0);
    let families = |family: Family| {
        run.straddles
            .iter()
            .filter(|straddle| family.pairs().contains(&straddle.pair))
            .count()
    };
    assert_eq!(run.straddles.len(), 37);
    assert_eq!(
        [
            families(Family::StraddleLoad),
            families(Family::StraddleStore)
        ],
        [26, 11]
    );
}
