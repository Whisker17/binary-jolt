//! JSON support for the executable verifier fixture generator.
use super::hex;
use binary_jolt_arith::{BytecodeColumn, Configuration, KindSelector, Layout, SHEET_COLUMNS};
use binary_jolt_prover::{
    commitment::BitsCommitmentProver, plane::BinaryJoltWitness, prover::ProverPreprocessing,
};
use binary_jolt_verifier::{
    commitment::{BitsCommitmentScheme, BitsGeometry},
    grinding::{PhaseTable, PlanEntry, RoundBatch},
    ids::{
        CommittedPolynomial as C, OpeningId, RelationId as R, Router, StaticPolynomial,
        VirtualPolynomial as V,
    },
    statement::CheckedInputs,
    test_utils::dump::{Dump, Key, Value},
    test_utils::rejection::BATCHES,
    whir::{
        params::{LevelKind, OpeningSite, ParameterSet, Queries, TraceContext},
        WhirBits,
    },
};
use jolt_field::F128;
use serde_json::{json, Value as Json};
use std::collections::BTreeSet;

pub fn entries(dump: &Dump) -> Vec<Json> {
    let element = |f: &F128| format!("{:032x}", f.to_raw());
    let fields = |v: &[F128]| v.iter().map(element).collect::<Vec<_>>();
    dump.iter()
        .map(|(k, v)| {
            let value = match v {
                Value::Fields(v) | Value::Challenges(v) => json!(fields(v)),
                Value::Bytes(b) | Value::Squeeze(b) => json!(hex(b)),
                Value::Absorb { bytes, tag } => {
                    json!({"bytes":hex(bytes),"tag":tag.map(|t|format!("{t:?}"))})
                }
                Value::Work { bits, nonce } => json!({"bits":bits,"nonce":nonce}),
                Value::Positions(v) => json!(v),
                Value::Opening { id, value, point } => {
                    json!({"id":id,"value":element(value),"point":fields(point)})
                }
            };
            json!({"stage":k.stage,"name":k.name,"index":k.index,"value":value})
        })
        .collect()
}

/// The public verifier does not have the witness. Supply the fixture inputs separately.
pub fn inputs<S: BitsCommitmentProver>(
    pp: &ProverPreprocessing<S>,
    checked: &CheckedInputs<'_, S>,
    witness: &BinaryJoltWitness,
) -> Json {
    let io = checked.io();
    let words: Vec<_> = io
        .segments
        .iter()
        .flat_map(|s| (s.start_index..).zip(s.words.iter().copied()))
        .collect();
    let cfg = Configuration::RV64I;
    let rows: Vec<_> = pp
        .bytecode()
        .rows()
        .iter()
        .map(|row| {
            let col = |c| row.column_for(c, cfg);
            let digit = |k| row.variant.and_then(|v| cfg.kind_digit(v, k));
            let mask = |k| digit(k).map_or(0u64, |i| 1 << i);
            let flags = u64::from(digit(KindSelector::Branch).is_some())
                | u64::from(digit(KindSelector::Store).is_some()) << 1
                | col(BytecodeColumn::Valid) << 2;
            json!({
                "imm": col(BytecodeColumn::Imm),
                "pc_imm": col(BytecodeColumn::PCPlusImm),
                "variant": col(BytecodeColumn::Variant),
                "shift_kind": mask(KindSelector::Shift),
                "access_kind": mask(KindSelector::Access),
                "key_kind": mask(KindSelector::Key),
                "rs1_ra": col(BytecodeColumn::Rs1Ra),
                "rs2_ra": col(BytecodeColumn::Rs2Ra),
                "rd_wa": col(BytecodeColumn::RdWa),
                "flags": flags,
            })
        })
        .collect();
    json!({
        "bits": witness.bits().as_ref(),
        "rows": rows,
        "initial_ram": pp.initial_ram(checked),
        "io_mask": [io.io_mask_start, io.io_mask_end],
        "val_io": words,
        "input_ram": checked.input_words(),
    })
}

fn opening_ids(layout: &Layout) -> [BTreeSet<OpeningId>; 7] {
    let mut ids: [BTreeSet<_>; 7] = Default::default();
    let mut member = |stage: usize, relation, virtuals: &[V], committed: &[C]| {
        ids[stage].extend(
            virtuals
                .iter()
                .map(|&v| OpeningId::virtual_polynomial(v, relation)),
        );
        ids[stage].extend(committed.iter().map(|&c| OpeningId::committed(c, relation)));
    };
    member(0, R::SpartanOuter, &[V::Az, V::Bz, V::Cz], &[]);
    member(
        1,
        R::RouterShort,
        &[
            Router::Variant,
            Router::Shift,
            Router::Memory,
            Router::Compare,
            Router::Branch,
        ]
        .map(V::RouterFold),
        &[],
    );
    member(
        2,
        R::RouterCycleVariant,
        &[
            V::Rs1Value,
            V::Rs2Value,
            V::RdPreValue,
            V::Imm,
            V::FallThroughPC,
            V::PCPlusImm,
            V::PC,
            V::NextPC,
            V::Variant,
        ],
        &[C::VariantBits],
    );
    member(
        2,
        R::RouterCycleShift,
        &[V::Rs2Value, V::ShiftKind],
        &[C::PosRa0, C::PosRa1],
    );
    member(
        2,
        R::RouterCycleMemory,
        &[V::RamReadValue, V::RdPreValue, V::AccessKind],
        &[C::PosRa0],
    );
    member(
        2,
        R::RouterCycleCompare,
        &[V::Rs1Value, V::Rs2Value, V::Imm, V::KeyKind],
        &[C::PosRa0, C::PosRa1],
    );
    member(
        2,
        R::RouterCycleBranch,
        &[V::FallThroughPC, V::PCPlusImm, V::Branch],
        &[C::ShouldBranch],
    );
    member(
        3,
        R::RegistersReadChecking,
        &[V::Rs1Ra, V::Rs2Ra, V::RdWa, V::RegistersVal],
        &[],
    );
    member(3, R::RamReadChecking, &[V::RamRa, V::RamVal], &[]);
    member(3, R::RamOutputCheck, &[V::RamFinal], &[]);
    member(4, R::ImageInitEval, &[V::RamInitialImage], &[]);
    member(
        4,
        R::RegistersValEvaluation,
        &[V::RdWa, V::Store],
        &[C::Inc],
    );
    member(4, R::RamValEvaluation, &[V::RamRa, V::Store], &[C::Inc]);
    member(5, R::BytecodeReadAddress, &[V::BytecodeAddressClaim], &[]);
    for i in 0..layout.bytecode_ra().len() {
        member(6, R::BytecodeReadCycle, &[V::BytecodeRaChunk(i)], &[]);
    }
    for i in 0..layout.ram_ra().len() {
        member(6, R::RamRaProduct, &[V::RamRaChunk(i)], &[]);
    }
    for i in 0..layout.certified_chunks().count() {
        member(
            6,
            R::ChunkMirror,
            &[V::MirrorChunk(i), V::MirrorFlip(i)],
            &[],
        );
    }
    ids[5].extend((0..SHEET_COLUMNS).map(|i| {
        OpeningId::static_polynomial(StaticPolynomial::BytecodeColumn(i), R::BytecodeReadAddress)
    }));
    ids[6].extend(
        (0..layout.columns()).map(|i| OpeningId::committed(C::Column(i), R::BitsReduction)),
    );
    ids
}

pub fn check_keys<S: BitsCommitmentProver>(dump: &Dump, checked: &CheckedInputs<'_, S>) {
    let mut expected = BTreeSet::new();
    let mut add = |stage, names: &'static str, count| {
        for name in names.split_whitespace() {
            expected.extend((0..count).map(|index| Key { stage, name, index }));
        }
    };
    add("commit", "commitment instance session", 1);
    add("open", "trace.column trace.row", 1);
    if S::BACKEND_ID == WhirBits::BACKEND_ID {
        let set = checked
            .preprocessing()
            .admission()
            .selected_row()
            .fields()
            .parameter_set;
        let schedule = TraceContext::new(
            BitsGeometry {
                log_rows: checked.log_T(),
            },
            ParameterSet::trace(set.try_into().unwrap()).unwrap(),
        )
        .unwrap()
        .into_schedule();
        let levels = schedule.levels();
        let n = levels.len();
        let johnson = levels
            .iter()
            .filter(|l| l.kind == LevelKind::Johnson)
            .count();
        let folds = levels.iter().map(|l| l.k).sum();
        let pow = schedule
            .grind_sites(true, None)
            .filter(|site| matches!(site, OpeningSite::Grind { bits: Some(_), .. }))
            .count();
        let mut draws = 2 + schedule.res() + n - 1 + johnson;
        for (i, l) in levels.iter().enumerate() {
            draws +=
                l.k * (1 + usize::from(l.kind == LevelKind::Johnson)) + schedule.samples_after(i);
            if let Queries::Count(q) = l.queries {
                draws += (q as usize).div_ceil(4);
            }
        }
        add("commit", "draw", schedule.commit_samples());
        add(
            "commit",
            "whir.ood",
            usize::from(schedule.commit_samples() != 0),
        );
        add("open", "pow nonce squeeze", pow);
        add("open", "draw", draws);
        add("open", "whir.alpha whir.level0 whir.final whir.closing", 1);
        add(
            "open",
            "whir.gamma whir.batched whir.positions whir.folded whir.leaves whir.siblings",
            n,
        );
        add("open", "whir.root whir.lambda", n - 1);
        add(
            "open",
            "whir.ood",
            (0..n).filter(|&i| schedule.samples_after(i) > 0).count(),
        );
        add("open", "whir.overflow", johnson);
        add("open", "whir.round whir.fold", folds);
        add(
            "open",
            "whir.closing.round whir.closing.challenge",
            schedule.res(),
        );
    } else {
        add("open", "draw", 1);
    }
    let plan = PhaseTable::for_checked(checked).unwrap();
    let geometry = [
        (RoundBatch::Outer, 1, 3, 2, "tau rho_1 r_1"),
        (RoundBatch::Slots, 1, 5, 3, "lane_a lane_b x"),
        (RoundBatch::Cycles, 5, 18, 5, "r_3"),
        (
            RoundBatch::Read,
            3,
            7,
            8,
            "a_ram a_reg final_point gamma.protect gamma.read p r_4 tau.out",
        ),
        (RoundBatch::Value, 2, 4, 4, "gamma.ram_val r_5"),
        (
            RoundBatch::Bytecode,
            1,
            1,
            18,
            "a_bc gamma.bytecode bytecode_folds",
        ),
        (
            RoundBatch::Reduction,
            4,
            checked.layout().columns(),
            11 + checked.layout().certified_chunks().count(),
            "delta gamma.ram_ra mu r_6",
        ),
    ];
    for ((stage, (batch, members, claimed, draws, names)), ids) in BATCHES
        .into_iter()
        .zip(geometry)
        .zip(opening_ids(checked.layout()))
    {
        let rounds: usize = plan
            .entries()
            .iter()
            .filter_map(|entry| match entry {
                PlanEntry::Rounds {
                    batch: b, count, ..
                } if *b == batch => Some(count),
                _ => None,
            })
            .sum();
        add(stage, names, 1);
        add(stage, "claim.final point", 1);
        add(stage, "claim.expected", 1);
        add(stage, "claim.input claim.output", members);
        add(stage, "claimed", claimed);
        add(stage, "round", rounds);
        add(stage, "draw", rounds + draws);
        add(
            stage,
            "nonce squeeze",
            rounds + usize::from(matches!(batch, RoundBatch::Outer | RoundBatch::Read)),
        );
        add(
            stage,
            "pow",
            rounds
                + match batch {
                    RoundBatch::Outer => 1,
                    RoundBatch::Read => 2,
                    _ => 0,
                },
        );
        add(stage, "opening", ids.len());
        let actual = dump
            .iter()
            .filter_map(|(k, v)| match v {
                Value::Opening { id, .. } if k.stage == stage => Some(*id),
                _ => None,
            })
            .collect::<BTreeSet<_>>();
        assert_eq!(actual, ids, "{stage}");
    }
    let keys = dump.iter().map(|(k, _)| *k).collect::<BTreeSet<_>>();
    assert_eq!(keys.len(), dump.len());
    let difference = keys.symmetric_difference(&expected).collect::<Vec<_>>();
    assert!(difference.is_empty(), "{difference:?}");
    for (_, value) in dump {
        if let Value::Positions(indices) = value {
            assert!(indices.windows(2).all(|pair| pair[0] < pair[1]));
        }
    }
}
