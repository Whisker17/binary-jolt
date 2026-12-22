#![expect(
    clippy::unwrap_used,
    clippy::indexing_slicing,
    reason = "acceptance tests inspect fixed sheet and column positions"
)]

use binary_jolt_arith::integer::MOpcode;
use binary_jolt_arith::lanes::LaneLayout;
use binary_jolt_arith::{
    Addon, Bytecode, BytecodeRow, Codec, CodecError, Configuration, KeccakCall, LaneTag, Layout,
    Mode, Variant,
};
use binary_jolt_isa::decode_instruction;

// keep: (d) configured row widths and all-on bytecode lane offsets
#[test]
fn every_configuration_has_the_script_lane_and_semantic_sizes() {
    for (index, configuration) in Configuration::ALL.into_iter().enumerate() {
        let (live, semantic) = match index {
            0 | 2 => (207, 417),
            1 | 3..=7 => (208, 417),
            16..=23 => (209, 418),
            _ => (210, 419),
        };
        let lanes = LaneLayout::new(configuration);
        assert_eq!(lanes.used(), live, "{configuration}");
        assert_eq!(configuration.live_lanes(), live, "{configuration}");
        assert_eq!(
            configuration.bytecode_row_bits(),
            semantic,
            "{configuration}"
        );
    }
    assert_eq!(Configuration::ALL.len(), 32);
    let all = LaneLayout::new(Configuration::ALL_ON);
    assert_eq!(all.variant, 0..46);
    assert_eq!(all.rs1, 46..77);
    assert_eq!(all.rs2, 77..108);
    assert_eq!(all.rd, 108..139);
    assert_eq!(all.imm_low, 139..171);
    assert_eq!(all.pc_plus_imm_low, 173..205);
    assert_eq!(all.pc_plus_imm_high, 205..208);
    assert_eq!(all.exit, 208..209);
    assert_eq!(all.pair, 209..210);
}

// keep: (d) configured Bigint port lanes: only the ADVICE selector and Exit
#[test]
fn bigint_profiles_add_only_the_advice_and_exit_lanes() {
    let base = Configuration::RV64I;
    let gf = base.with(Addon::Xgf128);
    for (configuration, lanes) in [(gf, 210), (gf.with(Addon::Zicclsm), 210)] {
        assert!(configuration.ap());
        let layout = LaneLayout::new(configuration);
        assert_eq!(layout.exit.len(), 1);
        assert_eq!(layout.used(), lanes);
    }

    for old in Configuration::ALL {
        let new = old.with(Addon::Xbigint);
        let extra = usize::from(!old.adv()) + usize::from(!old.ap());
        assert_eq!(new.live_lanes(), old.live_lanes() + extra);
        assert_eq!(new.max_log_bytecode(), 28);
        let layout = LaneLayout::new(new);
        assert_eq!(layout.used(), new.live_lanes());
        assert_eq!(new.consumer_tags(), old.consumer_tags() + extra);
    }
}

// keep: (e) codec rejects invalid exit, expansion-row, advice and tag fields
#[test]
fn codec_rejects_exit_expansion_advice_and_tag_violations() {
    let codec = Codec::for_configuration(Configuration::ALL_ON, 0, 0);
    for variant in [
        Variant::JAL,
        Variant::JALR,
        Variant::AUIPC,
        Variant::BEQ,
        Variant::LH,
    ] {
        let row = BytecodeRow {
            variant: Some(variant),
            exit: true,
            ..BytecodeRow::default()
        };
        assert_eq!(codec.encode(&row), Err(CodecError::ExitLine));
    }
    for variant in [Variant::JAL_X0, Variant::BEQ, Variant::LH] {
        let row = BytecodeRow {
            variant: Some(variant),
            pc: 1,
            ..BytecodeRow::default()
        };
        assert_eq!(codec.encode(&row), Err(CodecError::ExpansionLine));
    }
    for (variant, mode, imm) in [
        (Variant::ADD, Some(Mode::Mul(MOpcode::MUL)), 0),
        (Variant::NOOP, Some(Mode::Mul(MOpcode::DIV)), 4),
        (Variant::ADVICE, None, 0),
        (Variant::ADVICE, Some(Mode::Cl(3)), 16),
        (Variant::ADVICE, Some(Mode::Mul(MOpcode::MULH)), 0),
        (Variant::ADVICE, Some(Mode::Gf(0)), 7),
        (Variant::ADVICE, Some(Mode::Gf(1)), 263),
    ] {
        let row = BytecodeRow {
            variant: Some(variant),
            mode,
            imm,
            ..BytecodeRow::default()
        };
        assert_eq!(codec.encode(&row), Err(CodecError::AdviceCode));
    }
    let row = BytecodeRow {
        variant: Some(Variant::ADD),
        tag: Some(LaneTag { family: 2, tag: 1 }),
        ..BytecodeRow::default()
    };
    assert_eq!(codec.encode(&row), Err(CodecError::LaneTag));
    for mode in [Mode::Mul(MOpcode::MUL), Mode::Cl(0), Mode::Gf(0)] {
        let configuration = if matches!(mode, Mode::Mul(_)) {
            Configuration::RV64I.with(Addon::Zbc)
        } else {
            Configuration::RV64I.with(Addon::M)
        };
        let row = BytecodeRow {
            variant: Some(Variant::ADVICE),
            mode: Some(mode),
            imm: u64::from(mode.code()),
            ..BytecodeRow::default()
        };
        assert_eq!(
            Codec::for_configuration(configuration, 0, 0).encode(&row),
            Err(CodecError::AdviceCode)
        );
    }
}

// keep: (e) codec rejects invalid PC-plus-immediate values
#[test]
fn codec_rejects_pc_plus_imm_outside_the_window_or_unread() {
    let pc_base = (1 << 32) - (1 << 20);
    let codec = Codec::for_configuration(Configuration::ALL_ON, 0, pc_base);
    let pc = pc_base + 8;
    for (variant, pc_plus_imm, error) in [
        (Variant::JAL, 3 << 32, Some(CodecError::PcPlusImmWindow)),
        (
            Variant::BEQ,
            0xffff_fffe_ffff_fff0,
            Some(CodecError::PcPlusImmWindow),
        ),
        (Variant::JAL, (2 << 32) | 4, None),
        (Variant::BEQ, 0xffff_ffff_ffff_fff0, None),
        (Variant::ADD, pc + 4, Some(CodecError::PcPlusImmUnread)),
        (Variant::ADD, pc, None),
    ] {
        let row = BytecodeRow {
            variant: Some(variant),
            pc,
            fall_through_pc: pc + 4,
            pc_plus_imm,
            ..BytecodeRow::default()
        };
        assert_eq!(
            codec.encode(&row).err(),
            error,
            "{variant:?} {pc_plus_imm:#x}"
        );
    }
}

// keep: (e) GF codes require Pair and even register bases and cannot appear on port rows
#[test]
fn pair_codec_requires_the_exact_code_and_register_range() {
    let codec = Codec::for_configuration(Configuration::ALL_ON, 0, 0);
    let row = BytecodeRow {
        variant: Some(Variant::ADVICE),
        mode: Some(Mode::Gf(0)),
        imm: 263,
        pair: true,
        rs1: 2,
        rs2: 4,
        rd: 6,
        ..BytecodeRow::default()
    };
    assert!(codec.encode(&row).is_ok());
    for row in [
        BytecodeRow { rd: 3, ..row },
        BytecodeRow { rs2: 32, ..row },
        BytecodeRow { imm: 256, ..row },
        BytecodeRow { pair: false, ..row },
    ] {
        assert_eq!(codec.encode(&row), Err(CodecError::RegisterPair));
    }

    let configuration = codec.configuration();
    let layout = Layout::new_with_configuration(4, 12, 0, configuration).unwrap();
    let source = decode_instruction(
        KeccakCall::KeccakF.word(),
        0,
        false,
        &configuration.source_profile(),
    )
    .unwrap();
    let bytecode = Bytecode::preprocess(&[source], &layout).unwrap();
    let port = bytecode.rows()[0];
    assert!(codec.encode(&port).is_ok());
    for imm in [263, 271, 279] {
        assert_eq!(
            codec.encode(&BytecodeRow { imm, ..port }),
            Err(CodecError::AdviceCode)
        );
    }
}
