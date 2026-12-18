use super::*;

// keep: (d) router-cycle cells follow the specified absorption order
#[test]
fn router_cycle_envelope_follows_the_absorption_order() {
    use crate::bitz::bridge::{
        claims::SourceId,
        gf::{SOURCES, ZBC_SOURCES},
        reads::{Read, ReadPlan},
    };
    use crate::stages::router::cycles::ports::PortLinks;
    use binary_jolt_arith::{Addon, Layout};
    use jolt_field::Ring;
    use std::collections::BTreeMap;
    let rv64i = [
        "rs1_value",
        "rs2_value",
        "rd_pre_value",
        "imm",
        "fall_through_pc",
        "pc_plus_imm",
        "pc",
        "next_pc",
        "variant_bits",
        "variant",
        "shift_kind",
        "pos_ra_0",
        "pos_ra_1",
        "ram_read_value",
        "access_kind",
        "key_kind",
        "branch",
        "should_branch",
    ];
    let mut zicclsm = rv64i.to_vec();
    let access_kind = zicclsm
        .iter()
        .position(|field| *field == "access_kind")
        .unwrap();
    zicclsm.insert(access_kind + 1, "inc");
    zicclsm.insert(0, "straddle_link");
    zicclsm.insert(11, "straddle_count");
    zicclsm.extend(["straddle_code", "straddle_address", "straddle_weight"]);
    let mut with_exit = rv64i.to_vec();
    with_exit.push("exit");
    // An empty family sends nothing: its lane claims are the constant 0.
    let multiply = rv64i.to_vec();
    let weights = [
        (SourceId::Rs1Value, "w_rs1"),
        (SourceId::Rs2Value, "w_rs2"),
        (SourceId::RdPreValue, "w_rd_pre"),
        (SourceId::RdOut, "w_rd_out"),
        (SourceId::Advice, "w_advice"),
        (SourceId::Imm, "w_imm"),
        (SourceId::Rs1Hi, "w_rs1_hi"),
        (SourceId::Rs2Hi, "w_rs2_hi"),
        (SourceId::RdPreHi, "w_rd_pre_hi"),
    ];
    assert_eq!(SOURCES, weights.map(|(source, _)| source));
    let mut gf = with_exit.clone();
    let variant = gf.iter().position(|field| *field == "variant").unwrap();
    gf.insert(variant + 1, "advice");
    let zbc_weights = [
        (SourceId::Rs1Value, "zbc_rs1"),
        (SourceId::Rs2Value, "zbc_rs2"),
        (SourceId::RdOut, "zbc_rd_out"),
        (SourceId::Advice, "zbc_advice"),
        (SourceId::Imm, "zbc_imm"),
    ];
    assert_eq!(ZBC_SOURCES, zbc_weights.map(|(source, _)| source));
    gf.extend(weights.map(|(_, name)| name));
    gf.extend(["gf_inc", "rs1_hi", "rs2_hi", "rd_hi_pre"]);
    let mut mixed = gf.clone();
    mixed.extend(zbc_weights.map(|(_, name)| name));
    mixed.extend(["zbc_inc", "gf_count", "zbc_count"]);
    gf.push("gf_count");
    let mut zbc = rv64i.to_vec();
    zbc.insert(variant + 1, "advice");
    zbc.extend(zbc_weights.map(|(_, name)| name));
    zbc.extend(["zbc_inc", "zbc_count"]);
    let empty = LinkPresence::default();
    let present = LinkPresence {
        gf: true,
        binary: true,
        ..empty
    };
    for (configuration, links, order) in [
        (Configuration::RV64I, empty, rv64i.as_slice()),
        (
            Configuration::RV64I.with(Addon::Zicclsm),
            LinkPresence {
                zicclsm: true,
                straddle: [true, false],
                ..empty
            },
            zicclsm.as_slice(),
        ),
        (
            Configuration::RV64I.with(Addon::Xgf128),
            empty,
            with_exit.as_slice(),
        ),
        (
            Configuration::RV64I.with(Addon::M),
            empty,
            multiply.as_slice(),
        ),
        (
            Configuration::RV64I.with(Addon::Xgf128),
            present,
            gf.as_slice(),
        ),
        (
            Configuration::RV64I.with(Addon::Xgf128).with(Addon::Zbc),
            present,
            mixed.as_slice(),
        ),
        (
            Configuration::RV64I.with(Addon::Zbc),
            LinkPresence {
                binary: true,
                ..empty
            },
            zbc.as_slice(),
        ),
    ] {
        let cl = links.binary && configuration.zbc();
        assert_eq!(
            RouterCycleValues::elements(configuration, links)
                + 14 * usize::from(links.gf)
                + 7 * usize::from(cl),
            order.len()
        );
        let mut bytes = Vec::new();
        for index in 0..order.len() {
            bytes.extend(F128::from_u64(index as u64 + 1).to_raw().to_le_bytes());
        }
        let ports = PortLinks::default();
        let mut stream = Stream::new(&bytes, 0);
        let inputs = CycleInputs::read(&mut stream, links, &ports).unwrap();
        let mut outputs = inputs.read_native(&mut stream, configuration).unwrap();
        outputs.read_ports(&mut stream, &ports).unwrap();
        let mut cells = BTreeMap::new();
        if links.gf {
            let layout = Layout::new_with_configuration(1, 5, 0, configuration).unwrap();
            let plan = ReadPlan::new(SOURCES, &layout).unwrap();
            assert_eq!(plan.reads(), &[Read::Inc]);
            let pushed = stream.vector(SOURCES.len()).unwrap();
            let reads = stream.vector(plan.len()).unwrap();
            let high = stream.values::<3>().unwrap();
            for ((_, name), value) in weights.into_iter().zip(pushed) {
                assert!(cells.insert(name, value).is_none());
            }
            assert!(cells.insert("gf_inc", reads[0]).is_none());
            for (name, source) in [
                ("rs1_hi", SourceId::Rs1Hi),
                ("rs2_hi", SourceId::Rs2Hi),
                ("rd_hi_pre", SourceId::RdPreHi),
            ] {
                let value = source.reflected(high).unwrap();
                assert!(cells.insert(name, value).is_none());
            }
        }
        if cl {
            let layout = Layout::new_with_configuration(1, 5, 0, configuration).unwrap();
            let plan = ReadPlan::new(ZBC_SOURCES, &layout).unwrap();
            assert_eq!(plan.reads(), &[Read::Inc]);
            let pushed = stream.vector(ZBC_SOURCES.len()).unwrap();
            let reads = stream.vector(plan.len()).unwrap();
            for ((_, name), value) in zbc_weights.into_iter().zip(pushed) {
                assert!(cells.insert(name, value).is_none());
            }
            assert!(cells.insert("zbc_inc", reads[0]).is_none());
        }
        let values = outputs.read_straddle(&mut stream).unwrap();
        if links.gf {
            let [count] = stream.values().unwrap();
            assert!(cells.insert("gf_count", count).is_none());
        }
        if cl {
            let [count] = stream.values().unwrap();
            assert!(cells.insert("zbc_count", count).is_none());
        }
        stream.finish().unwrap();
        let at = |name: &str| {
            order
                .iter()
                .position(|field| *field == name)
                .map(|index| F128::from_u64(index as u64 + 1))
        };
        let RouterCycleValues {
            rs1_value,
            rs2_value,
            rd_pre_value,
            imm,
            fall_through_pc,
            pc_plus_imm,
            pc,
            next_pc,
            variant_bits,
            variant,
            advice,
            shift_kind,
            pos_ra_0,
            pos_ra_1,
            ram_read_value,
            access_kind,
            inc,
            key_kind,
            branch,
            should_branch,
            exit,
            common_inc_link: _,
            ports: _,
            straddle,
        } = values;
        for (name, value) in [
            ("rs1_value", Some(rs1_value)),
            ("rs2_value", Some(rs2_value)),
            ("rd_pre_value", Some(rd_pre_value)),
            ("imm", Some(imm)),
            ("fall_through_pc", Some(fall_through_pc)),
            ("pc_plus_imm", Some(pc_plus_imm)),
            ("pc", Some(pc)),
            ("next_pc", Some(next_pc)),
            ("variant_bits", Some(variant_bits)),
            ("variant", Some(variant)),
            ("shift_kind", Some(shift_kind)),
            ("pos_ra_0", Some(pos_ra_0)),
            ("pos_ra_1", Some(pos_ra_1)),
            ("ram_read_value", Some(ram_read_value)),
            ("access_kind", Some(access_kind)),
            ("inc", inc),
            ("key_kind", Some(key_kind)),
            ("branch", Some(branch)),
            ("should_branch", Some(should_branch)),
            ("exit", exit),
            ("advice", advice),
        ] {
            if let Some(v) = value {
                assert!(cells.insert(name, v).is_none());
            }
            assert_eq!(value, at(name), "{configuration} {name}");
        }
        if let Some(straddle) = straddle {
            let [code, address] = straddle.cells.unwrap();
            let [load, store] = straddle.families;
            assert_eq!(store, None);
            let load = load.unwrap();
            for (name, value) in [
                ("straddle_link", load.link),
                ("straddle_code", code),
                ("straddle_address", address),
                ("straddle_weight", load.weight),
                ("straddle_count", load.count),
            ] {
                assert!(cells.insert(name, value).is_none());
                assert_eq!(Some(value), at(name), "{configuration} {name}");
            }
        }
        let written: Vec<_> = order
            .iter()
            .flat_map(|name| cells[name].to_raw().to_le_bytes())
            .collect();
        assert_eq!(written, bytes, "{configuration}");
    }
}
