use super::{add, CensusError};
use binary_jolt_arith::{
    family::capacity::RecordType,
    keccak::{KeccakNative, KeccakPartition},
    straddle::size_byte,
    Configuration, FamilyKind, Mode,
};
use binary_jolt_isa::{decode_elf_with_mode, DecodeMode, KeccakCall, PortCall};
use binary_jolt_prover::family::{exponents_from_counts, FamilyCallCounts};
use binary_jolt_verifier::{
    admission::descriptor::{
        RecordKey, GF128_SLOT, INTEGER_SLOT, KECCAK_SLOT, ZBC_SLOT, ZICCLSM_SLOT,
    },
    bitz::plan::{IntegerClass, BIGINT_CLASSES},
    key::FamilyEntry,
};
use jolt_riscv::SourceInstructionKind as Kind;
use serde_json::{json, Value};
use std::num::NonZeroU32;

const FIRST_BIGINT: usize = 13;
const ACTIVE_BIGINT: usize = 10;

pub(super) fn check_catalogue() -> Result<(), CensusError> {
    let ids = (0..BIGINT_CLASSES)
        .filter_map(IntegerClass::bigint_arithmetic)
        .map(|class| class.class_id());
    if ids.eq(FIRST_BIGINT..FIRST_BIGINT + ACTIVE_BIGINT) {
        Ok(())
    } else {
        Err(CensusError::BigintCatalogue)
    }
}

pub(super) fn bigint_key(call: PortCall) -> Result<RecordKey, CensusError> {
    let PortCall::Bigint(flavour) = call else {
        return Err(CensusError::BigintCatalogue);
    };
    let class = IntegerClass::bigint_arithmetic(usize::from(flavour.index()))
        .ok_or(CensusError::BigintCatalogue)?;
    Ok(key(INTEGER_SLOT, u16::try_from(class.class_id())?))
}

pub(super) const fn key(component_slot: u8, class_id: u16) -> RecordKey {
    RecordKey {
        component_slot,
        class_id,
    }
}

#[derive(Default)]
pub(super) struct Families {
    pub m: usize,
    pub straddle_load: usize,
    pub straddle_store: usize,
    pub keccak: usize,
    pub bigint: usize,
    pub gf: [usize; 3],
    pub zbc: [usize; 3],
}

impl Families {
    pub(super) fn observe(&mut self, key: RecordKey, count: usize) -> Result<(), CensusError> {
        let target = match key.component_slot {
            INTEGER_SLOT if usize::from(key.class_id) < FIRST_BIGINT => &mut self.m,
            INTEGER_SLOT => &mut self.bigint,
            ZICCLSM_SLOT if usize::from(key.class_id) < RecordType::LOAD_CLASSES => {
                &mut self.straddle_load
            }
            ZICCLSM_SLOT if usize::from(key.class_id) < RecordType::STRADDLE_CLASSES => {
                &mut self.straddle_store
            }
            KECCAK_SLOT => &mut self.keccak,
            GF128_SLOT => self
                .gf
                .get_mut(usize::from(key.class_id))
                .ok_or(CensusError::RecordDomain(key))?,
            ZBC_SLOT => self
                .zbc
                .get_mut(usize::from(key.class_id))
                .ok_or(CensusError::RecordDomain(key))?,
            _ => return Err(CensusError::RecordDomain(key)),
        };
        *target = add(*target, count)?;
        Ok(())
    }

    pub(super) fn counts(&self) -> Result<Value, CensusError> {
        Ok(json!({
            "M": self.m,
            "Zicclsm": add(self.straddle_load, self.straddle_store)?,
            "Xkeccak": self.keccak,
            "Xbigint": self.bigint,
            "Xgf128": self.gf.iter().sum::<usize>(),
            "Zbc": self.zbc.iter().sum::<usize>(),
        }))
    }

    pub(super) fn exponents(
        &self,
        configuration: Configuration,
        calls: [usize; KeccakCall::ALL.len()],
    ) -> Result<(Value, Value), CensusError> {
        let entries = FamilyEntry::of(configuration);
        let mut keccak = [0; 2];
        for (call, count) in KeccakCall::ALL.into_iter().zip(calls) {
            let slot = &mut keccak[KeccakPartition::of(call).index()];
            *slot = add(*slot, count)?;
        }
        let exponents = exponents_from_counts(
            FamilyCallCounts {
                gf: self.gf,
                carryless: self.zbc,
                keccak,
                ..Default::default()
            },
            &entries,
        );
        let exponent = |kind: FamilyKind| {
            FamilyEntry::exponent_entries(&entries)
                .zip(&exponents)
                .find_map(|(entry, &n)| (entry.kind == kind.code()).then_some(n))
                .ok_or(CensusError::Geometry("missing family exponent"))
        };
        let straddle = |count: usize| {
            let log = count
                .checked_sub(1)
                .map(|n| u8::try_from(n.bit_width()))
                .transpose()?;
            size_byte(log).ok_or(CensusError::Geometry("straddle exponent"))
        };
        let load = straddle(self.straddle_load)?;
        let store = straddle(self.straddle_store)?;
        if !configuration.xkeccak() {
            return Err(CensusError::Geometry("missing Keccak slots"));
        }
        let [short_count, sponge_count] = keccak;
        let keccak = KeccakNative::new([
            NonZeroU32::new(u32::try_from(short_count)?),
            NonZeroU32::new(u32::try_from(sponge_count)?),
        ]);
        let [short, sponge] = KeccakPartition::ALL.map(|partition| {
            keccak
                .and_then(|batch| batch.local_log(partition))
                .map_or(0, |n| n + 1)
        });
        let keccak = keccak.map_or(0, |batch| batch.n() + 1);
        let gf = exponent(FamilyKind::GfMultiply)?;
        let zbc = exponent(FamilyKind::CarrylessMultiply)?;
        Ok((
            json!({"Zicclsm": load.max(store), "Xkeccak": keccak, "Xgf128": gf, "Zbc": zbc}),
            json!({
                "Xgf128": gf, "XkeccakShort": short, "XkeccakSponge": sponge,
                "M-direct": exponent(FamilyKind::IntegerM)?,
                "Zbc": zbc, "Xbigint": exponent(FamilyKind::Bigint)?,
                "StraddleLoad": load, "StraddleStore": store,
            }),
        ))
    }
}

pub(super) fn static_counts(
    elf: &[u8],
    configuration: Configuration,
) -> Result<Value, CensusError> {
    let image = decode_elf_with_mode(elf, &configuration.source_profile(), DecodeMode::DataHoles)?;
    let mut counts = Families::default();
    for instruction in &image.instructions {
        let port = instruction.row().inline.and_then(PortCall::from_key);
        match (port, Mode::for_instruction(instruction)) {
            (Some(PortCall::Keccak(_)), _) => counts.keccak = add(counts.keccak, 1)?,
            (Some(PortCall::Bigint(_)), _) => counts.bigint = add(counts.bigint, 1)?,
            (None, Some(Mode::Mul(_))) => counts.m = add(counts.m, 1)?,
            (None, Some(Mode::Gf(i))) => counts.observe(key(GF128_SLOT, u16::from(i)), 1)?,
            (None, Some(Mode::Cl(i))) => counts.observe(key(ZBC_SLOT, u16::from(i)), 1)?,
            (None, None) => match instruction.kind() {
                Kind::LH | Kind::LHU | Kind::LW | Kind::LWU | Kind::LD => {
                    counts.straddle_load = add(counts.straddle_load, 1)?;
                }
                Kind::SH | Kind::SW | Kind::SD => {
                    counts.straddle_store = add(counts.straddle_store, 1)?;
                }
                _ => {}
            },
        }
    }
    counts.counts()
}

pub(super) fn declared(configuration: Configuration) -> Value {
    json!({
        "M": configuration.m(),
        "Zicclsm": configuration.zicclsm(),
        "Xkeccak": configuration.xkeccak(),
        "Xbigint": configuration.xbigint(),
        "Xgf128": configuration.xgf128(),
        "Zbc": configuration.zbc(),
    })
}

pub(super) fn bigint_classes(count: impl Fn(RecordKey) -> usize) -> Value {
    (13_u16..=22)
        .map(|class| (class.to_string(), json!(count(key(INTEGER_SLOT, class)))))
        .collect()
}

pub(super) const KECCAK_CALLS: [KeccakCall; 4] = [
    KeccakCall::KeccakF,
    KeccakCall::KeccakFXor,
    KeccakCall::Sha3_256_64,
    KeccakCall::Keccak256_64,
];
