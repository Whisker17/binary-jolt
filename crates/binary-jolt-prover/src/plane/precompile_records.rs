use super::{BinaryJoltWitness, CycleReader, DigitWord, WitnessTrace};
use crate::bitz::front::{error, shape};
use crate::error::BinaryJoltProverError;
use crate::family::failure;
use binary_jolt_arith::family::binary::{CarrylessRecord, GfRecord};
use binary_jolt_arith::integer::bigint::BigintOutputs;
use binary_jolt_arith::records::{BigintCallRecord, ExecutionRecords, KeccakRecord};
use binary_jolt_isa::PortCall;
use rayon::prelude::*;

impl BinaryJoltWitness {
    pub(crate) fn with_records(mut self, records: ExecutionRecords) -> Self {
        self.precompile_records = Some(records.into());
        self
    }

    pub(crate) fn rebuild_records(self) -> Result<Self, BinaryJoltProverError> {
        let config = self.layout.configuration();
        if !(config.zbc() || config.xgf128() || config.port_calls()) {
            return Ok(self);
        }
        let view = self.view();
        let mut records = match &self.trace {
            WitnessTrace::Narrow(witness) => {
                supplied_binary(&CycleReader::new(view, &witness.trace))?
            }
            WitnessTrace::Wide(witness) => {
                supplied_binary(&CycleReader::new(view, &witness.trace))?
            }
        };
        for call in self.port_calls() {
            match call.call {
                PortCall::Keccak(_) => {
                    records
                        .keccak
                        .push(KeccakRecord::from_cycle(call).map_err(failure)?);
                }
                PortCall::Bigint(flavour) => {
                    let input = BigintCallRecord::input(flavour, &call.ports).ok_or_else(shape)?;
                    let outputs = BigintOutputs::from_words(flavour, input).map_err(error)?;
                    records.bigint.push(BigintCallRecord {
                        flavour,
                        cycle: call.cycle,
                        outputs,
                    });
                }
            }
        }
        Ok(self.with_records(records))
    }
}

fn supplied_binary<D: DigitWord>(
    reader: &CycleReader<'_, D>,
) -> Result<ExecutionRecords, BinaryJoltProverError> {
    let Some(positions) = reader.common().precompile_cycles() else {
        return Ok(ExecutionRecords::default());
    };
    let pairs = positions.gf_pairs();
    let calls = positions.gf();
    if calls.len() != pairs.len() {
        return Err(failure(
            "Xgf128 replay did not retain every pair's high words",
        ));
    }
    let gf = calls
        .par_iter()
        .zip(pairs)
        .map(|(&(cycle, flavour), words)| {
            if words.cycle != cycle as u64 {
                return Err(failure("Xgf128 high words do not match their cycle"));
            }
            Ok(GfRecord::from_pair(flavour, words)?)
        })
        .collect::<Result<_, BinaryJoltProverError>>()?;
    Ok(ExecutionRecords {
        gf,
        carryless: supplied_carryless(reader, positions.carryless())?,
        ..ExecutionRecords::default()
    })
}

fn supplied_carryless<D: DigitWord>(
    reader: &CycleReader<'_, D>,
    positions: &[(usize, u8)],
) -> Result<Vec<CarrylessRecord>, BinaryJoltProverError> {
    positions
        .par_iter()
        .map(|&(cycle, flavour)| {
            let base = reader.parts(cycle)?.base;
            Ok(CarrylessRecord::new(
                cycle as u64,
                flavour,
                base.rs1_value,
                base.rs2_value,
            )?)
        })
        .collect()
}

#[cfg(test)]
#[expect(clippy::unwrap_used, reason = "valid replay fixture")]
mod tests {
    use super::BinaryJoltWitness;
    use crate::key::StaticBytecode;
    use binary_jolt_arith::{
        Addon, Bytecode, Configuration, CycleFacts, Layout, LoweringInstruction, Mode,
    };
    #[cfg(feature = "binary-mul-count")]
    use jolt_field::F128;
    use rayon::ThreadPoolBuilder;
    use std::mem::size_of_val;

    const ROWS: usize = 64;

    fn replay(addon: Addon, mode: Mode) -> BinaryJoltWitness {
        let config = Configuration::RV64I.with(addon);
        let layout = Layout::new_with_configuration(6, 5, 0, config).unwrap();
        let bytecode = Bytecode::preprocess_descriptors(
            &[LoweringInstruction::Family {
                pc: 0,
                mode,
                rs1: 2,
                rs2: 4,
                rd: 6,
            }],
            &layout,
        )
        .unwrap();
        let fact = CycleFacts {
            bytecode_index: bytecode.index_of_pc(0).unwrap() as u32,
            rs1_value: if config.zbc() { 5 } else { 0 },
            rs2_value: 3,
            ..CycleFacts::default()
        };
        let bytecode = StaticBytecode::new(bytecode).unwrap();
        let mut registers = vec![0; config.register_count()];
        registers[2] = fact.rs1_value;
        registers[3] = 5;
        registers[4] = 3;
        let generated = BinaryJoltWitness::from_facts_with_registers(
            layout.clone(),
            bytecode.clone(),
            &[fact; ROWS],
            Vec::new(),
            registers.clone(),
        )
        .unwrap();
        let pool = ThreadPoolBuilder::new().num_threads(1).build().unwrap();
        let supplied = pool.install(|| {
            #[cfg(feature = "binary-mul-count")]
            let _ = F128::take_multiplication_counts();
            let supplied = BinaryJoltWitness::from_bits_with_registers(
                layout,
                bytecode,
                generated.bits().clone(),
                Vec::new(),
                0,
                registers,
            )
            .unwrap();
            #[cfg(feature = "binary-mul-count")]
            assert_eq!(
                F128::take_multiplication_counts().iter().sum::<u64>(),
                ROWS as u64
            );
            supplied
        });
        assert_eq!(generated.precompile_records, supplied.precompile_records);
        supplied
    }

    // keep: (c) a full Zbc table retains only H and metadata and multiplies once per cycle
    #[test]
    fn full_zbc_replay_stores_one_product_word() {
        let supplied = replay(Addon::Zbc, Mode::Cl(1));
        let records = &supplied.precompile_records.as_ref().unwrap().carryless;
        assert_eq!(records.len(), ROWS);
        assert!(size_of_val(records.as_slice()) <= ROWS * 24);
        for (cycle, record) in records.iter().enumerate() {
            assert_eq!(record.cycle, cycle as u64);
            assert_eq!(record.class(), Some(1));
            assert_eq!(record.h(), 15);
        }
    }

    // keep: (c) a full GF table stores only replay metadata and multiplies once per cycle
    #[test]
    fn full_xgf128_replay_reuses_high_increments() {
        let supplied = replay(Addon::Xgf128, Mode::Gf(1));
        let records = &supplied.precompile_records.as_ref().unwrap().gf;
        assert_eq!(records.len(), ROWS);
        assert!(size_of_val(records.as_slice()) <= ROWS * 24);
        for (cycle, record) in records.iter().enumerate() {
            assert_eq!(record.cycle, cycle as u64);
            assert_eq!(record.class(), Some(1));
            assert_eq!(record.high_increment(), 15);
        }
    }
}
