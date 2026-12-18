use super::ProverPreprocessing;
use binary_jolt_arith::{Addon, Configuration};
use binary_jolt_isa::DecodeMode;
use binary_jolt_planner::catalogue::write_changed;
use binary_jolt_verifier::{
    admission::{descriptor::rows, Admission, DescriptorPolicy},
    whir::WhirBits,
};
use common::jolt_device::MemoryConfig;
use serde::Deserialize;
use std::{env, error::Error, fs, path::PathBuf};

pub fn block_admission() -> Result<Admission, Box<dyn Error>> {
    let row = rows::scoped_eth_block(Configuration::ALL_ON.with(Addon::Xbigint))?;
    let policy = DescriptorPolicy::with_continuations(row.fields().statement_caps.chunk_count_max);
    Ok(Admission::admit(policy, &row.encode())?)
}

// The key binds static memory and code. Per-cut capacities come only from the converted corpus.
#[derive(Deserialize)]
pub struct ShapeInputs {
    memory: [u64; 6],
    #[serde(skip)]
    elf: Vec<u8>,
}

impl ShapeInputs {
    pub fn read() -> Result<Self, Box<dyn Error>> {
        let mut inputs: Self =
            serde_json::from_slice(&fs::read(env::var("BINARY_JOLT_SHAPES_PLAN")?)?)?;
        inputs.elf = fs::read(env::var("BINARY_JOLT_SHAPES_ELF")?)?;
        Ok(inputs)
    }

    pub fn prepare(
        &self,
        admission: &Admission,
    ) -> Result<(ProverPreprocessing<WhirBits>, MemoryConfig), Box<dyn Error>> {
        let row = admission.selected_row();
        let [input, output, trusted, advice, stack, heap] = self.memory;
        let memory = MemoryConfig {
            max_input_size: if advice == 0 { 0 } else { input },
            max_output_size: output,
            max_trusted_advice_size: trusted,
            max_untrusted_advice_size: if advice == 0 { input } else { advice },
            stack_size: stack,
            heap_size: heap,
            program_size: None,
        };
        let (preprocessing, program) = ProverPreprocessing::<WhirBits>::new_advice_descriptor(
            &self.elf,
            memory,
            DecodeMode::DataHoles,
            (),
            true,
            row.fields().configuration,
            admission,
        )?;
        let key = preprocessing.verifier().key().ok_or("missing base key")?;
        if key.descriptor_digest() != row.digest() {
            return Err("base setup selected a different registration".into());
        }
        Ok((preprocessing, program.memory_config()))
    }
}

pub fn export() -> Result<bool, Box<dyn Error>> {
    let (preprocessing, _) = ShapeInputs::read()?.prepare(&block_admission()?)?;
    let key = preprocessing.verifier().key().ok_or("missing base key")?;
    let out = PathBuf::from(env::var("BINARY_JOLT_SHAPES_OUT")?);
    Ok(write_changed(out.join("block-key.bin"), key.to_bytes())?)
}
