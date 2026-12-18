use binary_jolt_arith::{Addon, Codec, Configuration, Layout};
use binary_jolt_kernels::{router::inner_recipe::InnerFoldRecipe, source::layout::TraceLayout};
use binary_jolt_tracer::transpile::TraceLogConfig;
use thiserror::Error;

use super::{Geometry, ReplayError};

fn uses_events(config: Configuration) -> bool {
    config.xgf128() || config.zbc()
}

impl Geometry {
    pub fn new(layout: &Layout, entry: u64, t: u64) -> Result<Self, ReplayError> {
        if layout.configuration() != Configuration::RV64I
            && layout.configuration() != Configuration::RV64I.with(Addon::M)
        {
            return Err(ReplayError::Program);
        }
        Self::configured(layout, entry, t)
    }
    /// Geometry for the compact decoder.
    pub fn configured(layout: &Layout, entry: u64, t: u64) -> Result<Self, ReplayError> {
        let configuration = layout.configuration();
        if !InnerFoldRecipe::supports_configuration(configuration) || uses_events(configuration) {
            return Err(ReplayError::Program);
        }
        Self::from_layout(layout, entry, t)
    }

    pub fn from_layout(layout: &Layout, entry: u64, t: u64) -> Result<Self, ReplayError> {
        if GeometryRefusal::check_exponents(layout).is_err()
            || !entry.is_multiple_of(4)
            || !layout.lowest_address().is_multiple_of(8)
        {
            return Err(ReplayError::Program);
        }
        let configuration = layout.configuration();
        let mut chunks = [0; 44];
        let (pairs, _) = chunks.as_chunks_mut::<2>();
        for (target, chunk) in pairs.iter_mut().zip(layout.chunks()) {
            target.copy_from_slice(&[u64::from(chunk.start()), u64::from(chunk.bits())]);
        }
        Ok(Self {
            t,
            entry,
            lowest: layout.lowest_address(),
            kb: layout.log_K_bytecode() as u64,
            kr: layout.log_K_ram() as u64,
            keys: layout.keys_differ() as u64,
            branch: layout.should_branch() as u64,
            jalr: layout.jalr_low_bit() as u64,
            nb: layout.bytecode_ra().len() as u64,
            nr: layout.ram_ra().len() as u64,
            np: 2,
            wrap_upper: u64::from(Codec::new(layout.lowest_address(), entry).upper_words().1),
            mode: (u64::from(configuration.m()) << 16) | (u64::from(configuration.zicclsm()) << 17),
            chunks,
        })
    }
}

/// Why a supported configuration cannot use the native trace route. Checked
/// before program compilation, device admission, or allocation.
#[derive(Clone, Copy, Debug, Error, PartialEq, Eq)]
pub enum GeometryRefusal {
    #[error("bytecode exponent {0} exceeds the device trace's 22")]
    Bytecode(usize),
    #[error("RAM exponent {0} exceeds the device trace's 26")]
    Ram(usize),
    #[error("{0} text rows exceed the bytecode capacity")]
    Extent(u64),
    #[error("device trace geometry needs more than one sheet or one packed u64")]
    Packing,
}
impl GeometryRefusal {
    pub const MAX_LOG_BYTECODE: usize = TraceLogConfig::MAX_LOG_BYTECODE;

    /// Checks the text aperture, without side effects.
    pub fn check(layout: &Layout, text_rows: u64) -> Result<(), Self> {
        Self::check_exponents(layout)?;
        if text_rows > 1 << layout.log_K_bytecode() {
            return Err(Self::Extent(text_rows));
        }
        Ok(())
    }
    pub(crate) fn check_exponents(layout: &Layout) -> Result<(), Self> {
        if layout.log_K_bytecode() > Self::MAX_LOG_BYTECODE {
            return Err(Self::Bytecode(layout.log_K_bytecode()));
        }
        if layout.log_K_ram() > TraceLogConfig::MAX_LOG_RAM {
            return Err(Self::Ram(layout.log_K_ram()));
        }
        if (layout.log_sheets() != 0 && !uses_events(layout.configuration()))
            || TraceLayout::new(layout).fields().packed::<u64>().is_err()
            || layout.chunks().count() > 22
        {
            return Err(Self::Packing);
        }
        Ok(())
    }
}
