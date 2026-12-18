#[derive(Debug, PartialEq, Eq)]
pub struct ArchSelection {
    gencode_override: Option<Vec<&'static str>>,
    pub probe_arches: Vec<&'static str>,
    pub dry_run_arch: &'static str,
}

impl ArchSelection {
    pub fn targets<'a>(&'a self, default: &'a [&'static str]) -> &'a [&'static str] {
        self.gencode_override.as_deref().unwrap_or(default)
    }
}

/// Real code for sm_89 (RTX 4090), sm_100 (B200), and sm_120 (RTX 5090, PRO 6000),
/// plus compute_100 and compute_120 PTX for forward compatibility (including sm_121).
const KNOWN: [(&str, &str, bool); 3] = [
    ("sm_89", "-gencode=arch=compute_89,code=sm_89", false),
    (
        "sm_100",
        "-gencode=arch=compute_100,code=[sm_100,compute_100]",
        true,
    ),
    (
        "sm_120",
        "-gencode=arch=compute_120,code=[sm_120,compute_120]",
        true,
    ),
];

pub const DEFAULT_TARGETS: [&str; 3] = [KNOWN[0].1, KNOWN[1].1, KNOWN[2].1];

const DEFAULT_DRY_RUN_ARCH: &str = "sm_100";

/// Parses `BINARY_JOLT_CUDA_ARCHS`. Unset or whitespace-only keeps all three targets
/// and both Blackwell `clmad` probes.
pub fn select(raw: Option<&str>) -> Result<ArchSelection, String> {
    let Some(trimmed) = raw.map(str::trim).filter(|value| !value.is_empty()) else {
        return Ok(ArchSelection {
            gencode_override: None,
            probe_arches: KNOWN
                .iter()
                .filter_map(|&(arch, _, probe)| probe.then_some(arch))
                .collect(),
            dry_run_arch: DEFAULT_DRY_RUN_ARCH,
        });
    };
    let mut seen = Vec::new();
    let mut gencode = Vec::new();
    let mut probe_arches = Vec::new();
    for part in trimmed.split(',') {
        let token = part.trim();
        if token.is_empty() {
            return Err(
                "empty architecture entry in BINARY_JOLT_CUDA_ARCHS; expected comma-separated sm_89, sm_100, sm_120"
                    .into(),
            );
        }
        let Some(&(arch, flag, probe)) = KNOWN.iter().find(|&&(known, _, _)| known == token) else {
            return Err(format!(
                "unknown CUDA architecture `{token}` in BINARY_JOLT_CUDA_ARCHS; expected sm_89, sm_100, or sm_120"
            ));
        };
        if seen.contains(&arch) {
            return Err(format!(
                "duplicate CUDA architecture `{arch}` in BINARY_JOLT_CUDA_ARCHS"
            ));
        }
        seen.push(arch);
        gencode.push(flag);
        if probe {
            probe_arches.push(arch);
        }
    }
    let dry_run_arch = probe_arches
        .first()
        .or_else(|| seen.first())
        .copied()
        .unwrap_or(DEFAULT_DRY_RUN_ARCH);
    Ok(ArchSelection {
        gencode_override: Some(gencode),
        probe_arches,
        dry_run_arch,
    })
}
