use std::error::Error;
use std::ffi::OsStr;
#[cfg(feature = "cuda")]
use std::{env, num::NonZeroUsize, thread};

use binary_jolt_recursion::PipelineResult;
use rayon::ThreadPoolBuilder;

#[cfg(feature = "cuda")]
const RAYON_NUM_THREADS_ENV: &str = "RAYON_NUM_THREADS";

#[cfg(feature = "cuda")]
pub fn configure_cuda_pool() -> PipelineResult<()> {
    let available = thread::available_parallelism().map_or(1, NonZeroUsize::get);
    let override_env = env::var_os(RAYON_NUM_THREADS_ENV);
    let threads = select_pool_threads(override_env.as_deref(), detect_physical_cores(), available);
    if let Some(threads) = threads {
        init_global(threads)?;
    }
    Ok(())
}

fn init_global(threads: usize) -> PipelineResult<()> {
    // This builder never uses the caller as a worker. Only reinitialization lacks a source.
    match ThreadPoolBuilder::new().num_threads(threads).build_global() {
        Err(error) if error.source().is_some() => Err(error.into()),
        Ok(()) | Err(_) => Ok(()),
    }
}

/// Returns the default global Rayon thread count for CUDA runs, or `None` when
/// `RAYON_NUM_THREADS` is set so Rayon keeps the environment variable authoritative.
fn select_pool_threads(
    rayon_env: Option<&OsStr>,
    physical_cores: Option<usize>,
    available: usize,
) -> Option<usize> {
    if rayon_env.is_some_and(|value| !value.is_empty()) {
        return None;
    }
    let available = available.max(1);
    Some(
        physical_cores
            .filter(|&cores| cores > 0)
            .map_or(available, |cores| cores.min(available)),
    )
}

#[cfg(all(feature = "cuda", target_os = "linux"))]
fn detect_physical_cores() -> Option<usize> {
    sysfs::detect_linux_physical_cores()
}

#[cfg(all(feature = "cuda", not(target_os = "linux")))]
const fn detect_physical_cores() -> Option<usize> {
    None
}

#[cfg(any(all(feature = "cuda", target_os = "linux"), test))]
mod sysfs {
    use std::{collections::HashSet, fs, ops::RangeInclusive, path::Path};

    #[cfg(all(feature = "cuda", target_os = "linux"))]
    const LINUX_CPU_DIR: &str = "/sys/devices/system/cpu";
    #[cfg(all(feature = "cuda", target_os = "linux"))]
    const LINUX_PROC_STATUS: &str = "/proc/self/status";

    #[cfg(all(feature = "cuda", target_os = "linux"))]
    pub(super) fn detect_linux_physical_cores() -> Option<usize> {
        let allowed = fs::read_to_string(LINUX_PROC_STATUS)
            .ok()
            .and_then(|status| parse_cpus_allowed_list(&status));
        count_physical_cores_in(Path::new(LINUX_CPU_DIR), allowed.as_deref())
    }

    pub(super) fn parse_cpu_list(text: &str) -> Option<Vec<RangeInclusive<u32>>> {
        let trimmed = text.trim();
        if trimmed.is_empty() {
            return None;
        }
        let mut ranges = Vec::new();
        for token in trimmed.split(',') {
            let token = token.trim();
            if token.is_empty() {
                return None;
            }
            if let Some((start, end)) = token.split_once('-') {
                let start = start.trim().parse::<u32>().ok()?;
                let end = end.trim().parse::<u32>().ok()?;
                if start > end {
                    return None;
                }
                ranges.push(start..=end);
            } else {
                let cpu = token.parse::<u32>().ok()?;
                ranges.push(cpu..=cpu);
            }
        }
        Some(ranges)
    }

    /// Canonical core identifier: the least logical CPU id in a sibling set.
    pub(super) fn parse_sibling_leader(text: &str) -> Option<u32> {
        let ranges = parse_cpu_list(text)?;
        ranges.into_iter().map(|range| *range.start()).min()
    }

    pub(super) fn parse_cpus_allowed_list(status: &str) -> Option<Vec<RangeInclusive<u32>>> {
        let value = status
            .lines()
            .find_map(|line| line.strip_prefix("Cpus_allowed_list:"))?;
        parse_cpu_list(value)
    }

    fn parse_cpu_dir_id(name: &str) -> Option<u32> {
        let digits = name.strip_prefix("cpu")?;
        if digits.is_empty() || !digits.bytes().all(|byte| byte.is_ascii_digit()) {
            return None;
        }
        digits.parse::<u32>().ok()
    }

    pub(super) fn count_physical_cores_in(
        cpu_dir: &Path,
        allowed: Option<&[RangeInclusive<u32>]>,
    ) -> Option<usize> {
        let entries = fs::read_dir(cpu_dir).ok()?;
        let mut leaders = HashSet::new();
        for entry in entries.flatten() {
            let name = entry.file_name();
            let Some(cpu) = name.to_str().and_then(parse_cpu_dir_id) else {
                continue;
            };
            if allowed.is_some_and(|list| list.iter().all(|range| !range.contains(&cpu))) {
                continue;
            }
            let path = entry.path().join("topology").join("thread_siblings_list");
            let Ok(text) = fs::read_to_string(path) else {
                continue;
            };
            if let Some(leader) = parse_sibling_leader(&text) {
                let _ = leaders.insert(leader);
            }
        }
        (!leaders.is_empty()).then_some(leaders.len())
    }
}

#[cfg(test)]
mod tests {
    use std::{ffi::OsStr, fs};

    use binary_jolt_recursion::PipelineResult;

    use super::{
        select_pool_threads,
        sysfs::{count_physical_cores_in, parse_cpus_allowed_list, parse_sibling_leader},
    };

    // keep: (b) an existing global pool takes precedence over the CUDA default
    #[test]
    fn respects_existing_global_pool() -> PipelineResult<()> {
        let threads = rayon::current_num_threads();
        super::init_global(threads + 1)?;
        assert_eq!(rayon::current_num_threads(), threads);
        Ok(())
    }

    // keep: (a) sibling-list and affinity parsers accept Linux CPU lists and reject invalid text
    #[test]
    fn parses_linux_sibling_and_affinity_lists() {
        assert_eq!(parse_sibling_leader("0,16\n"), Some(0));
        assert_eq!(parse_sibling_leader("16,0"), Some(0));
        assert_eq!(parse_sibling_leader("0-1\n"), Some(0));
        assert_eq!(parse_sibling_leader("2-3,18-19\n"), Some(2));
        assert_eq!(parse_sibling_leader("7\n"), Some(7));
        for bad in ["", "  \n", "3-1", "0,", ",0", "0-1-2", "0,abc"] {
            assert_eq!(parse_sibling_leader(bad), None, "{bad:?}");
        }
        let status = "Name:\tprove_block\nCpus_allowed_list:\t0-7,16-23\nMems_allowed:\t1\n";
        assert_eq!(parse_cpus_allowed_list(status), Some(vec![0..=7, 16..=23]));
        assert_eq!(parse_cpus_allowed_list("Name:\tprove_block\n"), None);
    }

    // keep: (a) pool sizing deduplicates SMT siblings, honors affinity, and keeps RAYON_NUM_THREADS
    #[test]
    fn counts_physical_cores_and_respects_overrides() -> PipelineResult<()> {
        let dir = tempfile::tempdir()?;
        for (cpu, siblings) in [
            (0, "0,4\n"),
            (1, "1,5\n"),
            (2, "2,6\n"),
            (3, "3,7\n"),
            (4, "0,4\n"),
            (5, "1,5\n"),
            (6, "2,6\n"),
            (7, "3,7\n"),
        ] {
            let topo = dir.path().join(format!("cpu{cpu}")).join("topology");
            fs::create_dir_all(&topo)?;
            fs::write(topo.join("thread_siblings_list"), siblings)?;
        }
        fs::create_dir_all(dir.path().join("cpufreq"))?;
        fs::create_dir_all(dir.path().join("cpu8"))?;
        fs::write(dir.path().join("online"), "0-7\n")?;

        assert_eq!(count_physical_cores_in(dir.path(), None), Some(4));
        assert_eq!(
            count_physical_cores_in(dir.path(), Some(&[0..=1, 4..=5])),
            Some(2)
        );
        assert_eq!(
            count_physical_cores_in(dir.path(), Some(&[0..=0, 4..=4])),
            Some(1)
        );
        assert_eq!(count_physical_cores_in(dir.path(), Some(&[4..=7])), Some(4));

        let empty = tempfile::tempdir()?;
        assert_eq!(count_physical_cores_in(empty.path(), None), None);

        assert_eq!(
            select_pool_threads(Some(OsStr::new("32")), Some(16), 32),
            None
        );
        assert_eq!(
            select_pool_threads(Some(OsStr::new("")), Some(16), 32),
            Some(16)
        );
        assert_eq!(select_pool_threads(None, Some(16), 32), Some(16));
        assert_eq!(select_pool_threads(None, Some(16), 6), Some(6));
        assert_eq!(select_pool_threads(None, None, 32), Some(32));
        assert_eq!(select_pool_threads(None, Some(0), 32), Some(32));
        Ok(())
    }
}
