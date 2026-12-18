use std::{
    collections::HashMap,
    env,
    error::Error,
    fs::File,
    io::{self, BufWriter, Write},
    num::NonZeroUsize,
    os::unix::fs::MetadataExt,
    path::{self, Path, PathBuf},
    process::ExitCode,
};

use clap::Parser;
use rayon::ThreadPoolBuilder;

#[path = "real_programs/guest.rs"]
mod guest;
#[path = "real_programs/host.rs"]
mod host;
#[path = "real_programs/process.rs"]
mod process;
#[path = "real_programs/prove.rs"]
mod prove;
#[path = "real_programs/workload.rs"]
mod workload;

use host::Host;
use process::{Arm, ChildReport, Results, SampleRequest};
use thiserror::Error;
#[cfg(feature = "trace-timing")]
use tracing_chrome::FlushGuard;
use workload::{Profile, Workload};

type BenchResult<T> = Result<T, Box<dyn Error + Send + Sync>>;

#[derive(Parser)]
#[command(about = "Measure checked Binary Jolt CPU proofs")]
struct Options {
    /// Workload and admission profile.
    #[arg(long, value_enum, default_value = "input-loop")]
    profile: Profile,
    /// Base-2 exponent of the exact padded trace length.
    #[arg(long, allow_negative_numbers = true)]
    log_t: Option<u64>,
    /// Rayon threads per sample.
    #[arg(long, default_value = "1")]
    threads: NonZeroUsize,
    /// Samples per arm.
    #[arg(long, default_value = "1")]
    samples: NonZeroUsize,
    /// Path for results v1 JSON.
    #[arg(long)]
    json: Option<PathBuf>,
    /// Path for Chrome trace output (requires trace-timing).
    #[arg(long)]
    phases: Option<PathBuf>,
    /// Full commit SHA of this executable (defaults to git HEAD).
    #[arg(long, value_parser = commit)]
    commit: Option<String>,
    /// Base executable for paired runs.
    #[arg(long)]
    against: Option<PathBuf>,
    /// Full commit SHA of the base executable (defaults to --commit).
    #[arg(long, requires = "against", value_parser = commit)]
    base_commit: Option<String>,
    #[arg(long, hide = true)]
    bench: bool,
    #[arg(long, hide = true)]
    sample_child: bool,
}

#[derive(Debug, Error)]
#[error("expected a full 40-character lowercase Git commit SHA")]
struct CommitError;

fn commit(value: &str) -> Result<String, CommitError> {
    if value.len() == 40
        && value
            .bytes()
            .all(|byte| byte.is_ascii_digit() || (b'a'..=b'f').contains(&byte))
    {
        Ok(value.to_owned())
    } else {
        Err(CommitError)
    }
}

impl Options {
    fn workload(&self) -> BenchResult<Workload> {
        self.profile.check_features()?;
        if self.phases.is_some() && !cfg!(feature = "trace-timing") {
            return Err("--phases requires --features trace-timing".into());
        }
        if self.threads.get() > rayon::max_num_threads() {
            return Err(format!(
                "--threads exceeds Rayon's limit of {}",
                rayon::max_num_threads()
            )
            .into());
        }
        Ok(self.profile.workload(self.log_t)?)
    }

    fn run_child(&self) -> BenchResult<()> {
        let measured = (|| {
            let workload = self.workload()?;
            #[cfg(feature = "trace-timing")]
            let _phases = self.phases.as_deref().map(phase_trace).transpose()?;
            ThreadPoolBuilder::new()
                .num_threads(self.threads.get())
                .build_global()?;
            workload.measure()
        })();
        let report = ChildReport::new(measured.as_ref().ok(), self.phases.is_some());
        let mut output = io::stdout().lock();
        serde_json::to_writer(&mut output, &report)?;
        writeln!(output)?;
        measured.map(|_| ())
    }

    fn run(self) -> BenchResult<()> {
        let workload = self.workload()?;
        let head = if let Some(commit) = self.commit {
            commit
        } else {
            let sha = host::read("git", &["rev-parse", "HEAD"]).map_err(|error| {
                format!("could not determine HEAD; pass --commit SHA ({error})")
            })?;
            commit(&sha)?
        };
        let host = Host::read()?;
        let head_exe = env::current_exe()?;
        let base = self.against.map(path::absolute).transpose()?;
        let base_commit = self.base_commit.as_deref().unwrap_or(&head);
        let mut results = Results::new(&head, base.as_ref().map(|_| base_commit), &host);
        let mut cases = base
            .iter()
            .map(|exe| (Arm::Base, exe, base_commit))
            .chain([(Arm::Head, &head_exe, head.as_str())])
            .collect::<Vec<_>>();
        let count = self
            .samples
            .get()
            .checked_mul(cases.len())
            .ok_or("--samples count overflows paired sample order")?;
        let (json, phases) = open_outputs(self.json.as_deref(), self.phases.as_deref(), count)?;
        let mut phases = phases.iter().map(PathBuf::as_path);
        let mut sampling_error = None;
        'samples: for sample_index in 1..=self.samples.get() {
            for (position, &(arm, exe, revision)) in cases.iter().enumerate() {
                if let Err(error) = results.sample(SampleRequest {
                    workload,
                    threads: self.threads,
                    exe,
                    commit: revision,
                    sample_index,
                    arm,
                    pair_position: position + 1,
                    phases: phases.next(),
                }) {
                    sampling_error = Some(error);
                    break 'samples;
                }
            }
            cases.reverse();
        }
        if let Some(file) = json {
            if file.metadata()?.is_file() {
                file.set_len(0)?;
            }
            let mut writer = BufWriter::new(file);
            serde_json::to_writer_pretty(&mut writer, &results)?;
            writeln!(writer)?;
            writer.flush()?;
        }
        if let Some(error) = sampling_error {
            return Err(error);
        }
        results.summarize(self.samples)
    }
}

fn open_outputs(
    json: Option<&Path>,
    phases: Option<&Path>,
    count: usize,
) -> BenchResult<(Option<File>, Vec<PathBuf>)> {
    let mut identities = HashMap::new();
    let mut open = |path: &Path| -> BenchResult<File> {
        let file = File::options()
            .write(true)
            .create(true)
            .truncate(false)
            .open(path)
            .map_err(|error| format!("could not open output {}: {error}", path.display()))?;
        let metadata = file.metadata()?;
        identities.try_reserve(1)?;
        if let Some(previous) = identities.insert((metadata.dev(), metadata.ino()), path.to_owned())
        {
            return Err(format!(
                "output collision: {} and {} refer to the same file",
                previous.display(),
                path.display()
            )
            .into());
        }
        Ok(file)
    };

    let json = json.map(&mut open).transpose()?;
    let mut traces = Vec::new();
    if let Some(prefix) = phases {
        traces.try_reserve_exact(count)?;
        for order in 1..=count {
            let mut path = prefix.as_os_str().to_owned();
            if count > 1 {
                path.push(format!(".{order}.json"));
            }
            let path = PathBuf::from(path);
            drop(open(&path)?);
            traces.push(path);
        }
    }
    Ok((json, traces))
}

#[cfg(feature = "trace-timing")]
fn phase_trace(path: &Path) -> BenchResult<FlushGuard> {
    use tracing_chrome::ChromeLayerBuilder;
    use tracing_subscriber::{layer::SubscriberExt, util::SubscriberInitExt, Registry};
    let (layer, guard) = ChromeLayerBuilder::new()
        .writer(File::create(path)?)
        .include_args(true)
        .build();
    Registry::default().with(layer).try_init()?;
    Ok(guard)
}

fn main() -> ExitCode {
    let options = Options::parse();
    let result = if options.sample_child {
        options.run_child()
    } else {
        options.run()
    };
    if let Err(error) = result {
        let _ = writeln!(io::stderr().lock(), "Error: {error}");
        return ExitCode::FAILURE;
    }
    ExitCode::SUCCESS
}
