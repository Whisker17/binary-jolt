use std::{
    fs::{self, File},
    io::{self, Result as IoResult, Write},
    path::{Path, PathBuf},
    time::Instant,
};

use binary_jolt_recursion::pin_host_allocator;
#[cfg(feature = "node-row-profile")]
use binary_jolt_recursion::scoped_eth::block::LeafProfile;
use binary_jolt_recursion::{
    scoped_eth::{block, sha256},
    PipelineResult,
};
use binary_jolt_verifier::{
    admission::DescriptorPolicy, format::FORMAT_EPOCH, hash_suite::HashSuite,
    join::VerifiedJoinEvent,
};
use clap::{Args, Parser, Subcommand};
use serde_json::{json, Value};

#[derive(Parser)]
#[command(about = "Prove and verify Ethereum block chunks")]
struct Cli {
    #[command(subcommand)]
    command: Command,
}

#[derive(Subcommand)]
enum Command {
    /// Prove the base chunks of one block.
    ProveBlock {
        #[command(flatten)]
        args: ProveArgs,
        #[command(flatten)]
        receipt: ReceiptArgs,
    },
    /// Verify the pinned block directly from its base proofs.
    VerifyFlat {
        #[command(flatten)]
        bundle: BundleArgs,
        #[command(flatten)]
        receipt: ReceiptArgs,
        /// Save verification events as JSON Lines.
        #[arg(long)]
        events: Option<PathBuf>,
    },
    /// Build, measure or verify the recursive Node tree.
    #[cfg(feature = "scoped-eth")]
    Experimental {
        #[command(subcommand)]
        command: Experimental,
    },
}

struct Campaign {
    suite: HashSuite,
    digest: String,
}

impl Campaign {
    fn read(path: &Path) -> PipelineResult<Self> {
        let bytes = fs::read(path)?;
        let metadata: Value = serde_json::from_slice(&bytes)?;
        if metadata["campaign_epoch"] != 3
            || metadata["format_epoch"] != FORMAT_EPOCH
            || !matches!(
                metadata["namespace"].as_str(),
                Some("Production" | "Provisional")
            )
            || metadata["gf"] != "pair"
            || metadata["bigint_flavours"] != 10
            || metadata["miller_rabin_bases"] != 70
        {
            return Err("campaign metadata differs from this CLI".into());
        }
        let suite = metadata
            .get("hash_suite")
            .map(|value| serde_json::from_value::<u16>(value.clone()))
            .transpose()?
            .unwrap_or(HashSuite::Sha3_256.id());
        Ok(Self {
            suite: HashSuite::from_id(suite).ok_or("unsupported campaign hash suite")?,
            digest: sha256(&bytes),
        })
    }

    fn for_inputs(path: &Path, inputs: &Path) -> PipelineResult<Self> {
        let campaign = Self::read(path)?;
        let inputs: Value = serde_json::from_slice(&fs::read(inputs)?)?;
        if inputs
            .get("approved_sha256")
            .is_some_and(|digest| digest != &campaign.digest)
        {
            return Err("campaign metadata digest mismatch".into());
        }
        Ok(campaign)
    }
}

#[derive(Args)]
struct ProveArgs {
    approved: PathBuf,
    block_inputs: PathBuf,
    output: PathBuf,
}

#[derive(Args)]
struct BundleArgs {
    approved: PathBuf,
    block_pins: PathBuf,
    bundle: PathBuf,
}

#[derive(Args)]
struct ReceiptArgs {
    /// Opt into uncertified continuations up to this chunk horizon.
    #[arg(long)]
    experimental_chunk_cap: Option<u32>,
    /// Block number to record in the receipt.
    #[arg(long)]
    block: Option<u64>,
    /// Source revision to record in the receipt.
    #[arg(long)]
    head: Option<String>,
}

impl ReceiptArgs {
    fn policy(&self) -> DescriptorPolicy {
        self.experimental_chunk_cap.map_or_else(
            DescriptorPolicy::release,
            DescriptorPolicy::with_continuations,
        )
    }

    fn write_to(&self, receipt: &mut Value) {
        receipt["block"] = json!(self.block);
        receipt["head"] = json!(self.head.as_deref().or(option_env!("BINARY_JOLT_ETH_HEAD")));
    }
}

#[cfg(feature = "scoped-eth")]
#[derive(Subcommand)]
enum Experimental {
    CensusBlock(ProveArgs),
    ProveTree {
        #[command(flatten)]
        args: ProveArgs,
        #[arg(long, requires = "base_pins")]
        base_from: Option<PathBuf>,
        #[arg(long, requires = "base_from")]
        base_pins: Option<PathBuf>,
    },
    VerifyBlock {
        #[command(flatten)]
        bundle: BundleArgs,
        /// Trusted Node key from the installed verifier.
        #[arg(long)]
        node_key: PathBuf,
    },
    #[cfg(feature = "node-row-profile")]
    ProfileLeaves {
        #[command(flatten)]
        bundle: BundleArgs,
        inputs: PathBuf,
        output: PathBuf,
        #[arg(long, value_names = ["START", "END"], num_args = 2)]
        window: Vec<usize>,
        /// Measure one Node over two consecutive base chunks.
        #[arg(long, value_name = "START", conflicts_with = "window")]
        pair: Option<usize>,
    },
    #[cfg(feature = "node-row-profile")]
    ProfileNode {
        inputs: PathBuf,
        public: PathBuf,
        advice: PathBuf,
        output: PathBuf,
    },
    ProfileBlock {
        #[command(flatten)]
        bundle: BundleArgs,
        output: PathBuf,
        #[arg(required = true)]
        nodes: Vec<usize>,
    },
}

#[cfg(feature = "scoped-eth")]
impl Experimental {
    fn run(self) -> PipelineResult<Value> {
        match self {
            Self::CensusBlock(args) => block::census(
                Campaign::for_inputs(&args.approved, &args.block_inputs)?.suite,
                &args.block_inputs,
                &args.output,
            ),
            Self::ProveTree {
                args,
                base_from,
                base_pins,
            } => {
                let suite = Campaign::for_inputs(&args.approved, &args.block_inputs)?.suite;
                if let Some((bundle, pins)) = base_from.zip(base_pins) {
                    block::prove_from(suite, &args.block_inputs, &args.output, &pins, &bundle)
                } else {
                    block::prove(suite, &args.block_inputs, &args.output)
                }
            }
            Self::VerifyBlock { bundle, node_key } => block::verify(
                Campaign::read(&bundle.approved)?.suite,
                &bundle.block_pins,
                &bundle.bundle,
                &fs::read(node_key)?,
            ),
            #[cfg(feature = "node-row-profile")]
            Self::ProfileLeaves {
                bundle,
                inputs,
                output,
                window,
                pair,
            } => block::profile_leaves(
                Campaign::read(&bundle.approved)?.suite,
                &bundle.block_pins,
                &bundle.bundle,
                &inputs,
                &output,
                match (window.as_slice(), pair) {
                    ([], None) => LeafProfile::Singletons,
                    ([], Some(start)) => LeafProfile::Pair(start),
                    ([start, end], None) => LeafProfile::Subtree(*start..*end),
                    _ => return Err("expected a half-open chunk interval".into()),
                },
            ),
            #[cfg(feature = "node-row-profile")]
            Self::ProfileNode {
                inputs,
                public,
                advice,
                output,
            } => block::profile_node(&inputs, &public, &advice, &output),
            Self::ProfileBlock {
                bundle,
                output,
                nodes,
            } => block::profile(
                Campaign::read(&bundle.approved)?.suite,
                &bundle.block_pins,
                &bundle.bundle,
                &output,
                &nodes,
            ),
        }
    }
}

impl Command {
    fn run(self) -> PipelineResult<Value> {
        let started = Instant::now();
        match self {
            Self::ProveBlock {
                args,
                receipt: metadata,
            } => {
                let mut receipt = block::prove_base_with_policy(
                    Campaign::for_inputs(&args.approved, &args.block_inputs)?.suite,
                    &args.block_inputs,
                    &args.output,
                    metadata.policy(),
                )?
                .receipt();
                metadata.write_to(&mut receipt);
                receipt["prove_wall_s"] = json!(started.elapsed().as_secs_f64());
                receipt["prove_peak_rss_gib"] = json!(peak_rss_gib()?);
                Ok(receipt)
            }
            Self::VerifyFlat {
                bundle,
                receipt: metadata,
                events,
            } => {
                let mut events = events.map(File::create_new).transpose()?;
                let mut event_result = Ok(());
                let campaign = Campaign::read(&bundle.approved)?;
                let mut receipt = block::verify_flat_with_policy(
                    campaign.suite,
                    &bundle.block_pins,
                    &bundle.bundle,
                    metadata.policy(),
                    |event| {
                        if let Some(events) = events.as_mut() {
                            let row = match event {
                                VerifiedJoinEvent::Chunk {
                                    index, duration, ..
                                } => json!({
                                    "kind": "chunk", "index": index, "verified": true,
                                    "wall_s": duration.as_secs_f64(),
                                }),
                                VerifiedJoinEvent::Seam { cut, duration } => json!({
                                    "kind": "seam", "cut": cut, "verified": true,
                                    "wall_s": duration.as_secs_f64(),
                                }),
                            };
                            event_result = std::mem::replace(&mut event_result, Ok(()))
                                .and_then(|()| write_line(events, &row));
                        }
                    },
                )?;
                event_result?;
                receipt["approved_sha256"] = json!(campaign.digest);
                metadata.write_to(&mut receipt);
                receipt["peak_rss_gib"] = json!(peak_rss_gib()?);
                if let Some(events) = events.as_mut() {
                    write_line(
                        events,
                        &json!({
                            "kind": "total", "verified": true, "complete": true, "output_checked": true,
                            "sha256": receipt["aggregate_sha256"], "chunks": receipt["chunks"],
                        }),
                    )?;
                }
                Ok(receipt)
            }
            #[cfg(feature = "scoped-eth")]
            Self::Experimental { command } => command.run(),
        }
    }
}

fn write_line(mut writer: impl Write, value: &Value) -> IoResult<()> {
    serde_json::to_writer(&mut writer, value)?;
    writer.write_all(b"\n")
}

#[cfg(unix)]
fn peak_rss_gib() -> IoResult<f64> {
    use std::{io::Error, mem::MaybeUninit};

    use libc::RUSAGE_SELF;

    let mut usage = MaybeUninit::uninit();
    // SAFETY: getrusage initializes the supplied rusage on success.
    let maximum = unsafe {
        if libc::getrusage(RUSAGE_SELF, usage.as_mut_ptr()) != 0 {
            return Err(Error::last_os_error());
        }
        usage.assume_init().ru_maxrss
    };
    let units_per_gib = if cfg!(target_os = "macos") {
        1_u64 << 30
    } else {
        1_u64 << 20
    };
    Ok(maximum as f64 / units_per_gib as f64)
}

#[cfg(not(unix))]
fn peak_rss_gib() -> IoResult<Option<f64>> {
    Ok(None)
}

fn main() -> PipelineResult<()> {
    // SAFETY: first statement of `main` in a standalone binary with no
    // library-constructor threads, before spawning any thread.
    let _ = unsafe { pin_host_allocator() };
    let receipt = Cli::parse().command.run()?;
    Ok(write_line(io::stdout().lock(), &receipt)?)
}
