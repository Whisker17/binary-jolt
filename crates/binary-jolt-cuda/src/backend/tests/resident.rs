use super::proving::spawn_prebuild;
use super::{CudaResidentRows, StagedRows};
use crate::device::whir::{ClaimedRows, FoldedWhirError, WhirWorkspace};
use binary_jolt_arith::BitsRow;
use rayon::{ThreadPoolBuildError, ThreadPoolBuilder};
use std::io::Error;
use std::sync::Arc;
use std::thread::{scope, Builder};

// keep: (b) a sole Rayon worker cannot wait for a prebuild that needs its pool
#[test]
fn rayon_worker_skips_commit_prebuild() -> Result<(), ThreadPoolBuildError> {
    let pool = ThreadPoolBuilder::new().num_threads(1).build()?;
    pool.install(|| {
        scope(|threads| {
            let spawn = || Builder::new().spawn_scoped(threads, || ());
            assert!(spawn_prebuild(spawn).is_none());
        });
    });
    Ok(())
}

// keep: (b) OS refusal leaves expansion to the caller
#[test]
fn refused_prebuild_spawn_falls_back() {
    let mut attempted = false;
    let worker = spawn_prebuild::<()>(|| {
        attempted = true;
        Err(Error::other("spawn"))
    });
    assert!(attempted && worker.is_none());
}

// keep: (e) resident rows hold their host allocation, so it cannot change in place while they live and a copy-on-write does not match them
#[test]
fn resident_rows_pin_their_host_allocation() -> Result<(), FoldedWhirError> {
    let workspace = Arc::<WhirWorkspace>::default();
    let mut host: Arc<[BitsRow]> = Arc::from(vec![BitsRow::default(); 8]);
    assert_eq!(Arc::strong_count(&host), 1);
    let resident = |host: &Arc<[BitsRow]>| -> Result<_, FoldedWhirError> {
        Ok(CudaResidentRows {
            proof: None,
            claimed: ClaimedRows::claim(&workspace, host.len())?,
            host: Arc::clone(host),
        })
    };

    let pinned = resident(&host)?;
    assert!(pinned.matches(&workspace, &host));
    assert!(Arc::get_mut(&mut host).is_none());
    drop(pinned);
    assert!(Arc::get_mut(&mut host).is_some());

    let pinned = resident(&host)?;
    Arc::make_mut(&mut host)[0][0] ^= 1;
    assert!(!pinned.matches(&workspace, &host));
    assert!(pinned.matches(&workspace, &pinned.host));
    Ok(())
}

// keep: (e) rows kept for expansion keep the region claimed after their own claim or oracle drops, so a second ingress is refused until the expansion ends, and they admit only the staged allocation
#[test]
fn staged_rows_keep_their_claim_through_expansion() -> Result<(), FoldedWhirError> {
    let workspace = Arc::<WhirWorkspace>::default();
    let host: Arc<[BitsRow]> = Arc::from(vec![BitsRow::default(); 8]);
    let resident = CudaResidentRows {
        proof: None,
        claimed: ClaimedRows::claim(&workspace, host.len())?,
        host: Arc::clone(&host),
    };
    let staged = StagedRows::new(&resident);
    drop(resident);
    let refused = ClaimedRows::claim(&workspace, host.len());
    assert!(matches!(refused, Err(FoldedWhirError::Claimed)));
    assert!(staged.holds(&workspace, &host) && staged.holds(&workspace, &host[..4]));
    let copy: Arc<[BitsRow]> = Arc::from(host.to_vec());
    assert!(!staged.holds(&workspace, &copy));
    assert!(!staged.holds(&Arc::default(), &host));
    drop(staged);
    assert!(ClaimedRows::claim(&workspace, host.len()).is_ok());
    Ok(())
}
