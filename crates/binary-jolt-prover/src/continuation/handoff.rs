use std::{
    sync::{mpsc::sync_channel, Barrier},
    thread::{self, ScopedJoinHandle},
};
use tracing::field::Empty;

/// Run a blocking producer one item ahead of the consumer. The producer
/// prepares item `i + 1` while the consumer handles item `i`, then blocks in
/// `publish` until the consumer takes it, so at most one prepared item waits
/// beside the one being consumed. Both consumer endpoints are dropped before
/// the scoped join on error or unwind, which fails the producer's next publish.
pub fn run<T: Send, R: Send, E: From<&'static str> + Send>(
    produce: impl FnOnce(&mut dyn FnMut(T) -> Result<(), E>) -> Result<R, E> + Send,
    mut consume: impl FnMut(T) -> Result<(), E>,
) -> Result<R, E> {
    thread::scope(|scope| {
        let (send, receive) = sync_channel(0);
        let worker = tracing::info_span!("continuation.block.handoff_spawn").in_scope(|| {
            scope.spawn(move || {
                produce(&mut |item| {
                    send.send(item)
                        .map_err(|_| E::from("proof consumer stopped"))
                })
            })
        });
        let consumed = (move || {
            for chunk in 0_usize.. {
                let wait =
                    tracing::info_span!("continuation.block.witness_wait", chunk = Empty).entered();
                let Ok(item) = receive.recv() else {
                    break;
                };
                let _ = wait.record("chunk", chunk);
                drop(wait);
                consume(item)?;
            }
            Ok::<(), E>(())
        })();
        let produced =
            tracing::info_span!("continuation.block.handoff_join").in_scope(|| worker.join());
        consumed?;
        produced.map_err(|_| "trace producer panicked")?
    })
}

/// Warm-runner variant of [`run`] that latches the teardown watchdog, records
/// producer panics on the request fault flag, and disposes panic payloads safely.
pub fn run_warm<T: Send, R: Send, E: From<&'static str> + Send>(
    produce: impl FnOnce(&mut dyn FnMut(T) -> Result<(), E>) -> Result<R, E> + Send,
    mut consume: impl FnMut(T) -> Result<(), E>,
) -> Result<R, E> {
    thread::scope(|scope| {
        let (send, receive) = sync_channel(0);
        let worker = tracing::info_span!("continuation.block.handoff_spawn").in_scope(|| {
            scope.spawn(move || {
                produce(&mut |item| {
                    send.send(item)
                        .map_err(|_| E::from("proof consumer stopped"))
                })
            })
        });
        struct ProducerJoinGuard<'s, R, E> {
            worker: Option<ScopedJoinHandle<'s, Result<R, E>>>,
        }
        impl<R, E> Drop for ProducerJoinGuard<'_, R, E> {
            fn drop(&mut self) {
                if let Some(worker) = self.worker.take() {
                    crate::prover::latch_warm_teardown(true);
                    if let Err(payload) = worker.join() {
                        crate::prover::record_warm_teardown_fault(|| {
                            "trace producer panicked".to_owned()
                        });
                        crate::prover::dispose_panic_payload(payload);
                    }
                }
            }
        }
        let mut worker_guard = ProducerJoinGuard {
            worker: Some(worker),
        };
        let consumed = (move || {
            for chunk in 0_usize.. {
                let wait =
                    tracing::info_span!("continuation.block.witness_wait", chunk = Empty).entered();
                let Ok(item) = receive.recv() else {
                    break;
                };
                let _ = wait.record("chunk", chunk);
                drop(wait);
                consume(item)?;
            }
            Ok::<(), E>(())
        })();
        if consumed.is_err() {
            crate::prover::latch_warm_teardown(true);
        }
        let join_latch = consumed
            .is_ok()
            .then(crate::prover::latch_warm_teardown_join)
            .flatten();
        let produced = tracing::info_span!("continuation.block.handoff_join").in_scope(|| {
            worker_guard.worker.take().map_or_else(
                || Ok(Err(E::from("trace producer missing"))),
                ScopedJoinHandle::join,
            )
        });
        let produced = match produced {
            Ok(result) => {
                if let Some(latch) = join_latch {
                    latch.release();
                }
                result
            }
            Err(payload) => {
                crate::prover::latch_warm_teardown(true);
                crate::prover::record_warm_teardown_fault(|| "trace producer panicked".to_owned());
                crate::prover::dispose_panic_payload(payload);
                Err(E::from("trace producer panicked"))
            }
        };
        consumed?;
        produced
    })
}

/// Wait for leaf destruction queued by completed CPU proof work. Call from the
/// benchmark thread, outside Rayon, after all synchronous proof work has joined.
pub fn retire_cpu() -> Result<(), &'static str> {
    if rayon::current_thread_index().is_some() {
        return Err("CPU retirement must run outside Rayon");
    }
    // External `spawn` jobs enter Rayon's FIFO injector. Once this marker runs,
    // every earlier injected drop has been claimed, but may still be executing.
    let (done, wait) = sync_channel(1);
    rayon::spawn(move || {
        let _ = done.send(());
    });
    wait.recv().map_err(|_| "retirement marker lost")?;
    // Each worker reaches the broadcast after its local jobs and any stolen
    // drops, and the barrier keeps it from stealing again once it arrives.
    let barrier = Barrier::new(rayon::current_num_threads());
    let _ = rayon::broadcast(|_| barrier.wait());
    Ok(())
}

#[cfg(test)]
#[expect(clippy::unwrap_used, reason = "the test requires a successful handoff")]
mod tests {
    use super::{retire_cpu, run, run_warm};
    use std::{
        panic::catch_unwind,
        sync::{
            atomic::{AtomicUsize, Ordering::Relaxed},
            mpsc::{channel, RecvTimeoutError},
        },
        time::Duration,
    };

    #[test]
    fn producer_prepares_one_item_ahead_and_no_further() {
        let (prepared, seen) = channel();
        run::<_, _, &str>(
            |publish| {
                for item in 0..3 {
                    prepared.send(item).unwrap();
                    publish(item)?;
                }
                Ok(())
            },
            |item| {
                if item == 0 {
                    assert_eq!(seen.recv(), Ok(0));
                }
                if item < 2 {
                    assert_eq!(seen.recv_timeout(Duration::from_secs(10)), Ok(item + 1));
                }
                assert_eq!(
                    seen.recv_timeout(Duration::from_millis(50)),
                    Err(RecvTimeoutError::Timeout),
                );
                Ok(())
            },
        )
        .unwrap();
    }

    #[test]
    fn retirement_drains_injected_and_worker_jobs() {
        let (finished, completions) = channel();
        let worker_finished = finished.clone();
        rayon::spawn(move || finished.send(()).unwrap());
        rayon::join(
            move || rayon::spawn(move || worker_finished.send(()).unwrap()),
            || (),
        );
        retire_cpu().unwrap();
        assert_eq!(completions.try_iter().count(), 2);
    }

    #[test]
    fn retirement_refuses_to_block_a_rayon_worker() {
        let (result, ()) = rayon::join(retire_cpu, || ());
        assert!(result.is_err());
    }

    #[test]
    fn producer_error_closes_receive() {
        let result = run(
            |publish| {
                publish(())?;
                Err::<(), _>("trace error")
            },
            |()| Ok(()),
        );
        assert_eq!(result, Err("trace error"));
    }

    #[test]
    fn consumer_error_cancels_producer_at_next_publish() {
        let cancelled = AtomicUsize::new(0);
        let result = run(
            |publish| {
                publish(())?;
                let result = publish(());
                if result.is_err() {
                    let _ = cancelled.fetch_add(1, Relaxed);
                }
                result
            },
            |()| Err("proof error"),
        );
        assert_eq!(result, Err("proof error"));
        assert_eq!(cancelled.load(Relaxed), 1);
    }

    #[test]
    fn consumer_unwind_cancels_producer_at_handoff() {
        let result = catch_unwind(|| {
            run::<_, _, &str>(
                |publish| publish(false),
                |ready| {
                    assert!(ready, "cancel");
                    Ok(())
                },
            )
        });
        assert!(result.is_err());
    }

    // keep: (b) consumer unwind safely disposes a panicking producer payload without aborting.
    #[test]
    #[expect(
        clippy::panic,
        reason = "simulates concurrent consumer and producer panics with panicking drop"
    )]
    fn consumer_unwind_disposes_panicking_producer_payload() {
        use std::panic::panic_any;

        struct BombPayload;
        impl Drop for BombPayload {
            fn drop(&mut self) {
                panic!("producer payload drop panic");
            }
        }

        let result = catch_unwind(|| {
            run_warm::<_, _, &str>(
                |publish| {
                    publish(())?;
                    if publish(()).is_err() {
                        panic_any(BombPayload);
                    }
                    Ok(())
                },
                |()| panic!("outer consumer panic"),
            )
        });
        let payload = result.unwrap_err();
        assert_eq!(
            payload.downcast_ref::<&'static str>().copied(),
            Some("outer consumer panic")
        );
    }
}
