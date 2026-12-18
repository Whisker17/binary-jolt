use super::*;

impl ResidentJointDispatch {
    /// Preload all `cuda/bitz/tree/ticks_device.cuh` kernels on the current device.
    #[expect(unsafe_code, reason = "CUDA kernel preload has no memory arguments")]
    pub(crate) fn preload(ctx: &ProofContext) -> Result<(), BitzError> {
        ctx.launch("BitZ ticks preload", std::iter::empty(), |_| {
            // SAFETY: current device is selected and the preload has no pointer args.
            unsafe { binary_jolt_preload_bitz_ticks() }
        })?;
        Ok(())
    }

    /// Refresh the invocation header, zero status/state/ledger, bind all cursor
    /// pointers/capacities, and install T's callback on device with 0 H2D bytes.
    ///
    /// # Safety
    /// `stream` must be a valid CUDA stream and all addresses in `ctx`/`addrs`
    /// and `common_addr` must reference live device leases.
    #[expect(
        unsafe_code,
        reason = "launches ticks_device.cuh invocation initializer on a checked device stream"
    )]
    pub(crate) unsafe fn init_invocation(
        stream: *mut c_void,
        ctx: &DeviceTickContext,
        addrs: &TickArenaAddresses,
        header: &DeviceHeader,
        common_addr: u64,
    ) -> Result<(), JointError> {
        // SAFETY: `ctx` and `header` are valid stack structs copied by value by the CUDA launcher,
        // and every device address in `addrs` and `common_addr` points into checked arena leases.
        let code = unsafe {
            binary_jolt_bitz_ticks_init_invocation(
                stream,
                ptr::from_ref(ctx),
                ptr::from_ref(header),
                addrs.status,
                addrs.bitz_fields,
                addrs.bitz_nonces,
                addrs.shared_fields,
                addrs.shared_nonces,
                addrs.challenges,
                addrs.ledger,
                addrs.context,
                common_addr,
            )
        };
        if code != 0 {
            return Err(JointError::DeviceLatch(code as u32));
        }
        called("binary_jolt_launch_bitz_ticks_init");
        Ok(())
    }

    /// Capture on cold misses (registering the Keccak [`Submission`] and allocation
    /// generation), submit through the Keccak flight guard on both cold and warm
    /// replays, execute the single proof, status, cursor, and ledger drain,
    /// complete the Keccak [`Submission`], and verify launch and drain
    /// [`DeviceTelemetry`] invariants.
    ///
    /// # Safety
    /// `stream` must be a live non-capturing CUDA stream whose leased arena,
    /// BitZ, and Keccak buffers remain valid through graph completion and drain.
    #[expect(
        unsafe_code,
        reason = "manages CUDA graph capture, K2 Submission lifecycle, and single completion drain"
    )]
    pub(crate) unsafe fn execute_and_drain(
        stream: *mut c_void,
        cache: &mut GraphCache,
        targets: JointCaptureTargets<'_, '_>,
        addrs: &TickArenaAddresses,
        proof_generation: u64,
        reused: bool,
    ) -> Result<(TransferCounters, ResidentDrain), JointError> {
        if !reused || cache.cached_exec_mut().is_none() {
            let mut bound = targets.keccak.bound.take().ok_or(JointError::Order)?;
            let allocation_generation = bound.generation();
            // SAFETY: `stream` is a live CUDA stream owned by this launch scope.
            let begin = unsafe { binary_jolt_bitz_ticks_graph_begin(stream) };
            if begin != 0 {
                return Err(JointError::DeviceLatch(begin as u32));
            }
            let recorded = capturing(|| {
                // SAFETY: thread-local capture is active on `stream` and all leases remain live.
                unsafe { Self::record_joint_capture(stream, &mut bound, &targets) }
            });
            let mut raw = ptr::null_mut();
            // SAFETY: `stream` is still in thread-local capture mode; `raw` is a valid out-pointer.
            let end = unsafe { binary_jolt_bitz_ticks_graph_end(stream, &raw mut raw) };
            if let Err(err) = recorded {
                if !raw.is_null() {
                    // SAFETY: `raw` was returned by `binary_jolt_bitz_ticks_graph_end` and is unused.
                    unsafe { binary_jolt_bitz_ticks_graph_destroy(raw) };
                }
                return Err(err);
            }
            if end != 0 || raw.is_null() {
                if !raw.is_null() {
                    // SAFETY: `raw` was returned by `binary_jolt_bitz_ticks_graph_end` on error.
                    unsafe { binary_jolt_bitz_ticks_graph_destroy(raw) };
                }
                return Err(JointError::DeviceLatch(end as u32));
            }
            let submission = match bound.finish_recording() {
                Ok(submission) => submission,
                Err(err) => {
                    // SAFETY: `raw` was instantiated on this call and never launched.
                    unsafe { binary_jolt_bitz_ticks_graph_destroy(raw) };
                    return Err(JointError::Producer(format!("k finish_recording: {err}")));
                }
            };
            cache.store_exec(CapturedGraph {
                raw,
                submission,
                allocation_generation,
            });
        }

        let exec = cache.cached_exec_mut().ok_or(JointError::Order)?;
        let exec_raw = exec.raw();
        let allocation_generation = exec.allocation_generation;
        if targets
            .keccak
            .bound
            .as_ref()
            .is_some_and(|bound| bound.generation() != allocation_generation)
        {
            return Err(JointError::Generation);
        }
        let before_launch = DeviceTelemetry::local();
        let mut launch_code = 0i32;
        exec.submission
            .submit(
                allocation_generation,
                targets.keccak.plan,
                |launch_stream| {
                    // SAFETY: `exec_raw` is a live executable graph owned by `cache` and all leases
                    // match the validated structural key and concrete device addresses.
                    let code = unsafe {
                        binary_jolt_bitz_ticks_graph_launch(
                            launch_stream as usize as *mut c_void,
                            exec_raw,
                        )
                    };
                    if code != 0 {
                        launch_code = code;
                        return Err(KeccakGkrError::Order("joint graph launch failed"));
                    }
                    called("cudaGraphLaunch");
                    Ok(())
                },
            )
            .map_err(|err| {
                if launch_code != 0 {
                    JointError::DeviceLatch(launch_code as u32)
                } else {
                    JointError::Producer(format!("k submission submit: {err}"))
                }
            })?;
        let launch_delta = DeviceTelemetry::local().since(before_launch);
        if launch_delta.launches == 0
            || (reused && launch_delta.h2d_bytes != 0)
            || launch_delta.d2h_bytes != 0
        {
            let _ = exec.submission.complete(
                allocation_generation,
                Err(KeccakGkrError::Order("telemetry invariant")),
            );
            return Err(JointError::Order);
        }

        let before_drain = DeviceTelemetry::local();
        // `addrs.status` carries the first-error latch across joint ticks and Keccak's terminal status
        // merged on device by `tick_merge_status` right after Keccak's `Phase::Tail` (`finish_proof`).
        // SAFETY: `stream` has the launched graph queued; `copy_drain_raw` copies exact
        // status, cursor counts, proof wire, and ledger bytes and synchronizes once.
        let raw_drain = unsafe { Self::copy_drain_raw(stream, addrs) };
        let completion = match &raw_drain {
            Ok((status_word, ..)) => Ok(*status_word),
            Err(_) => Err(KeccakGkrError::Order("joint proof drain failed")),
        };
        let complete_res = exec
            .submission
            .complete(allocation_generation, completion)
            .map_err(|err| JointError::Producer(format!("k submission complete: {err}")));
        let (status_word, cursors, bitz_wire, shared_wire, ledger_bytes) = raw_drain?;
        if status_word != 0 {
            return Err(JointError::DeviceLatch(status_word));
        }
        complete_res?;

        let drain_delta = DeviceTelemetry::local().since(before_drain);
        let expected_proof = addrs.bitz_wire_bytes + addrs.shared_wire_bytes;
        let expected_receipt = addrs.receipt_drain_bytes();
        if drain_delta.h2d_bytes != 0 || drain_delta.d2h_bytes != expected_proof + expected_receipt
        {
            return Err(JointError::Order);
        }
        let counters = TransferCounters {
            cold_h2d_bytes: if reused { 0 } else { launch_delta.h2d_bytes },
            warm_h2d_bytes: if reused { launch_delta.h2d_bytes } else { 0 },
            intermediate_d2h_bytes: launch_delta.d2h_bytes,
            non_proof_d2h_bytes: launch_delta.d2h_bytes,
            proof_drain_bytes: expected_proof,
            receipt_drain_bytes: expected_receipt,
        };
        let drain = ResidentDrain::from_device_bytes(
            targets.plan,
            proof_generation,
            status_word,
            cursors,
            &bitz_wire,
            &shared_wire,
            &ledger_bytes,
        )?;
        Ok((counters, drain))
    }

    /// Record the full lowered joint command stream on `stream`, starting at
    /// command 0 (`OP_BITZ_HEAD`) and interleaving BitZ boundaries, Keccak
    /// `BoundPlan::record_next` phases, suffix rounds, and terminal checks.
    #[expect(
        unsafe_code,
        reason = "records checked CUDA FFI launches and K2 BoundPlan phases into one capture stream"
    )]
    unsafe fn record_joint_capture(
        stream: *mut c_void,
        bound: &mut BoundPlan<'_>,
        targets: &JointCaptureTargets<'_, '_>,
    ) -> Result<(), JointError> {
        let stream_u64 = stream as usize as u64;
        let generation = bound.generation();
        let mut layer_ctx = *targets.ctx;
        let mut layer_challenge_base: Option<u32> = None;

        for (index, cmd) in targets.plan.device_commands().iter().enumerate() {
            let cmd_index = u32::try_from(index).map_err(|_| JointError::Overflow)?;
            if cmd.bitz_layer != ABSENT_LAYER {
                layer_ctx.active_bitz_layer = u32::from(cmd.bitz_layer);
            }
            if cmd.keccak_layer != ABSENT_LAYER {
                layer_ctx.active_keccak_layer = u32::from(cmd.keccak_layer);
            }
            match cmd.op {
                OP_COLUMNS | OP_SLOTS => {
                    // SAFETY: `layer_ctx` and `duplex_addr` address live arena/session leases;
                    // grinds PoW nonce into `bitz_nonce_out` and squeezes challenges on duplex.
                    let code = unsafe {
                        binary_jolt_bitz_ticks_draw_bitz(
                            stream,
                            &raw const layer_ctx,
                            targets.keccak.duplex_addr,
                            cmd_index,
                            0,
                        )
                    };
                    if code != 0 {
                        return Err(JointError::DeviceLatch(code as u32));
                    }
                }
                OP_ROOTS => {
                    // SAFETY: `layer_ctx`, `duplex_addr`, and `bitz_roots_addr` address live
                    // leases; writes asserted roots to `bitz_field_out` and absorbs into duplex.
                    let code = unsafe {
                        binary_jolt_bitz_ticks_publish_fields(
                            stream,
                            &raw const layer_ctx,
                            targets.keccak.duplex_addr,
                            cmd_index,
                            targets.bitz_roots_addr,
                        )
                    };
                    if code != 0 {
                        return Err(JointError::DeviceLatch(code as u32));
                    }
                }
                OP_KECCAK_HEAD => {
                    if bound.phase() != Phase::Head {
                        return Err(JointError::Order);
                    }
                    // SAFETY: capture is active and Keccak leases are valid through replay.
                    unsafe { bound.record_next(stream_u64, generation) }
                        .map_err(|e| JointError::Producer(format!("k head: {e}")))?;
                    // SAFETY: `layer_ctx` addresses live arena leases on the captured stream.
                    unsafe {
                        Self::record_receipt(
                            stream,
                            &layer_ctx,
                            cmd_index,
                            cmd.op,
                            cmd.expected_receipt_layer(),
                            cmd.expected_receipt_round(),
                        )?;
                    }
                }
                OP_KECCAK_LAYER => {
                    let layer = u32::from(cmd.keccak_layer);
                    if targets.plan.is_keccak_ticked(layer)
                        || bound.phase() != Phase::Prologue(layer)
                    {
                        return Err(JointError::Order);
                    }
                    for expected in [
                        Phase::Prologue(layer),
                        Phase::Rounds(layer),
                        Phase::Terminals(layer),
                    ] {
                        if bound.phase() != expected {
                            return Err(JointError::Order);
                        }
                        // SAFETY: capture is active and Keccak leases remain valid.
                        unsafe { bound.record_next(stream_u64, generation) }
                            .map_err(|e| JointError::Producer(format!("k layer {layer}: {e}")))?;
                    }
                    // SAFETY: `layer_ctx` addresses live arena leases on the captured stream.
                    unsafe {
                        Self::record_receipt(stream, &layer_ctx, cmd_index, cmd.op, layer, 0)?;
                    }
                }
                OP_BEGIN_LAYER => {
                    layer_challenge_base = None;
                    if cmd.bitz_layer != ABSENT_LAYER {
                        // SAFETY: capture is active and folded forest setup leases remain live.
                        unsafe {
                            targets
                                .bitz_batch
                                .enqueue_setup(stream, usize::from(cmd.bitz_layer))?;
                        }
                    }
                    if cmd.keccak_layer == ABSENT_LAYER {
                        // SAFETY: `layer_ctx` and `bitz_claim_addr` point into checked device leases.
                        let code = unsafe {
                            binary_jolt_bitz_ticks_begin_layer(
                                stream,
                                &raw const layer_ctx,
                                u32::from(cmd.bitz_layer),
                                u32::from(ABSENT_LAYER),
                                targets.bitz_claim_addr,
                                0,
                                0,
                                0,
                            )
                        };
                        if code != 0 {
                            return Err(JointError::DeviceLatch(code as u32));
                        }
                    }
                    // SAFETY: `layer_ctx` addresses live arena leases on the captured stream.
                    unsafe {
                        Self::record_receipt(
                            stream,
                            &layer_ctx,
                            cmd_index,
                            cmd.op,
                            cmd.expected_receipt_layer(),
                            0,
                        )?;
                    }
                }
                OP_BIND_INPUT => {
                    // SAFETY: `layer_ctx`, `duplex_addr`, and `bitz_claim_addr` address live
                    // leases; binds layer input claim into duplex before the Keccak prologue.
                    let code = unsafe {
                        binary_jolt_bitz_ticks_publish_fields(
                            stream,
                            &raw const layer_ctx,
                            targets.keccak.duplex_addr,
                            cmd_index,
                            targets.bitz_claim_addr,
                        )
                    };
                    if code != 0 {
                        return Err(JointError::DeviceLatch(code as u32));
                    }
                }
                OP_PROLOGUE => {
                    let layer = u32::from(cmd.keccak_layer);
                    if bound.phase() != Phase::Prologue(layer) {
                        return Err(JointError::Order);
                    }
                    // SAFETY: capture is active and Keccak leases remain valid.
                    unsafe { bound.record_next(stream_u64, generation) }
                        .map_err(|e| JointError::Producer(format!("k prologue {layer}: {e}")))?;
                    let (_, _, [prod_addr, alpha0_addr, alpha1_addr]) =
                        bound.tick_result().ok_or(JointError::Order)?;
                    // SAFETY: `layer_ctx`, `bitz_claim_addr`, and Keccak prologue result slots are live.
                    let code = unsafe {
                        binary_jolt_bitz_ticks_begin_layer(
                            stream,
                            &raw const layer_ctx,
                            u32::from(cmd.bitz_layer),
                            layer,
                            targets.bitz_claim_addr,
                            prod_addr,
                            alpha0_addr,
                            alpha1_addr,
                        )
                    };
                    if code != 0 {
                        return Err(JointError::DeviceLatch(code as u32));
                    }
                    // SAFETY: `layer_ctx` addresses live arena leases on the captured stream.
                    unsafe {
                        Self::record_receipt(stream, &layer_ctx, cmd_index, cmd.op, layer, 0)?;
                    }
                }
                OP_ROUND => {
                    let base_ch = *layer_challenge_base.get_or_insert(cmd.challenges_start);
                    let bitz_step = cmd.step_bits & 0x0f;
                    let keccak_step = (cmd.step_bits >> 4) & 0x0f;
                    let round_binding = |round| BitzBatchStepBinding {
                        layer_idx: usize::from(cmd.bitz_layer),
                        kind: BitzBatchStepKind::Round(round),
                        challenges_base: targets.challenges_addr,
                        base_challenge_index: base_ch,
                        global_addr: targets.bitz_claim_addr,
                        children_addr: targets.children_addr,
                    };
                    match keccak_step {
                        0 | 1 => {
                            if cmd.arg0 == 0 {
                                if cmd.bitz_layer != ABSENT_LAYER && bitz_step < 2 {
                                    // SAFETY: populates `global[0..6]` with round 0's raw quartic
                                    // via `folded::enqueue` + `batch::launch` before the Keccak rounds.
                                    unsafe {
                                        targets
                                            .bitz_batch
                                            .enqueue_step(stream, round_binding(0))?;
                                    }
                                }
                                let layer = u32::from(cmd.keccak_layer);
                                if bound.phase() != Phase::Rounds(layer) {
                                    return Err(JointError::Order);
                                }
                                // SAFETY: capture is active; Keccak invokes `tick_keccak_bind` for
                                // every active Keccak round and advances `cmd_cursor` on device.
                                unsafe { bound.record_next(stream_u64, generation) }.map_err(
                                    |e| JointError::Producer(format!("k rounds {layer}: {e}")),
                                )?;
                            } else if cmd.bitz_layer != ABSENT_LAYER && bitz_step < 2 {
                                // The monolithic Keccak `Phase::Rounds` runs all `y_vars + 11` Keccak
                                // rounds in one `record_next` call without yielding between rounds;
                                // fail closed instead of reading stale round-0 `global[1..6]`.
                                return Err(JointError::Order);
                            }
                        }
                        2 => {
                            if cmd.bitz_layer != ABSENT_LAYER && bitz_step < 2 {
                                // SAFETY: populates `global[0..6]` with this suffix round's raw
                                // quartic via `folded::enqueue` + `batch::launch` before reading.
                                unsafe {
                                    targets
                                        .bitz_batch
                                        .enqueue_step(stream, round_binding(cmd.arg0 as usize))?;
                                }
                            }
                            // SAFETY: `layer_ctx` and `duplex_addr` reference checked device leases.
                            let code = unsafe {
                                binary_jolt_bitz_ticks_suffix_step(
                                    stream,
                                    &raw const layer_ctx,
                                    targets.keccak.duplex_addr,
                                    cmd.arg0,
                                )
                            };
                            if code != 0 {
                                return Err(JointError::DeviceLatch(code as u32));
                            }
                        }
                        _ => {
                            if cmd.bitz_layer != ABSENT_LAYER && bitz_step < 2 {
                                // SAFETY: populates `global[0..6]` with this standalone round's
                                // raw quartic via `folded::enqueue` + `batch::launch` before reading.
                                unsafe {
                                    targets
                                        .bitz_batch
                                        .enqueue_step(stream, round_binding(cmd.arg0 as usize))?;
                                }
                            }
                            // SAFETY: `layer_ctx` and `duplex_addr` reference checked device leases;
                            // writes standalone BitZ EqFactored wire and nonce before advancing.
                            let code = unsafe {
                                binary_jolt_bitz_ticks_standalone_round(
                                    stream,
                                    &raw const layer_ctx,
                                    targets.keccak.duplex_addr,
                                    cmd_index,
                                    cmd.arg0,
                                )
                            };
                            if code != 0 {
                                return Err(JointError::DeviceLatch(code as u32));
                            }
                        }
                    }
                }
                OP_CHILDREN => {
                    if cmd.bitz_layer != ABSENT_LAYER {
                        // SAFETY: runs `BatchPhase::Finish` via `folded::enqueue` + `batch::launch`
                        // to populate `slots[0..4]` (`children_addr`) before publishing children.
                        unsafe {
                            targets.bitz_batch.enqueue_step(
                                stream,
                                BitzBatchStepBinding {
                                    layer_idx: usize::from(cmd.bitz_layer),
                                    kind: BitzBatchStepKind::Finish,
                                    challenges_base: targets.challenges_addr,
                                    base_challenge_index: layer_challenge_base.unwrap_or(0),
                                    global_addr: targets.bitz_claim_addr,
                                    children_addr: targets.children_addr,
                                },
                            )?;
                        }
                    }
                    // SAFETY: `layer_ctx`, `duplex_addr`, and `children_addr` address live leases;
                    // stages BitZ children, writes them to `bitz_field_out`, and absorbs them into
                    // the live duplex before the Keccak `Phase::Terminals` (verifier gkr.rs order).
                    let code = unsafe {
                        binary_jolt_bitz_ticks_publish_fields(
                            stream,
                            &raw const layer_ctx,
                            targets.keccak.duplex_addr,
                            cmd_index,
                            targets.children_addr,
                        )
                    };
                    if code != 0 {
                        return Err(JointError::DeviceLatch(code as u32));
                    }
                }
                OP_TERMINALS => {
                    let layer = u32::from(cmd.keccak_layer);
                    if bound.phase() != Phase::Terminals(layer) {
                        return Err(JointError::Order);
                    }
                    // Read the Keccak terminal triple addresses before `record_next` advances
                    // `Phase::Terminals(layer)` -> `Phase::Beta(layer)`.
                    let (_, _, [t0_addr, t1_addr, t2_addr]) =
                        bound.tick_result().ok_or(JointError::Order)?;
                    // SAFETY: capture is active and Keccak leases remain valid.
                    unsafe { bound.record_next(stream_u64, generation) }
                        .map_err(|e| JointError::Producer(format!("k terminals {layer}: {e}")))?;
                    // SAFETY: `layer_ctx`, `children_addr`, and Keccak terminal/weight slots are live.
                    let load = unsafe {
                        binary_jolt_bitz_ticks_load_terminals(
                            stream,
                            &raw const layer_ctx,
                            targets.children_addr,
                            t0_addr,
                            t1_addr,
                            t2_addr,
                            targets.keccak.k_old_eq_addr,
                            targets.keccak.k_weight_addr,
                            targets.keccak.k_kappa_addr,
                        )
                    };
                    if load != 0 {
                        return Err(JointError::DeviceLatch(load as u32));
                    }
                    // SAFETY: `layer_ctx` addresses live arena leases on the captured stream.
                    unsafe {
                        Self::record_receipt(stream, &layer_ctx, cmd_index, cmd.op, layer, 0)?;
                    }
                }
                OP_CHECK => {
                    let shared = u32::from(cmd.keccak_layer != ABSENT_LAYER);
                    // SAFETY: `layer_ctx` references live arena leases; `tick_boundary_check`
                    // verifies the combined terminal claim and records the `OP_CHECK` receipt.
                    let chk = unsafe {
                        binary_jolt_bitz_ticks_boundary_check(stream, &raw const layer_ctx, shared)
                    };
                    if chk != 0 {
                        return Err(JointError::DeviceLatch(chk as u32));
                    }
                }
                OP_SELECTOR => {
                    // SAFETY: `layer_ctx`, `duplex_addr`, and `bitz_claim_addr` address live leases;
                    // grinds selector PoW into `bitz_nonce_out`, squeezes the 2-element selector on
                    // the live duplex, and folds children into the next claim before Keccak `Phase::Beta`.
                    let code = unsafe {
                        binary_jolt_bitz_ticks_draw_bitz(
                            stream,
                            &raw const layer_ctx,
                            targets.keccak.duplex_addr,
                            cmd_index,
                            targets.bitz_claim_addr,
                        )
                    };
                    if code != 0 {
                        return Err(JointError::DeviceLatch(code as u32));
                    }
                }
                OP_BETA => {
                    let layer = u32::from(cmd.keccak_layer);
                    if bound.phase() != Phase::Beta(layer) {
                        return Err(JointError::Order);
                    }
                    // SAFETY: capture is active and Keccak leases remain valid.
                    unsafe { bound.record_next(stream_u64, generation) }
                        .map_err(|e| JointError::Producer(format!("k beta {layer}: {e}")))?;
                    // SAFETY: `layer_ctx` addresses live arena leases on the captured stream.
                    unsafe {
                        Self::record_receipt(stream, &layer_ctx, cmd_index, cmd.op, layer, 0)?;
                    }
                }
                OP_LEAVES => {
                    // SAFETY: `layer_ctx`, `duplex_addr`, and `bitz_leaves_addr` address live
                    // leases; writes leaf evaluations to `bitz_field_out` and absorbs into duplex.
                    let code = unsafe {
                        binary_jolt_bitz_ticks_publish_fields(
                            stream,
                            &raw const layer_ctx,
                            targets.keccak.duplex_addr,
                            cmd_index,
                            targets.bitz_leaves_addr,
                        )
                    };
                    if code != 0 {
                        return Err(JointError::DeviceLatch(code as u32));
                    }
                }
                OP_KECCAK_TAIL => {
                    if bound.phase() != Phase::Tail {
                        return Err(JointError::Order);
                    }
                    // SAFETY: capture is active and Keccak leases remain valid.
                    unsafe { bound.record_next(stream_u64, generation) }
                        .map_err(|e| JointError::Producer(format!("k tail: {e}")))?;
                    // SAFETY: `layer_ctx` and `k_status_addr` address live arena/Keccak control
                    // leases; merges the Keccak `finish_proof` status into the joint first-error latch.
                    let merge = unsafe {
                        binary_jolt_bitz_ticks_merge_status(
                            stream,
                            &raw const layer_ctx,
                            targets.keccak.k_status_addr,
                        )
                    };
                    if merge != 0 {
                        return Err(JointError::DeviceLatch(merge as u32));
                    }
                    // SAFETY: `layer_ctx` addresses live arena leases on the captured stream.
                    unsafe {
                        Self::record_receipt(
                            stream,
                            &layer_ctx,
                            cmd_index,
                            cmd.op,
                            u32::from(ABSENT_LAYER),
                            0,
                        )?;
                    }
                }
                _ => {
                    // SAFETY: `layer_ctx` addresses live arena leases on the captured stream.
                    unsafe {
                        Self::record_receipt(
                            stream,
                            &layer_ctx,
                            cmd_index,
                            cmd.op,
                            cmd.expected_receipt_layer(),
                            cmd.expected_receipt_round(),
                        )?;
                    }
                }
            }
        }
        if targets.plan.has_keccak_section() && bound.phase() != Phase::Finished {
            return Err(JointError::Order);
        }
        Ok(())
    }

    #[expect(
        unsafe_code,
        reason = "records a single verified boundary receipt on the captured device stream"
    )]
    unsafe fn record_receipt(
        stream: *mut c_void,
        ctx: &DeviceTickContext,
        cmd_index: u32,
        op: u32,
        layer: u32,
        round: u32,
    ) -> Result<(), JointError> {
        // SAFETY: `ctx` addresses live arena leases and `stream` is actively capturing.
        let rec = unsafe {
            binary_jolt_bitz_ticks_record_receipt(
                stream,
                ptr::from_ref(ctx),
                cmd_index,
                op,
                layer,
                round,
            )
        };
        if rec != 0 {
            return Err(JointError::DeviceLatch(rec as u32));
        }
        Ok(())
    }

    #[expect(
        unsafe_code,
        reason = "copies exact proof drain, cursor counts, and ledger at the single completion fence"
    )]
    unsafe fn copy_drain_raw(
        stream: *mut c_void,
        addrs: &TickArenaAddresses,
    ) -> Result<RawDrainTuple, JointError> {
        let mut status_word = 0u32;
        let mut cursors = DeviceCursorCounts::default();
        let mut bitz_wire = vec![0u8; addrs.bitz_wire_bytes as usize];
        let mut shared_wire = vec![0u8; addrs.shared_wire_bytes as usize];
        let mut ledger_bytes = vec![0u8; addrs.ledger_bytes as usize];
        let bitz_ptr = if bitz_wire.is_empty() {
            ptr::null_mut()
        } else {
            bitz_wire.as_mut_ptr()
        };
        let shared_ptr = if shared_wire.is_empty() {
            ptr::null_mut()
        } else {
            shared_wire.as_mut_ptr()
        };
        let ledger_ptr = if ledger_bytes.is_empty() {
            ptr::null_mut()
        } else {
            ledger_bytes.as_mut_ptr()
        };
        // SAFETY: every host buffer matches its exact byte count and every device address
        // was bounds-checked in `bind_arena`; `copy_drain` synchronizes `stream` before returning.
        let code = unsafe {
            binary_jolt_bitz_ticks_copy_drain(
                stream,
                addrs.status,
                addrs.cursors,
                addrs.bitz_fields,
                addrs.bitz_wire_bytes,
                addrs.shared_fields,
                addrs.shared_wire_bytes,
                addrs.ledger,
                addrs.ledger_bytes,
                &raw mut status_word,
                &raw mut cursors,
                bitz_ptr,
                shared_ptr,
                ledger_ptr,
            )
        };
        if code != 0 {
            return Err(JointError::DeviceLatch(code as u32));
        }
        let total_d2h = (addrs.receipt_drain_bytes() as usize)
            .saturating_add(bitz_wire.len())
            .saturating_add(shared_wire.len());
        copied(MEMCPY_DEVICE_TO_HOST, total_d2h);
        called("cudaStreamSynchronize");
        Ok((status_word, cursors, bitz_wire, shared_wire, ledger_bytes))
    }
}
