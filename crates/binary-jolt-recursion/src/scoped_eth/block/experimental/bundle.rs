use super::*;

impl SavedBlock {
    pub(super) fn load(pins: &Path, bundle: &Path) -> PipelineResult<Self> {
        Self::from_pin_bytes(&fs::read(pins)?, bundle)
    }

    pub(super) fn from_pin_bytes(pin_bytes: &[u8], bundle: &Path) -> PipelineResult<Self> {
        let pins: Pins = serde_json::from_slice(pin_bytes)?;
        let files = partition::load_inventory(bundle, &pins.inventory_sha256)?;
        Self::from_inventory(files, pins)
    }

    pub(super) fn from_inventory(files: BundleFiles, pins: Pins) -> PipelineResult<Self> {
        let index: Index = files.read_json("index.json")?;
        if index.format_epoch != FORMAT_EPOCH {
            return Err(PinError::Epoch.into());
        }
        if index.namespace != "Provisional" {
            return Err(PinError::Namespace.into());
        }
        index.plan.partition.check(&index.plan)?;
        let count = usize::try_from(index.plan.partition.chunk_count)?;
        // Each leaf consumes a chunk, and each merge has at least two children.
        let max_nodes = count
            .checked_mul(2)
            .and_then(|limit| limit.checked_sub(1))
            .ok_or(PinError::Partition)?;
        if index.chunk_count != index.plan.partition.chunk_count
            || index.leaf_width != index.plan.partition.leaf_width
            || index.root_pin != pins.root_pin
            || index.plan.expected_output != pins.expected_output
            || !(1..=max_nodes).contains(&index.nodes.len())
            || index.base_chunk_prove_seconds.len() != count
        {
            return Err(PinError::Results.into());
        }
        files.check_inventory(index.chunk_count, index.nodes.len(), false)?;
        Ok(Self { files, index, pins })
    }

    pub(super) fn checked_root(
        &self,
        output_hex: &str,
    ) -> PipelineResult<(usize, Vec<u8>, ScopedNodeGeometry)> {
        let root = self
            .index
            .nodes
            .len()
            .checked_sub(1)
            .ok_or(PinError::Partition)?;
        let metrics = self.index.nodes.last().ok_or(PinError::Partition)?;
        let frame = self.files.read(&node_path(root, "frame.bin"))?;
        let geometry: ScopedNodeGeometry =
            self.files.read_json(&node_path(root, "geometry.json"))?;
        if metrics["interval"] != json!([0, self.index.chunk_count])
            || metrics["frame_sha256"] != sha256(&frame)
            || metrics["executed_rows"] != geometry.executed_rows
            || metrics["padded_rows"] != geometry.padded_rows
            || geometry.executed_rows > node_rows::host_row_cap()
            || metrics["output_hex"] != output_hex
        {
            return Err(PinError::Results.into());
        }
        Ok((root, frame, geometry))
    }

    pub(super) fn roles(
        &self,
        rows: &Roles<RegistrationDescriptor>,
        base_key: &[u8],
        trusted_node_key: &[u8],
    ) -> PipelineResult<CheckedRoles> {
        CheckedRoles::load(
            rows,
            &self.pins.root_pin,
            Roles {
                base: &self.files.read("base/descriptor.bin")?,
                node: &self.files.read("node/descriptor.bin")?,
            },
            Roles {
                base: base_key,
                node: &self.files.read("node/key.bin")?,
            },
            trusted_node_key,
        )
    }

    pub(super) fn check_request(
        &self,
        request: &Request<'_>,
        index: u32,
        row: &RegistrationDescriptor,
        key: &[u8],
        execution: &ExecutionStatement,
        identity: &AdviceIdentity,
    ) -> PipelineResult<()> {
        let genesis = &execution.statement;
        if request.key != key
            || request.configuration != row.fields().configuration
            || request.chunk_count != self.index.chunk_count
            || request.chunk_cap != execution.n_max
            || request.log_T.get() != self.index.plan.trace_exponent
            || request.statement.device.memory_layout != genesis.device.memory_layout
            || request
                .statement
                .continuation
                .as_ref()
                .is_none_or(|chunk| chunk.index() != index)
        {
            return Err(PinError::Partition.into());
        }
        let device = &request.statement.device;
        if device.inputs != genesis.device.inputs || device.outputs != genesis.device.outputs {
            return Err(PinError::Results.into());
        }
        check_identity(&request.identity, identity)?;
        Ok(())
    }
}

impl BlockBase {
    pub(super) fn from_flat(saved: ProvedBlock) -> PipelineResult<Self> {
        Ok(Self {
            files: saved.files,
            rows: scoped_rows(saved.row)?,
            base_pin: saved.index.base,
            base_chunk_prove_seconds: saved.index.base_chunk_prove_seconds,
            plan: saved.index.plan,
            execution_plan: saved.execution_plan,
            frame_jef: saved.index.frame_jef,
        })
    }

    fn copy_into(&mut self, bundle: &Path) -> PipelineResult<()> {
        fs::create_dir(bundle)?;
        let mut files = BundleFiles {
            root: bundle.canonicalize()?,
            hashes: BTreeMap::new(),
        };
        for path in self.files.hashes.keys() {
            if path.starts_with("base/") || path.starts_with("chunks/") {
                files.put(path, &self.files.read(path)?)?;
            }
        }
        self.files = files;
        Ok(())
    }

    pub(super) fn frame(&mut self) -> PipelineResult<()> {
        let plan = &self.execution_plan;
        let base = CheckedBase::read(
            &self.files,
            plan,
            &self.rows.base,
            &self.base_pin,
            Role::Base.experimental_policy(),
        )?;
        base.write_node_requests(&mut self.files, plan, &self.rows.base, encode_scoped)
    }

    pub(super) fn prove_nodes(
        mut self,
        mut builder: CensusGuestBuilder,
        output: &Path,
        started: Instant,
    ) -> PipelineResult<Value> {
        let steps = self.plan.partition.tree(&self.plan)?;
        let Partition {
            chunk_count,
            leaf_width,
        } = self.plan.partition;
        let chunks = self.files.requests(chunk_count)?;
        let (output_hex, node) = {
            let requests = chunks.parse()?;
            let first = requests.first().ok_or(PinError::Partition)?;
            let output_hex = output_hex(
                &first.statement.device.outputs,
                &self.execution_plan.expected_output,
                self.plan.expected_output.len(),
            )?;
            let node = partition::build_node(&mut self.files, &mut builder, &self.rows, &requests)?;
            (output_hex, node)
        };
        let mut nodes = self.prove_tree(&steps, chunks, &node)?;
        let root = nodes.last_mut().ok_or(PinError::Partition)?;
        root["output_hex"] = json!(output_hex);
        let index = Index {
            format_epoch: FORMAT_EPOCH,
            namespace: "Provisional".to_owned(),
            root_pin: self.base_pin,
            chunk_count,
            leaf_width,
            plan: self.plan,
            frame_jef: self.frame_jef,
            base_chunk_prove_seconds: self.base_chunk_prove_seconds,
            base_shapes: node.base_shapes,
            nodes,
        };
        self.files.put_json("index.json", &index)?;
        let pins = Pins {
            inventory_sha256: partition::write_inventory(&self.files)?,
            root_pin: index.root_pin.clone(),
            expected_output: index.plan.expected_output.clone(),
        };
        fs::write(output.join("pins.json"), serde_json::to_vec_pretty(&pins)?)?;
        Ok(
            json!({"index": index, "inventory_sha256": pins.inventory_sha256, "prove_seconds": started.elapsed().as_secs_f64()}),
        )
    }

    fn prove_tree(
        &mut self,
        steps: &[Step],
        mut chunks: ChunkFrames,
        node: &BuiltNode,
    ) -> PipelineResult<Vec<Value>> {
        let base = Role::Base.experimental_admission(&self.rows.base)?;
        let scopes = NodeScopes::new(&base, &self.rows.node).map_err(wire_error)?;
        let mut frames: Vec<Option<Vec<u8>>> = Vec::with_capacity(steps.len());
        let mut nodes = Vec::with_capacity(steps.len());
        for (index, step) in steps.iter().enumerate() {
            let advice = {
                let children = step.advice(&chunks, &frames)?;
                fixture_advice(&children, &scopes)?
            };
            step.release(&mut chunks, &mut frames);
            let mut census = Value::Null;
            let started = Instant::now();
            let measured = rss::measure(|| {
                measured_node(
                    &mut self.files,
                    (index, step.interval),
                    &node.image,
                    &node.context,
                    advice,
                    Some(&mut census),
                )
            });
            log_census(step.kind(), step.interval, &census);
            let (proved, peak_rss_bytes) = measured?;
            nodes.push(json!({
                "interval": step.interval,
                "level": step.level,
                "kind": step.kind(),
                "executed_rows": proved.geometry.executed_rows,
                "padded_rows": proved.geometry.padded_rows,
                "phases": census["phases"],
                "prove_seconds": started.elapsed().as_secs_f64(),
                "peak_rss_bytes": peak_rss_bytes,
                "frame_sha256": proved.summary["frame_sha256"],
            }));
            frames.push((index + 1 < steps.len()).then_some(proved.frame));
        }
        Ok(nodes)
    }
}

impl CheckedBase {
    pub(super) fn write_node_requests(
        &self,
        files: &mut BundleFiles,
        plan: &RunPlan<Partition>,
        row: &RegistrationDescriptor,
        encode: impl Fn(EncodeRequest<'_>, &RegistrationDescriptor) -> Result<(Vec<u8>, Vec<u8>), u64>,
    ) -> PipelineResult<()> {
        let package = self.package();
        let mut genesis_log_ram = None;
        let mut export = Ok(());
        package.verify_observed(
            &self.preprocessing,
            &self.execution,
            plan.halt_pc,
            |event| {
                let VerifiedJoinEvent::Chunk {
                    index,
                    log_ram,
                    previous,
                    advice,
                    ..
                } = event
                else {
                    return;
                };
                export = std::mem::replace(&mut export, Ok(())).and_then(|()| {
                    let chunk = package.chunks.get(index).ok_or(PinError::Partition)?;
                    let incoming = if let Some((receipt, log_ram)) = previous {
                        let prior = index.checked_sub(1).ok_or(PinError::Partition)?;
                        Some(Incoming {
                            predecessor: Predecessor {
                                statement: package
                                    .chunks
                                    .get(prior)
                                    .ok_or(PinError::Partition)?
                                    .statement,
                                log_ram,
                                receipt,
                            },
                            certificate: package
                                .certificates
                                .get(prior)
                                .ok_or(PinError::Partition)?,
                        })
                    } else {
                        None
                    };
                    let (context, request) = encode(
                        EncodeRequest {
                            configuration: row.fields().configuration,
                            key: &self.key,
                            genesis: &self.execution.statement,
                            genesis_log_ram: *genesis_log_ram.get_or_insert(log_ram),
                            chunk: chunk.statement,
                            chunk_count: plan.partition.chunk_count,
                            advice: advice.ok_or(PinError::Partition)?,
                            proof: chunk.proof,
                            incoming,
                        },
                        row,
                    )
                    .map_err(wire_error)?;
                    let index = u32::try_from(index)?;
                    files.put(&chunk_path(index, "context.bin"), &context)?;
                    files.put(&chunk_path(index, "request.bin"), &request)
                });
            },
        )?;
        export?;
        for index in 0..plan.partition.chunk_count {
            let statement = chunk_path(index, "statement.bin");
            fs::remove_file(files.root.join(&statement))?;
            let _ = files.hashes.remove(&statement);
        }
        Ok(())
    }
}

impl BlockBase {
    pub(super) fn load_for_nodes(
        suite: HashSuite,
        pins: &Path,
        bundle: &Path,
        staged_bundle: &Path,
    ) -> PipelineResult<Self> {
        let pin_bytes = fs::read(pins)?;
        let shape: Value = serde_json::from_slice(&pin_bytes)?;
        if shape.get("base").is_some() {
            let saved =
                ProvedBlock::load_pinned(suite, serde_json::from_slice(&pin_bytes)?, bundle)?;
            check_node_output(&saved.execution_plan.expected_output)?;
            let mut base = BlockBase::from_flat(saved)?;
            base.copy_into(staged_bundle)?;
            base.frame()?;
            Ok(base)
        } else {
            let saved = SavedBlock::from_pin_bytes(&pin_bytes, bundle)?;
            let plan = execution_plan(&saved.index.plan, saved.index.frame_jef)?;
            let rows = scoped_rows(base_row(suite)?)?;
            saved.verify_base(&plan, &rows)?;
            let mut base = BlockBase {
                files: saved.files,
                rows,
                base_pin: saved.pins.root_pin,
                base_chunk_prove_seconds: saved.index.base_chunk_prove_seconds,
                plan: saved.index.plan,
                execution_plan: plan,
                frame_jef: saved.index.frame_jef,
            };
            base.copy_into(staged_bundle)?;
            Ok(base)
        }
    }
}

impl SavedBlock {
    fn verify_base(
        &self,
        plan: &RunPlan<Partition>,
        rows: &Roles<RegistrationDescriptor>,
    ) -> PipelineResult<()> {
        let files = &self.files;
        let key = files.read("base/key.bin")?;
        let node_key = files.read("node/key.bin")?;
        let roles = self.roles(rows, &key, &node_key)?;
        let row = &rows.base;
        let (execution, identity) = execution(
            &files.read("base/image.elf")?,
            &files.read("base/advice.bin")?,
            plan,
            roles.base.admission(),
            &key,
        )?;
        let chunk_frames = files.requests(self.index.chunk_count)?;
        let requests = chunk_frames.parse()?;
        let (first, rest) = requests.split_first().ok_or(PinError::Partition)?;
        let _ = BasePackage::checked(
            files,
            &requests,
            row,
            &key,
            &execution,
            plan.trace_exponent,
            &identity,
        )?;
        let node = roles.node.key().ok_or(PinError::Key(Role::Node))?.digest();
        let verified = verify_requests_cached(
            first,
            rest,
            ContextKeys::Node(node),
            &mut None,
            KeyRoute::Framed(roles.base.admission()),
            |_| {},
        )
        .map_err(wire_error)?;
        let receipt = verified.receipt();
        expect_interval(receipt, [0, self.index.chunk_count])?;
        if receipt.right
            != (Port::Completion {
                final_pc: plan.halt_pc,
            })
        {
            return Err(PinError::Results.into());
        }
        Ok(())
    }
}
