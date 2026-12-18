impl<S: Subscriber + for<'a> LookupSpan<'a>> Layer<S> for Recorder {
    fn on_new_span(&self, attributes: &Attributes<'_>, id: &Id, context: Context<'_, S>) {
        let Some(span) = context.span(id) else {
            return;
        };
        let name = attributes.metadata().name();
        // Keep the benchmark's stage paths and exclusive CPU roots stable.
        if name == "rv64i.prove" {
            return;
        }
        let prover_span =
            name.starts_with(ROOT) || name.starts_with("mext.") || name.starts_with("bitz.");
        let parent = span.parent().and_then(|parent| {
            parent
                .extensions()
                .get::<Open>()
                .map(|open| (Arc::clone(&open.key), open.site.clone(), open.grind))
        });
        let cpu_root = parent.is_none();
        let inherited = parent.as_ref().and_then(|(_, _, grind)| *grind);
        let mut site = if name == "whir.site" {
            Site::default()
        } else {
            parent
                .as_ref()
                .map_or_else(Site::default, |(_, site, _)| site.clone())
        };
        attributes.record(&mut site);
        let segment = site.segment(name);
        let key: Arc<str> = match parent {
            Some((parent, _, _)) => format!("{parent}/{segment}").into(),
            None if prover_span => name.into(),
            None => return,
        };
        let grind = if name == "whir.grind_site" || (name == "pow.search" && inherited.is_none()) {
            let mut fields = GrindFields::default();
            attributes.record(&mut fields);
            Some(self.0.grind(Arc::clone(&key), fields))
        } else {
            inherited
        };
        // Registers the key now, so keys print in the order they first open.
        self.0.with(&key, |_| {});
        // Prover stage spans begin outside CUDA ledger locks.
        let boundary = prover_span || name.starts_with("whir.");
        span.extensions_mut().insert(Open {
            key,
            created: Instant::now(),
            entered: None,
            depth: 0,
            cpu_root,
            cpu_pending: None,
            grind,
            site,
            boundary,
            active: None,
        });
    }

    fn on_record(&self, id: &Id, values: &Record<'_>, context: Context<'_, S>) {
        let Some(span) = context.span(id) else {
            return;
        };
        let grind = span.extensions().get::<Open>().and_then(|open| open.grind);
        if span.name() == "pow.search" {
            if let Some(index) = grind {
                self.0
                    .with_grind(index, |grind| values.record(&mut grind.fields));
            }
        }
    }

    fn on_enter(&self, id: &Id, context: Context<'_, S>) {
        if let Some(span) = context.span(id) {
            if let Some(open) = span.extensions_mut().get_mut::<Open>() {
                if open.depth == 0 {
                    if open.boundary {
                        open.active = self.0.begin();
                    }
                    open.entered = Some(Instant::now());
                    if open.cpu_root {
                        if let Some(cpu) = &self.0.cpu {
                            open.cpu_pending =
                                Some(cpu.lock().unwrap_or_else(PoisonError::into_inner).enter(id));
                        }
                    }
                }
                open.depth += 1;
            }
        }
    }

    fn on_exit(&self, id: &Id, context: Context<'_, S>) {
        if let Some(span) = context.span(id) {
            if let Some(open) = span.extensions_mut().get_mut::<Open>() {
                open.depth = open.depth.saturating_sub(1);
                if open.depth == 0 {
                    if let Some(entered) = open.entered.take() {
                        let busy = entered.elapsed();
                        if let (Some(cpu), Some(pending)) = (&self.0.cpu, open.cpu_pending.take()) {
                            cpu.lock()
                                .unwrap_or_else(PoisonError::into_inner)
                                .exit(id, &open.key, pending, busy);
                        }
                    }
                    if let Some(active) = open.active.take() {
                        self.0.end(active, Arc::clone(&open.key), open.site.clone());
                    }
                }
            }
        }
    }

    fn on_close(&self, id: Id, context: Context<'_, S>) {
        if let Some(span) = context.span(&id) {
            if let Some(open) = span.extensions_mut().remove::<Open>() {
                let wall = open.created.elapsed();
                if let Some(index) = open.grind {
                    self.0.with_grind(index, |grind| match span.name() {
                        "pow.search" => grind.search = Some(wall),
                        "whir.grind_site" => grind.transaction = Some(wall),
                        _ => {}
                    });
                }
                self.0.with(&open.key, |total| {
                    total.wall += wall;
                    total.count += 1;
                });
            }
        }
    }
}
