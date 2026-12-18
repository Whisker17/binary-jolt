use super::{
    rows, versions::RecordPolicy, ContinuationScope, DescriptorFields, RegistrationDescriptor,
};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Route {
    Single,
    AdvisedChunks,
    AdvisedSingle,
    SingleAdvice,
    #[cfg(any(test, feature = "test-utils"))]
    TestChunks,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum RecordForm {
    Empty,
    Exact,
    Declared,
}

impl DescriptorFields {
    pub(super) fn record_form(&self) -> RecordForm {
        if self.record_domains.is_empty() {
            return RecordForm::Empty;
        }
        let Some(trace_max) = self.sizes.trace_bits.checked_ilog2() else {
            return RecordForm::Declared;
        };
        let trace_max = trace_max as u8;
        let policy = RecordPolicy::Advised { trace_max };
        if self.record_domains.iter().all(|domain| {
            rows::record_domain(domain.key, &policy, trace_max).as_ref() == Ok(domain)
        }) {
            RecordForm::Exact
        } else {
            RecordForm::Declared
        }
    }

    pub(super) fn classify_route(&self) -> Option<Route> {
        match self.continuation_scope {
            ContinuationScope::SingleOnly => Some(Route::Single),
            #[cfg(any(test, feature = "test-utils"))]
            ContinuationScope::TestChunks => Some(Route::TestChunks),
            ContinuationScope::Advised => (self.program_modes == 2
                && self.configuration.zicclsm()
                && self.record_form() == RecordForm::Exact)
                .then_some(Route::AdvisedChunks),
            ContinuationScope::SingleAdvised => {
                if self.program_modes != 2 {
                    return None;
                }
                if self.configuration.xbigint() && self.record_form() == RecordForm::Exact {
                    Some(Route::AdvisedSingle)
                } else {
                    Some(Route::SingleAdvice)
                }
            }
        }
    }
}

impl RegistrationDescriptor {
    #[cfg(feature = "test-utils")]
    pub fn route(&self) -> Option<Route> {
        self.route
    }

    /// Advised continuations check the aggregate record budget before schedule selection.
    pub fn uses_joint_continuation_budget(&self) -> bool {
        self.route == Some(Route::AdvisedChunks)
    }

    /// Selects the committed Single route with advised Xbigint record domains.
    pub fn is_advised_single(&self) -> bool {
        self.route == Some(Route::AdvisedSingle)
    }

    pub fn requires_advice_envelope(&self) -> bool {
        self.uses_joint_continuation_budget() || self.is_advised_single()
    }

    pub fn supports_single_advice(&self) -> bool {
        match self.route {
            Some(Route::AdvisedChunks | Route::AdvisedSingle | Route::SingleAdvice) => true,
            Some(Route::Single) => {
                self.fields.program_modes == 2 && self.fields.configuration.xbigint()
            }
            #[cfg(any(test, feature = "test-utils"))]
            Some(Route::TestChunks) => false,
            None => false,
        }
    }

    pub fn permits_chunk_roles(&self) -> bool {
        self.fields.permits_chunk_roles()
    }
}

impl DescriptorFields {
    pub(super) fn permits_chunk_roles(&self) -> bool {
        match self.continuation_scope {
            #[cfg(any(test, feature = "test-utils"))]
            ContinuationScope::TestChunks => true,
            ContinuationScope::Advised => true,
            ContinuationScope::SingleOnly => self.configuration.m() || self.configuration.xbigint(),
            ContinuationScope::SingleAdvised => false,
        }
    }
}
