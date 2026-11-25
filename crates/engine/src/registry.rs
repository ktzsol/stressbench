//! Workload registry.
use crate::EngineError;
use std::collections::BTreeMap;
use std::sync::Arc;
use workload_api::{CONTRACT_VERSION, Descriptor, WorkloadFactory};

/// Maps workload ids to factories.
#[derive(Default)]
pub struct Registry {
    map: BTreeMap<String, Arc<dyn WorkloadFactory>>,
}

fn bad(id: &str, reason: impl Into<String>) -> EngineError {
    EngineError::BadDescriptor { id: id.to_string(), reason: reason.into() }
}

fn check(d: &Descriptor) -> Result<(), EngineError> {
    if d.contract_version != CONTRACT_VERSION {
        return Err(bad(&d.id, format!("contract_version {} != {}", d.contract_version, CONTRACT_VERSION)));
    }
    let validator = jsonschema::validator_for(&d.params_schema).map_err(|e| bad(&d.id, format!("params_schema: {e}")))?;
    if !d.default_params.is_object() {
        return Err(bad(&d.id, "default_params must be an object"));
    }
    let errs: Vec<String> = validator.iter_errors(&d.default_params).map(|e| e.to_string()).collect();
    if !errs.is_empty() {
        return Err(bad(&d.id, format!("default_params invalid: {}", errs.join("; "))));
    }
    Ok(())
}

impl Registry {
    /// Empty registry.
    pub fn new() -> Self {
        Self::default()
    }

    /// Validate and register a factory.
    pub fn register(&mut self, f: Arc<dyn WorkloadFactory>) -> Result<(), EngineError> {
        let d = f.descriptor();
        check(&d)?;
        if self.map.contains_key(&d.id) {
            return Err(EngineError::DuplicateId(d.id));
        }
        self.map.insert(d.id, f);
        Ok(())
    }

    /// Look up a factory by id.
    pub fn get(&self, id: &str) -> Option<Arc<dyn WorkloadFactory>> {
        self.map.get(id).cloned()
    }

    /// All descriptors sorted by id.
    pub fn list(&self) -> Vec<Descriptor> {
        self.map.values().map(|f| f.descriptor()).collect()
    }
}
