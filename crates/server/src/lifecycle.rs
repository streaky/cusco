use crate::{Error, InferenceEngine, ModelCatalog, ModelRecord, state_err};
use parking_lot::Mutex;
use sha2::{Digest, Sha256};
use std::{collections::HashMap, fs, io::Read, path::PathBuf, sync::Arc};

#[derive(Clone)]
pub struct ModelLifecycleService {
    state: Arc<Mutex<State>>,
    operation: Arc<Mutex<()>>,
    engine: Arc<dyn InferenceEngine>,
    catalog: Arc<Mutex<Option<ModelCatalog>>>,
    model_directory: Arc<Mutex<PathBuf>>,
}

struct State {
    models: HashMap<String, ModelRecord>,
    next_epoch: u64,
}

impl ModelLifecycleService {
    pub fn new(engine: Arc<dyn InferenceEngine>) -> Self {
        Self {
            state: Arc::new(Mutex::new(State {
                models: HashMap::new(),
                next_epoch: 1,
            })),
            operation: Arc::new(Mutex::new(())),
            engine,
            catalog: Arc::new(Mutex::new(None)),
            model_directory: Arc::new(Mutex::new(PathBuf::from("models"))),
        }
    }

    pub fn attach_catalog(&self, catalog: ModelCatalog, directory: PathBuf) {
        *self.catalog.lock() = Some(catalog);
        *self.model_directory.lock() = directory;
    }

    pub fn catalog(&self) -> Option<ModelCatalog> {
        self.catalog.lock().clone()
    }
    pub fn model_directory(&self) -> PathBuf {
        self.model_directory.lock().clone()
    }
    pub fn models(&self) -> Vec<ModelRecord> {
        self.state.lock().models.values().cloned().collect()
    }

    pub fn model(&self, id: &str) -> Result<ModelRecord, Error> {
        let state = self.state.lock();
        state
            .models
            .get(id)
            .or_else(|| {
                state
                    .models
                    .values()
                    .find(|m| m.aliases.iter().any(|a| a == id))
            })
            .cloned()
            .ok_or_else(|| Error::ModelNotFound(id.into()))
    }

    pub fn register<F>(&self, model: ModelRecord, publish: F) -> Result<ModelRecord, Error>
    where
        F: FnOnce(&ModelRecord) -> Result<(), Error>,
    {
        self.register_inner(model, publish, false)
    }

    pub fn register_pull<F>(&self, publish: F, model: ModelRecord) -> Result<ModelRecord, Error>
    where
        F: FnOnce(&ModelRecord) -> Result<(), Error>,
    {
        self.register_inner(model, publish, true)
    }

    fn register_inner<F>(
        &self,
        mut model: ModelRecord,
        publish: F,
        pull: bool,
    ) -> Result<ModelRecord, Error>
    where
        F: FnOnce(&ModelRecord) -> Result<(), Error>,
    {
        let _operation = self.operation.lock();
        model.aliases.sort();
        model.aliases.dedup();
        if model.family.is_empty() {
            model.family = crate::default_model_family();
        }
        if model.size_bytes == 0 {
            model.size_bytes = fs::metadata(&model.path).map_err(state_err)?.len();
        }
        let existing = self.state.lock().models.get(&model.id).cloned();
        if let Some(mut existing) = existing {
            let same_weights = existing.revision == model.revision
                && existing.path == model.path
                && existing.sha256 == model.sha256
                && existing.family == model.family
                && existing.size_bytes == model.size_bytes
                && existing.block_count == model.block_count;
            if same_weights && pull {
                // Projector selection is catalog metadata, not part of the inference epoch.
                let changed = existing.projector != model.projector;
                existing.projector = model.projector;
                publish(&existing)?;
                if changed {
                    if let Some(installed) = self.state.lock().models.get_mut(&existing.id) {
                        installed.projector.clone_from(&existing.projector);
                    }
                }
                return Ok(existing);
            }
            if same_weights && existing.projector == model.projector {
                return Ok(existing);
            }
            if pull {
                model.aliases = existing.aliases;
            }
        }
        let (epoch, previous_epoch) = {
            let state = self.state.lock();
            (
                state.next_epoch,
                state.models.get(&model.id).map(|record| record.epoch),
            )
        };
        model.epoch = epoch;
        publish(&model)?;
        {
            let mut state = self.state.lock();
            for existing in state.models.values_mut() {
                existing
                    .aliases
                    .retain(|alias| !model.aliases.contains(alias));
            }
            state.models.insert(model.id.clone(), model.clone());
            state.next_epoch = epoch
                .checked_add(1)
                .ok_or_else(|| Error::State("model epoch space exhausted".into()))?;
        }
        self.engine.commit_model(&model, previous_epoch);
        Ok(model)
    }

    pub fn register_from_catalog(&self, mut model: ModelRecord) -> Result<ModelRecord, Error> {
        let _operation = self.operation.lock();
        if model.epoch == 0 {
            return Err(Error::State("catalog model epoch must be nonzero".into()));
        }
        if model.block_count == 0 {
            model.block_count = cusco_model_registry::probe_gguf(&model.path)
                .map_err(state_err)?
                .block_count
                .ok_or_else(|| Error::State("model GGUF metadata has no block count".into()))?;
            if let Some(catalog) = self.catalog() {
                catalog.publish(&model).map_err(state_err)?;
            }
        }
        let previous_epoch = {
            let mut state = self.state.lock();
            let previous = state.models.get(&model.id).map(|record| record.epoch);
            for existing in state.models.values_mut() {
                existing
                    .aliases
                    .retain(|alias| !model.aliases.contains(alias));
            }
            state.next_epoch = state.next_epoch.max(model.epoch.saturating_add(1));
            state.models.insert(model.id.clone(), model.clone());
            previous
        };
        self.engine.commit_model(&model, previous_epoch);
        Ok(model)
    }

    pub fn alias(&self, id: &str, alias: String) -> Result<ModelRecord, Error> {
        let _operation = self.operation.lock();
        let mut candidate = self.state.lock().models.clone();
        if !candidate.contains_key(id) {
            return Err(Error::ModelNotFound(id.into()));
        }
        for model in candidate.values_mut() {
            model.aliases.retain(|existing| existing != &alias);
        }
        let model = candidate.get_mut(id).expect("model existence checked");
        model.aliases.push(alias);
        model.aliases.sort();
        model.aliases.dedup();
        let out = model.clone();
        if let Some(catalog) = self.catalog() {
            catalog.publish(&out).map_err(state_err)?;
        }
        self.state.lock().models = candidate;
        Ok(out)
    }

    pub fn remove(&self, id: &str) -> Result<(), Error> {
        let _operation = self.operation.lock();
        let model = self
            .state
            .lock()
            .models
            .get(id)
            .cloned()
            .ok_or_else(|| Error::ModelNotFound(id.into()))?;
        if let Some(catalog) = self.catalog() {
            catalog.remove(id).map_err(state_err)?;
        }
        self.state.lock().models.remove(id);
        self.engine.retire_model(&model.id, model.epoch);
        Ok(())
    }

    pub fn verify(&self, id: &str) -> Result<bool, Error> {
        let model = self.model(id)?;
        let mut file = fs::File::open(model.path).map_err(state_err)?;
        let mut digest = Sha256::new();
        let mut buffer = [0; 1024 * 1024];
        loop {
            let count = file.read(&mut buffer).map_err(state_err)?;
            if count == 0 {
                break;
            }
            digest.update(&buffer[..count]);
        }
        Ok(format!("{:x}", digest.finalize()) == model.sha256)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{EngineRequest, ExecutionSession};
    use std::sync::atomic::{AtomicUsize, Ordering};

    struct LazyEngine {
        commits: AtomicUsize,
    }

    impl InferenceEngine for LazyEngine {
        fn start_session(
            &self,
            _request: EngineRequest,
        ) -> Result<Box<dyn ExecutionSession>, Error> {
            Err(Error::State("model load failed".into()))
        }

        fn prepare_model(&self, _model: &ModelRecord) -> Result<(), Error> {
            panic!("registration must not prepare model residency")
        }

        fn commit_model(&self, _model: &ModelRecord, _replaced_epoch: Option<u64>) {
            self.commits.fetch_add(1, Ordering::Relaxed);
        }
    }

    fn model(id: &str, epoch: u64) -> ModelRecord {
        ModelRecord {
            id: id.into(),
            revision: format!("{id}-revision"),
            path: PathBuf::from(format!("{id}.gguf")),
            sha256: format!("{id}-sha256"),
            aliases: Vec::new(),
            family: "fixture".into(),
            size_bytes: 10,
            block_count: 1,
            epoch,
            projector: None,
        }
    }

    #[test]
    fn registration_and_catalog_restore_do_not_prepare_residency() {
        let engine = Arc::new(LazyEngine {
            commits: AtomicUsize::new(0),
        });
        let lifecycle = ModelLifecycleService::new(engine.clone());

        let registered = lifecycle
            .register(model("installed", 0), |_| Ok(()))
            .unwrap();
        assert_eq!(registered.epoch, 1);
        assert_eq!(
            lifecycle
                .register(model("installed", 0), |_| Ok(()))
                .unwrap()
                .epoch,
            registered.epoch
        );

        let restored = lifecycle
            .register_from_catalog(model("restored", 7))
            .unwrap();
        assert_eq!(restored.epoch, 7);
        assert_eq!(engine.commits.load(Ordering::Relaxed), 2);
        assert_eq!(lifecycle.models().len(), 2);
    }

    #[test]
    fn repull_refreshes_projector_without_losing_aliases_or_replacing_weights() {
        let engine = Arc::new(LazyEngine {
            commits: AtomicUsize::new(0),
        });
        let lifecycle = ModelLifecycleService::new(engine.clone());
        let directory = std::env::temp_dir().join(format!("cusco-pull-{}", uuid::Uuid::new_v4()));
        let path = directory.join("catalog.sqlite");
        let catalog = ModelCatalog::open(&path).unwrap();
        lifecycle.attach_catalog(catalog.clone(), directory.clone());
        let installed = lifecycle
            .register(model("installed", 0), |record| {
                catalog.publish(record).map_err(state_err)
            })
            .unwrap();
        lifecycle.alias("installed", "latest".into()).unwrap();

        let mut pulled = model("installed", 0);
        for (operation, filename, reason) in [
            ("first-pull", "mmproj-fallback.gguf", "manifest_fallback"),
            ("preferred", "mmproj-preferred.gguf", "config_preference"),
            ("unchanged", "mmproj-preferred.gguf", "config_preference"),
        ] {
            pulled.projector = Some(crate::ProjectorRecord {
                identity: format!("hf://owner/repo@revision/{filename}"),
                path: directory.join(filename),
                sha256: filename.into(),
                size: 6,
                reason: reason.into(),
            });
            catalog
                .begin_operation(operation, "installed", "pull")
                .unwrap();
            let published = lifecycle
                .register_pull(
                    |record| {
                        catalog
                            .publish_and_finish_operation(record, operation)
                            .map_err(state_err)
                    },
                    pulled.clone(),
                )
                .unwrap();
            assert_eq!(published.epoch, installed.epoch);
            assert_eq!(published.projector, pulled.projector);
            assert_eq!(lifecycle.model("latest").unwrap(), published);
            assert_eq!(
                catalog.operation_status(operation).unwrap().as_deref(),
                Some("complete")
            );
            assert_eq!(catalog.model("latest").unwrap(), Some(published));
        }
        drop(lifecycle);
        drop(catalog);
        let reopened = ModelCatalog::open(&path).unwrap();
        assert_eq!(
            reopened.model("latest").unwrap().unwrap().projector,
            pulled.projector
        );
        assert_eq!(engine.commits.load(Ordering::Relaxed), 1);
        drop(reopened);
        fs::remove_dir_all(directory).unwrap();
    }
}
