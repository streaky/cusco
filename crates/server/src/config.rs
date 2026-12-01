use crate::gpu_policy::{GpuGroup, GpuOverride};
use crate::{HttpDebugLevel, ResidencyConfig, SchedulerPolicyConfig, ServerConfig};
use serde::{Deserialize, Serialize};
use std::{
    collections::BTreeMap,
    fs,
    net::{IpAddr, SocketAddr},
    path::{Path, PathBuf},
    str::FromStr,
};
use thiserror::Error;

const CONFIG_VERSION: u32 = 1;

#[derive(Debug, Error)]
pub enum ConfigError {
    #[error("read configuration: {0}")]
    Io(#[from] std::io::Error),
    #[error("parse configuration: {0}")]
    Yaml(#[from] serde_yaml::Error),
    #[error("unsupported configuration version {0}")]
    Version(u32),
    #[error("invalid configuration: {0}")]
    Invalid(String),
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ByteSize(pub u64);

impl<'de> Deserialize<'de> for ByteSize {
    fn deserialize<D: serde::Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        let value = String::deserialize(deserializer)?;
        value.parse().map_err(serde::de::Error::custom)
    }
}
impl Serialize for ByteSize {
    fn serialize<S: serde::Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        serializer.serialize_str(&format!("{} B", self.0))
    }
}
impl FromStr for ByteSize {
    type Err = String;
    fn from_str(value: &str) -> Result<Self, Self::Err> {
        let value = value.trim();
        let split = value
            .find(char::is_whitespace)
            .ok_or_else(|| "size must contain a unit (for example `8 GiB`)".to_string())?;
        let amount: f64 = value[..split]
            .trim()
            .parse()
            .map_err(|_| "size amount must be numeric".to_string())?;
        if !amount.is_finite() || amount < 0.0 {
            return Err("size amount must be finite and non-negative".into());
        }
        let multiplier = match value[split..].trim().to_ascii_lowercase().as_str() {
            "b" => 1.0,
            "kib" => 1024.0,
            "mib" => 1024.0_f64.powi(2),
            "gib" => 1024.0_f64.powi(3),
            "tib" => 1024.0_f64.powi(4),
            "kb" => 1000.0,
            "mb" => 1000.0_f64.powi(2),
            "gb" => 1000.0_f64.powi(3),
            "tb" => 1000.0_f64.powi(4),
            _ => {
                return Err(
                    "unsupported size unit; use B, KiB, MiB, GiB, TiB, KB, MB, GB, or TB".into(),
                );
            }
        };
        let bytes = amount * multiplier;
        if bytes > u64::MAX as f64 {
            return Err("size exceeds u64 byte accounting".into());
        }
        Ok(Self(bytes.round() as u64))
    }
}

#[derive(Clone, Debug, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct DaemonConfig {
    pub version: u32,
    #[serde(default = "default_listen")]
    pub listen: SocketAddr,
    #[serde(default)]
    pub unsafe_public_unauthenticated: bool,
    #[serde(default)]
    pub bearer_token: Option<String>,
    #[serde(default)]
    pub slot_override_peers: Vec<IpAddr>,
    #[serde(default)]
    pub http_debug: HttpDebugLevel,
    #[serde(default)]
    pub native_debug: bool,
    #[serde(default)]
    pub openapi: OpenApiConfig,
    pub paths: DataPaths,
    pub execution: ExecutionConfig,
    #[serde(default, deserialize_with = "crate::gpu_policy::deserialize_groups")]
    pub gpu_groups: BTreeMap<String, GpuGroup>,
    #[serde(default)]
    pub gpu_overrides: Vec<GpuOverride>,
    #[serde(default)]
    pub server: ServerConfig,
    #[serde(default)]
    pub scheduler: SchedulerPolicyConfig,
    #[serde(default)]
    pub vision: VisionConfig,
    #[serde(default)]
    pub hosted_tools: HostedToolsConfig,
}

#[derive(Clone, Copy, Debug, Default, Deserialize, Eq, PartialEq, Serialize)]
#[serde(deny_unknown_fields)]
pub struct OpenApiConfig {
    #[serde(default, alias = "ui")]
    pub docs_ui: OpenApiDocsUiConfig,
}

#[derive(Clone, Copy, Debug, Default, Deserialize, Eq, PartialEq, Serialize)]
#[serde(deny_unknown_fields)]
pub struct OpenApiDocsUiConfig {
    #[serde(default)]
    pub enabled: bool,
}

#[derive(Clone, Debug, Default, Deserialize, Eq, PartialEq, Serialize)]
#[serde(deny_unknown_fields)]
pub struct HostedToolsConfig {
    #[serde(default)]
    pub web_search: WebSearchConfig,
}

#[derive(Clone, Debug, Deserialize, Eq, PartialEq, Serialize)]
#[serde(deny_unknown_fields)]
pub struct WebSearchConfig {
    #[serde(default)]
    pub enabled: bool,
    #[serde(default)]
    pub endpoint: Option<String>,
    #[serde(default = "default_web_search_timeout_ms")]
    pub timeout_ms: u64,
    #[serde(default = "default_web_search_results")]
    pub max_results: usize,
    #[serde(default = "default_web_search_response_bytes")]
    pub max_response_bytes: usize,
    #[serde(default)]
    pub allowed_domains: Vec<String>,
}

impl Default for WebSearchConfig {
    fn default() -> Self {
        Self {
            enabled: false,
            endpoint: None,
            timeout_ms: default_web_search_timeout_ms(),
            max_results: default_web_search_results(),
            max_response_bytes: default_web_search_response_bytes(),
            allowed_domains: Vec::new(),
        }
    }
}

#[derive(Clone, Debug, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct DataPaths {
    pub database: PathBuf,
    pub models: PathBuf,
    pub spill: PathBuf,
    pub user_models: PathBuf,
    pub user_config: PathBuf,
}

#[derive(Clone, Debug, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct ExecutionConfig {
    pub device_capacity: ByteSize,
    pub host_capacity: ByteSize,
    pub storage_capacity: ByteSize,
    pub context_reserve: ByteSize,
    #[serde(default = "default_slots")]
    pub slots: u32,
    #[serde(default = "default_context")]
    pub context_tokens: u32,
    #[serde(default = "default_publication_interval_tokens")]
    pub publication_interval_tokens: usize,
    #[serde(default = "default_gpu_layers")]
    pub gpu_layers: i32,
    #[serde(default)]
    pub require_competent: bool,
}

#[derive(Clone, Debug, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct VisionConfig {
    #[serde(default = "default_image_count")]
    pub max_images: usize,
    #[serde(default = "default_encoded_bytes")]
    pub max_encoded_bytes: usize,
    #[serde(default = "default_decoded_bytes")]
    pub max_decoded_bytes: usize,
    #[serde(default = "default_dimension")]
    pub max_dimension: u32,
    #[serde(default = "default_pixels")]
    pub max_total_pixels: u64,
    #[serde(default = "default_retention")]
    pub retention_capacity: ByteSize,
    #[serde(default)]
    pub metadata_allowlist: Vec<String>,
    #[serde(default)]
    pub projector_preference: Vec<String>,
    /// Canonical model IDs whose vision projector should prefer the GPU.
    #[serde(default)]
    pub projector_gpu_models: Vec<String>,
}

impl VisionConfig {
    pub(crate) fn projector_prefers_gpu(&self, canonical_model_id: &str) -> bool {
        self.projector_gpu_models
            .iter()
            .any(|id| id == canonical_model_id)
    }
}

impl Default for VisionConfig {
    fn default() -> Self {
        Self {
            max_images: default_image_count(),
            max_encoded_bytes: default_encoded_bytes(),
            max_decoded_bytes: default_decoded_bytes(),
            max_dimension: default_dimension(),
            max_total_pixels: default_pixels(),
            retention_capacity: default_retention(),
            metadata_allowlist: vec![],
            projector_preference: vec![],
            projector_gpu_models: vec![],
        }
    }
}
fn default_web_search_timeout_ms() -> u64 {
    10_000
}
fn default_web_search_results() -> usize {
    8
}
fn default_web_search_response_bytes() -> usize {
    1 << 20
}
fn default_listen() -> SocketAddr {
    "127.0.0.1:8080".parse().expect("static address")
}
fn default_slots() -> u32 {
    1
}
fn default_context() -> u32 {
    4096
}
fn default_publication_interval_tokens() -> usize {
    32
}
fn default_gpu_layers() -> i32 {
    99
}
fn default_image_count() -> usize {
    8
}
fn default_encoded_bytes() -> usize {
    16 << 20
}
fn default_decoded_bytes() -> usize {
    12 << 20
}
fn default_dimension() -> u32 {
    8192
}
fn default_pixels() -> u64 {
    32_000_000
}
fn default_retention() -> ByteSize {
    ByteSize(256 << 20)
}

impl FromStr for HttpDebugLevel {
    type Err = String;

    fn from_str(value: &str) -> Result<Self, Self::Err> {
        match value.to_ascii_lowercase().as_str() {
            "off" => Ok(Self::Off),
            "safe" => Ok(Self::Safe),
            "full" => Ok(Self::Full),
            _ => Err("HTTP debug level must be one of: off, safe, full".into()),
        }
    }
}

impl DaemonConfig {
    pub fn allows_slot_override(&self, peer: &str) -> bool {
        !self.slot_override_peers.is_empty()
            && peer
                .parse::<IpAddr>()
                .is_ok_and(|address| self.slot_override_peers.contains(&address))
    }

    /// Residency budgets and base execution settings. With a GPU policy,
    /// `device_bytes` is the per-card default cap rather than a pooled total.
    pub fn residency_config(&self) -> ResidencyConfig {
        ResidencyConfig {
            device_bytes: self.execution.device_capacity.0,
            host_bytes: self.execution.host_capacity.0,
            storage_bytes: self.execution.storage_capacity.0,
            context_reserve_bytes: self.execution.context_reserve.0,
            slots: self.execution.slots,
            n_ctx: self.execution.context_tokens,
            publication_interval_tokens: self.execution.publication_interval_tokens,
            gpu_layers: self.execution.gpu_layers,
            require_competent: self.execution.require_competent,
        }
    }

    pub fn load(path: impl AsRef<Path>) -> Result<Self, ConfigError> {
        let path = std::path::absolute(path)?;
        let mut config: Self = serde_yaml::from_slice(&fs::read(&path)?)?;
        let directory = path.parent().expect("a configuration file has a parent");
        let paths = &mut config.paths;
        for value in [
            &mut paths.database,
            &mut paths.models,
            &mut paths.spill,
            &mut paths.user_models,
            &mut paths.user_config,
        ] {
            if value.is_relative() {
                *value = directory.join(&*value);
            }
        }
        config.validate()
    }
    pub fn resolve_http_debug(
        &self,
        cli: Option<HttpDebugLevel>,
        environment: Option<&str>,
    ) -> Result<HttpDebugLevel, ConfigError> {
        if let Some(cli) = cli {
            return Ok(cli);
        }
        environment
            .map(str::parse)
            .transpose()
            .map_err(ConfigError::Invalid)
            .map(|environment| environment.unwrap_or(self.http_debug))
    }
    pub fn validate(self) -> Result<Self, ConfigError> {
        if self.version != CONFIG_VERSION {
            return Err(ConfigError::Version(self.version));
        }
        if self.execution.device_capacity.0 == 0
            || self.execution.host_capacity.0 == 0
            || self.execution.storage_capacity.0 == 0
        {
            return Err(ConfigError::Invalid(
                "execution capacities must be nonzero".into(),
            ));
        }
        if self.execution.context_reserve.0 > self.execution.storage_capacity.0 {
            return Err(ConfigError::Invalid(
                "context reserve exceeds storage capacity".into(),
            ));
        }
        if self.execution.slots == 0 {
            return Err(ConfigError::Invalid(
                "execution.slots must be nonzero".into(),
            ));
        }
        if self.execution.context_tokens == 0 || self.execution.publication_interval_tokens == 0 {
            return Err(ConfigError::Invalid(
                "context_tokens and publication_interval_tokens must be nonzero".into(),
            ));
        }
        self.validate_gpu_policy()?;
        if self.vision.max_images == 0
            || self.vision.max_encoded_bytes == 0
            || self.vision.max_decoded_bytes == 0
            || self.vision.max_dimension == 0
            || self.vision.max_total_pixels == 0
        {
            return Err(ConfigError::Invalid("vision limits must be nonzero".into()));
        }
        if self.vision.retention_capacity.0 < self.vision.max_decoded_bytes as u64 {
            return Err(ConfigError::Invalid(
                "vision retention capacity is smaller than one decoded image limit".into(),
            ));
        }
        if self.hosted_tools.web_search.enabled && self.hosted_tools.web_search.endpoint.is_none() {
            return Err(ConfigError::Invalid(
                "hosted_tools.web_search.endpoint is required when web search is enabled".into(),
            ));
        }
        if self.hosted_tools.web_search.timeout_ms == 0
            || self.hosted_tools.web_search.max_results == 0
            || self.hosted_tools.web_search.max_response_bytes == 0
        {
            return Err(ConfigError::Invalid(
                "hosted web-search limits must be nonzero".into(),
            ));
        }
        Ok(self)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn relative_paths_follow_the_selected_configuration_file() {
        let config = DaemonConfig::load("../../config.host.example.yaml").unwrap();
        let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
        assert_eq!(config.paths.database, root.join("db/catalog.sqlite"));
        assert_eq!(config.paths.models, root.join("models"));
        assert_eq!(config.paths.spill, root.join("spill"));
        assert_eq!(config.paths.user_models, root.join("user-models"));
        assert_eq!(config.paths.user_config, root.join("user.yaml"));
    }

    #[test]
    fn byte_sizes_require_units_and_allow_fractions() {
        assert_eq!(
            "1.5 GiB".parse::<ByteSize>().unwrap(),
            ByteSize(1_610_612_736)
        );
        assert!("1024".parse::<ByteSize>().is_err());
    }
    #[test]
    fn rejects_unknown_configuration_fields() {
        let yaml = "version: 1\nlisten: 127.0.0.1:8080\npaths: {database: db, models: models, spill: spill, user_models: local, user_config: user.yaml}\nexecution: {device_capacity: '1 GiB', host_capacity: '1 GiB', storage_capacity: '2 GiB', context_reserve: '1 GiB', surprise: true}\n";
        assert!(serde_yaml::from_str::<DaemonConfig>(yaml).is_err());
    }
    #[test]
    fn hosted_tool_defaults_keep_omitted_sections_valid() {
        let yaml = "version: 1\npaths: {database: db, models: models, spill: spill, user_models: local, user_config: user.yaml}\nexecution: {device_capacity: '1 GiB', host_capacity: '1 GiB', storage_capacity: '2 GiB', context_reserve: '1 GiB'}\n";
        let omitted: DaemonConfig = serde_yaml::from_str(yaml).unwrap();
        let omitted = omitted.validate().unwrap();
        assert_eq!(
            omitted.hosted_tools.web_search.timeout_ms,
            default_web_search_timeout_ms()
        );
        let empty: DaemonConfig =
            serde_yaml::from_str(&format!("hosted_tools: {{}}\n{yaml}")).unwrap();
        let empty = empty.validate().unwrap();
        assert_eq!(
            empty.hosted_tools.web_search.max_results,
            default_web_search_results()
        );
    }

    #[test]
    fn accepts_legacy_openapi_ui_name() {
        let config: OpenApiConfig = serde_yaml::from_str("ui:\n  enabled: true\n").unwrap();
        assert!(config.docs_ui.enabled);
    }
    fn valid() -> DaemonConfig {
        DaemonConfig {
            version: 1,
            listen: default_listen(),
            unsafe_public_unauthenticated: false,
            bearer_token: None,
            slot_override_peers: Vec::new(),
            http_debug: HttpDebugLevel::Off,
            native_debug: false,
            openapi: OpenApiConfig::default(),
            paths: DataPaths {
                database: "db".into(),
                models: "models".into(),
                spill: "spill".into(),
                user_models: "local".into(),
                user_config: "user.yaml".into(),
            },
            execution: ExecutionConfig {
                device_capacity: ByteSize(1),
                host_capacity: ByteSize(1),
                storage_capacity: ByteSize(2),
                context_reserve: ByteSize(1),
                slots: default_slots(),
                context_tokens: 1,
                publication_interval_tokens: 32,
                gpu_layers: 0,
                require_competent: false,
            },
            gpu_groups: BTreeMap::new(),
            gpu_overrides: Vec::new(),
            server: ServerConfig::default(),
            scheduler: SchedulerPolicyConfig::default(),
            vision: VisionConfig::default(),
            hosted_tools: HostedToolsConfig {
                web_search: WebSearchConfig {
                    timeout_ms: default_web_search_timeout_ms(),
                    max_results: default_web_search_results(),
                    max_response_bytes: default_web_search_response_bytes(),
                    ..WebSearchConfig::default()
                },
            },
        }
    }

    #[test]
    fn native_debug_defaults_off_and_accepts_explicit_enablement() {
        let yaml = "version: 1\npaths: {database: db, models: models, spill: spill, user_models: local, user_config: user.yaml}\nexecution: {device_capacity: '1 GiB', host_capacity: '1 GiB', storage_capacity: '2 GiB', context_reserve: '1 GiB'}\n";
        assert!(
            !serde_yaml::from_str::<DaemonConfig>(yaml)
                .unwrap()
                .native_debug
        );
        let yaml = format!("native_debug: true\n{yaml}");
        assert!(
            serde_yaml::from_str::<DaemonConfig>(&yaml)
                .unwrap()
                .native_debug
        );
    }

    #[test]
    fn http_debug_overrides_follow_cli_environment_configuration_precedence() {
        let mut config = valid();
        config.http_debug = HttpDebugLevel::Off;
        assert_eq!(
            config.resolve_http_debug(None, Some("full")).unwrap(),
            HttpDebugLevel::Full
        );
        assert_eq!(
            config
                .resolve_http_debug(Some(HttpDebugLevel::Safe), Some("full"))
                .unwrap(),
            HttpDebugLevel::Safe
        );
        assert!(config.resolve_http_debug(None, Some("verbose")).is_err());
        assert_eq!(
            config.resolve_http_debug(None, None).unwrap(),
            HttpDebugLevel::Off
        );
    }

    #[test]
    fn validates_versions_capacities_and_vision_limits() {
        valid().validate().unwrap();
        let mut config = valid();
        config.version = 2;
        assert!(matches!(config.validate(), Err(ConfigError::Version(2))));
        for mutate in [
            (|c: &mut DaemonConfig| c.execution.device_capacity = ByteSize(0))
                as fn(&mut DaemonConfig),
            |c: &mut DaemonConfig| c.execution.host_capacity = ByteSize(0),
            |c: &mut DaemonConfig| c.execution.storage_capacity = ByteSize(0),
        ] {
            let mut config = valid();
            mutate(&mut config);
            assert!(matches!(config.validate(), Err(ConfigError::Invalid(_))));
        }
        let mut config = valid();
        config.execution.context_reserve = ByteSize(3);
        assert!(matches!(config.validate(), Err(ConfigError::Invalid(_))));
        let mut config = valid();
        config.execution.context_tokens = 0;
        assert!(matches!(config.validate(), Err(ConfigError::Invalid(_))));
        let mut config = valid();
        config.execution.publication_interval_tokens = 0;
        assert!(matches!(config.validate(), Err(ConfigError::Invalid(_))));
        let mut config = valid();
        config.vision.max_images = 0;
        assert!(matches!(config.validate(), Err(ConfigError::Invalid(_))));
        let mut config = valid();
        config.vision.retention_capacity = ByteSize(1);
        assert!(matches!(config.validate(), Err(ConfigError::Invalid(_))));
    }
    #[test]
    fn documented_example_is_complete_and_valid() {
        let config: DaemonConfig =
            serde_yaml::from_str(include_str!("../../../config.example.yaml")).unwrap();
        assert!(config.slot_override_peers.is_empty());
        assert_eq!(config.validate().unwrap().execution.slots, 1);
    }
    #[test]
    fn slot_override_peers_require_literal_ips() {
        let mut config = valid();
        let socket_peers = "['127.0.0.1', '2001:0db8::2']";
        config.slot_override_peers = serde_yaml::from_str(socket_peers).unwrap();
        assert!(config.allows_slot_override("127.0.0.1"));
        assert!(config.allows_slot_override("2001:db8::2"));
        assert!(!config.allows_slot_override("127.0.0.2"));
        assert!(!config.allows_slot_override("::ffff:127.0.0.1"));
        for invalid in ["localhost", "127.0.0.0/8", "127.0.0.1:8080", "*"] {
            assert!(serde_yaml::from_str::<Vec<IpAddr>>(&format!("['{invalid}']")).is_err());
        }
    }

    #[test]
    fn test_configuration_is_complete_and_valid() {
        let config: DaemonConfig =
            serde_yaml::from_str(include_str!("../../../config/test.yaml")).unwrap();
        config.validate().unwrap();
    }

    #[test]
    fn projector_preferences_default_empty_and_keep_configured_order() {
        assert!(VisionConfig::default().projector_preference.is_empty());
        for yaml in ["{}", "projector_preference: []"] {
            let vision: VisionConfig = serde_yaml::from_str(yaml).unwrap();
            assert!(vision.projector_preference.is_empty());
        }
        let vision: VisionConfig =
            serde_yaml::from_str("projector_preference: [mmproj-z.gguf, mmproj-a.gguf]").unwrap();
        assert_eq!(
            vision.projector_preference,
            ["mmproj-z.gguf", "mmproj-a.gguf"]
        );
    }

    #[test]
    fn projector_gpu_models_opt_in_by_exact_canonical_id() {
        let canonical_id = "owner/vision-model";
        assert!(!VisionConfig::default().projector_prefers_gpu(canonical_id));
        for yaml in ["{}", "projector_gpu_models: []"] {
            let config: VisionConfig = serde_yaml::from_str(yaml).unwrap();
            assert!(!config.projector_prefers_gpu(canonical_id));
        }
        let config: VisionConfig =
            serde_yaml::from_str("projector_gpu_models: [owner/vision-model, another-model]")
                .unwrap();
        assert!(config.projector_prefers_gpu(canonical_id));
        assert!(config.projector_prefers_gpu("another-model"));
        assert!(!config.projector_prefers_gpu("vision-model"));
        assert!(!config.projector_prefers_gpu("Owner/vision-model"));
        assert!(!config.projector_prefers_gpu("unlisted-model"));
    }

    #[test]
    fn loads_round_tripped_configuration_and_rejects_bad_sizes() {
        for (text, bytes) in [
            ("1 B", 1),
            ("1 KiB", 1024),
            ("1 MB", 1_000_000),
            ("1 TB", 1_000_000_000_000),
        ] {
            assert_eq!(text.parse::<ByteSize>().unwrap(), ByteSize(bytes));
        }
        for text in [
            "bad B",
            "-1 B",
            "NaN B",
            "1 XB",
            "999999999999999999999999999999999 TiB",
        ] {
            assert!(text.parse::<ByteSize>().is_err(), "{text}");
        }
        let path = std::env::temp_dir().join(format!("cusco-config-{}.yaml", uuid::Uuid::new_v4()));
        fs::write(&path, serde_yaml::to_string(&valid()).unwrap()).unwrap();
        assert_eq!(DaemonConfig::load(&path).unwrap().version, 1);
        fs::remove_file(path).unwrap();
        assert_eq!(serde_yaml::to_string(&ByteSize(3)).unwrap().trim(), "3 B");
    }
}
