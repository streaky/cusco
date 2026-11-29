use crate::config::{ByteSize, ConfigError};
use crate::{DaemonConfig, ResidencyConfig};
use serde::{Deserialize, Serialize};
use std::{collections::BTreeMap, fmt};

#[derive(Clone, Debug, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct GpuGroup {
    #[serde(rename = "match")]
    pub selector: GpuSelector,
}

pub(crate) fn deserialize_groups<'de, D>(
    deserializer: D,
) -> Result<BTreeMap<String, GpuGroup>, D::Error>
where
    D: serde::Deserializer<'de>,
{
    struct GroupsVisitor;

    impl<'de> serde::de::Visitor<'de> for GroupsVisitor {
        type Value = BTreeMap<String, GpuGroup>;

        fn expecting(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
            formatter.write_str("a mapping of uniquely named GPU groups")
        }

        fn visit_map<M: serde::de::MapAccess<'de>>(
            self,
            mut entries: M,
        ) -> Result<Self::Value, M::Error> {
            use std::collections::btree_map::Entry;

            let mut groups = BTreeMap::new();
            while let Some((name, group)) = entries.next_entry()? {
                match groups.entry(name) {
                    Entry::Vacant(entry) => {
                        entry.insert(group);
                    }
                    Entry::Occupied(entry) => {
                        return Err(serde::de::Error::custom(format!(
                            "duplicate GPU group {:?}",
                            entry.key()
                        )));
                    }
                }
            }
            Ok(groups)
        }
    }

    deserializer.deserialize_map(GroupsVisitor)
}

#[derive(Clone, Debug, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct GpuSelector {
    pub name: Option<String>,
    pub pci_id: Option<String>,
}

#[derive(Clone, Debug, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct GpuOverride {
    pub group: String,
    pub enabled: Option<bool>,
    #[serde(default)]
    pub models: GpuModelRules,
    #[serde(default)]
    pub execution: GpuExecutionOverride,
    pub device_capacity: Option<ByteSize>,
}

#[derive(Clone, Debug, Default, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct GpuModelRules {
    pub allow: Option<Vec<String>>,
    #[serde(default)]
    pub deny: Vec<String>,
}

#[derive(Clone, Debug, Default, Deserialize, Serialize)]
#[serde(deny_unknown_fields)]
pub struct GpuExecutionOverride {
    pub context_tokens: Option<u32>,
    pub publication_interval_tokens: Option<usize>,
    pub gpu_layers: Option<i32>,
}

#[derive(Clone, Debug, Eq, PartialEq, Serialize)]
pub struct ResolvedGpuPolicy {
    pub matched_groups: Vec<String>,
    pub enabled: bool,
    pub models: ResolvedGpuModelRules,
    pub context_tokens: u32,
    pub publication_interval_tokens: usize,
    pub gpu_layers: i32,
    pub device_capacity: ByteSize,
}

#[derive(Clone, Debug, Default, Eq, PartialEq, Serialize)]
pub struct ResolvedGpuModelRules {
    /// Any pattern in each clause must match. With no clauses, admission is unrestricted.
    pub allow: Vec<Vec<String>>,
    pub deny: Vec<String>,
}

impl ResolvedGpuPolicy {
    /// Match against the canonical catalog ID, never a display name or request alias.
    pub fn allows_model(&self, canonical_id: &str) -> bool {
        self.enabled
            && self.models.allow.iter().all(|clause| {
                clause
                    .iter()
                    .any(|pattern| matches_pattern(pattern, canonical_id))
            })
            && !self
                .models
                .deny
                .iter()
                .any(|pattern| matches_pattern(pattern, canonical_id))
    }
}

/// The configured per-GPU placement rules, without the daemon's other settings.
/// Base execution settings come from the engine's [`ResidencyConfig`], so the
/// policy and the residency budgets cannot disagree.
#[derive(Clone, Debug, Default)]
pub struct GpuPolicy {
    pub groups: BTreeMap<String, GpuGroup>,
    pub overrides: Vec<GpuOverride>,
}

impl GpuPolicy {
    /// Resolves the effective policy of one GPU. `pci_id` is its physical PCI
    /// address; backend IDs that are not PCI addresses never match `pci_id`.
    pub fn resolve(
        &self,
        base: &ResidencyConfig,
        name: &str,
        pci_id: Option<&str>,
    ) -> ResolvedGpuPolicy {
        let pci_id = pci_id.and_then(parse_pci_id);
        let matched_groups = self
            .groups
            .iter()
            .filter(|(_, group)| {
                group
                    .selector
                    .name
                    .as_deref()
                    .is_none_or(|pattern| matches_pattern(pattern, name))
                    && group.selector.pci_id.as_deref().is_none_or(|expected| {
                        parse_pci_id(expected).is_some_and(|expected| Some(expected) == pci_id)
                    })
            })
            .map(|(group, _)| group.clone())
            .collect();
        let mut policy = ResolvedGpuPolicy {
            matched_groups,
            enabled: true,
            models: ResolvedGpuModelRules::default(),
            context_tokens: base.n_ctx,
            publication_interval_tokens: base.publication_interval_tokens,
            gpu_layers: base.gpu_layers,
            device_capacity: ByteSize(base.device_bytes),
        };
        for rule in &self.overrides {
            if policy.matched_groups.binary_search(&rule.group).is_err() {
                continue;
            }
            policy.enabled &= rule.enabled.unwrap_or(true);
            if let Some(allow) = &rule.models.allow {
                policy.models.allow.push(allow.clone());
            }
            for pattern in &rule.models.deny {
                if !policy.models.deny.contains(pattern) {
                    policy.models.deny.push(pattern.clone());
                }
            }
            if let Some(context_tokens) = rule.execution.context_tokens {
                policy.context_tokens = context_tokens;
            }
            if let Some(interval) = rule.execution.publication_interval_tokens {
                policy.publication_interval_tokens = interval;
            }
            if let Some(gpu_layers) = rule.execution.gpu_layers {
                policy.gpu_layers = gpu_layers;
            }
            if let Some(device_capacity) = rule.device_capacity {
                policy.device_capacity = device_capacity;
            }
        }
        policy
    }
}

impl DaemonConfig {
    pub fn has_gpu_policy(&self) -> bool {
        !self.gpu_groups.is_empty() || !self.gpu_overrides.is_empty()
    }

    /// The placement policy, or `None` for backend-default placement.
    pub fn gpu_policy(&self) -> Option<GpuPolicy> {
        self.has_gpu_policy().then(|| GpuPolicy {
            groups: self.gpu_groups.clone(),
            overrides: self.gpu_overrides.clone(),
        })
    }

    pub(crate) fn validate_gpu_policy(&self) -> Result<(), ConfigError> {
        if self.has_gpu_policy() && self.execution.gpu_layers < 0 {
            return Err(ConfigError::Invalid(
                "execution.gpu_layers must be nonnegative when GPU policy is configured".into(),
            ));
        }
        for (name, group) in &self.gpu_groups {
            if !nonblank(name) {
                return Err(ConfigError::Invalid(
                    "gpu_groups requires nonblank group names".into(),
                ));
            }
            let selector = &group.selector;
            if selector.name.is_none() && selector.pci_id.is_none() {
                return Err(ConfigError::Invalid(format!(
                    "gpu_groups.{name}.match requires name or pci_id"
                )));
            }
            if let Some(pattern) = &selector.name {
                validate_pattern(pattern, format_args!("gpu_groups.{name}.match.name"))?;
            }
            if let Some(pci_id) = &selector.pci_id
                && parse_pci_id(pci_id).is_none()
            {
                return Err(ConfigError::Invalid(format!(
                    "gpu_groups.{name}.match.pci_id must be a physical PCI address such as 0000:01:00.0, without a virtual-device -vN suffix"
                )));
            }
        }
        for (index, rule) in self.gpu_overrides.iter().enumerate() {
            if !self.gpu_groups.contains_key(&rule.group) {
                return Err(ConfigError::Invalid(format!(
                    "gpu_overrides[{index}].group refers to an unknown group {:?}",
                    rule.group
                )));
            }
            for (field, patterns) in [
                ("allow", rule.models.allow.as_deref().unwrap_or_default()),
                ("deny", rule.models.deny.as_slice()),
            ] {
                for pattern in patterns {
                    validate_pattern(
                        pattern,
                        format_args!("gpu_overrides[{index}].models.{field}"),
                    )?;
                }
            }
            if rule.execution.context_tokens == Some(0)
                || rule.execution.publication_interval_tokens == Some(0)
            {
                return Err(ConfigError::Invalid(format!(
                    "gpu_overrides[{index}].execution context_tokens and publication_interval_tokens must be nonzero"
                )));
            }
            if rule.execution.gpu_layers.is_some_and(|layers| layers < 0) {
                return Err(ConfigError::Invalid(format!(
                    "gpu_overrides[{index}].execution.gpu_layers must be nonnegative"
                )));
            }
            // Each card's cap is independent: it is neither bounded by nor
            // summed into the base `execution.device_capacity`.
            if rule.device_capacity.is_some_and(|capacity| capacity.0 == 0) {
                return Err(ConfigError::Invalid(format!(
                    "gpu_overrides[{index}].device_capacity must be nonzero"
                )));
            }
        }
        Ok(())
    }
}

fn nonblank(value: &str) -> bool {
    !value.is_empty() && value.trim() == value && !value.chars().any(char::is_control)
}

fn validate_pattern(pattern: &str, field: fmt::Arguments<'_>) -> Result<(), ConfigError> {
    if nonblank(pattern) && !pattern.contains(['?', '[', ']', '{', '}', '\\']) {
        return Ok(());
    }
    Err(ConfigError::Invalid(format!(
        "{field}: invalid pattern {pattern:?}; only '*' wildcards are supported"
    )))
}

fn matches_pattern(pattern: &str, value: &str) -> bool {
    let mut parts = pattern.split('*');
    let first = parts.next().expect("split always yields one part");
    let Some(last) = parts.next_back() else {
        return first == value;
    };
    let Some(mut middle) = value
        .strip_prefix(first)
        .and_then(|rest| rest.strip_suffix(last))
    else {
        return false;
    };
    for part in parts {
        let Some(offset) = middle.find(part) else {
            return false;
        };
        middle = &middle[offset + part.len()..];
    }
    true
}

pub(crate) fn parse_pci_id(value: &str) -> Option<(u32, u8, u8, u8)> {
    let (domain, remainder) = value.split_once(':')?;
    let (bus, remainder) = remainder.split_once(':')?;
    let (device, function) = remainder.split_once('.')?;
    if !matches!(domain.len(), 4 | 8)
        || bus.len() != 2
        || device.len() != 2
        || function.len() != 1
        || ![domain, bus, device, function]
            .iter()
            .all(|part| part.bytes().all(|byte| byte.is_ascii_hexdigit()))
    {
        return None;
    }
    let domain = u32::from_str_radix(domain, 16).ok()?;
    let bus = u8::from_str_radix(bus, 16).ok()?;
    let device = u8::from_str_radix(device, 16).ok()?;
    let function = u8::from_str_radix(function, 16).ok()?;
    (device <= 31 && function <= 7).then_some((domain, bus, device, function))
}

#[cfg(test)]
mod tests {
    use super::*;

    const BASE_YAML: &str = "
version: 1
paths: {database: db, models: models, spill: spill, user_models: local, user_config: user.yaml}
execution:
  device_capacity: 8 GiB
  host_capacity: 8 GiB
  storage_capacity: 16 GiB
  context_reserve: 1 GiB
";

    fn parse(policy: &str) -> Result<DaemonConfig, ConfigError> {
        serde_yaml::from_str::<DaemonConfig>(&format!("{BASE_YAML}{policy}"))?.validate()
    }

    fn resolve(config: &DaemonConfig, name: &str, pci_id: Option<&str>) -> ResolvedGpuPolicy {
        config
            .gpu_policy()
            .unwrap_or_default()
            .resolve(&config.residency_config(), name, pci_id)
    }

    #[test]
    fn omitted_and_empty_groups_and_overrides_use_execution_defaults() {
        for yaml in ["", "gpu_groups: {}\ngpu_overrides: []\n"] {
            let config = parse(yaml).unwrap();
            assert!(!config.has_gpu_policy());
            let policy = resolve(&config, "GPU", None);
            assert!(policy.matched_groups.is_empty());
            assert!(policy.allows_model("any-model"));
            assert_eq!(policy.context_tokens, config.execution.context_tokens);
            assert_eq!(
                policy.publication_interval_tokens,
                config.execution.publication_interval_tokens
            );
            assert_eq!(policy.gpu_layers, config.execution.gpu_layers);
            assert_eq!(policy.device_capacity, config.execution.device_capacity);
        }
    }

    #[test]
    fn resolves_and_selectors_ordered_scalars_and_conjunctive_models() {
        let config = parse(
            "
gpu_groups:
  fleet: {match: {name: 'Tesla PG500-*'}}
  dedicated: {match: {name: 'Tesla PG500-16', pci_id: '0000:AB:01.0'}}
  location: {match: {pci_id: '0000:AB:01.0'}}
gpu_overrides:
  - group: fleet
    execution: {context_tokens: 8192, publication_interval_tokens: 16}
    models: {allow: ['hf://unsloth/*', 'local'], deny: ['*bad*']}
  - group: dedicated
    execution: {context_tokens: 2048, gpu_layers: 0}
    models: {allow: ['*-F16.gguf'], deny: ['*bad*', '*unsafe*']}
    device_capacity: 4 GiB
",
        )
        .unwrap();
        assert!(config.has_gpu_policy());
        let policy = resolve(&config, "Tesla PG500-16", Some("00000000:ab:01.0"));
        assert_eq!(policy.matched_groups, ["dedicated", "fleet", "location"]);
        assert_eq!(policy.context_tokens, 2048);
        assert_eq!(policy.publication_interval_tokens, 16);
        assert_eq!(policy.gpu_layers, 0);
        assert_eq!(policy.device_capacity, ByteSize(4 << 30));
        assert_eq!(policy.models.deny, ["*bad*", "*unsafe*"]);
        assert!(policy.allows_model("hf://unsloth/Good-F16.gguf"));
        for rejected in [
            "hf://other/Good-F16.gguf",
            "hf://unsloth/Good-Q4.gguf",
            "hf://unsloth/bad-F16.gguf",
            "hf://unsloth/unsafe-F16.gguf",
            "local",
            "Good-F16.gguf",
        ] {
            assert!(!policy.allows_model(rejected), "{rejected}");
        }
        let json = serde_json::to_value(&policy).unwrap();
        assert_eq!(json["device_capacity"], "4294967296 B");
        assert_eq!(json["models"]["allow"][1][0], "*-F16.gguf");

        let no_pci = resolve(&config, "Tesla PG500-16", None);
        assert_eq!(no_pci.matched_groups, ["fleet"]);
        assert!(no_pci.allows_model("local"));
        let synthetic = resolve(&config, "Tesla PG500-16", Some("backend-0"));
        assert_eq!(synthetic, no_pci);
        let wrong_name = resolve(&config, "Other", Some("0000:ab:01.0"));
        assert_eq!(wrong_name.matched_groups, ["location"]);
        assert_eq!(wrong_name.context_tokens, config.execution.context_tokens);
    }

    #[test]
    fn explicit_empty_allow_denies_all_and_disable_is_sticky() {
        let config = parse(
            "
gpu_groups:
  all: {match: {name: '*'}}
  disabled: {match: {name: 'Disabled'}}
gpu_overrides:
  - group: all
    models: {allow: []}
  - group: disabled
    enabled: false
  - group: all
    enabled: true
    models: {allow: ['*']}
",
        )
        .unwrap();
        let enabled = resolve(&config, "Enabled", None);
        assert!(enabled.enabled);
        assert!(!enabled.allows_model("anything"));
        let disabled = resolve(&config, "Disabled", None);
        assert!(!disabled.enabled);
        assert!(!disabled.allows_model("anything"));
    }

    #[test]
    fn wildcard_chunks_are_case_sensitive_anchored_and_nonoverlapping() {
        for (pattern, value, expected) in [
            ("Exact", "Exact", true),
            ("Exact", "exact", false),
            ("a*a", "a", false),
            ("a*a", "aa", true),
            ("a*b*c", "abc", true),
            ("a*b*c", "aabbccd", false),
            ("*b**d*", "abcde", true),
            ("*b**d*", "db", false),
            ("*β*γ", "αβγ", true),
        ] {
            assert_eq!(
                matches_pattern(pattern, value),
                expected,
                "{pattern}: {value}"
            );
        }
    }

    #[test]
    fn negative_base_gpu_layers_are_only_valid_in_legacy_mode() {
        let base = format!("{BASE_YAML}  gpu_layers: -1\n");
        let legacy = serde_yaml::from_str::<DaemonConfig>(&base)
            .unwrap()
            .validate()
            .unwrap();
        assert_eq!(legacy.execution.gpu_layers, -1);

        let yaml = format!("{base}gpu_groups: {{g: {{match: {{name: '*'}}}}}}\n");
        let error = serde_yaml::from_str::<DaemonConfig>(&yaml)
            .unwrap()
            .validate()
            .unwrap_err();
        assert!(
            error
                .to_string()
                .contains("execution.gpu_layers must be nonnegative")
        );
    }

    #[test]
    fn rejects_invalid_policy_at_configuration_validation() {
        for (yaml, error) in [
            ("gpu_groups: {'': {match: {name: '*'}}}", "group names"),
            ("gpu_groups: {g: {match: {}}}", "requires name or pci_id"),
            ("gpu_groups: {g: {match: {name: ''}}}", "invalid pattern"),
            (
                "gpu_groups: {g: {match: {pci_id: 'backend-0'}}}",
                "PCI address",
            ),
            (
                "gpu_groups: {g: {match: {pci_id: '0000:00:20.8'}}}",
                "PCI address",
            ),
            (
                "gpu_groups: {g: {match: {pci_id: '0000:00:*'}}}",
                "PCI address",
            ),
            ("gpu_overrides: [{group: unknown}]", "unknown group"),
            (
                "gpu_groups: {g: {match: {name: 'A'}}, g: {match: {name: 'B'}}}",
                "duplicate GPU group",
            ),
        ] {
            assert!(
                parse(yaml).unwrap_err().to_string().contains(error),
                "{yaml}"
            );
        }
        for (fields, error) in [
            ("models: {allow: ['']}", "models.allow"),
            ("models: {deny: ['q[48]']}", "models.deny"),
            ("execution: {context_tokens: 0}", "must be nonzero"),
            (
                "execution: {publication_interval_tokens: 0}",
                "must be nonzero",
            ),
            (
                "execution: {gpu_layers: -1}",
                "execution.gpu_layers must be nonnegative",
            ),
            ("device_capacity: 0 B", "must be nonzero"),
            ("execution: {context_reserve: 1 GiB}", "unknown field"),
        ] {
            let yaml = format!(
                "gpu_groups: {{g: {{match: {{name: '*'}}}}}}\n\
                 gpu_overrides: [{{group: g, {fields}}}]\n"
            );
            assert!(
                parse(&yaml).unwrap_err().to_string().contains(error),
                "{yaml}"
            );
        }
        // A card's cap is independent of the base default, including above it.
        let config = parse(
            "gpu_groups: {g: {match: {name: '*'}}}\n\
             gpu_overrides: [{group: g, device_capacity: 24 GiB}]\n",
        )
        .unwrap();
        assert_eq!(
            resolve(&config, "GPU", None).device_capacity,
            ByteSize(24 << 30)
        );
    }
}
