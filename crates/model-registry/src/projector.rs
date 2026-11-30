use crate::{Error, publish_cache_file};
use serde::{Deserialize, Serialize, de::DeserializeOwned};
use std::{fs, path::Path};

#[cfg(test)]
mod tests;

pub(super) struct Revision<'a> {
    pub hub: &'a str,
    pub repo: &'a str,
    pub sha: &'a str,
    pub dir: &'a Path,
}

#[derive(Deserialize, Serialize)]
pub(super) struct Entry {
    #[serde(rename = "type")]
    kind: String,
    pub path: String,
    pub size: u64,
    lfs: Option<Content>,
}

#[derive(Deserialize, Serialize)]
pub(super) struct Content {
    pub oid: String,
    size: u64,
}

impl Entry {
    pub fn content(&self) -> Result<Option<&Content>, Error> {
        if let Some(content) = &self.lfs
            && (content.size != self.size || !valid_digest(&content.oid))
        {
            return Err(Error::Discovery(format!(
                "invalid pinned LFS digest or size for {}",
                self.path,
            )));
        }
        Ok(self.lfs.as_ref())
    }

    fn safe_file(&self) -> bool {
        self.kind == "file"
            && !self.path.contains(['\\', '\0'])
            && self
                .path
                .split('/')
                .all(|part| !matches!(part, "" | "." | ".."))
    }

    fn root_file(&self) -> bool {
        self.safe_file() && !self.path.contains('/')
    }
}

#[derive(Deserialize)]
struct Manifest {
    layers: Vec<Layer>,
}

#[derive(Deserialize)]
struct Layer {
    #[serde(rename = "mediaType")]
    kind: String,
    digest: String,
    size: u64,
}

impl Manifest {
    fn layer(&self, media_type: &str) -> Result<Option<&Layer>, Error> {
        unique(
            self.layers.iter().filter(|layer| layer.kind == media_type),
            || format!("publisher manifest contains multiple {media_type} layers"),
        )
    }
}

impl Layer {
    fn sha256(&self) -> Result<&str, Error> {
        self.digest
            .strip_prefix("sha256:")
            .filter(|digest| valid_digest(digest))
            .ok_or_else(|| {
                Error::Discovery(format!(
                    "invalid publisher manifest digest for {}",
                    self.kind
                ))
            })
    }

    fn matches(&self, entry: &Entry, sha256: &str) -> bool {
        entry.size == self.size
            && entry.lfs.as_ref().is_some_and(|content| {
                content.size == self.size && content.oid.eq_ignore_ascii_case(sha256)
            })
    }
}

fn valid_digest(value: &str) -> bool {
    value.len() == 64 && value.bytes().all(|byte| byte.is_ascii_hexdigit())
}

pub(super) struct Discovery {
    pub model: Entry,
    pub projector: Option<(Entry, &'static str)>,
}

impl Revision<'_> {
    pub fn discover(&self, file: &str, preferences: &[String]) -> Result<Discovery, Error> {
        let mut tree = self.tree()?;
        let model = unique(
            tree.iter()
                .enumerate()
                .filter(|(_, entry)| entry.root_file() && entry.path == file),
            || format!("pinned revision {} lists {file} more than once", self.sha),
        )?
        .map(|(index, _)| index)
        .ok_or_else(|| {
            Error::Discovery(format!(
                "{file} is not a file at pinned revision {}",
                self.sha
            ))
        })?;
        let model_name = file.to_ascii_lowercase();
        let family = model_family(&model_name);
        // A generic sibling is only eligible when the revision has a single model
        // family. In a mixed repository only a specific name or manifest can pair it.
        let single_family = !preferences.is_empty()
            && tree.iter().filter(|entry| entry.safe_file()).all(|entry| {
                let filename = entry.path.rsplit('/').next().unwrap();
                let name = filename.to_ascii_lowercase();
                !name.ends_with(".gguf")
                    || projector_name(&name).is_some()
                    || model_family(name.strip_prefix("mtp-").unwrap_or(&name)) == family
            });
        let (selected, reason) = match preferred(&tree, model, family, single_family, preferences)?
        {
            Some(index) => (Some(index), "config_preference"),
            None => {
                let path = self.fallback(&tree[model], &tree, family)?;
                let index = path.and_then(|path| {
                    tree.iter()
                        .position(|entry| entry.safe_file() && entry.path == path)
                });
                (index, "manifest_fallback")
            }
        };
        let model_entry = tree.swap_remove(model);
        let projector = selected.map(|index| {
            // The old last entry moved into the model's slot.
            let index = if index == tree.len() { model } else { index };
            (tree.swap_remove(index), reason)
        });
        Ok(Discovery {
            model: model_entry,
            projector,
        })
    }

    fn tree(&self) -> Result<Vec<Entry>, Error> {
        let cache = self.dir.join(".hf-tree.json");
        if let Some(entries) = cached_json(&cache)? {
            return Ok(entries);
        }
        let endpoint = format!("{}/api/models/{}/tree/{}", self.hub, self.repo, self.sha);
        let mut url = format!("{endpoint}?recursive=true");
        let mut entries = Vec::<Entry>::new();
        loop {
            let mut response = ureq::get(url.as_str()).call()?;
            let next = response
                .headers()
                .get("link")
                .and_then(|header| header.to_str().ok())
                .and_then(|header| {
                    header.split(',').find_map(|link| {
                        let (target, relation) = link.trim().split_once('>')?;
                        relation
                            .contains("rel=\"next\"")
                            .then(|| target.strip_prefix('<'))
                            .flatten()
                    })
                })
                .map(str::to_owned);
            entries.extend(serde_json::from_reader::<_, Vec<Entry>>(
                response.body_mut().as_reader(),
            )?);
            let Some(next) = next else { break };
            if !next
                .strip_prefix(&endpoint)
                .is_some_and(|suffix| suffix.starts_with('?'))
                || url == next
            {
                return Err(Error::Discovery(format!(
                    "unexpected pinned tree pagination URL: {next}"
                )));
            }
            url = next;
        }
        store_json(&cache, &entries)?;
        Ok(entries)
    }

    fn fallback<'a>(
        &self,
        model: &Entry,
        tree: &'a [Entry],
        family: &str,
    ) -> Result<Option<&'a str>, Error> {
        let cache = self.dir.join(format!(".hf-ollama-{}.json", model.path));
        let lookup = |path: &str| {
            unique(
                tree.iter().filter(|entry| {
                    entry.safe_file() && entry.path != model.path && entry.path == path
                }),
                || format!("pinned revision {} lists {path} more than once", self.sha),
            )?
            .map(|entry| entry.path.as_str())
            .ok_or_else(|| {
                Error::Discovery(format!(
                    "cached projector {path} is not in pinned revision {}",
                    self.sha
                ))
            })
        };
        if let Some(path) = cached_json::<Option<String>>(&cache)? {
            return path.as_deref().map(lookup).transpose();
        }
        let url = format!(
            "{}/v2/{}/manifests/{}",
            self.hub,
            self.repo,
            segment(&model.path)
        );
        // The registry endpoint names the GGUF, but doesn't pin a Hub revision.
        // Only accept its pair after checking both layers against the pinned tree.
        let agent = ureq::Agent::config_builder()
            .http_status_as_error(false)
            .build()
            .new_agent();
        let mut response = agent.get(url.as_str()).call()?;
        let status = response.status().as_u16();
        let missing = status == 404
            || (status == 400 && {
                #[derive(Deserialize)]
                struct RegistryError {
                    error: String,
                }
                serde_json::from_reader::<_, RegistryError>(response.body_mut().as_reader())
                    .is_ok_and(|body| {
                        body.error
                            .starts_with("The specified tag is not a valid quantization scheme.")
                    })
            });
        let selected = if status == 200 {
            let manifest: Manifest = serde_json::from_reader(response.body_mut().as_reader())?;
            manifest_projector(model, tree, &manifest)?
                .map(lookup)
                .transpose()?
        } else if missing {
            let has_possible_projector = tree.iter().any(|entry| {
                entry.root_file()
                    && projector_name(&entry.path.to_ascii_lowercase())
                        .is_some_and(|(candidate, _)| candidate == family || candidate.is_empty())
            });
            if has_possible_projector {
                return Err(Error::Discovery(format!(
                    "no publisher manifest for {} at {}; cannot choose a compatible projector",
                    model.path, self.sha,
                )));
            }
            None
        } else {
            return Err(Error::Discovery(format!(
                "publisher manifest for {} returned HTTP {status}",
                model.path
            )));
        };
        store_json(&cache, &selected)?;
        Ok(selected)
    }
}

fn manifest_projector<'a>(
    model: &Entry,
    tree: &'a [Entry],
    manifest: &Manifest,
) -> Result<Option<&'a str>, Error> {
    let model_layer = manifest
        .layer("application/vnd.ollama.image.model")?
        .ok_or_else(|| {
            Error::Discovery(format!(
                "publisher manifest for {} has no model layer",
                model.path
            ))
        })?;
    if !model_layer.matches(model, model_layer.sha256()?) {
        return Err(Error::Discovery(format!(
            "publisher manifest model digest or size does not match pinned metadata for {}",
            model.path,
        )));
    }
    let Some(projector) = manifest.layer("application/vnd.ollama.image.projector")? else {
        return Ok(None);
    };
    let sha256 = projector.sha256()?;
    let entry = unique(tree.iter().filter(|entry| {
        entry.safe_file() && entry.path != model.path && projector.matches(entry, sha256)
    }), || format!("publisher manifest projector {sha256} matches multiple files at the pinned revision"))?
        .ok_or_else(|| Error::Discovery(format!(
            "publisher manifest projector {sha256} ({} bytes) does not match pinned revision metadata", projector.size,
        )))?;
    Ok(Some(&entry.path))
}

fn unique<T>(
    mut matches: impl Iterator<Item = T>,
    ambiguous: impl FnOnce() -> String,
) -> Result<Option<T>, Error> {
    let first = matches.next();
    if matches.next().is_some() {
        return Err(Error::Discovery(ambiguous()));
    }
    Ok(first)
}

fn preferred(
    tree: &[Entry],
    model: usize,
    family: &str,
    allow_generic: bool,
    preferences: &[String],
) -> Result<Option<usize>, Error> {
    for preference in preferences {
        let matched = unique(
            tree.iter().enumerate().filter_map(|(index, entry)| {
                if index == model || !entry.root_file() {
                    return None;
                }
                let name = entry.path.to_ascii_lowercase();
                let (candidate, precision) = projector_name(&name)?;
                ((candidate == family || (candidate.is_empty() && allow_generic))
                    && (precision.eq_ignore_ascii_case(preference)
                        || name.eq_ignore_ascii_case(preference)))
                .then_some(index)
            }),
            || {
                format!(
                    "projector preference {preference:?} matches multiple compatible files; specify an exact filename"
                )
            },
        )?;
        if matched.is_some() {
            return Ok(matched);
        }
    }
    Ok(None)
}

// A precision is a complete suffix token; notably F16 never matches BF16.
fn precision(value: &str) -> bool {
    matches!(value, "f16" | "f32" | "bf16")
        || value
            .strip_prefix("iq")
            .or_else(|| value.strip_prefix('q'))
            .is_some_and(|rest| {
                rest.starts_with(|c: char| c.is_ascii_digit())
                    && rest.bytes().all(|b| b.is_ascii_alphanumeric() || b == b'_')
            })
}

fn variant(stem: &str) -> Option<(&str, &str)> {
    let (base, quant) = stem.rsplit_once(['-', '.'])?;
    precision(quant).then_some((base, quant))
}

fn model_family(name: &str) -> &str {
    let stem = name.strip_suffix(".gguf").unwrap_or(name);
    variant(stem).map_or(stem, |(base, _)| base.strip_suffix("-ud").unwrap_or(base))
}

fn projector_name(name: &str) -> Option<(&str, &str)> {
    let (base, quant) = variant(name.strip_suffix(".gguf")?)?;
    let family = if base == "mmproj" {
        ""
    } else {
        base.strip_prefix("mmproj-")
            .or_else(|| base.strip_suffix("-mmproj"))?
    };
    Some((family, quant))
}

pub(super) fn segment(value: &str) -> String {
    use std::fmt::Write as _;
    let mut encoded = String::with_capacity(value.len());
    for byte in value.bytes() {
        if byte.is_ascii_alphanumeric() || b"-_.~".contains(&byte) {
            encoded.push(char::from(byte));
        } else {
            write!(encoded, "%{byte:02X}").unwrap();
        }
    }
    encoded
}

fn cached_json<T: DeserializeOwned>(path: &Path) -> Result<Option<T>, Error> {
    match fs::File::open(path) {
        Ok(reader) => Ok(Some(serde_json::from_reader(std::io::BufReader::new(
            reader,
        ))?)),
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => Ok(None),
        Err(error) => Err(error.into()),
    }
}

fn store_json(path: &Path, value: &impl Serialize) -> Result<(), Error> {
    publish_cache_file(path, &serde_json::to_vec(value)?)
}
