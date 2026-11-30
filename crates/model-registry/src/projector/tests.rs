use crate::{Error, fetch_hf_from};
use serde_json::{Value, json};
use sha2::{Digest, Sha256};
use std::{
    collections::HashMap,
    fs,
    io::{BufRead, BufReader, Write},
    net::{TcpListener, TcpStream},
    path::PathBuf,
    sync::{Arc, Barrier, Mutex},
    thread,
};

const SHA: &str = "0123456789012345678901234567890123456789";
const MODEL: &str = "alpha-Q4_K_M.gguf";
const F16: &str = "mmproj-F16.gguf";
const BF16: &str = "mmproj-BF16.gguf";
const MODEL_BYTES: &[u8] = b"model";
const F16_BYTES: &[u8] = b"fp16";
const BF16_BYTES: &[u8] = b"bfloat16";

fn sha256(bytes: &[u8]) -> String {
    hex::encode(Sha256::digest(bytes))
}

fn entry(path: &str, bytes: &[u8]) -> Value {
    json!({ "type": "file", "path": path, "size": bytes.len(),
        "lfs": { "oid": sha256(bytes), "size": bytes.len() } })
}

fn manifest(projector: Option<&[u8]>) -> Value {
    let layer = |kind: &str, payload: &[u8]| {
        json!({
            "mediaType": format!("application/vnd.ollama.image.{kind}"),
            "digest": format!("sha256:{}", sha256(payload)), "size": payload.len(),
        })
    };
    let mut layers = vec![layer("model", MODEL_BYTES)];
    if let Some(bytes) = projector {
        layers.push(layer("projector", bytes));
    }
    json!({ "schemaVersion": 2, "layers": layers })
}

struct Hub {
    base: String,
    cache: PathBuf,
    requests: Arc<Mutex<Vec<String>>>,
    server: Option<thread::JoinHandle<()>>,
}

impl Hub {
    fn new(tree: Vec<Value>, manifest: Option<Value>, files: &[(&str, &[u8])]) -> Self {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let address = listener.local_addr().unwrap();
        let cache = std::env::temp_dir().join(format!(
            "cusco-projector-{}-{}",
            std::process::id(),
            address.port()
        ));
        fs::create_dir_all(&cache).unwrap();
        let mut routes = HashMap::from([
            (
                format!("/api/models/a/b/tree/{SHA}?recursive=true"),
                serde_json::to_vec(&tree).unwrap(),
            ),
            (format!("/a/b/resolve/{SHA}/{MODEL}"), MODEL_BYTES.to_vec()),
        ]);
        if let Some(manifest) = manifest {
            routes.insert(
                format!("/v2/a/b/manifests/{MODEL}"),
                serde_json::to_vec(&manifest).unwrap(),
            );
        }
        for (name, bytes) in files {
            routes.insert(format!("/a/b/resolve/{SHA}/{name}"), bytes.to_vec());
        }
        let requests = Arc::new(Mutex::new(Vec::new()));
        let seen = Arc::clone(&requests);
        let server = thread::spawn(move || {
            for stream in listener.incoming() {
                let mut stream = stream.unwrap();
                let mut reader = BufReader::new(&mut stream);
                let mut line = String::new();
                reader.read_line(&mut line).unwrap();
                let Some(path) = line.split_whitespace().nth(1).map(str::to_owned) else {
                    break;
                };
                loop {
                    line.clear();
                    if reader.read_line(&mut line).unwrap() == 0 || line == "\r\n" {
                        break;
                    }
                }
                seen.lock().unwrap().push(path.clone());
                let (status, body) = match routes.get(&path) {
                    Some(bytes) => ("200 OK", bytes.as_slice()),
                    None => ("404 Not Found", &[][..]),
                };
                write!(
                    stream,
                    "HTTP/1.1 {status}\r\nContent-Length: {}\r\nConnection: close\r\n\r\n",
                    body.len()
                )
                .unwrap();
                stream.write_all(body).unwrap();
            }
        });
        Self {
            base: format!("http://{address}"),
            cache,
            requests,
            server: Some(server),
        }
    }

    fn pull(&self, preferences: &[&str]) -> Result<crate::ModelRecord, Error> {
        fetch_hf_from(
            &self.base,
            &format!("hf://a/b@{SHA}/{MODEL}"),
            &self.cache,
            None,
            &preferences
                .iter()
                .map(|value| (*value).to_owned())
                .collect::<Vec<_>>(),
            &mut |_| {},
        )
    }

    fn stop(&mut self) {
        if let Some(server) = self.server.take() {
            drop(TcpStream::connect(self.base.strip_prefix("http://").unwrap()).unwrap());
            server.join().unwrap();
        }
    }
}

impl Drop for Hub {
    fn drop(&mut self) {
        self.stop();
        fs::remove_dir_all(&self.cache).unwrap();
    }
}

#[test]
fn concurrent_quantization_pulls_share_one_projector_download() {
    const SECOND: &str = "alpha-Q8_0.gguf";
    let mut hub = Hub::new(
        vec![
            entry(MODEL, MODEL_BYTES),
            entry(SECOND, MODEL_BYTES),
            entry(F16, F16_BYTES),
        ],
        None,
        &[(SECOND, MODEL_BYTES), (F16, F16_BYTES)],
    );
    let ready = Barrier::new(2);
    let pull = |model| {
        ready.wait();
        fetch_hf_from(
            &hub.base,
            &format!("hf://a/b@{SHA}/{model}"),
            &hub.cache,
            None,
            &["F16".to_owned()],
            &mut |_| {},
        )
        .unwrap()
        .projector
        .unwrap()
    };
    let (first, second) = thread::scope(|scope| {
        let first = scope.spawn(|| pull(MODEL));
        let second = scope.spawn(|| pull(SECOND));
        (first.join().unwrap(), second.join().unwrap())
    });
    assert_eq!(first, second);
    assert_eq!(first.sha256, sha256(F16_BYTES));
    assert_eq!(fs::read(&first.path).unwrap(), F16_BYTES);
    let revision = first.path.parent().unwrap();
    assert!(!revision.join(format!("{F16}.partial")).exists());
    assert!(revision.with_extension("locks").join(F16).is_file());
    let projector_url = format!("/a/b/resolve/{SHA}/{F16}");
    assert_eq!(
        hub.requests
            .lock()
            .unwrap()
            .iter()
            .filter(|path| **path == projector_url)
            .count(),
        1
    );
    hub.stop();
    assert_eq!(hub.pull(&["F16"]).unwrap().projector.unwrap(), first);
}

#[test]
fn ordered_preferences_and_manifest_fallback_are_recomputed_from_cached_evidence() {
    let mut hub = Hub::new(
        vec![
            entry(BF16, BF16_BYTES),
            entry(MODEL, MODEL_BYTES),
            entry(F16, F16_BYTES),
        ],
        Some(manifest(Some(F16_BYTES))),
        &[(F16, F16_BYTES), (BF16, BF16_BYTES)],
    );
    let f16 = hub.pull(&[]).unwrap().projector.unwrap();
    assert_eq!(f16.reason, "manifest_fallback");
    assert_eq!(f16.identity, format!("hf://a/b@{SHA}/{F16}"));
    assert_eq!(f16.sha256, sha256(F16_BYTES));
    assert_eq!(f16.size, F16_BYTES.len() as u64);
    assert_eq!(fs::read(&f16.path).unwrap(), F16_BYTES);
    let bf16 = hub
        .pull(&["unavailable", "bF16", "F16"])
        .unwrap()
        .projector
        .unwrap();
    assert_eq!(bf16.reason, "config_preference");
    assert!(bf16.path.ends_with(BF16));
    assert_eq!(f16.path.parent(), bf16.path.parent());
    assert_eq!(hub.requests.lock().unwrap().len(), 5);
    hub.stop();
    assert_eq!(hub.pull(&["no-match"]).unwrap().projector.unwrap(), f16);
    assert_eq!(
        hub.pull(&["F16", "BF16"]).unwrap().projector.unwrap().path,
        f16.path
    );
    assert_eq!(hub.pull(&["BF16"]).unwrap().projector.unwrap(), bf16);
}

#[test]
fn mixed_family_rejects_generic_preferences_but_can_use_a_verified_projector() {
    let nested = "vision/default.gguf";
    let other = "mmproj-beta-F16.gguf";
    let alpha = "mmproj-alpha-BF16.gguf";
    let hub = Hub::new(
        vec![
            entry(MODEL, MODEL_BYTES),
            entry("alternate/beta-Q4_K_M.gguf", b"beta"),
            entry(other, b"beta-projector"),
            entry(nested, F16_BYTES),
            entry(F16, b"generic"),
            entry(alpha, BF16_BYTES),
        ],
        Some(manifest(Some(F16_BYTES))),
        &[(nested, F16_BYTES), (alpha, BF16_BYTES)],
    );
    let fallback = hub.pull(&["F16"]).unwrap().projector.unwrap();
    assert!(fallback.path.ends_with(nested));
    assert_eq!(fallback.reason, "manifest_fallback");
    let configured = hub.pull(&["F16", "BF16"]).unwrap().projector.unwrap();
    assert!(configured.path.ends_with(alpha));
    assert_eq!(configured.reason, "config_preference");
}

#[test]
fn ambiguous_precision_is_not_resolved_by_file_order() {
    let other = "alpha-mmproj-F16.gguf";
    let hub = Hub::new(
        vec![
            entry(other, BF16_BYTES),
            entry(F16, F16_BYTES),
            entry(MODEL, MODEL_BYTES),
        ],
        Some(manifest(Some(F16_BYTES))),
        &[(F16, F16_BYTES)],
    );
    let error = hub.pull(&["F16"]).unwrap_err().to_string();
    assert!(
        error.contains("matches multiple compatible files"),
        "{error}"
    );
    assert_eq!(
        hub.pull(&[F16]).unwrap().projector.unwrap().reason,
        "config_preference"
    );
}

#[test]
fn rejects_mismatching_or_ambiguous_manifest_descriptors() {
    for (layer, field, bad, expected) in [
        (
            0,
            "digest",
            json!(format!("sha256:{}", "0".repeat(64))),
            "model digest or size",
        ),
        (0, "size", json!(99), "model digest or size"),
        (
            1,
            "digest",
            json!(format!("sha256:{}", "0".repeat(64))),
            "does not match pinned revision",
        ),
        (1, "size", json!(99), "does not match pinned revision"),
    ] {
        let mut value = manifest(Some(F16_BYTES));
        value["layers"][layer][field] = bad;
        let hub = Hub::new(
            vec![entry(MODEL, MODEL_BYTES), entry(F16, F16_BYTES)],
            Some(value),
            &[],
        );
        let error = hub.pull(&[]).unwrap_err().to_string();
        assert!(error.contains(expected), "{error}");
        assert_eq!(hub.requests.lock().unwrap().len(), 2);
    }
    let hub = Hub::new(
        vec![
            entry(MODEL, MODEL_BYTES),
            entry(F16, F16_BYTES),
            entry(BF16, F16_BYTES),
        ],
        Some(manifest(Some(F16_BYTES))),
        &[],
    );
    let error = hub.pull(&[]).unwrap_err().to_string();
    assert!(error.contains("matches multiple files"), "{error}");
}

#[test]
fn rejects_wrong_download_without_publishing_projector() {
    let hub = Hub::new(
        vec![entry(MODEL, MODEL_BYTES), entry(F16, F16_BYTES)],
        Some(manifest(Some(F16_BYTES))),
        &[(F16, b"oops")],
    );
    let error = hub.pull(&[]).unwrap_err().to_string();
    assert!(
        error.contains("projector mmproj-F16.gguf: artifact digest differs"),
        "{error}"
    );
    let revision = hub.cache.join("models/a--b").join(SHA);
    assert!(!revision.join(F16).exists());
    assert_eq!(fs::read(revision.join(MODEL)).unwrap(), MODEL_BYTES);
}

#[test]
fn text_only_negative_discovery_can_be_reused_offline_with_new_preferences() {
    for manifest in [None, Some(manifest(None))] {
        let mut hub = Hub::new(vec![entry(MODEL, MODEL_BYTES)], manifest, &[]);
        assert!(hub.pull(&[]).unwrap().projector.is_none());
        hub.stop();
        assert!(hub.pull(&["F16"]).unwrap().projector.is_none());
    }
}
