use crate::config::VisionConfig;
use base64::{Engine, engine::general_purpose::STANDARD};
use image::{AnimationDecoder, ImageDecoder, ImageFormat};
use parking_lot::Mutex;
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::{collections::HashMap, io::Cursor, sync::Arc};
use thiserror::Error;

#[derive(Clone, Debug, Serialize, Deserialize, PartialEq, Eq)]
pub struct AdmittedImage {
    pub digest: String,
    pub mime_type: String,
    pub width: u32,
    pub height: u32,
    pub pixels: u64,
    pub has_alpha: bool,
    #[serde(skip)]
    pub bytes: Arc<[u8]>,
}

pub(crate) const IMAGE_MARKER: &str = "<__cusco_image__>";

impl AdmittedImage {
    pub fn rgb8(&self) -> Result<Vec<u8>, VisionError> {
        let mut reader = image::ImageReader::new(Cursor::new(&self.bytes))
            .with_guessed_format()
            .map_err(|_| VisionError::malformed("unknown image format"))?;
        let mut limits = image::Limits::default();
        limits.max_image_width = Some(self.width);
        limits.max_image_height = Some(self.height);
        reader.limits(limits);
        let image = reader
            .decode()
            .map_err(|_| VisionError::malformed("invalid image pixels"))?;
        if image.width() != self.width || image.height() != self.height {
            return Err(VisionError::malformed("decoded image dimensions changed"));
        }
        Ok(image.into_rgb8().into_raw())
    }
}

#[derive(Clone, Debug, Error, Serialize, PartialEq, Eq)]
#[error("{code}: {message}")]
pub struct VisionError {
    pub code: &'static str,
    pub message: String,
    pub field: &'static str,
    pub observed: Option<u64>,
    pub limit: Option<u64>,
    pub unit: Option<&'static str>,
}
impl VisionError {
    fn malformed(message: impl Into<String>) -> Self {
        Self {
            code: "image_malformed",
            message: message.into(),
            field: "image",
            observed: None,
            limit: None,
            unit: None,
        }
    }
    fn limit(field: &'static str, observed: u64, limit: u64, unit: &'static str) -> Self {
        Self {
            code: "image_limit_exceeded",
            message: format!("{field} exceeds configured limit"),
            field,
            observed: Some(observed),
            limit: Some(limit),
            unit: Some(unit),
        }
    }
    pub fn unsupported(message: impl Into<String>) -> Self {
        Self {
            code: "image_unsupported",
            message: message.into(),
            field: "image",
            observed: None,
            limit: None,
            unit: None,
        }
    }
}

#[derive(Default)]
struct CacheState {
    bytes: u64,
    values: HashMap<String, AdmittedImage>,
}
#[derive(Clone)]
pub struct ImageAdmission {
    config: VisionConfig,
    cache: Arc<Mutex<CacheState>>,
}

#[derive(Clone, Default)]
pub(crate) struct RetainedImages {
    pub(crate) items: Vec<AdmittedImage>,
    _reservation: Option<Arc<RetentionReservation>>,
}

struct RetentionReservation {
    bytes: u64,
    retained_bytes: Arc<Mutex<u64>>,
}

impl Drop for RetentionReservation {
    fn drop(&mut self) {
        *self.retained_bytes.lock() -= self.bytes;
    }
}

pub(crate) struct RequestImages {
    admission: ImageAdmission,
    encoded_bytes: usize,
    decoded_bytes: usize,
    pixels: u64,
    pub(crate) images: Vec<AdmittedImage>,
}

impl RequestImages {
    pub(crate) fn new(config: VisionConfig) -> Self {
        Self {
            admission: ImageAdmission::new(config),
            encoded_bytes: 0,
            decoded_bytes: 0,
            pixels: 0,
            images: Vec::new(),
        }
    }
    pub(crate) fn retain(
        self,
        retained_bytes: &Arc<Mutex<u64>>,
    ) -> Result<RetainedImages, VisionError> {
        let bytes = self.admission.retained_bytes();
        if bytes == 0 {
            return Ok(RetainedImages::default());
        }
        let mut retained = retained_bytes.lock();
        let next = retained.saturating_add(bytes);
        let limit = self.admission.config.retention_capacity.0;
        if next > limit {
            return Err(VisionError::limit("retention_bytes", next, limit, "bytes"));
        }
        *retained = next;
        Ok(RetainedImages {
            items: self.images,
            _reservation: Some(Arc::new(RetentionReservation {
                bytes,
                retained_bytes: retained_bytes.clone(),
            })),
        })
    }

    pub(crate) fn push(&mut self, uri: &str) -> Result<(), VisionError> {
        let config = &self.admission.config;
        let count = self.images.len() + 1;
        if count > config.max_images {
            return Err(VisionError::limit(
                "images",
                count as u64,
                config.max_images as u64,
                "images",
            ));
        }
        let encoded = uri.split_once(',').map_or(0, |(_, payload)| payload.len());
        let total_encoded = self.encoded_bytes.saturating_add(encoded);
        if total_encoded > config.max_encoded_bytes {
            return Err(VisionError::limit(
                "encoded_bytes",
                total_encoded as u64,
                config.max_encoded_bytes as u64,
                "bytes",
            ));
        }
        let image = self.admission.admit_data_uri(uri)?;
        let total_decoded = self.decoded_bytes.saturating_add(image.bytes.len());
        if total_decoded > config.max_decoded_bytes {
            return Err(VisionError::limit(
                "decoded_bytes",
                total_decoded as u64,
                config.max_decoded_bytes as u64,
                "bytes",
            ));
        }
        let total_pixels = self.pixels.saturating_add(image.pixels);
        if total_pixels > config.max_total_pixels {
            return Err(VisionError::limit(
                "total_pixels",
                total_pixels,
                config.max_total_pixels,
                "pixels",
            ));
        }
        self.encoded_bytes = total_encoded;
        self.decoded_bytes = total_decoded;
        self.pixels = total_pixels;
        self.images.push(image);
        Ok(())
    }
}

impl ImageAdmission {
    pub fn new(config: VisionConfig) -> Self {
        Self {
            config,
            cache: Arc::new(Mutex::new(CacheState::default())),
        }
    }
    pub fn admit_data_uri(&self, value: &str) -> Result<AdmittedImage, VisionError> {
        let (header, encoded) = value
            .split_once(',')
            .ok_or_else(|| VisionError::malformed("image_url must be a base64 data URI"))?;
        let declared = header
            .strip_prefix("data:")
            .and_then(|value| value.strip_suffix(";base64"))
            .ok_or_else(|| VisionError::malformed("only base64 data URIs are supported"))?;
        self.admit_base64(declared, encoded)
    }
    pub fn admit_base64(
        &self,
        declared_mime: &str,
        encoded: &str,
    ) -> Result<AdmittedImage, VisionError> {
        if encoded.len() > self.config.max_encoded_bytes {
            return Err(VisionError::limit(
                "encoded_bytes",
                encoded.len() as u64,
                self.config.max_encoded_bytes as u64,
                "bytes",
            ));
        }
        let encoded = encoded.as_bytes();
        let normalized;
        let encoded = if encoded.iter().any(u8::is_ascii_whitespace) {
            normalized = encoded
                .iter()
                .copied()
                .filter(|byte| !byte.is_ascii_whitespace())
                .collect::<Vec<_>>();
            normalized.as_slice()
        } else {
            encoded
        };
        let bytes = STANDARD
            .decode(encoded)
            .map_err(|_| VisionError::malformed("invalid base64 image data"))?;
        if bytes.len() > self.config.max_decoded_bytes {
            return Err(VisionError::limit(
                "decoded_bytes",
                bytes.len() as u64,
                self.config.max_decoded_bytes as u64,
                "bytes",
            ));
        }
        let format = image::guess_format(&bytes)
            .map_err(|_| VisionError::unsupported("unsupported image format"))?;
        let actual_mime = match format {
            ImageFormat::Jpeg => "image/jpeg",
            ImageFormat::Png => "image/png",
            ImageFormat::WebP => "image/webp",
            ImageFormat::Gif => "image/gif",
            _ => {
                return Err(VisionError::unsupported(
                    "only JPEG, PNG, WebP, and static GIF are supported",
                ));
            }
        };
        if declared_mime != actual_mime {
            return Err(VisionError::malformed(format!(
                "declared MIME type does not match {actual_mime}"
            )));
        }
        let mut gif = None;
        let (width, height, has_alpha) = match format {
            ImageFormat::Jpeg => {
                let decoder = image::codecs::jpeg::JpegDecoder::new(Cursor::new(&bytes))
                    .map_err(|_| VisionError::malformed("invalid JPEG image"))?;
                (
                    decoder.dimensions().0,
                    decoder.dimensions().1,
                    decoder.color_type().has_alpha(),
                )
            }
            ImageFormat::Png => {
                let decoder = image::codecs::png::PngDecoder::new(Cursor::new(&bytes))
                    .map_err(|_| VisionError::malformed("invalid PNG image"))?;
                (
                    decoder.dimensions().0,
                    decoder.dimensions().1,
                    decoder.color_type().has_alpha(),
                )
            }
            ImageFormat::WebP => {
                let decoder = image::codecs::webp::WebPDecoder::new(Cursor::new(&bytes))
                    .map_err(|_| VisionError::malformed("invalid WebP image"))?;
                if decoder.has_animation() {
                    return Err(VisionError::unsupported(
                        "animated WebP images are unsupported",
                    ));
                }
                (
                    decoder.dimensions().0,
                    decoder.dimensions().1,
                    decoder.color_type().has_alpha(),
                )
            }
            ImageFormat::Gif => {
                let decoder = image::codecs::gif::GifDecoder::new(Cursor::new(&bytes))
                    .map_err(|_| VisionError::malformed("invalid GIF"))?;
                let (width, height) = decoder.dimensions();
                let has_alpha = decoder.color_type().has_alpha();
                gif = Some(decoder);
                (width, height, has_alpha)
            }
            _ => unreachable!("format validated above"),
        };
        if width > self.config.max_dimension {
            return Err(VisionError::limit(
                "width",
                width as u64,
                self.config.max_dimension as u64,
                "pixels",
            ));
        }
        if height > self.config.max_dimension {
            return Err(VisionError::limit(
                "height",
                height as u64,
                self.config.max_dimension as u64,
                "pixels",
            ));
        }
        let pixels = u64::from(width).saturating_mul(u64::from(height));
        if pixels > self.config.max_total_pixels {
            return Err(VisionError::limit(
                "total_pixels",
                pixels,
                self.config.max_total_pixels,
                "pixels",
            ));
        }
        if let Some(decoder) = gif {
            let mut frames = decoder.into_frames();
            match frames.next() {
                Some(Ok(_)) => {}
                _ => return Err(VisionError::malformed("invalid GIF image pixels")),
            }
            match frames.next() {
                Some(Ok(_)) => {
                    return Err(VisionError::unsupported(
                        "animated GIF images are unsupported",
                    ));
                }
                Some(Err(_)) => return Err(VisionError::malformed("invalid GIF image pixels")),
                None => {}
            }
        }
        let digest = format!("{:x}", Sha256::digest(&bytes));
        let mut cache = self.cache.lock();
        if let Some(existing) = cache.values.get(&digest)
            && existing.bytes.as_ref() == bytes
        {
            return Ok(existing.clone());
        }
        let next = cache.bytes.saturating_add(bytes.len() as u64);
        if next > self.config.retention_capacity.0 {
            return Err(VisionError::limit(
                "retention_bytes",
                next,
                self.config.retention_capacity.0,
                "bytes",
            ));
        }
        let admitted = AdmittedImage {
            digest: digest.clone(),
            mime_type: actual_mime.into(),
            width,
            height,
            pixels,
            has_alpha,
            bytes: bytes.into(),
        };
        cache.bytes = next;
        cache.values.insert(digest, admitted.clone());
        Ok(admitted)
    }
    pub fn retained_bytes(&self) -> u64 {
        self.cache.lock().bytes
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::config::{ByteSize, VisionConfig};
    fn admission() -> ImageAdmission {
        ImageAdmission::new(VisionConfig::default())
    }
    #[test]
    fn validates_mime_and_deduplicates_exact_bytes() {
        let mut encoded = Cursor::new(Vec::new());
        image::DynamicImage::ImageRgba8(image::RgbaImage::from_pixel(
            1,
            1,
            image::Rgba([1, 2, 3, 255]),
        ))
        .write_to(&mut encoded, ImageFormat::Png)
        .unwrap();
        let png = STANDARD.encode(encoded.into_inner());
        let images = admission();
        let first = images
            .admit_data_uri(&format!("data:image/png;base64,{png}"))
            .unwrap();
        assert_eq!(first.rgb8().unwrap(), [1, 2, 3]);
        let retained = images.retained_bytes();
        assert_eq!(
            images.admit_base64("image/png", &png).unwrap().digest,
            first.digest
        );
        assert_eq!(images.retained_bytes(), retained);
        assert_eq!(
            images.admit_base64("image/jpeg", &png).unwrap_err().code,
            "image_malformed"
        );
    }
    #[test]
    fn rejects_remote_and_unsupported_content() {
        assert_eq!(
            admission()
                .admit_data_uri("https://example.test/a.png")
                .unwrap_err()
                .code,
            "image_malformed"
        );
        assert_eq!(
            admission()
                .admit_base64("image/svg+xml", "PHN2Zy8+")
                .unwrap_err()
                .code,
            "image_unsupported"
        );
    }
    #[test]
    fn aggregate_budgets_count_repeated_images_and_release_retention() {
        let mut encoded = Cursor::new(Vec::new());
        image::DynamicImage::ImageRgb8(image::RgbImage::from_pixel(2, 1, image::Rgb([1, 2, 3])))
            .write_to(&mut encoded, ImageFormat::Png)
            .unwrap();
        let bytes = encoded.into_inner();
        let payload = STANDARD.encode(&bytes);
        let uri = format!("data:image/png;base64,{payload}");
        for (config, field, limit) in [
            (
                VisionConfig {
                    max_images: 1,
                    ..Default::default()
                },
                "images",
                1,
            ),
            (
                VisionConfig {
                    max_encoded_bytes: payload.len(),
                    ..Default::default()
                },
                "encoded_bytes",
                payload.len() as u64,
            ),
            (
                VisionConfig {
                    max_decoded_bytes: bytes.len(),
                    ..Default::default()
                },
                "decoded_bytes",
                bytes.len() as u64,
            ),
            (
                VisionConfig {
                    max_total_pixels: 2,
                    ..Default::default()
                },
                "total_pixels",
                2,
            ),
        ] {
            let mut request = RequestImages::new(config);
            request.push(&uri).unwrap();
            let error = request.push(&uri).unwrap_err();
            assert_eq!(error.field, field);
            assert_eq!(error.observed, Some(limit * 2));
        }
        let retained = Arc::new(Mutex::new(0));
        let admit = || {
            let mut images = RequestImages::new(VisionConfig {
                retention_capacity: ByteSize(bytes.len() as u64),
                ..Default::default()
            });
            images.push(&uri).unwrap();
            images.push(&uri).unwrap();
            images.retain(&retained)
        };
        let first = admit().unwrap();
        assert!(Arc::ptr_eq(&first.items[0].bytes, &first.items[1].bytes));
        let clone = first.clone();
        drop(first);
        assert_eq!(admit().err().unwrap().field, "retention_bytes");
        drop(clone);
        assert!(admit().is_ok());
    }

    #[test]
    fn enforces_encoded_decoded_geometry_and_retention_limits() {
        let mut encoded = Cursor::new(Vec::new());
        image::DynamicImage::ImageRgb8(image::RgbImage::from_pixel(2, 1, image::Rgb([1, 2, 3])))
            .write_to(&mut encoded, ImageFormat::Png)
            .unwrap();
        let png = STANDARD.encode(encoded.into_inner());
        assert_eq!(
            admission()
                .admit_data_uri("not-a-data-uri")
                .unwrap_err()
                .code,
            "image_malformed"
        );
        assert_eq!(
            admission()
                .admit_base64("image/png", "!!!")
                .unwrap_err()
                .code,
            "image_malformed"
        );

        let config = VisionConfig {
            max_encoded_bytes: 1,
            ..Default::default()
        };
        assert_eq!(
            ImageAdmission::new(config)
                .admit_base64("image/png", &png)
                .unwrap_err()
                .field,
            "encoded_bytes"
        );
        let config = VisionConfig {
            max_decoded_bytes: 1,
            ..Default::default()
        };
        assert_eq!(
            ImageAdmission::new(config)
                .admit_base64("image/png", &png)
                .unwrap_err()
                .field,
            "decoded_bytes"
        );
        let config = VisionConfig {
            max_dimension: 1,
            ..Default::default()
        };
        assert_eq!(
            ImageAdmission::new(config)
                .admit_base64("image/png", &png)
                .unwrap_err()
                .field,
            "width"
        );
        let config = VisionConfig {
            max_total_pixels: 1,
            ..Default::default()
        };
        assert_eq!(
            ImageAdmission::new(config)
                .admit_base64("image/png", &png)
                .unwrap_err()
                .field,
            "total_pixels"
        );
        let config = VisionConfig {
            retention_capacity: ByteSize(1),
            ..Default::default()
        };
        assert_eq!(
            ImageAdmission::new(config)
                .admit_base64("image/png", &png)
                .unwrap_err()
                .field,
            "retention_bytes"
        );
    }
}
