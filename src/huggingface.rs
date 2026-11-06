//! HuggingFace Hub integration for downloading GGUF models
//!
//! This module provides functionality to:
//! - List GGUF files in a HuggingFace repository
//! - Download models with progress indication
//! - Manage a local model cache

use std::fs::{self, File};
use std::io::{self, Write};
use std::path::{Path, PathBuf};

use indicatif::{ProgressBar, ProgressStyle};
use serde::Deserialize;

/// Error types for HuggingFace operations
#[derive(thiserror::Error, Debug)]
#[non_exhaustive]
pub enum HfError {
    /// A transfer failed for a reason the HTTP layer alone does not
    /// explain: a gated repository, or a server that ignored `Range`.
    #[error("{0}")]
    DownloadError(String),

    #[error("HTTP request failed: {0}")]
    RequestError(#[from] reqwest::Error),

    #[error("IO error: {0}")]
    IoError(#[from] io::Error),

    #[error("JSON parsing error: {0}")]
    JsonError(#[from] serde_json::Error),

    #[error("Repository not found: {0}")]
    RepoNotFound(String),

    #[error("File not found in repository: {0}")]
    FileNotFound(String),

    #[error("Invalid repository format. Expected 'owner/repo' or full URL")]
    InvalidRepoFormat,

    #[error("No GGUF files found in repository")]
    NoGgufFiles,

    #[error(
        "Downloaded file size mismatch for {filename}: expected {expected} bytes, got {actual} bytes"
    )]
    SizeMismatch {
        filename: String,
        expected: u64,
        actual: u64,
    },

    #[error(
        "Content check failed for {filename}: the repository lists sha256 {expected}, the \
         downloaded bytes hash to {actual}"
    )]
    ChecksumMismatch {
        filename: String,
        expected: String,
        actual: String,
    },
}

/// Compare the number of bytes actually written against the expected size.
///
/// `expected` is `None` when the size is unknown (e.g. the response carried no
/// `Content-Length` header), in which case the check is skipped and `Ok(())`
/// is returned. On a mismatch the `(expected, actual)` pair is returned so the
/// caller can build a precise error.
fn check_download_size(expected: Option<u64>, actual: u64) -> Result<(), (u64, u64)> {
    match expected {
        Some(expected) if expected != actual => Err((expected, actual)),
        _ => Ok(()),
    }
}

pub type HfResult<T> = Result<T, HfError>;

/// Detected repository content type (GGUF vs SafeTensors).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RepoType {
    /// Repository contains `.gguf` files
    Gguf,
    /// Repository contains `.safetensors` files (native HuggingFace format)
    SafeTensors,
    /// Could not determine repository type
    Unknown,
}

/// File information from HuggingFace API
#[derive(Debug, Clone, Deserialize)]
pub struct HfFileInfo {
    /// File path/name
    pub path: String,
    /// File type ("file" or "directory")
    #[serde(rename = "type")]
    pub file_type: Option<String>,
    /// File size (for non-LFS files)
    pub size: Option<u64>,
    /// LFS info (for large files)
    pub lfs: Option<LfsInfo>,
}

#[derive(Debug, Clone, Deserialize)]
pub struct LfsInfo {
    pub size: u64,
    /// The object's sha256, as Git LFS records it.
    ///
    /// This is the only end-to-end content check available: Content-Length
    /// proves a transfer was not truncated, and nothing more. A proxy that
    /// serves a stale object, a mirror with a corrupted blob, or a disk that
    /// flipped a bit all produce a full-length file that passes the size
    /// check and then decodes as garbage several hours into a conversion.
    pub oid: Option<String>,
}

impl HfFileInfo {
    /// Get the filename (last component of path)
    pub fn filename(&self) -> &str {
        &self.path
    }
}

impl HfFileInfo {
    /// What this file's bytes must satisfy to be trusted.
    pub fn integrity(&self) -> FileIntegrity {
        FileIntegrity {
            size: self.file_size(),
            sha256: self
                .lfs
                .as_ref()
                .and_then(|l| l.oid.as_deref())
                // The API has used both a bare hex digest and a
                // `sha256:`-prefixed one; accept either rather than silently
                // comparing a digest against a prefixed string and failing
                // every download.
                // Lowercase BEFORE trimming: the prefix has been seen
                // capitalised, and trimming first would leave it attached.
                .map(|o| {
                    o.to_ascii_lowercase()
                        .trim_start_matches("sha256:")
                        .to_string()
                }),
        }
    }

    /// Get the actual file size (from LFS if available, otherwise direct size)
    pub fn file_size(&self) -> Option<u64> {
        self.lfs.as_ref().map(|lfs| lfs.size).or(self.size)
    }

    /// Check if this is a file (not a directory)
    pub fn is_file(&self) -> bool {
        self.file_type.as_deref() == Some("file")
    }
}

/// Whether a completed transfer's bytes are acceptable.
///
/// Distinct from `Result` on purpose: a rejected file and a failed transfer
/// are both errors to the caller but call for opposite cleanup, and encoding
/// that in the type stops the two paths from being merged by someone tidying
/// up later.
enum Verification {
    Ok,
    Rejected(HfError),
}

/// What a downloaded file must match to be accepted into the cache.
///
/// Both fields are optional because the Hub does not always supply them:
/// small non-LFS files carry a size but no oid, and a stub or mirror may
/// carry neither. A check that cannot be performed is skipped rather than
/// treated as a failure -- but a check that CAN be performed is not
/// optional, because the alternative is promoting bad bytes into a cache
/// that later runs read without re-checking.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct FileIntegrity {
    pub size: Option<u64>,
    /// Lowercase hex sha256, without any `sha256:` prefix.
    pub sha256: Option<String>,
}

/// Repository information
#[derive(Debug, Clone, Deserialize)]
pub struct RepoInfo {
    pub id: String,
    #[serde(rename = "modelId")]
    pub model_id: Option<String>,
    pub author: Option<String>,
    pub downloads: Option<u64>,
    pub likes: Option<u64>,
    pub tags: Option<Vec<String>>,
}

/// HuggingFace Hub client
pub struct HfClient {
    /// Base URL for HuggingFace Hub API
    api_base: String,
    /// Base URL for file downloads
    download_base: String,
    /// HTTP client
    client: reqwest::blocking::Client,
    /// Local cache directory
    cache_dir: PathBuf,
    /// Bearer token for gated repositories, read once at construction.
    ///
    /// Without it a gated repo answers 401 and the converter fails tens of
    /// gigabytes in with an HTTP error rather than a message about access.
    token: Option<String>,
}

impl Default for HfClient {
    fn default() -> Self {
        Self::new()
    }
}

impl HfClient {
    /// Create a new HuggingFace client with default settings
    pub fn new() -> Self {
        let cache_dir = Self::default_cache_dir();
        Self {
            api_base: format!("{}/api", Self::endpoint_base()),
            download_base: Self::endpoint_base(),
            client: reqwest::blocking::Client::builder()
                .user_agent("llama-rs/0.1.0")
                .build()
                .expect("Failed to create HTTP client"),
            cache_dir,
            token: Self::token_from_env(),
        }
    }

    /// Hub endpoint, overridable via `HF_ENDPOINT`.
    ///
    /// The variable is the standard way to point at a mirror or an internal
    /// proxy, which some networks require; it also lets the range-request
    /// tests run against a local server instead of reaching the real Hub.
    fn endpoint_base() -> String {
        std::env::var("HF_ENDPOINT")
            .ok()
            .map(|s| s.trim_end_matches('/').to_string())
            .filter(|s| !s.is_empty())
            .unwrap_or_else(|| "https://huggingface.co".to_string())
    }

    /// The HF access token, if the environment supplies one.
    ///
    /// Both spellings are in circulation -- `HF_TOKEN` is what the current
    /// CLI writes, `HUGGING_FACE_HUB_TOKEN` is the older `huggingface_hub`
    /// name -- and users have one or the other, so accept both.
    fn token_from_env() -> Option<String> {
        ["HF_TOKEN", "HUGGING_FACE_HUB_TOKEN"]
            .iter()
            .find_map(|k| std::env::var(k).ok())
            .filter(|t| !t.trim().is_empty())
    }

    /// Attach the bearer token to a request when one is configured.
    fn authed(&self, req: reqwest::blocking::RequestBuilder) -> reqwest::blocking::RequestBuilder {
        match &self.token {
            Some(t) => req.bearer_auth(t),
            None => req,
        }
    }

    /// Read a byte range of a repository file without downloading the rest.
    ///
    /// The converter's planning pass needs every input shard's SafeTensors
    /// header -- tensor names, dtypes and shapes -- before it can write
    /// output shard 1, because `split.tensors.count` and the `-of-NNNNN`
    /// suffix are baked into that first shard and validated on read. The
    /// index file maps names to shards but carries no shapes, so the headers
    /// are the only source. Pulling whole 5 GB shards to read a few KB of
    /// header each would defeat the point of streaming.
    ///
    /// `end` is INCLUSIVE, matching HTTP's byte-range semantics.
    ///
    /// A server that ignores `Range` answers 200 with the whole body instead
    /// of 206. That is not treated as success: silently accepting it would
    /// buffer an entire shard into memory here.
    pub fn download_range(
        &self,
        repo_id: &str,
        filename: &str,
        start: u64,
        end: u64,
    ) -> HfResult<Vec<u8>> {
        if end < start {
            return Err(HfError::DownloadError(format!(
                "invalid byte range {start}..={end} for {filename}"
            )));
        }
        let url = format!(
            "{}/{}/resolve/main/{}",
            self.download_base, repo_id, filename
        );
        let response = self
            .authed(self.client.get(&url))
            .header(reqwest::header::RANGE, format!("bytes={start}-{end}"))
            .send()?;

        let status = response.status();
        if status == reqwest::StatusCode::UNAUTHORIZED || status == reqwest::StatusCode::FORBIDDEN {
            return Err(HfError::DownloadError(format!(
                "{repo_id} returned {status} for {filename}; it is probably a gated \
                 repository -- set HF_TOKEN to an account that has accepted its terms"
            )));
        }
        if status != reqwest::StatusCode::PARTIAL_CONTENT {
            return Err(HfError::DownloadError(format!(
                "range request for {filename} returned {status}, expected 206 Partial \
                 Content; the server ignored the Range header and would have sent the \
                 whole file"
            )));
        }

        let bytes = response.bytes()?;
        let want = (end - start + 1) as usize;
        if bytes.len() != want {
            return Err(HfError::DownloadError(format!(
                "range request for {filename} returned {} bytes, expected {want}",
                bytes.len()
            )));
        }
        Ok(bytes.to_vec())
    }

    /// Create a client with a custom cache directory
    pub fn with_cache_dir(cache_dir: PathBuf) -> Self {
        Self {
            cache_dir,
            ..Self::new()
        }
    }

    /// Create a client for a specific Hub endpoint (a mirror, or a local stub
    /// in tests) and cache directory, without consulting `HF_ENDPOINT`.
    pub fn with_endpoint(endpoint: &str, cache_dir: PathBuf) -> Self {
        let base = endpoint.trim_end_matches('/').to_string();
        Self {
            api_base: format!("{base}/api"),
            download_base: base,
            cache_dir,
            ..Self::new()
        }
    }

    /// Get the default cache directory
    pub fn default_cache_dir() -> PathBuf {
        if let Some(proj_dirs) = directories::ProjectDirs::from("com", "llama-rs", "llama-rs") {
            proj_dirs.cache_dir().join("models")
        } else {
            // Fallback to home directory
            dirs_fallback()
                .join(".cache")
                .join("llama-rs")
                .join("models")
        }
    }

    /// Get the cache directory
    pub fn cache_dir(&self) -> &Path {
        &self.cache_dir
    }

    /// Parse a repository identifier (handles "owner/repo" and full URLs)
    pub fn parse_repo_id(repo: &str) -> HfResult<String> {
        // Handle full URLs
        if repo.starts_with("https://huggingface.co/") {
            let path = repo.strip_prefix("https://huggingface.co/").unwrap();
            let parts: Vec<&str> = path.split('/').collect();
            if parts.len() >= 2 {
                return Ok(format!("{}/{}", parts[0], parts[1]));
            }
        }

        // Handle owner/repo format
        if repo.contains('/') && !repo.contains("://") {
            let parts: Vec<&str> = repo.split('/').collect();
            if parts.len() == 2 && !parts[0].is_empty() && !parts[1].is_empty() {
                return Ok(repo.to_string());
            }
        }

        Err(HfError::InvalidRepoFormat)
    }

    /// Get repository information
    pub fn repo_info(&self, repo_id: &str) -> HfResult<RepoInfo> {
        let url = format!("{}/models/{}", self.api_base, repo_id);
        let response = self.client.get(&url).send()?;

        if response.status() == reqwest::StatusCode::NOT_FOUND {
            return Err(HfError::RepoNotFound(repo_id.to_string()));
        }

        let info: RepoInfo = response.json()?;
        Ok(info)
    }

    /// List all files in a repository
    pub fn list_files(&self, repo_id: &str) -> HfResult<Vec<HfFileInfo>> {
        let url = format!("{}/models/{}/tree/main", self.api_base, repo_id);
        let response = self.client.get(&url).send()?;

        if response.status() == reqwest::StatusCode::NOT_FOUND {
            return Err(HfError::RepoNotFound(repo_id.to_string()));
        }

        let files: Vec<HfFileInfo> = response.json()?;
        Ok(files)
    }

    /// List the files directly under `path` in a repository (the Hub's tree
    /// listing is not recursive, so nested directories need their own call).
    /// Each entry's `path` is relative to the repository root.
    pub fn list_files_at(&self, repo_id: &str, path: &str) -> HfResult<Vec<HfFileInfo>> {
        let url = format!(
            "{}/models/{}/tree/main/{}",
            self.api_base,
            repo_id,
            path.trim_matches('/')
        );
        let response = self.client.get(&url).send()?;

        if response.status() == reqwest::StatusCode::NOT_FOUND {
            return Err(HfError::FileNotFound(format!("{repo_id}/{path}")));
        }

        let files: Vec<HfFileInfo> = response.error_for_status()?.json()?;
        Ok(files)
    }

    /// List only GGUF files in a repository
    pub fn list_gguf_files(&self, repo_id: &str) -> HfResult<Vec<HfFileInfo>> {
        let all_files = self.list_files(repo_id)?;
        let gguf_files: Vec<_> = all_files
            .into_iter()
            .filter(|f| f.is_file() && f.path.ends_with(".gguf"))
            .collect();

        if gguf_files.is_empty() {
            return Err(HfError::NoGgufFiles);
        }

        Ok(gguf_files)
    }

    /// Detect whether a repository contains GGUF or SafeTensors files.
    ///
    /// Checks file extensions in the repository's top-level listing.
    /// GGUF takes priority if both formats are present.
    pub fn detect_repo_type(&self, repo_id: &str) -> HfResult<RepoType> {
        let files = self.list_files(repo_id)?;
        let has_gguf = files
            .iter()
            .any(|f| f.is_file() && f.path.ends_with(".gguf"));
        let has_st = files
            .iter()
            .any(|f| f.is_file() && f.path.ends_with(".safetensors"));

        if has_gguf {
            Ok(RepoType::Gguf)
        } else if has_st {
            Ok(RepoType::SafeTensors)
        } else {
            Ok(RepoType::Unknown)
        }
    }

    /// Download a SafeTensors model bundle (weights + config + tokenizer).
    ///
    /// Downloads the root-level `.safetensors` files, `config.json`,
    /// `tokenizer.json`, `tokenizer_config.json`, and the sharding index if
    /// present (see [`is_safetensors_bundle_file`]).
    /// Returns the local directory path containing the downloaded files.
    pub fn download_safetensors_bundle(
        &self,
        repo_id: &str,
        show_progress: bool,
    ) -> HfResult<PathBuf> {
        let files = self.list_files(repo_id)?;

        // Keep each file's published size and digest alongside its name. The
        // listing already carries them, and dropping them here is how the
        // primary user-facing download ended up unverified while the
        // converter's own fetch was checked.
        let bundle_files: Vec<(&str, FileIntegrity)> = files
            .iter()
            .filter(|f| f.is_file())
            .filter(|f| is_safetensors_bundle_file(&f.path))
            .map(|f| (f.path.as_str(), f.integrity()))
            .collect();

        if bundle_files.is_empty() {
            return Err(HfError::FileNotFound(
                "No SafeTensors files found in repository".into(),
            ));
        }

        // Download each file
        for (filename, expect) in &bundle_files {
            if show_progress {
                println!("Downloading: {}", filename);
            }
            self.download_file_verified(repo_id, filename, expect, show_progress)?;
        }

        // Return the cache directory for this repo
        let safe_repo = repo_id.replace('/', "--");
        Ok(self.cache_dir.join(safe_repo))
    }

    /// Get the local path where a file would be cached
    pub fn get_cached_path(&self, repo_id: &str, filename: &str) -> PathBuf {
        let safe_repo = repo_id.replace('/', "--");
        self.cache_dir.join(&safe_repo).join(filename)
    }

    /// Check if a file is already cached
    pub fn is_cached(&self, repo_id: &str, filename: &str) -> bool {
        self.get_cached_path(repo_id, filename).exists()
    }

    /// Download a file from a repository with progress indication
    pub fn download_file(
        &self,
        repo_id: &str,
        filename: &str,
        show_progress: bool,
    ) -> HfResult<PathBuf> {
        self.download_file_verified(repo_id, filename, &FileIntegrity::default(), show_progress)
    }

    /// Download `filename`, resuming a partial transfer and verifying the
    /// result against `expect`.
    ///
    /// Two things distinguish this from a plain GET-to-file:
    ///
    /// **It resumes.** A 400 GB checkpoint shard takes long enough that a
    /// dropped connection is the normal case, not the exceptional one.
    /// Restarting from zero each time turns a transient network blip into
    /// hours of re-transfer, and on a slow link the download can fail to
    /// converge at all. So a transport failure LEAVES the partial file in
    /// place and the next call continues it with a `Range` request.
    ///
    /// **It verifies content, not length.** Content-Length only proves the
    /// transfer was not cut short. When the repository publishes an LFS
    /// sha256, the bytes are hashed and compared, because everything
    /// downstream -- conversion, inference -- reads this file out of the
    /// cache without ever checking it again.
    ///
    /// A file that fails verification is DELETED rather than kept for
    /// resumption: its bytes are known-wrong, so resuming would append good
    /// bytes onto bad ones forever.
    pub fn download_file_verified(
        &self,
        repo_id: &str,
        filename: &str,
        expect: &FileIntegrity,
        show_progress: bool,
    ) -> HfResult<PathBuf> {
        let cached_path = self.get_cached_path(repo_id, filename);

        // Check if already downloaded
        if cached_path.exists() {
            if show_progress {
                println!("File already cached: {}", cached_path.display());
            }
            return Ok(cached_path);
        }

        // Create the cache directory, including any nested subdirectory of
        // the filename (e.g. `adapter/adapter_config.json`).
        ensure_parent_dir(&cached_path)?;

        // Build download URL
        let url = format!(
            "{}/{}/resolve/main/{}",
            self.download_base, repo_id, filename
        );

        if show_progress {
            println!("Downloading from: {}", url);
        }

        // Resume point. A leftover `.tmp` is a previous attempt that died in
        // transit, not garbage: it is only left behind on transport errors,
        // and any file that failed VERIFICATION was deleted rather than kept.
        let temp_path = cached_path.with_extension("tmp");
        let resume_from = std::fs::metadata(&temp_path).map(|m| m.len()).unwrap_or(0);

        let mut request = self.client.get(&url);
        if resume_from > 0 {
            request = request.header(reqwest::header::RANGE, format!("bytes={resume_from}-"));
        }
        let response = request.send()?;

        if response.status() == reqwest::StatusCode::NOT_FOUND {
            return Err(HfError::FileNotFound(filename.to_string()));
        }

        // A server that ignores `Range` answers 200 with the whole body. That
        // is not an error -- it just means the resume did not take, so the
        // partial has to be discarded rather than appended to, which would
        // duplicate its bytes.
        let resuming = resume_from > 0 && response.status() == reqwest::StatusCode::PARTIAL_CONTENT;
        if resume_from > 0 && !resuming && show_progress {
            println!("server ignored Range; restarting the download from zero");
        }
        let resume_from = if resuming { resume_from } else { 0 };

        // Content-Length describes the REMAINDER on a 206, so the file's total
        // is that plus what is already on disk.
        let total_size = response.content_length().map(|c| c + resume_from);

        // Create progress bar
        let progress_bar = if show_progress {
            let pb = if let Some(size) = total_size {
                let pb = ProgressBar::new(size);
                pb.set_style(
                    ProgressStyle::default_bar()
                        .template("{spinner:.green} [{elapsed_precise}] [{bar:40.cyan/blue}] {bytes}/{total_bytes} ({eta})")
                        .unwrap()
                        .progress_chars("#>-"),
                );
                pb
            } else {
                let pb = ProgressBar::new_spinner();
                pb.set_style(
                    ProgressStyle::default_spinner()
                        .template("{spinner:.green} [{elapsed_precise}] {bytes}")
                        .unwrap(),
                );
                pb
            };
            Some(pb)
        } else {
            None
        };

        // Stream the body into the temp file, check it, and only then promote
        // it into the cache. The two failure modes are handled differently
        // afterwards -- see `Verification` below -- because they mean opposite
        // things about whether the bytes on disk are worth keeping.
        let want_hash = expect.sha256.is_some();
        let download_result = (|| -> HfResult<Verification> {
            let mut file = if resume_from > 0 {
                fs::OpenOptions::new().append(true).open(&temp_path)?
            } else {
                File::create(&temp_path)?
            };

            // Seed the hasher from the bytes already on disk. Re-reading a
            // partial file costs a local disk pass; not doing so would mean
            // giving up either resumption or verification, and a resumed
            // download is exactly the case where verification matters most.
            let mut hasher = want_hash.then(<sha2::Sha256 as sha2::Digest>::new);
            if let Some(h) = hasher.as_mut()
                && resume_from > 0
            {
                use std::io::Read;
                let mut existing = File::open(&temp_path)?;
                let mut buf = vec![0u8; 1 << 20];
                loop {
                    let n = existing.read(&mut buf)?;
                    if n == 0 {
                        break;
                    }
                    sha2::Digest::update(h, &buf[..n]);
                }
            }

            let mut downloaded: u64 = resume_from;
            let mut buffer = [0u8; 8192];

            use std::io::Read;
            let mut reader = response;

            loop {
                let bytes_read = reader.read(&mut buffer)?;
                if bytes_read == 0 {
                    break;
                }

                file.write_all(&buffer[..bytes_read])?;
                if let Some(h) = hasher.as_mut() {
                    sha2::Digest::update(h, &buffer[..bytes_read]);
                }
                downloaded += bytes_read as u64;

                if let Some(ref pb) = progress_bar {
                    pb.set_position(downloaded);
                }
            }

            file.flush()?;
            drop(file);

            // Prefer the size the REPOSITORY published over Content-Length:
            // the header describes this response, the repository describes
            // the object, and a truncating proxy gets both to agree.
            // `filter(> 0)`: a listing that reports zero for a non-empty
            // object is a stub or a partial API response, not a claim that
            // the file is empty, and letting it win over Content-Length turns
            // an unreliable metadata endpoint into a hard download failure.
            // A genuinely empty object still gets checked -- Content-Length
            // is 0 for it too.
            let expected_size = expect.size.filter(|s| *s > 0).or(total_size);
            if let Err((expected, actual)) = check_download_size(expected_size, downloaded) {
                return Ok(Verification::Rejected(HfError::SizeMismatch {
                    filename: filename.to_string(),
                    expected,
                    actual,
                }));
            }

            if let (Some(h), Some(want)) = (hasher, expect.sha256.as_deref()) {
                // sha2 0.11 returns a generic array with no LowerHex impl.
                let got: String = sha2::Digest::finalize(h)
                    .iter()
                    .map(|b| format!("{b:02x}"))
                    .collect();
                if got != want {
                    return Ok(Verification::Rejected(HfError::ChecksumMismatch {
                        filename: filename.to_string(),
                        expected: want.to_string(),
                        actual: got,
                    }));
                }
            }

            fs::rename(&temp_path, &cached_path)?;
            Ok(Verification::Ok)
        })();

        if let Some(pb) = progress_bar {
            pb.finish_with_message("Download complete");
        }

        match download_result {
            Ok(Verification::Ok) => {}
            // The bytes are known-wrong. Keeping them would make the next
            // attempt append onto a bad prefix and fail forever.
            Ok(Verification::Rejected(e)) => {
                let _ = fs::remove_file(&temp_path);
                return Err(e);
            }
            // A transport or IO failure says nothing about the bytes that DID
            // arrive, so they stay on disk for the next call to resume from.
            // This is the whole point: on a 400 GB shard, discarding them
            // turns a blip into hours.
            Err(e) => return Err(e),
        }

        if show_progress {
            println!("Saved to: {}", cached_path.display());
        }

        Ok(cached_path)
    }

    /// Search for models on HuggingFace Hub
    pub fn search_models(&self, query: &str, limit: usize) -> HfResult<Vec<RepoInfo>> {
        let url = format!(
            "{}/models?search={}&filter=gguf&limit={}",
            self.api_base, query, limit
        );
        let response = self.client.get(&url).send()?;
        let models: Vec<RepoInfo> = response.json()?;
        Ok(models)
    }

    /// Clear the model cache
    pub fn clear_cache(&self) -> HfResult<()> {
        if self.cache_dir.exists() {
            fs::remove_dir_all(&self.cache_dir)?;
        }
        Ok(())
    }

    /// Get the total size of the cache in bytes
    pub fn cache_size(&self) -> HfResult<u64> {
        if !self.cache_dir.exists() {
            return Ok(0);
        }

        let mut total = 0u64;
        for entry in walkdir(&self.cache_dir)? {
            if entry.is_file() {
                total += entry.metadata()?.len();
            }
        }
        Ok(total)
    }

    /// List all cached models
    pub fn list_cached(&self) -> HfResult<Vec<(String, PathBuf)>> {
        let mut cached = Vec::new();

        if !self.cache_dir.exists() {
            return Ok(cached);
        }

        for entry in fs::read_dir(&self.cache_dir)? {
            let entry = entry?;
            let path = entry.path();

            if path.is_dir() {
                let repo_name = path
                    .file_name()
                    .and_then(|n| n.to_str())
                    .map(|s| s.replace("--", "/"))
                    .unwrap_or_default();

                for file_entry in fs::read_dir(&path)? {
                    let file_entry = file_entry?;
                    let file_path = file_entry.path();

                    if file_path.extension().is_some_and(|ext| ext == "gguf") {
                        cached.push((repo_name.clone(), file_path));
                    }
                }
            }
        }

        Ok(cached)
    }
}

/// Helper to walk directory recursively
fn walkdir(path: &Path) -> io::Result<Vec<PathBuf>> {
    let mut entries = Vec::new();

    if path.is_dir() {
        for entry in fs::read_dir(path)? {
            let entry = entry?;
            let path = entry.path();

            if path.is_dir() {
                entries.extend(walkdir(&path)?);
            } else {
                entries.push(path);
            }
        }
    }

    Ok(entries)
}

/// Whether a repository file belongs to a SafeTensors model bundle.
///
/// Only root-level files are taken: the `*.safetensors` weights, `config.json`,
/// the tokenizer files and the sharding index. Files in subdirectories (LoRA
/// adapters, vision towers, alternate exports) are skipped, since the loader
/// never reads them and they can add gigabytes to the download.
pub fn is_safetensors_bundle_file(path: &str) -> bool {
    if path.contains('/') {
        return false;
    }
    path.ends_with(".safetensors")
        || path == "config.json"
        || path == "tokenizer.json"
        || path == "tokenizer_config.json"
        || path == "model.safetensors.index.json"
}

/// Create the parent directory of `path` (and any missing ancestors).
fn ensure_parent_dir(path: &Path) -> io::Result<()> {
    if let Some(parent) = path.parent() {
        fs::create_dir_all(parent)?;
    }
    Ok(())
}

/// Fallback for getting home directory
fn dirs_fallback() -> PathBuf {
    std::env::var("HOME")
        .map(PathBuf::from)
        .unwrap_or_else(|_| PathBuf::from("."))
}

/// Format bytes into human-readable string
pub fn format_bytes(bytes: u64) -> String {
    const KB: u64 = 1024;
    const MB: u64 = KB * 1024;
    const GB: u64 = MB * 1024;

    if bytes >= GB {
        format!("{:.2} GB", bytes as f64 / GB as f64)
    } else if bytes >= MB {
        format!("{:.2} MB", bytes as f64 / MB as f64)
    } else if bytes >= KB {
        format!("{:.2} KB", bytes as f64 / KB as f64)
    } else {
        format!("{} B", bytes)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn bundle_selection_skips_nested_safetensors() {
        let listing = [
            "model-00001-of-00004.safetensors",
            "model-00004-of-00004.safetensors",
            "model.safetensors.index.json",
            "config.json",
            "tokenizer.json",
            "tokenizer_config.json",
            "head.safetensors",
            "README.md",
            "calibration.json",
            "adapter/adapter_model.safetensors",
            "adapter/adapter_config.json",
            "adapter_vllm/adapter_model.safetensors",
            "vl/adapter_vllm/adapter_model.safetensors",
            "vl/model-00001-of-00002.safetensors",
        ];
        let picked: Vec<&str> = listing
            .iter()
            .copied()
            .filter(|p| is_safetensors_bundle_file(p))
            .collect();
        assert_eq!(
            picked,
            [
                "model-00001-of-00004.safetensors",
                "model-00004-of-00004.safetensors",
                "model.safetensors.index.json",
                "config.json",
                "tokenizer.json",
                "tokenizer_config.json",
                "head.safetensors",
            ]
        );
    }

    #[test]
    fn cached_path_supports_nested_filenames() {
        let tmp = tempfile::tempdir().unwrap();
        let client = HfClient::with_cache_dir(tmp.path().to_path_buf());
        let path = client.get_cached_path("autotrust/JEV-9B", "adapter/adapter_config.json");
        assert_eq!(
            path,
            tmp.path()
                .join("autotrust--JEV-9B")
                .join("adapter")
                .join("adapter_config.json")
        );
        ensure_parent_dir(&path).unwrap();
        assert!(tmp.path().join("autotrust--JEV-9B/adapter").is_dir());
        std::fs::write(&path, b"{}").unwrap();
        assert!(client.is_cached("autotrust/JEV-9B", "adapter/adapter_config.json"));
    }

    #[test]
    fn test_parse_repo_id() {
        assert_eq!(
            HfClient::parse_repo_id("Qwen/Qwen2.5-0.5B-Instruct-GGUF").unwrap(),
            "Qwen/Qwen2.5-0.5B-Instruct-GGUF"
        );

        assert_eq!(
            HfClient::parse_repo_id("https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct-GGUF")
                .unwrap(),
            "Qwen/Qwen2.5-0.5B-Instruct-GGUF"
        );

        assert!(HfClient::parse_repo_id("invalid").is_err());
    }

    #[test]
    fn test_check_download_size_matches() {
        // Exact match passes.
        assert!(check_download_size(Some(1024), 1024).is_ok());
    }

    #[test]
    fn test_check_download_size_absent_header_skips() {
        // No Content-Length -> cannot verify, must not error.
        assert!(check_download_size(None, 0).is_ok());
        assert!(check_download_size(None, 999_999).is_ok());
    }

    #[test]
    fn test_check_download_size_truncated() {
        // Fewer bytes than expected (truncated stream) is a mismatch.
        assert_eq!(check_download_size(Some(2048), 1024), Err((2048, 1024)));
    }

    #[test]
    fn test_check_download_size_overrun() {
        // More bytes than expected is also a mismatch.
        assert_eq!(check_download_size(Some(1024), 2048), Err((1024, 2048)));
    }

    #[test]
    fn test_format_bytes() {
        assert_eq!(format_bytes(500), "500 B");
        assert_eq!(format_bytes(1500), "1.46 KB");
        assert_eq!(format_bytes(1_500_000), "1.43 MB");
        assert_eq!(format_bytes(1_500_000_000), "1.40 GB");
    }
}
