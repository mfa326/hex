use std::path::Path;
use std::sync::atomic::{AtomicBool, AtomicU8, AtomicU64, Ordering};
use std::time::Instant;

use color_eyre::eyre::{Result, WrapErr, eyre};
use transcribe_cpp::{Backend, Model, ModelOptions, RunOptions, TimestampKind};

use crate::app_settings::TranscriptionDevice;
use crate::transcription::gguf_session::{OfflineGgufSession, output_truncated};
use crate::transcription::gpu_health;
use crate::transcription::models::{
    ModelRuntime, TranscriptionModelId, TranscriptionSelection, download_with_progress, model_path,
    validate,
};
use crate::transcription::{
    StreamSetup, pad_gguf_samples, requires_closing_mark, trailing_silence_samples,
};

pub(crate) use crate::transcription::model_swap::ModelSwap;

/// A word or segment's start and end (ms from the clip's start) and text.
pub type TimedSpan = (i64, i64, String);

pub struct LocalTranscriber {
    selection: TranscriptionSelection,
    engine: Engine,
    device_label: String,
    /// Where it runs, for Settings and `hex status`.
    backend: crate::transcription::SpeechBackend,
    /// The device setting it loaded for.
    preference: TranscriptionDevice,
}

/// The recognizer a [`LocalTranscriber`] owns: transcribe.cpp's GGUF session,
/// or TinyASR's two-file model.
enum Engine {
    Gguf(Box<GgufEngine>),
    TinyAsr(Box<crate::transcription::tiny_asr::TinyAsrEngine>),
}

struct GgufEngine {
    session: OfflineGgufSession,
    options: RunOptions,
    max_audio_samples: Option<usize>,
    /// The finest timestamps the model gives, for a capture's or a meeting's
    /// word times.
    finest_timestamps: TimestampKind,
    /// The GPU it runs on; `None` on the CPU.
    gpu: Option<transcribe_cpp::Device>,
    /// A warm run of [`PREWARM_SAMPLES`] once loaded, in milliseconds;
    /// zero on the CPU unless Auto timed it against an integrated GPU.
    warm_ms: u128,
    /// It loaded on the CPU because the GPU ran out of memory, as it does
    /// when another copy of a model already fills it (#1170).
    gpu_full: bool,
    /// The GPU out-of-memory fallback it took mid-run, for the dictation
    /// engine to publish in Settings (#1984). Not saved.
    out_of_memory: Option<gpu_health::Failure>,
}

/// A live stream over the loaded recognizer.
pub(crate) enum LiveStream<'s, 'm> {
    Gguf(&'s mut transcribe_cpp::Stream<'m>),
    TinyAsr(Box<crate::transcription::tiny_asr::TinyAsrStream<'m>>),
}

/// 1.5 s of silence: what loading runs to warm a model and time it.
const PREWARM_SAMPLES: usize = 24_000;

/// An integrated GPU slower than this on a warm 1.5 s run (a fifth of real
/// time) may lose to the CPU, so Auto times the CPU too (#484). Healthy
/// GPUs run it in tens of milliseconds; the UHD 620 and Iris Plus 655 that
/// missed streaming deadlines ran a 35 s clip at about 0.4× real time.
const SLOW_WARM_MS: u128 = 300;

/// 8 s of silence: what Auto times the GPU and the CPU on before it picks the
/// CPU. On a 1.5 s run a GPU's fixed cost per run can outweigh the work, so a
/// GPU that ran real dictation 2.5× faster lost by 12 ms and was remembered as
/// slow (#3503); a dictation-length run times the work itself.
const COMPARE_SAMPLES: usize = 8 * 16_000;

/// Settings › Speech engine (`transcription_device`), for every later load.
static DEVICE: AtomicU8 = AtomicU8::new(0);

/// Whether [`set_device`] ran in this process; a command that never loaded
/// settings reads the saved choice instead ([`chosen_device`]).
static DEVICE_SET: AtomicBool = AtomicBool::new(false);

pub(crate) fn set_device(device: TranscriptionDevice) {
    DEVICE.store(device as u8, Ordering::Relaxed);
    DEVICE_SET.store(true, Ordering::Relaxed);
}

/// Settings › Speech engine as this process applied it, or as saved when it
/// never loaded settings (`hex model import`), so a gate that depends on it
/// reads the person's choice. A test starts from Auto.
pub(crate) fn chosen_device() -> TranscriptionDevice {
    if DEVICE_SET.load(Ordering::Relaxed) || cfg!(test) {
        device()
    } else {
        crate::app_settings::AppSettings::saved_transcription_device()
    }
}

pub(crate) fn device() -> TranscriptionDevice {
    match DEVICE.load(Ordering::Relaxed) {
        1 => TranscriptionDevice::Gpu,
        2 => TranscriptionDevice::Cpu,
        _ => TranscriptionDevice::Auto,
    }
}

pub fn install(selection: &TranscriptionSelection, canceled: &AtomicBool) -> Result<()> {
    let model = validate(selection)?;
    let downloaded = AtomicU64::new(0);
    println!("Installing {} ({})...", model.name, model.size_label());
    let path = download_with_progress(&model, canceled, &downloaded)?;
    println!(
        "Installed {} bytes at {}",
        downloaded.load(Ordering::Relaxed),
        path.display()
    );
    Ok(())
}

/// This launch registered the CPU alone: Speech engine was CPU when
/// [`init_backends`] ran, or someone chose GPU after the crash marker was
/// cleared (`retry_gpu_start`), so the GPU needs a restart.
static CPU_CHOSEN: AtomicBool = AtomicBool::new(false);

/// Registers transcribe.cpp's backends once per process and returns the
/// backend models load on: every GPU (`Auto`), or only the CPU when Speech
/// engine is CPU, so no GPU driver loads (#1253), or on Windows after this
/// build's launches crashed twice while ggml started a GPU (#662), or when
/// Windows' Vulkan loader lists no GPU (#4173). A GPU
/// driver crash can't be caught, so a marker file spans that work.
pub fn init_backends() -> Result<Backend> {
    static BACKEND: std::sync::OnceLock<Backend> = std::sync::OnceLock::new();
    if let Some(backend) = BACKEND.get() {
        return Ok(*backend);
    }
    transcribe_cpp::init_logging();
    let cpu_only = || {
        transcribe_cpp::init_backends_with(
            None::<&Path>,
            transcribe_cpp::BackendMask::for_backend(Backend::Cpu),
        )
        .wrap_err("could not initialize the CPU transcription backend")
    };
    // A person who chose CPU is never a crash fallback, and needs no marker.
    if device() == TranscriptionDevice::Cpu {
        cpu_only()?;
        CPU_CHOSEN.store(true, Ordering::Relaxed);
        return Ok(*BACKEND.get_or_init(|| Backend::Cpu));
    }
    #[cfg(target_os = "windows")]
    if gpu_guard::crashed_before() {
        gpu_health::set_crash_fallback();
        tracing::warn!(
            marker = %gpu_guard::marker().map(|path| path.display().to_string()).unwrap_or_default(),
            "this build crashed starting the GPU for transcription twice; transcribing on the CPU (Settings › Speech engine › Auto or GPU tries it again)"
        );
        cpu_only()?;
        return Ok(*BACKEND.get_or_init(|| Backend::Cpu));
    }
    let init = || {
        // A Vulkan loader that lists no GPU would spin ggml's device
        // enumeration forever (#4173); asked inside the marker's scope, so
        // a driver that crashes while answering counts as a GPU crash. A
        // loader too old for ggml already keeps ggml off Vulkan.
        #[cfg(all(target_os = "windows", target_arch = "x86_64"))]
        if !crate::windows::vulkan::missing() && !crate::windows::vulkan::lists_a_gpu() {
            return Ok(false);
        }
        transcribe_cpp::init_backends_default()?;
        // Enumerating the devices makes sure every backend started now.
        drop(transcribe_cpp::devices());
        Ok::<_, transcribe_cpp::Error>(true)
    };
    #[cfg(target_os = "windows")]
    let init = || gpu_guard::guarded(init);
    if !init().wrap_err("could not initialize transcription backends")? {
        cpu_only()?;
        return Ok(*BACKEND.get_or_init(|| Backend::Cpu));
    }
    Ok(*BACKEND.get_or_init(|| Backend::Auto))
}

/// The GPU needs a restart: this launch registered the CPU alone, and the
/// Speech engine now asks for the GPU (left CPU, or a person chose GPU after
/// a crash marker cleared it).
pub(crate) fn gpu_after_restart() -> bool {
    CPU_CHOSEN.load(Ordering::Relaxed) && device() != TranscriptionDevice::Cpu
}

/// How many GPU starts this build may crash before it stays on the CPU: one
/// automatic retry after a crash, and the CPU until an update or Settings ›
/// Speech engine › GPU after a second one.
#[cfg(any(target_os = "windows", test))]
const MAX_GPU_START_ATTEMPTS: u32 = 2;

/// What the `gpu-start.pending` marker says this launch should do about the
/// GPU.
#[cfg(any(target_os = "windows", test))]
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
enum GpuStart {
    /// Start the GPU; `crashed` GPU starts already crashed under this build.
    Attempt { crashed: u32 },
    /// This build already crashed starting the GPU as often as it may: keep
    /// the CPU.
    CrashedTooOften,
}

/// A `gpu-start.pending` marker: the build it belongs to, and how many GPU
/// starts crashed under that build.
#[cfg(any(target_os = "windows", test))]
struct GpuStartMarker {
    version: String,
    crashed: u32,
}

#[cfg(any(target_os = "windows", test))]
impl GpuStartMarker {
    /// Reads `<version> <crashed>`. A bare `<version>` is the first format,
    /// written before attempts were counted, and counts as one crashed start
    /// so the launch after it still gets a retry. Text without a readable
    /// count counts as one attempt too, never as a reason to give up.
    fn parse(text: &str) -> Self {
        let text = text.trim();
        let (version, crashed) = match text.split_once(char::is_whitespace) {
            Some((version, crashed)) => (version, crashed.trim().parse().unwrap_or(1)),
            None => (text, 1),
        };
        Self {
            version: version.to_owned(),
            crashed,
        }
    }
}

/// This launch's GPU start, from the marker at `path`. A marker from another
/// build is deleted, so an update tries the GPU again.
#[cfg(any(target_os = "windows", test))]
fn gpu_start_at(path: &Path) -> GpuStart {
    let Ok(text) = std::fs::read_to_string(path) else {
        return GpuStart::Attempt { crashed: 0 };
    };
    let marker = GpuStartMarker::parse(&text);
    if marker.version != crate::VERSION {
        let _ = std::fs::remove_file(path);
        return GpuStart::Attempt { crashed: 0 };
    }
    if marker.crashed >= MAX_GPU_START_ATTEMPTS {
        GpuStart::CrashedTooOften
    } else {
        GpuStart::Attempt {
            crashed: marker.crashed,
        }
    }
}

/// Runs `work` with `<version> <crashed + 1>` in `path`, so a crash inside it
/// is recorded before it can happen; a normal return removes the marker.
/// Every scope in one launch passes the same `crashed`, so an earlier scope
/// that succeeded does not restart this launch's count.
#[cfg(any(target_os = "windows", test))]
fn guarded_at<T>(path: &Path, crashed: u32, work: impl FnOnce() -> T) -> T {
    if let Some(dir) = path.parent() {
        let _ = std::fs::create_dir_all(dir);
    }
    if let Err(error) = std::fs::write(
        path,
        format!("{} {}", crate::VERSION, crashed.saturating_add(1)),
    ) {
        tracing::warn!(%error, path = %path.display(), "could not write the GPU start marker");
    }
    let out = work();
    let _ = std::fs::remove_file(path);
    out
}

/// The marker a Windows launch keeps while ggml starts a GPU (`init_backends`,
/// a model's load and prewarm). Left behind, that launch crashed in a GPU
/// driver; it holds the build's version and the crashed starts so far, so
/// this build retries once and then stays on the CPU until an update or
/// Settings › GPU asks for the GPU again.
#[cfg(target_os = "windows")]
mod gpu_guard {
    use std::path::PathBuf;
    use std::sync::atomic::{AtomicU32, Ordering};

    /// The crashed starts this launch began with, read once, so every guarded
    /// scope records this launch's attempt rather than a fresh first one.
    static CRASHED: AtomicU32 = AtomicU32::new(0);

    pub(super) fn marker() -> Option<PathBuf> {
        crate::app_paths::support_dir()
            .ok()
            .map(|dir| dir.join("gpu-start.pending"))
    }

    pub(super) fn crashed_before() -> bool {
        let Some(path) = marker() else {
            return false;
        };
        match super::gpu_start_at(&path) {
            super::GpuStart::Attempt { crashed } => {
                CRASHED.store(crashed, Ordering::Relaxed);
                false
            }
            super::GpuStart::CrashedTooOften => true,
        }
    }

    pub(super) fn guarded<T>(work: impl FnOnce() -> T) -> T {
        match marker() {
            Some(path) => super::guarded_at(&path, CRASHED.load(Ordering::Relaxed), work),
            None => work(),
        }
    }

    /// A person chose GPU in Settings: forget the crashes, so the next GPU
    /// start is attempted again.
    pub(super) fn clear() {
        if let Some(path) = marker() {
            let _ = std::fs::remove_file(path);
        }
    }
}

/// Re-picking Auto or GPU in Settings after this launch registered the CPU
/// alone asks for the GPU again: the next launch gets a fresh attempt (#662),
/// and Settings says the GPU turns on at restart. The crash marker is cleared
/// too, so a launch that chose CPU after the crashes cannot leave it for the
/// next one. A launch already on the GPU changes nothing, and keeps a
/// write-ahead marker a load in progress depends on: no guarded GPU scope
/// runs when only the CPU registered.
#[cfg(target_os = "windows")]
pub(crate) fn retry_gpu_start() {
    if !(gpu_health::crash_fallback() || CPU_CHOSEN.load(Ordering::Relaxed)) {
        return;
    }
    CPU_CHOSEN.store(true, Ordering::Relaxed);
    gpu_guard::clear();
}

pub fn devices() -> Result<Vec<String>> {
    init_backends()?;
    Ok(transcribe_cpp::devices()
        .into_iter()
        .map(|device| {
            format!(
                "{}\t{}\t{} MB\t{}",
                device
                    .index
                    .map_or_else(|| "-".into(), |index| index.to_string()),
                device.kind,
                device.memory_total / (1024 * 1024),
                if device.description.is_empty() {
                    device.name
                } else {
                    device.description
                }
            )
        })
        .collect())
}

/// Initializes transcribe.cpp's backends, which creates its Vulkan instance,
/// on the calling thread. The Linux process calls this before its listener
/// or window can start: two Vulkan instances created at once in one process
/// (ggml's here, wgpu's for the window) crash inside the Vulkan loader.
/// Later model loads reuse the instance.
#[cfg(target_os = "linux")]
pub fn initialize_backends() {
    if let Err(error) = init_backends() {
        tracing::warn!(%error, "could not initialize transcription backends");
    }
}

pub fn transcribe_wav_with_selection(
    path: &Path,
    selection: &TranscriptionSelection,
) -> Result<String> {
    let samples = read_wav_for_parakeet(path)?;
    LocalTranscriber::load(selection)?.transcribe(&samples)
}

pub fn read_wav_for_parakeet(path: &Path) -> Result<Vec<f32>> {
    let file =
        std::fs::File::open(path).wrap_err_with(|| format!("could not open {}", path.display()))?;
    read_wav(std::io::BufReader::new(file))
}

fn read_wav(reader: impl std::io::Read + std::io::Seek) -> Result<Vec<f32>> {
    let mut reader = hound::WavReader::new(reader)?;
    let spec = reader.spec();
    let channels = usize::from(spec.channels);
    if channels == 0 {
        return Err(eyre!("the WAV file has no channels"));
    }
    let samples = match spec.sample_format {
        hound::SampleFormat::Float => reader
            .samples::<f32>()
            .collect::<std::result::Result<Vec<_>, _>>()?,
        // hound yields integer PCM at its own depth (8-bit in ±128, 24-bit
        // in ±2^23), so full scale is 2^(bits - 1), as `pieces` reads it.
        hound::SampleFormat::Int => {
            let bits = spec.bits_per_sample;
            if !(1..=32).contains(&bits) {
                return Err(eyre!("unsupported WAV bit depth: {bits}"));
            }
            let scale = 2_f64.powi(i32::from(bits) - 1);
            reader
                .samples::<i32>()
                .map(|sample| sample.map(|sample| (f64::from(sample) / scale) as f32))
                .collect::<std::result::Result<Vec<_>, _>>()?
        }
    };
    let mono = samples
        .chunks(channels)
        .map(|frame| frame.iter().sum::<f32>() / channels as f32)
        .collect::<Vec<_>>();
    let mut samples = crate::dictation::resample_for_parakeet(&mono, spec.sample_rate);
    crate::dictation::pad_for_parakeet(&mut samples);
    Ok(samples)
}

impl LocalTranscriber {
    /// Loads and prewarms `selection` where Settings › Speech engine says:
    /// on Auto a GPU unless it failed before under its current driver
    /// ([`gpu_health`], #856), on GPU the best GPU, on CPU the CPU. A GPU load
    /// or prewarm that fails retries on the CPU, and when the CPU works the
    /// GPU is remembered as failed.
    pub fn load(selection: &TranscriptionSelection) -> Result<Self> {
        Self::load_cancellable(selection, &AtomicBool::new(false))
    }

    pub(crate) fn load_cancellable(
        selection: &TranscriptionSelection,
        canceled: &AtomicBool,
    ) -> Result<Self> {
        check_canceled(canceled)?;
        let definition = validate(selection)?;
        if let ModelRuntime::TinyAsr(_) = &definition.runtime {
            if !crate::transcription::models::is_installed(&definition, &selection.language) {
                return Err(eyre!(
                    "{} is not installed; run `cargo run -- model install`",
                    definition.name
                ));
            }
            check_canceled(canceled)?;
            let engine = crate::transcription::tiny_asr::TinyAsrEngine::load(selection)?;
            return Ok(Self {
                selection: selection.clone(),
                engine: Engine::TinyAsr(Box::new(engine)),
                device_label: "CPU (TinyASR)".into(),
                backend: crate::transcription::SpeechBackend {
                    kind: "cpu".into(),
                    device: "TinyASR".into(),
                    crash_fallback: false,
                },
                preference: device(),
            });
        }
        let loaded = Self::load_where(selection, canceled)?;
        gpu_health::set_auto_on_cpu(
            loaded.preference == TranscriptionDevice::Auto
                && loaded.gguf().is_some_and(|g| g.gpu.is_none()),
        );
        Ok(loaded)
    }

    fn load_where(selection: &TranscriptionSelection, canceled: &AtomicBool) -> Result<Self> {
        check_canceled(canceled)?;
        let backend = init_backends()?;
        let preference = device();
        if backend == Backend::Cpu || preference == TranscriptionDevice::Cpu {
            return Self::load_on(selection, Backend::Cpu, None, preference, canceled);
        }
        let gpus = gpu_health::gpus();
        let (backend, target) = if preference == TranscriptionDevice::Gpu
            || !gpus.iter().any(gpu_health::failed)
        {
            (Backend::Auto, None)
        } else {
            let healthy = gpus
                .iter()
                .find(|gpu| !gpu_health::failed(gpu) && gpu_health::backend(gpu).is_some());
            match healthy.and_then(|gpu| Some((gpu_health::backend(gpu)?, gpu.clone()))) {
                Some((backend, gpu)) => (backend, Some(gpu)),
                None => {
                    tracing::info!(
                        "this GPU failed or ran slower than the CPU before, under its current driver; transcribing on the CPU (Settings › Speech engine › GPU tries it again)"
                    );
                    return Self::load_on(selection, Backend::Cpu, None, preference, canceled);
                }
            }
        };
        // The GPU this load runs on: the one chosen, else the one Auto picks.
        let expected = target.clone().or_else(|| gpus.into_iter().next());
        let on_gpu = || Self::load_on(selection, backend, target, preference, canceled);
        #[cfg(target_os = "windows")]
        let on_gpu = || gpu_guard::guarded(on_gpu);
        match on_gpu() {
            Ok(loaded) => {
                if preference == TranscriptionDevice::Gpu
                    && let Some(gpu) = loaded.gguf().and_then(|gguf| gguf.gpu.as_ref())
                {
                    gpu_health::forget(gpu);
                }
                if preference == TranscriptionDevice::Auto && loaded.slow_igpu() {
                    check_canceled(canceled)?;
                    return Ok(loaded.or_faster_cpu(canceled));
                }
                Ok(loaded)
            }
            Err(error) => {
                check_canceled(canceled)?;
                tracing::warn!(
                    error = format!("{error:#}"),
                    "could not load the transcription model on the GPU; loading it on the CPU"
                );
                let mut loaded =
                    Self::load_on(selection, Backend::Cpu, None, preference, canceled)?;
                // The CPU loads the same model, so the GPU failed, unless it
                // only ran out of memory (another copy can fill it, #1165).
                if let Some(gpu) = &expected {
                    if gpu_health::out_of_memory(&error) {
                        tracing::info!(
                            "the GPU ran out of memory; not remembering it as failed, Auto tries it again next load"
                        );
                        if let Some(gguf) = loaded.gguf_mut() {
                            gguf.gpu_full = true;
                        }
                    } else {
                        gpu_health::record(gpu, &format!("{error:#}"));
                    }
                }
                Ok(loaded)
            }
        }
    }

    fn load_on(
        selection: &TranscriptionSelection,
        backend: Backend,
        target: Option<transcribe_cpp::Device>,
        preference: TranscriptionDevice,
        canceled: &AtomicBool,
    ) -> Result<Self> {
        check_canceled(canceled)?;
        let definition = validate(selection)?;
        if !crate::transcription::models::is_installed(&definition, &selection.language) {
            return Err(eyre!(
                "{} is not installed; run `cargo run -- model install`",
                definition.name
            ));
        }
        let path = model_path(&definition)?;
        check_canceled(canceled)?;
        let model = Model::load_with(
            &path,
            &ModelOptions {
                backend,
                device: target,
                ..Default::default()
            },
        )
        .wrap_err_with(|| format!("could not load transcription model from {}", path.display()))?;
        check_canceled(canceled)?;
        let device = model.device()?;
        let variant = model.variant();
        let architecture = model.arch();
        let capabilities = model.capabilities()?;
        let language = crate::transcription::gguf_session::validate_gguf_artifact(
            &path,
            &definition,
            &architecture,
            &variant,
            selection,
            capabilities.supports_language_detect,
        )?;
        let options = RunOptions {
            timestamps: if capabilities.max_timestamp_kind == TimestampKind::None {
                TimestampKind::None
            } else {
                TimestampKind::Segment
            },
            language,
            ..Default::default()
        };
        let device_label = format!("{} ({})", device.description, device.kind);
        let backend = crate::transcription::SpeechBackend {
            kind: device.kind.clone(),
            device: device.description.clone(),
            crash_fallback: gpu_health::crash_fallback(),
        };
        tracing::info!(
            backend = device.kind,
            device = device.description,
            key = gpu_health::device_key(&device),
            driver = gpu_health::driver(),
            variant,
            "loaded local transcription model"
        );
        let mut session = OfflineGgufSession::new(model)?;
        session.limit_auto_languages(&definition, &selection.language);
        let mut transcriber = Self {
            selection: selection.clone(),
            engine: Engine::Gguf(Box::new(GgufEngine {
                session,
                options,
                max_audio_samples: crate::transcription::models::max_audio_chunk_samples(
                    &architecture,
                    capabilities.max_audio_ms,
                ),
                finest_timestamps: match capabilities.max_timestamp_kind {
                    TimestampKind::Word | TimestampKind::Token => TimestampKind::Word,
                    kind => kind,
                },
                gpu: matches!(
                    device.device_type,
                    transcribe_cpp::DeviceType::Gpu | transcribe_cpp::DeviceType::Igpu
                )
                .then(|| device.clone()),
                warm_ms: 0,
                gpu_full: false,
                out_of_memory: None,
            })),
            device_label,
            backend,
            preference,
        };
        check_canceled(canceled)?;
        let started = Instant::now();
        transcriber.warm_on_silence()?;
        tracing::info!(
            prewarm_ms = started.elapsed().as_millis(),
            "prewarmed local transcription model"
        );
        check_canceled(canceled)?;
        if let Some(gguf) = transcriber.gguf_mut() {
            gguf.session.probe_stream(&gguf.options, &path);
        }
        check_canceled(canceled)?;
        // Only a GPU's time is read (to spot a slow integrated GPU); a CPU
        // load skips the second run, which delayed the first dictation after
        // an idle unload (#4238). Auto times its CPU candidate itself.
        if transcriber.gguf().is_none_or(|gguf| gguf.gpu.is_none()) {
            return Ok(transcriber);
        }
        transcriber.time_warm()?;
        Ok(transcriber)
    }

    /// Times a second [`PREWARM_SAMPLES`] run into `warm_ms`, after the
    /// first run's shader compiles, so it times the device itself.
    fn time_warm(&mut self) -> Result<()> {
        let started = Instant::now();
        self.warm_on_silence()?;
        if let Some(gguf) = self.gguf_mut() {
            gguf.warm_ms = started.elapsed().as_millis();
        }
        Ok(())
    }

    /// The GGUF engine, when this transcriber loaded one.
    fn gguf(&self) -> Option<&GgufEngine> {
        match &self.engine {
            Engine::Gguf(gguf) => Some(gguf),
            Engine::TinyAsr(_) => None,
        }
    }

    fn gguf_mut(&mut self) -> Option<&mut GgufEngine> {
        match &mut self.engine {
            Engine::Gguf(gguf) => Some(gguf),
            Engine::TinyAsr(_) => None,
        }
    }

    /// Runs [`PREWARM_SAMPLES`] of silence through the model, without the
    /// vocabulary prompt: with it, a decoder such as Qwen3-ASR reads a long
    /// term list back to its output cap on every warm-up (#1568). A decode
    /// that still runs to that cap ran the whole graph on the device, so
    /// that is a warm model, not a failed device.
    fn warm_on_silence(&mut self) -> Result<()> {
        self.warm_on_silence_for(PREWARM_SAMPLES)
    }

    /// [`Self::warm_on_silence`] with `samples` of silence.
    fn warm_on_silence_for(&mut self, samples: usize) -> Result<()> {
        let result = {
            let Some(gguf) = self.gguf_mut() else {
                return Ok(());
            };
            gguf.session
                .warm(&vec![0.0; samples], &gguf.options)
                .map(drop)
                .wrap_err("transcription failed")
        };
        let result = match result {
            // A GPU that fails mid-run reloads on the CPU, as a transcript
            // does; the CPU model is warmed by its own load.
            Err(error) if self.gpu_failed(&error) => self.recover_on_cpu(&error),
            result => result,
        };
        match result {
            Err(error) if output_truncated(&error) => {
                tracing::info!(
                    error = format!("{error:#}"),
                    "the warm-up run on silence hit the output limit; the model is warm"
                );
                Ok(())
            }
            result => result,
        }
    }

    /// How to open a live stream, when this model can stream.
    pub(crate) fn stream_setup(&self) -> Option<StreamSetup> {
        match &self.engine {
            Engine::Gguf(gguf) => gguf
                .session
                .stream_options()
                .cloned()
                .map(StreamSetup::Gguf),
            Engine::TinyAsr(_) => Some(StreamSetup::TinyAsr),
        }
    }

    /// Whether the model brings its own pause handling, so the engine must not
    /// cap pauses before feeding it. TinyASR runs Silero VAD over the audio.
    pub(crate) fn owns_pauses(&self) -> bool {
        matches!(self.engine, Engine::TinyAsr(_))
    }

    /// Whether this model's family can stream on some device.
    pub(crate) fn supports_streaming(&self) -> bool {
        match &self.engine {
            Engine::Gguf(gguf) => gguf.session.supports_streaming(),
            Engine::TinyAsr(_) => true,
        }
    }

    /// Re-probes the live stream when Labs › Faster live text or an env
    /// override changed, so the next capture streams with it.
    pub(crate) fn refresh_stream(&mut self) {
        if let Some(gguf) = self.gguf_mut() {
            gguf.session.refresh_stream(&gguf.options);
        }
    }

    /// Silence a live stream of this model hears before it finalizes, the
    /// same trailing silence its whole-clip runs get.
    pub(crate) fn stream_trailing_silence(&self) -> usize {
        match self.engine {
            Engine::TinyAsr(_) => 0,
            Engine::Gguf(_) => trailing_silence_samples(Some(self.model_id())),
        }
    }

    /// Whether a live stream of this model must end its text with closing
    /// sentence punctuation before it is trusted, as Unified English's does
    /// (issue 1933).
    pub(crate) fn stream_requires_closing_mark(&self) -> bool {
        match self.engine {
            Engine::TinyAsr(_) => false,
            Engine::Gguf(_) => requires_closing_mark(Some(self.model_id())),
        }
    }

    /// Whether this model streams with Parakeet's buffered chunk menus, whose
    /// first-word timestamp lags its audio.
    pub(crate) fn streams_buffered_parakeet(&mut self) -> bool {
        self.gguf_mut()
            .is_some_and(|gguf| gguf.session.streams_buffered_parakeet())
    }

    /// The model this transcriber was loaded for.
    pub(crate) fn model_id(&self) -> TranscriptionModelId {
        self.selection.model
    }

    pub(crate) fn with_stream<R>(
        &mut self,
        setup: &StreamSetup,
        cancel: &transcribe_cpp::CancelToken,
        drive: impl FnOnce(&mut LiveStream<'_, '_>) -> R,
    ) -> std::result::Result<R, String> {
        match setup {
            StreamSetup::Gguf(stream_options) => {
                let Some(gguf) = self.gguf_mut() else {
                    return Err("the loaded model cannot stream".into());
                };
                gguf.session
                    .with_stream(&gguf.options, stream_options, cancel, |stream| {
                        drive(&mut LiveStream::Gguf(stream))
                    })
                    .map_err(|error| error.to_string())
            }
            StreamSetup::TinyAsr => {
                let Engine::TinyAsr(tiny) = &mut self.engine else {
                    return Err("the loaded model cannot stream".into());
                };
                Ok(drive(&mut LiveStream::TinyAsr(Box::new(
                    tiny.stream(cancel),
                ))))
            }
        }
    }

    /// The selection this model was loaded for, so the transcription engine
    /// can say which model it holds.
    pub(crate) fn gguf_selection(&self) -> Option<&TranscriptionSelection> {
        Some(&self.selection)
    }

    pub(crate) fn matches_selection(&self, selection: &TranscriptionSelection) -> bool {
        &self.selection == selection
    }

    /// The out-of-memory fallback this model took, for the dictation engine
    /// to publish in Settings (#1984). `None` on a GPU.
    pub(crate) fn out_of_memory(&self) -> Option<&gpu_health::Failure> {
        self.gguf().and_then(|gguf| gguf.out_of_memory.as_ref())
    }

    /// Brings an idle model's weights back before audio arrives, as loading
    /// does; a model that ran recently is already warm. On a discrete GPU
    /// "recently" is a few seconds, since the GPU itself may have suspended;
    /// a recording re-sends its prewarm every few seconds, so a long one
    /// keeps that GPU awake until release (#4045).
    pub(crate) fn prewarm(&mut self) -> Result<()> {
        let Some(gguf) = self.gguf() else {
            return Ok(());
        };
        let discrete_gpu = gguf
            .gpu
            .as_ref()
            .is_some_and(|gpu| matches!(gpu.device_type, transcribe_cpp::DeviceType::Gpu));
        if gguf.session.ran_recently(discrete_gpu) {
            return Ok(());
        }
        let started = Instant::now();
        self.warm_on_silence()
            .wrap_err("could not prewarm transcription model")?;
        tracing::info!(
            prewarm_ms = started.elapsed().as_millis(),
            "prewarmed idle local transcription model"
        );
        Ok(())
    }

    /// Transcribes a complete 16 kHz clip, padded as a dictation's clip is:
    /// the minimum duration, then Unified English's trailing silence.
    pub(crate) fn transcribe_clip(&mut self, mut samples: Vec<f32>) -> Result<String> {
        if self.gguf().is_some() {
            pad_gguf_samples(&mut samples, Some(self.model_id()));
        }
        self.transcribe(&samples)
    }

    /// [`Self::transcribe_clip`] with the model's own segment and word times,
    /// chunked and padded exactly as the untimed run chunks and pads it, so
    /// the text matches and each chunk's times sit on the clip's timeline.
    pub(crate) fn transcribe_timed(
        &mut self,
        mut samples: Vec<f32>,
    ) -> Result<crate::transcription::transcript::Transcript> {
        if let Engine::TinyAsr(tiny) = &self.engine {
            return tiny.transcript(&samples);
        }
        pad_gguf_samples(&mut samples, Some(self.model_id()));
        let options = RunOptions {
            timestamps: self
                .gguf()
                .map_or(TimestampKind::Segment, |gguf| gguf.finest_timestamps),
            ..self
                .gguf()
                .map_or_else(RunOptions::default, |gguf| gguf.options.clone())
        };
        let max_audio_samples = self.gguf().and_then(|gguf| gguf.max_audio_samples);
        let Some(gguf) = self.gguf_mut() else {
            unreachable!("a non-TinyASR transcriber has a GGUF engine");
        };
        match gguf
            .session
            .transcribe_chunked_timed(&samples, &options, max_audio_samples)
        {
            Err(error) if self.gpu_failed(&error) => {
                self.recover_on_cpu(&error)?;
                let Some(gguf) = self.gguf_mut() else {
                    unreachable!("recover_on_cpu keeps a GGUF engine");
                };
                gguf.session
                    .transcribe_chunked_timed(&samples, &options, max_audio_samples)
            }
            result => result,
        }
    }

    /// The finest native timings this model gives, as a timed request needs
    /// them. Never the level a caller asked for.
    pub(crate) fn timestamps(&self) -> crate::transcription::transcript::TimestampLevel {
        match self.gguf() {
            Some(gguf) => {
                crate::transcription::gguf_session::timestamp_level(gguf.finest_timestamps)
            }
            None => crate::transcription::transcript::TimestampLevel::Word,
        }
    }

    pub fn device_label(&self) -> &str {
        &self.device_label
    }

    /// Where this model runs, for `hex status` and Settings.
    pub(crate) fn backend(&self) -> &crate::transcription::SpeechBackend {
        &self.backend
    }

    /// The Settings › Speech engine choice this model loaded for.
    pub(crate) fn preference(&self) -> TranscriptionDevice {
        self.preference
    }

    /// Whether this GGUF model loaded on the CPU only because the GPU had no
    /// room for it beside the running model (#1170).
    pub(crate) fn gpu_full(&self) -> bool {
        self.gguf().is_some_and(|gguf| gguf.gpu_full)
    }

    /// Text and word times (ms from the clip's start) for a capture, in
    /// chunks the model takes whole. A model without word times gives its
    /// segments instead.
    pub fn transcribe_words(&mut self, samples: &[f32]) -> Result<(String, Vec<TimedSpan>)> {
        let transcript = self.timed(samples)?;
        let spans = if transcript.words.is_empty() {
            transcript.segments
        } else {
            transcript.words
        };
        let words = spans
            .into_iter()
            .map(|word| (word.start_ms, word.end_ms, word.text))
            .collect();
        Ok((transcript.text, words))
    }

    /// One meeting chunk with segment and word timings, padded as dictation
    /// pads a clip.
    pub(crate) fn transcribe_segments(
        &mut self,
        mut samples: Vec<f32>,
    ) -> Result<crate::transcription::transcript::Transcript> {
        if self.gguf().is_some() {
            crate::dictation::pad_for_parakeet(&mut samples);
        }
        self.timed(&samples)
    }

    /// [`Self::transcribe_segments`] in `language` for this run only, on the
    /// weights already loaded (Labs › Transcribe meetings again).
    pub(crate) fn transcribe_segments_in(
        &mut self,
        samples: Vec<f32>,
        language: &str,
    ) -> Result<crate::transcription::transcript::Transcript> {
        let hint = crate::transcription::models::language_hint(self.selection.model, language);
        let saved = match &mut self.engine {
            Engine::TinyAsr(tiny) => return tiny.transcript_in(&samples, language),
            Engine::Gguf(gguf) => std::mem::replace(&mut gguf.options.language, hint),
        };
        let result = self.transcribe_segments(samples);
        if let Some(gguf) = self.gguf_mut() {
            gguf.options.language = saved;
        }
        result
    }

    /// Text, segments, and words, in chunks the model takes whole.
    fn timed(&mut self, samples: &[f32]) -> Result<crate::transcription::transcript::Transcript> {
        if let Engine::TinyAsr(tiny) = &self.engine {
            return tiny.transcript(samples);
        }
        match self.timed_here(samples) {
            Err(error) if self.gpu_failed(&error) => {
                self.recover_on_cpu(&error)?;
                self.timed_here(samples)
            }
            result => result,
        }
    }

    /// Whether this model runs on an integrated GPU slow enough that the
    /// CPU may be faster.
    fn slow_igpu(&self) -> bool {
        self.gguf().is_some_and(|gguf| {
            gguf.warm_ms > SLOW_WARM_MS
                && gguf
                    .gpu
                    .as_ref()
                    .is_some_and(|gpu| gpu.device_type == transcribe_cpp::DeviceType::Igpu)
        })
    }

    /// This model, or the same one on the CPU when the CPU runs it faster;
    /// then the GPU is remembered as slow, so later loads go straight to the
    /// CPU (#484).
    fn or_faster_cpu(self, canceled: &AtomicBool) -> Self {
        let Some(gguf) = self.gguf() else {
            return self;
        };
        let gpu_ms = gguf.warm_ms;
        let mut cpu = match Self::load_on(
            &self.selection,
            Backend::Cpu,
            None,
            self.preference,
            canceled,
        )
        .and_then(|mut cpu| cpu.time_warm().map(|()| cpu))
        {
            Ok(cpu) => cpu,
            Err(error) => {
                tracing::warn!(
                    error = format!("{error:#}"),
                    "could not time the model on the CPU; keeping the GPU"
                );
                return self;
            }
        };
        let cpu_ms = cpu.gguf().map_or(0, |gguf| gguf.warm_ms);
        tracing::info!(
            gpu_ms,
            cpu_ms,
            "timed a warm 1.5 s run on the integrated GPU and the CPU"
        );
        let mut gpu = self;
        if check_canceled(canceled).is_err() {
            return gpu;
        }
        let gpu_ms = match gpu.time_silence(COMPARE_SAMPLES) {
            Ok(ms) => ms,
            Err(error) => {
                tracing::warn!(
                    error = format!("{error:#}"),
                    "could not time a longer run on the GPU; keeping it"
                );
                return gpu;
            }
        };
        // The GPU failed during that run and this model reloaded on the CPU.
        if gpu.gguf().is_none_or(|gguf| gguf.gpu.is_none()) {
            return gpu;
        }
        if check_canceled(canceled).is_err() {
            return gpu;
        }
        let cpu_ms = match cpu.time_silence(COMPARE_SAMPLES) {
            Ok(ms) => ms,
            Err(error) => {
                tracing::warn!(
                    error = format!("{error:#}"),
                    "could not time a longer run on the CPU; keeping the GPU"
                );
                return gpu;
            }
        };
        tracing::info!(
            gpu_ms,
            cpu_ms,
            "timed a warm 8 s run on the integrated GPU and the CPU"
        );
        if cpu_ms >= gpu_ms {
            return gpu;
        }
        if let Some(device) = gpu.gguf().and_then(|gguf| gguf.gpu.as_ref()) {
            gpu_health::record_slow(
                device,
                &format!("a warm 8 s run took {gpu_ms} ms on the GPU and {cpu_ms} ms on the CPU"),
            );
        }
        cpu
    }

    /// Times `samples` of silence through the warm model, in milliseconds,
    /// capped at the longest clip the model takes in one run.
    fn time_silence(&mut self, samples: usize) -> Result<u128> {
        let samples = self
            .gguf()
            .and_then(|gguf| gguf.max_audio_samples)
            .map_or(samples, |max| samples.min(max));
        let started = Instant::now();
        self.warm_on_silence_for(samples)?;
        Ok(started.elapsed().as_millis())
    }

    /// Whether `error` came from the GPU this model runs on failing.
    fn gpu_failed(&self, error: &color_eyre::eyre::Report) -> bool {
        self.gguf()
            .is_some_and(|gguf| gguf.gpu.is_some() && gpu_health::device_error(error))
    }

    /// Reloads this model on the CPU after its GPU failed mid-run (a hang
    /// or reset comes back as an error, #856), remembering the GPU once the
    /// CPU works. An out-of-memory failure is carried by the CPU model for
    /// the dictation engine to show in Settings (#1984).
    fn recover_on_cpu(&mut self, error: &color_eyre::eyre::Report) -> Result<()> {
        tracing::warn!(
            error = format!("{error:#}"),
            "the GPU failed while transcribing; reloading the model on the CPU"
        );
        let Some(gguf) = self.gguf_mut() else {
            return Ok(());
        };
        let gpu = gguf.gpu.take();
        let mut cpu = Self::load_on(
            &self.selection,
            Backend::Cpu,
            None,
            self.preference,
            &AtomicBool::new(false),
        )?;
        if let Some(gpu) = &gpu
            && let Some(gguf) = cpu.gguf_mut()
        {
            if gpu_health::out_of_memory(error) {
                gguf.out_of_memory = Some(gpu_health::out_of_memory_failure(
                    gpu,
                    &format!("{error:#}"),
                ));
            } else {
                gpu_health::record(gpu, &format!("{error:#}"));
            }
        }
        gpu_health::set_auto_on_cpu(self.preference == TranscriptionDevice::Auto);
        *self = cpu;
        Ok(())
    }

    fn timed_here(
        &mut self,
        samples: &[f32],
    ) -> Result<crate::transcription::transcript::Transcript> {
        use crate::transcription::gguf_session::{chunk_ranges, sample_offset_ms};
        use crate::transcription::transcript::TranscriptSegment;
        const CHUNK: usize = 30 * 16_000;
        let Some(gguf) = self.gguf() else {
            return Err(eyre!("the loaded model has no GGUF session"));
        };
        let chunk = gguf.max_audio_samples.map_or(CHUNK, |max| max.min(CHUNK));
        let options = RunOptions {
            timestamps: gguf.finest_timestamps,
            ..gguf.options.clone()
        };
        let span = |offset: i64, t0: i64, t1: i64, text: String| {
            let text = text.trim().to_owned();
            (!text.is_empty()).then(|| TranscriptSegment {
                start_ms: t0.max(0) + offset,
                end_ms: t1.max(t0) + offset,
                text,
            })
        };
        let mut timed = crate::transcription::transcript::Transcript::default();
        let mut texts = Vec::new();
        for range in chunk_ranges(samples, chunk) {
            let offset = sample_offset_ms(range.start);
            // A silent chunk never runs: models such as Cohere invent long,
            // repeating text for it (#3160), and digital silence is ruled out
            // even without the speech detector.
            let piece = &samples[range];
            if crate::transcription::speech_detector::holds_no_speech(piece) {
                continue;
            }
            let transcript = {
                let Some(gguf) = self.gguf_mut() else {
                    return Err(eyre!("the loaded model has no GGUF session"));
                };
                gguf.session
                    .run(piece, &options)
                    .wrap_err("transcription failed")?
            };
            let text = transcript.text.trim();
            if !text.is_empty() {
                texts.push(text.to_owned());
            }
            timed.segments.extend(
                transcript
                    .segments
                    .into_iter()
                    .filter_map(|s| span(offset, s.t0_ms, s.t1_ms, s.text)),
            );
            timed.words.extend(
                transcript
                    .words
                    .into_iter()
                    .filter_map(|w| span(offset, w.t0_ms, w.t1_ms, w.text)),
            );
        }
        timed.text = texts.join(" ");
        Ok(timed)
    }

    pub fn transcribe(&mut self, samples: &[f32]) -> Result<String> {
        self.transcribe_with_language(samples)
            .map(|heard| heard.text)
    }

    /// [`Self::transcribe`] with the language the model reported hearing.
    pub fn transcribe_with_language(
        &mut self,
        samples: &[f32],
    ) -> Result<crate::transcription::Heard> {
        if let Engine::TinyAsr(tiny) = &self.engine {
            return Ok(crate::transcription::Heard::new(
                tiny.transcribe(samples)?,
                None,
            ));
        }
        let run = |this: &mut Self| {
            let Some(gguf) = this.gguf_mut() else {
                return Err(eyre!("the loaded model has no GGUF session"));
            };
            gguf.session
                .transcribe_chunked(samples, &gguf.options, gguf.max_audio_samples)
        };
        match run(self) {
            Err(error) if self.gpu_failed(&error) => {
                self.recover_on_cpu(&error)?;
                run(self)
            }
            result => result,
        }
    }
}

/// The local API's own model, loaded for the selection a host asks for
/// when the dictation engine holds another one.
#[derive(Default)]
pub(crate) struct WarmLocal {
    active: Option<LocalTranscriber>,
}

impl WarmLocal {
    /// The loaded model, without switching or loading one.
    pub(crate) fn active(&mut self) -> Option<&mut LocalTranscriber> {
        self.active.as_mut()
    }

    pub(crate) fn activate(
        &mut self,
        selection: &TranscriptionSelection,
    ) -> Result<&mut LocalTranscriber> {
        if !self
            .active
            .as_ref()
            .is_some_and(|model| model.matches_selection(selection))
        {
            self.active = None;
            self.active = Some(LocalTranscriber::load(selection)?);
        }
        Ok(self
            .active
            .as_mut()
            .expect("activated transcriber must be available"))
    }
}

fn check_canceled(canceled: &AtomicBool) -> Result<()> {
    if canceled.load(Ordering::Acquire) {
        return Err(eyre!("model load was canceled"));
    }
    Ok(())
}

/// The Windows GPU-start marker's rules, which are platform-neutral so every
/// Linux test build checks them too (#662).
#[cfg(test)]
mod gpu_start_tests {
    use std::path::{Path, PathBuf};

    use super::*;

    fn marker_path(name: &str) -> PathBuf {
        let unique = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        std::env::temp_dir().join(format!("hex-gpu-start-{name}-{unique}.pending"))
    }

    fn marker(text: &str) -> String {
        format!("{} {text}", crate::VERSION)
    }

    fn read(path: &Path) -> String {
        std::fs::read_to_string(path).unwrap()
    }

    #[test]
    fn a_marker_reads_its_version_and_crashed_starts() {
        let bare = GpuStartMarker::parse("1.2.3");
        assert_eq!((bare.version.as_str(), bare.crashed), ("1.2.3", 1));
        let counted = GpuStartMarker::parse(" 1.2.3 2\n");
        assert_eq!((counted.version.as_str(), counted.crashed), ("1.2.3", 2));
        let unreadable = GpuStartMarker::parse("1.2.3 two");
        assert_eq!(
            (unreadable.version.as_str(), unreadable.crashed),
            ("1.2.3", 1)
        );
        let empty = GpuStartMarker::parse(" ");
        assert_eq!((empty.version.as_str(), empty.crashed), ("", 1));
    }

    #[test]
    fn no_marker_starts_the_gpu() {
        let path = marker_path("absent");
        assert_eq!(gpu_start_at(&path), GpuStart::Attempt { crashed: 0 });
    }

    #[test]
    fn a_marker_from_another_build_is_forgotten_and_the_gpu_tried() {
        let path = marker_path("other-build");
        std::fs::write(&path, "0.0.1 5").unwrap();
        assert_eq!(gpu_start_at(&path), GpuStart::Attempt { crashed: 0 });
        assert!(!path.exists(), "the old build's marker is deleted");
    }

    #[test]
    fn the_first_formats_bare_version_gets_one_retry() {
        // Written before attempts were counted: one crashed start, so this
        // launch tries the GPU and records attempt 2.
        let path = marker_path("bare");
        std::fs::write(&path, crate::VERSION).unwrap();
        assert_eq!(gpu_start_at(&path), GpuStart::Attempt { crashed: 1 });
        guarded_at(&path, 1, || {
            assert_eq!(read(&path), marker("2"));
        });
        assert!(!path.exists(), "a normal start removes the marker");
    }

    #[test]
    fn two_crashed_starts_keep_the_cpu() {
        let path = marker_path("twice");
        std::fs::write(&path, marker("2")).unwrap();
        assert_eq!(gpu_start_at(&path), GpuStart::CrashedTooOften);
        assert!(
            path.exists(),
            "the marker stays for an update or Settings › GPU"
        );
        let _ = std::fs::remove_file(path);
    }

    #[test]
    fn an_unreadable_count_still_gets_a_retry() {
        let path = marker_path("unreadable");
        std::fs::write(&path, marker("two")).unwrap();
        assert_eq!(gpu_start_at(&path), GpuStart::Attempt { crashed: 1 });
        let _ = std::fs::remove_file(path);
    }

    #[test]
    fn every_guarded_scope_records_this_launchs_attempt() {
        // The first scope succeeded and removed the marker; the second scope
        // in the same launch still writes attempt 2, not a fresh attempt 1.
        let path = marker_path("scopes");
        guarded_at(&path, 1, || {});
        assert!(!path.exists());
        guarded_at(&path, 1, || {
            assert_eq!(read(&path), marker("2"));
        });
        assert!(!path.exists());
    }
}

#[cfg(test)]
mod read_wav_tests {
    use super::read_wav;

    fn wav(bits: u16, half_scale: i32) -> Vec<u8> {
        let spec = hound::WavSpec {
            channels: 2,
            sample_rate: 16_000,
            bits_per_sample: bits,
            sample_format: hound::SampleFormat::Int,
        };
        let mut bytes = std::io::Cursor::new(Vec::new());
        let mut writer = hound::WavWriter::new(&mut bytes, spec).unwrap();
        // Stereo frames whose channels average to half scale.
        for _ in 0..16_000 {
            writer.write_sample(half_scale + half_scale / 2).unwrap();
            writer.write_sample(half_scale / 2).unwrap();
        }
        writer.finalize().unwrap();
        bytes.into_inner()
    }

    #[test]
    fn every_integer_depth_reads_at_its_own_full_scale() {
        for bits in [8, 16, 24, 32] {
            let half_scale = 1_i32 << (bits - 2);
            let samples = read_wav(std::io::Cursor::new(wav(bits, half_scale))).unwrap();
            let peak = samples.iter().fold(0_f32, |peak, s| peak.max(s.abs()));
            assert!((peak - 0.5).abs() < 0.01, "{bits}-bit peak {peak}");
        }
    }
}
