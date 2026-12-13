//! TinyASR: the small offline streaming recognizer the Android build uses.
//!
//! Its two pinned files are not GGUF; [`super::local_transcriber`] loads them
//! into a [`tinyasr::Models`] and offers offline transcription (a whole clip,
//! piece by piece) and a live [`tinyasr::Session`], whose commits and partials
//! become Hex's stable and tentative live text.

use color_eyre::eyre::{Result, WrapErr, eyre};
use transcribe_cpp::CancelToken;

use crate::transcription::models::{ModelRuntime, TranscriptionSelection, is_installed};
use crate::transcription::transcript::{Transcript, TranscriptSegment};

/// The model's own language, when the selection names one it has. TinyASR has
/// no language detection, so an unknown or Auto code just lets it use its
/// first language; `validate` never lets that happen through Settings.
fn language(selection: &TranscriptionSelection) -> &str {
    match selection.language.as_str() {
        "en" | "es" | "it" | "pt" => selection.language.as_str(),
        _ => "en",
    }
}

/// How many threads the model's bigger steps may use. TinyASR is fastest on a
/// machine's performance cores; four is the ceiling the Android build uses,
/// and leaves the rest for audio capture and the rest of Hex.
fn threads() -> usize {
    std::thread::available_parallelism()
        .map_or(1, std::num::NonZeroUsize::get)
        .min(4)
}

pub(crate) struct TinyAsrEngine {
    models: tinyasr::Models,
    language: String,
}

impl TinyAsrEngine {
    pub(crate) fn load(selection: &TranscriptionSelection) -> Result<Self> {
        let definition = crate::transcription::models::validate(selection)?;
        let ModelRuntime::TinyAsr(artifact) = &definition.runtime else {
            return Err(eyre!("{} is not a TinyASR model", definition.name));
        };
        if !is_installed(&definition, &selection.language) {
            return Err(eyre!(
                "{} is not installed; run `cargo run -- model install`",
                definition.name
            ));
        }
        let asr = read_model_file(artifact.asr.filename.as_ref())?;
        let vad = read_model_file(artifact.vad.filename.as_ref())?;
        Self::from_bytes(&asr, &vad, language(selection))
    }

    fn from_bytes(asr: &[u8], vad: &[u8], language: &str) -> Result<Self> {
        let mut models = tinyasr::Models::load(tinyasr::Files { asr, vad })
            .map_err(|error| eyre!("could not load TinyASR: {error}"))?;
        models.set_threads(threads());
        tracing::info!(
            languages = ?models.langs(),
            chunk_ms = models.chunk_ms(),
            threads = threads(),
            "loaded TinyASR"
        );
        Ok(Self {
            models,
            language: language.to_owned(),
        })
    }

    pub(crate) fn transcribe(&self, samples: &[f32]) -> Result<String> {
        Ok(self.transcript(samples)?.text)
    }

    pub(crate) fn transcript(&self, samples: &[f32]) -> Result<Transcript> {
        self.transcript_in(samples, &self.language)
    }

    pub(crate) fn transcript_in(&self, samples: &[f32], language: &str) -> Result<Transcript> {
        let language = match language {
            "auto" | "" => &self.language,
            "en" | "es" | "it" | "pt" => language,
            _ => return Err(eyre!("TinyASR does not support {language}")),
        };
        let mut transcript = Transcript::default();
        let mut texts = Vec::new();
        let mut words = Vec::new();
        for piece in
            tinyasr::Transcription::new(&self.models, samples, &[language], tinyasr::DEFAULT_BEAM)
        {
            if piece.is_empty() {
                continue;
            }
            let mut text = String::new();
            append_words(&mut text, &piece, false);
            if !text.is_empty() {
                texts.push(text);
            }
            words.extend(piece.into_iter().map(|word| TranscriptSegment {
                start_ms: seconds_to_ms(word.start),
                end_ms: seconds_to_ms(word.end),
                text: word.text,
            }));
        }
        transcript.text = texts.join(" ");
        // TinyASR gives words, not separate segments; a caller that wants
        // segments (a meeting) gets one per piece through the words.
        transcript.words = words;
        Ok(transcript)
    }

    pub(crate) fn stream<'a>(&'a self, cancel: &'a CancelToken) -> TinyAsrStream<'a> {
        TinyAsrStream {
            session: tinyasr::Session::new(
                &self.models,
                &[self.language.as_str()],
                tinyasr::Options {
                    // The Android build streams greedily with its low-CPU
                    // schedule: previews arrive during speech, and the final
                    // commit still carries the model's punctuation.
                    beam: 1,
                    low_cpu: true,
                    ..Default::default()
                },
            ),
            committed: String::new(),
            tentative: String::new(),
            cancel,
        }
    }
}

pub(crate) struct TinyAsrStream<'a> {
    session: tinyasr::Session<'a>,
    committed: String,
    tentative: String,
    cancel: &'a CancelToken,
}

impl TinyAsrStream<'_> {
    pub(crate) fn feed(&mut self, samples: &[f32]) -> Result<(), String> {
        self.check_cancelled()?;
        let events = self.session.push(samples);
        self.apply(events);
        self.check_cancelled()
    }

    pub(crate) fn finish(&mut self) -> Result<String, String> {
        self.check_cancelled()?;
        let events = self.session.finish();
        self.apply(events);
        let text = self.committed.trim().to_owned();
        if text.is_empty() {
            return Err("TinyASR returned no text".into());
        }
        Ok(text)
    }

    pub(crate) fn partial(&self) -> (String, String) {
        (self.committed.trim().to_owned(), self.tentative.clone())
    }

    fn check_cancelled(&self) -> Result<(), String> {
        if self.cancel.is_cancelled() {
            return Err("the stream was cancelled".into());
        }
        Ok(())
    }

    fn apply(&mut self, events: Vec<tinyasr::Event>) {
        for event in events {
            match event {
                tinyasr::Event::Commit(words) => {
                    let prefix = !self.committed.is_empty();
                    append_words(&mut self.committed, &words, prefix);
                    self.tentative.clear();
                }
                tinyasr::Event::Partial { open, tail } => {
                    let prefix = !self.committed.is_empty();
                    let mut text = String::new();
                    append_words(&mut text, &open, prefix);
                    append_words(&mut text, &tail, prefix || !open.is_empty());
                    self.tentative = text;
                }
                tinyasr::Event::Language(_) | tinyasr::Event::Eou { .. } => {}
            }
        }
    }
}

fn read_model_file(name: &str) -> Result<Vec<u8>> {
    let path = crate::transcription::models::models_dir()?.join(name);
    std::fs::read(&path).wrap_err_with(|| format!("could not read {}", path.display()))
}

/// Adds `words` to `text`, with a space before each unless it joins the word
/// before it or starts the text.
fn append_words(text: &mut String, words: &[tinyasr::Word], prefix: bool) {
    for word in words {
        if (prefix || !text.is_empty()) && !word.join {
            text.push(' ');
        }
        text.push_str(&word.text);
    }
}

fn seconds_to_ms(seconds: f32) -> i64 {
    (f64::from(seconds) * 1000.0).round() as i64
}

#[cfg(test)]
mod tests {
    use super::*;

    fn word(text: &str, join: bool) -> tinyasr::Word {
        tinyasr::Word {
            text: text.into(),
            start: 0.0,
            end: 0.0,
            join,
        }
    }

    #[test]
    fn words_join_or_space_as_the_model_says() {
        let mut text = String::new();
        append_words(&mut text, &[word("Hello,", false)], false);
        append_words(&mut text, &[word("world", false), word(".", true)], true);
        assert_eq!(text, "Hello, world.");
    }

    #[test]
    fn a_partial_starts_after_committed_text() {
        let mut text = String::new();
        append_words(&mut text, &[word("One", false)], true);
        append_words(&mut text, &[word("two", false)], true);
        assert_eq!(text, " One two");
    }

    #[test]
    fn times_are_milliseconds() {
        assert_eq!(seconds_to_ms(1.234), 1234);
    }

    /// The pinned models live outside the repository; set
    /// `HEX_TINYASR_MODEL_DIR` to the folder holding the uncompressed files
    /// to run this against a real recording.
    #[test]
    fn a_real_recording_loads_and_streams_when_its_models_are_available() {
        let Ok(directory) = std::env::var("HEX_TINYASR_MODEL_DIR") else {
            return;
        };
        let asr = std::fs::read(format!("{directory}/en-es-it-pt.tzf")).unwrap();
        let vad = std::fs::read(format!("{directory}/silero_vad.onnx")).unwrap();
        let engine = TinyAsrEngine::from_bytes(&asr, &vad, "en").unwrap();
        let samples = crate::transcription::local_transcriber::read_wav_for_parakeet(
            std::path::Path::new("tests/fixtures/vocabulary/audio/term-hex-3.wav"),
        )
        .unwrap();
        let text = engine.transcribe(&samples).unwrap();
        assert!(text.to_lowercase().contains("ready"), "{text}");

        let cancel = CancelToken::new();
        let mut stream = engine.stream(&cancel);
        for chunk in samples.chunks(1_600) {
            stream.feed(chunk).unwrap();
        }
        let preview = stream.partial();
        assert!(
            !preview.0.is_empty() || !preview.1.is_empty(),
            "the session showed no words"
        );
        let streamed = stream.finish().unwrap();
        assert!(streamed.to_lowercase().contains("ready"), "{streamed}");
    }
}
