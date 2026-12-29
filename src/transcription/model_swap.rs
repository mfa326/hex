use std::sync::Arc;
use std::sync::atomic::{AtomicBool, Ordering};

use color_eyre::eyre::Result;

use crate::app_settings::TranscriptionDevice;
use crate::transcription::local_transcriber::{LocalTranscriber, device};
use crate::transcription::models::TranscriptionSelection;

/// A model loading on a worker thread.
type Loading = std::sync::mpsc::Receiver<std::result::Result<LocalTranscriber, String>>;
/// An in-place engine reload confirming whether it committed.
type Reloading = std::sync::mpsc::Receiver<std::result::Result<(), String>>;

fn spawn_model_load(selection: TranscriptionSelection, cancel: Arc<AtomicBool>) -> Result<Loading> {
    let (sender, receiver) = std::sync::mpsc::channel();
    std::thread::Builder::new()
        .name("hex-model-swap".into())
        .spawn(move || {
            let _ = sender.send(
                LocalTranscriber::load_cancellable(&selection, &cancel)
                    .map_err(|error| format!("{error:#}")),
            );
        })?;
    Ok(receiver)
}

enum SwapState {
    /// Running `(loaded, device)` with no swap in flight.
    Idle,
    /// Loading `wanted` beside the running model on one worker thread.
    /// A newer `want` sets `cancel` and records the newest target in `queued`
    /// so two loads never race for VRAM at the same time.
    Loading {
        wanted: TranscriptionSelection,
        device: TranscriptionDevice,
        cancel: Arc<AtomicBool>,
        receiver: Loading,
        queued: Option<(TranscriptionSelection, TranscriptionDevice)>,
    },
    /// Loaded beside the running model and waiting for the listener to go
    /// idle so it can swap in.
    Ready {
        selection: TranscriptionSelection,
        transcriber: Box<LocalTranscriber>,
    },
    /// Loading beside the running model found the GPU full: waiting for the
    /// listener to go idle so the engine can drop its model and reload
    /// `selection` in place (#1170).
    NeedsReload {
        selection: TranscriptionSelection,
        device: TranscriptionDevice,
    },
    /// The engine is reloading `wanted` in place; `loaded` advances only once
    /// `receiver` confirms `Ok(())`.
    Reloading {
        wanted: TranscriptionSelection,
        device: TranscriptionDevice,
        receiver: Reloading,
        queued: Option<(TranscriptionSelection, TranscriptionDevice)>,
    },
}

/// A running listener's model: the one it transcribes with, and the one it
/// changes to. A new selection loads on one worker thread while dictation goes
/// on with the old model; the listener swaps it in once nothing records or
/// waits on the old one. A model the host already prepared skips the load.
pub(crate) struct ModelSwap {
    loaded: TranscriptionSelection,
    /// The device setting the running model loaded for.
    device: TranscriptionDevice,
    state: SwapState,
}

impl ModelSwap {
    pub(crate) fn new(loaded: &TranscriptionSelection) -> Self {
        Self {
            loaded: super::custom_models::runnable(loaded),
            device: device(),
            state: SwapState::Idle,
        }
    }

    /// The selection and device setting the listener will transcribe with
    /// once swaps settle.
    fn target(&self) -> (&TranscriptionSelection, TranscriptionDevice) {
        match &self.state {
            SwapState::Idle => (&self.loaded, self.device),
            SwapState::Loading {
                wanted,
                device,
                cancel,
                queued,
                ..
            } => match queued {
                Some((selection, device)) => (selection, *device),
                None if cancel.load(Ordering::Acquire) => (&self.loaded, self.device),
                None => (wanted, *device),
            },
            SwapState::Ready {
                selection,
                transcriber,
            } => (selection, transcriber.preference()),
            SwapState::NeedsReload { selection, device } => (selection, *device),
            SwapState::Reloading {
                wanted,
                device,
                queued,
                ..
            } => match queued {
                Some((selection, device)) => (selection, *device),
                None => (wanted, *device),
            },
        }
    }

    /// A model the host loaded for `selection` (Linux prepares models
    /// beside the listener; Windows lets the listener load them).
    #[cfg_attr(target_os = "windows", allow(dead_code))]
    pub(crate) fn offer(
        &mut self,
        selection: &TranscriptionSelection,
        transcriber: LocalTranscriber,
    ) {
        if let SwapState::Loading { cancel, .. } = &self.state {
            cancel.store(true, Ordering::Release);
        }
        self.place(selection.clone(), transcriber);
    }

    /// Keeps a loaded model to swap in, unless it fell back to the CPU only
    /// because the running model fills the GPU: then it is dropped, and the
    /// engine reloads the selection once its own model is gone.
    fn place(&mut self, selection: TranscriptionSelection, transcriber: LocalTranscriber) {
        if transcriber.gpu_full() {
            tracing::info!(
                "the GPU has no room for the new model beside the running one; loading it in its place"
            );
            let device = transcriber.preference();
            drop(transcriber);
            self.state = SwapState::NeedsReload { selection, device };
        } else {
            self.state = SwapState::Ready {
                selection,
                transcriber: Box::new(transcriber),
            };
        }
    }

    /// Settings now select `selection`; loads it unless it is already the
    /// target.
    pub(crate) fn want(&mut self, selection: &TranscriptionSelection) {
        self.want_with(selection, spawn_model_load);
    }

    fn want_with(
        &mut self,
        selection: &TranscriptionSelection,
        spawn: impl FnOnce(TranscriptionSelection, Arc<AtomicBool>) -> Result<Loading>,
    ) {
        // An import that can't run stays saved; the listener runs the
        // default model meanwhile.
        let selection = super::custom_models::runnable(selection);
        let next_device = device();
        if (&selection, next_device) == self.target() {
            return;
        }
        match &mut self.state {
            SwapState::Loading { cancel, queued, .. } => {
                // Never overlap two background loads: cancel the stale one and
                // start the newest target once it exits.
                cancel.store(true, Ordering::Release);
                *queued = if selection == self.loaded && next_device == self.device {
                    None
                } else {
                    Some((selection, next_device))
                };
                return;
            }
            SwapState::Reloading {
                wanted,
                device,
                queued,
                ..
            } => {
                // Wait for the engine's in-place reload to settle before
                // starting another load beside it.
                *queued = if selection == *wanted && next_device == *device {
                    None
                } else {
                    Some((selection, next_device))
                };
                return;
            }
            SwapState::Idle | SwapState::Ready { .. } | SwapState::NeedsReload { .. } => {}
        }
        if selection == self.loaded && next_device == self.device {
            self.state = SwapState::Idle;
            return;
        }
        self.start_load_with(selection, next_device, spawn);
    }

    fn start_load_with(
        &mut self,
        selection: TranscriptionSelection,
        next_device: TranscriptionDevice,
        spawn: impl FnOnce(TranscriptionSelection, Arc<AtomicBool>) -> Result<Loading>,
    ) {
        let cancel = Arc::new(AtomicBool::new(false));
        match spawn(selection.clone(), cancel.clone()) {
            Ok(receiver) => {
                self.state = SwapState::Loading {
                    wanted: selection,
                    device: next_device,
                    cancel,
                    receiver,
                    queued: None,
                };
            }
            Err(error) => {
                tracing::warn!(%error, "could not load the new transcription model");
                self.state = SwapState::Idle;
            }
        }
    }

    /// Collects a finished load or in-place engine reload; a failure keeps the
    /// current model and reports it unless superseded.
    pub(crate) fn poll(&mut self) -> Option<SwapFailed> {
        self.poll_with(spawn_model_load)
    }

    fn poll_with(
        &mut self,
        spawn: impl FnOnce(TranscriptionSelection, Arc<AtomicBool>) -> Result<Loading>,
    ) -> Option<SwapFailed> {
        match &self.state {
            SwapState::Loading { receiver, .. } => {
                let result = match receiver.try_recv() {
                    Ok(result) => result,
                    Err(std::sync::mpsc::TryRecvError::Empty) => return None,
                    Err(std::sync::mpsc::TryRecvError::Disconnected) => {
                        Err("the model loader stopped unexpectedly".into())
                    }
                };
                let SwapState::Loading {
                    wanted,
                    cancel,
                    queued,
                    ..
                } = std::mem::replace(&mut self.state, SwapState::Idle)
                else {
                    unreachable!();
                };
                if cancel.load(Ordering::Acquire) {
                    drop(result);
                    if let Some((next_sel, next_dev)) = queued
                        && (next_sel != self.loaded || next_dev != self.device)
                    {
                        self.start_load_with(next_sel, next_dev, spawn);
                    }
                    return None;
                }
                match result {
                    Ok(transcriber) => {
                        self.place(wanted, transcriber);
                        None
                    }
                    Err(error) => Some(SwapFailed {
                        wanted,
                        kept: self.loaded.clone(),
                        error: format!("could not switch the transcription model: {error}"),
                    }),
                }
            }
            SwapState::Reloading { receiver, .. } => {
                let result = match receiver.try_recv() {
                    Ok(result) => result,
                    Err(std::sync::mpsc::TryRecvError::Empty) => return None,
                    Err(std::sync::mpsc::TryRecvError::Disconnected) => {
                        Err("the transcription engine stopped".into())
                    }
                };
                let SwapState::Reloading {
                    wanted,
                    device,
                    queued,
                    ..
                } = std::mem::replace(&mut self.state, SwapState::Idle)
                else {
                    unreachable!();
                };
                match result {
                    Ok(()) => {
                        self.loaded = wanted;
                        self.device = device;
                        if let Some((next_sel, next_dev)) = queued
                            && (next_sel != self.loaded || next_dev != self.device)
                        {
                            self.start_load_with(next_sel, next_dev, spawn);
                        }
                        None
                    }
                    Err(error) => {
                        if let Some((next_sel, next_dev)) = queued {
                            if next_sel != self.loaded || next_dev != self.device {
                                self.start_load_with(next_sel, next_dev, spawn);
                            }
                            None
                        } else {
                            Some(SwapFailed {
                                wanted,
                                kept: self.loaded.clone(),
                                error: format!("could not switch the transcription model: {error}"),
                            })
                        }
                    }
                }
            }
            SwapState::Idle | SwapState::Ready { .. } | SwapState::NeedsReload { .. } => None,
        }
    }

    /// The model to swap in now, if one is ready.
    /// Cancels any active load, drops a ready or waiting model, and returns to
    /// the currently loaded model. A loading swap stays tracked until its
    /// worker thread is drained by poll so a later load never overlaps it.
    pub(crate) fn cancel(&mut self) {
        if let SwapState::Loading { cancel, queued, .. } = &mut self.state {
            cancel.store(true, Ordering::Release);
            *queued = None;
            return;
        }
        self.state = SwapState::Idle;
    }

    pub(crate) fn take_ready(&mut self) -> Option<LocalTranscriber> {
        if !matches!(self.state, SwapState::Ready { .. }) {
            return None;
        }
        let SwapState::Ready {
            selection,
            transcriber,
        } = std::mem::replace(&mut self.state, SwapState::Idle)
        else {
            unreachable!();
        };
        self.loaded = selection;
        self.device = transcriber.preference();
        Some(*transcriber)
    }

    /// Starts an in-place engine reload when the GPU had no room for two
    /// copies ([`TranscriptionEngine::reload`]). `loaded` advances only once
    /// the returned receiver confirms `Ok(())` in [`Self::poll`].
    ///
    /// [`TranscriptionEngine::reload`]: crate::transcription::engine::TranscriptionEngine::reload
    pub(crate) fn start_reload(
        &mut self,
        reload: impl FnOnce(TranscriptionSelection) -> Result<Reloading>,
    ) {
        if !matches!(self.state, SwapState::NeedsReload { .. }) {
            return;
        }
        let SwapState::NeedsReload { selection, device } =
            std::mem::replace(&mut self.state, SwapState::Idle)
        else {
            unreachable!();
        };
        match reload(selection.clone()) {
            Ok(receiver) => {
                self.state = SwapState::Reloading {
                    wanted: selection,
                    device,
                    receiver,
                    queued: None,
                };
            }
            Err(error) => {
                tracing::warn!(%error, "could not replace the transcription model");
            }
        }
    }
}

/// A model change that failed to load; the listener still runs `kept`.
/// Windows hands it to the host, which puts settings back on `kept`; Linux
/// only reports the error.
#[derive(Debug)]
#[cfg_attr(target_os = "linux", allow(dead_code))]
pub(crate) struct SwapFailed {
    pub(crate) wanted: TranscriptionSelection,
    pub(crate) kept: TranscriptionSelection,
    pub(crate) error: String,
}

#[cfg(test)]
mod model_swap_tests {
    use super::*;
    use crate::transcription::models::TranscriptionModelId;

    fn lang(code: &str) -> TranscriptionSelection {
        TranscriptionSelection {
            model: TranscriptionModelId::default(),
            language: code.into(),
        }
    }

    #[test]
    fn an_unchanged_selection_loads_nothing() {
        let selection = lang("en");
        let mut swap = ModelSwap::new(&selection);
        swap.want(&selection);
        assert!(matches!(swap.state, SwapState::Idle));
        assert!(swap.take_ready().is_none());
        assert!(swap.poll().is_none());
    }

    #[test]
    fn a_model_without_room_on_the_gpu_reloads_in_place_and_commits_loaded_on_ok() {
        let old = lang("en");
        let new = lang("de");
        let mut swap = ModelSwap::new(&old);
        swap.state = SwapState::NeedsReload {
            selection: new.clone(),
            device: device(),
        };
        // Already the target: nothing loads beside the running model.
        swap.want(&new);
        assert!(matches!(swap.state, SwapState::NeedsReload { .. }));

        let (tx, rx) = std::sync::mpsc::channel();
        let mut started = Vec::new();
        swap.start_reload(|sel| {
            started.push(sel);
            Ok(rx)
        });
        assert_eq!(started.len(), 1);
        assert_eq!(started[0], new);
        // `loaded` has NOT advanced yet while the engine reload is in flight.
        assert_eq!(swap.loaded, old);
        assert!(matches!(swap.state, SwapState::Reloading { .. }));
        // Repeated want(&new) while reloading does nothing.
        swap.want(&new);
        assert!(swap.poll().is_none());

        // Engine confirms commit -> `loaded` advances and state returns to Idle.
        tx.send(Ok(())).unwrap();
        assert!(swap.poll().is_none());
        assert_eq!(swap.loaded, new);
        assert!(matches!(swap.state, SwapState::Idle));
        swap.want(&new);
        assert!(matches!(swap.state, SwapState::Idle));
    }

    #[test]
    fn a_failed_in_place_reload_does_not_advance_loaded_and_reports_failure() {
        let old = lang("en");
        let new = lang("de");
        let mut swap = ModelSwap::new(&old);
        swap.state = SwapState::NeedsReload {
            selection: new.clone(),
            device: device(),
        };
        let (tx, rx) = std::sync::mpsc::channel();
        swap.start_reload(|_| Ok(rx));
        tx.send(Err("out of memory".into())).unwrap();

        let failed = swap.poll().expect("reload failure must be reported");
        assert_eq!(failed.wanted, new);
        assert_eq!(failed.kept, old);
        assert!(failed.error.contains("out of memory"));
        assert_eq!(swap.loaded, old, "failed reload must not advance loaded");
        assert!(matches!(swap.state, SwapState::Idle));
    }

    #[test]
    fn overlapping_wants_cancel_the_stale_load_and_start_the_newest_after_it_exits() {
        let a = lang("en");
        let b = lang("de");
        let c = lang("fr");
        let mut swap = ModelSwap::new(&a);

        let mut spawns: Vec<(TranscriptionSelection, Arc<AtomicBool>)> = Vec::new();
        let (tx_b, rx_b) = std::sync::mpsc::channel();
        swap.want_with(&b, |sel, cancel| {
            spawns.push((sel, cancel));
            Ok(rx_b)
        });
        assert_eq!(spawns.len(), 1);
        assert_eq!(spawns[0].0, b);
        assert!(!spawns[0].1.load(Ordering::Acquire));

        // Second want while B is still loading must NOT spawn a second thread;
        // it cancels B and queues C.
        swap.want_with(&c, |_, _| panic!("must not overlap two loads"));
        assert!(
            spawns[0].1.load(Ordering::Acquire),
            "stale load is canceled"
        );
        assert_eq!(swap.target().0, &c);

        // When B finishes (even with an error), its result is fenced off and C
        // starts cleanly in its place.
        tx_b.send(Err("canceled".into())).unwrap();
        let (tx_c, rx_c) = std::sync::mpsc::channel();
        let failed = swap.poll_with(|sel, cancel| {
            spawns.push((sel, cancel));
            Ok(rx_c)
        });
        assert!(failed.is_none(), "canceled load must not emit SwapFailed");
        assert_eq!(spawns.len(), 2);
        assert_eq!(spawns[1].0, c);
        assert!(!spawns[1].1.load(Ordering::Acquire));

        // Canceling C back to A leaves no queued target and returns to Idle.
        swap.want_with(&a, |_, _| panic!("reverting to loaded spawns nothing"));
        assert!(spawns[1].1.load(Ordering::Acquire));
        assert_eq!(swap.target().0, &a);
        tx_c.send(Err("canceled".into())).unwrap();
        assert!(
            swap.poll_with(|_, _| panic!("no queued load when back on loaded"))
                .is_none()
        );
        assert!(matches!(swap.state, SwapState::Idle));
    }
}
