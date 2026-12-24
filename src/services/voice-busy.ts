/**
 * While a voice is playing, iPhone Safari pauses the camera video, and starting the camera again
 * cuts the voice off. The voice code marks itself busy here, and the camera loop only restarts a
 * paused camera when nothing is speaking. (speechSynthesis.speaking is not reliable on iPhone.)
 */
let busyUntil = 0;
let current = 0;

/** Mark a voice as playing for at most `maxMs` (a safety limit in case no end event comes). Returns its id. */
export function markVoiceStarted(maxMs: number) {
  current += 1;
  busyUntil = Date.now() + maxMs;
  return current;
}

/**
 * The voice `id` finished: let the camera start again after a short pause. An older voice that
 * ends late (for example one cancelled by a newer voice) does not count.
 */
export function markVoiceFinished(id: number) {
  if (id === current) busyUntil = Date.now() + 300;
}

export function isVoiceBusy() {
  return Date.now() < busyUntil;
}

/** A safe upper limit for how long the phone voice takes to say `text`. */
export function speechDurationLimit(text: string) {
  return 2000 + text.length * 150;
}
