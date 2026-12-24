export type CameraSource = 'mobile' | 'pi';

const CAMERA_SOURCE_KEY = 'signbridge.cameraSource';
const PI_STREAM_URL_KEY = 'signbridge.piCameraStreamUrl';

function storage() {
  return typeof window === 'undefined' ? null : window.localStorage;
}

export function loadCameraSource(): CameraSource {
  try {
    return storage()?.getItem(CAMERA_SOURCE_KEY) === 'pi' ? 'pi' : 'mobile';
  } catch {
    return 'mobile';
  }
}

export function saveCameraSource(source: CameraSource) {
  try {
    storage()?.setItem(CAMERA_SOURCE_KEY, source);
  } catch {
    // Storage may be disabled in a private browsing session.
  }
}

export function loadPiStreamUrl() {
  try {
    return storage()?.getItem(PI_STREAM_URL_KEY) ?? '';
  } catch {
    return '';
  }
}

export function savePiStreamUrl(url: string) {
  try {
    storage()?.setItem(PI_STREAM_URL_KEY, url);
  } catch {
    // Storage may be disabled in a private browsing session.
  }
}

export function isAllowedPiStreamUrl(url: string) {
  try {
    const parsed = new URL(url);
    if (parsed.protocol === 'https:') return true;
    if (parsed.protocol !== 'http:') return false;

    const octets = parsed.hostname.split('.').map(Number);
    if (octets.length !== 4 || octets.some((part) => !Number.isInteger(part) || part < 0 || part > 255)) return false;

    const [first, second] = octets;
    return first === 10 || first === 192 && second === 168 || first === 172 && second >= 16 && second <= 31;
  } catch {
    return false;
  }
}

/**
 * expo-camera on web calls onMountError with `{ nativeEvent }` (the getUserMedia error), not `{ message }`,
 * so the message is usually undefined and the screen stays on "Opening camera…". Turn it into a clear message.
 */
export function cameraErrorMessage(event: unknown): string {
  const record = (event ?? {}) as { message?: unknown; nativeEvent?: { name?: unknown; message?: unknown } };
  const name = typeof record.nativeEvent?.name === 'string' ? record.nativeEvent.name : '';
  if (name === 'NotReadableError' || name === 'TrackStartError' || name === 'AbortError') {
    return 'The camera is busy or switched off (device in use). Close other apps and tabs that use it (WhatsApp, Zoom, Teams, other tabs of this app), check the laptop camera switch or shutter, then reload this page. If it still fails, restart the laptop.';
  }
  if (name === 'NotAllowedError' || name === 'SecurityError') {
    return 'Camera access is blocked. Allow the camera from the lock icon next to the address bar, then reload this page.';
  }
  if (name === 'NotFoundError' || name === 'OverconstrainedError') {
    return 'No camera was found. Check that a webcam is connected and turned on, then reload this page.';
  }
  if (typeof record.message === 'string' && record.message) return record.message;
  if (typeof record.nativeEvent?.message === 'string' && record.nativeEvent.message) return `Could not open the camera: ${record.nativeEvent.message}`;
  return 'Could not open the camera. Close other apps that use it, then reload this page.';
}

/**
 * expo-camera's web requestPermission() turns every getUserMedia failure into "denied" and drops the reason,
 * so "Allow camera" looks like it does nothing (for example when another app holds the webcam).
 * Ask the browser once more to get the real reason, and return a message for the user.
 */
export async function explainCameraFailure(): Promise<string> {
  if (typeof navigator === 'undefined' || !navigator.mediaDevices?.getUserMedia) {
    return 'This browser cannot open the camera here. Use Chrome or Safari, and open the app over https.';
  }
  try {
    const stream = await navigator.mediaDevices.getUserMedia({ video: true });
    stream.getTracks().forEach((track) => track.stop());
    return '';
  } catch (error) {
    return cameraErrorMessage({ nativeEvent: error });
  }
}
