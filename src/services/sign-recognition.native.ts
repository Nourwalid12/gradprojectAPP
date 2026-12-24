import type { RecognitionMode, SignRecognizer } from './sign-recognition.types';

export async function createSignRecognizer(_mode?: RecognitionMode): Promise<SignRecognizer> {
  throw new Error('On-device MediaPipe recognition is available in the web app.');
}
