export type RecognitionMode = 'words' | 'letters' | 'numbers';

export type SignRecognitionResult = {
  hand_count: number;
  sign: string;
  confidence: number;
  error?: string;
  /** Words mode: goes up by one for every finished word, so a repeated word ("help help") can be told apart. */
  result_id?: number;
};

export type SignRecognizer = {
  predict: (frame: HTMLVideoElement | HTMLImageElement, mode: RecognitionMode) => SignRecognitionResult;
  close: () => void;
};
