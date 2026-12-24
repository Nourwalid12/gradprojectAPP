import type {
  RecognitionMode,
  SignRecognitionResult,
  SignRecognizer,
} from './sign-recognition.types';

type VisionModule = typeof import('@mediapipe/tasks-vision');
type OrtModule = typeof import('onnxruntime-web');
type OrtSession = Awaited<ReturnType<OrtModule['InferenceSession']['create']>>;
type Point = { x: number; y: number; z: number };
type Sample = { time: number; landmarks: number[][][]; present: number[] };
type ForestTree = {
  left: number[]; right: number[]; feature: number[]; threshold: number[];
  probabilityOffsets: number[]; leafProbabilities: number[];
};
type ForestModel = { format: number; labels: string[]; featureCount: number; classCount: number; trees: ForestTree[] };
type TransformerMetadata = { labels: string[]; allowedLabels: string[]; confidenceThreshold: number; mean: number[]; std: number[]; timeSteps: number; featuresPerStep: number; vocabulary: Record<string, { english: string; arabic: string }> };
type WordResources = { ort: OrtModule; wordSession: OrtSession; wordMetadata: TransformerMetadata };

const loadVisionModule = new Function('url', 'return import(url)') as (url: string) => Promise<VisionModule>;
const loadOrtModule = new Function('url', 'return import(url)') as (url: string) => Promise<OrtModule>;
const WASM_ROOT = 'https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@1.2.3/wasm';
const ONNX_RUNTIME_ROOT = 'https://cdn.jsdelivr.net/npm/onnxruntime-web@1.31.1/dist/';
const MODEL_ROOT = '/models';
const PER_HAND = 45;
let visionResourcesPromise: Promise<{
  vision: VisionModule;
  fileset: Awaited<ReturnType<VisionModule['FilesetResolver']['forVisionTasks']>>;
  numbers: ForestModel;
  letters: ForestModel;
}> | null = null;
let wordResourcesPromise: Promise<WordResources> | null = null;

async function loadForest(filename: string): Promise<ForestModel> {
  const response = await fetch(`${MODEL_ROOT}/${filename}`);
  if (!response.ok || !response.body) throw new Error(`Could not load on-device model ${filename} (${response.status}).`);
  const data = await new Response(response.body.pipeThrough(new DecompressionStream('gzip'))).json() as ForestModel;
  if (data.format !== 1 || !Array.isArray(data.trees) || !Array.isArray(data.labels)) throw new Error(`Model ${filename} has an unsupported format.`);
  return data;
}

function loadResources() {
  if (!visionResourcesPromise) {
    visionResourcesPromise = (async () => {
      const vision = await loadVisionModule('https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@1.2.3/vision_bundle.mjs');
      const [fileset, numbers, letters] = await Promise.all([
        vision.FilesetResolver.forVisionTasks(WASM_ROOT),
        loadForest('number-model.json.gz'),
        loadForest('asl-alphabet.json.gz'),
      ]);
      return { vision, fileset, numbers, letters };
    })().catch((error: unknown) => { visionResourcesPromise = null; throw error; });
  }
  return visionResourcesPromise;
}

function loadWordResources() {
  if (!wordResourcesPromise) {
    wordResourcesPromise = (async () => {
      const ort = await loadOrtModule(`${ONNX_RUNTIME_ROOT}ort.bundle.min.mjs`);
      // Keep ONNX Runtime's WASM CPU path predictable on mobile Safari.
      ort.env.wasm.wasmPaths = ONNX_RUNTIME_ROOT;
      ort.env.wasm.numThreads = 1;
      const [metadataResponse, wordSession] = await Promise.all([
        fetch(`${MODEL_ROOT}/asl-transformer-metadata.json`),
        ort.InferenceSession.create(`${MODEL_ROOT}/asl-transformer.onnx`, { executionProviders: ['wasm'] }),
      ]);
      if (!metadataResponse.ok) throw new Error('Could not load the ASL word model settings.');
      const wordMetadata = await metadataResponse.json() as TransformerMetadata;
      return { ort, wordSession, wordMetadata };
    })().catch((error: unknown) => { wordResourcesPromise = null; throw error; });
  }
  return wordResourcesPromise;
}

function predictForest(model: ForestModel, features: number[]) {
  if (features.length !== model.featureCount) throw new Error(`This model needs ${model.featureCount} features; received ${features.length}.`);
  const probabilities = new Array<number>(model.classCount).fill(0);
  for (const tree of model.trees) {
    let node = 0;
    while (tree.left[node] !== -1) node = features[tree.feature[node]] <= tree.threshold[node] ? tree.left[node] : tree.right[node];
    const offset = tree.probabilityOffsets[node];
    if (offset >= 0) for (let c = 0; c < probabilities.length; c += 1) probabilities[c] += tree.leafProbabilities[offset + c];
  }
  let top = 0;
  for (let i = 0; i < probabilities.length; i += 1) {
    probabilities[i] /= model.trees.length;
    if (probabilities[i] > probabilities[top]) top = i;
  }
  return { sign: model.labels[top] ?? '', confidence: probabilities[top] ?? 0, probabilities };
}

function handFeaturesV2(points: Point[], isLeft: boolean) {
  const p = points.map((point) => [isLeft ? -point.x : point.x, point.y, point.z]);
  const [wx, wy, wz] = p[0];
  const relative = p.map(([x, y, z]) => [(x - wx), (y - wy), (z - wz)]);
  const size = Math.hypot(relative[9][0], relative[9][1]) + 1e-6;
  for (const point of relative) for (let i = 0; i < 3; i += 1) point[i] /= size;
  const flat = relative.flat();
  const tips = [4, 8, 12, 16, 20];
  const distances: number[] = [];
  for (let i = 0; i < tips.length; i += 1) for (let j = i + 1; j < tips.length; j += 1) {
    const a = relative[tips[i]], b = relative[tips[j]];
    distances.push(Math.hypot(a[0] - b[0], a[1] - b[1]));
  }
  const base = [...flat, ...distances];
  const tipDx = relative[8][0] - relative[12][0];
  const baseDx = relative[5][0] - relative[9][0];
  const hints = [tipDx, baseDx, tipDx * Math.sign(baseDx), relative[8][2] - relative[12][2]];
  for (const k of [5, 9, 13, 17]) hints.push(relative[4][0] - relative[k][0], relative[4][1] - relative[k][1], relative[4][2] - relative[k][2]);
  for (const k of [6, 10, 14]) hints.push(Math.hypot(relative[4][0] - relative[k][0], relative[4][1] - relative[k][1]));
  return [...base, ...hints];
}

function sampleHands(points: Point[][], handedness: string[]) {
  const landmarks = Array.from({ length: 2 }, () => Array.from({ length: 21 }, () => [0, 0, 0]));
  const present = [0, 0];
  points.forEach((hand, i) => {
    // The word model was trained on selfie-mirrored frames, so flip x here.
    // Do NOT swap the handedness label: on a raw frame, MediaPipe Tasks (web) already reports the
    // opposite label to the Python MediaPipe the model was trained with, which is exactly the label
    // that hand gets on the mirrored training frame. (Checked on the teammate's reference videos.)
    const slot = (handedness[i] ?? 'Right') === 'Right' ? 0 : 1;
    const freeSlot = present[slot] ? 1 - slot : slot;
    if (present[freeSlot]) return; // both slots taken: ignore extra hands, like asl_engine.py
    landmarks[freeSlot] = hand.map((point) => [1 - point.x, point.y, point.z]);
    present[freeSlot] = 1;
  });
  return { landmarks, present };
}

/**
 * "I love you" is one still handshape (thumb, index and pinky out; middle and ring folded), so it is
 * checked with a simple rule instead of the word model, like the old app did with its handshape model.
 */
function isILoveYouHand(hand: Point[]) {
  const d = (a: Point, b: Point) => Math.hypot(a.x - b.x, a.y - b.y);
  const wrist = hand[0];
  const size = d(wrist, hand[9]) + 1e-6;
  const extended = (tip: number, pip: number) => d(wrist, hand[tip]) > d(wrist, hand[pip]) * 1.15;
  const folded = (tip: number, pip: number) => d(wrist, hand[tip]) < d(wrist, hand[pip]) * 1.05;
  const thumbOut = d(hand[4], hand[9]) > size * 0.75 && d(hand[4], hand[5]) > d(hand[3], hand[5]) * 1.1;
  return thumbOut && extended(8, 6) && extended(20, 18) && folded(12, 10) && folded(16, 14);
}

/** How far a hand moved or changed shape, in hand sizes (wrist and the five fingertips). */
function handChange(a: Point[], b: Point[]) {
  const size = Math.hypot(a[9].x - a[0].x, a[9].y - a[0].y) + 1e-6;
  const keys = [0, 4, 8, 12, 16, 20];
  return keys.reduce((sum, k) => sum + Math.hypot(a[k].x - b[k].x, a[k].y - b[k].y), 0) / keys.length / size;
}

function percentileMedian(values: number[]) {
  const sorted = [...values].sort((a, b) => a - b);
  const mid = Math.floor(sorted.length / 2);
  return sorted.length % 2 ? sorted[mid] : (sorted[mid - 1] + sorted[mid]) / 2;
}

function makeSequence(samples: Sample[], steps: number) {
  const visible = samples.map((sample, i) => sample.present.some(Boolean) ? i : -1).filter((i) => i >= 0);
  if (!visible.length) return null;
  const clip = samples.slice(visible[0], visible[visible.length - 1] + 1);
  const sizes: number[] = [];
  for (const frame of clip) for (let slot = 0; slot < 2; slot += 1) if (frame.present[slot]) {
    const wrist = frame.landmarks[slot][0]; const knuckle = frame.landmarks[slot][9];
    sizes.push(Math.hypot(knuckle[0] - wrist[0], knuckle[1] - wrist[1]) + 1e-6);
  }
  const scale = percentileMedian(sizes);
  const first = clip.find((frame) => frame.present.some(Boolean))!;
  const refSlot = first.present[0] ? 0 : 1;
  const ref = first.landmarks[refSlot][0];
  const rows: number[][] = [];
  for (let t = 0; t < steps; t += 1) {
    const idx = Math.round((clip.length - 1) * t / Math.max(1, steps - 1));
    const frame = clip[idx]; const row: number[] = [];
    for (let slot = 0; slot < 2; slot += 1) {
      if (!frame.present[slot]) { row.push(...Array(PER_HAND).fill(0)); continue; }
      const hand = frame.landmarks[slot]; const wrist = hand[0];
      const size = Math.hypot(hand[9][0] - wrist[0], hand[9][1] - wrist[1]) + 1e-6;
      for (const point of hand) row.push((point[0] - wrist[0]) / size, (point[1] - wrist[1]) / size);
      row.push((wrist[0] - ref[0]) / scale, (wrist[1] - ref[1]) / scale, 1);
    }
    rows.push(row);
  }
  return rows.map((row, t) => {
    const prev = rows[Math.max(0, t - 1)];
    return [...row, row[42] - prev[42], row[43] - prev[43], row[87] - prev[87], row[88] - prev[88]];
  });
}

function retime(samples: Sample[], fps = 30): Sample[] {
  if (samples.length < 2) return samples;
  const start = samples[0].time; const end = samples[samples.length - 1].time;
  if (end <= start) return samples;
  const out: Sample[] = [];
  for (let time = start; time < end; time += 1 / fps) {
    let right = samples.findIndex((sample) => sample.time >= time);
    if (right <= 0) { out.push(samples[Math.max(0, right)]); continue; }
    const left = right - 1; const a = samples[left]; const b = samples[right];
    const ratio = Math.min(1, Math.max(0, (time - a.time) / Math.max(1e-6, b.time - a.time)));
    const landmarks = a.landmarks.map((hand, s) => hand.map((point, k) => point.map((v, d) => {
      const both = a.present[s] && b.present[s];
      if (both) return v * (1 - ratio) + b.landmarks[s][k][d] * ratio;
      return (a.present[s] && ratio < 0.5) || (b.present[s] && ratio >= 0.5) ? (ratio < 0.5 ? v : b.landmarks[s][k][d]) : 0;
    })));
    const present = a.present.map((p, s) => Number((p && b.present[s]) || (p && !b.present[s] && ratio < 0.5) || (!p && b.present[s] && ratio >= 0.5)));
    out.push({ time, landmarks, present });
  }
  out.push(samples[samples.length - 1]);
  return out;
}

async function createLandmarker(vision: VisionModule, fileset: Awaited<ReturnType<VisionModule['FilesetResolver']['forVisionTasks']>>) {
  const modelAssetPath = new URL(`${MODEL_ROOT}/hand_landmarker.task`, window.location.origin).toString();
  try {
    return await vision.HandLandmarker.createFromOptions(fileset, { baseOptions: { modelAssetPath, delegate: 'GPU' }, runningMode: 'VIDEO', numHands: 2, minHandDetectionConfidence: 0.6, minHandPresenceConfidence: 0.5, minTrackingConfidence: 0.5 });
  } catch {
    return vision.HandLandmarker.createFromOptions(fileset, { baseOptions: { modelAssetPath, delegate: 'CPU' }, runningMode: 'VIDEO', numHands: 2, minHandDetectionConfidence: 0.6, minHandPresenceConfidence: 0.5, minTrackingConfidence: 0.5 });
  }
}

export async function createSignRecognizer(mode: RecognitionMode = 'numbers'): Promise<SignRecognizer> {
  const { vision, fileset, numbers, letters } = await loadResources();
  const [landmarker, wordResourcesReady] = await Promise.all([
    createLandmarker(vision, fileset),
    mode === 'words' ? loadWordResources() : Promise.resolve(null),
  ]);
  let wordResources = wordResourcesReady;
  let samples: Sample[] = [];
  let preroll: Sample[] = [];
  let captureStart = 0;
  let handsDownAt: number | null = null;
  let handRun = 0;
  let awaitingHandsDown = false;
  let latestWord: SignRecognitionResult = { hand_count: 0, sign: '', confidence: 0 };
  let inferenceRunning = false;
  let inferenceQueued = false;
  let finishedCapture = false;
  let wordResultId = 0;
  let wordAnsweredAt = 0;
  let iLoveYouRun = 0;
  // Next sign without lowering the hand: the hand pose when the last word finished, and when.
  let answerPose: Point[] | null = null;
  let answerAt = 0;
  let letterWindow: { time: number; probabilities: number[] }[] = [];
  let letterPath: { time: number; index: [number, number]; pinky: [number, number] }[] = [];

  const inferWord = async () => {
    if (inferenceRunning) {
      inferenceQueued = true;
      return;
    }
    const inferenceSamples = [...samples];
    if (inferenceSamples.filter((sample) => sample.present.some(Boolean)).length < 4) {
      // A hand just passing by (fewer than 4 frames, like asl_engine.py): no answer.
      if (latestWord.sign === 'Signing…') latestWord = { hand_count: 0, sign: '', confidence: 0 };
      if (finishedCapture) { samples = []; preroll = []; finishedCapture = false; }
      return;
    }
    inferenceRunning = true;
    inferenceQueued = false;
    try {
      wordResources ??= await loadWordResources();
      const { ort, wordSession, wordMetadata } = wordResources;
      const timed = retime(inferenceSamples);
      const sequence = makeSequence(timed, wordMetadata.timeSteps);
      if (!sequence) return;
      const normalized = sequence.flatMap((row) => row.map((value, i) => (value - wordMetadata.mean[i]) / (wordMetadata.std[i] || 1)));
      const tensor = new ort.Tensor('float32', Float32Array.from(normalized), [1, wordMetadata.timeSteps, wordMetadata.featuresPerStep]);
      const result = await wordSession.run({ landmarks: tensor });
      const logits = result.logits.data as Float32Array;
      let max = -Infinity; let total = 0;
      for (const value of logits) if (value > max) max = value;
      const probabilities = Array.from(logits, (value) => { const p = Math.exp(value - max); total += p; return p; });
      const allowed = new Set(wordMetadata.allowedLabels);
      let best = -1;
      for (let i = 0; i < probabilities.length; i += 1) {
        if (allowed.has(wordMetadata.labels[i]) && (best < 0 || probabilities[i] > probabilities[best])) best = i;
      }
      if (best < 0) throw new Error('The ASL word model has no allowed application words.');
      const confidence = probabilities[best] / total;
      latestWord = {
        hand_count: 1,
        sign: confidence >= wordMetadata.confidenceThreshold ? (wordMetadata.labels[best] ?? 'Not sure') : 'Not sure',
        confidence: Math.round(confidence * 100),
        result_id: ++wordResultId,
      };
      wordAnsweredAt = performance.now() / 1000;
    } catch (error) {
      const message = error instanceof Error ? error.message : 'The word model could not analyze this sign.';
      latestWord = { hand_count: 1, sign: 'Not sure', confidence: 0, error: message, result_id: ++wordResultId };
      wordAnsweredAt = performance.now() / 1000;
    } finally {
      inferenceRunning = false;
      if (finishedCapture && !inferenceQueued) { samples = []; preroll = []; finishedCapture = false; }
      if (inferenceQueued) {
        inferenceQueued = false;
        void inferWord();
      }
    }
  };

  const predict = (frame: HTMLVideoElement | HTMLImageElement, mode: RecognitionMode): SignRecognitionResult => {
    const result = landmarker.detectForVideo(frame, performance.now());
    const hands = result.landmarks as Point[][];
    const labels = (result.handedness ?? []).map((categories) => categories[0]?.categoryName ?? 'Right');
    if (mode === 'numbers' && !hands.length) return { hand_count: 0, sign: 'No Hand', confidence: 0 };
    if (mode === 'numbers') {
      const features = hands.flatMap((hand) => hand.flatMap((point) => [1 - point.x - (1 - hand[0].x), point.y - hand[0].y]));
      while (features.length < numbers.featureCount) features.push(0);
      const prediction = predictForest(numbers, features.slice(0, numbers.featureCount));
      return { hand_count: hands.length, ...prediction, confidence: Math.round(prediction.confidence * 100) };
    }
    if (mode === 'letters') {
      if (!hands.length) {
        letterWindow = [];
        letterPath = [];
        return { hand_count: 0, sign: 'No Hand', confidence: 0 };
      }
      // Match the alphabet model's mirrored selfie-frame convention and smooth its output over a short hold.
      const prediction = predictForest(letters, handFeaturesV2(hands[0], labels[0] === 'Right'));
      const now = performance.now() / 1000;
      const points = hands[0];
      const handSize = Math.hypot(points[9].x - points[0].x, points[9].y - points[0].y) + 1e-6;
      letterPath.push({
        time: now,
        index: [points[8].x / handSize, points[8].y / handSize],
        pinky: [points[20].x / handSize, points[20].y / handSize],
      });
      letterPath = letterPath.filter((entry) => now - entry.time <= 0.8);
      letterWindow.push({ time: now, probabilities: prediction.probabilities });
      letterWindow = letterWindow.filter((entry) => now - entry.time <= 0.5);
      const averages = new Array<number>(letters.classCount).fill(0);
      for (const entry of letterWindow) entry.probabilities.forEach((value, i) => { averages[i] += value / letterWindow.length; });
      let top = 0;
      for (let i = 1; i < averages.length; i += 1) if (averages[i] > averages[top]) top = i;
      const confidence = averages[top];
      if (letterWindow.length < 4 || now - letterWindow[0].time < 0.35) return { hand_count: hands.length, sign: 'Hold letter…', confidence: 0 };
      const travel = (key: 'index' | 'pinky') => letterPath.slice(1).reduce((sum, entry, i) => {
        const previous = letterPath[i][key]; const current = entry[key];
        return sum + Math.hypot(current[0] - previous[0], current[1] - previous[1]);
      }, 0);
      let sign = letters.labels[top] ?? '';
      if ((sign === 'I' || sign === 'J') && travel('pinky') > 1.2) sign = 'J';
      else if ((sign === 'D' || sign === 'X' || sign === 'Z') && travel('index') > 1.5) sign = 'Z';
      return { hand_count: hands.length, sign, confidence: Math.round(confidence * 100) };
    }

    const now = performance.now() / 1000;
    const current = sampleHands(hands, labels);
    const sample: Sample = { time: now, ...current };
    const seen = hands.length > 0;
    if (seen) handsDownAt = null;
    else handsDownAt ??= now;
    // "I love you": the handshape held still for about half a second.
    iLoveYouRun = hands.some(isILoveYouHand) ? iLoveYouRun + 1 : 0;
    if (!awaitingHandsDown && !inferenceRunning && iLoveYouRun >= 5) {
      iLoveYouRun = 0;
      latestWord = { hand_count: hands.length, sign: 'i love you', confidence: 95, result_id: ++wordResultId };
      wordAnsweredAt = now;
      awaitingHandsDown = true;
      answerPose = hands[0]; answerAt = now;
      samples = []; preroll = []; finishedCapture = false; handRun = 0;
      return latestWord;
    }
    // Keep a completed word visible; don't immediately recapture the same raised hand.
    // The next word can start after the hand has been out of frame briefly.
    if (awaitingHandsDown) {
      if (seen && !answerPose) answerPose = hands[0];
      // The next sign can start when the hands go down briefly, OR (without lowering the hand) when
      // the hand clearly moves or changes shape after a short pause. A hand held still on the same
      // sign does not repeat the word.
      const movedOn = seen && answerPose !== null && now - answerAt >= 0.6 && handChange(hands[0], answerPose) > 0.3;
      if (movedOn || (!seen && handsDownAt !== null && now - handsDownAt >= 0.3)) {
        answerPose = null;
        awaitingHandsDown = false;
        handRun = 0;
        preroll = [];
      } else {
        return { ...latestWord, hand_count: hands.length };
      }
    }
    if (!samples.length && !finishedCapture) {
      preroll.push(sample);
      preroll = preroll.filter((entry) => now - entry.time <= 0.3);
      handRun = seen ? handRun + 1 : 0;
      if (handRun >= 2) {
        captureStart = preroll[0]?.time ?? now;
        samples = [...preroll]; preroll = [];
        latestWord = { hand_count: hands.length, sign: 'Signing…', confidence: 0 };
      }
    } else if (!finishedCapture) {
      samples.push(sample);
      const elapsed = now - captureStart;
      const gone = seen || handsDownAt === null ? 0 : now - handsDownAt;
      // Same timing as the teammate's asl_engine.py: answer once, after the 2.5 s window
      // or when the hands have been down for 0.5 s (after at least 1 s; asl_engine.py waits 0.8 s,
      // but the hands are already down so no sign data is lost). No mid-sign guesses.
      if (elapsed >= 2.5 || (elapsed >= 1 && gone >= 0.5)) {
        finishedCapture = true;
        awaitingHandsDown = true;
        answerPose = seen ? hands[0] : null; answerAt = now;
        void inferWord();
      }
    }
    if (finishedCapture && !inferenceRunning) { samples = []; preroll = []; finishedCapture = false; }
    if (seen) return latestWord.sign ? { ...latestWord, hand_count: hands.length } : { hand_count: hands.length, sign: 'Signing…', confidence: 0 };
    // After an answer, keep the word on screen for 2 s with the hands down, then clear it
    // (the screen keeps it in the sentence list). Mid-sign, a hand leaving briefly keeps "Signing…".
    if (latestWord.result_id && !samples.length && !finishedCapture && !inferenceRunning && now - wordAnsweredAt >= 2) {
      latestWord = { hand_count: 0, sign: '', confidence: 0 };
    }
    return latestWord.sign
      ? { ...latestWord, hand_count: 0 }
      : { hand_count: 0, sign: 'No Hand', confidence: 0 };
  };
  return { predict, close: () => { landmarker.close(); } };
}
