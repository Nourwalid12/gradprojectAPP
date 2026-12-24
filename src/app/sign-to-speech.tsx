import { CameraView, useCameraPermissions } from 'expo-camera';
import Constants from 'expo-constants';
import { useIsFocused, useRouter } from 'expo-router';
import { useEffect, useMemo, useRef, useState } from 'react';
import {
  ActivityIndicator,
  Platform,
  Pressable,
  ScrollView,
  StyleSheet,
  Text,
  TextInput,
  View,
} from 'react-native';
import { createSignRecognizer } from '@/services/sign-recognition';
import type { RecognitionMode, SignRecognizer } from '@/services/sign-recognition.types';
import { translateSignLabel } from '@/services/sign-labels';
import { buildSentence, type Gender } from '@/services/sentence-builder';
import { markVoiceFinished, markVoiceStarted, speechDurationLimit } from '@/services/voice-busy';
import { CameraSourcePicker } from '@/components/camera-source-picker';
import { PiCameraStream } from '@/components/pi-camera-stream';
import {
  cameraErrorMessage,
  explainCameraFailure,
  isAllowedPiStreamUrl,
  loadCameraSource,
  loadPiStreamUrl,
  saveCameraSource,
  savePiStreamUrl,
} from '@/services/camera-source';
import type { CameraSource } from '@/services/camera-source';

type VoiceLanguage = 'en' | 'ar';

type SignVoicePlayer = {
  play: (assetKey: string) => Promise<void>;
  stop: () => void;
  dispose: () => void;
  isPlaying: () => boolean;
};

const signsWithRecordedVoice = new Set([
  'Bye', 'Hello', 'I', 'No', 'Perfect', 'Thank You', 'Yes', 'help', 'i_love_you', 'my', 'name', 'want',
]);

function getVoiceAssetKey(sign: string, language: VoiceLanguage): string | null {
  // Words from the word model ("hello", "i love you") use the phone voice, like before: on iPhone,
  // playing a recorded clip can leave the phone voice silent for the sentence Speak buttons.
  if (!/^\d+$/.test(sign) && !signsWithRecordedVoice.has(sign)) return null;
  const clipName = /^\d+$/.test(sign)
    ? `number-${sign}`
    : sign.toLowerCase().replaceAll('_', '-').replaceAll(' ', '-');
  return `${language}/${clipName}`;
}

let activeUtterance: SpeechSynthesisUtterance | null = null;

function speakWithDeviceVoice(text: string, language: VoiceLanguage) {
  if (typeof window.speechSynthesis === 'undefined' || typeof SpeechSynthesisUtterance === 'undefined') {
    return Promise.reject(new Error('This browser does not support voice playback for this sign.'));
  }

  const synth = window.speechSynthesis;
  // iPhone: cancel() right before speak() can make speak() silent, and the voice can get stuck
  // paused. Only cancel when something is speaking, and resume first.
  if (synth.speaking || synth.pending) synth.cancel();
  synth.resume();
  const utterance = new SpeechSynthesisUtterance(text);
  utterance.lang = language === 'ar' ? 'ar' : 'en-US';
  utterance.rate = 0.95;
  // Safari can drop an utterance that nothing refers to before it is spoken.
  activeUtterance = utterance;

  return new Promise<void>((resolve, reject) => {
    const voiceId = markVoiceStarted(speechDurationLimit(text));
    utterance.onend = () => { markVoiceFinished(voiceId); resolve(); };
    utterance.onerror = (event) => { markVoiceFinished(voiceId); reject(new Error(`Could not speak this sign (${event.error}).`)); };
    window.speechSynthesis.speak(utterance);
  });
}

function playSignVoice(player: SignVoicePlayer, sign: string, language: VoiceLanguage) {
  const assetKey = getVoiceAssetKey(sign, language);
  if (assetKey) return player.play(assetKey);
  player.stop();
  return speakWithDeviceVoice(translateSignLabel(sign, language), language);
}

function createSignVoicePlayer(): SignVoicePlayer {
  if (typeof window.Audio === 'undefined') throw new Error('Audio playback is not available in this browser.');
  const audio = new window.Audio();
  audio.preload = 'auto';
  audio.volume = 1;
  let pendingAsset: string | null = null;
  let disposed = false;
  let generation = 0;
  let isPlaying = false;
  let voiceId = 0;

  const playNext = (assetKey: string, playGeneration: number): Promise<void> => {
    if (disposed || playGeneration !== generation) return Promise.resolve();
    if (isPlaying) {
      pendingAsset = assetKey;
      return Promise.resolve();
    }

    isPlaying = true;
    voiceId = markVoiceStarted(8000);
    audio.src = `/sign-voices/${assetKey}.wav`;
    // Call play immediately. On iOS, waiting for fetch/decode first can lose
    // the tap gesture required to start audio in a Home Screen web app.
    return audio.play().then(() => undefined).catch((error: unknown) => {
      isPlaying = false;
      markVoiceFinished(voiceId);
      throw error;
    });
  };

  const finished = () => {
    isPlaying = false;
    markVoiceFinished(voiceId);
    if (!disposed) {
        const nextAsset = pendingAsset;
        pendingAsset = null;
        if (nextAsset) void playNext(nextAsset, generation);
    }
  };
  audio.addEventListener('ended', finished);
  // If the phone stops the clip early (paused or failed), 'ended' never comes: without this
  // the player would think it is still playing and queue every later word forever (no voice).
  audio.addEventListener('pause', () => { if (isPlaying && !audio.ended) finished(); });
  audio.addEventListener('error', () => { if (isPlaying) finished(); });

  return {
    play: (assetKey) => {
      const playGeneration = generation;
      return playNext(assetKey, playGeneration);
    },
    stop: () => {
      generation += 1;
      pendingAsset = null;
      isPlaying = false;
      audio.pause();
      audio.currentTime = 0;
    },
    isPlaying: () => isPlaying && !audio.paused,
    dispose: () => {
      disposed = true;
      generation += 1;
      pendingAsset = null;
      audio.pause();
      audio.removeAttribute('src');
    },
  };
}

type RecognitionResponse = {
  hand_count: number;
  sign: string;
  confidence: number;
  mode: RecognitionMode;
  error?: string;
};

const expoHost = Constants.expoConfig?.hostUri?.split(':')[0];
const DEFAULT_SERVER_URL =
  process.env.EXPO_PUBLIC_MEDIAPIPE_URL ??
  (expoHost ? `http://${expoHost}:5001` : 'http://localhost:5001');
export default function SignToSpeechScreen() {
  const router = useRouter();
  const isFocused = useIsFocused();
  const cameraRef = useRef<CameraView>(null);
  const cameraFrameRef = useRef<HTMLElement | null>(null);
  const [permission, requestPermission] = useCameraPermissions();
  const [cameraSource, setCameraSourceState] = useState<CameraSource>(loadCameraSource);
  const [piStreamUrl, setPiStreamUrlState] = useState(loadPiStreamUrl);
  const requestInFlight = useRef(false);
  const retryAfter = useRef(0);
  const permissionRequestStarted = useRef(false);
  const [serverUrl, setServerUrl] = useState(DEFAULT_SERVER_URL);
  const [cameraReady, setCameraReady] = useState(false);
  const [isDetecting, setIsDetecting] = useState(false);
  const [recognitionReady, setRecognitionReady] = useState(false);
  const [mode, setMode] = useState<RecognitionMode>('words');
  const [voiceLanguage, setVoiceLanguage] = useState<VoiceLanguage>('en');
  const [voiceEnabled, setVoiceEnabled] = useState(false);
  const [voiceStatus, setVoiceStatus] = useState('Tap Enable voice to hear signs.');
  const spokenSign = useRef<string | null>(null);
  const voicePlayer = useRef<SignVoicePlayer | null>(null);
  const [handCount, setHandCount] = useState<number | null>(null);
  const [prediction, setPrediction] = useState<string | null>(null);
  const [confidence, setConfidence] = useState<number | null>(null);
  const [error, setError] = useState('');
  // Sentence: every sure word is added (like the teammate's test page); tap a word to remove it.
  const [sentence, setSentence] = useState<string[]>([]);
  const lastWordResultId = useRef(0);
  // Corrected sentence (ported from the teammate's asl_sentence.py).
  const [gender, setGender] = useState<Gender>('m');
  const ruleSentence = useMemo(() => buildSentence(sentence, gender), [sentence, gender]);
  const shownSentence = ruleSentence;

  const usesPiCamera = Platform.OS === 'web' && cameraSource === 'pi';
  const securePiStreamUrl = isAllowedPiStreamUrl(piStreamUrl.trim()) ? piStreamUrl.trim() : '';

  const changeCameraSource = (source: CameraSource) => {
    setCameraSourceState(source);
    saveCameraSource(source);
    setCameraReady(false);
    setIsDetecting(source === 'mobile' && permission?.granted === true);
    setHandCount(null);
    setPrediction(null);
    setConfidence(null);
    setError('');
  };

  const changeMode = (nextMode: RecognitionMode) => {
    setMode(nextMode);
    setHandCount(null);
    setPrediction(null);
    setConfidence(null);
    setError('');
    spokenSign.current = null;
  };

  const changePiStreamUrl = (url: string) => {
    setPiStreamUrlState(url);
    savePiStreamUrl(url);
    setCameraReady(false);
    setIsDetecting(false);
    setError('');
  };

  const speakSentence = (language: VoiceLanguage) => {
    if (!sentence.length) return;
    voicePlayer.current?.stop();
    const text = language === 'ar' ? shownSentence.arabic : shownSentence.english;
    setError('');
    setVoiceStatus(`Speaking: ${text}`);
    // Called straight from the tap so iPhone allows the voice to start.
    void speakWithDeviceVoice(text, language)
      .then(() => setVoiceStatus(`Spoke: ${text}`))
      .catch((speechError) => setError(speechError instanceof Error ? speechError.message : 'Could not speak the sentence.'));
  };

  const speakFromTap = (language: VoiceLanguage) => {
    const selectedSign = handCount && prediction ? prediction : null;
    try {
      const player = voicePlayer.current ?? createSignVoicePlayer();
      voicePlayer.current = player;
      if (selectedSign) spokenSign.current = `${language}:${selectedSign}`;
      setVoiceEnabled(true);
      setError('');
      setVoiceStatus('Loading voice…');
      const playback = selectedSign
        ? playSignVoice(player, selectedSign, language)
        : player.play(`${language}/ready`);
      void playback.then(() => {
        setVoiceStatus(selectedSign ? `Speaking: ${translateSignLabel(selectedSign, language)}` : 'Voice is working.');
      }).catch((audioError) => {
        setVoiceEnabled(false);
        setVoiceStatus('Tap Enable voice to hear signs.');
        setError(audioError instanceof Error ? audioError.message : 'Could not play the voice audio.');
      });
    } catch (speechError) {
      setError(speechError instanceof Error ? speechError.message : 'Could not enable voice output.');
    }
  };

  useEffect(() => {
    // A new sign started or the last word was cleared: let the next word be spoken even if it is the same word again.
    if (mode === 'words' && (prediction === 'Signing…' || prediction === 'No Hand')) spokenSign.current = null;
    if (Platform.OS !== 'web' || !voiceEnabled || !recognitionReady || !prediction || prediction === 'No Hand' || prediction === 'Signing…' || prediction === 'Hold letter…' || prediction === 'Not sure' || confidence === null || confidence <= 0) return;
    const timer = window.setTimeout(() => {
      if (spokenSign.current === `${voiceLanguage}:${prediction}`) return;
      spokenSign.current = `${voiceLanguage}:${prediction}`;
      const player = voicePlayer.current;
      if (!player) return;
      void playSignVoice(player, prediction, voiceLanguage).then(() => {
        setVoiceStatus(`Speaking: ${translateSignLabel(prediction, voiceLanguage)}`);
      }).catch((audioError) => {
        setError(audioError instanceof Error ? audioError.message : 'Could not play the recognized sign.');
      });
    }, mode === 'words' ? 0 : 600); // a word is already final; letters/numbers wait for a steady answer
    return () => window.clearTimeout(timer);
  }, [confidence, handCount, mode, prediction, recognitionReady, voiceEnabled, voiceLanguage]);

  useEffect(() => () => {
    voicePlayer.current?.dispose();
    voicePlayer.current = null;
  }, []);

  useEffect(() => {
    if ((Platform.OS === 'web' && cameraSource === 'pi') || !permission || permission.granted || permissionRequestStarted.current) return;
    permissionRequestStarted.current = true;
    void requestPermission().then(async (result) => {
      if (result.granted) return;
      // On web, expo-camera hides why the camera failed (for example "device in use"): find out and show it.
      const reason = Platform.OS === 'web' ? await explainCameraFailure() : '';
      setError(reason || 'Camera access is needed to recognize signs.');
    }).catch(() => {
      setError('Could not request camera access. Check the app permissions in your phone settings.');
    });
  }, [cameraSource, permission, requestPermission]);

  useEffect(() => {
    if (!isFocused || !cameraReady || !isDetecting) return;

    let mounted = true;
    if (Platform.OS === 'web') {
      let timer: ReturnType<typeof setInterval> | undefined;
      let recognizer: SignRecognizer | null = null;
      const optimizedVideos = new WeakSet<HTMLVideoElement>();

      const detectLocally = () => {
        const activeRecognizer = recognizer;
        if (requestInFlight.current || !activeRecognizer) return;
        const cameraElement = cameraFrameRef.current;
        const frame = cameraElement?.querySelector('video, img') as HTMLVideoElement | HTMLImageElement | null | undefined;
        if (!frame) return;
        const video = frame instanceof HTMLVideoElement ? frame : null;
        const image = frame instanceof HTMLImageElement ? frame : null;
        if (video && video.readyState < HTMLMediaElement.HAVE_CURRENT_DATA) return;
        if (image && (!image.complete || image.naturalWidth === 0)) return;
        if (!video && !image) return;
        if (video && !optimizedVideos.has(video)) {
          optimizedVideos.add(video);
          const track = (video.srcObject as MediaStream | null)?.getVideoTracks()[0];
          void track?.applyConstraints({
            width: { ideal: 640 },
            height: { ideal: 480 },
            frameRate: { max: 20 },
          }).catch(() => undefined);
        }

        requestInFlight.current = true;
        try {
          const result = activeRecognizer.predict(frame, mode);
          if (mounted && mode === 'words' && result.result_id && result.result_id !== lastWordResultId.current) {
            lastWordResultId.current = result.result_id;
            const word = result.sign;
            if (word && word !== 'Not sure') setSentence((current) => [...current, word]);
          }
          if (mounted) {
            setHandCount(result.hand_count);
            setPrediction(result.sign);
            setConfidence(result.confidence);
            setError(result.error ?? '');
          }
        } catch (detectionError) {
          if (mounted) {
            setError(detectionError instanceof Error ? detectionError.message : 'On-device sign recognition failed.');
            setIsDetecting(false);
          }
        } finally {
          requestInFlight.current = false;
        }
      };

      const loadRecognizer = async () => {
        try {
          recognizer = await createSignRecognizer(mode);
          lastWordResultId.current = 0;
          if (!mounted) {
            recognizer.close();
            recognizer = null;
            return;
          }
          setError('');
          setRecognitionReady(true);
          timer = setInterval(detectLocally, 100);
          detectLocally();
        } catch (recognizerError) {
          if (mounted) {
            setRecognitionReady(false);
            setError(recognizerError instanceof Error ? recognizerError.message : 'Could not load MediaPipe on this device.');
            setIsDetecting(false);
          }
        }
      };

      void loadRecognizer();
      return () => {
        mounted = false;
        if (timer) clearInterval(timer);
        recognizer?.close();
        requestInFlight.current = false;
      };
    }

    const detectHand = async () => {
      if (requestInFlight.current || !cameraRef.current) return;
      requestInFlight.current = true;

      try {
        const photo = await cameraRef.current.takePictureAsync({
          quality: 0.4,
          base64: true,
          shutterSound: false,
        });
        if (!photo?.base64) throw new Error('Could not read a camera frame.');

        const response = await fetch(`${serverUrl.replace(/\/$/, '')}/predict`, {
          method: 'POST',
          headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({ image: photo.base64, mode }),
        });
        const result = (await response.json()) as RecognitionResponse;
        if (!response.ok) throw new Error(result.error ?? 'Sign recognition request failed.');

        if (mounted) {
          setHandCount(result.hand_count);
          setPrediction(result.sign);
          setConfidence(result.confidence);
          setError('');
          retryAfter.current = 0;
        }
      } catch (detectionError) {
        const message = detectionError instanceof Error ? detectionError.message : '';
        if (mounted) {
          setError(
            /fetch failed|network request failed|failed to fetch/i.test(message)
              ? `Cannot reach ${serverUrl}. Start mediapipe_server.py on your computer and make sure your phone and computer are on the same Wi-Fi.`
              : message || 'Could not connect to the MediaPipe server.',
          );
          setIsDetecting(false);
        }
      } finally {
        requestInFlight.current = false;
      }
    };

    const timer = setInterval(() => {
      if (Date.now() >= retryAfter.current) void detectHand();
    }, 300);
    void detectHand();
    return () => {
      mounted = false;
      clearInterval(timer);
    };
  }, [cameraReady, isDetecting, isFocused, serverUrl, mode]);

  return (
    <ScrollView contentContainerStyle={styles.container} showsVerticalScrollIndicator={false}>
      <View style={styles.header}>
        <Pressable accessibilityRole="button" accessibilityLabel="Go back" onPress={() => router.back()} style={styles.backButton}>
          <Text style={styles.backIcon}>‹</Text>
        </Pressable>
        <Text style={styles.headerTitle}>Sign to Speech</Text>
        <View style={styles.headerSpacer} />
        <View style={styles.modePill}>
          <Text style={styles.modePillText}>{mode === 'words' ? 'Words' : mode === 'letters' ? 'Letters' : 'Numbers'}</Text>
          <Text style={styles.modePillArrow}>⌄</Text>
        </View>
      </View>

      <Text style={styles.description}>
        Show a sign to the camera. Recognition starts automatically.
      </Text>

      {Platform.OS === 'web' ? (
        <CameraSourcePicker
          source={cameraSource}
          onSourceChange={changeCameraSource}
          streamUrl={piStreamUrl}
          onStreamUrlChange={changePiStreamUrl}
        />
      ) : null}

      {(usesPiCamera ? Boolean(securePiStreamUrl) : permission?.granted && isFocused) ? (
        <View ref={(instance) => { cameraFrameRef.current = instance as unknown as HTMLElement | null; }} style={styles.cameraFrame}>
          {usesPiCamera ? (
            <PiCameraStream
              url={securePiStreamUrl}
              onLoad={() => {
                setCameraReady(true);
                setIsDetecting(true);
                setError('');
              }}
              onError={() => {
                setCameraReady(false);
                setIsDetecting(false);
                setError('Could not load the Raspberry Pi stream. Check that the server is running and the URL is correct.');
              }}
            />
          ) : (
            <CameraView
              ref={cameraRef}
              style={StyleSheet.absoluteFill}
              facing="front"
              mirror
              onCameraReady={() => {
                setCameraReady(true);
                setIsDetecting(true);
                setError('');
              }}
              onMountError={(event) => {
                setCameraReady(false);
                setIsDetecting(false);
                setError(cameraErrorMessage(event));
              }}
            />
          )}
          <View pointerEvents="none" style={styles.cameraCorners}>
            <View style={[styles.corner, styles.cornerTopLeft]} />
            <View style={[styles.corner, styles.cornerTopRight]} />
            <View style={[styles.corner, styles.cornerBottomLeft]} />
            <View style={[styles.corner, styles.cornerBottomRight]} />
          </View>
          <View style={styles.cameraStatus}>
            {isDetecting ? <ActivityIndicator color="#FFFFFF" size="small" /> : null}
            <Text style={styles.cameraStatusText}>
              {isDetecting ? (recognitionReady ? 'Looking for a hand…' : 'Loading sign recognition…') : 'Center your hand in the frame'}
            </Text>
          </View>
        </View>
      ) : (
        <View style={styles.cameraPlaceholder}>
          <View style={styles.placeholderIconCircle}><Text style={styles.placeholderIcon}>▣</Text></View>
          <Text style={styles.cameraTitle}>{usesPiCamera ? 'Pi camera stream needed' : permission ? 'Camera access needed' : 'Opening camera…'}</Text>
          <Text style={styles.cameraDescription}>
            {usesPiCamera
              ? 'Paste the Raspberry Pi stream URL above. Local HTTP works only on the same Wi-Fi.'
              : `Allow camera access so SignBridge can recognize ${mode === 'words' ? 'words' : mode}.`}
          </Text>
          {!usesPiCamera && !permission?.granted ? (
            <Pressable
              style={styles.allowButton}
              onPress={() => {
                void requestPermission().then(async (result) => {
                  if (result.granted) { setError(''); return; }
                  const reason = Platform.OS === 'web' ? await explainCameraFailure() : '';
                  setError(reason || 'Camera access is needed to recognize signs.');
                });
              }}
            >
              <Text style={styles.buttonText}>Allow camera</Text>
            </Pressable>
          ) : null}
        </View>
      )}

      <View style={styles.resultCard}>
        <View style={styles.resultTopline}>
          <View style={styles.resultStatusIcon}>
            <Text style={styles.resultCheck}>{prediction ? '✓' : '·'}</Text>
          </View>
          <Text style={styles.resultLabel}>
            {prediction && prediction !== 'No Hand' && prediction !== 'Signing…' ? `Recognized ${mode === 'words' ? 'Word' : mode === 'letters' ? 'Letter' : 'Number'}` : `${mode === 'words' ? 'Word' : mode === 'letters' ? 'Letter' : 'Number'} Recognition`}
          </Text>
          {isDetecting ? <ActivityIndicator color="#0A7656" size="small" /> : null}
        </View>
        <Text style={styles.resultText}>
          {prediction && prediction !== 'No Hand' && prediction !== 'Signing…'
            ? translateSignLabel(prediction, voiceLanguage)
            : prediction === 'Signing…'
              ? 'Signing…'
            : isDetecting
              ? recognitionReady ? 'Waiting for a hand…' : 'Loading sign recognition…'
              : 'Opening camera…'}
        </Text>
        {handCount !== null && handCount > 0 ? (
          <Text style={styles.confidence}>
            {handCount} {handCount === 1 ? 'hand' : 'hands'} detected
            {confidence !== null ? ` · Confidence: ${confidence}%` : ''}
          </Text>
        ) : (
          <Text style={styles.confidence}>Show a clear sign inside the camera frame</Text>
        )}
      </View>

      {mode === 'words' ? (
        <View style={styles.sentenceCard}>
          <Text style={styles.sectionLabel}>Sentence</Text>
          <Text style={styles.helperText}>Every recognized word is added here and turned into a corrected sentence. Tap a word to remove it.</Text>
          {sentence.length ? (
            <>
              <View style={styles.chips}>
                {sentence.map((word, index) => (
                  <Pressable
                    key={`${index}-${word}`}
                    accessibilityRole="button"
                    accessibilityLabel={`Remove ${translateSignLabel(word, 'en')}`}
                    style={styles.chip}
                    onPress={() => setSentence((current) => current.filter((_, i) => i !== index))}>
                    <Text style={styles.chipText}>{translateSignLabel(word, 'en')} ✕</Text>
                  </Pressable>
                ))}
              </View>
              <Text style={styles.sentenceArabic}>{shownSentence.arabic}</Text>
              <Text style={styles.sentenceEnglish}>{shownSentence.english}</Text>
            </>
          ) : (
            <Text style={styles.sentenceEmpty}>No words yet</Text>
          )}
          <View style={styles.sentenceOptions}>
            <Text style={styles.helperText}>Speaker:</Text>
            {(['m', 'f'] as const).map((item) => (
              <Pressable
                key={item}
                accessibilityRole="button"
                style={[styles.optionPill, gender === item && styles.optionPillActive]}
                onPress={() => setGender(item)}>
                <Text style={[styles.optionPillText, gender === item && styles.optionPillTextActive]}>
                  {item === 'm' ? 'Male' : 'Female'}
                </Text>
              </Pressable>
            ))}
          </View>
          <View style={styles.sentenceButtons}>
            <Pressable style={[styles.sentenceButton, styles.sentenceButtonMain]} disabled={!sentence.length} onPress={() => speakSentence('ar')}>
              <Text style={[styles.sentenceButtonText, styles.sentenceButtonTextMain]}>🔊 Speak Arabic</Text>
            </Pressable>
            <Pressable style={styles.sentenceButton} disabled={!sentence.length} onPress={() => speakSentence('en')}>
              <Text style={styles.sentenceButtonText}>🔊 Speak English</Text>
            </Pressable>
            <Pressable style={styles.sentenceButton} disabled={!sentence.length} onPress={() => setSentence([])}>
              <Text style={styles.sentenceButtonText}>Clear</Text>
            </Pressable>
          </View>
        </View>
      ) : null}

      <Text style={styles.sectionLabel}>Recognition mode</Text>
      <View style={styles.modeToggle}>
        {(['words', 'letters', 'numbers'] as const).map((item) => (
          <Pressable key={item} accessibilityRole="button" accessibilityState={{ selected: mode === item }} style={[styles.modeButton, mode === item && styles.modeButtonActive]} onPress={() => changeMode(item)}>
            <Text style={[styles.modeButtonText, mode === item && styles.modeButtonTextActive]}>{item === 'words' ? 'Words' : item === 'letters' ? 'Letters' : 'Numbers'}</Text>
          </Pressable>
        ))}
      </View>

      {Platform.OS === 'web' ? (
        <>
          <View style={styles.voiceHeading}>
            <Text style={styles.sectionLabel}>Voice language</Text>
            <Pressable
              accessibilityRole="button"
              accessibilityState={{ selected: voiceEnabled }}
              style={[styles.voiceButton, voiceEnabled && styles.voiceButtonActive]}
              onPress={() => {
                if (voiceEnabled) {
                  voicePlayer.current?.stop();
                  setVoiceEnabled(false);
                  return;
                }
                speakFromTap(voiceLanguage);
              }}
            >
              <Text style={styles.voiceButtonText}>{voiceEnabled ? '🔊 Voice on' : '🔈 Enable voice'}</Text>
            </Pressable>
          </View>
          <Text style={styles.voiceStatus}>{voiceStatus}</Text>
          <View style={styles.modeToggle}>
            <Pressable
              accessibilityRole="button"
              accessibilityState={{ selected: voiceLanguage === 'en' }}
              style={[styles.modeButton, voiceLanguage === 'en' && styles.modeButtonActive]}
              onPress={() => {
                setVoiceLanguage('en');
                if (voiceEnabled) speakFromTap('en');
              }}
            >
              <Text style={[styles.modeButtonText, voiceLanguage === 'en' && styles.modeButtonTextActive]}>English</Text>
            </Pressable>
            <Pressable
              accessibilityRole="button"
              accessibilityState={{ selected: voiceLanguage === 'ar' }}
              style={[styles.modeButton, voiceLanguage === 'ar' && styles.modeButtonActive]}
              onPress={() => {
                setVoiceLanguage('ar');
                if (voiceEnabled) speakFromTap('ar');
              }}
            >
              <Text style={[styles.modeButtonText, voiceLanguage === 'ar' && styles.modeButtonTextActive]}>العربية</Text>
            </Pressable>
          </View>
        </>
      ) : null}

      <View style={styles.connectionCard}>
        <Text style={styles.sectionLabel}>{Platform.OS === 'web' ? 'MediaPipe model' : 'MediaPipe server URL'}</Text>
        {Platform.OS === 'web' ? (
          <TextInput
            editable={false}
            style={styles.serverInput}
            value="Runs on this device"
          />
        ) : (
          <TextInput
            autoCapitalize="none"
            autoCorrect={false}
            keyboardType="url"
            onChangeText={setServerUrl}
            placeholder="http://192.168.1.12:5001"
            placeholderTextColor="#87958C"
            style={styles.serverInput}
            value={serverUrl}
          />
        )}
        <Text style={styles.helperText}>
          {Platform.OS === 'web'
            ? 'Signs are recognized on your phone. No server or Wi-Fi setup is needed.'
            : 'Use your computer’s Wi-Fi address. Keep both devices on the same Wi-Fi.'}
        </Text>
      </View>

      {error && (usesPiCamera || permission?.granted) ? (
        <Pressable
          style={styles.retryButton}
          onPress={() => {
            retryAfter.current = 0;
            setError('');
            setHandCount(null);
            setPrediction(null);
            setConfidence(null);
            setIsDetecting(true);
          }}
        >
          <Text style={styles.retryButtonText}>{Platform.OS === 'web' ? 'Retry recognition' : 'Retry connection'}</Text>
        </Pressable>
      ) : null}

      {!!error && <Text style={styles.error}>{error}</Text>}
    </ScrollView>
  );
}

const styles = StyleSheet.create({
  container: { flexGrow: 1, backgroundColor: '#FBF8EF', paddingHorizontal: 20, paddingTop: 58, paddingBottom: 36 },
  header: { minHeight: 48, flexDirection: 'row', alignItems: 'center', backgroundColor: '#064B3B', borderRadius: 18, paddingHorizontal: 10, paddingVertical: 8, marginBottom: 14 },
  backButton: { width: 36, height: 34, alignItems: 'center', justifyContent: 'center' },
  backIcon: { color: '#FFFFFF', fontSize: 32, lineHeight: 34, fontWeight: '300' },
  headerTitle: { color: '#FFFFFF', fontSize: 17, fontWeight: '700', marginLeft: 5 },
  headerSpacer: { flex: 1 },
  modePill: { flexDirection: 'row', alignItems: 'center', backgroundColor: '#0F8F68', borderRadius: 20, paddingHorizontal: 12, paddingVertical: 8 },
  modePillText: { color: '#FFFFFF', fontSize: 13, fontWeight: '700' },
  modePillArrow: { color: '#FFFFFF', fontSize: 15, marginLeft: 7, marginTop: -3 },
  description: { color: '#56665D', fontSize: 14, lineHeight: 20, marginBottom: 16 },
  cameraFrame: { backgroundColor: '#5A625D', borderRadius: 26, height: 320, overflow: 'hidden', marginBottom: 14 },
  cameraCorners: { position: 'absolute', top: 18, left: 18, right: 18, bottom: 18 },
  corner: { position: 'absolute', width: 28, height: 28, borderColor: '#FFFFFF', opacity: 0.95 },
  cornerTopLeft: { top: 0, left: 0, borderTopWidth: 3, borderLeftWidth: 3, borderTopLeftRadius: 12 },
  cornerTopRight: { top: 0, right: 0, borderTopWidth: 3, borderRightWidth: 3, borderTopRightRadius: 12 },
  cornerBottomLeft: { bottom: 0, left: 0, borderBottomWidth: 3, borderLeftWidth: 3, borderBottomLeftRadius: 12 },
  cornerBottomRight: { bottom: 0, right: 0, borderBottomWidth: 3, borderRightWidth: 3, borderBottomRightRadius: 12 },
  cameraStatus: { position: 'absolute', bottom: 14, left: 14, right: 14, flexDirection: 'row', alignItems: 'center', justifyContent: 'center', backgroundColor: 'rgba(5, 55, 43, 0.78)', borderRadius: 20, paddingHorizontal: 12, paddingVertical: 9, gap: 8 },
  cameraStatusText: { color: '#FFFFFF', fontSize: 12, fontWeight: '600' },
  cameraPlaceholder: { height: 320, alignItems: 'center', justifyContent: 'center', backgroundColor: '#E7F0E2', borderRadius: 26, padding: 24, marginBottom: 14 },
  placeholderIconCircle: { width: 68, height: 68, borderRadius: 34, alignItems: 'center', justifyContent: 'center', backgroundColor: '#D1E9D0', marginBottom: 12 },
  placeholderIcon: { color: '#064B3B', fontSize: 32 },
  cameraTitle: { color: '#132922', fontSize: 17, fontWeight: '700', marginBottom: 6 },
  cameraDescription: { color: '#69776F', textAlign: 'center', lineHeight: 20, marginBottom: 14 },
  allowButton: { backgroundColor: '#064B3B', borderRadius: 24, paddingHorizontal: 22, paddingVertical: 11 },
  resultCard: { backgroundColor: '#E5F0E1', borderRadius: 24, padding: 18, marginBottom: 16 },
  resultTopline: { flexDirection: 'row', alignItems: 'center', marginBottom: 8 },
  resultStatusIcon: { width: 27, height: 27, borderRadius: 14, backgroundColor: '#16A36C', alignItems: 'center', justifyContent: 'center', marginRight: 9 },
  resultCheck: { color: '#FFFFFF', fontSize: 17, fontWeight: '800' },
  resultLabel: { color: '#28483A', fontSize: 13, fontWeight: '700', flex: 1 },
  resultText: { color: '#132922', fontSize: 27, lineHeight: 34, fontWeight: '800', textAlign: 'center', marginTop: 4 },
  confidence: { color: '#4D6357', fontSize: 13, textAlign: 'center', marginTop: 3 },
  sectionLabel: { color: '#29483B', fontSize: 13, fontWeight: '700', marginBottom: 8 },
  modeToggle: { flexDirection: 'row', backgroundColor: '#E9E6D9', borderRadius: 15, padding: 4, marginBottom: 14 },
  voiceHeading: { flexDirection: 'row', alignItems: 'center', justifyContent: 'space-between', marginBottom: 8 },
  voiceButton: { backgroundColor: '#E9E6D9', borderRadius: 13, paddingHorizontal: 13, paddingVertical: 8 },
  voiceButtonActive: { backgroundColor: '#D4EBDD' },
  voiceButtonText: { color: '#0B684F', fontSize: 12, fontWeight: '700' },
  voiceStatus: { color: '#69776F', fontSize: 12, lineHeight: 18, marginTop: -3, marginBottom: 9 },
  modeButton: { flex: 1, alignItems: 'center', borderRadius: 12, paddingVertical: 11 },
  modeButtonActive: { backgroundColor: '#0B684F' },
  modeButtonText: { color: '#526159', fontWeight: '700', fontSize: 14 },
  modeButtonTextActive: { color: '#FFFFFF' },
  actionButton: { backgroundColor: '#064B3B', borderRadius: 28, padding: 16, alignItems: 'center', marginBottom: 16 },
  stopButton: { backgroundColor: '#79524A' },
  buttonText: { color: '#FFFFFF', fontWeight: '700', fontSize: 15 },
  connectionCard: { backgroundColor: '#FFFDF8', borderColor: '#ECE8DA', borderWidth: 1, borderRadius: 18, padding: 14 },
  serverInput: { backgroundColor: '#FFFFFF', borderWidth: 1, borderColor: '#E1E2D8', borderRadius: 12, paddingHorizontal: 12, paddingVertical: 10, color: '#132922', fontSize: 14 },
  helperText: { color: '#78847C', fontSize: 11, lineHeight: 16, marginTop: 6 },
  retryButton: { alignSelf: 'center', backgroundColor: '#064B3B', borderRadius: 22, paddingHorizontal: 20, paddingVertical: 11, marginTop: 14 },
  retryButtonText: { color: '#FFFFFF', fontSize: 14, fontWeight: '700' },
  error: { color: '#B42318', fontSize: 13, lineHeight: 19, marginTop: 12 },
  sentenceCard: { backgroundColor: '#FFFDF8', borderColor: '#ECE8DA', borderWidth: 1, borderRadius: 24, padding: 18, marginBottom: 16 },
  chips: { flexDirection: 'row', flexWrap: 'wrap', gap: 8, marginTop: 10 },
  chip: { backgroundColor: '#D4EBDD', borderRadius: 16, paddingHorizontal: 12, paddingVertical: 7 },
  chipText: { color: '#0B684F', fontSize: 14, fontWeight: '700' },
  sentenceArabic: { color: '#132922', fontSize: 24, lineHeight: 34, fontWeight: '700', textAlign: 'right', writingDirection: 'rtl', marginTop: 10 },
  sentenceEnglish: { color: '#3D5249', fontSize: 16, lineHeight: 22, fontWeight: '600', marginTop: 4 },
  sentenceOptions: { flexDirection: 'row', flexWrap: 'wrap', alignItems: 'center', gap: 8, marginTop: 12 },
  optionPill: { backgroundColor: '#E9E6D9', borderRadius: 14, paddingHorizontal: 12, paddingVertical: 7 },
  optionPillActive: { backgroundColor: '#0B684F' },
  optionPillText: { color: '#0B684F', fontSize: 13, fontWeight: '700' },
  optionPillTextActive: { color: '#FFFFFF' },
  sentenceEmpty: { color: '#78847C', fontSize: 14, marginTop: 10 },
  sentenceButtons: { flexDirection: 'row', flexWrap: 'wrap', gap: 8, marginTop: 14 },
  sentenceButton: { backgroundColor: '#E9E6D9', borderRadius: 14, paddingHorizontal: 14, paddingVertical: 10 },
  sentenceButtonMain: { backgroundColor: '#064B3B' },
  sentenceButtonText: { color: '#0B684F', fontSize: 13, fontWeight: '700' },
  sentenceButtonTextMain: { color: '#FFFFFF' },
});
