/**
 * sentence-builder.ts - turns the recognized ASL words into one corrected sentence
 * in Egyptian Arabic + English.
 *
 * Ported from the teammate's asl-to-arabic repo (asl/server/asl_sentence.py).
 * Rule-based on purpose: the vocabulary is small, so fixed rules are instant, offline and
 * never invent words the person did not sign. ASL often puts the question word last
 * ("HOSPITAL WHERE?"), so both orders are understood.
 *
 *   buildSentence(['i', 'need', 'medicine'])          -> أنا محتاج دواء / I need medicine.
 *   buildSentence(['hospital', 'where'])              -> فين المستشفى؟ / Where is the hospital?
 *   buildSentence(['hello', 'me', { english: 'NOUR', arabic: 'نور' }], 'f') -> أهلاً، أنا نور / Hello, I'm Nour.
 */
import { aslWordVocabulary } from './asl-word-vocabulary';

export type Gender = 'm' | 'f';
/** A recognized sign ("need"), or a spelled name / word from letters mode. */
export type SentenceItem = string | { english: string; arabic: string };

export type BuiltSentence = {
  arabic: string;
  english: string;
  /** Which rule built each part ("need", "where", "word", ...). */
  parts: string[];
  /** True when no rule matched and the words were only put side by side. */
  wordByWord: boolean;
};

type Token = { kind: 'sign'; gloss: string } | { kind: 'name'; english: string; arabic: string };

const SELF = new Set(['i', 'me']);

// Things you can need/want or ask "where" about: [Arabic, English, Arabic with "the", English with "the"].
const THINGS: Record<string, [string, string, string, string]> = {
  medicine: ['دواء', 'medicine', 'الدواء', 'the medicine'],
  hospital: ['مستشفى', 'a hospital', 'المستشفى', 'the hospital'],
  // Words the app knows on top of the teammate's 14:
  doctor: ['دكتور', 'a doctor', 'الدكتور', 'the doctor'],
  water: ['مية', 'water', 'المية', 'the water'],
  food: ['أكل', 'food', 'الأكل', 'the food'],
  bathroom: ['الحمام', 'the bathroom', 'الحمام', 'the bathroom'],
  toilet: ['الحمام', 'the toilet', 'الحمام', 'the toilet'],
  home: ['البيت', 'home', 'البيت', 'home'],
};

// "I + feeling" -> أنا جعان / I'm hungry. [male, female, English]
const FEELINGS: Record<string, [string, string, string]> = {
  hungry: ['جعان', 'جعانة', "I'm hungry"],
  sorry: ['آسف', 'آسفة', "I'm sorry"],
  thirsty: ['عطشان', 'عطشانة', "I'm thirsty"],
  tired: ['تعبان', 'تعبانة', "I'm tired"],
  sick: ['تعبان', 'تعبانة', "I'm sick"],
  fine: ['كويس', 'كويسة', "I'm fine"],
};

// A sign on its own.
const SINGLE: Record<string, [string, string]> = {
  hello: ['أهلاً', 'Hello'],
  'i love you': ['بحبك', 'Love you'],
  ok: ['تمام', 'OK'],
  no: ['لا', 'No'],
  yes: ['أيوه', 'Yes'],
  stop: ['قف', 'Stop'],
  enough: ['كفاية', "That's enough"],
  help: ['ساعدني من فضلك', 'Please help me'],
  medicine: ['دواء', 'Medicine'],
  hospital: ['مستشفى', 'Hospital'],
  where: ['فين؟', 'Where?'],
  need: ['محتاج', 'I need'],
  want: ['عاوز', 'I want'],
  please: ['من فضلك', 'Please'],
  'thank you': ['شكراً', 'Thank you'],
  wait: ['استنى', 'Wait'],
  pain: ['عندي ألم', "I'm in pain"],
  hurt: ['عندي ألم', "It hurts"],
  headache: ['عندي صداع', 'I have a headache'],
  emergency: ['طوارئ!', 'Emergency!'],
};

const g = (male: string, female: string, gender: Gender) => (gender === 'f' ? female : male);

function normalize(items: SentenceItem[]): Token[] {
  const out: Token[] = [];
  for (const item of items) {
    const tok: Token = typeof item === 'string'
      ? { kind: 'sign', gloss: item.toLowerCase().trim() }
      : { kind: 'name', english: String(item.english ?? ''), arabic: String(item.arabic ?? '') };
    if (tok.kind === 'sign' && !tok.gloss) continue;
    const last = out[out.length - 1];
    // The same sign twice in a row counts once.
    if (last && JSON.stringify(last) === JSON.stringify(tok)) continue;
    out.push(tok);
  }
  return out;
}

const titleCase = (s: string) => s.toLowerCase().replace(/\b\w/g, (c) => c.toUpperCase());

export function buildSentence(items: SentenceItem[], gender: Gender = 'm'): BuiltSentence {
  const t = normalize(items);
  const isSign = (i: number, ...glosses: string[]) => {
    const tok = t[i];
    return tok?.kind === 'sign' && glosses.includes(tok.gloss);
  };
  const isName = (i: number) => t[i]?.kind === 'name';
  const gloss = (i: number) => (t[i] as { gloss: string }).gloss;
  const thingKeys = Object.keys(THINGS);

  const ar: string[] = [];
  const en: string[] = [];
  const how: string[] = [];
  let i = 0;

  while (i < t.length) {
    const start = i;
    const self = isSign(i, ...SELF);
    const j = self ? i + 1 : i;

    // (I) (NO/NOT) NEED|WANT + thing / help
    const neg = isSign(j, 'no', 'not') && isSign(j + 1, 'need', 'want');
    if (neg || isSign(j, 'need', 'want')) {
      const verbIndex = neg ? j + 1 : j;
      const isWant = gloss(verbIndex) === 'want';
      const verbAr = isWant ? g('عاوز', 'عاوزة', gender) : g('محتاج', 'محتاجة', gender);
      const verbEn = isWant ? 'want' : 'need';
      let k = verbIndex + 1;
      let aObj = '';
      let eObj = '';
      if (isSign(k, ...thingKeys) || isSign(k, 'help')) {
        const obj = gloss(k);
        if (obj === 'help') [aObj, eObj] = ['مساعدة', 'help'];
        else if (obj === 'hospital') [aObj, eObj] = ['أروح المستشفى', 'to go to the hospital'];
        else if (obj === 'home') [aObj, eObj] = ['أروح البيت', 'to go home'];
        else if (obj === 'bathroom' || obj === 'toilet') [aObj, eObj] = ['أدخل الحمام', 'to go to the bathroom'];
        else [aObj, eObj] = [THINGS[obj][0], THINGS[obj][1]];
        k += 1;
      }
      if (neg) {
        ar.push(`أنا مش ${verbAr} ${aObj}`.trim());
        en.push(eObj ? `I don't ${verbEn} ${eObj}` : `I don't ${verbEn} it`);
      } else {
        ar.push(`أنا ${verbAr} ${aObj}`.trim());
        en.push(`I ${verbEn} ${eObj}`.trim());
      }
      how.push(verbEn);
      i = k;
      continue;
    }

    // (I) HUNGRY / SORRY / THIRSTY / TIRED ...
    if (t[j]?.kind === 'sign' && FEELINGS[gloss(j)]) {
      const [m, f, e] = FEELINGS[gloss(j)];
      ar.push(`أنا ${g(m, f, gender)}`);
      en.push(e);
      how.push('feeling');
      i = j + 1;
      continue;
    }

    // (I) NOT UNDERSTAND
    if (isSign(j, 'not') && isSign(j + 1, 'understand')) {
      ar.push(`أنا مش ${g('فاهم', 'فاهمة', gender)}`);
      en.push("I don't understand");
      how.push('understand');
      i = j + 2;
      continue;
    }

    // I + HELP -> help me
    if (self && isSign(j, 'help')) {
      ar.push('ساعدني من فضلك');
      en.push('Please help me');
      how.push('help');
      i = j + 1;
      continue;
    }

    // I + NAME -> I'm Nour
    if (self && isName(j)) {
      const name = t[j] as { english: string; arabic: string };
      ar.push(`أنا ${name.arabic}`);
      en.push(`I'm ${titleCase(name.english)}`);
      how.push('i_am_name');
      i = j + 1;
      continue;
    }

    i = start;

    // WHERE + thing   or   thing + WHERE
    if (isSign(i, 'where') && isSign(i + 1, ...thingKeys)) {
      const th = THINGS[gloss(i + 1)];
      ar.push(`فين ${th[2]}؟`);
      en.push(`Where is ${th[3]}?`);
      how.push('where');
      i += 2;
      continue;
    }
    if (isSign(i, ...thingKeys) && isSign(i + 1, 'where')) {
      const th = THINGS[gloss(i)];
      ar.push(`فين ${th[2]}؟`);
      en.push(`Where is ${th[3]}?`);
      how.push('where');
      i += 2;
      continue;
    }

    // A sign or a name on its own.
    const tok = t[i];
    if (tok.kind === 'name') {
      ar.push(tok.arabic);
      en.push(titleCase(tok.english));
      how.push('name');
    } else if (SELF.has(tok.gloss)) {
      ar.push('أنا');
      en.push('I');
      how.push('word');
    } else if (SINGLE[tok.gloss]) {
      let [a, e] = SINGLE[tok.gloss];
      if (tok.gloss === 'need') a = g('محتاج', 'محتاجة', gender);
      if (tok.gloss === 'want') a = g('عاوز', 'عاوزة', gender);
      ar.push(a);
      en.push(e);
      how.push('word');
    } else {
      // Any other word the app knows: use its own translation.
      const vocab = aslWordVocabulary[tok.gloss];
      ar.push(vocab?.arabic ?? tok.gloss);
      en.push(vocab?.english ?? tok.gloss);
      how.push(vocab ? 'word' : 'unknown');
    }
    i += 1;
  }

  // Join: "Hello, I'm Nour." / "I'm hungry. Where is the hospital?"  Arabic: "أهلاً، أنا جعان، فين المستشفى؟"
  let arabic = '';
  let english = '';
  ar.forEach((a, k) => {
    const e = en[k];
    if (k === 0) {
      arabic = a;
      english = e;
      return;
    }
    arabic += (arabic.endsWith('؟') ? ' ' : '، ') + a;
    if (en[k - 1] === 'Hello' && how[k - 1] === 'word') {
      english += `, ${e}`;
    } else {
      if (!/[?!.]$/.test(english)) english += '.';
      english += ` ${e.charAt(0).toUpperCase()}${e.slice(1)}`;
    }
  });
  if (english && !/[?!.]$/.test(english)) english += '.';
  english = english.charAt(0).toUpperCase() + english.slice(1);

  return {
    arabic,
    english,
    parts: how,
    wordByWord: how.length > 1 && how.every((h) => h === 'word' || h === 'unknown' || h === 'name'),
  };
}
