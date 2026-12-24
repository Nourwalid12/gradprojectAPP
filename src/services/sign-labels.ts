import { aslWordVocabulary } from './asl-word-vocabulary';

export type SignLanguage = 'en' | 'ar';

const englishNumbers: Record<string, string> = {
  '0': 'Zero',
  '1': 'One',
  '2': 'Two',
  '3': 'Three',
  '4': 'Four',
};

const arabicNumbers: Record<string, string> = {
  '0': 'صفر',
  '1': 'واحد',
  '2': 'اثنان',
  '3': 'ثلاثة',
  '4': 'أربعة',
};

export function translateSignLabel(sign: string, language: SignLanguage) {
  const word = aslWordVocabulary[sign.toLowerCase()];
  return (language === 'ar' ? arabicNumbers : englishNumbers)[sign]
    ?? (language === 'ar' ? word?.arabic : word?.english)
    ?? sign;
}
