import {PermissionsAndroid, Platform} from 'react-native';
import SmsAndroid from 'react-native-sms';

import {SmsMessage} from '../types';

export async function requestSmsPermission(): Promise<boolean> {
  if (Platform.OS !== 'android') {
    return false;
  }
  try {
    const granted = await PermissionsAndroid.request(
      PermissionsAndroid.PERMISSIONS.READ_SMS,
      {
        title: 'Permission de lecture SMS',
        message:
          "PhishingDetector a besoin d'accéder à vos SMS pour détecter les messages suspects.",
        buttonNeutral: 'Plus tard',
        buttonNegative: 'Refuser',
        buttonPositive: 'Autoriser',
      },
    );
    return granted === PermissionsAndroid.RESULTS.GRANTED;
  } catch {
    return false;
  }
}

export async function fetchRecentSms(count: number = 50): Promise<SmsMessage[]> {
  return new Promise((resolve, reject) => {
    SmsAndroid.list(
      JSON.stringify({box: 'inbox', maxCount: count, indexFrom: 0}),
      (fail: string) => reject(new Error(fail)),
      (_count: number, smsList: string) => {
        try {
          resolve(JSON.parse(smsList));
        } catch {
          resolve([]);
        }
      },
    );
  });
}
