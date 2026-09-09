import AsyncStorage from '@react-native-async-storage/async-storage';
import axios from 'axios';
import Config from 'react-native-config';

import {AnalysisResult, MessageSource} from '../types';

const STORAGE_KEY = 'api_base_url';
const DEFAULT_BASE_URL = Config.API_BASE_URL || 'http://10.0.2.2:8000';

export async function getBaseUrl(): Promise<string> {
  const stored = await AsyncStorage.getItem(STORAGE_KEY);
  return stored || DEFAULT_BASE_URL;
}

export async function saveBaseUrl(url: string): Promise<void> {
  await AsyncStorage.setItem(STORAGE_KEY, url.trim());
}

export async function analyzeMessage(
  text: string,
  source: MessageSource = 'manual',
): Promise<AnalysisResult> {
  const baseUrl = await getBaseUrl();
  const response = await axios.post<AnalysisResult>(
    `${baseUrl}/analyze`,
    {text, source},
    {timeout: 10000},
  );
  return response.data;
}

export async function checkHealth(): Promise<boolean> {
  try {
    const baseUrl = await getBaseUrl();
    const response = await axios.get(`${baseUrl}/health`, {timeout: 5000});
    return response.data?.model_loaded === true;
  } catch {
    return false;
  }
}
