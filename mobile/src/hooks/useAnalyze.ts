import {useState} from 'react';
import {analyzeMessage} from '../services/api';
import {AnalysisResult, MessageSource} from '../types';

export function useAnalyze() {
  const [result, setResult] = useState<AnalysisResult | null>(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);

  const analyze = async (
    text: string,
    source: MessageSource = 'manual',
  ): Promise<AnalysisResult | null> => {
    setLoading(true);
    setError(null);
    try {
      const data = await analyzeMessage(text, source);
      setResult(data);
      return data;
    } catch (e: any) {
      setError(
        e?.response?.data?.detail ||
          'Impossible de contacter le serveur. Vérifiez vos paramètres.',
      );
      return null;
    } finally {
      setLoading(false);
    }
  };

  const reset = () => {
    setResult(null);
    setError(null);
  };

  return {result, loading, error, analyze, reset};
}
