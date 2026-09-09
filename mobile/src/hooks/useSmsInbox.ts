import {useState, useCallback} from 'react';
import {fetchRecentSms} from '../services/smsReader';
import {SmsMessage} from '../types';

export function useSmsInbox() {
  const [messages, setMessages] = useState<SmsMessage[]>([]);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);

  const load = useCallback(async () => {
    setLoading(true);
    setError(null);
    try {
      setMessages(await fetchRecentSms(50));
    } catch {
      setError('Impossible de lire les SMS. Vérifiez les permissions.');
    } finally {
      setLoading(false);
    }
  }, []);

  return {messages, loading, error, load};
}
