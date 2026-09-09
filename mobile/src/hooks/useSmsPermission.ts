import {useState, useEffect} from 'react';
import {requestSmsPermission} from '../services/smsReader';

type PermissionStatus = 'unknown' | 'granted' | 'denied';

export function useSmsPermission() {
  const [status, setStatus] = useState<PermissionStatus>('unknown');

  useEffect(() => {
    requestSmsPermission().then(granted =>
      setStatus(granted ? 'granted' : 'denied'),
    );
  }, []);

  const request = async () => {
    const granted = await requestSmsPermission();
    setStatus(granted ? 'granted' : 'denied');
    return granted;
  };

  return {status, request};
}
