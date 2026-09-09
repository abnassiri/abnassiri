import {RiskLevel} from '../types';

export const RISK_COLORS: Record<RiskLevel, string> = {
  SAFE: '#22c55e',
  SUSPICIOUS: '#f97316',
  PHISHING: '#ef4444',
};

export const RISK_BG_COLORS: Record<RiskLevel, string> = {
  SAFE: '#dcfce7',
  SUSPICIOUS: '#ffedd5',
  PHISHING: '#fee2e2',
};

export const RISK_LABELS: Record<RiskLevel, string> = {
  SAFE: 'Sûr',
  SUSPICIOUS: 'Suspect',
  PHISHING: 'Phishing',
};

export const RISK_ICONS: Record<RiskLevel, string> = {
  SAFE: '✓',
  SUSPICIOUS: '⚠',
  PHISHING: '✕',
};
