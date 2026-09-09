export type RiskLevel = 'SAFE' | 'SUSPICIOUS' | 'PHISHING';
export type MessageSource = 'sms' | 'whatsapp' | 'manual';

export interface URLAnalysis {
  url: string;
  score: number;
  flags: string[];
}

export interface AnalysisResult {
  risk_level: RiskLevel;
  risk_score: number;
  text_score: number;
  url_analysis: URLAnalysis[];
  suspicious_keywords: string[];
  confidence: number;
  source: MessageSource;
}

export interface SmsMessage {
  _id: string;
  body: string;
  address: string;
  date: number;
  read: boolean;
}

export type RootStackParamList = {
  Home: undefined;
  Result: { result: AnalysisResult; originalText: string };
  Settings: undefined;
};
