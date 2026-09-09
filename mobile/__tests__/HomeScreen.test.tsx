/**
 * HomeScreen tests — API and SMS reader are mocked.
 */

import React from 'react';
import {render, fireEvent, waitFor} from '@testing-library/react-native';

jest.mock('@react-navigation/native', () => ({
  useNavigation: () => ({navigate: jest.fn()}),
}));

jest.mock('../src/services/api', () => ({
  analyzeMessage: jest.fn(),
  checkHealth: jest.fn(),
  getBaseUrl: jest.fn().mockResolvedValue('http://10.0.2.2:8000'),
  saveBaseUrl: jest.fn(),
}));

jest.mock('../src/services/smsReader', () => ({
  requestSmsPermission: jest.fn().mockResolvedValue(false),
  fetchRecentSms: jest.fn().mockResolvedValue([]),
}));

import HomeScreen from '../src/screens/HomeScreen';
import {analyzeMessage} from '../src/services/api';

const mockAnalyze = analyzeMessage as jest.Mock;

const fakeResult = {
  risk_level: 'PHISHING' as const,
  risk_score: 88.5,
  text_score: 82.0,
  url_analysis: [],
  suspicious_keywords: ['verify', 'account'],
  confidence: 0.93,
  source: 'manual' as const,
};

describe('HomeScreen', () => {
  beforeEach(() => jest.clearAllMocks());

  it('renders the Analyser button', () => {
    const {getByText} = render(<HomeScreen />);
    expect(getByText('Analyser')).toBeTruthy();
  });

  it('does not call API when text is empty', async () => {
    const {getByText} = render(<HomeScreen />);
    fireEvent.press(getByText('Analyser'));
    await waitFor(() => expect(mockAnalyze).not.toHaveBeenCalled());
  });

  it('calls analyzeMessage with typed text', async () => {
    mockAnalyze.mockResolvedValueOnce(fakeResult);
    const {getByText, getByPlaceholderText} = render(<HomeScreen />);
    fireEvent.changeText(getByPlaceholderText(/Collez ici/), 'Test phishing http://evil.tk');
    fireEvent.press(getByText('Analyser'));
    await waitFor(() =>
      expect(mockAnalyze).toHaveBeenCalledWith('Test phishing http://evil.tk', 'manual'),
    );
  });

  it('shows error when API fails', async () => {
    mockAnalyze.mockRejectedValueOnce(new Error('Network Error'));
    const {getByText, getByPlaceholderText, findByText} = render(<HomeScreen />);
    fireEvent.changeText(getByPlaceholderText(/Collez ici/), 'Some message');
    fireEvent.press(getByText('Analyser'));
    expect(await findByText(/Impossible de contacter/)).toBeTruthy();
  });
});
