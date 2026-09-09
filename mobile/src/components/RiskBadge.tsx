import React from 'react';
import {View, Text, StyleSheet} from 'react-native';
import {RiskLevel} from '../types';
import {RISK_COLORS, RISK_BG_COLORS, RISK_LABELS, RISK_ICONS} from '../utils/riskColors';

interface Props {
  level: RiskLevel;
  score: number;
}

export default function RiskBadge({level, score}: Props) {
  return (
    <View style={[styles.container, {backgroundColor: RISK_BG_COLORS[level]}]}>
      <Text style={[styles.icon, {color: RISK_COLORS[level]}]}>{RISK_ICONS[level]}</Text>
      <Text style={[styles.label, {color: RISK_COLORS[level]}]}>{RISK_LABELS[level]}</Text>
      <Text style={[styles.score, {color: RISK_COLORS[level]}]}>{score.toFixed(0)}/100</Text>
    </View>
  );
}

const styles = StyleSheet.create({
  container: {
    flexDirection: 'row',
    alignItems: 'center',
    justifyContent: 'center',
    paddingVertical: 16,
    paddingHorizontal: 24,
    borderRadius: 12,
    gap: 10,
  },
  icon: {fontSize: 28, fontWeight: 'bold'},
  label: {fontSize: 22, fontWeight: '700', textTransform: 'uppercase', letterSpacing: 1},
  score: {fontSize: 16, fontWeight: '600', opacity: 0.8},
});
