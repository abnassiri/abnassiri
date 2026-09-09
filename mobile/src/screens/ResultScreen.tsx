import React from 'react';
import {
  View, Text, ScrollView, TouchableOpacity,
  StyleSheet, SafeAreaView, Share,
} from 'react-native';
import {useNavigation, useRoute, RouteProp} from '@react-navigation/native';

import {RootStackParamList} from '../types';
import RiskBadge from '../components/RiskBadge';
import HighlightedText from '../components/HighlightedText';
import UrlCard from '../components/UrlCard';

type RouteT = RouteProp<RootStackParamList, 'Result'>;

const SOURCE_LABELS: Record<string, string> = {
  sms: 'SMS', whatsapp: 'WhatsApp', manual: 'Saisie manuelle',
};

export default function ResultScreen() {
  const navigation = useNavigation();
  const {result, originalText} = useRoute<RouteT>().params;

  const handleShare = async () => {
    try {
      await Share.share({
        message: `Phishing Detector: "${result.risk_level}" (score: ${result.risk_score}/100)\n\n${originalText}`,
      });
    } catch {}
  };

  const maxUrlScore = result.url_analysis.length
    ? Math.max(...result.url_analysis.map(u => u.score))
    : 0;

  return (
    <SafeAreaView style={styles.safe}>
      <View style={styles.bar}>
        <TouchableOpacity onPress={() => navigation.goBack()}>
          <Text style={styles.back}>‹ Retour</Text>
        </TouchableOpacity>
        <TouchableOpacity style={styles.shareBtn} onPress={handleShare}>
          <Text style={styles.shareTxt}>Partager</Text>
        </TouchableOpacity>
      </View>

      <ScrollView contentContainerStyle={styles.scroll}>
        <RiskBadge level={result.risk_level} score={result.risk_score} />

        <View style={styles.card}>
          <Text style={styles.cardTitle}>Détail du score</Text>
          {[
            {label: 'Texte', value: result.text_score, color: '#6366f1'},
            ...(result.url_analysis.length
              ? [{label: 'URL', value: maxUrlScore, color: '#f97316'}]
              : []),
          ].map(row => (
            <View key={row.label} style={styles.scoreRow}>
              <Text style={styles.scoreLabel}>{row.label}</Text>
              <View style={styles.barBg}>
                <View style={[styles.barFill, {width: `${row.value}%`, backgroundColor: row.color}]} />
              </View>
              <Text style={styles.scoreVal}>{row.value.toFixed(0)}</Text>
            </View>
          ))}
          <Text style={styles.meta}>
            Confiance: {(result.confidence * 100).toFixed(0)}%
            {' · '}Source: {SOURCE_LABELS[result.source] || result.source}
          </Text>
        </View>

        <View style={styles.card}>
          <Text style={styles.cardTitle}>Message analysé</Text>
          <HighlightedText text={originalText} keywords={result.suspicious_keywords} />
          {result.suspicious_keywords.length > 0 && (
            <Text style={styles.kwHint}>Mots surlignés: {result.suspicious_keywords.join(', ')}</Text>
          )}
        </View>

        {result.url_analysis.length > 0 && (
          <View style={styles.card}>
            <Text style={styles.cardTitle}>Liens détectés ({result.url_analysis.length})</Text>
            {result.url_analysis.map((url, i) => <UrlCard key={i} url={url} />)}
          </View>
        )}
      </ScrollView>
    </SafeAreaView>
  );
}

const styles = StyleSheet.create({
  safe: {flex: 1, backgroundColor: '#f1f5f9'},
  bar: {
    flexDirection: 'row', justifyContent: 'space-between', alignItems: 'center',
    backgroundColor: '#6366f1', paddingHorizontal: 16, paddingVertical: 12,
  },
  back: {color: '#fff', fontSize: 17, fontWeight: '500'},
  shareBtn: {
    backgroundColor: 'rgba(255,255,255,0.2)', borderRadius: 8,
    paddingHorizontal: 12, paddingVertical: 6,
  },
  shareTxt: {color: '#fff', fontSize: 14, fontWeight: '600'},
  scroll: {padding: 16, gap: 12},
  card: {
    backgroundColor: '#fff', borderRadius: 12, padding: 16,
    shadowColor: '#000', shadowOpacity: 0.05, shadowRadius: 4, elevation: 2,
  },
  cardTitle: {
    fontSize: 14, fontWeight: '700', color: '#475569',
    textTransform: 'uppercase', letterSpacing: 0.5, marginBottom: 12,
  },
  scoreRow: {flexDirection: 'row', alignItems: 'center', marginBottom: 8, gap: 8},
  scoreLabel: {width: 40, fontSize: 13, color: '#64748b'},
  barBg: {flex: 1, height: 8, backgroundColor: '#e2e8f0', borderRadius: 4, overflow: 'hidden'},
  barFill: {height: '100%', borderRadius: 4},
  scoreVal: {width: 28, fontSize: 13, fontWeight: '700', color: '#1e293b', textAlign: 'right'},
  meta: {fontSize: 12, color: '#94a3b8', marginTop: 4},
  kwHint: {
    fontSize: 12, color: '#92400e', backgroundColor: '#fef9c3',
    padding: 8, borderRadius: 6, marginTop: 10,
  },
});
