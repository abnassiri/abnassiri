import React from 'react';
import {View, Text, StyleSheet} from 'react-native';
import {URLAnalysis} from '../types';

const FLAG_LABELS: Record<string, string> = {
  suspicious_tld: 'Domaine suspect',
  url_shortener: 'URL raccourcie',
  excessive_subdomains: 'Sous-domaines excessifs',
  homograph_attack: 'Attaque homographe',
  brand_impersonation: 'Usurpation de marque',
  ip_as_hostname: 'IP comme hôte',
  no_https: 'Pas de HTTPS',
  at_symbol_in_url: "Symbole @ dans l'URL",
  long_url: 'URL très longue',
  numeric_token_in_path: 'Token numérique suspect',
  parse_error: "Erreur d'analyse",
};

function scoreColor(score: number): string {
  if (score >= 66) return '#ef4444';
  if (score >= 36) return '#f97316';
  return '#22c55e';
}

export default function UrlCard({url}: {url: URLAnalysis}) {
  const color = scoreColor(url.score);
  return (
    <View style={styles.card}>
      <View style={styles.header}>
        <View style={[styles.scoreBadge, {backgroundColor: color}]}>
          <Text style={styles.scoreText}>{url.score.toFixed(0)}</Text>
        </View>
        <Text style={styles.urlText} numberOfLines={2} ellipsizeMode="middle">
          {url.url}
        </Text>
      </View>
      {url.flags.length > 0 && (
        <View style={styles.flags}>
          {url.flags.map(flag => (
            <View key={flag} style={[styles.chip, {borderColor: color}]}>
              <Text style={[styles.chipText, {color}]}>
                {FLAG_LABELS[flag] || flag}
              </Text>
            </View>
          ))}
        </View>
      )}
    </View>
  );
}

const styles = StyleSheet.create({
  card: {
    backgroundColor: '#f8fafc',
    borderRadius: 10,
    padding: 12,
    marginBottom: 8,
    borderWidth: 1,
    borderColor: '#e2e8f0',
  },
  header: {flexDirection: 'row', alignItems: 'center', gap: 10},
  scoreBadge: {
    width: 36, height: 36, borderRadius: 18,
    alignItems: 'center', justifyContent: 'center',
  },
  scoreText: {color: '#fff', fontWeight: '700', fontSize: 13},
  urlText: {flex: 1, fontSize: 13, color: '#475569', fontFamily: 'monospace'},
  flags: {flexDirection: 'row', flexWrap: 'wrap', gap: 6, marginTop: 8},
  chip: {borderWidth: 1, borderRadius: 20, paddingHorizontal: 8, paddingVertical: 2},
  chipText: {fontSize: 11, fontWeight: '600'},
});
