import React from 'react';
import {Text, StyleSheet} from 'react-native';

interface Props {
  text: string;
  keywords: string[];
  baseStyle?: object;
}

export default function HighlightedText({text, keywords, baseStyle}: Props) {
  if (!keywords.length) {
    return <Text style={[styles.base, baseStyle]}>{text}</Text>;
  }

  const escaped = keywords.map(k => k.replace(/[.*+?^${}()|[\]\\]/g, '\\$&'));
  const pattern = new RegExp(`(${escaped.join('|')})`, 'gi');
  const parts = text.split(pattern);

  return (
    <Text style={[styles.base, baseStyle]}>
      {parts.map((part, i) =>
        keywords.some(k => k.toLowerCase() === part.toLowerCase()) ? (
          <Text key={i} style={styles.highlight}>{part}</Text>
        ) : (
          <Text key={i}>{part}</Text>
        ),
      )}
    </Text>
  );
}

const styles = StyleSheet.create({
  base: {fontSize: 15, lineHeight: 22, color: '#1e293b'},
  highlight: {
    backgroundColor: '#fef08a',
    color: '#92400e',
    fontWeight: '700',
    borderRadius: 3,
  },
});
