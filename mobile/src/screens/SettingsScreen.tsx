import React, {useState, useEffect} from 'react';
import {
  View, Text, TextInput, TouchableOpacity, StyleSheet,
  SafeAreaView, ActivityIndicator, Alert,
} from 'react-native';
import {useNavigation} from '@react-navigation/native';
import {getBaseUrl, saveBaseUrl, checkHealth} from '../services/api';

export default function SettingsScreen() {
  const navigation = useNavigation();
  const [url, setUrl] = useState('');
  const [testing, setTesting] = useState(false);

  useEffect(() => { getBaseUrl().then(setUrl); }, []);

  const handleSave = async () => {
    await saveBaseUrl(url);
    Alert.alert('Enregistré', 'URL du serveur mise à jour.');
  };

  const handleTest = async () => {
    setTesting(true);
    const ok = await checkHealth();
    setTesting(false);
    ok
      ? Alert.alert('Connexion OK', 'Le serveur est accessible et le modèle est chargé.')
      : Alert.alert('Échec', "Impossible de joindre le serveur. Vérifiez l'URL et que le backend est démarré.");
  };

  return (
    <SafeAreaView style={styles.safe}>
      <View style={styles.bar}>
        <TouchableOpacity onPress={() => navigation.goBack()} style={{width: 60}}>
          <Text style={styles.back}>‹ Retour</Text>
        </TouchableOpacity>
        <Text style={styles.title}>Paramètres</Text>
        <View style={{width: 60}} />
      </View>

      <View style={styles.content}>
        <View style={styles.card}>
          <Text style={styles.label}>URL du serveur backend</Text>
          <Text style={styles.hint}>
            {'Émulateur Android: http://10.0.2.2:8000\nAppareil physique: http://<votre IP>:8000'}
          </Text>
          <TextInput
            style={styles.input}
            value={url}
            onChangeText={setUrl}
            placeholder="http://10.0.2.2:8000"
            placeholderTextColor="#94a3b8"
            autoCapitalize="none"
            autoCorrect={false}
            keyboardType="url"
          />
          <View style={styles.btnRow}>
            <TouchableOpacity style={styles.testBtn} onPress={handleTest} disabled={testing}>
              {testing
                ? <ActivityIndicator color="#6366f1" size="small" />
                : <Text style={styles.testTxt}>Tester la connexion</Text>}
            </TouchableOpacity>
            <TouchableOpacity style={styles.saveBtn} onPress={handleSave}>
              <Text style={styles.saveTxt}>Enregistrer</Text>
            </TouchableOpacity>
          </View>
        </View>

        <View style={styles.card}>
          <Text style={styles.label}>Démarrer le backend</Text>
          <Text style={styles.code}>
            {'cd backend\npip install -r requirements.txt\npython ml/train.py\nuvicorn app.main:app --host 0.0.0.0 --port 8000'}
          </Text>
        </View>
      </View>
    </SafeAreaView>
  );
}

const styles = StyleSheet.create({
  safe: {flex: 1, backgroundColor: '#f1f5f9'},
  bar: {
    flexDirection: 'row', alignItems: 'center', justifyContent: 'space-between',
    backgroundColor: '#6366f1', paddingHorizontal: 16, paddingVertical: 12,
  },
  back: {color: '#fff', fontSize: 17},
  title: {fontSize: 17, fontWeight: '700', color: '#fff'},
  content: {padding: 16, gap: 12},
  card: {
    backgroundColor: '#fff', borderRadius: 12, padding: 16,
    elevation: 2, shadowColor: '#000', shadowOpacity: 0.05, shadowRadius: 4,
  },
  label: {fontSize: 15, fontWeight: '700', color: '#1e293b', marginBottom: 6},
  hint: {fontSize: 12, color: '#94a3b8', marginBottom: 10, lineHeight: 18},
  input: {
    borderWidth: 1, borderColor: '#cbd5e1', borderRadius: 8,
    padding: 10, fontSize: 14, color: '#1e293b', fontFamily: 'monospace', marginBottom: 12,
  },
  btnRow: {flexDirection: 'row', gap: 8},
  testBtn: {
    flex: 1, borderWidth: 1, borderColor: '#6366f1',
    borderRadius: 8, paddingVertical: 10, alignItems: 'center',
  },
  testTxt: {color: '#6366f1', fontWeight: '600', fontSize: 14},
  saveBtn: {flex: 1, backgroundColor: '#6366f1', borderRadius: 8, paddingVertical: 10, alignItems: 'center'},
  saveTxt: {color: '#fff', fontWeight: '600', fontSize: 14},
  code: {
    fontFamily: 'monospace', fontSize: 12, backgroundColor: '#0f172a',
    color: '#a3e635', padding: 12, borderRadius: 8, lineHeight: 20,
  },
});
