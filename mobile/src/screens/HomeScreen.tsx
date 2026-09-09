import React, {useState, useEffect} from 'react';
import {
  View, Text, TextInput, TouchableOpacity, FlatList,
  StyleSheet, ActivityIndicator, Alert, SafeAreaView,
} from 'react-native';
import {useNavigation} from '@react-navigation/native';
import {NativeStackNavigationProp} from '@react-navigation/native-stack';

import {RootStackParamList, SmsMessage, MessageSource} from '../types';
import {useAnalyze} from '../hooks/useAnalyze';
import {useSmsPermission} from '../hooks/useSmsPermission';
import {useSmsInbox} from '../hooks/useSmsInbox';

type Nav = NativeStackNavigationProp<RootStackParamList, 'Home'>;
type Tab = 'manual' | 'sms';

export default function HomeScreen() {
  const navigation = useNavigation<Nav>();
  const [activeTab, setActiveTab] = useState<Tab>('manual');
  const [inputText, setInputText] = useState('');
  const {status: permStatus, request: requestPerm} = useSmsPermission();
  const {messages, loading: smsLoading, error: smsError, load: loadSms} = useSmsInbox();
  const {loading, error, analyze} = useAnalyze();

  useEffect(() => {
    if (activeTab === 'sms' && permStatus === 'granted') {
      loadSms();
    }
  }, [activeTab, permStatus]);

  const handleAnalyze = async (text: string, source: MessageSource) => {
    if (!text.trim()) {
      Alert.alert('Texte vide', 'Veuillez saisir un message à analyser.');
      return;
    }
    const result = await analyze(text, source);
    if (result) {
      navigation.navigate('Result', {result, originalText: text});
    }
  };

  const renderSms = ({item}: {item: SmsMessage}) => (
    <TouchableOpacity
      style={styles.smsRow}
      onPress={() => handleAnalyze(item.body, 'sms')}
      activeOpacity={0.7}>
      <View style={styles.smsLeft}>
        <Text style={styles.smsSender} numberOfLines={1}>{item.address || 'Inconnu'}</Text>
        <Text style={styles.smsBody} numberOfLines={2}>{item.body}</Text>
      </View>
      <Text style={styles.arrow}>›</Text>
    </TouchableOpacity>
  );

  return (
    <SafeAreaView style={styles.safe}>
      <View style={styles.header}>
        <Text style={styles.title}>Phishing Detector</Text>
        <TouchableOpacity onPress={() => navigation.navigate('Settings')}>
          <Text style={styles.gear}>⚙</Text>
        </TouchableOpacity>
      </View>

      <View style={styles.tabs}>
        {(['manual', 'sms'] as Tab[]).map(tab => (
          <TouchableOpacity
            key={tab}
            style={[styles.tab, activeTab === tab && styles.tabActive]}
            onPress={() => setActiveTab(tab)}>
            <Text style={[styles.tabText, activeTab === tab && styles.tabTextActive]}>
              {tab === 'manual' ? 'Coller un message' : 'SMS inbox'}
            </Text>
          </TouchableOpacity>
        ))}
      </View>

      {activeTab === 'manual' ? (
        <View style={styles.manual}>
          <TextInput
            style={styles.input}
            placeholder="Collez ici un SMS, message WhatsApp ou un lien suspect..."
            placeholderTextColor="#94a3b8"
            multiline
            value={inputText}
            onChangeText={setInputText}
          />
          {error ? <Text style={styles.err}>{error}</Text> : null}
          <TouchableOpacity
            style={[styles.btn, loading && styles.btnOff]}
            onPress={() => handleAnalyze(inputText, 'manual')}
            disabled={loading}>
            {loading ? <ActivityIndicator color="#fff" /> : <Text style={styles.btnTxt}>Analyser</Text>}
          </TouchableOpacity>
        </View>
      ) : (
        <View style={styles.smsPane}>
          {permStatus === 'denied' ? (
            <View style={styles.permBox}>
              <Text style={styles.permTxt}>
                L'accès aux SMS est requis pour lire votre boîte de réception.
              </Text>
              <TouchableOpacity style={styles.btn} onPress={requestPerm}>
                <Text style={styles.btnTxt}>Autoriser l'accès</Text>
              </TouchableOpacity>
            </View>
          ) : smsLoading ? (
            <ActivityIndicator size="large" color="#6366f1" style={styles.center} />
          ) : smsError ? (
            <Text style={styles.err}>{smsError}</Text>
          ) : (
            <FlatList
              data={messages}
              keyExtractor={item => item._id}
              renderItem={renderSms}
              contentContainerStyle={styles.list}
              ListEmptyComponent={<Text style={styles.empty}>Aucun SMS trouvé.</Text>}
            />
          )}
          {loading && (
            <View style={styles.overlay}>
              <ActivityIndicator size="large" color="#6366f1" />
              <Text style={styles.overlayTxt}>Analyse en cours...</Text>
            </View>
          )}
        </View>
      )}
    </SafeAreaView>
  );
}

const styles = StyleSheet.create({
  safe: {flex: 1, backgroundColor: '#f1f5f9'},
  header: {
    flexDirection: 'row', alignItems: 'center', justifyContent: 'space-between',
    paddingHorizontal: 20, paddingVertical: 16, backgroundColor: '#6366f1',
  },
  title: {fontSize: 20, fontWeight: '700', color: '#fff'},
  gear: {fontSize: 22, color: '#fff'},
  tabs: {flexDirection: 'row', backgroundColor: '#fff', borderBottomWidth: 1, borderBottomColor: '#e2e8f0'},
  tab: {flex: 1, paddingVertical: 12, alignItems: 'center'},
  tabActive: {borderBottomWidth: 2, borderBottomColor: '#6366f1'},
  tabText: {fontSize: 14, color: '#64748b'},
  tabTextActive: {color: '#6366f1', fontWeight: '700'},
  manual: {flex: 1, padding: 16},
  input: {
    backgroundColor: '#fff', borderRadius: 10, borderWidth: 1, borderColor: '#cbd5e1',
    padding: 14, fontSize: 15, color: '#1e293b', minHeight: 140,
    textAlignVertical: 'top', marginBottom: 12,
  },
  btn: {backgroundColor: '#6366f1', borderRadius: 10, paddingVertical: 14, alignItems: 'center'},
  btnOff: {opacity: 0.6},
  btnTxt: {color: '#fff', fontSize: 16, fontWeight: '700'},
  err: {color: '#ef4444', marginBottom: 10, fontSize: 13},
  smsPane: {flex: 1},
  list: {paddingHorizontal: 12, paddingTop: 8},
  smsRow: {
    backgroundColor: '#fff', borderRadius: 10, padding: 14, marginBottom: 8,
    flexDirection: 'row', alignItems: 'center', borderWidth: 1, borderColor: '#e2e8f0',
  },
  smsLeft: {flex: 1},
  smsSender: {fontSize: 13, fontWeight: '700', color: '#1e293b', marginBottom: 2},
  smsBody: {fontSize: 13, color: '#64748b'},
  arrow: {fontSize: 24, color: '#6366f1', marginLeft: 8},
  permBox: {padding: 24, alignItems: 'center', gap: 16},
  permTxt: {textAlign: 'center', fontSize: 15, color: '#475569', lineHeight: 22},
  center: {marginTop: 60},
  overlay: {
    position: 'absolute', top: 0, left: 0, right: 0, bottom: 0,
    backgroundColor: 'rgba(255,255,255,0.85)', alignItems: 'center', justifyContent: 'center', gap: 12,
  },
  overlayTxt: {fontSize: 15, color: '#6366f1', fontWeight: '600'},
  empty: {textAlign: 'center', color: '#94a3b8', marginTop: 40, fontSize: 15},
});
