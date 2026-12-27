// Saving a backup as a file and reading one back, on a phone: the file goes through the phone's own
// "share" sheet, where every drive and every mail app offers itself, and comes back through its file picker.
import * as FileSystem from 'expo-file-system/legacy';
import * as Sharing from 'expo-sharing';
import * as DocumentPicker from 'expo-document-picker';

export async function saveFile(name, text) {
  const uri = `${FileSystem.cacheDirectory}${name}`;
  await FileSystem.writeAsStringAsync(uri, text);
  if (!(await Sharing.isAvailableAsync())) return false;
  await Sharing.shareAsync(uri, { mimeType: 'application/json', dialogTitle: 'Save the backup' });
  return true;
}
// The text of a file the learner picks, or null when none was picked.
export async function pickFile() {
  const picked = await DocumentPicker.getDocumentAsync({ type: ['application/json', 'text/plain', '*/*'], copyToCacheDirectory: true });
  if (picked.canceled || !picked.assets || !picked.assets[0]) return null;
  return FileSystem.readAsStringAsync(picked.assets[0].uri);
}
