// A picture for a profile, chosen from the device: cut square, made small, and kept with the
// profile. It is never sent anywhere.
import * as ImagePicker from 'expo-image-picker';
import { ImageManipulator, SaveFormat } from 'expo-image-manipulator';

const SIDE = 240;
// The picture as text that an Image can show, null if nothing was chosen, or 'failed'.
export async function pickPhoto() {
  try {
    const chosen = await ImagePicker.launchImageLibraryAsync({ mediaTypes: ['images'], allowsEditing: true, aspect: [1, 1], quality: 1 });
    if (chosen.canceled || !chosen.assets || !chosen.assets[0]) return null;
    const { uri, width, height } = chosen.assets[0], side = Math.min(width, height), work = ImageManipulator.manipulate(uri);
    if (side > 0 && width !== height) work.crop({ originX: Math.floor((width - side) / 2), originY: Math.floor((height - side) / 2), width: side, height: side });
    const small = await (await work.resize({ width: SIDE, height: SIDE }).renderAsync()).saveAsync({ base64: true, compress: 0.75, format: SaveFormat.JPEG });
    return small.base64 ? `data:image/jpeg;base64,${small.base64.replace(/^data:[^,]*,/, '')}` : 'failed';
  } catch (e) { return 'failed'; }
}
