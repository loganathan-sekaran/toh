// The daily reminder: notifications planned on the device itself. Nothing is sent over the
// internet. reminders.web.js stands in for this file in a browser, which cannot do it.
import * as Notifications from 'expo-notifications';
import { Platform } from 'react-native';
import { reminders } from './core/journey';

export const canRemind = true;
const CHANNEL = 'daily';

Notifications.setNotificationHandler({ handleNotification: async () => ({ shouldShowBanner: false, shouldShowList: false, shouldPlaySound: false, shouldSetBadge: false }) }); // the app is open, so there is nothing to remind of

// Asks for permission if needed. True if reminders may be shown.
export async function allowReminders() {
  try {
    if (Platform.OS === 'android') await Notifications.setNotificationChannelAsync(CHANNEL, { name: 'Daily reminder', importance: Notifications.AndroidImportance.DEFAULT });
    const now = await Notifications.getPermissionsAsync();
    return now.granted || (await Notifications.requestPermissionsAsync()).granted;
  } catch (e) { return false; }
}

// Plans the coming days afresh. The latest call wins, however quickly they follow each other.
let turn = 0;
export async function planReminders(on, minutes, days, called) {
  const mine = ++turn;
  try {
    await Notifications.cancelAllScheduledNotificationsAsync();
    if (!on || !(await Notifications.getPermissionsAsync()).granted) return;
    for (const { at, title, body } of reminders(days, new Date(), minutes, called)) {
      if (mine !== turn) return;
      await Notifications.scheduleNotificationAsync({ content: { title, body }, trigger: { type: Notifications.SchedulableTriggerInputTypes.DATE, date: at, channelId: CHANNEL } });
    }
  } catch (e) { /* no reminders on this device */ }
}
