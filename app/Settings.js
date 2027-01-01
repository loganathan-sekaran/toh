// The Settings screen, in groups: who you are, your goals, how the app looks, the captions, Pico's voice, and the sounds.
import { isTesting } from './core/edition';
import { needOf } from './core/stars';
import { useState } from 'react';
import { Pressable, Text, View, useWindowDimensions } from 'react-native';
import { Pager } from './Pager';
import { canSpeak } from './narrator';
import { CaptionLook } from './CaptionLook';
import { canTurn } from './useTurn';
import { VoiceChoice } from './VoiceChoice';
import { Icon, Mascot } from './Mascot';
import { Prop } from './Prop';
import { clock, dayName } from './core/journey';
import { allowReminders, canRemind } from './reminders';
import { sound } from './sounds';
import { backupText, restoreFrom, useStored } from './store';
import { fileName } from './core/backup';
import { pickFile, saveFile } from './backupFile';
import { canSignIn } from './google';
import { connect, disconnect, restoreFromDrive, saveToDrive } from './driveSync';
import { when } from './core/drive';
import { Avatar } from './Avatar';
import { useName } from './useName';
import { find } from './core/themes';
import { Swatches } from './Themes';
import { isEasy, choiceName } from './classes';
import { Button, Heading, Segments, Slider, styles } from './ui';
import { MuteButton } from './Mute';

// The groups of settings, side by side (see Pager.js). Each is short enough for most phones to show it whole.
// Each group has a picture of its own on its tab, and so has each thing that is set.
const GROUPS = [['you', 'You'], ['goals', 'Goals'], ['look', 'Look'], ['captions', 'Captions'], ['colours', 'Colours'], ['voice', 'Voice'], ['sounds', 'Sounds'], ['backup', 'Backup']];
const PICTURE = { 'Profiles': 'profiles', 'Sharing this app?': 'profiles', 'Your name': 'name', 'Your level': 'scores', 'Tour of the app': 'ideas', 'Daily goal': 'goals', 'Stars to go on': 'star', 'Testing mode': 'test', 'Theme': 'look', 'Movement': 'motion', 'Portrait or landscape': 'turn', 'Screen': 'screen', 'Captions': 'captions', 'Caption colours': 'colours', 'Quiz questions': 'quiz', 'When the app opens': 'voice', 'Backup': 'backup', 'Google Drive': 'cloud', 'Music and sounds': 'sounds', 'Mute everything': 'mute' };
// The heading of one thing that is set, with its picture.
const Titled = ({ c, children }) => <View style={{ flexDirection: 'row', alignItems: 'center', gap: 8 }}>{!!PICTURE[children] && <Icon name={PICTURE[children]} size={30} />}<View style={{ flexShrink: 1 }}><Heading c={c}>{children}</Heading></View></View>;

export function Settings({ c, width, bottom, onBack, openWelcome, openName, openThemes, openProfiles, openTour }) {
  const many = useStored('profiles')[0].list.length > 1;
  const { called } = useName();
  const [learner] = useStored('learner'), [{ own }] = useStored('themes');
  const [settings, change] = useStored('settings');
  const look = find(settings.look, own);
  const [refused, setRefused] = useState(false);
  const remind = async (on) => {
    if (!on) { setRefused(false); change({ remind: false }); return; }
    const ok = await allowReminders();
    setRefused(!ok); change({ remind: ok });
  };
  const [group, setGroup] = useState('you');
  // Backup: what was saved or restored is said in a line that stays. Restoring asks once more, since it
  // replaces everything that is on this phone.
  const [note, setNote] = useState(''), [sure, setSure] = useState(false);
  // Google Drive: every step says in a line that stays what came of it, also when it went wrong.
  const [sync, changeSync] = useStored('sync'), [driveNote, setDriveNote] = useState(''), [sureDrive, setSureDrive] = useState(false), [busy, setBusy] = useState(false);
  const drive = async (work) => { setBusy(true); setDriveNote(''); try { setDriveNote(await work()); } catch (e) { setDriveNote(e && e.again ? 'Google asks you to sign in again. Sign out, then sign in.' : e && e.message && /Drive|Google|connection/.test(e.message) ? e.message : 'That did not work. Check the connection and try again.'); } setBusy(false); };
  const save = async () => {
    setSure(false);
    try { const day = dayName(new Date()), done = await saveFile(fileName(day), backupText(day)); setNote(done ? `The backup ${fileName(day)} was handed over. Choose where to keep it.` : 'This phone offers no way to hand a file on.'); }
    catch (e) { setNote('The backup could not be saved.'); }
  };
  const restore = async () => {
    if (!sure) { setSure(true); setNote('Restoring puts the backup in the place of every profile and all progress on this phone.'); return; }
    setSure(false);
    try {
      const text = await pickFile();
      if (text === null) { setNote('No file was chosen. Nothing has changed.'); return; }
      const back = restoreFrom(text);
      setNote(back.error ? `${back.error} Nothing has changed.` : `Restored${back.made ? ` the backup of ${back.made}` : ''}: ${back.profiles.list.length === 1 ? 'one profile' : `${back.profiles.list.length} profiles`}, ${back.lessons} quiz ${back.lessons === 1 ? 'score' : 'scores'}.`);
    } catch (e) { setNote('The file could not be read. Nothing has changed.'); }
  };
  const { width: across, height: tall } = useWindowDimensions(), two = across > tall && across >= 640;
  // One section of a group. On its side, a phone shows two of them next to each other.
  const Part = ({ children }) => <View style={{ width: two ? '50%' : '100%', paddingBottom: 6 }}>{children}</View>;
  const pages = {
    you: (
      <>
        <Part>
        <View style={styles.block}>
          <Titled c={c}>{many ? 'Profiles' : 'Sharing this app?'}</Titled>
          <Pressable onPress={openProfiles} accessibilityRole="button" style={{ flexDirection: 'row', alignItems: 'center', gap: 12, minHeight: 60, borderRadius: 14, backgroundColor: c.panel, paddingHorizontal: 12, paddingVertical: 8, marginTop: 6 }}>
            <Avatar learner={learner} size={44} />
            <View style={{ flex: 1 }}><Text style={{ color: c.ink, fontSize: 17, fontWeight: '800' }}>{many ? 'Switch or change profiles' : 'Add a profile'}</Text><Text style={{ color: c.soft, fontSize: 14, lineHeight: 19 }}>Everybody has their own progress, points and settings. A picture is possible too.</Text></View>
            <Text style={{ color: c.soft, fontSize: 20 }}>›</Text>
          </Pressable>
        </View>
        </Part>
        <Part>
        <View style={styles.block}>
          <Titled c={c}>Your name</Titled>
          <Pressable onPress={openName} accessibilityRole="button" style={{ flexDirection: 'row', alignItems: 'center', minHeight: 52, borderRadius: 14, backgroundColor: c.panel, paddingHorizontal: 14, marginTop: 6 }}>
            <Text style={{ flex: 1, color: called ? c.ink : c.soft, fontSize: 17, fontWeight: '800' }}>{called || 'Not given'}</Text><Text style={{ color: c.accent, fontSize: 15, fontWeight: '700' }}>{called ? 'Change ›' : 'Add ›'}</Text>
          </Pressable>
        </View>
        </Part>
        <Part>
        <View style={styles.block}>
          <Titled c={c}>Your level</Titled>
          <Pressable onPress={openWelcome} accessibilityRole="button" style={{ flexDirection: 'row', alignItems: 'center', gap: 10, minHeight: 60, borderRadius: 14, backgroundColor: c.panel, paddingHorizontal: 12, marginTop: 6 }}>
            <Mascot pose="note" size={56} />
            <View style={{ flex: 1 }}>
              <Text style={{ color: c.ink, fontSize: 17, fontWeight: '800' }}>{choiceName(learner)}</Text>
              <Text style={{ color: c.soft, fontSize: 14, lineHeight: 19 }}>{learner.test ? `Test: ${learner.test.right} of ${learner.test.of} right. ` : ''}Change it, or take the test again</Text>
            </View>
            <Text style={{ color: c.soft, fontSize: 20 }}>›</Text>
          </Pressable>
        </View>
        </Part>
        <Part>
        <View style={styles.block}>
          <Titled c={c}>Tour of the app</Titled>
          <Text style={{ color: c.soft, fontSize: 15, lineHeight: 21 }}>A few short pages on what is in the app and where its buttons are.</Text>
          <Pressable onPress={openTour} accessibilityRole="button" style={({ pressed }) => ({ alignSelf: 'flex-start', flexDirection: 'row', alignItems: 'center', gap: 8, minHeight: 48, borderRadius: 14, paddingLeft: 10, paddingRight: 16, marginTop: 10, backgroundColor: c.panel, opacity: pressed ? 0.75 : 1 })}>
            <Mascot pose="point" size={36} /><Text style={{ color: c.ink, fontSize: 16, fontWeight: '700' }}>Take the tour</Text>
          </Pressable>
        </View>
        </Part>
      </>
    ),
    goals: (
      <>
        <Part>
        <View style={styles.block}>
          <Titled c={c}>Daily goal</Titled>
          <Text style={{ color: c.soft, fontSize: 15, lineHeight: 21 }}>Points a day. Each right answer brings 10.</Text>
        </View>
        <Segments options={{ 30: 'Easy: 30', 50: 'Usual: 50', 100: 'Keen: 100' }} value={String(settings.goal)} onChange={(v) => change({ goal: Number(v) })} c={c} />
        <View style={styles.block}>
          <Titled c={c}>Stars to go on</Titled>
          <Text style={{ color: c.soft, fontSize: 15, lineHeight: 21 }}>A quiz gives one star for more than a third right, two for more than two thirds, and three for all. The next lesson opens when a lesson has this many, and its model is trained to the end or one of its labs has two stars. Lessons you took before stay open.</Text>
        </View>
        <View accessibilityLabel="Stars needed to go on"><Segments options={{ 0: 'All open', 1: '★', 2: '★★', 3: '★★★' }} value={String(needOf(settings.stars))} onChange={(v) => change({ stars: Number(v) })} c={c} /></View>

        </Part>
        {/* only in the testing version, see core/edition.js */}
        {isTesting() && (
        <Part>
        <View style={styles.block}>
          <Titled c={c}>Testing mode</Titled>
          <Text style={{ color: c.soft, fontSize: 15, lineHeight: 21 }}>This is the testing version of the app. The one for learners has no testing mode. While it is on, every lesson, quiz and lab is open at once, also the advanced ones, whatever was done before. Scores, stars and badges are still earned as usual. Turn it off to follow the order of the lessons.</Text>
        </View>
        <View accessibilityLabel="Testing mode"><Segments options={{ on: 'On: all open', off: 'Off' }} value={settings.testing ? 'on' : 'off'} onChange={(v) => change({ testing: v === 'on' })} c={c} /></View>
        </Part>
        )}
        <Part>
        <View style={styles.block}>
          <View style={{ flexDirection: 'row', alignItems: 'center', gap: 8 }}><Prop name="bell" size={40} /><Heading c={c}>Daily reminder</Heading></View>
          {!canRemind && <Text style={[styles.body, { color: c.soft }]}>A web page cannot remind you while it is closed. The app on your phone can.</Text>}
        </View>
        {canRemind && (
          <>
            <Segments options={{ on: 'Remind me', off: 'No reminder' }} value={settings.remind ? 'on' : 'off'} onChange={(v) => remind(v === 'on')} c={c} />
            <View style={styles.block}>
              {settings.remind && (
                <>
                  <View style={styles.between}><Text style={{ color: c.ink, fontSize: 16, fontWeight: '700' }}>Time</Text><Text style={{ color: c.ink, fontSize: 16 }}>{clock(settings.remindAt)}</Text></View>
                  <Slider c={c} label="Time of the reminder" text={clock(settings.remindAt)} count={35} value={(settings.remindAt - 360) / 30} onChange={(k) => change({ remindAt: 360 + 30 * k })} />
                </>
              )}
              <Text style={{ color: c.soft, fontSize: 15, lineHeight: 21 }}>{refused ? 'Your phone does not allow this app to show notifications. You can allow them in the settings of your phone, under Apps, Easy Learn AI.' : 'A short message on days when you have not learned yet. If you stay away for two weeks, it stops by itself.'}</Text>
            </View>
          </>
        )}
        </Part>
      </>
    ),
    look: (
      <>
        <Part>
        <View style={styles.block}>
          <Titled c={c}>Theme</Titled>
        </View>
        <Segments options={{ auto: 'System', light: 'Light', dark: 'Dark' }} value={settings.theme} onChange={(theme) => change({ theme })} c={c} />
        <View style={{ paddingHorizontal: 16, marginTop: 8 }}>
          <Pressable onPress={openThemes} accessibilityRole="button" style={{ flexDirection: 'row', alignItems: 'center', gap: 12, minHeight: 60, borderRadius: 14, backgroundColor: c.panel, paddingHorizontal: 12 }}>
            <Swatches theme={look} />
            <View style={{ flex: 1 }}><Text style={{ color: c.ink, fontSize: 17, fontWeight: '800' }}>{look.name}</Text><Text style={{ color: c.soft, fontSize: 14, lineHeight: 19 }}>Choose another theme, or make your own</Text></View>
            <Text style={{ color: c.soft, fontSize: 20 }}>›</Text>
          </Pressable>
        </View>
        </Part>
        <Part>
        <View style={styles.block}>
          <Titled c={c}>Movement</Titled>
        </View>
        <Segments options={{ on: 'Things move', off: 'All keep still' }} value={settings.calm ? 'off' : 'on'} onChange={(v) => change({ calm: v === 'off' })} c={c} />

        </Part>
        <Part>
        <View style={styles.block}>
          <Titled c={c}>Portrait or landscape</Titled>
          <Text style={{ color: c.soft, fontSize: 15, lineHeight: 21 }}>{canTurn ? 'For the whole app. In landscape the scenes of a lesson fill the screen.' : 'On this page the app follows the shape of the window. Turn your phone on its side to see the scenes fill the screen.'}</Text>
        </View>
        {canTurn && <Segments options={{ tall: 'Portrait', wide: 'Landscape', auto: 'As I hold it' }} value={settings.screen || 'tall'} onChange={(screen) => change({ screen })} c={c} />}

        </Part>
        <Part>
        <View style={styles.block}>
          <Titled c={c}>Screen</Titled>
          <Text style={{ color: c.soft, fontSize: 15, lineHeight: 21 }}>Keep it on while the app is open, so that it does not go dark in the middle of a lesson. This uses more battery.</Text>
        </View>
        <Segments options={{ on: 'Stay on', off: 'Let it sleep' }} value={settings.awake ? 'on' : 'off'} onChange={(v) => change({ awake: v === 'on' })} c={c} />
        </Part>
      </>
    ),
    captions: (
      <>
        <Part>
        <View style={styles.block}>
          <Titled c={c}>Captions</Titled>
          <Text style={{ color: c.soft, fontSize: 15, lineHeight: 21 }}>The words I am saying, over the scene of a lesson. The CC button in a lesson does the same, and what you choose stays for all lessons.</Text>
        </View>
        <Segments options={{ on: 'Captions on', off: 'Captions off' }} value={settings.captions ? 'on' : 'off'} onChange={(v) => change({ captions: v === 'on' })} c={c} />
        </Part>
        {settings.captions && <Part><CaptionLook c={c} part="box" /></Part>}
      </>
    ),
    colours: (
      <>
        <Part>
        <View style={styles.block}>
          <Titled c={c}>Caption colours</Titled>
          {!settings.captions && <Text style={{ color: c.soft, fontSize: 15, lineHeight: 21 }}>The captions are off. Turn them on under Captions to see these.</Text>}
        </View>
        </Part>
        {settings.captions && <Part><CaptionLook c={c} part="marks" /></Part>}
      </>
    ),
    voice: (
      <>
        <Part>
        <View style={styles.block}>
          <View style={{ flexDirection: 'row', alignItems: 'center', gap: 10 }}><Mascot pose="read" size={56} /><Heading c={c}>Professor Pico's voice</Heading></View>
          {!canSpeak && <Text style={[styles.body, { color: c.soft }]}>This browser cannot speak. The captions carry every word.</Text>}
        </View>
        {canSpeak && <VoiceChoice c={c} few={4} />}
        </Part>
        <Part>
        <View style={styles.block}>
          <Titled c={c}>Quiz questions</Titled>
          <Text style={{ color: c.soft, fontSize: 15, lineHeight: 21 }}>{canSpeak ? 'I can read each question and its answers to you. The speaker button next to a question reads it at any time, as often as you like. The same choice counts for the labs and for the pages that explain a model. Every other page of a lesson has a speaker button too.' : 'This browser cannot speak.'}</Text>
        </View>
        {canSpeak && <Segments options={{ on: 'Read them aloud', off: 'Only when I tap' }} value={settings.readQuiz === false ? 'off' : 'on'} onChange={(v) => change(v === 'on' ? { readQuiz: true, sound: true } : { readQuiz: false })} c={c} />}
        </Part>
        <Part>
        <View style={styles.block}>
          <Titled c={c}>When the app opens</Titled>
          <Text style={{ color: c.soft, fontSize: 15, lineHeight: 21 }}>I greet you in my bubble when the app opens. I say it aloud only if you ask for that here.</Text>
        </View>
        <Segments options={{ off: 'No spoken greeting', on: 'Say hello aloud' }} value={settings.greet === true ? 'on' : 'off'} onChange={(v) => change(v === 'on' ? { greet: true, sound: true } : { greet: false })} c={c} />
        </Part>
      </>
    ),
    backup: (
      <Part>
        <View style={styles.block}>
          <Titled c={c}>Backup</Titled>
          <Text style={{ color: c.soft, fontSize: 15, lineHeight: 21 }}>A backup is one small file with every profile: progress, stars, badges, settings and what was made in the lab. Keep it in a drive or send it to yourself. On a new phone, or after installing the app again, restore it here.</Text>
          <View style={{ gap: 10, marginTop: 12 }}>
            <Button c={c} main title="Save a backup" onPress={save} />
            <Button c={c} title={sure ? 'Yes, replace everything on this phone' : 'Restore from a backup'} onPress={restore} />
            {sure && <Button c={c} title="No, keep what is here" onPress={() => { setSure(false); setNote(''); }} />}
          </View>
          {!!note && <Text accessibilityLiveRegion="polite" style={{ color: c.ink, fontSize: 15, lineHeight: 21, fontWeight: '700', marginTop: 12 }}>{note}</Text>}
        </View>
        {canSignIn && (
          <View style={styles.block}>
            <Titled c={c}>Google Drive</Titled>
            {!sync.email ? (
              <>
                <Text style={{ color: c.soft, fontSize: 15, lineHeight: 21 }}>Sign in with Google and the app keeps the backup in its own folder in your Google Drive, and saves it by itself. The app can see nothing else in your Drive.</Text>
                <View style={{ marginTop: 12 }}><Button c={c} main title="Sign in with Google" onPress={() => drive(async () => { const got = await connect(); if (!got) return 'You did not sign in. Nothing has changed.'; if (got.there) return `Signed in as ${got.email}. Your Drive holds a backup of ${when(got.there.at)}. Restore it, or save this phone over it.`; await saveToDrive(); return `Signed in as ${got.email}. This phone is saved to your Drive.`; })} /></View>
              </>
            ) : (
              <>
                <Text style={{ color: c.soft, fontSize: 15, lineHeight: 21 }}>Signed in as {sync.email}. {sync.at ? `Last saved or restored: ${when(sync.at)}.` : 'Nothing saved from this phone yet.'}</Text>
                <Text style={{ color: c.soft, fontSize: 15, lineHeight: 21, marginTop: 4 }}>{sync.auto === false ? 'It is saved only when you press the button.' : sync.pending ? 'Something is not saved yet. It is saved within moments, or when the app is next opened with a connection.' : 'Everything is saved. A finished quiz is saved at once, other things within half a minute.'}</Text>
                {!!sync.error && sync.auto !== false && <Text style={{ color: c.ink, fontSize: 15, lineHeight: 21, fontWeight: '700', marginTop: 6 }}>The last save by itself did not work: {sync.error} It will be tried again.</Text>}
                {!!sync.newer && <Text style={{ color: c.ink, fontSize: 15, lineHeight: 21, fontWeight: '700', marginTop: 6 }}>Your Drive holds a backup of {when(sync.newer)} that did not come from this phone as it is now. Restore it, or save this phone over it.</Text>}
                <View style={{ gap: 10, marginTop: 12 }}>
                  <Button c={c} main title={sync.newer ? 'Save this phone over it' : 'Save to Drive now'} onPress={() => drive(async () => { const saved = await saveToDrive({ force: true }); return `Saved to your Drive: ${when(saved.at)}.`; })} />
                  <Button c={c} title={sureDrive ? 'Yes, replace everything on this phone' : 'Restore from Drive'} onPress={() => { if (!sureDrive) { setSureDrive(true); setDriveNote('Restoring puts the backup from your Drive in the place of every profile and all progress on this phone.'); return; } setSureDrive(false); drive(async () => { const back = await restoreFromDrive(); return back.none ? 'Your Drive holds no backup yet.' : back.error ? `${back.error} Nothing has changed.` : `Restored from your Drive: ${back.profiles.list.length === 1 ? 'one profile' : `${back.profiles.list.length} profiles`}, ${back.lessons} quiz ${back.lessons === 1 ? 'score' : 'scores'}.`; }); }} />
                  {sureDrive && <Button c={c} title="No, keep this phone as it is" onPress={() => { setSureDrive(false); setDriveNote(''); }} />}
                </View>
                <View accessibilityLabel="Saving to Drive" style={{ marginTop: 12, marginHorizontal: -16 }}><Segments options={{ on: 'Save by itself', off: 'Only when I say' }} value={sync.auto === false ? 'off' : 'on'} onChange={(v) => changeSync({ auto: v === 'on' })} c={c} /></View>
                <View style={{ marginTop: 12 }}><Button c={c} title="Sign out of Google" onPress={() => drive(async () => { await disconnect(); return 'Signed out. The backup stays in your Drive.'; })} /></View>
              </>
            )}
            {busy && <Text style={{ color: c.soft, fontSize: 15, marginTop: 12 }}>Working…</Text>}
            {!!driveNote && !busy && <Text accessibilityLiveRegion="polite" style={{ color: c.ink, fontSize: 15, lineHeight: 21, fontWeight: '700', marginTop: 12 }}>{driveNote}</Text>}
          </View>
        )}
      </Part>
    ),
    sounds: (
      <>
        <Part>
        <View style={styles.block}>
          <Titled c={c}>Music and sounds</Titled>
          <Text style={{ color: c.soft, fontSize: 15, lineHeight: 21 }}>For screens, answers and rewards. They are softer while I speak. My voice has its own group, Voice.</Text>
        </View>
        <Segments options={{ off: 'Off', soft: 'Soft', full: 'Louder' }} value={settings.effects} onChange={(effects) => { change({ effects }); setTimeout(() => sound('right'), 150); }} c={c} />
        </Part>
        <Part>
        <View style={styles.block}>
          <Titled c={c}>Mute everything</Titled>
          <Text style={{ color: c.soft, fontSize: 15, lineHeight: 21 }}>One press turns off my voice, the music and the sounds, and shows the words of a lesson instead. The next press brings back what you had. The same button is at the top of this screen and on the home screen.</Text>
          <View style={{ flexDirection: 'row', marginTop: 10 }}><MuteButton c={c} wordy /></View>
        </View>
        </Part>
      </>
    ),
  };
  return (
    <View style={{ flex: 1, width: two ? Math.min(across, 980) : width, alignSelf: 'center' }}>
      <View style={{ flexDirection: 'row', alignItems: 'center', height: two ? 40 : 48, paddingHorizontal: 8 }}>
        <Pressable onPress={onBack} accessibilityRole="button" accessibilityLabel="Back to lessons" style={{ minWidth: 48, height: 44, paddingHorizontal: 8, justifyContent: 'center' }}>
          <Text style={{ color: c.accent, fontSize: 17, fontWeight: '700' }}>‹ Lessons</Text>
        </Pressable>
        <Text accessibilityRole="header" style={{ flex: 1, color: c.ink, fontSize: 18, fontWeight: '800', textAlign: 'right', paddingRight: 10 }}>Settings</Text>
        <MuteButton c={c} wordy />
      </View>
      <Pager pages={GROUPS.map(([key, name]) => [key, name, `${name} settings`, key])} page={group} onPage={setGroup} c={c} bottom={bottom} row>{pages[group]}</Pager>
    </View>
  );
}
