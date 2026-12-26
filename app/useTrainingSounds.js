// A sound when a model starts to train, and one when it has finished. Not for a pause.
import { useContext, useEffect, useRef } from 'react';
import { OnScreen } from './Mascot';
import { sound } from './sounds';

export function useTrainingSounds(playing, done) {
  const seen = useContext(OnScreen), was = useRef({ playing, done });
  useEffect(() => {
    if (seen && playing && !was.current.playing) sound('go');
    if (seen && done && !was.current.done) sound('done');
    was.current = { playing, done };
  }, [playing, done]);
}
