// The models that are explained before they are trained: { lesson: { pages, About } }. See Meet.js for the screen.
import { Text } from 'react-native';
import { Diagram } from '../Diagram';
import { About as Neuron, Rates } from '../lessons/line-picture';
import LINE from '../lessons/line-model';
import MODELS from './models';

// Where weights go down a valley of error, the page about the learning rate shows three such ways down.
const Valleys = ({ wide, c }) => <><Rates bare wide={wide} c={c} /><Text style={{ color: c.soft, fontSize: 14, lineHeight: 19, marginTop: 4 }}>The deeper in the valley, the smaller the error. Each dot is one correction.</Text></>;
const drawn = (model, valley) => ({ pages: model.pages, About: (given) => { const rates = valley && given.page.name === 'Learning rate'; return <>{!(rates && given.tight) && <Diagram model={model} {...given} />}{rates && <Valleys {...given} />}</>; } });
export const MEET = { line: { pages: LINE, About: Neuron }, ...Object.fromEntries(Object.entries(MODELS).map(([key, model]) => [key, drawn(model, key !== 'maze')])) };
