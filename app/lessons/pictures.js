// The picture of each lesson in lessons/, by its key.
//   Stage    the picture at the top, while it trains
//   Watch    more to see below the speed control (optional)
//   Scores   more to read below the scores (optional)
//   Test     a tab for trying the trained model yourself (optional)
import * as line from './line-picture';
import * as boundary from './boundary-picture';
import * as flowers from './flowers-picture';
import * as clusters from './clusters-picture';
import * as squeeze from './squeeze-picture';
import * as maze from './maze-picture';
import * as chess from './chess-picture';
import * as tree from './tree-picture';
import * as gan from './gan-picture';
import * as diffusion from './diffusion-picture';
import * as letters from './letters-picture';
import * as meanings from './meanings-picture';
import * as mood from './mood-picture';
import * as attention from './attention-picture';
import * as tokens from './tokens-picture';
import * as nextword from './nextword-picture';
import * as rag from './rag-picture';
import * as agent from './agent-picture';

export const PICTURES = { line, boundary, flowers, tree, clusters, squeeze, letters, meanings, mood, attention, maze, chess, gan, diffusion, tokens, nextword, rag, agent };
