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
import * as gan from './gan-picture';

export const PICTURES = { line, boundary, flowers, clusters, squeeze, maze, gan };
