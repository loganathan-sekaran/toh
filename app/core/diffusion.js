// A network that makes something new by taking noise away, a little at a time (a diffusion model). It learns from
// real dots into which noise was mixed: it looks at a noisy dot and guesses the noise in it. To make a new dot
// it starts from noise alone and takes away what it guesses, turn after turn.
const { Net, gauss, seededRandom } = require('./nn');
const { SHAPES } = require('./gan');

const BATCH = 64, MADE = 120, WIDE = 1.6, EDGE = 1.7; // WIDE: the real dots are spread as far as the noise is
// How much of the real dot is left when `t` of the way to pure noise is gone. The rest is noise.
const kept = (t) => Math.cos((t * 0.98 * Math.PI) / 2);
const eyes = ([x, y], t) => [x, y, Math.sin(Math.PI * t), Math.cos(Math.PI * t), Math.sin(2 * Math.PI * t), Math.cos(2 * Math.PI * t)];
const apart = (a, b) => Math.hypot(a[0] - b[0], a[1] - b[1]);

class Diffusion {
  constructor(settings, seed = 1) {
    const random = seededRandom(seed), make = SHAPES[settings.shape].make;
    this.settings = settings; this.steps = 0; this.random = random;
    this.net = new Net([6, 32, 32, 2], { hidden: 'tanh' }, random);
    this.real = Array.from({ length: 150 }, () => make(random));
    this.seeds = Array.from({ length: MADE }, () => this.noise()); // the same noise each time, so you can follow each dot
    this.view = settings.turns; // the turn that is shown: 0 is pure noise, the last one is finished
  }
  noise() { return [gauss(this.random), gauss(this.random)]; }

  // One correction: real dots, each with some noise mixed in, and the noise is what has to be guessed.
  step() {
    const make = SHAPES[this.settings.shape].make;
    this.net.learn(Array.from({ length: this.settings.batch || BATCH }, () => {
      const real = make(this.random), t = this.random(), y = this.noise(), a = kept(t), n = Math.sqrt(1 - a * a);
      return { x: eyes(real.map((v, i) => a * WIDE * v + n * y[i]), t), y };
    }), this.settings.rate, this.slow);
    this.steps++;
  }

  // Every turn on the way from noise to the finished dots, each a list of places: turns + 1 lists.
  way() {
    if (this.known && this.known.steps === this.steps) return this.known.lists;
    const { turns } = this.settings, lists = [this.seeds];
    for (let k = turns; k > 0; k--) {
      const t = k / turns, a = kept(t), n = Math.sqrt(1 - a * a), next = kept((k - 1) / turns), rest = Math.sqrt(1 - next * next);
      lists.push(lists[lists.length - 1].map((x) => {
        const guess = this.net.forward(eyes(x, t));
        // what the finished dot would be if the guess were right, and then a little less noise than before
        return x.map((v, i) => next * Math.max(-EDGE, Math.min(EDGE, (v - n * guess[i]) / a)) + rest * guess[i]);
      }));
    }
    this.known = { steps: this.steps, lists: lists.map((list) => list.map((x) => x.map((v) => v / WIDE))) };
    return this.known.lists;
  }
  made() { return this.way()[this.settings.turns]; }

  // `apart` compares the two crowds as in the lesson about forger and detective: 0 means the same crowd.
  scores() {
    const made = this.made(), mean = (A, B) => { let s = 0; for (const a of A) for (const b of B) s += apart(a, b); return s / (A.length * B.length); };
    return {
      apart: Math.sqrt(Math.max(0, 2 * mean(this.real, made) - mean(this.real, this.real) - mean(made, made))),
      covered: this.real.filter((x) => made.some((m) => apart(m, x) < 0.12)).length / this.real.length,
      fits: made.filter((m) => this.real.some((x) => apart(m, x) < 0.12)).length / made.length,
    };
  }
}

module.exports = { Diffusion, kept };
