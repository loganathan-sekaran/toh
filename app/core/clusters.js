// Finding groups without any labels (k-means). Centres are dropped among the dots, then two
// steps repeat: every dot joins its nearest centre, and every centre moves to the middle of
// its dots.
const { gauss, seededRandom } = require('./nn');

const SHOPPERS = { 3: [[-0.55, 0.5], [0.55, 0.45], [0.0, -0.55]], 4: [[-0.55, 0.55], [0.6, 0.5], [-0.5, -0.5], [0.55, -0.55]], 5: [[-0.65, 0.6], [0.65, 0.6], [0, 0], [-0.6, -0.6], [0.65, -0.6]] };
const apart = (a, b) => (a[0] - b[0]) ** 2 + (a[1] - b[1]) ** 2;

class Clusters {
  constructor(settings, seed = 1) {
    const random = seededRandom(seed);
    this.settings = settings; this.steps = 0;
    const spread = { tight: 0.1, loose: 0.19 }[settings.spread];
    this.points = Array.from({ length: 120 }, (_, i) => {
      const g = i % settings.groups, [a, b] = SHOPPERS[settings.groups][g];
      return { x: [a + spread * gauss(random), b + spread * gauss(random)].map((v) => Math.max(-1, Math.min(1, v))), hidden: g };
    });
    this.centres = this.begin(settings.k, settings.start, random);
    this.belongs = this.points.map(() => -1);
    this.next = 'join'; this.finished = false; this.moved = 0;
  }

  begin(k, start, random) {
    const any = () => this.points[Math.floor(random() * this.points.length)].x.slice();
    const centres = [any()];
    while (centres.length < k) {
      if (start === 'random') { centres.push(any()); continue; }
      // spread out: the next centre is the dot farthest from all the centres so far
      const near = (p) => Math.min(...centres.map((c) => apart(p.x, c)));
      centres.push(this.points.reduce((a, p) => (near(p) > near(a) ? p : a)).x.slice());
    }
    return centres;
  }

  nearest(x) { let at = 0; this.centres.forEach((c, i) => { if (apart(x, c) < apart(x, this.centres[at])) at = i; }); return at; }

  step() {
    if (this.finished) return;
    if (this.next === 'join') {
      const now = this.points.map((p) => this.nearest(p.x));
      this.moved = now.filter((g, i) => g !== this.belongs[i]).length;
      this.belongs = now;
      if (this.moved === 0) this.finished = true;
      this.next = 'move';
    } else {
      this.centres = this.centres.map((c, k) => {
        const mine = this.points.filter((p, i) => this.belongs[i] === k);
        return mine.length ? [0, 1].map((d) => mine.reduce((s, p) => s + p.x[d], 0) / mine.length) : c;
      });
      this.next = 'join';
    }
    this.steps++;
  }

  // The average distance from a dot to its nearest centre.
  scores() { return { distance: this.points.reduce((s, p) => s + Math.sqrt(apart(p.x, this.centres[this.nearest(p.x)])), 0) / this.points.length }; }
  // Whether the groups found are the groups the dots were made from. Only possible to ask
  // because the data is made up: real data has no such answer.
  matches() {
    if (this.belongs[0] < 0 || this.settings.k !== this.settings.groups) return false;
    const names = {};
    return this.points.filter((p, i) => { const k = this.belongs[i]; if (names[k] === undefined) names[k] = p.hidden; return names[k] === p.hidden; }).length >= this.points.length * 0.95
      && new Set(Object.values(names)).size === this.settings.groups;
  }
}

module.exports = { Clusters };
