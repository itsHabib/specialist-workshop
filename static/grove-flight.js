(function () {
  "use strict";

  // Coordinates run right and down. Every action advances one column.
  const beats = 24;
  const left = 110, right = 890, dx = (right - left) / beats;
  const top = 40, bottom = 540;
  const verbs = Object.freeze(["Glide", "Climb", "Dive", "Level", "Aim"]);
  const pilots = Object.freeze([
    {id: "pip", name: "Pip", trait: "Changes direction quickly", carry: .60, sink: 1, wind: 1, up: 13, down: 12, liftCost: .14},
    {id: "moss", name: "Moss", trait: "Resists strong gusts", carry: .79, sink: 1.6, wind: .55, up: 11, down: 10, liftCost: .14},
    {id: "lumi", name: "Lumi", trait: "Climbs on less energy", carry: .73, sink: .6, wind: 1.2, up: 14, down: 12, liftCost: .09},
    {id: "ember", name: "Ember", trait: "Dives the fastest", carry: .70, sink: 1.2, wind: 1.05, up: 11, down: 16, liftCost: .14}
  ].map(Object.freeze));

  // Seed 1 is the authored garden. Other seeds vary terrain and weather,
  // with the same layout at every setting of the breeze control.
  const gardens = [
    {start: 324, end: 246, radius: 34,
      rocks: [[500,285,72]],
      gusts: [[300,315,112,145,-5], [705,250,105,144,4]]},
    {start: 351, end: 213, radius: 30,
      rocks: [[350,333,73], [655,230,70]],
      gusts: [[240,286,105,189,-10], [499,243,115,194,12], [755,305,94,165,-9]]},
    {start: 255, end: 318, radius: 28,
      rocks: [[317,207,91], [505,385,98], [700,210,90]],
      gusts: [[230,235,90,137,8], [407,334,92,139,-7], [606,240,94,142,8]]},
    {start: 266, end: 344, radius: 27,
      rocks: [[391,161,93], [421,408,96], [675,301,76]],
      gusts: [[252,270,124,168,-7], [510,243,115,160,8], [757,365,112,130,-5]]}
  ];

  function integer(value, lo, hi, name) {
    if (!Number.isInteger(value) || value < lo || value > hi) {
      throw new RangeError(name + " must be an integer in " + lo + ".." + hi);
    }
  }

  function world(index = 0, seed = 1, breeze = 0) {
    integer(index, 0, gardens.length - 1, "garden");
    integer(seed, 1, 2147483647, "seed");
    integer(breeze, -2, 2, "breeze");
    const garden = gardens[index];
    let state = Math.imul(seed - 1, 0x9e3779b1);
    function offset(range) {
      state ^= state << 13;
      state ^= state >>> 17;
      state ^= state << 5;
      return Math.round(range * state / 2147483648);
    }
    return {
      index, seed, breeze,
      from: [left, garden.start + offset(18)], to: [right, garden.end + offset(18)],
      radius: garden.radius,
      rocks: garden.rocks.map(([x,y,r]) => ({x: x + offset(14), y: y + offset(16), r: r + offset(5)})),
      gusts: garden.gusts.map(([x,y,rx,ry,power]) => ({
        x: x + offset(17), y: y + offset(26), rx, ry, power: power + offset(2)
      }))
    };
  }

  function point(p) {
    return Array.isArray(p) && p.length === 2 && Number.isFinite(p[0]) && Number.isFinite(p[1]);
  }

  function check(w, pilotIndex) {
    integer(pilotIndex, 0, pilots.length - 1, "pilot");
    integer(w?.breeze, -2, 2, "breeze");
    if (!point(w.from) || w.from[0] !== left || !point(w.to) || w.to[0] !== right ||
        !(w.from[1] > top && w.from[1] < bottom && w.to[1] > top && w.to[1] < bottom) ||
        !(w.radius > 0 && Number.isFinite(w.radius)) || !Array.isArray(w.rocks) || !Array.isArray(w.gusts)) {
      throw new TypeError("invalid garden");
    }
    for (const rock of w.rocks) {
      if (!Number.isFinite(rock?.x) || !Number.isFinite(rock.y) || !Number.isFinite(rock.r) || rock.r <= 0) {
        throw new TypeError("invalid rock");
      }
    }
    for (const gust of w.gusts) {
      if (!Number.isFinite(gust?.x) || !Number.isFinite(gust.y) || !Number.isFinite(gust.power) ||
          !Number.isFinite(gust.rx) || !Number.isFinite(gust.ry) || gust.rx <= 0 || gust.ry <= 0) {
        throw new TypeError("invalid gust");
      }
    }
    return pilots[pilotIndex];
  }

  function windAt(w, x, y) {
    let wind = 1.6 * w.breeze;
    for (const g of w.gusts) {
      const u = (x - g.x) / g.rx, v = (y - g.y) / g.ry;
      wind += g.power * Math.max(0, 1 - u * u - v * v);
    }
    return wind;
  }

  // Level brakes. Aim steers toward the bloom with limited thrust.
  // Neither can see obstacles or anticipate the wind.
  function step(p, v, wind, slope, action) {
    const glide = v * p.carry + p.sink;
    let force = 0;
    if (action === 1) force = -p.up;
    if (action === 2) force = p.down;
    if (action === 3 || action === 4) {
      force = Math.max(-p.up, Math.min(p.down, (action === 3 ? 0 : slope) - glide));
    }
    const dy = Math.max(-31, Math.min(31, glide + force + wind * p.wind));
    const effort = Math.abs(force) * (force < 0 ? p.liftCost : .14);
    const cost = .4 + effort + (action === 4 ? .7 : action === 3 ? .25 : 0);
    return {dy, cost};
  }

  // Earliest contact on the whole segment, including tangency between beats.
  function hit(rock, x, y, dy) {
    const u = x - rock.x, v = y - rock.y;
    const outside = u * u + v * v - rock.r * rock.r;
    if (outside <= 0) return 0;
    const toward = -u * dx - v * dy;
    if (toward <= 0) return Infinity;
    const length2 = dx * dx + dy * dy;
    const discriminant = toward * toward - length2 * outside;
    return discriminant < 0 ? Infinity : (toward - Math.sqrt(discriminant)) / length2;
  }

  function fly(w, pilotIndex, genes) {
    const p = check(w, pilotIndex);
    if ((!Array.isArray(genes) && !(genes instanceof Uint8Array)) || genes.length !== beats) {
      throw new TypeError("expected 24 actions");
    }
    for (let i = 0; i < beats; i++) integer(genes[i], 0, verbs.length - 1, "action");

    const path = [w.from.slice()], times = [0];
    let x = left, y = w.from[1], v = 0, time = 0, energy = 0;
    let stop = null, rockIndex = -1;
    for (let i = 0; i < beats; i++) {
      const action = genes[i], slope = (w.to[1] - y) / (beats - i);
      const {dy, cost} = step(p, v, windAt(w, x, y), slope, action);
      let fraction = 1;
      if (y + dy <= top || y + dy >= bottom) {
        fraction = ((dy < 0 ? top : bottom) - y) / dy;
        stop = "edge";
      }
      for (let j = 0; j < w.rocks.length; j++) {
        const t = hit(w.rocks[j], x, y, dy);
        if (t <= fraction) {
          fraction = t;
          stop = "rock";
          rockIndex = j;
        }
      }
      // Stop charging energy and time at the first contact.
      energy += fraction * cost;
      time += fraction * .12 * Math.sqrt(1 + dy * dy / (dx * dx));
      x += dx * fraction;
      y += dy * fraction;
      v = dy;
      path.push([x, y]);
      times.push(time);
      if (stop) break;
    }
    const gap = Math.sqrt((x - right) ** 2 + (y - w.to[1]) ** 2);
    if (!stop) stop = gap <= w.radius ? "landed" : "miss";
    const success = stop === "landed";
    // Misses earn up to 800. Even the costliest landing spends under
    // 81 energy and 4 seconds, with at most 30 points lost for accuracy.
    const score = success ? 1000 - energy - 4 * time - 30 * (gap / w.radius)
                          : 550 * (x - left) / (right - left) + 250 * Math.max(0, 1 - gap / (right - left));
    return {path, times, success, stop, rockIndex, score, energy, time, gap};
  }

  // Fit a gesture one beat at a time using the very same controls as a
  // replay. The teacher can miss or crash. It never steers around hazards.
  function teach(w, pilotIndex, points) {
    const p = check(w, pilotIndex);
    if (!Array.isArray(points)) throw new TypeError("expected a path");
    for (const xy of points) if (!point(xy)) throw new TypeError("invalid path point");
    const marks = new Map([w.from, w.to]);
    for (const [x, y] of points) {
      if (x > left && x <= right) marks.set(x, Math.max(top, Math.min(bottom, y)));
    }
    const line = Array.from(marks).sort((a, b) => a[0] - b[0]);
    let j = 1, y = w.from[1], v = 0;
    const genes = [];
    for (let i = 0; i < beats; i++) {
      const x = left + i * dx;
      while (line[j][0] < x + dx) j++;
      const [x0, y0] = line[j - 1], [x1, y1] = line[j];
      const target = y0 + (y1 - y0) * (x + dx - x0) / (x1 - x0);
      const wind = windAt(w, x, y), slope = (w.to[1] - y) / (beats - i);
      let best = Infinity, command, motion;
      for (let action = 0; action < verbs.length; action++) {
        const {dy} = step(p, v, wind, slope, action);
        const error = Math.abs(y + dy - target);
        if (error < best) {
          best = error;
          command = action;
          motion = dy;
        }
      }
      genes.push(command);
      v = motion;
      y += motion;
    }
    return genes;
  }

  const api = Object.freeze({beats, verbs, pilots, world, fly, teach});
  if (typeof module !== "undefined" && module.exports) module.exports = api;
  else globalThis.GroveFlight = api;
})();
