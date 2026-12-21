/* A finite, seeded search over command strings. Only the supplied evaluator sees the course. */
(function () {
  "use strict";

  const BEATS = 24, ROUNDS = 10, BATCH = 100;
  const integer = (n, lo, hi) => Number.isInteger(n) && n >= lo && n <= hi;
  const isPilot = n => integer(n, 0, 3);
  const isId = id => typeof id === "string" && /^s(0|[1-9][0-9]{0,2})$/.test(id);
  const played = c => c.result.path.length - 1;
  // The final contact point records an interrupted command.
  const completed = c => played(c) - Number(c.result.stop === "rock" || c.result.stop === "edge");
  const byScore = (a, b) => b.result.score - a.result.score;

  function check(ok, message) {
    if (!ok) throw new TypeError(message);
  }

  function commands(genes, length) {
    check(Array.isArray(genes) && genes.length === length &&
      [...genes].every(n => integer(n, 0, 4)), "Invalid command sequence");
    return genes.slice();
  }

  // Each birth has a separate stream. A demonstration or a rejected graft
  // cannot shift the random choices made in all subsequent slots.
  function stream(seed, pilot, slot) {
    let state = seed ^ Math.imul(pilot + 1, 0x9e3779b9) ^ Math.imul(slot, 0xc2b2ae35)
      ^ Math.imul(Math.floor(seed / 2**32), 0x85ebca6b);
    return n => {
      state = (state + 0x6d2b79f5) | 0;
      let t = Math.imul(state ^ (state >>> 15), 1 | state);
      t ^= t + Math.imul(t ^ (t >>> 7), 61 | t);
      return Math.floor(((t ^ (t >>> 14)) >>> 0) * n / 2**32);
    };
  }

  function validateBrain(input) {
    check(isPilot(input?.pilot) && Array.isArray(input.skills) &&
      input.skills.length <= 28, "Invalid pilot or skill library");
    const library = new Map();
    for (const s of input.skills) {
      check(isId(s?.id) && !library.has(s.id) && isPilot(s.pilot) && isPilot(s.owner) &&
        integer(s.generation, -1, ROUNDS - 1), "Invalid skill identity");
      const size = s.genes?.length;
      check([3, 6, 12].includes(size) && integer(s.start, 0, BEATS - size) &&
        Array.isArray(s.parts) && s.parts.length === (size === 3 ? 0 : 2) &&
        [...s.parts].every(isId), "Invalid skill shape");
      if (s.generation === -1) {
        check(s.candidateId === null && s.gain === null, "Imported skill cannot claim a local trial");
      } else {
        check(s.pilot === s.owner && typeof s.candidateId === "string" &&
          /^c[1-9][0-9]{2}$/.test(s.candidateId) &&
          Math.floor(Number(s.candidateId.slice(1)) / BATCH) === s.generation &&
          Number.isFinite(s.gain) && s.gain > 0, "Invalid skill discovery");
      }
      library.set(s.id, {id:s.id, pilot:s.pilot, owner:s.owner, generation:s.generation,
        candidateId:s.candidateId, gain:s.gain, start:s.start,
        genes:commands(s.genes, size), parts:s.parts.slice()});
    }
    for (const s of library.values()) {
      s.parts.forEach((id, index) => {
        const child = library.get(id);
        // Strictly decreasing lengths also rule out cycles.
        check(child && child.genes.length * 2 === s.genes.length &&
          (child.generation < s.generation || child.generation === -1) &&
          child.genes.every((n, i) => n === s.genes[i + index * child.genes.length]),
          "Invalid skill dependency");
      });
    }
    return {pilot:input.pilot, genes:commands(input.genes, BEATS), skills:[...library.values()]};
  }

  // A portable brain keeps at most four roots and their complete recipes.
  // A root has at most seven nodes, even after repeated exports and transfers.
  function brain(candidate, skills, throughGeneration = candidate.generation) {
    check(integer(throughGeneration, candidate.generation, ROUNDS - 1), "Invalid generation");
    const known = skills.filter(s => s.generation <= throughGeneration);
    const table = new Map(known.map(s => [s.id, s]));
    const recent = known.filter(s => s.owner === candidate.pilot).reverse();
    const roots = new Set(candidate.skillIds);
    for (const size of [12, 6, 3]) {
      const skill = recent.find(s => s.genes.length === size);
      if (skill && roots.size < 4) roots.add(skill.id);
    }
    for (const s of recent) {
      if (roots.size >= 4) break;
      roots.add(s.id);
    }
    const keep = new Set();
    function include(id) {
      if (keep.has(id)) return;
      keep.add(id);
      table.get(id).parts.forEach(include);
    }
    roots.forEach(include);
    return validateBrain({pilot:candidate.pilot, genes:candidate.genes, skills:known.filter(s => keep.has(s.id))});
  }

  function importSkills(skills, previous) {
    const ids = new Map(previous.skills.map((s, i) => [s.id, "s" + (skills.length + i)]));
    for (const s of previous.skills) {
      skills.push({...s, id:ids.get(s.id), parts:s.parts.map(id => ids.get(id)),
        owner:previous.pilot, generation:-1, candidateId:null, gain:null});
    }
  }

  function explore(draw) {
    const genes = [];
    while (genes.length < BEATS) {
      const move = draw(5), repeat = 1 + draw(3);
      for (let j = 0; j < repeat && genes.length < BEATS; j++) genes.push(move);
    }
    return genes;
  }

  function graft(base, source, start, segment, donors = [], teacher = null, placements = []) {
    const genes = base.genes.slice();
    genes.splice(start, segment.length, ...segment);
    const parents = [...new Set([base.id, ...donors.filter(Boolean)])];
    return {genes, source, start, span:segment.length, parents, teacher, placements};
  }

  function mutate(base, draw, span) {
    const start = draw(Math.min(played(base), BEATS - span + 1));
    const block = Array.from({length:span}, () => draw(5));
    // Guarantee that at least the first replaced command differs.
    block[0] = (base.genes[start] + 1 + draw(4)) % 5;
    return graft(base, "mutate", start, block);
  }

  function breed(group, peer, slot, round, draw) {
    const {elite, last} = group;
    const pick = list => list[draw(list.length)];
    const other = group === peer ? null : peer.pilot;
    // Preserve the leader, and give new material from the last batch a chance.
    const base = slot % 4 === 0 ? elite[0] : draw(5) ? pick(elite) : pick(last);
    if (round === 1 && slot % 10 < group.founders.length) return mutate(group.founders[slot % 10], draw, 3);
    const kind = slot % 10;
    if (kind === 2 || kind === 3) {
      const donor = kind === 2 ? pick(elite) : pick(peer.elite);
      const start = draw(Math.min(played(base), played(donor)));
      const count = 1 + draw(played(donor) - start);
      return graft(base, "cross", start, donor.genes.slice(start, start + count), [donor.id],
        donor.pilot === group.pilot ? null : donor.pilot);
    }
    if (kind === 4 || kind === 7) {
      const donor = kind === 4 ? peer : group;
      if (donor.library.length) {
        const block = pick(donor.library);
        const limit = Math.min(played(base) - 1, BEATS - block.genes.length);
        const start = draw(2) ? Math.min(block.start, limit) : draw(limit + 1);
        return graft(base, "reuse", start, block.genes, [block.candidateId],
          kind === 4 ? other : null, [{id:block.id, start}]);
      }
    }
    if (kind === 5 || kind === 8) {
      const donor = draw(2) ? peer : group;
      for (const size of kind === 8 ? [6, 3] : [3]) {
        const a = pick(group.library.filter(s => s.genes.length === size));
        const b = pick(donor.library.filter(s => s.genes.length === size));
        if (!a || !b) continue;
        const start = draw(Math.min(played(base), BEATS - size * 2 + 1));
        // Each component must contribute a change to the parent's program.
        if (a.genes.every((n, i) => n === base.genes[start + i]) ||
            b.genes.every((n, i) => n === base.genes[start + size + i])) continue;
        return graft(base, "compose", start, a.genes.concat(b.genes), [a.candidateId, b.candidateId],
          donor === group ? null : other, [{id:a.id, start}, {id:b.id, start:start + size}]);
      }
    }
    return mutate(base, draw, kind === 0 || kind === 9 ? 1 : 3);
  }

  // A skill is a tested intervention, not a matching substring. Keep the
  // highest-scoring new block of each length that improved its own parent.
  function discover(group, skills, history) {
    const sizes = new Set();
    for (const c of [...group.last].sort(byScore)) {
      if ((c.source !== "mutate" && c.source !== "compose") || c.span < 3 ||
          sizes.has(c.span) || completed(c) < c.start + c.span) continue;
      const gain = c.result.score - history.get(c.parents[0]).result.score;
      if (!Number.isFinite(gain) || gain <= 0) continue;
      const genes = c.genes.slice(c.start, c.start + c.span);
      if (group.library.some(s => s.genes.join("") === genes.join(""))) continue;
      const skill = {id:"s" + skills.length, pilot:c.pilot, owner:c.pilot,
        generation:c.generation, candidateId:c.id, start:c.start, genes, gain, parts:c.skillIds.slice()};
      skills.push(skill);
      group.library.push(skill);
      sizes.add(c.span);
    }
  }

  function evolve({seed, active = [0,1,2,3], demo = null, prior = [], share = true, evaluate}) {
    check(Number.isSafeInteger(seed) && seed > 0, "Expected a positive seed");
    check(Array.isArray(active) && integer(active.length, 1, 4) &&
      new Set(active).size === active.length && [...active].every(isPilot), "Expected 1–4 unique pilots");
    check(typeof evaluate === "function" && typeof share === "boolean", "Invalid evaluator or sharing mode");
    check(Array.isArray(prior) && prior.length <= active.length, "Invalid prior list");
    const previous = new Map();
    for (const input of prior) {
      const data = validateBrain(input);
      check(active.includes(data.pilot) && !previous.has(data.pilot), "Duplicate or inactive prior");
      previous.set(data.pilot, data);
    }
    if (demo !== null) {
      check(active.includes(demo?.pilot), "Demo must belong to an active pilot");
      commands(demo.genes, BEATS);
    }
    const skills = [], generations = [], history = new Map();
    const groups = active.map((pilot, i) => {
      if (previous.has(pilot)) importSkills(skills, previous.get(pilot));
      return {pilot, seen:new Set(), elite:[], founders:[],
        count:Math.floor(BATCH / active.length) + Number(i < BATCH % active.length),
        library:skills.filter(s => s.owner === pilot)};
    });
    for (let index = 0; index < ROUNDS; index++) {
      const candidates = [];
      for (const group of groups) {
        const {pilot, count, seen} = group;
        const peers = share ? groups.filter(g => g !== group) : [];
        for (let slot = 0; slot < count; slot++) {
          const draw = stream(seed, pilot, index * BATCH + slot);
          let draft;
          if (index === 0 && slot === 0 && demo?.pilot === pilot) {
            draft = {source:"demo", genes:demo.genes.slice()};
          } else if (index === 0 && slot === 1 && previous.has(pilot)) {
            draft = {source:"prior", genes:previous.get(pilot).genes.slice()};
          } else {
            for (let attempt = 0; attempt < 6; attempt++) {
              draft = index && slot !== count - 1 && attempt < 4
                ? breed(group, peers[draw(peers.length)] || group, slot, index, draw)
                : {source:"explore", genes:explore(draw)};
              if (!seen.has(draft.genes.join(""))) break;
            }
          }
          seen.add(draft.genes.join(""));
          const result = evaluate(pilot, draft.genes.slice());
          check(Number.isFinite(result?.score) && typeof result.success === "boolean" &&
            Array.isArray(result.path) && integer(result.path.length, 2, BEATS + 1), "Invalid evaluation");
          const c = {id:"c" + history.size, pilot, generation:index, parents:[], teacher:null,
            start:null, span:0, placements:[], ...draft, result};
          c.uses = c.placements.filter(u => u.start + skills[Number(u.id.slice(1))].genes.length <= completed(c));
          c.skillIds = c.uses.map(u => u.id);
          candidates.push(c);
          history.set(c.id, c);
          if (c.source === "demo" || c.source === "prior") group.founders.push(c);
        }
      }
      // Update all populations together. Nothing born this round could have
      // affected its peers' births in this round.
      for (const group of groups) {
        group.last = candidates.filter(c => c.pilot === group.pilot);
        group.elite = group.elite.concat(group.last).sort(byScore).slice(0, 8);
        discover(group, skills, history);
      }
      generations.push({index, candidates, champions:groups.map(g => g.elite[0])});
    }
    return {generations, champions:generations[ROUNDS-1].champions, skills};
  }

  const api = {evolve, brain, validateBrain};
  if (typeof module !== "undefined" && module.exports) module.exports = api;
  else globalThis.GroveEvolve = api;
})();
