// Answers the explorer page's requests in the browser, for the website that has no server.
// It gives the same answers as /info, /search and /explore in api.py.
"use strict";

const FOLLOWS_PREFIX = "follows:";
const MAX_TOPN = 100, MAX_PICKED = 20;

/** @param table lines of "did, handle, name, followers in the sample", separated by tabs
 *  @param buffer the length of every vector (float32), then the vectors scaled to int8 */
function createModel(info, table, buffer, getFollows) {
  const n = info.accounts, dim = info.dimensions;
  const lengths = new Float32Array(buffer, 0, n), numbers = new Int8Array(buffer, n * 4, n * dim);
  const rows = table.split("\n").map(line => line.split("\t"));
  if (rows.length !== n || numbers.length !== n * dim) throw new Error("The model's files don't belong together.");
  const followers = Int32Array.from(rows, r => Number(r[3]));
  const lower = rows.map(r => [r[1].toLowerCase(), r[2].toLowerCase()]);
  const byDid = new Map(rows.map((r, i) => [r[0], i])), byHandle = new Map();
  lower.forEach(([handle], i) => {  // most followed first, so that one keeps a shared handle
    if (handle && handle !== "handle.invalid" && !byHandle.has(handle)) byHandle.set(handle, i);
  });
  const scale = new Float32Array(n);  // makes the int8 vectors unit length
  for (let i = 0, at = 0; i < n; i++) {
    let sum = 0;
    for (let d = 0; d < dim; d++, at++) sum += numbers[at] * numbers[at];
    scale[i] = 1 / Math.max(Math.sqrt(sum), 1e-12);
  }

  const unit = i => Float64Array.from(numbers.subarray(i * dim, (i + 1) * dim), v => v * scale[i]);
  const dot = (a, b) => { let s = 0; for (let d = 0; d < a.length; d++) s += a[d] * b[d]; return s; };
  const normalized = v => { const length = Math.max(Math.sqrt(dot(v, v)), 1e-12); return v.map(x => x / length); };
  const mean = vectors => {
    const sum = new Float64Array(dim);
    for (const v of vectors) for (let d = 0; d < dim; d++) sum[d] += v[d] / vectors.length;
    return sum;
  };

  function find(account) {
    const text = account.trim();
    if (text.startsWith("did:")) return byDid.get(text);
    const handle = text.replace(/^@+/, "").toLowerCase();
    return byHandle.get(handle) ?? (handle.includes(".") ? undefined : byHandle.get(`${handle}.bsky.social`));
  }
  function record(i) {
    const [did, handle, name] = rows[i];
    return {did, handle, name, sample_followers: followers[i], key: find(handle) === i ? handle : did};
  }

  function search(text, topn) {
    text = text.trim().replace(/^@+/, "");
    const exact = text ? find(text) : undefined, wanted = text.toLowerCase();
    const found = exact === undefined ? [] : [exact];
    for (let i = 0; i < n && found.length < topn; i++) {
      if (i !== exact && (lower[i][0].includes(wanted) || lower[i][1].includes(wanted))) found.push(i);
    }
    return found.map(record);
  }

  function nearest(query, topn, minFollowers, leaveOut) {
    const q = Float32Array.from(query), best = [];  // sorted, most similar first
    for (let i = 0; i < n; i++) {
      if (followers[i] < minFollowers) continue;
      let s = 0;
      for (let d = 0, at = i * dim; d < dim; d++, at++) s += numbers[at] * q[d];
      s *= scale[i];
      if ((best.length === topn && s <= best[topn - 1][1]) || leaveOut.has(i)) continue;
      let at = best.length;
      while (at > 0 && best[at - 1][1] < s) at--;
      best.splice(at, 0, [i, s]);
      if (best.length > topn) best.pop();
    }
    return best;
  }

  /** Position of each vector on a circle around the center, with similar ones side by side. */
  function circleOrder(vectors, center) {
    const around = vectors.map(v => { const s = dot(v, center); return v.map((x, d) => x - s * center[d]); });
    const gram = around.map(a => around.map(b => dot(a, b)));
    const axes = [];
    for (let k = 0; k < 2; k++) {  // the two main directions, by power iteration
      let v = Float64Array.from(around, (_, i) => Math.sin(i * (k + 1) + 1));
      for (let round = 0; round < 300; round++) {
        for (const a of axes) { const s = dot(v, a); v = v.map((x, i) => x - s * a[i]); }
        v = normalized(Float64Array.from(gram, row => dot(row, v)));
      }
      axes.push(v);
    }
    const size = axes.map(a => Math.sqrt(Math.max(0, dot(a, Float64Array.from(gram, row => dot(row, a))))));
    const angle = around.map((_, i) => Math.atan2(axes[1][i] * size[1], axes[0][i] * size[0]));
    const position = [];
    angle.map((_, i) => i).sort((a, b) => angle[a] - angle[b]).forEach((i, place) => position[i] = place);
    return position;
  }

  const remembered = new Map();
  async function followed(user) {
    if (!remembered.has(user)) {
      const found = (await getFollows(user)).map(did => byDid.get(did)).filter(i => i !== undefined);
      remembered.set(user, found);
    }
    return remembered.get(user);
  }

  async function explore(names, topn, minFollowers) {
    names = names.map(s => s.trim()).filter(Boolean);
    if (!names.length || names.length > MAX_PICKED) throw new Error(`Choose between 1 and ${MAX_PICKED} accounts`);
    const picked = [], units = [], leaveOut = new Set();
    for (const name of names) {
      if (name.startsWith(FOLLOWS_PREFIX)) {
        const user = name.slice(FOLLOWS_PREFIX.length), found = await followed(user);
        if (!found.length) throw new Error(`${user} follows no account that is in the model`);
        picked.push({key: name, handle: user, name: user, based_on: found.length});
        units.push(normalized(mean(found.map(i => unit(i).map(x => x * lengths[i])))));
      } else {
        const i = find(name);
        if (i === undefined) throw new Error(`${name} is not in SocialVec model ${info.model}`);
        picked.push(record(i));
        units.push(unit(i));
        leaveOut.add(i);
      }
    }
    const center = normalized(mean(units)), best = nearest(center, topn, minFollowers, leaveOut);
    const positions = best.length ? circleOrder(best.map(([i]) => unit(i)), center) : [];
    return {picked, matrix: units.map(a => units.map(b => dot(a, b))),
            similar: best.map(([i, similarity], k) => ({...record(i), similarity, position: positions[k]}))};
  }

  const number = (text, low, high) => Math.min(high, Math.max(low, Number.parseInt(text, 10) || 0));
  return async (path, params) => {
    const p = new URLSearchParams(params), topn = number(p.get("topn") ?? "10", 1, MAX_TOPN);
    if (path === "info") return info;
    if (path === "search") return search(p.get("text") ?? "", topn);
    return explore(p.getAll("account"), topn, number(p.get("min_followers") ?? "0", 0, 1e9));
  };
}

async function fetchFollows(user) {
  const dids = [];
  let cursor = "";
  do {
    const p = new URLSearchParams({actor: user, limit: "100", ...(cursor && {cursor})});
    let response;
    try { response = await fetch(`https://public.api.bsky.app/xrpc/app.bsky.graph.getFollows?${p}`); }
    catch { throw new Error("Bluesky could not be reached. Check your connection and try again."); }
    const page = await response.json().catch(() => ({}));
    if (response.status === 429) throw new Error("Bluesky is limiting lookups right now. Try again in a few minutes.");
    if (!response.ok) throw new Error(`Bluesky could not look up ${user}: ${page.message || response.status}`);
    dids.push(...page.follows.map(f => f.did));
    cursor = page.cursor || "";
  } while (cursor && dids.length < 10000);
  return dids;
}

/** Loads the files that `bluesky-socialvec export-web` wrote. */
function loadModel({info, files, bytes}, progress) {
  let received = 0;
  async function load(file) {
    let response;
    try { response = await fetch(file); } catch { response = {ok: false}; }
    if (!response.ok) throw new Error("The model could not be loaded. Reload the page to try again.");
    const count = new TransformStream({transform(chunk, out) {
      received += chunk.length;
      progress(Math.min(1, received / bytes));
      out.enqueue(chunk);
    }});
    return new Response(response.body.pipeThrough(count).pipeThrough(new DecompressionStream("gzip"))).arrayBuffer();
  }
  return Promise.all(files.map(load)).then(([table, vectors]) =>
    createModel(info, new TextDecoder().decode(table), vectors, fetchFollows));
}

if (typeof module !== "undefined") module.exports = {createModel};
