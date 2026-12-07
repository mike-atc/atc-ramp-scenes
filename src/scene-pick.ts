// Scene picking from the ramp-db scene library (D1 binding SCENES).
// Step B (candidates) and step D (parts) of the new image flow.
// The AI picks the scene between the two calls; see docs/scene-pick.md.

export interface SceneDb {
  prepare(sql: string): {
    bind(...values: unknown[]): {
      all<T = Record<string, unknown>>(): Promise<{ results?: T[] }>;
      first<T = Record<string, unknown>>(): Promise<T | null>;
      run(): Promise<unknown>;
    };
  };
}

export type Severity = "low" | "medium" | "high";
const SEV_ORDER: Severity[] = ["low", "medium", "high"];

export interface SceneRow {
  id: number;
  name: string;
  topics: string;
  severity: string;
  shot_type: string;
  shot_type_alt: string | null;
  subject: string;
  description: string;
  place_type: string;
  people: string;
  refs: string;
  must_not_imply: string;
  setups: string;
  tags: string;
  story_blanks: string;
  weight: number;
}

interface OptionRow {
  id: number;
  category: string;
  value: string;
  tags: string;
  weight: number;
}

// ---------- small helpers ----------

export function parseList(value: string | null | undefined, sep: RegExp): string[] {
  return (value ?? "")
    .split(sep)
    .map((s) => s.trim())
    .filter(Boolean);
}

export const sceneTags = (v: string | null | undefined) => parseList(v, /,/).map((t) => t.toLowerCase());
export const optionTags = (v: string | null | undefined) => parseList(v, /;/).map((t) => t.toLowerCase());

export function sceneSetupIds(row: Pick<SceneRow, "setups">): number[] {
  return parseList(row.setups, /,/)
    .map(Number)
    .filter((n) => Number.isInteger(n));
}

/** Severity ranges like "low", "low-medium", "low-high" -> allowed set. */
export function severityAllowed(range: string, severity: Severity): boolean {
  const parts = range
    .toLowerCase()
    .split("-")
    .map((s) => s.trim())
    .filter((s): s is Severity => SEV_ORDER.includes(s as Severity));
  if (!parts.length) return false;
  const lo = SEV_ORDER.indexOf(parts[0]);
  const hi = SEV_ORDER.indexOf(parts[parts.length - 1]);
  const at = SEV_ORDER.indexOf(severity);
  return at >= Math.min(lo, hi) && at <= Math.max(lo, hi);
}

export function weightedPick<T extends { weight?: number }>(items: T[], rnd: () => number = Math.random): T | null {
  if (!items.length) return null;
  const total = items.reduce((s, i) => s + Math.max(1, i.weight ?? 1), 0);
  let r = rnd() * total;
  for (const item of items) {
    r -= Math.max(1, item.weight ?? 1);
    if (r <= 0) return item;
  }
  return items[items.length - 1];
}

export function weightedShuffle<T extends { weight?: number }>(items: T[], rnd: () => number = Math.random): T[] {
  const pool = [...items];
  const out: T[] = [];
  while (pool.length) {
    const pick = weightedPick(pool, rnd)!;
    out.push(pick);
    pool.splice(pool.indexOf(pick), 1);
  }
  return out;
}

const pickOne = <T>(items: T[], rnd: () => number = Math.random): T | null =>
  items.length ? items[Math.floor(rnd() * items.length)] : null;

// ---------- step B: candidate scenes ----------

export interface CandidateInput {
  topic_id: number;
  severity: Severity;
  limit?: number;
  /** include scenes that need airline/aircraft references even if none are stored (they render unbranded) */
  include_unbranded?: boolean;
  airline?: string;
  aircraft?: string;
}

export const COOLDOWN_POSTS = 50;

async function recentSceneIds(db: SceneDb): Promise<number[]> {
  const res = await db
    .prepare("SELECT scene_id FROM posts WHERE scene_id IS NOT NULL ORDER BY created_at DESC LIMIT ?")
    .bind(COOLDOWN_POSTS)
    .all<{ scene_id: number }>();
  return (res.results ?? []).map((r) => r.scene_id);
}

function needsRefs(scene: SceneRow): boolean {
  const tags = sceneTags(scene.tags);
  return (scene.refs ?? "none").trim().toLowerCase() !== "none" || tags.includes("ref");
}

async function hasReferences(db: SceneDb, airline?: string, aircraft?: string): Promise<boolean> {
  if (!airline && !aircraft) return false;
  const row = await db
    .prepare(
      `SELECT COUNT(*) AS n FROM reference_images
       WHERE active = 1 AND (? = '' OR LOWER(airline) = LOWER(?)) AND (? = '' OR LOWER(aircraft) = LOWER(?))`,
    )
    .bind(airline ?? "", airline ?? "", aircraft ?? "", aircraft ?? "")
    .first<{ n: number }>();
  return (row?.n ?? 0) > 0;
}

async function scenesForTopic(db: SceneDb, topicId: number): Promise<SceneRow[]> {
  const res = await db
    .prepare("SELECT * FROM scenes WHERE active = 1 AND topics LIKE ?")
    .bind(`%,${topicId},%`)
    .all<SceneRow>();
  return res.results ?? [];
}

/** True when the scene shows people (hands-only and empty scenes do not count). */
export function hasPeople(s: { people?: string | null }): boolean {
  const p = (s.people ?? "").trim().toLowerCase();
  return p !== "" && !p.startsWith("none") && !p.startsWith("1 hand");
}

/** Subjects and people of the last real posts (rows with a scene), newest first. */
async function recentSceneMix(db: SceneDb): Promise<{ subject: string; people: string | null }[]> {
  const res = await db
    .prepare("SELECT s.subject AS subject, s.people AS people FROM posts p JOIN scenes s ON s.id = p.scene_id WHERE p.scene_id IS NOT NULL ORDER BY p.created_at DESC LIMIT 8")
    .bind()
    .all<{ subject: string; people: string | null }>();
  return res.results ?? [];
}

/** No repeat of the last 3 subjects; no objects when 2 of the last 8 posts were objects. Never empties the pool. */
export function applyVariety<T extends { subject: string }>(list: T[], mix: { subject: string }[]): T[] {
  const last3 = new Set(mix.slice(0, 3).map((r) => r.subject));
  let out = list.filter((s) => !last3.has(s.subject));
  if (out.length < 4) out = list;
  if (mix.filter((r) => r.subject === "Object").length >= 2) {
    const noObj = out.filter((s) => s.subject !== "Object");
    if (noObj.length >= 4) out = noObj;
  }
  return out;
}

/** Candidate list for the AI: at most 3 objects, at least 5 scenes with people when the pool has them. */
export function balanceMix<T extends { subject: string; people?: string | null }>(list: T[], limit: number): T[] {
  const picked: T[] = [];
  let objects = 0;
  for (const s of list) {
    if (picked.length >= limit) break;
    if (s.subject === "Object") {
      if (objects >= 3) continue;
      objects++;
    }
    picked.push(s);
  }
  const want = Math.min(5, list.filter(hasPeople).length);
  const rest = list.filter((s) => !picked.includes(s) && hasPeople(s));
  while (picked.filter(hasPeople).length < want && rest.length) {
    let idx = -1;
    for (let i = picked.length - 1; i >= 0; i--) if (!hasPeople(picked[i])) { idx = i; break; }
    if (idx < 0) break;
    picked[idx] = rest.shift()!;
  }
  return picked;
}

export async function candidateScenes(db: SceneDb, input: CandidateInput, rnd: () => number = Math.random) {
  const limit = Math.min(20, Math.max(3, input.limit ?? 12));
  const recent = new Set(await recentSceneIds(db));
  const refsOk = await hasReferences(db, input.airline, input.aircraft);

  const usable = (s: SceneRow) => {
    if (!severityAllowed(s.severity, input.severity)) return false;
    // High severity is never branded, so an aircraft scene is fine unbranded there.
    if (needsRefs(s) && !refsOk && !input.include_unbranded && input.severity !== "high") return false;
    return true;
  };

  let pool = (await scenesForTopic(db, input.topic_id)).filter(usable);
  let fresh = pool.filter((s) => !recent.has(s.id));
  let note: string | null = null;

  if (fresh.length < 8) {
    // 1) general label of the topic's group
    const topic = await db
      .prepare("SELECT group_name FROM topics WHERE id = ?")
      .bind(input.topic_id)
      .first<{ group_name: string }>();
    if (topic) {
      const general = await db
        .prepare("SELECT id FROM topics WHERE id BETWEEN 110 AND 125 AND group_name = ?")
        .bind(topic.group_name)
        .first<{ id: number }>();
      if (general && general.id !== input.topic_id) {
        const extra = (await scenesForTopic(db, general.id)).filter(usable).filter((s) => !recent.has(s.id));
        fresh = [...fresh, ...extra.filter((s) => !fresh.some((f) => f.id === s.id))];
        if (extra.length) note = `Added general-label scenes (topic ${general.id}).`;
      }
    }
  }
  if (fresh.length < 4) {
    // 2) reuse the least recently used scenes of the topic
    const order = [...recent]; // newest first
    const reuse = pool
      .filter((s) => recent.has(s.id) && !fresh.some((f) => f.id === s.id))
      .sort((a, b) => order.indexOf(b.id) - order.indexOf(a.id)); // oldest use first
    fresh = [...fresh, ...reuse].slice(0, Math.max(4, fresh.length));
    note = (note ? note + " " : "") + "Reused least recently used scenes.";
  }

  const mix = await recentSceneMix(db);
  fresh = applyVariety(fresh, mix);
  // Scenes with people get 3x weight so people show up in about half of the posts.
  const weighted = fresh.map((s) => ({ ...s, weight: Math.max(1, s.weight ?? 1) * (hasPeople(s) ? 3 : 1) }));
  const chosen = balanceMix(weightedShuffle(weighted, rnd), limit);
  return {
    count: chosen.length,
    note,
    scenes: chosen.map((s) => ({
      id: s.id,
      name: s.name,
      description: s.description,
      people: s.people,
      shot_type: s.shot_type,
      shot_type_alt: s.shot_type_alt,
      subject: s.subject,
      must_not_imply: s.must_not_imply,
      story_blanks: s.story_blanks,
      needs_references: needsRefs(s),
    })),
  };
}

// ---------- step D: parts ----------

export interface BuildInput {
  scene_id: number;
  topic_id?: number;
  severity: Severity;
  mood: string;
  news_id?: string;
  headline?: string;
  time_of_day?: string;
  weather?: string;
  region?: string; // SEA, EAsia, SAsia, MidEast, CAsia, Oceania, Pacific, Europe, NAm, Africa, Caribbean
  place_name?: string; // a real place named in the story
  post_date?: string; // ISO date
  dry_run?: boolean; // true = do not write the posts row
  scene_severity?: Severity; // severity used to check the scene range when the library has no scene for the story severity
}

const POSITIVE_MOODS = new Set(["calm", "neutral", "hopeful", "celebratory", "curious"]);

/** Setups that must never be used at a given severity (from the setup rules). */
const SETUP_BLOCK: Record<Severity, number[]> = {
  low: [],
  medium: [5, 17],
  high: [5, 10, 11, 13, 17, 18, 21],
};

const GENERIC_TIMES = ["Sunrise", "Morning", "Midday", "Afternoon", "Golden hour", "Sunset", "Blue hour", "Night"];
const GENERIC_WEATHER = ["Clear", "Partly cloudy", "Overcast", "Light rain", "Haze or smog", "Humid tropical", "Wet ground after rain"];

function listFromSetup(value: string | null | undefined, generic: string[]): string[] {
  const items = parseList(value, /;/);
  if (!items.length || /^all\b/i.test(items[0])) return generic;
  return items;
}

const SHOT_DISTANCE: Record<string, string[]> = {
  wide: ["medium", "far", "very far", "extreme"],
  medium: ["close", "medium"],
  "close-up": ["close"],
  detail: ["close"],
  aerial: ["medium", "far", "very far", "extreme"],
  exterior: ["medium", "far", "very far"],
};

export function fitDistance(options: string[], shots: string[]): string[] {
  const allowed = new Set(shots.flatMap((s) => SHOT_DISTANCE[s.toLowerCase()] ?? []));
  if (!allowed.size) return options;
  const fit = options.filter((o) => [...allowed].some((a) => o.toLowerCase().startsWith(a)));
  return fit.length ? fit : options;
}

export function fitFraming(options: string[], shots: string[]): string[] {
  const lower = shots.map((s) => s.toLowerCase());
  const tight = lower.every((s) => s === "detail" || s === "close-up");
  const wide = lower.every((s) => ["wide", "aerial", "exterior"].includes(s));
  const fit = options.filter((o) => {
    const l = o.toLowerCase();
    if (tight && l.includes("wide establishing")) return false;
    if (wide && l.includes("tight crop")) return false;
    return true;
  });
  return fit.length ? fit : options;
}

function compass(value: string | null | undefined, rnd: () => number): string {
  const v = value ?? "";
  const numbers = (v.match(/\d+/g) ?? []).map(Number);
  if (/any/i.test(v)) return `${Math.floor(rnd() * 360)} degrees`;
  if (/only \(front, sides, rear\)/i.test(v) || /0°, 90°/.test(v)) return `${pickOne([0, 90, 180, 270], rnd)} degrees`;
  if (/forward/i.test(v)) return `${(360 + Math.floor(rnd() * 61) - 30) % 360} degrees (forward)`;
  if (/fixed/i.test(v)) return v;
  return numbers.length ? v : `${Math.floor(rnd() * 360)} degrees`;
}

export async function recentPostValues(db: SceneDb, limit = 20) {
  // Only posts made by this system (they have a scene). Imported Facebook rows are skipped.
  const res = await db
    .prepare("SELECT setup_id, place_id, cast_ids, modifier_ids FROM posts WHERE scene_id IS NOT NULL ORDER BY created_at DESC LIMIT ?")
    .bind(Math.max(limit, 40))
    .all<{ setup_id: number | null; place_id: number | null; cast_ids: string | null; modifier_ids: string | null }>();
  const rows = res.results ?? [];
  const recentRows = rows.slice(0, limit);
  const setupCounts = new Map<number, number>();
  for (const r of rows) if (r.setup_id != null) setupCounts.set(r.setup_id, (setupCounts.get(r.setup_id) ?? 0) + 1);
  return {
    setups: rows.slice(0, 15).map((r) => r.setup_id).filter((n): n is number => n != null), // avoid the last 15
    setupCounts, // use over the last 40, to even out the camera looks
    cast: new Set(recentRows.flatMap((r) => parseList(r.cast_ids, /,/))),
    modifiers: new Set(recentRows.flatMap((r) => parseList(r.modifier_ids, /,/))),
  };
}

/** Pick one item, favouring the ones used least in recent posts. */
export function pickLeastUsed<T extends { id?: string | number }>(items: T[], counts: Map<number, number>, rnd: () => number = Math.random): T | null {
  if (!items.length) return null;
  const w = items.map((i) => 1 / Math.pow(1 + (counts.get(Number(i.id)) ?? 0), 2));
  let r = rnd() * w.reduce((x, y) => x + y, 0);
  for (let i = 0; i < items.length; i++) {
    r -= w[i];
    if (r <= 0) return items[i];
  }
  return items[items.length - 1];
}

const CAST_PLACE_CONTEXT = ["air", "apron", "cab", "cockpit", "road", "hotel", "out"];

function sceneContexts(scene: SceneRow): string[] {
  const t = sceneTags(scene.tags);
  const ctx: string[] = [];
  if (t.includes("hall")) ctx.push("air");
  if (t.includes("apron")) ctx.push("apron", "air");
  if (t.includes("cab")) ctx.push("cab");
  if (t.includes("out")) ctx.push("out");
  if (t.includes("dash") || t.includes("road")) ctx.push("road");
  return ctx;
}

export function optionAllowed(
  opt: Pick<OptionRow, "tags">,
  ctx: { severity: Severity; mood: string; contexts: string[]; weather: string; recent: Set<string>; id: number },
): boolean {
  const tags = optionTags(opt.tags);
  if (ctx.recent.has(String(ctx.id))) return false;
  if (ctx.severity === "high" && !tags.includes("h")) return false;
  const positive = POSITIVE_MOODS.has(ctx.mood.toLowerCase());
  if (tags.includes("p") && (!positive || ctx.severity === "high")) return false;
  if (tags.includes("kids") && (!positive || ctx.severity !== "low")) return false;
  const placeTags = tags.filter((t) => CAST_PLACE_CONTEXT.includes(t));
  if (placeTags.length && ctx.contexts.length && !placeTags.some((t) => ctx.contexts.includes(t))) return false;
  if (tags.includes("rain") && !/rain|storm|wet/i.test(ctx.weather)) return false;
  if (tags.includes("cold") && !/cold|snow|winter|freez/i.test(ctx.weather)) return false;
  if (tags.includes("ref")) return false; // needs airline reference images (not available yet)
  return true;
}

/** Score a staff/group option against the scene text; best match wins. */
const GROUP_HINTS: Record<string, string[]> = {
  Firefighter: ["fire crew", "fire truck", "firefight", "hosing", "fire engine"],
  "Aircraft mechanic": ["engineer", "mechanic", "maintenance"],
  "Ramp or ground crew": ["ground crew", "ramp crew", "ramp worker", "handler"],
  Pilots: ["pilot", "cockpit", "captain"],
  "Cabin crew": ["cabin crew", "flight attendant", "purser"],
  "Flight attendant serving passengers": ["flight attendant", "serving", "trolley"],
  "Airport police": ["police", "officer"],
  Paramedic: ["paramedic", "medic", "stretcher"],
  "Baggage handler": ["baggage handler", "loading bags", "baggage cart"],
  "Security screener": ["screener", "x-ray", "security check"],
  "Border or immigration officer": ["immigration", "passport control", "border"],
};

function groupScore(value: string, sceneText: string): number {
  const hint = (GROUP_HINTS[value] ?? []).some((h) => sceneText.includes(h)) ? 4 : 0;
  const tokens = value
    .toLowerCase()
    .replace(/\(.*?\)/g, "")
    .split(/[^a-z]+/)
    .filter((t) => t.length >= 4 && !["with", "staff", "crew"].includes(t));
  const phrase = value.toLowerCase().replace(/\(.*?\)/g, "").trim();
  return tokens.filter((t) => sceneText.includes(t.replace(/s$/, ""))).length + (sceneText.includes(phrase) ? 3 : 0) + hint;
}

async function pickCast(db: SceneDb, scene: SceneRow, input: BuildInput, weather: string, recent: Set<string>, rnd: () => number) {
  const people = (scene.people ?? "none").toLowerCase();
  if (people.startsWith("none")) return { cast: null as null | Record<string, string>, ids: [] as number[], note: "no people" };

  const handsOnly = /\bhands?\b|\bfeet\b|\bthumb|\bpairs of hands\b/.test(people) && !/crew|agent|handlers|staff|passenger|traveler/.test(people);
  const crowd = scene.subject === "Crowd" || /crowd|\d+-\d+ people/.test(people);
  const staff =
    sceneTags(scene.tags).includes("staff") || /staff|crew|agent|officer|engineer|handler|medic|police|pilot|controller|inspector/.test(people);

  const categories = handsOnly
    ? ["Regional look", "Clothing style", "Clothing color", "Accessory"]
    : [
        staff ? "Group type (staff or other)" : "Group type (traveler)",
        "Regional look",
        "Age band",
        "Gender presentation",
        "Build",
        "Hair",
        "Facial hair",
        "Clothing style",
        "Clothing color",
        "Accessory",
        "Expression",
        "Face visibility",
      ];

  const res = await db
    .prepare(
      `SELECT id, category, value, tags, weight FROM people_options WHERE category IN (${categories.map(() => "?").join(",")})`,
    )
    .bind(...categories)
    .all<OptionRow>();
  const rows = res.results ?? [];

  const contexts = sceneContexts(scene);
  const cast: Record<string, string> = {};
  const ids: number[] = [];
  let kidsGroup = false;
  let staffGroup = false;
  for (const category of categories) {
    if (category === "Clothing style" && staffGroup) continue; // the role defines the uniform
    const options = rows.filter(
      (r) =>
        r.category === category &&
        optionAllowed(r, { severity: input.severity, mood: input.mood, contexts, weather, recent, id: r.id }) &&
        !(!staffGroup && !category.startsWith("Group type") && optionTags(r.tags).includes("staff")) &&
        !(category === "Age band" && /baby|toddler|child|teen/i.test(r.value) && !kidsGroup),
    );
    // Facial hair only sometimes; hands-only and high severity never need faces.
    if (category === "Facial hair" && rnd() < 0.7) continue;
    let pool = options;
    if (category.startsWith("Group type")) {
      const text = `${scene.name} ${scene.people} ${scene.description}`.toLowerCase();
      const scored = options.map((o) => ({ o, sc: groupScore(o.value, text) }));
      const best = Math.max(0, ...scored.map((x) => x.sc));
      if (best === 0) continue; // nothing in the scene names this group: leave it to the scene text
      pool = scored.filter((x) => x.sc === best).map((x) => x.o);
    }
    const pick = weightedPick(pool, rnd);
    if (pick) {
      if (category.startsWith("Group type")) {
        kidsGroup = optionTags(pick.tags).includes("kids");
        staffGroup = optionTags(pick.tags).includes("staff");
      }
      cast[category] = pick.value;
      ids.push(pick.id);
    }
  }
  const note = handsOnly
    ? "hands only: do not show faces"
    : `${input.severity === "high" ? "faces turned away or distant. " : ""}Cast describes the main person; other people stay generic and varied.`;
  return { cast, ids, note };
}

const SAFE_CONDITIONS = new Set(["Pristine and spotless", "Cluttered with carts and bags"]);
const BAD_VEHICLES = new Set(["Fire truck", "Ambulance", "Snow plough", "Seaplane", "Longtail or speedboat"]);
/** Only modifiers that cannot imply facts the story did not state. */
function MODIFIER_OK(r: OptionRow, scene: SceneRow, severity: Severity): boolean {
  const t = sceneTags(scene.tags);
  switch (r.category) {
    case "Ads and screens":
      return !/paper notices|large video wall|generic unbranded ads|tourism posters/i.test(r.value);
    case "Age and finish":
      return /^(Brand new|Modern)/i.test(r.value);
    case "Materials and palette":
      return !/1990s|cinder|brick|plastic/i.test(r.value);
    case "Natural light":
      return true;
    case "Signage script":
      return r.value === "No readable signs";
    case "Condition":
      return severity !== "high" && SAFE_CONDITIONS.has(r.value);
    case "Vehicles and equipment":
      return (t.includes("apron") || t.includes("out")) && !BAD_VEHICLES.has(r.value) && r.value !== "None";
    case "Background aircraft activity":
      return (t.includes("apron") || t.includes("acft")) && r.value !== "None visible";
    default:
      return false;
  }
}

async function pickModifiers(db: SceneDb, input: BuildInput, scene: SceneRow, weather: string, recent: Set<string>, rnd: () => number) {
  const res = await db.prepare("SELECT id, category, value, tags, weight FROM place_modifiers").bind().all<OptionRow>();
  const rows = res.results ?? [];
  const byCategory = new Map<string, OptionRow[]>();
  for (const r of rows) {
    // Seasonal decor needs the post date and region; not wired in v1, so the category is skipped.
    if (!MODIFIER_OK(r, scene, input.severity)) continue;
    const tags = optionTags(r.tags);
    if (input.severity === "high" && !tags.includes("h")) continue;
    if (tags.includes("p") && (!POSITIVE_MOODS.has(input.mood.toLowerCase()) || input.severity === "high")) continue;
    if (tags.includes("rain") && !/rain|storm|wet/i.test(weather)) continue;
    if (tags.includes("acft") && !sceneTags(scene.tags).includes("acft")) continue;
    if (recent.has(String(r.id))) continue;
    if (!byCategory.has(r.category)) byCategory.set(r.category, []);
    byCategory.get(r.category)!.push(r);
  }
  const categories = weightedShuffle([...byCategory.keys()].map((c) => ({ c, weight: 1 })), rnd).map((x) => x.c);
  const count = 2 + Math.floor(rnd() * 3); // 2-4
  const picked: OptionRow[] = [];
  for (const category of categories) {
    if (picked.length >= count) break;
    const pick = weightedPick(byCategory.get(category)!, rnd);
    if (pick) picked.push(pick);
  }
  return picked;
}

const TROPICAL_REGIONS = ["sea", "sasia", "pacific", "caribbean", "africa", "mideast"];
function placeFitsRegion(row: Record<string, string | number>, region: string | undefined): boolean {
  if (!region) return true;
  const text = `${row.spot ?? ""} ${row.description ?? ""}`.toLowerCase();
  if (/palm|tropical|banana|coconut/.test(text) && !TROPICAL_REGIONS.includes(region.toLowerCase())) return false;
  return true;
}

function regionMatches(rowRegion: string, region: string | undefined): boolean {
  const regions = parseList(rowRegion, /;/).map((r) => r.toLowerCase());
  if (!region) return true;
  return regions.includes("any") || regions.includes(region.toLowerCase());
}

export async function buildParts(db: SceneDb, input: BuildInput, rnd: () => number = Math.random) {
  const scene = await db.prepare("SELECT * FROM scenes WHERE id = ? AND active = 1").bind(input.scene_id).first<SceneRow>();
  if (!scene) return { error: "Scene not found.", status: 404 as const };
  if (!severityAllowed(scene.severity, input.scene_severity ?? input.severity)) {
    return { error: `Scene ${scene.id} does not allow severity ${input.severity}.`, status: 400 as const };
  }

  const recent = await recentPostValues(db);

  // --- setup ---
  const setupIds = sceneSetupIds(scene).filter((id) => !SETUP_BLOCK[input.severity].includes(id));
  const setups = setupIds.length
    ? ((
        await db
          .prepare(`SELECT * FROM setup_types WHERE id IN (${setupIds.map(() => "?").join(",")})`)
          .bind(...setupIds)
          .all<Record<string, string>>()
      ).results ?? [])
    : [];
  const mood = input.mood.trim();
  const sceneShots = [scene.shot_type, scene.shot_type_alt ?? ""].map((x) => x.toLowerCase());
  const aerialShot = sceneShots.some((x) => x === "aerial" || x === "exterior");
  const sceneTagList = sceneTags(scene.tags);
  const compatible = (s: Record<string, string>) => {
    const id = Number(s.id);
    if ((id === 12 || id === 4) && !aerialShot) return false; // satellite and drone need an aerial or exterior scene
    if (id === 12 && (scene.subject === "People action" || input.severity !== "high")) return false; // satellite only for high-severity wide events
    if (id === 7 && !sceneTagList.includes("cctv")) return false;
    if ((id === 9) && !sceneTagList.includes("dash") && !sceneTagList.includes("road")) return false;
    return true;
  };
  const moodOk = setups.filter((s) => compatible(s)).filter((s) => {
    const allowed = parseList(s.allowed_moods, /;/).map((m) => m.toLowerCase());
    return !allowed.length || allowed[0] === "all" || allowed.includes(mood.toLowerCase());
  });
  if (!moodOk.length) {
    const std = await db.prepare("SELECT * FROM setup_types WHERE id = 1").bind().first<Record<string, string>>();
    if (std) moodOk.push(std);
  }
  if (!moodOk.length) {
    return {
      error: `No setup fits scene ${scene.id} with severity ${input.severity} and mood ${mood}. Pick another scene or mood.`,
      status: 409 as const,
    };
  }
  // Lo-fi dial: one roll per post decides rough phone-photo looks vs clean looks (60% for tense, urgent or chaotic moods, else 30%).
  const LOFI_SETUPS = new Set([2, 17, 19, 20, 21, 22]);
  const lofiChance = ["tense", "urgent", "chaotic"].includes(mood.toLowerCase()) ? 0.6 : 0.3;
  const wantLofi = rnd() < lofiChance;
  const dialPool = moodOk.filter((s) => LOFI_SETUPS.has(Number(s.id)) === wantLofi);
  const basePool = dialPool.length ? dialPool : moodOk;
  const notRecent = basePool.filter((s) => !recent.setups.includes(Number(s.id)));
  const setup = pickLeastUsed(notRecent.length ? notRecent : basePool, recent.setupCounts, rnd)!;

  // --- camera ---
  const shots = [scene.shot_type, scene.shot_type_alt ?? ""].filter(Boolean);
  const pick = (value: string | null | undefined, generic: string[] = []) => pickOne(listFromSetup(value, generic), rnd) ?? "";
  const timeOfDay = input.time_of_day?.trim() || pick(setup.time_of_day, GENERIC_TIMES);
  // Weather the story does not state stays calm and plain: no snow, storm, rain or haze invented by chance.
  const NEUTRAL_WEATHER = ["Clear", "Partly cloudy", "Overcast"];
  const weather = input.weather?.trim() || pickOne(NEUTRAL_WEATHER, rnd) || "Overcast";
  const camera = {
    device: setup.device,
    lens: pick(setup.lens),
    depth_of_field: pick(setup.depth_of_field),
    shutter_feel: pick(setup.shutter_feel),
    height_angle: pick(setup.height_angle),
    compass_angle: compass(setup.compass_angle, rnd),
    distance: pickOne(fitDistance(parseList(setup.distance, /;/), shots), rnd) ?? "",
    framing: pickOne(fitFraming(parseList(setup.framing, /;/), shots), rnd) ?? "",
    tilt: pick(setup.tilt),
    time_of_day: timeOfDay,
    weather,
    light_type: pick(setup.light_type),
    light_direction: pick(setup.light_direction),
    color_grade: pick(setup.color_grade).replace(/.*(vibrant|saturat|punch|teal|cinematic|high contrast|glow).*/i, "Natural, muted"),
    image_quality: pick(setup.image_quality),
    lens_flaws: pick(setup.lens_flaws),
  };

  // --- place ---
  const placeRows =
    (
      await db
        .prepare("SELECT * FROM places_options WHERE (grp || ' / ' || spot) = ?")
        .bind(scene.place_type)
        .all<Record<string, string | number>>()
    ).results ?? [];
  const regionRows = placeRows.filter(
    (r) => regionMatches(String(r.region ?? "Any"), input.region) && placeFitsRegion(r, input.region),
  );
  // No fallback to places tied to other regions: use region-neutral places, then the full list only as a last resort.
  const neutralRows = placeRows.filter((r) => String(r.region ?? "Any").toLowerCase().split(";").includes("any") && placeFitsRegion(r, input.region));
  const placePool = (regionRows.length ? regionRows : neutralRows.length ? neutralRows : placeRows) as (Record<string, string | number> & { weight?: number })[];
  let place = weightedPick(placePool, rnd) ?? null;
  let placeNote = "";
  if (input.place_name && place) {
    const real = (
      await db
        .prepare("SELECT * FROM places_options WHERE LOWER(real_name) = LOWER(?) AND tags LIKE '%real%'")
        .bind(input.place_name)
        .all<Record<string, string | number>>()
    ).results?.[0];
    if (real && scene.place_type.split(" / ")[0] === real.grp) {
      place = real;
      placeNote = "Real place named in the story: describe only by well-known traits.";
    }
  }
  if (place && input.region && !regionMatches(String(place.region ?? "Any"), input.region)) {
    placeNote = (placeNote + " Place region differs from the story region; keep it generic.").trim();
  }

  // --- modifiers and cast ---
  const modifiers = await pickModifiers(db, input, scene, weather, recent.modifiers, rnd);
  const castResult = await pickCast(db, scene, input, weather, recent.cast, rnd);

  // --- log ---
  let postId: number | null = null;
  if (!input.dry_run) {
    await db
      .prepare(
        `INSERT INTO posts (news_id, headline, topic_id, severity, mood, scene_id, setup_id, cast_ids, place_id, modifier_ids, status)
         VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 'new')`,
      )
      .bind(
        input.news_id ?? null,
        input.headline ?? null,
        input.topic_id ?? null,
        input.severity,
        mood,
        scene.id,
        Number(setup.id),
        castResult.ids.join(","),
        place ? Number(place.id) : null,
        modifiers.map((m) => m.id).join(","),
      )
      .run();
    const row = await db.prepare("SELECT MAX(id) AS id FROM posts").bind().first<{ id: number }>();
    postId = row?.id ?? null;
  }

  const branding = input.severity === "high" ? "unbranded" : "brand only if references are supplied";

  return {
    status: 200 as const,
    post_id: postId,
    scene: {
      id: scene.id,
      name: scene.name,
      description: scene.description,
      shot_type: scene.shot_type,
      shot_type_alt: scene.shot_type_alt,
      people: scene.people,
      must_not_imply: scene.must_not_imply,
      refs: scene.refs,
    },
    setup: { id: Number(setup.id), name: setup.name },
    camera,
    place: place
      ? {
          id: Number(place.id),
          group: place.grp,
          spot: place.spot,
          real_name: place.real_name || null,
          description: place.description,
          note: placeNote || null,
        }
      : null,
    modifiers: modifiers.map((m) => ({ id: m.id, category: m.category, value: m.value })),
    cast: castResult.cast,
    cast_note: castResult.note || null,
    mood,
    severity: input.severity,
    branding,
    rules: {
      no_text_or_logos: true,
      invented_anonymous_people_only: true,
      faces_hidden: input.severity === "high",
    },
  };
}
