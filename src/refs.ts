// refs.ts: reference-image picker for the ramp-scenes worker.
// Reads the reference_images table in ramp-db (ramp-db, f3635d12-e2cc-4c81-a747-7bf3b82e7548).
// Used by candidateScenes (which scenes are usable) and runPrompt (which URLs go to Flux).

export interface RefScene {
  refs?: string | null;
  people?: string | null;
  description?: string | null;
}

export interface RefStory {
  airline?: string;
  aircraft?: string;
  title?: string;
  summary?: string;
}

export interface RefDb {
  prepare: (sql: string) => {
    bind: (...args: unknown[]) => {
      first: <T>() => Promise<T | null>;
      all: <T>() => Promise<{ results: T[] }>;
    };
  };
}

// The 24 airlines that have reference sets. Only these get airline refs.
const AIRLINES: Record<string, string[]> = {
  "6E": ["IndiGo"],
  AA: ["American Airlines", "American"],
  AC: ["Air Canada"],
  AF: ["Air France"],
  AI: ["Air India"],
  AK: ["AirAsia", "Air Asia"],
  B6: ["JetBlue", "Jet Blue"],
  BA: ["British Airways", "British"],
  CX: ["Cathay Pacific", "Cathay"],
  DL: ["Delta Air Lines", "Delta"],
  EK: ["Emirates"],
  EY: ["Etihad Airways", "Etihad"],
  FR: ["Ryanair"],
  KL: ["KLM", "KLM Royal Dutch Airlines"],
  LH: ["Lufthansa"],
  MH: ["Malaysia Airlines"],
  NZ: ["Air New Zealand"],
  QF: ["Qantas", "Qantas Airways"],
  QR: ["Qatar Airways", "Qatar"],
  SQ: ["Singapore Airlines", "SIA"],
  TK: ["Turkish Airlines", "Turkish"],
  U2: ["easyJet", "Easyjet"],
  UA: ["United Airlines", "United"],
  WN: ["Southwest Airlines", "Southwest"],
};

const norm = (s: string) => s.toLowerCase().replace(/[^a-z0-9]/g, "");

/** "British Airways (BA)", "BA", "british airways" -> "BA". Unknown airlines -> null. */
export function resolveIata(airline?: string | null): string | null {
  if (!airline) return null;
  const n = norm(airline);
  if (!n) return null;
  for (const [code, names] of Object.entries(AIRLINES)) {
    if (norm(code) === n) return code;
    if (names.some((name) => norm(name) === n)) return code;
  }
  for (const [code, names] of Object.entries(AIRLINES)) {
    for (const name of names) {
      const m = norm(name);
      if (m.length >= 4 && n.includes(m)) return code;
    }
  }
  return null;
}

/** What a scene needs from the reference set, read from its `refs` text and people. */
export function refNeeds(s: RefScene) {
  const r = (s.refs ?? "").toLowerCase();
  const people = `${s.people ?? ""} ${s.description ?? ""}`.toLowerCase();
  const noLivery = /livery (is )?not visible|no livery/.test(r);
  const livery = /livery/.test(r) && !noLivery;
  const aircraftRequired = /aircraft type/.test(r);
  const aircraft = /aircraft/.test(r);
  const cabin = /cabin|seat|interior/.test(r);
  const crew = /uniform|crew/.test(r) || /crew|pilot|flight attendant/.test(people);
  const pilot = /pilot/.test(people) && !/crew|attendant/.test(people);
  const logo = /logo/.test(r);
  return {
    livery,
    aircraft,
    aircraftRequired,
    cabin,
    crew,
    pilot,
    logo,
    airline: livery || cabin || crew,
  };
}

/** Cabin class from the story text. Defaults to economy. */
export function cabinClass(text: string): "first" | "business" | "economy" {
  const t = text.toLowerCase();
  if (/premium economy|premium eco/.test(t)) return "economy";
  if (/first[- ]class|first cabin|\bfirst suite/.test(t)) return "first";
  if (/business|\bbiz\b|club suite|club world|lie[- ]flat/.test(t)) return "business";
  if (/\bsuite\b/.test(t)) return "first";
  return "economy";
}

const aircraftKey = (s: string) => norm(s).replace(/^(boeing|airbus)/, "");

export async function loadAircraftRows(db: RefDb) {
  const r = await db
    .prepare("SELECT aircraft, match, url FROM reference_images WHERE active = 1 AND kind = 'aircraft'")
    .bind()
    .all<{ aircraft: string; match: string; url: string }>();
  return r.results ?? [];
}

/** Story aircraft text ("Boeing 737 MAX 8", "A321neo") -> best aircraft ref row. Exact matches win. */
export function matchAircraft(
  rows: { aircraft: string; match: string; url: string }[],
  aircraft?: string | null,
) {
  if (!aircraft) return null;
  const s = aircraftKey(aircraft);
  const hits = rows.filter((r) => {
    const k = aircraftKey(r.aircraft);
    return k.length > 0 && s.includes(k);
  });
  hits.sort(
    (a, b) =>
      (a.match === "exact" ? 0 : 1) - (b.match === "exact" ? 0 : 1) ||
      aircraftKey(b.aircraft).length - aircraftKey(a.aircraft).length,
  );
  return hits[0] ?? null;
}

/** What this story can get: airline refs (24 airlines only) and aircraft-type ref. */
export async function refAvailability(db: RefDb, story: RefStory) {
  const iata = resolveIata(story.airline);
  let airlineOk = false;
  if (iata) {
    const r = await db
      .prepare("SELECT COUNT(*) AS n FROM reference_images WHERE active = 1 AND iata = ?")
      .bind(iata)
      .first<{ n: number }>();
    airlineOk = (r?.n ?? 0) > 0;
  }
  const aircraftOk = matchAircraft(await loadAircraftRows(db), story.aircraft) !== null;
  return { iata, airlineOk, aircraftOk };
}

/**
 * Used by candidateScenes. Branded livery scenes need one of the 24 airlines.
 * Other airlines keep cabin/crew scenes (unbranded) and aircraft scenes (blank plane).
 * Aircraft-type scenes need a matching aircraft ref.
 */
export function sceneRefsUsable(s: RefScene, avail: { airlineOk: boolean; aircraftOk: boolean }): boolean {
  const need = refNeeds(s);
  if (need.livery && !avail.airlineOk) return false;
  if (need.aircraftRequired && !avail.aircraftOk) return false;
  return true;
}

async function one(db: RefDb, iata: string, kind: string, cabin?: string): Promise<string | null> {
  const sql = cabin
    ? "SELECT url FROM reference_images WHERE active = 1 AND iata = ? AND kind = ? AND cabin_class = ? ORDER BY priority DESC, id ASC LIMIT 1"
    : "SELECT url FROM reference_images WHERE active = 1 AND iata = ? AND kind = ? ORDER BY priority DESC, id ASC LIMIT 1";
  const args = cabin ? [iata, kind, cabin] : [iata, kind];
  const r = await db.prepare(sql).bind(...args).first<{ url: string }>();
  return r?.url ?? null;
}

/** Max reference images per Flux call. More than 3 causes confusion. */
export const MAX_REFS = 3;

/** Logo refs are off: Flux moderation rejected a request that included one, and the livery ref already shows the logo. */
const USE_LOGO_REF = false;

/**
 * Picks up to MAX_REFS reference URLs for this scene.
 * Only what the scene needs. Cabin scenes never get an aircraft ref.
 * Airlines outside the 24 get no livery, cabin or logo refs, so the aircraft ref stays a blank plane.
 */
export async function pickRefs(db: RefDb, story: RefStory, scene: RefScene) {
  const iata = resolveIata(story.airline);
  const need = refNeeds(scene);
  const urls: string[] = [];
  const roles: string[] = [];
  const add = (role: string, url: string | null) => {
    if (url && urls.length < MAX_REFS) {
      urls.push(url);
      roles.push(role);
    }
  };

  if (iata && need.livery) add("airline livery", await one(db, iata, "livery"));

  const aircraftWanted = (need.aircraft || need.aircraftRequired) && !need.cabin;
  if (aircraftWanted) {
    const row = matchAircraft(await loadAircraftRows(db), story.aircraft);
    if (row) add("aircraft type", row.url);
  }

  if (iata && need.cabin) {
    const cls = cabinClass(`${story.title ?? ""} ${story.summary ?? ""}`);
    add(`cabin ${cls}`, (await one(db, iata, "cabin", cls)) ?? (await one(db, iata, "cabin")));
  }

  if (iata && need.crew) {
    add(need.pilot ? "pilot uniform" : "cabin crew uniform", await one(db, iata, need.pilot ? "pilot" : "crew"));
  }

  if (USE_LOGO_REF && iata && need.logo) add("logo lettering", await one(db, iata, "logo"));

  return { urls, roles };
}

/**
 * Appended to the Flux prompt. Empty when no refs are attached.
 * severity "high": the event is shown at reduced severity (slight damage, no injuries, no gore).
 */
export function refInstruction(roles: string[], severity?: string | null): string {
  let text = "";
  if (roles.length > 0) {
    const detail: Record<string, string> = {
      "airline livery": "airline livery (paint scheme, tail and lettering only)",
      "aircraft type": "aircraft type (fuselage length, body shape, wings and engines only; keep its size and proportions)",
    };
    const list = roles.map((r, i) => `image ${i + 1} = ${detail[r] ?? r}`).join("; ");
    text += ` Reference images are attached (${list}). Match each reference exactly for its role. Do not copy faces, names, screen content or registration codes from the references.`;
    const brandedExterior = roles.includes("airline livery") || roles.includes("logo lettering");
    text += brandedExterior
      ? " The only readable text allowed is the airline name and logo exactly as shown on the livery in the references; invent no other text."
      : " No readable text anywhere, no invented signs, names or logos; show a uniform emblem only if it is in the reference.";
    if (roles.includes("aircraft type") && roles.includes("airline livery")) {
      text += " The aircraft must have the body shape of the aircraft-type reference, painted in the livery reference.";
    }
    if (roles.includes("aircraft type") && !roles.includes("airline livery")) {
      text += " Show the aircraft unpainted, plain white, with no airline livery or branding.";
    }
  }
  if (severity === "high") {
    text += " Show the incident at reduced severity: slight damage, slightly displaced parts, no injuries, no blood, no fire, no smoke.";
  }
  return text;
}
