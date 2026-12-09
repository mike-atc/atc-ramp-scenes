// Full image-prompt job: label -> candidates -> AI pick -> parts -> AI write -> log.
import { pickRefs, refAvailability, refInstruction, type RefDb } from "./refs";
import { buildParts, candidateScenes, hasPeople, severityAllowed, type SceneDb, type Severity } from "./scene-pick";

export interface PromptEnv {
  SCENES: D1Database;
  OPENROUTER_API_KEY?: string;
  LABEL_MODEL?: string;
  WRITE_MODEL?: string;
  PICK_MODEL?: string;
}

export interface StoryInput {
  news_id?: string;
  title: string;
  caption?: string;
  summary?: string;
  airline?: string;
  aircraft?: string;
  region?: string;
  dry_run?: boolean;
}

const MOODS = ["calm", "neutral", "hopeful", "celebratory", "curious", "tense", "urgent", "chaotic", "somber"];
const SEVS: Severity[] = ["low", "medium", "high"];

async function llm(env: PromptEnv, model: string, system: string, user: string, maxTokens = 900, effort = "none"): Promise<Record<string, unknown>> {
  if (!env.OPENROUTER_API_KEY) throw new Error("OPENROUTER_API_KEY is not set.");
  let lastRaw = "";
  for (let attempt = 0; attempt < 2; attempt++) {
    const res = await fetch("https://openrouter.ai/api/v1/chat/completions", {
      method: "POST",
      headers: { authorization: `Bearer ${env.OPENROUTER_API_KEY}`, "content-type": "application/json" },
      body: JSON.stringify({
        model,
        max_tokens: maxTokens,
        temperature: 0.4,
        reasoning: { effort },
        response_format: { type: "json_object" },
        messages: [
          { role: "system", content: system },
          { role: "user", content: user },
        ],
      }),
    });
    if (!res.ok) {
      if (attempt === 1) throw new Error(`OpenRouter ${res.status}: ${(await res.text()).slice(0, 200)}`);
      continue;
    }
    const data = (await res.json()) as { choices?: { message?: { content?: string } }[] };
    const raw = data.choices?.[0]?.message?.content ?? "";
    lastRaw = raw || JSON.stringify(data).slice(0, 300);
    const m = raw.match(/\{[\s\S]*\}/);
    if (m) {
      try {
        return JSON.parse(m[0]) as Record<string, unknown>;
      } catch {
        /* retry */
      }
    }
  }
  throw new Error(`Model did not return valid JSON: ${lastRaw.slice(0, 300)}`);
}

const storyText = (s: StoryInput) =>
  `TITLE: ${s.title}\nCAPTION: ${s.caption ?? ""}\nSUMMARY: ${(s.summary ?? "").slice(0, 1500)}`;

// Hard bans apply to every story. Everything else is allowed when the story states it.
const HARD_BANS =
  "Never show: blood, wounds or injuries, weapons drawn, physical contact in an attack, a child or baby who is hurt, grabbed, struck or in direct physical danger, a dead body, nudity, a recognizable real person, a readable name or number.";

// For conflict, crime, assault and unrest stories: show the tension, never the harm.
const SOFTEN =
  "Soften every conflict: show the angry or aggressive person from behind, in silhouette, or as a blurred foreground shape; keep faces turned away; use shallow focus, slight motion blur or a long exposure on a raised arm or turning body; shoot over a shoulder, through a seat gap or from a distance; hands only or cropped at the shoulders is fine. Calm people in the scene stay sharp. No contact, no injury.";

// Every picture needs one eye-catching focal point. Damage the camera, never the subject.
const HOOK =
  "The scene needs one clear hook that catches the eye at phone-thumbnail size: a person doing something, an unusual action, something out of place, scale (an aircraft or crowd close up), or a standoff, tied to the story. The hook fills about a quarter of the frame or more and is the sharpest part of the picture. It is never an empty place, a prop alone, or a small distant object.";

/** Fit score below this means the library has no good scene and a new one is written. */
const WITNESS =
  "For a confrontation or incident, use the witness shot: the main person seen from behind in the foreground, the other party facing the camera a few steps away, and three to five bystanders who each do one simple, repeated thing (hold up phones, hold cameras, point a blank microphone). People stand, sit, walk, lean, carry bags or hold phones the way people do in real life; no staged or twisted poses, and each person has two arms and two hands.";
const POSES =
  "Natural poses only: standing with weight on one leg, sitting with a bag on the lap, leaning on a rail or wall, walking while looking at a phone, holding a coffee, pulling a plain suitcase by its handle, queueing with arms folded. Keep each person's hands in simple, visible positions. Luggage stands apart from other luggage and people, never overlapping or fused.";
const BLANKS =
  "Microphones, badges, lanyards, flags and screens are plain and blank. Never any letters, numbers or symbols anywhere.";
const LOFI_FRAMING =
  "For a lo-fi or witness camera, let the framing be a little accidental, as if the person did not plan it: the subject slightly off-centre, a cropped shoulder, a hand or a seat edge at one border, a slight tilt, auto-exposure that is a bit too bright or too dark, one colour cast (warm indoor bulbs or cool fluorescent) and visible noise. The hook stays large and sharp enough to read at thumbnail size.";

const MIN_FIT = 7;

// ---------- A. label ----------
async function label(env: PromptEnv, db: SceneDb, story: StoryInput) {
  const topics =
    ((await db.prepare("SELECT id, name, definition FROM topics ORDER BY id").bind().all<{ id: number; name: string; definition: string }>()).results ?? []);
  const list = topics.map((t) => `${t.id} | ${t.name} | ${t.definition}`).join("\n");
  const system = `You label one travel-news story for image selection. Return one JSON object only.
Fields: topic_id (integer from the list), severity ("low"|"medium"|"high"), mood (one of: ${MOODS.join(", ")}), time_of_day (only if the story states it, else ""), weather (only if the story states it, else ""), region (SEA, EAsia, SAsia, MidEast, CAsia, Oceania, Pacific, Europe, NAm, Africa, Caribbean, or "" if unclear), place_name (a real airport or landmark named in the story, else ""), suggested_topic (only if you used a general label 110-125, else "").
Rules: one topic only; read title plus summary; label a disruption by its cause, except crash (33) and runway or ground incident (36); planned schedule news stays a route topic; a probe about an incident takes that incident's topic; a new rule takes the rule's topic; a specific topic beats a broad one; mixed story = the headline's main event. Use a general label (110-125) only if no specific topic fits.
Severity: high = deaths, serious injury, crash, attack, hijack, major emergency; medium = disruption, delay, strike, security or safety issue with no harm to people; low = everything else (deals, routes, guides, business, features).
Topic list (id | name | definition):
${list}`;
  const out = await llm(env, env.LABEL_MODEL ?? "anthropic/claude-haiku-5.5", system, storyText(story), 500);
  const topicId = Number(out.topic_id);
  const known = topics.find((t) => t.id === topicId);
  const severity = SEVS.includes(String(out.severity).toLowerCase() as Severity) ? (String(out.severity).toLowerCase() as Severity) : "low";
  const mood = MOODS.includes(String(out.mood).toLowerCase()) ? String(out.mood).toLowerCase() : "neutral";
  return {
    topic_id: known ? topicId : 125,
    topic_name: known?.name ?? "General other",
    severity,
    mood: mood.charAt(0).toUpperCase() + mood.slice(1),
    time_of_day: String(out.time_of_day ?? "").trim(),
    weather: String(out.weather ?? "").trim(),
    region: String(out.region ?? "").trim() || story.region || "",
    place_name: String(out.place_name ?? "").trim(),
    suggested_topic: String(out.suggested_topic ?? "").trim(),
  };
}

// ---------- C. pick scene ----------
async function pickScene(
  env: PromptEnv,
  story: StoryInput,
  scenes: { id: number; name: string; description: string; people: string; must_not_imply: string; subject?: string }[],
  relaxed = false,
) {
  const system = `You choose the photo scene for a news post. Return one JSON object: {"scene_id": <id or null>, "fit": <0-10>, "reason": "<one short sentence>"}.
fit = how well the scene shows the story's main moment (10 = exactly it, 5 = same place or topic only, 0 = unrelated). An empty place or a prop with no people scores at most 4 when the story is about people. A scene with no clear eye-catching focal point (an empty place, a prop, a tiny distant subject) scores at most 5.
Pick the scene that best fits the story. Facts the story states are allowed in the picture. REJECT a scene only if it adds a fact the story does not state (a cause, blame, casualties, an arrest, a delay, a closure, crowd size, who is helping whom, number of items) or breaks this hard ban: ${HARD_BANS} Each scene's must_not_imply is only a hint about facts to avoid; ignore the parts the story itself states. Read the story carefully and check exactly who is affected (a passenger, a crew member, the captain, a child) and reject scenes that show a different person in that role. Prefer a scene set where the story happens: airside (apron, runway, tower, aircraft) for air traffic, radar, runway or flight operations stories; terminal interior only when passengers inside the terminal are the story. Reject a scene whose place does not match where the story happens. Prefer scenes with people doing something, or a striking place, over objects. Pick an Object scene only when it is a specific, unexpected fit to a concrete detail of the story; avoid the obvious literal prop (calendar, passport, gavel, boarding pass, map, stack of papers) unless nothing else fits.${
    relaxed
      ? " No scene is a perfect fit, so choose the closest one that does not contradict the story (wrong person in the role, a different cause, a wrong kind of place). Generic details and small implied facts are acceptable. Return null only if every scene contradicts the story."
      : " If none is safe, return null."
  }`;
  const user = `${storyText(story)}\n\nCANDIDATE SCENES:\n${scenes
    .map((s) => `#${s.id} ${s.name}${s.subject ? ` [${s.subject}]` : ""}\n  ${s.description}\n  people: ${s.people}\n  must not imply: ${s.must_not_imply}`)
    .join("\n")}`;
  const out = await llm(env, env.PICK_MODEL ?? "anthropic/claude-sonnet-5.5", system, user, 2500, "low");
  const id = Number(out.scene_id);
  return { id: scenes.some((s) => s.id === id) ? id : null, reason: String(out.reason ?? ""), fit: Number(out.fit ?? 0) };
}


// ---------- C2. write a new scene when the library has no good fit ----------
async function writeScene(
  env: PromptEnv,
  db: SceneDb,
  story: StoryInput,
  lab: { topic_id: number; severity: Severity },
  avail: { airlineOk: boolean; aircraftOk: boolean } = { airlineOk: false, aircraftOk: false },
) {
  const places = (
    (await db.prepare("SELECT id, grp, spot, description FROM places_options WHERE grp != 'Real place' ORDER BY id").bind().all<{ id: number; grp: string; spot: string; description: string }>())
      .results ?? []
  );
  if (!places.length) throw new Error("No places to build a scene on.");
  const refMenu = [
    avail.airlineOk && 'livery (the aircraft exterior with the airline paint, tail and name is visible)',
    avail.airlineOk && "cabin (the seats and cabin interior of the airline)",
    avail.airlineOk && "crew (a flight attendant in the airline uniform)",
    avail.airlineOk && "pilot (a pilot in the airline uniform)",
    avail.airlineOk && "logo (the airline logo is clearly visible on a vehicle or wall)",
    avail.aircraftOk && "aircraft (the aircraft type is visible, e.g. through a window or in the background)",
  ].filter(Boolean) as string[];
  const refRule = refMenu.length
    ? `Reference photos of the story's airline exist. When the story is about the airline's aircraft, cabin, crew or pilots, make the scene show them and list what the picture needs in "uses": ${refMenu.join("; ")}. Pick only what the picture clearly shows; use [] if none. Never name the airline in the scene: the reference photos carry the branding. Describe the aircraft, cabin or uniform only as "the airline's". Do not describe colors, livery or logo details yourself.`
    : `No reference photos exist: show no airline branding or aircraft models, and use [] for "uses".`;
  const system = `You write one new photo scene for a news post about air travel. Return one JSON object:
{"place_id": <id from the list>, "name": "<short scene name>", "uses": ["livery"|"cabin"|"crew"|"pilot"|"logo"|"aircraft"], "subject": "People action"|"Object"|"Crowd"|"Place", "shot_type": "Close"|"Medium"|"Wide", "people": "<who is in the picture, how many, which way they face>", "description": "<2-3 sentences of what a camera sees: the place, who is doing what, the key details that tell the story>", "must_not_imply": "<facts the story does NOT state that this picture must not suggest>"}.
Choose the place where the story happens (the setting only), then add the action and details so the picture shows what happened in the story. Show the story's main moment with people when the story is about people. ${HOOK} Name the hook first in the description. ${WITNESS} ${POSES} Invented anonymous people only. No readable text. ${refRule} ${HARD_BANS} ${SOFTEN}`;
  const user = `${storyText(story)}\n\nPLACES:\n${places.map((p) => `#${p.id} ${p.grp} / ${p.spot}: ${p.description}`).join("\n")}`;
  const out = await llm(env, env.WRITE_MODEL ?? env.LABEL_MODEL ?? "anthropic/claude-haiku-5.5", system, user, 900);
  const place = places.find((p) => p.id === Number(out.place_id));
  const description = String(out.description ?? "").trim();
  if (!place || description.length < 40) throw new Error("Scene writer returned an unusable scene.");
  const subject = ["People action", "Object", "Crowd", "Place"].includes(String(out.subject)) ? String(out.subject) : "People action";
  const shot = ["Close", "Medium", "Wide"].includes(String(out.shot_type)) ? String(out.shot_type) : "Medium";
  const name = String(out.name ?? "Generated scene").slice(0, 80);
  const allowed = new Set<string>(refMenu.map((m) => m.split(" ")[0]));
  const uses = (Array.isArray(out.uses) ? (out.uses as unknown[]) : []).map(String).filter((u) => allowed.has(u));
  const refParts: string[] = [];
  if (uses.includes("livery")) refParts.push("Aircraft livery.");
  else if (uses.includes("aircraft")) refParts.push("Aircraft (background).");
  if (uses.includes("cabin")) refParts.push("Cabin interior.");
  if (uses.includes("crew") || uses.includes("pilot")) refParts.push(uses.includes("pilot") && !uses.includes("crew") ? "Pilot uniform." : "Flight attendant uniform.");
  if (uses.includes("logo")) refParts.push("Airline logo.");
  const refsText = refParts.join(" ") || "none";
  const sceneTags = `,generated,${refParts.length ? "ref," : ""}${uses.includes("livery") || uses.includes("aircraft") ? "acft," : ""}`;
  let peopleText = String(out.people ?? "").slice(0, 200) || "Invented anonymous people.";
  if (uses.includes("pilot") && !/pilot/i.test(peopleText)) peopleText = `1 pilot. ${peopleText}`.slice(0, 200);
  // Soft setups for a generated scene: press photo, passenger phone, moody night, 35mm film. Severity range covers the story's own level.
  await db
    .prepare(
      `INSERT INTO scenes (name, topics, severity, shot_type, shot_type_alt, subject, description, place_type, people, refs, must_not_imply, setups, tags, story_blanks, active, weight)
       VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ',1,2,6,13,20,22,', ?, 'none', 1, 1)`,
    )
    .bind(
      name,
      `,${lab.topic_id},`,
      lab.severity === "low" ? "low-medium" : lab.severity === "medium" ? "low-high" : "medium-high",
      shot,
      shot === "Wide" ? "Medium" : "Wide",
      subject,
      description,
      `${place.grp} / ${place.spot}`,
      peopleText,
      refsText,
      String(out.must_not_imply ?? "").slice(0, 300),
      sceneTags,
    )
    .run();
  const row = await db.prepare("SELECT MAX(id) AS id FROM scenes").bind().first<{ id: number }>();
  if (!row?.id) throw new Error("Could not read the new scene id.");
  return { id: row.id, reason: `Wrote a new scene on "${place.spot}": ${name}.` };
}

// ---------- E. write prompt ----------
async function writePrompt(env: PromptEnv, story: StoryInput, pkg: Awaited<ReturnType<typeof buildParts>> & { status: 200 }, roles: string[] = []) {
  const branded = roles.some((r) => r === "airline livery" || r === "logo lettering" || r === "cabin crew uniform" || r === "pilot uniform" || r.startsWith("cabin "));
  const system = `You write one photographic image prompt (about 150 words, plain prose, one paragraph) for an image model. Return JSON: {"prompt": "..."}.
Order: camera and look (device, lens, framing, distance, height and angle, depth of field, shutter feel, color grade, image quality, lens flaws); the subject and action from the scene; the place and modifiers; the people (count, look, expression, pose); light and weather; the mood shown visually, never as an emotion word.
Rules: describe only what a camera would see. Use the scene description as the base; do not add facts missing from the story (no cause, blame, casualties, counts, delays). Keep to about 5 to 8 distinct props. Do not name the scene, topic or setup. ${branded ? "Reference photos define the airline look, so name no airline and no aircraft model; call it the airline's aircraft, cabin or uniform and describe no colors, livery or logo details." : "Do not mention airlines or aircraft models; aircraft are plain white and unbranded."} Everyone in the picture is an invented anonymous person. Do not add sports gear or odd props (surfboards, skis, golf bags, instruments) unless the story mentions them; luggage is plain. Where the cast lists a role, a gender or an age, use it for the main person only; other people stay generic. If the scene says hands only, show no faces. Keep light and weather coherent: if the package gives conflicting light details (for example night with sunrise, or infrared with daylight), use the time of day and drop the clashing detail. Use only elements in the package; add nothing region-specific (palms, snow, temples) unless the package says so. Screens, boards and signs are present only as unreadable blurs. Make it a modern, clean, well-kept place: never add wear, scuffs, grime, peeling paint, tape or paper notices unless the package says so. Use natural, muted, true-to-life colors like an unedited phone or camera file: no saturated or glowing color, no teal-and-orange, no golden god rays, no dramatic lens flare, no HDR look; screens are dark, blank or heavily blurred, never colorful. Never put posters, advertisements, wall graphics, forms, tickets, bag tags, boarding passes or documents in the picture, ${branded ? "and never describe a tail, livery or airline colors yourself; the reference photos supply them." : "and never describe a tail, livery or airline colors anywhere; if the scene needs a surface like that, make it plain blank white or turned away from the camera."} Do not use these words: logo, watermark, text, cinematic, stunning, beautiful, hyper-realistic, 8k, masterpiece. Do not restate negatives in the prose; the exclusions are appended separately. Keep the scene's main subject (its hook) large, in focus and easy to read at thumbnail size; any blur, tilt, window droplets, foreground obstruction or cropping stays at the edges and never covers it. If the scene shows conflict, anger or confrontation, apply this: ${SOFTEN} ${HARD_BANS} ${BLANKS} ${POSES} If the setup is a phone, video grab, scanned print, forwarded screenshot or film camera: ${LOFI_FRAMING}`;
  const user = `STORY: ${story.title}\n${story.caption ?? ""}\n\nPACKAGE:\n${JSON.stringify(
    {
      scene: pkg.scene,
      camera: pkg.camera,
      place: pkg.place,
      modifiers: pkg.modifiers,
      cast: pkg.cast,
      cast_note: pkg.cast_note,
      mood: pkg.mood,
      severity: pkg.severity,
    },
    null,
    1,
  )}`;
  const out = await llm(env, env.WRITE_MODEL ?? env.LABEL_MODEL ?? "anthropic/claude-haiku-5.5", system, user, 700);
  let text = String(out.prompt ?? "").replace(/\s+/g, " ").trim();
  if (text.length < 80) throw new Error("Writer returned an empty prompt.");
  const tail = [
    "Photo-realistic, ordinary unedited photograph with natural muted colors, no HDR, no glow.",
    branded ? "No watermarks, no overlay text, no other readable text." : "No readable text, no logos, no watermarks, no overlay text.",
    "No recognizable real people.",
    pkg.severity === "high" ? "Faces turned away or too far to see." : "",
    pkg.cast_note?.includes("hands only") ? "No faces visible." : "",
    branded ? "" : "Any aircraft are plain and unbranded.",
  ]
    .filter(Boolean)
    .join(" ");
  text = `${text} ${tail}`;
  // safe to paste inside a JSON string in Make: no quotes, backslashes or line breaks
  return text.replace(/["\\]/g, "").replace(/\s+/g, " ").trim();
}

export async function runPrompt(env: PromptEnv, story: StoryInput) {
  const db = env.SCENES as unknown as SceneDb;
  const lab = await label(env, db, story);

  // B. candidates. The story keeps its real topic; scenes may come from the group's general label.
  const groupRow = await db
    .prepare("SELECT g.id AS id FROM topics t JOIN topics g ON g.group_name = t.group_name AND g.id BETWEEN 110 AND 124 WHERE t.id = ?")
    .bind(lab.topic_id)
    .first<{ id: number }>();
  const groupGeneral = groupRow?.id && groupRow.id !== lab.topic_id ? groupRow.id : null;
  const refs = { airline: story.airline, aircraft: story.aircraft };

  let cand = await candidateScenes(db, { topic_id: lab.topic_id, severity: lab.severity, limit: 12, ...refs });
  let sceneTopic = lab.topic_id;
  const notes: string[] = [];
  let sceneSeverity = lab.severity as "low" | "medium" | "high";
  // Library has no scene for this severity: use the general label of the group, then calmer scenes. Story severity stays.
  const lowerSeverities = lab.severity === "high" ? (["high", "medium", "low"] as const) : lab.severity === "medium" ? (["medium", "low"] as const) : (["low"] as const);
  if (cand.count === 0) {
    search: for (const sev of lowerSeverities) {
      for (const tid of [lab.topic_id, groupGeneral, 125]) {
        if (tid == null) continue;
        const c = await candidateScenes(db, { topic_id: tid, severity: sev, limit: 12, ...refs });
        if (c.count > 0) {
          cand = c;
          sceneTopic = tid;
          sceneSeverity = sev;
          if (tid !== lab.topic_id) notes.push(`no scenes for topic ${lab.topic_id}; used topic ${tid}`);
          if (sev !== lab.severity) notes.push(`scene severity relaxed to ${sev}`);
          break search;
        }
      }
    }
  }
  if (cand.count === 0) throw new Error(`No scenes for topic ${lab.topic_id} at severity ${lab.severity}.`);

  // C. AI pick: strict, then relaxed, then the group's general scenes, then the best candidate. Never a random topic.
  let pick = await pickScene(env, story, cand.scenes);
  const bestFit = pick.fit;
  if (pick.id == null || pick.fit < MIN_FIT) {
    // No good fit in the library: write a scene on a library place, save it, and use it.
    try {
      const written = await writeScene(env, db, story, { topic_id: lab.topic_id, severity: lab.severity }, await refAvailability(db as never, story));
      pick = { id: written.id, reason: written.reason, fit: 10 };
      sceneTopic = lab.topic_id;
      sceneSeverity = lab.severity;
      notes.push(`no library scene fit (best ${bestFit}); wrote scene ${written.id}`);
    } catch (e) {
      notes.push(`scene writer failed: ${String(e).slice(0, 120)}`);
    }
  }
  if (pick.id == null) {
    const relaxed = await pickScene(env, story, cand.scenes, true);
    if (relaxed.id != null) {
      pick = { id: relaxed.id, reason: relaxed.reason, fit: relaxed.fit };
      notes.push("strict pick rejected all; relaxed pick used");
    }
  }
  if (pick.id == null && groupGeneral && sceneTopic !== groupGeneral) {
    const general = await candidateScenes(db, { topic_id: groupGeneral, severity: sceneSeverity, limit: 12 });
    if (general.count > 0) {
      const g = await pickScene(env, story, general.scenes, true);
      if (g.id != null) {
        pick = g;
        sceneTopic = groupGeneral;
        notes.push(`used group general label ${groupGeneral}`);
      }
    }
  }
  if (pick.id == null) {
    const best = cand.scenes.find((s) => hasPeople(s)) ?? cand.scenes[0];
    pick = { id: best.id, reason: "AI rejected all candidates; used the best-ranked candidate.", fit: 0 };
    notes.push("AI rejected all; best-ranked candidate used");
  }
  const fallback = notes.join("; ");

  // D. parts
  const mood = lab.mood;
  let parts = await buildParts(db, {
    scene_id: pick.id!,
    topic_id: lab.topic_id,
    severity: lab.severity,
    scene_severity: sceneSeverity,
    mood,
    news_id: story.news_id,
    headline: story.title,
    time_of_day: lab.time_of_day || undefined,
    weather: lab.weather || undefined,
    region: lab.region || undefined,
    place_name: lab.place_name || undefined,
    dry_run: story.dry_run === true,
  });
  if ("error" in parts) {
    // mood/setup mismatch: retry with a neutral mood
    parts = await buildParts(db, {
      scene_id: pick.id!,
      topic_id: lab.topic_id,
      severity: lab.severity,
      scene_severity: sceneSeverity,
      mood: "Neutral",
      news_id: story.news_id,
      headline: story.title,
      time_of_day: lab.time_of_day || undefined,
      weather: lab.weather || undefined,
      region: lab.region || undefined,
      dry_run: story.dry_run === true,
    });
    if ("error" in parts) throw new Error(parts.error);
  }

  // E. write
  const picked = await pickRefs(env.SCENES as unknown as RefDb, story, parts.scene as never);
  const basePrompt = await writePrompt(env, story, parts as never, picked.roles);
  const prompt = basePrompt + refInstruction(picked.roles, lab.severity);
  if (parts.post_id) {
    await env.SCENES.prepare("UPDATE posts SET final_prompt = ? WHERE id = ?").bind(prompt, parts.post_id).run();
    try {
      // Needs the three log columns; harmless if they are not added yet.
      await env.SCENES.prepare("UPDATE posts SET scene_topic_id = ?, pick_reason = ?, fallback_note = ? WHERE id = ?")
        .bind(sceneTopic, pick.reason.slice(0, 500), fallback || null, parts.post_id)
        .run();
    } catch {
      /* log columns missing */
    }
  }
  return {
    prompt,
    post_id: parts.post_id,
    topic_id: lab.topic_id,
    scene_topic_id: sceneTopic,
    fallback: fallback || null,
    topic_name: lab.topic_name,
    severity: lab.severity,
    mood: parts.mood,
    scene_id: parts.scene.id,
    scene_name: parts.scene.name,
    setup: parts.setup,
    pick_reason: pick.reason,
    candidate_note: cand.note,
    suggested_topic: lab.suggested_topic || null,
    reference_urls: picked.urls,
    reference_roles: picked.roles,
    reference_inputs: picked.urls.map((url) => ({ type: "image_url", image_url: { url } })),
  };
}

export { severityAllowed };
