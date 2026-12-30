/*
 * Intent detection in the browser.
 * Vanilla ES module, no build step; transformers.js is imported at runtime from a pinned URL.
 *
 *   import { createIntentWidget } from "./intent-widget.js";
 *   createIntentWidget(document.querySelector("#demo"));
 *
 * The model is fetched from Hugging Face on first use, cached by the browser, and runs on
 * WebGPU when available, WASM otherwise. Nothing the visitor types leaves the page.
 */

export const TRANSFORMERS_URL =
  "https://cdn.jsdelivr.net/npm/@huggingface/transformers@4.3.1/dist/transformers.min.js";

export const DEFAULTS = {
  modelId: "balticml/mmbert-small-massive-intent",
  revision: "v1.1.0", // a tag on the Hub: the browser cache is keyed by URL, so updates must change it
  transformersUrl: TRANSFORMERS_URL,
  dtype: "q8",
  device: "auto", // "auto" | "webgpu" | "wasm"
  topK: 3,
  debounceMs: 150,
  maxChars: 200,
  localModelPath: null, // e.g. "/artifacts/" to load an unpublished export during development
  placeholder: "Type anything, in any language",
  examples: [
    "Skasuj alarm na jutro rano",
    "Wake me up at 7 tmrw!",
    "Wie wird das Wetter morgen?",
    "mets de la musique jazz",
    "明日の朝7時に起こして",
    "añade leche a la lista de la compra",
    "Przychodzi baba do lekarza",
  ],
};

export const OUT_OF_SCOPE = "out_of_scope";

/** The 60 MASSIVE intents (plus the out-of-scope class) in plain words. */
export const LABELS = {
  alarm_query: "Check alarms",
  alarm_remove: "Remove an alarm",
  alarm_set: "Set an alarm",
  audio_volume_down: "Volume down",
  audio_volume_mute: "Mute",
  audio_volume_other: "Adjust volume",
  audio_volume_up: "Volume up",
  calendar_query: "Check the calendar",
  calendar_remove: "Delete an event",
  calendar_set: "Add an event",
  cooking_query: "Cooking question",
  cooking_recipe: "Find a recipe",
  datetime_convert: "Convert time zones",
  datetime_query: "Date or time",
  email_addcontact: "Add a contact",
  email_query: "Check email",
  email_querycontact: "Look up a contact",
  email_sendemail: "Send an email",
  general_greet: "Greeting",
  general_joke: "Tell a joke",
  general_quirky: "Chit-chat",
  iot_cleaning: "Start the vacuum",
  iot_coffee: "Make coffee",
  iot_hue_lightchange: "Change light colour",
  iot_hue_lightdim: "Dim the lights",
  iot_hue_lightoff: "Lights off",
  iot_hue_lighton: "Lights on",
  iot_hue_lightup: "Brighter lights",
  iot_wemo_off: "Switch a plug off",
  iot_wemo_on: "Switch a plug on",
  lists_createoradd: "Add to a list",
  lists_query: "Read a list",
  lists_remove: "Remove from a list",
  music_dislikeness: "Dislike this song",
  music_likeness: "Like this song",
  music_query: "What is playing",
  music_settings: "Music settings",
  news_query: "News",
  play_audiobook: "Play an audiobook",
  play_game: "Play a game",
  play_music: "Play music",
  play_podcasts: "Play a podcast",
  play_radio: "Play the radio",
  qa_currency: "Currency conversion",
  qa_definition: "Define a word",
  qa_factoid: "Factual question",
  qa_maths: "Maths",
  qa_stock: "Stock price",
  recommendation_events: "Recommend events",
  recommendation_locations: "Recommend places",
  recommendation_movies: "Recommend movies",
  social_post: "Post on social media",
  social_query: "Check social media",
  takeaway_order: "Order takeaway",
  takeaway_query: "Takeaway order status",
  transport_query: "Transport info",
  transport_taxi: "Call a taxi",
  transport_ticket: "Book a ticket",
  transport_traffic: "Traffic",
  weather_query: "Weather",
  [OUT_OF_SCOPE]: "Not an assistant command",
};

/* ---------- helpers (unit-tested in intent-widget.test.js) ---------- */

/** "iot_hue_lightchange" -> { scenario: "iot", action: "hue lightchange" } */
export function splitLabel(label) {
  const i = label.indexOf("_");
  if (i < 0) return { scenario: label, action: "" };
  return { scenario: label.slice(0, i), action: label.slice(i + 1).replaceAll("_", " ") };
}

/** Plain-words description of a label; unknown labels fall back to the split form. */
export function describeLabel(label) {
  if (label in LABELS) return LABELS[label];
  const { scenario, action } = splitLabel(label);
  return action ? `${scenario} ${action}` : scenario;
}

export function formatScore(p) {
  return p >= 0.995 ? "1.00" : p.toFixed(2);
}

export function pickDevice(preference, hasWebGpu) {
  if (preference === "auto") return hasWebGpu ? "webgpu" : "wasm";
  return preference;
}

/** Lower-case, no punctuation, single spaces: the model saw nothing else (see common.py). */
export function normaliseText(text) {
  return text
    .toLowerCase()
    .replace(/[^\P{P}']/gu, "")
    .replace(/\s+/g, " ")
    .trim();
}

export function clampText(text, maxChars) {
  const t = normaliseText(text);
  return t.length > maxChars ? t.slice(0, maxChars) : t;
}

/* ---------- model loading ---------- */

export async function loadClassifier(options, onProgress) {
  const opts = { ...DEFAULTS, ...options };
  const tf = await import(opts.transformersUrl);
  if (opts.localModelPath) {
    tf.env.allowLocalModels = true;
    tf.env.allowRemoteModels = false;
    tf.env.localModelPath = opts.localModelPath;
  }
  const hasWebGpu = typeof navigator !== "undefined" && Boolean(navigator.gpu);
  const sizes = {};
  const progress_callback = (p) => {
    if (p.status === "progress" && /\.(onnx|json)$/.test(p.file ?? "")) sizes[p.file] = p.total || 0;
    onProgress?.(p);
  };
  const load = (device) =>
    tf.pipeline("text-classification", opts.modelId, {
      dtype: opts.dtype,
      device,
      revision: opts.localModelPath ? "main" : opts.revision,
      progress_callback,
    });

  let device = pickDevice(opts.device, hasWebGpu);
  let classifier;
  try {
    classifier = await load(device);
  } catch (err) {
    if (device === "wasm") throw err;
    // WebGPU can be present but unusable (blocklisted adapter, driver issue): fall back.
    console.warn("[intent-widget] WebGPU failed, falling back to WASM", err);
    device = "wasm";
    classifier = await load(device);
  }
  return { classifier, device, sizes };
}

/* ---------- DOM widget ---------- */

function el(tag, attrs = {}, children = []) {
  const node = document.createElement(tag);
  for (const [k, v] of Object.entries(attrs)) {
    if (k === "text") node.textContent = v;
    else node.setAttribute(k, v);
  }
  node.append(...children);
  return node;
}

export function createIntentWidget(root, options = {}) {
  const opts = { ...DEFAULTS, ...options };
  const id = `intent-${Math.random().toString(36).slice(2, 8)}`;

  const input = el("input", {
    id,
    type: "text",
    autocomplete: "off",
    spellcheck: "false",
    maxlength: String(opts.maxChars),
    "aria-describedby": `${id}-status`,
  });
  const bars = el("div", { class: "bars", role: "list", "aria-label": "Top intents" });
  const status = el("p", { class: "notice", id: `${id}-status`, "aria-live": "polite" });
  const examples = opts.examples.map((text) => {
    const button = el("button", { type: "button", class: "example", text });
    button.addEventListener("click", () => {
      input.value = text;
      input.focus();
      schedule();
    });
    return button;
  });
  root.replaceChildren(
    el("label", { for: id, text: opts.placeholder }),
    input,
    el("div", { class: "examples", role: "group", "aria-label": "Examples" }, examples),
    bars,
    status,
  );

  const state = { classifier: null, device: null, sizes: {}, loading: null };
  let timer = null;
  let latestRun = 0;

  const setStatus = (text) => {
    status.textContent = text;
  };

  function renderBars(items, ms) {
    const rejected = items[0]?.label === OUT_OF_SCOPE;
    bars.replaceChildren(
      ...items.map(({ label, score }, i) => {
        const { scenario } = splitLabel(label);
        const classes = ["bar", i === 0 ? "top" : "", label === OUT_OF_SCOPE ? "oos" : ""];
        return el("div", { class: classes.join(" ").trim(), role: "listitem", title: label }, [
          el("span", { class: "label" }, [
            el("span", { class: "scenario", text: label === OUT_OF_SCOPE ? "" : `${scenario} ` }),
            el("span", { class: "action", text: describeLabel(label) }),
          ]),
          el("span", { class: "track", "aria-hidden": "true" }, [
            el("span", { class: "fill", style: `display:block;width:${Math.round(score * 100)}%` }),
          ]),
          el("span", { class: "v", text: formatScore(score) }),
        ]);
      }),
    );
    const bytes = Object.values(state.sizes).reduce((a, b) => a + b, 0);
    const size = bytes ? ` · model ${(bytes / 1e6).toFixed(0)} MB, cached` : "";
    const device = state.device === "webgpu" ? "WebGPU" : "WASM";
    const verdict = rejected ? "Not a command the assistant knows · " : "";
    setStatus(`${verdict}${device} · ${ms.toFixed(0)} ms on your device${size}`);
  }

  // One load for everyone: concurrent callers await the same promise.
  function ensureModel() {
    if (state.classifier) return Promise.resolve(state.classifier);
    if (!state.loading) {
      setStatus("Loading model…");
      const progress = {};
      state.loading = loadClassifier(opts, (p) => {
        if (p.status === "progress" && p.file?.endsWith(".onnx")) {
          progress[p.file] = p.progress || 0;
          setStatus(`Downloading model… ${Math.min(100, Math.max(...Object.values(progress))).toFixed(0)}%`);
        }
      })
        .then(({ classifier, device, sizes }) => {
          Object.assign(state, { classifier, device, sizes });
          return classifier;
        })
        .catch((err) => {
          console.error("[intent-widget]", err);
          setStatus("The model could not be loaded. Check your connection and try again.");
          return null;
        })
        .finally(() => {
          state.loading = null;
        });
    }
    return state.loading;
  }

  async function run() {
    const text = clampText(input.value, opts.maxChars);
    if (!text) {
      bars.replaceChildren();
      setStatus(state.classifier ? "Ready." : "");
      return;
    }
    const classifier = await ensureModel();
    if (!classifier || text !== clampText(input.value, opts.maxChars)) return; // stale by now
    const stamp = ++latestRun;
    const t0 = performance.now();
    const out = await classifier(text, { top_k: opts.topK });
    if (stamp !== latestRun) return; // a newer keystroke superseded this run
    renderBars(out, performance.now() - t0);
  }

  function schedule() {
    clearTimeout(timer);
    timer = setTimeout(() => run().catch((err) => console.error("[intent-widget]", err)), opts.debounceMs);
  }

  input.addEventListener("input", schedule);
  input.addEventListener("focus", () => {
    ensureModel().then((classifier) => {
      if (classifier && !input.value) setStatus("Ready.");
    });
  });

  return {
    element: root,
    input,
    classify: async (text) => {
      const classifier = await ensureModel();
      return classifier ? classifier(clampText(text, opts.maxChars), { top_k: opts.topK }) : null;
    },
    get state() {
      return state;
    },
  };
}
