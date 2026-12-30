import assert from "node:assert/strict";
import { test } from "node:test";

import {
  LABELS,
  OUT_OF_SCOPE,
  clampText,
  describeLabel,
  formatScore,
  normaliseText,
  pickDevice,
  splitLabel,
} from "./intent-widget.js";

test("splitLabel separates scenario and action", () => {
  assert.deepEqual(splitLabel("iot_hue_lightchange"), { scenario: "iot", action: "hue lightchange" });
  assert.deepEqual(splitLabel("weather_query"), { scenario: "weather", action: "query" });
  assert.deepEqual(splitLabel("general"), { scenario: "general", action: "" });
});

test("formatScore shows 1.00 only when rounding would anyway", () => {
  assert.equal(formatScore(0.994), "0.99");
  assert.equal(formatScore(0.996), "1.00");
  assert.equal(formatScore(0.041), "0.04");
});

test("pickDevice prefers WebGPU only when available", () => {
  assert.equal(pickDevice("auto", true), "webgpu");
  assert.equal(pickDevice("auto", false), "wasm");
  assert.equal(pickDevice("wasm", true), "wasm");
});

test("normaliseText matches common.normalise_text", () => {
  assert.equal(normaliseText("  Wake me up at 7, tmrw!  "), "wake me up at 7 tmrw");
  assert.equal(normaliseText("What's the weather?"), "what's the weather");
  assert.equal(normaliseText("Dzień dobry… piszę w sprawie CZAJNIKA."), "dzień dobry piszę w sprawie czajnika");
  assert.equal(normaliseText("明日の朝7時に起こして。"), "明日の朝7時に起こして");
});

test("clampText normalises whitespace and length", () => {
  assert.equal(clampText("  Hello \n world!  ", 100), "hello world");
  assert.equal(clampText("abcdef", 3), "abc");
  assert.equal(clampText("   ", 10), "");
});

test("describeLabel covers every MASSIVE intent and falls back gracefully", () => {
  assert.equal(Object.keys(LABELS).length, 61);
  assert.equal(describeLabel("alarm_set"), "Set an alarm");
  assert.equal(describeLabel(OUT_OF_SCOPE), "Not an assistant command");
  assert.equal(describeLabel("new_thing"), "new thing");
});
