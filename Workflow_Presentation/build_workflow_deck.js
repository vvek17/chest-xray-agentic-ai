/**
 * Builds Hybrid_Workflow_Walkthrough.pptx
 *
 * A walkthrough of the Streamlit hybrid app: upload a chest X-ray, press Analyze,
 * and follow the three routes the decision can take.
 *
 * Every screenshot in images/ is a real capture of the running app. Every number
 * comes from a saved project file. Run with:
 *   NODE_PATH="../presentation/node_modules" node build_workflow_deck.js
 */

const pptxgen = require("pptxgenjs");
const { applyTheme } = require("/Users/vivek/.claude/skills/synced/372d6ef1-016a-4d53-9fa5-c6cff599211d_066fb4b6-6e26-45d6-9c8a-8e4eb7954c86/pptx/scripts/apply_theme.js");

// ============================================================
// Theme: the app's own colours
// ============================================================
const INK = "132940";        // app text colour
const TEAL = "27676D";       // app primary
const PAPER = "F3F6F8";      // app background
const SIGLIP = "1C6FB8";
const GEMMA = "2C7A4B";
const HUMAN = "C9731F";
const WRONG = "B3261E";
const MUTED = "68788A";
const LINE = "C8D2DB";

const THEME = {
  name: "Chest X-ray Research Studio",
  headFontFace: "Cambria",
  bodyFontFace: "Calibri",
  colors: {
    dk1: INK, lt1: "FFFFFF", dk2: TEAL, lt2: PAPER,
    accent1: TEAL, accent2: SIGLIP, accent3: GEMMA,
    accent4: HUMAN, accent5: WRONG, accent6: MUTED,
    hlink: SIGLIP, folHlink: MUTED,
  },
};

const pres = new pptxgen();
pres.layout = "LAYOUT_WIDE";            // 13.33 x 7.5 inches
pres.theme = { headFontFace: THEME.headFontFace, bodyFontFace: THEME.bodyFontFace };
pres.author = "Chest X-ray research project";
pres.title = "How the hybrid chest X-ray app decides";
const C = pres.SchemeColor;

// ============================================================
// Layouts
// ============================================================
pres.defineSlideMaster({
  title: "TITLE_DARK", background: { color: INK },
  objects: [
    { rect: { x: 0, y: 3.42, w: 13.33, h: 0.05, fill: { color: TEAL } } },
    { placeholder: { options: { name: "title", type: "title", x: 0.9, y: 1.75, w: 11.5, h: 1.5,
        fontSize: 40, bold: true, color: "FFFFFF", valign: "bottom", align: "left" }, text: " " } },
    { placeholder: { options: { name: "body", type: "body", x: 0.9, y: 3.75, w: 11.5, h: 1.6,
        fontSize: 17, color: "C3D2DD", valign: "top" }, text: " " } },
    { placeholder: { options: { name: "note", type: "body", x: 0.9, y: 6.5, w: 11.5, h: 0.4,
        fontSize: 11.5, color: "8EA3B4" }, text: " " } },
  ],
});

pres.defineSlideMaster({
  title: "SECTION", background: { color: TEAL },
  objects: [
    { placeholder: { options: { name: "title", type: "title", x: 0.9, y: 2.75, w: 11.5, h: 1.1,
        fontSize: 34, bold: true, color: "FFFFFF", valign: "bottom", align: "left" }, text: " " } },
    { placeholder: { options: { name: "body", type: "body", x: 0.9, y: 3.95, w: 11.5, h: 1.0,
        fontSize: 16, color: "D4E6E8" }, text: " " } },
  ],
});

pres.defineSlideMaster({
  title: "CONTENT", background: { color: PAPER },
  objects: [
    { rect: { x: 0, y: 0, w: 13.33, h: 0.07, fill: { color: TEAL } } },
    { placeholder: { options: { name: "title", type: "title", x: 0.55, y: 0.33, w: 12.2, h: 0.55,
        fontSize: 25, bold: true, color: INK, valign: "middle", align: "left" }, text: " " } },
    { placeholder: { options: { name: "body", type: "body", x: 0.55, y: 0.92, w: 12.2, h: 0.38,
        fontSize: 13.5, color: MUTED, valign: "top" }, text: " " } },
    { text: { text: "Research prototype. Not a clinical diagnosis.",
        options: { x: 0.55, y: 7.03, w: 5.0, h: 0.28, fontSize: 9, color: MUTED, isTextBox: true } } },
    { placeholder: { options: { name: "source", type: "body", x: 5.6, y: 7.03, w: 6.6, h: 0.28,
        fontSize: 9, color: MUTED, align: "right" }, text: " " } },
    { slideNumber: { x: 12.5, y: 7.03, w: 0.5, h: 0.28, fontSize: 9, color: MUTED, align: "right" } },
  ],
});

// ============================================================
// Small helpers
// ============================================================
function txt(s, text, o) {
  s.addText(text, { isTextBox: true, fontSize: 13, color: INK, valign: "top", margin: 0, ...o });
}

function card(s, x, y, w, h, o = {}) {
  s.addShape(pres.ShapeType.roundRect, {
    x, y, w, h, rectRadius: 0.07,
    fill: { color: o.fill || "FFFFFF" },
    line: { color: o.line || LINE, width: o.width || 1 },
    objectName: o.name,
  });
}

/** A screenshot with a thin frame, so it reads as a captured screen. */
function shot(s, file, x, y, w, ratio, name) {
  const h = w * ratio;
  s.addShape(pres.ShapeType.rect, {
    x: x - 0.045, y: y - 0.045, w: w + 0.09, h: h + 0.09,
    fill: { color: "FFFFFF" }, line: { color: "AEBDC8", width: 1 },
  });
  s.addImage({ path: file, x, y, w, h, objectName: name });
  return h;
}

/** One numbered step chip. */
function step(s, n, x, y, color) {
  s.addShape(pres.ShapeType.ellipse, { x, y, w: 0.34, h: 0.34, fill: { color } });
  txt(s, String(n), { x, y: y + 0.045, w: 0.34, h: 0.26, fontSize: 13, bold: true,
    color: "FFFFFF", align: "center" });
}

function flowBox(s, x, y, w, h, title, body, color, fill) {
  s.addShape(pres.ShapeType.roundRect, {
    x, y, w, h, rectRadius: 0.08,
    fill: { color: fill || "FFFFFF" }, line: { color, width: 1.75 },
  });
  txt(s, title, { x: x + 0.1, y: y + 0.11, w: w - 0.2, h: 0.26, fontSize: 11.5,
    bold: true, color, align: "center" });
  if (body) {
    txt(s, body, { x: x + 0.1, y: y + 0.38, w: w - 0.2, h: h - 0.46, fontSize: 9.5,
      color: MUTED, align: "center", lineSpacingMultiple: 0.95 });
  }
}

function arrow(s, x, y, w, h, rot) {
  s.addShape(pres.ShapeType.rightArrow, {
    x, y, w, h, fill: { color: "9FB0BD" }, rotate: rot || 0,
  });
}

/** A block of real source code. */
function codeBox(s, x, y, w, h, lines, o = {}) {
  s.addShape(pres.ShapeType.roundRect, {
    x, y, w, h, rectRadius: 0.06,
    fill: { color: o.fill || "11212F" }, line: { color: o.line || "1E3444", width: 1 },
  });
  s.addText(lines, {
    isTextBox: true, x: x + 0.16, y: y + 0.13, w: w - 0.32, h: h - 0.26,
    fontFace: "Courier New", fontSize: o.fontSize || 10, color: "D4E2EC",
    lineSpacingMultiple: 1.12, margin: 0, valign: "top",
  });
}

function code(text, color) {
  return { text, options: { color: color || "D4E2EC", breakLine: true } };
}

function tbl(s, rows, o) {
  s.addTable(rows, {
    border: { type: "solid", color: LINE, pt: 0.75 },
    fontSize: o.fontSize || 11, fontFace: "Calibri", color: INK,
    valign: "middle", rowH: o.rowH || 0.3, autoPage: false, ...o,
  });
}

function hdr(labels) {
  return labels.map((t) => ({
    text: t, options: { bold: true, color: "FFFFFF", fill: { color: TEAL }, fontSize: 10.5 },
  }));
}

function src(s, text) {
  s.addText(text, { placeholder: "source" });
}

let s;

// ============================================================
// 1. TITLE
// ============================================================
pres.addSection({ title: "Title" });
s = pres.addSlide({ masterName: "TITLE_DARK", sectionTitle: "Title" });
s.addText("How the hybrid chest X-ray app decides", { placeholder: "title" });
s.addText(
  "Upload a photo, press Analyze, and follow what happens.\n" +
  "MedSigLIP and MedGemma, one final answer, and a human reviewer when the system is not sure.",
  { placeholder: "body" },
);
s.addText("Every screen in this deck is a real capture of the running app. December 1, 2026.",
  { placeholder: "note" });
s.addNotes(
  "This deck answers one question: what actually happens between dropping an X-ray into the app and seeing an answer.\n\n" +
  "There are three possible endings, and I will show all three on real images from the Bangladesh test set.\n\n" +
  "Say the disclaimer out loud once: this is a research prototype. It is not a diagnosis and it has not been validated with clinicians.",
);

// ============================================================
// 2. SECTION — the screen
// ============================================================
pres.addSection({ title: "What you see" });
s = pres.addSlide({ masterName: "SECTION", sectionTitle: "What you see" });
s.addText("Part 1 — What you see on screen", { placeholder: "title" });
s.addText("Opening the app, uploading an X-ray, and pressing one button.", { placeholder: "body" });

// ---- 3. Step 1, open the app ----
s = pres.addSlide({ masterName: "CONTENT", sectionTitle: "What you see" });
s.addText("Step 1. Open the app", { placeholder: "title" });
s.addText("Nothing is loaded yet. No model is read from disk until you press Analyze.", { placeholder: "body" });
shot(s, "images/ui_start.png", 0.55, 1.45, 12.2, 0.25, "app start screen");
card(s, 0.55, 4.9, 3.9, 1.85);
step(s, 1, 0.75, 5.1, TEAL);
txt(s, "Four tabs", { x: 1.2, y: 5.15, w: 3.0, h: 0.26, fontSize: 13, bold: true });
txt(s, "Analyze X-ray is the hybrid. Standalone models runs one model at a time. " +
  "Evaluation results shows saved metrics.",
  { x: 0.75, y: 5.55, w: 3.5, h: 1.0, fontSize: 11, color: MUTED });

card(s, 4.72, 4.9, 3.9, 1.85);
step(s, 2, 4.92, 5.1, TEAL);
txt(s, "One upload box", { x: 5.37, y: 5.15, w: 3.0, h: 0.26, fontSize: 13, bold: true });
txt(s, "PNG or JPEG only, one frame, up to 200 MB. Anything else is refused before a model runs.",
  { x: 4.92, y: 5.55, w: 3.5, h: 1.0, fontSize: 11, color: MUTED });

card(s, 8.89, 4.9, 3.86, 1.85);
step(s, 3, 9.09, 5.1, TEAL);
txt(s, "Two classes only", { x: 9.54, y: 5.15, w: 3.0, h: 0.26, fontSize: 13, bold: true });
txt(s, "The app answers Normal or Pneumonia. It never names any other disease.",
  { x: 9.09, y: 5.55, w: 3.46, h: 1.0, fontSize: 11, color: MUTED });
src(s, "Capture of frontend/app.py running locally");
s.addNotes(
  "Point at the tab bar first. Analyze X-ray is the hybrid tab and it is the default.\n\n" +
  "The important thing on this screen is what is NOT happening. Streamlit has loaded, but no model weights have been read. " +
  "MedSigLIP, MedGemma and the language model are all loaded lazily, on the first Analyze press, and then cached.\n\n" +
  "The upload box only accepts PNG and JPEG, and only a single frame. That check runs before anything else.",
);

// ---- 4. Step 2, upload and press Analyze ----
s = pres.addSlide({ masterName: "CONTENT", sectionTitle: "What you see" });
s.addText("Step 2. Drop in an X-ray, then press Analyze", { placeholder: "title" });
s.addText("The button appears only once a readable image is loaded.", { placeholder: "body" });
shot(s, "images/ui_upload.png", 0.55, 1.4, 4.45, 1.023, "uploaded image and Analyze button");

txt(s, "What the press starts", { x: 5.35, y: 1.42, w: 7.4, h: 0.3, fontSize: 15, bold: true, color: TEAL });
const starts = [
  ["The file is checked", "Must open as a single-frame PNG or JPEG. A broken file is refused and no model runs."],
  ["The image is prepared", "Converted to grey, padded to a square, resized to 512 px, back to RGB. The file on disk is never changed."],
  ["Both models score it", "MedSigLIP and MedGemma each return two numbers for Normal and Pneumonia. Both backbones stay frozen."],
  ["The scores are calibrated", "Each model's score is mapped onto the scale fitted on the saved validation set."],
];
let y = 1.9;
starts.forEach(([title, body], i) => {
  card(s, 5.35, y, 7.4, 0.95);
  step(s, i + 1, 5.52, y + 0.16, [SIGLIP, GEMMA, HUMAN, TEAL][i]);
  txt(s, title, { x: 6.0, y: y + 0.17, w: 6.6, h: 0.26, fontSize: 12.5, bold: true });
  txt(s, body, { x: 6.0, y: y + 0.48, w: 6.6, h: 0.42, fontSize: 10.5, color: MUTED });
  y += 1.08;
});
txt(s, "Nothing is written to disk except the saved result record. The uploaded image bytes are never stored.",
  { x: 5.35, y: 6.3, w: 7.4, h: 0.3, fontSize: 10.5, italic: true, color: HUMAN });
src(s, "frontend/agent_review.py · backend/conditional_review.py");
s.addNotes(
  "This is a real upload. The file chip, the preview and the Analyze button are exactly what you see on the machine.\n\n" +
  "Walk down the four numbered steps. The order matters: validity, preparation, scoring, calibration. If step one fails the user " +
  "gets an error and no model is ever called.\n\n" +
  "Mention the privacy point at the bottom: the SQLite record stores the result and a hash of the image, never the image itself.",
);

// ---- 5. The whole workflow ----
s = pres.addSlide({ masterName: "CONTENT", sectionTitle: "What you see" });
s.addText("The whole workflow on one page", { placeholder: "title" });
s.addText("One decision, three possible endings.", { placeholder: "body" });

flowBox(s, 0.55, 1.6, 2.0, 0.72, "Chest X-ray", "uploaded by the user", MUTED, "FFFFFF");
arrow(s, 2.62, 1.84, 0.33, 0.24);
flowBox(s, 3.02, 1.42, 2.1, 0.5, "MedSigLIP", "", SIGLIP, "EAF2F9");
flowBox(s, 3.02, 2.0, 2.1, 0.5, "MedGemma", "", GEMMA, "E9F3EC");
arrow(s, 5.2, 1.84, 0.33, 0.24);

s.addShape(pres.ShapeType.diamond, {
  x: 5.6, y: 1.33, w: 2.3, h: 1.28, fill: { color: "FFFFFF" }, line: { color: TEAL, width: 1.75 },
});
txt(s, "Same class?", { x: 5.75, y: 1.82, w: 2.0, h: 0.3, fontSize: 11.5, bold: true,
  color: TEAL, align: "center" });

arrow(s, 7.98, 1.84, 0.33, 0.24);
flowBox(s, 8.4, 1.5, 2.1, 0.9, "YES", "accept it,\nwhatever the scores", GEMMA, "E9F3EC");
arrow(s, 10.58, 1.84, 0.33, 0.24);
flowBox(s, 11.0, 1.5, 1.85, 0.9, "ANSWER", "Normal or\nPneumonia", INK, "FFFFFF");

// NO branch
s.addShape(pres.ShapeType.line, { x: 6.75, y: 2.61, w: 0, h: 0.52, line: { color: "9FB0BD", width: 2 } });
txt(s, "NO", { x: 6.85, y: 2.7, w: 0.6, h: 0.24, fontSize: 10.5, bold: true, color: WRONG });
arrow(s, 6.63, 3.13, 0.24, 0.22, 90);

card(s, 0.55, 3.45, 12.2, 1.55, { fill: "FFFFFF", line: HUMAN, width: 1.5 });
txt(s, "Three additional analysis steps run automatically", { x: 0.8, y: 3.58, w: 7.0, h: 0.28,
  fontSize: 13, bold: true, color: HUMAN });
const checks = [
  ["Check 1 · How reliable is each call?", "How often each model's chosen class was right on the saved validation set."],
  ["Check 2 · One combined score", "The two calibrated scores joined with the saved validation weights, 0.40 and 0.60."],
  ["Check 3 · An independent reading", "MedGemma writes a fresh report from the image alone, with no scores shown to it."],
];
checks.forEach(([title, body], i) => {
  const x = 0.8 + i * 3.98;
  card(s, x, 3.95, 3.78, 0.93, { fill: "FDF6EE", line: "EBD4B8" });
  txt(s, title, { x: x + 0.14, y: 4.06, w: 3.5, h: 0.24, fontSize: 10.5, bold: true, color: HUMAN });
  txt(s, body, { x: x + 0.14, y: 4.33, w: 3.5, h: 0.5, fontSize: 9.5, color: MUTED });
});

arrow(s, 6.63, 5.07, 0.24, 0.22, 90);
s.addShape(pres.ShapeType.diamond, {
  x: 4.6, y: 5.35, w: 4.1, h: 1.0, fill: { color: "FFFFFF" }, line: { color: TEAL, width: 1.75 },
});
txt(s, "Top combined score above 70%,\nand the report does not oppose it?",
  { x: 4.75, y: 5.6, w: 3.8, h: 0.55, fontSize: 10, bold: true, color: TEAL, align: "center" });

arrow(s, 8.78, 5.74, 0.3, 0.22);
flowBox(s, 9.18, 5.4, 1.75, 0.9, "YES", "that class is\nthe answer", GEMMA, "E9F3EC");
s.addShape(pres.ShapeType.line, { x: 4.6, y: 5.85, w: -1.3, h: 0, line: { color: "9FB0BD", width: 2 } });
flowBox(s, 1.3, 5.4, 1.95, 0.9, "NO", "human review", HUMAN, "FDF6EE");
txt(s, "Nothing about the size of the two starting scores changes which route is taken. Only matching labels do.",
  { x: 0.55, y: 6.55, w: 12.2, h: 0.3, fontSize: 10.5, italic: true, color: MUTED, align: "center" });
src(s, "backend/conditional_review.py · run_review()");
s.addNotes(
  "This is the slide to come back to if anyone gets lost.\n\n" +
  "Read it left to right along the top: image in, two models score it, do they say the same class? If yes, that is the answer and " +
  "we are done. No extra analysis, no human.\n\n" +
  "If no, drop into the orange band. All three checks run, every time, whatever the scores were. That is deliberate: we do not want " +
  "a confident-looking disagreement to skip the checks.\n\n" +
  "Then the last diamond. Above 70 percent and no contradiction from the written report, the system answers. Otherwise a human decides.\n\n" +
  "The line at the bottom is the one people get wrong. High confidence does not skip anything, and low confidence does not force a review. " +
  "Only whether the two labels match decides the route.",
);

// ============================================================
// 3. SECTION — route A
// ============================================================
pres.addSection({ title: "Route A" });
s = pres.addSlide({ masterName: "SECTION", sectionTitle: "Route A" });
s.addText("Part 2 — Route A: both models agree", { placeholder: "title" });
s.addText("171 of the 200 Bangladesh X-rays took this route.", { placeholder: "body" });

// ---- 7. Route A screen ----
s = pres.addSlide({ masterName: "CONTENT", sectionTitle: "Route A" });
s.addText("Both models said Pneumonia, so that is the answer", { placeholder: "title" });
s.addText("Real screen, real image: Bangladesh Test/Pneumonia/Pneumonia_0934.png.", { placeholder: "body" });
shot(s, "images/xray_agree.png", 0.55, 1.45, 3.5, 0.562, "the uploaded X-ray");
txt(s, "The uploaded X-ray", { x: 0.55, y: 3.5, w: 3.5, h: 0.24, fontSize: 10, color: MUTED, align: "center" });

shot(s, "images/ui_agree.png", 4.35, 1.45, 8.4, 0.551, "agreement result panel");

card(s, 0.55, 3.95, 3.5, 2.7, { fill: "E9F3EC", line: GEMMA });
txt(s, "Why it stopped here", { x: 0.75, y: 4.1, w: 3.1, h: 0.26, fontSize: 12.5, bold: true, color: GEMMA });
txt(s, "Both models picked Pneumonia. A match is already a shared supported class, so the app " +
  "accepts it straight away.\n\n" +
  "Notice MedGemma's raw score: 0.5024, barely above a coin toss. It makes no difference. " +
  "Rule 1 does not look at the scores at all.",
  { x: 0.75, y: 4.45, w: 3.1, h: 2.0, fontSize: 11, color: INK, lineSpacingMultiple: 1.05 });

txt(s, "No extra analysis ran. No human review form appeared. The answer was correct: this image is labelled Pneumonia.",
  { x: 4.35, y: 6.2, w: 8.4, h: 0.4, fontSize: 11.5, italic: true, color: GEMMA });
src(s, "Live capture · research/08_final_test_bangladesh/final_rules/bangladesh_new_rule.csv");
s.addNotes(
  "Walk them through the panel from the top. Final classification: Pneumonia. Outcome: Answered. " +
  "The caption under it states the rule in plain words.\n\n" +
  "Then the scores table, and this is the teaching moment. Look at MedGemma's raw score for Pneumonia: 0.5024. " +
  "That is almost exactly a coin toss. And it still does not matter, because rule one never consults the score. " +
  "Two models naming the same class is the whole condition.\n\n" +
  "Somebody will ask whether that is safe. Honest answer: on Bangladesh, agreement was right 106 times out of 171, " +
  "about 62 percent. Agreement is not proof. We come back to that at the end.",
);

// ---- 8. Rule 1 in code ----
s = pres.addSlide({ masterName: "CONTENT", sectionTitle: "Route A" });
s.addText("Rule 1, in the actual code", { placeholder: "title" });
s.addText("backend/conditional_review.py, inside run_review(), lines 213 to 220.", { placeholder: "body" });
codeBox(s, 0.55, 1.5, 7.5, 2.5, [
  code("entries = result[\"predictions\"]", "8FB8D4"),
  code("primary, secondary = (entries[name][\"label\"] for name in MODELS)", "8FB8D4"),
  code(""),
  code("# Rule 1. Both labels can only be Normal or Pneumonia, so a", "6E8A9C"),
  code("# match is already a shared supported class. Accept it", "6E8A9C"),
  code("# whatever the two scores are.", "6E8A9C"),
  code("if primary == secondary:", "A8DCC0"),
  code("    result.update(decision=primary, status=\"accepted\")", "A8DCC0"),
  code("    return result", "A8DCC0"),
], { fontSize: 11 });

card(s, 8.3, 1.5, 4.45, 2.5);
txt(s, "Three things this code does not do", { x: 8.5, y: 1.65, w: 4.05, h: 0.26,
  fontSize: 12.5, bold: true, color: TEAL });
txt(s, "It does not read a score.\n\n" +
  "It does not call the generator, so no text is produced and no GPU time is spent.\n\n" +
  "It returns at once, so none of the code below it can change the answer.",
  { x: 8.5, y: 2.0, w: 4.05, h: 1.85, fontSize: 11, color: MUTED, lineSpacingMultiple: 1.05 });

card(s, 0.55, 4.25, 12.2, 2.3, { fill: "FFFFFF" });
txt(s, "What the user sees, and where it comes from", { x: 0.8, y: 4.4, w: 6.0, h: 0.28,
  fontSize: 13, bold: true, color: TEAL });
tbl(s, [
  hdr(["On screen", "Value in this case", "Produced by"]),
  ["Final classification", "Pneumonia", "result[\"decision\"]"],
  ["Outcome", "Answered", "result[\"status\"] == \"accepted\""],
  ["Caption under the two numbers", "Both models predicted the same class...", "ROUTES[\"skipped\"] in agent_review.py"],
  ["Model predictions and scores", "4 rows, raw and calibrated", "show_scores(result)"],
], { x: 0.8, y: 4.78, w: 11.7, colW: [3.0, 4.2, 4.5], rowH: 0.31, fontSize: 10.5 });
src(s, "backend/conditional_review.py:213-220 · frontend/agent_review.py:108-115");
s.addNotes(
  "Nine lines. That is the entire agreement rule.\n\n" +
  "The early return is the part worth emphasising. Once those three lines run, nothing further in the function executes, " +
  "so there is no way for a later check to overturn an agreement.\n\n" +
  "The table maps each thing on the screen back to the variable that produced it, in case anyone asks where a number came from.",
);

// ============================================================
// 4. SECTION — route B
// ============================================================
pres.addSection({ title: "Route B" });
s = pres.addSlide({ masterName: "SECTION", sectionTitle: "Route B" });
s.addText("Part 3 — Route B: they disagree, so three checks run", { placeholder: "title" });
s.addText("29 of the 200 Bangladesh X-rays took this route. 4 of them were resolved here.", { placeholder: "body" });

// ---- 10. The three checks ----
s = pres.addSlide({ masterName: "CONTENT", sectionTitle: "Route B" });
s.addText("The three checks, and what each one is for", { placeholder: "title" });
s.addText("All three run every time the two labels differ. The scores do not change that.", { placeholder: "body" });

const detail = [
  { n: 1, color: SIGLIP, title: "How reliable is each call?",
    what: "For the class each model just picked, how often was that call right on the saved validation set, and how many real cases of that class did it find.",
    code: "class_reliability(validation[name], entry[\"label\"])",
    shows: "Class reliability on saved validation data" },
  { n: 2, color: GEMMA, title: "One combined score",
    what: "The two calibrated scores are joined with the weights fitted on validation data: 0.4022 for MedSigLIP and 0.5978 for MedGemma. The image contrast is checked at the same time.",
    code: "decisions(margins, probabilities, contrast, policy)",
    shows: "Reliability and safety checks" },
  { n: 3, color: HUMAN, title: "An independent reading",
    what: "MedGemma writes a fresh report from the image alone. It is never shown the scores, the labels or the reviewer's notes, so it cannot simply agree with itself.",
    code: "text = generate(original)",
    shows: "Additional MedGemma analysis" },
];
y = 1.45;
detail.forEach((d) => {
  card(s, 0.55, y, 12.2, 1.62);
  step(s, d.n, 0.78, y + 0.2, d.color);
  txt(s, d.title, { x: 1.28, y: y + 0.19, w: 4.2, h: 0.3, fontSize: 14, bold: true, color: d.color });
  txt(s, d.what, { x: 1.28, y: y + 0.58, w: 6.1, h: 0.92, fontSize: 11, color: INK,
    lineSpacingMultiple: 1.05 });
  codeBox(s, 7.6, y + 0.19, 5.0, 0.52, [code(d.code, "A8DCC0")], { fontSize: 9.5 });
  txt(s, "Appears on screen as", { x: 7.6, y: y + 0.82, w: 5.0, h: 0.22, fontSize: 9.5, color: MUTED });
  txt(s, d.shows, { x: 7.6, y: y + 1.04, w: 5.0, h: 0.26, fontSize: 11.5, bold: true, color: d.color });
  y += 1.76;
});
src(s, "backend/conditional_review.py:224-271");
s.addNotes(
  "Three checks, three different kinds of evidence. That is the point of the design: they are not three versions of the same number.\n\n" +
  "Check one is history. It asks what this model's track record is when it says this particular class.\n\n" +
  "Check two is arithmetic. It merges the two calibrated scores using weights that were fitted on validation data, not chosen by hand. " +
  "MedGemma gets the larger weight because it had the lower Brier score on validation.\n\n" +
  "Check three is independent evidence. This is the one people care about. MedGemma gets the image and a fixed instruction, " +
  "and it is deliberately not told what either classifier said. If we fed it the scores it would just agree with them.",
);

// ---- 11. What the three checks look like ----
s = pres.addSlide({ masterName: "CONTENT", sectionTitle: "Route B" });
s.addText("The panel opens by itself when the labels differ", { placeholder: "title" });
s.addText("MedSigLIP said Normal, MedGemma said Pneumonia. The user pressed nothing else.", { placeholder: "body" });
shot(s, "images/ui_three_checks.png", 0.55, 1.42, 7.3, 0.722, "disagreement analysis panel");

card(s, 8.15, 1.42, 4.6, 1.5, { fill: "FFFFFF", line: TEAL });
txt(s, "The caption names the route", { x: 8.35, y: 1.55, w: 4.2, h: 0.26,
  fontSize: 12, bold: true, color: TEAL });
txt(s, "\"The models predicted different classes, so all three additional analysis steps ran.\" " +
  "The same sentence is written in the code, so the screen cannot drift from the rule.",
  { x: 8.35, y: 1.86, w: 4.2, h: 0.95, fontSize: 10.5, color: MUTED });

card(s, 8.15, 3.04, 4.6, 1.5, { fill: "FFFFFF", line: GEMMA });
txt(s, "Nothing was clicked", { x: 8.35, y: 3.17, w: 4.2, h: 0.26,
  fontSize: 12, bold: true, color: GEMMA });
txt(s, "The Model Disagreement Analysis box only exists on a disagreement. It opened, ran all " +
  "three checks and wrote its own report without any further input.",
  { x: 8.35, y: 3.48, w: 4.2, h: 0.95, fontSize: 10.5, color: MUTED });

card(s, 8.15, 4.66, 4.6, 1.95, { fill: "FDF6EE", line: HUMAN });
txt(s, "Raw score against calibrated score", { x: 8.35, y: 4.79, w: 4.2, h: 0.26,
  fontSize: 12, bold: true, color: HUMAN });
txt(s, "Look at MedGemma's Pneumonia row: a raw score of 0.5041, almost a coin toss, becomes " +
  "0.8890 once calibrated.\n\n" +
  "Calibration is what makes two different models comparable before their scores are combined.",
  { x: 8.35, y: 5.1, w: 4.2, h: 1.4, fontSize: 10.5, color: INK, lineSpacingMultiple: 1.05 });
src(s, "Live capture · Bangladesh Test/Pneumonia/Pneumonia_0952.png");
s.addNotes(
  "Everything in the Model Disagreement Analysis box appeared on its own. The user did not press anything else.\n\n" +
  "Start at the caption, because it names the route in plain words. That sentence lives in the code, not in the slide.\n\n" +
  "Then the scores table, and the third card is the one to dwell on. MedGemma's raw Pneumonia score is 0.5041. " +
  "That is a coin toss. Calibrated against the validation set it becomes 0.8890. Without calibration you cannot " +
  "meaningfully add two models' scores together, because they are not on the same scale.\n\n" +
  "The next slide follows the same panel further down to checks one and three.",
);

// ---- 11b. Checks 1 and 3 further down the same panel ----
s = pres.addSlide({ masterName: "CONTENT", sectionTitle: "Route B" });
s.addText("Checks 1 and 3, further down the same panel", { placeholder: "title" });
s.addText("Same case, same screen, scrolled down. Check 2 is folded away behind the grey bar.", { placeholder: "body" });

txt(s, "Check 1 · track record, and check 2 behind the bar", { x: 0.55, y: 1.58, w: 6.1, h: 0.26,
  fontSize: 12, bold: true, color: SIGLIP });
shot(s, "images/ui_check1.png", 0.55, 1.92, 6.1, 0.324, "class reliability table");

card(s, 0.55, 4.2, 6.1, 2.4, { fill: "FFFFFF", line: SIGLIP });
txt(s, "What the numbers mean", { x: 0.78, y: 4.34, w: 5.6, h: 0.26, fontSize: 12.5,
  bold: true, color: SIGLIP });
txt(s, "When MedSigLIP says Normal it was right 27 times out of 31 such calls on the saved " +
  "validation set, a precision of 0.871. When MedGemma says Pneumonia it was right 26 out of 26.\n\n" +
  "Opening the grey bar shows check 2: the combined score, the two weights, the image contrast " +
  "and the 70% cutoff. It is folded away by default so the page is not a wall of numbers.",
  { x: 0.78, y: 4.68, w: 5.6, h: 1.8, fontSize: 11, color: MUTED, lineSpacingMultiple: 1.05 });

txt(s, "Check 3 · an independent written reading", { x: 7.05, y: 1.58, w: 5.7, h: 0.26,
  fontSize: 12, bold: true, color: HUMAN });
shot(s, "images/ui_check3.png", 7.05, 1.92, 5.45, 0.858, "MedGemma written analysis");
txt(s, "A hedge, not a verdict, so the parser reads no class from it.",
  { x: 7.05, y: 6.6, w: 5.45, h: 0.26, fontSize: 10, italic: true, color: WRONG });
src(s, "Live capture · generated text is never checked by a clinician");
s.addNotes(
  "This is the same panel, further down. Nothing new was run.\n\n" +
  "On the left, check one. Read one row out loud: when MedSigLIP says Normal it was right 27 times out of 31 calls. " +
  "That is a track record, not a score for this image, and that is exactly why it is useful alongside the score.\n\n" +
  "Check two is folded behind the grey bar by default. Open it in a live demo if someone asks to see the weights.\n\n" +
  "On the right, check three. MedGemma lists cardiomegaly, a possible right lower lobe opacity, no obvious effusion. " +
  "Then it says the subtle opacity could be consistent with pneumonia, and immediately that the lack of other findings " +
  "makes pneumonia less likely. Read that aloud. It is a hedge, so the parser reads no class from it, and the combined " +
  "score is left to decide.",
);

// ---- 12. The 70% rule ----
s = pres.addSlide({ masterName: "CONTENT", sectionTitle: "Route B" });
s.addText("The 70% rule gives the final answer", { placeholder: "title" });
s.addText("Same case. The combined score reached 0.7115, so the app answered Pneumonia.", { placeholder: "body" });
shot(s, "images/ui_cutoff_yes.png", 0.55, 1.42, 7.3, 0.381, "final combined score table");

card(s, 0.55, 4.5, 7.3, 2.1, { fill: "E9F3EC", line: GEMMA });
txt(s, "Reading the table", { x: 0.78, y: 4.63, w: 4.0, h: 0.26, fontSize: 12.5, bold: true, color: GEMMA });
txt(s, "Pneumonia scored 0.7115, which is above 70%, so the Above 70% column says Yes.\n" +
  "The written report stated no class, so it could not point at Normal.\n" +
  "Both conditions met, so the disagreement was resolved without a human.",
  { x: 0.78, y: 4.95, w: 6.9, h: 1.5, fontSize: 11.5, color: INK, lineSpacingMultiple: 1.15 });

card(s, 8.15, 1.42, 4.6, 5.18, { fill: "FFFFFF" });
txt(s, "Where 0.7115 comes from", { x: 8.38, y: 1.56, w: 4.2, h: 0.28, fontSize: 13, bold: true, color: TEAL });
tbl(s, [
  hdr(["", "Calibrated", "Weight"]),
  [{ text: "MedSigLIP", options: { color: SIGLIP } }, "0.4476", "0.4022"],
  [{ text: "MedGemma", options: { color: GEMMA } }, "0.8890", "0.5978"],
  [{ text: "Combined", options: { bold: true } },
   { text: "0.7115", options: { bold: true, color: GEMMA } },
   { text: "= sum", options: { color: MUTED } }],
], { x: 8.38, y: 1.95, w: 4.15, colW: [1.75, 1.3, 1.1], rowH: 0.32, fontSize: 10.5 });

txt(s, "The weights are not hand-picked", { x: 8.38, y: 3.45, w: 4.2, h: 0.28,
  fontSize: 12.5, bold: true, color: TEAL });
txt(s, "They were fitted on the saved validation set from each model's out-of-fold Brier score: " +
  "0.1044 for MedSigLIP and 0.0702 for MedGemma. The lower error earns the larger weight.\n\n" +
  "The 70% cutoff is a fixed project requirement. It is not fitted to any test set.\n\n" +
  "These are model scores. They are not clinically validated probabilities.",
  { x: 8.38, y: 3.8, w: 4.2, h: 2.6, fontSize: 10.5, color: MUTED, lineSpacingMultiple: 1.08 });
src(s, "research/05_hybrid_model/controller_validation_policy.json");
s.addNotes(
  "This is the arithmetic behind the single number that decides the case.\n\n" +
  "0.4022 times 0.4476, plus 0.5978 times 0.8890, gives 0.7115. Above the line, so the app answers.\n\n" +
  "If someone asks why MedGemma carries more weight, the answer is on the right: it had the lower Brier score on validation, " +
  "0.0702 against 0.1044. The weight is earned, not assigned.\n\n" +
  "Be careful with the word probability here. These are calibrated model scores. Calibration was fitted on one validation cohort " +
  "and there is no evidence it transfers to another hospital.",
);

// ---- 13. Rules 2 and 3 in code ----
s = pres.addSlide({ masterName: "CONTENT", sectionTitle: "Route B" });
s.addText("Rules 2 and 3, in the actual code", { placeholder: "title" });
s.addText("The same file, lines 222 to 294. Three checks, then one decision.", { placeholder: "body" });
codeBox(s, 0.55, 1.42, 7.3, 4.45, [
  code("# Rule 2. The labels differ, so run all three additional", "6E8A9C"),
  code("# analysis steps below. Nothing about the size of the two", "6E8A9C"),
  code("# initial scores changes this.", "6E8A9C"),
  code("entry[\"validation_reliability\"] = class_reliability(...)   # 1", "8FB8D4"),
  code("predictions, scores, audit = decisions(...)                # 2", "8FB8D4"),
  code("pneumonia = float(scores[\"reliability_weighted\"][0])", "8FB8D4"),
  code("text = generate(original)                                  # 3", "8FB8D4"),
  code("resolution[\"analysis_label\"] = explicit_analysis_label(text)", "8FB8D4"),
  code(""),
  code("# Rule 3. The winner needs more than 70% of the combined", "6E8A9C"),
  code("# score, and the extra analysis must not point at the other", "6E8A9C"),
  code("# class. An inconclusive report does not block the answer on", "6E8A9C"),
  code("# its own, because it supports neither class.", "6E8A9C"),
  code("if valid_score and resolution[\"weighted_scores\"][candidate] \\", "F0C08A"),
  code("        <= DISAGREEMENT_CUTOFF:", "F0C08A"),
  code("    result[\"reasons\"].append(\"Neither class exceeded the 70%...\")", "F0C08A"),
  code("if resolution[\"analysis_conflicts\"]:", "F0C08A"),
  code("    result[\"reasons\"].append(\"The extra analysis supports the...\")", "F0C08A"),
  code("if not result[\"reasons\"]:", "A8DCC0"),
  code("    result.update(decision=candidate, status=\"accepted\")", "A8DCC0"),
], { fontSize: 10 });

card(s, 8.15, 1.42, 4.6, 2.2, { fill: "FFFFFF", line: TEAL });
txt(s, "The reasons list is the decision", { x: 8.38, y: 1.56, w: 4.2, h: 0.26,
  fontSize: 12.5, bold: true, color: TEAL });
txt(s, "Each failed condition appends one plain-English reason. If the list is still empty at the " +
  "end, the case is answered. If anything is in it, the case goes to a human and the user sees " +
  "exactly those sentences on screen.",
  { x: 8.38, y: 1.9, w: 4.2, h: 1.6, fontSize: 11, color: MUTED, lineSpacingMultiple: 1.05 });

card(s, 8.15, 3.75, 4.6, 2.12, { fill: "FDF6EE", line: HUMAN });
txt(s, "Inconclusive is not a veto", { x: 8.38, y: 3.89, w: 4.2, h: 0.26,
  fontSize: 12.5, bold: true, color: HUMAN });
txt(s, "Only a report that names the other class blocks an answer. A hedged report supports " +
  "neither class, so it leaves the combined score to decide.\n\n" +
  "On the 29 Bangladesh disagreements the strict parser read a clear class from none of them.",
  { x: 8.38, y: 4.23, w: 4.2, h: 1.5, fontSize: 11, color: INK, lineSpacingMultiple: 1.05 });
src(s, "backend/conditional_review.py:222-294");
s.addNotes(
  "The structure here is worth describing out loud, because it is unusual and it is deliberate.\n\n" +
  "There is no big if-else tree. Each condition that fails appends a sentence to a list. At the end, an empty list means answer, " +
  "a non-empty list means human review. The same sentences are what the user reads on screen, so the explanation can never drift " +
  "out of step with the decision.\n\n" +
  "The orange card is the subtle rule. Hedged text does not block an answer. Only text that explicitly names the opposite class does. " +
  "On Bangladesh that distinction mattered: none of the 29 reports named a class clearly, so the score decided all of them.",
);

// ============================================================
// 5. SECTION — route C
// ============================================================
pres.addSection({ title: "Route C" });
s = pres.addSlide({ masterName: "SECTION", sectionTitle: "Route C" });
s.addText("Part 4 — Route C: still not sure, a human decides", { placeholder: "title" });
s.addText("25 of the 200 Bangladesh X-rays ended here.", { placeholder: "body" });

// ---- 15. Just below the line ----
s = pres.addSlide({ masterName: "CONTENT", sectionTitle: "Route C" });
s.addText("0.6969. Three thousandths short", { placeholder: "title" });
s.addText("Bangladesh Test/Pneumonia/Pneumonia_0852.png. The true label is Pneumonia.", { placeholder: "body" });
shot(s, "images/ui_review_top.png", 0.55, 1.42, 7.3, 0.272, "uncertain result header");
shot(s, "images/ui_cutoff_no.png", 0.55, 3.55, 7.3, 0.366, "final combined score below the cutoff");

card(s, 8.15, 1.42, 4.6, 2.55, { fill: "FDF6EE", line: HUMAN });
txt(s, "What happened", { x: 8.38, y: 1.56, w: 4.2, h: 0.26, fontSize: 12.5, bold: true, color: HUMAN });
txt(s, "MedSigLIP said Normal. MedGemma said Pneumonia. All three checks ran.\n\n" +
  "The combined score reached 0.6969 for Pneumonia. The cutoff is 0.70, so the Above 70% " +
  "column says No for both classes and the case stops.",
  { x: 8.38, y: 1.9, w: 4.2, h: 1.95, fontSize: 11, color: INK, lineSpacingMultiple: 1.08 });

card(s, 8.15, 4.1, 4.6, 2.5, { fill: "FFFFFF", line: WRONG });
txt(s, "The honest reading", { x: 8.38, y: 4.24, w: 4.2, h: 0.26, fontSize: 12.5, bold: true, color: WRONG });
txt(s, "The image really is Pneumonia, and the score pointed at Pneumonia. A cutoff of 0.69 " +
  "would have answered it correctly.\n\n" +
  "That is not an argument for moving the cutoff. It is an argument for being clear that 70% " +
  "is a chosen requirement, not a measured optimum. The policy fitted on validation data " +
  "used 0.60.",
  { x: 8.38, y: 4.58, w: 4.2, h: 1.9, fontSize: 10.5, color: MUTED, lineSpacingMultiple: 1.05 });

txt(s, "The yellow bar on screen is the exact sentence the code appended to the reasons list.",
  { x: 0.55, y: 6.4, w: 7.3, h: 0.3, fontSize: 10.5, italic: true, color: MUTED });
src(s, "Live capture · research/08_final_test_bangladesh/final_rules/bangladesh_new_rule.csv");
s.addNotes(
  "This is the most useful slide for a question-and-answer session, because it shows the rule failing in a way that is easy to argue about.\n\n" +
  "The score was 0.6969. The cutoff is 0.70. The image really is pneumonia. Three thousandths of a point sent a true positive to a human.\n\n" +
  "Do not defend this as the right threshold. The defensible position is the one in the lower card: 70 percent was given as a requirement, " +
  "it was not fitted to data, and the policy that was fitted to validation data landed on 0.60. At 0.60, thirteen of the twenty-nine " +
  "disagreements would have been resolved instead of four.\n\n" +
  "And note what the system did here: it refused to answer rather than answer wrongly. A human sees the case.",
);

// ---- 16. The human review form ----
s = pres.addSlide({ masterName: "CONTENT", sectionTitle: "Route C" });
s.addText("The human review form, and what gets stored", { placeholder: "title" });
s.addText("It appears only when the case needs a human. It never appears on an answered case.", { placeholder: "body" });
shot(s, "images/ui_review_form.png", 0.55, 1.42, 6.6, 0.573, "human review form");

card(s, 7.5, 1.42, 5.25, 2.35, { fill: "FFFFFF", line: TEAL });
txt(s, "Two separate records", { x: 7.72, y: 1.56, w: 4.8, h: 0.26, fontSize: 12.5, bold: true, color: TEAL });
txt(s, "The AI result is written once, to ai_runs, before the reviewer sees the form. The " +
  "reviewer's decision goes into a different table, human_reviews, keyed to the same run.\n\n" +
  "The AI record is never edited. A reviewer can disagree with it, but cannot overwrite it.",
  { x: 7.72, y: 1.9, w: 4.8, h: 1.75, fontSize: 11, color: MUTED, lineSpacingMultiple: 1.05 });

codeBox(s, 7.5, 3.92, 5.25, 1.5, [
  code("CREATE TABLE IF NOT EXISTS human_reviews (", "8FB8D4"),
  code("  run_id TEXT PRIMARY KEY REFERENCES ai_runs(run_id),", "8FB8D4"),
  code("  submitted_at TEXT NOT NULL, decision TEXT NOT NULL,", "8FB8D4"),
  code("  reasoning TEXT NOT NULL,", "8FB8D4"),
  code("  verified_ground_truth INTEGER NOT NULL DEFAULT 0", "F0C08A"),
  code("    CHECK (verified_ground_truth = 0))", "F0C08A"),
], { fontSize: 8.5 });

card(s, 7.5, 5.57, 5.25, 1.05, { fill: "FDF6EE", line: HUMAN });
txt(s, "A reviewer's answer is not ground truth. The database refuses to mark it as verified: " +
  "the column is locked to zero.",
  { x: 7.72, y: 5.72, w: 4.8, h: 0.78, fontSize: 10.5, color: INK });
txt(s, "The uploaded image itself is never stored. Only its SHA-256 hash is kept.",
  { x: 0.55, y: 6.55, w: 6.6, h: 0.28, fontSize: 10.5, italic: true, color: MUTED });
src(s, "backend/review_storage.py:16-45 · frontend/agent_review.py:218");
s.addNotes(
  "The form itself is three fields: a class, optional reasoning, and submit.\n\n" +
  "The design decision worth explaining is the separation. The AI record is saved before the human ever sees the form, " +
  "in its own table, and it is never updated. The human's answer lands in a second table that points back at it. " +
  "So you can always reconstruct what the system said on its own, independently of what a person later decided.\n\n" +
  "The CHECK constraint at the bottom of the SQL is the part I would highlight to an examiner. It makes it impossible, " +
  "at the database level, to record a reviewer's opinion as verified ground truth. We never collected verified labels, " +
  "so the schema refuses to pretend we did.\n\n" +
  "And the image is not stored. Only a hash, so you can tell whether the same file was seen twice.",
);

// ============================================================
// 6. SECTION — real data
// ============================================================
pres.addSection({ title: "On real data" });
s = pres.addSlide({ masterName: "SECTION", sectionTitle: "On real data" });
s.addText("Part 5 — What this workflow does on real data", { placeholder: "title" });
s.addText("200 chest X-rays from Dhaka Medical College Hospital, never seen in training.", { placeholder: "body" });

// ---- 18. Bangladesh results ----
s = pres.addSlide({ masterName: "CONTENT", sectionTitle: "On real data" });
s.addText("The three routes on 200 external X-rays", { placeholder: "title" });
s.addText("100 Normal and 100 Pneumonia, 200 distinct patient groups, no known overlap with training data.",
  { placeholder: "body" });

const stats = [
  ["Route A · agreed", "171", "answered at once", GEMMA],
  ["Route B · resolved", "4", "cleared the 70% line", SIGLIP],
  ["Route C · human", "25", "sent to a reviewer", HUMAN],
];
stats.forEach(([label, value, note, color], i) => {
  const x = 0.55 + i * 4.18;
  card(s, x, 1.42, 3.95, 1.35, { fill: "FFFFFF", line: color, width: 1.5 });
  txt(s, label, { x: x + 0.2, y: 1.55, w: 3.5, h: 0.24, fontSize: 10.5, bold: true, color });
  txt(s, value, { x: x + 0.2, y: 1.81, w: 3.5, h: 0.6, fontSize: 36, bold: true, color: INK,
    fontFace: "Cambria" });
  txt(s, note, { x: x + 0.2, y: 2.44, w: 3.5, h: 0.24, fontSize: 10.5, color: MUTED });
});

card(s, 0.55, 2.95, 6.3, 2.5);
txt(s, "What it answered", { x: 0.78, y: 3.08, w: 4.0, h: 0.28, fontSize: 13, bold: true, color: TEAL });
tbl(s, [
  hdr(["", "Count", "Share"]),
  ["Answered", "175 of 200", "87.5%"],
  ["Correct among answered", "108 of 175", "61.7%"],
  ["Sent to a human", "25 of 200", "12.5%"],
  ["Pneumonia found", "92 of 93", "98.9%"],
  [{ text: "Normal kept", options: { color: WRONG, bold: true } },
   { text: "16 of 82", options: { color: WRONG, bold: true } },
   { text: "19.5%", options: { color: WRONG, bold: true } }],
], { x: 0.78, y: 3.45, w: 5.85, colW: [2.75, 1.7, 1.4], rowH: 0.31, fontSize: 10.5 });

card(s, 7.15, 2.95, 5.6, 2.5, { fill: "FFFFFF", line: WRONG });
txt(s, "The workflow is not the weak part", { x: 7.38, y: 3.08, w: 5.1, h: 0.28,
  fontSize: 13, bold: true, color: WRONG });
txt(s, "On the same 175 images, MedSigLIP alone scores 108 and MedGemma alone scores 108. " +
  "The hybrid scores 108.\n\n" +
  "The three checks changed the answer on 4 images out of 200 and gained nothing overall.\n\n" +
  "Four out of five healthy chests from this hospital are called Pneumonia. That is a model " +
  "problem, not a decision-rule problem, and no routing fixes it.",
  { x: 7.38, y: 3.45, w: 5.1, h: 1.9, fontSize: 11, color: INK, lineSpacingMultiple: 1.08 });

card(s, 0.55, 5.62, 12.2, 0.95, { fill: "FFFFFF", line: TEAL, width: 1.5 });
txt(s, "What the workflow did deliver: 175 of the 200 answered without a human, and 25 escalated instead of guessed. " +
  "What it did not deliver: any accuracy a single model did not already have.",
  { x: 0.8, y: 5.82, w: 11.7, h: 0.6, fontSize: 13, color: INK, align: "center" });
src(s, "research/08_final_test_bangladesh/final_rules/findings.md · bangladesh_new_rule_summary.json");
s.addNotes(
  "Start with the three route cards. 171, 4, 25. That is where the two hundred images went.\n\n" +
  "Then the left table. 87.5 percent coverage, 61.7 percent accuracy on what it answered.\n\n" +
  "Be precise about the claim at the bottom: the workflow decides when to answer, and on this cohort it answered 175 " +
  "and escalated 25. That is a coverage result, not an accuracy result.\n\n" +
  "Now the red box, and do not soften it. On the same 175 images each model on its own also scores 108. " +
  "The hybrid matched them exactly. The extra analysis changed four answers and gained nothing. " +
  "If someone claims model collaboration improved performance here, the data does not support it.\n\n" +
  "The red row in the table is the real finding: sixteen of eighty-two healthy chests kept. " +
  "Four in five healthy people would be told they have pneumonia. No amount of routing fixes that; it needs better Normal recognition.\n\n" +
  "Finish on the bar at the bottom. Coverage improved. Accuracy did not. Those are different claims and only one of them is true.",
);

// ---- 19. Limits ----
s = pres.addSlide({ masterName: "CONTENT", sectionTitle: "On real data" });
s.addText("What this does not prove", { placeholder: "title" });
s.addText("Stated plainly, so nobody reads more into the walkthrough than it supports.", { placeholder: "body" });
const limits = [
  ["One hospital", "200 images from one external source. Nothing here generalises to other hospitals or other equipment."],
  ["Close to guessing", "61.7% on a 50/50 cohort is not a useful accuracy. Higher coverage is not automatically a better system."],
  ["The cutoff was given, not fitted", "70% is a project requirement. The policy fitted on validation data used 0.60, which would have resolved 13 of the 29 instead of 4."],
  ["Scores are not probabilities", "They are calibrated model scores from one validation cohort. There is no evidence the calibration transfers."],
  ["No clinician checked anything", "The generated reports are shown for review and have never been validated. A reviewer's answer is not ground truth."],
  ["Nothing was retrained", "Both backbones stayed frozen. Only the decision rules changed, and the saved experiment files were left untouched."],
];
limits.forEach(([title, body], i) => {
  const x = 0.55 + (i % 2) * 6.33;
  const yy = 1.45 + Math.floor(i / 2) * 1.72;
  card(s, x, yy, 6.07, 1.5);
  s.addShape(pres.ShapeType.rect, { x, y: yy, w: 0.065, h: 1.5, fill: { color: [WRONG, HUMAN, TEAL][Math.floor(i / 2)] } });
  txt(s, title, { x: x + 0.3, y: yy + 0.18, w: 5.6, h: 0.3, fontSize: 13, bold: true, color: INK });
  txt(s, body, { x: x + 0.3, y: yy + 0.56, w: 5.6, h: 0.82, fontSize: 11, color: MUTED,
    lineSpacingMultiple: 1.05 });
});
src(s, "research/08_final_test_bangladesh/final_rules/findings.md, Limitations");
s.addNotes(
  "Read these out rather than skipping them. A capstone audience trusts a presenter who names the limits before being asked.\n\n" +
  "The two I would spend the most time on are the cutoff and the specificity. The 70 percent line was handed to the system as a " +
  "requirement, and the number that validation data actually supported was 0.60. And a system that keeps only a fifth of healthy " +
  "chests should arguably not be answering on this distribution at all.\n\n" +
  "The last point protects the rest of the project: nothing was retrained, no checkpoint moved, and the earlier experiment files are intact.",
);

// ============================================================
// 7. CLOSE
// ============================================================
pres.addSection({ title: "Close" });
s = pres.addSlide({ masterName: "TITLE_DARK", sectionTitle: "Close" });
s.addText("One rule, three endings", { placeholder: "title" });
s.addText(
  "Agree  ->  that class is the answer, whatever the scores.\n" +
  "Disagree  ->  three checks run, and above 70% the system answers.\n" +
  "Still unsure  ->  a human decides, and the AI record is kept separately and never edited.",
  { placeholder: "body" },
);
s.addText("Research prototype. Not a clinical diagnosis. Thank you — questions welcome.",
  { placeholder: "note" });
s.addNotes(
  "Close on the three endings. If the audience remembers one thing, it should be that the route is chosen by whether the two labels " +
  "match, and nothing else.\n\n" +
  "If you are asked what to do next: fix Normal recognition. Sensitivity is already 98.9 percent. Every remaining error is in one class.",
);

// ============================================================
(async () => {
  const file = "Hybrid_Workflow_Walkthrough.pptx";
  await pres.writeFile({ fileName: file });
  await applyTheme(file, THEME);
  console.log("built " + file);
})();
