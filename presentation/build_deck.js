// Builds Agentic_AI_Complete_Research_Workflow.pptx
// Every number in this file was verified against the project's saved result files.
// Sources are cited on the slides themselves.

const pptxgen = require("pptxgenjs");
const { applyTheme } = require("/Users/vivek/.claude/skills/synced/372d6ef1-016a-4d53-9fa5-c6cff599211d_066fb4b6-6e26-45d6-9c8a-8e4eb7954c86/pptx/scripts/apply_theme.js");

const THEME = {
  name: "Agentic CXR Research",
  headFontFace: "Cambria",
  bodyFontFace: "Calibri",
  colors: {
    dk1: "1F2933", lt1: "FFFFFF", dk2: "3E4C59", lt2: "F2F4F6",
    accent1: "1C6FB8",  // MedSigLIP
    accent2: "2C7A4B",  // MedGemma
    accent3: "6B4C9A",  // Agent controller
    accent4: "C9731F",  // Human review
    accent5: "B3261E",  // Incorrect
    accent6: "7B8794",  // Muted
    hlink: "1C6FB8", folHlink: "6B4C9A",
  },
};

const SIGLIP = "1C6FB8", GEMMA = "2C7A4B", AGENT = "6B4C9A",
      HUMAN = "C9731F", WRONG = "B3261E", INK = "1F2933",
      MUTED = "5A6670", PANEL = "F2F4F6", LINE = "D6DBE0";

const pres = new pptxgen();
pres.layout = "LAYOUT_WIDE";            // 13.3 x 7.5
pres.author = "Vivek Solanki";
pres.title = "An Autonomous Agentic AI System for Chest X-ray Reading";
pres.theme = { headFontFace: THEME.headFontFace, bodyFontFace: THEME.bodyFontFace };

const C = pres.SchemeColor;

// ---------- layouts ----------
pres.defineSlideMaster({
  title: "TITLE_DARK", background: { color: INK },
  objects: [
    { placeholder: { options: { name: "title", type: "title", x: 0.8, y: 2.1, w: 11.7, h: 1.9,
        fontSize: 40, bold: true, color: "FFFFFF", fontFace: "Cambria", valign: "bottom" }, text: " " } },
    { placeholder: { options: { name: "body", type: "body", x: 0.8, y: 4.15, w: 11.7, h: 1.5,
        fontSize: 16, color: "C3CBD3", fontFace: "Calibri", valign: "top" }, text: " " } },
  ],
});

pres.defineSlideMaster({
  title: "SECTION", background: { color: INK },
  objects: [
    { placeholder: { options: { name: "title", type: "title", x: 0.8, y: 2.9, w: 11.7, h: 1.2,
        fontSize: 34, bold: true, color: "FFFFFF", fontFace: "Cambria", valign: "middle" }, text: " " } },
    { placeholder: { options: { name: "body", type: "body", x: 0.8, y: 4.1, w: 11.7, h: 1.0,
        fontSize: 15, color: "C3CBD3", fontFace: "Calibri" }, text: " " } },
  ],
});

pres.defineSlideMaster({
  title: "CONTENT", background: { color: "FFFFFF" },
  objects: [
    { placeholder: { options: { name: "title", type: "title", x: 0.55, y: 0.34, w: 12.2, h: 0.72,
        fontSize: 28, bold: true, color: INK, fontFace: "Cambria", valign: "middle" }, text: " " } },
    { text: { text: "Agentic AI for Chest X-ray Reading", options: { x: 0.55, y: 6.95, w: 6.0, h: 0.3,
        fontSize: 9, color: "9AA5AF", fontFace: "Calibri", isTextBox: true } } },
  ],
  slideNumber: { x: 12.5, y: 6.95, fontSize: 9, color: "9AA5AF", fontFace: "Calibri" },
});

// ---------- helpers ----------
const S = () => ({});
function card(s, x, y, w, h, opts = {}) {
  s.addShape(pres.ShapeType.roundRect, {
    x, y, w, h, rectRadius: 0.06,
    fill: { color: opts.fill || "FFFFFF" },
    line: { color: opts.line || LINE, width: opts.lw || 1 },
    objectName: opts.name || "card",
  });
}
function txt(s, text, o) { s.addText(text, Object.assign({ isTextBox: true, margin: 0 }, o)); }

function statCard(s, x, y, w, label, value, note, color) {
  card(s, x, y, w, 1.5, { line: color, lw: 1.5 });
  txt(s, label, { x: x + 0.18, y: y + 0.12, w: w - 0.36, h: 0.25, fontSize: 10, color: MUTED, bold: true, charSpacing: 1 });
  txt(s, value, { x: x + 0.18, y: y + 0.38, w: w - 0.36, h: 0.62, fontSize: 32, bold: true, color, fontFace: "Cambria" });
  txt(s, note, { x: x + 0.18, y: y + 1.03, w: w - 0.36, h: 0.35, fontSize: 10, color: MUTED });
}

function tbl(s, rows, o) {
  s.addTable(rows, Object.assign({
    fontSize: 11, fontFace: "Calibri", color: INK, border: { type: "solid", color: LINE, pt: 0.5 },
    valign: "middle", autoPage: false,
  }, o));
}
function hdr(cells) {
  return cells.map((t) => ({ text: t, options: { bold: true, color: "FFFFFF", fill: { color: "3E4C59" }, fontSize: 10.5 } }));
}

function flowBox(s, x, y, w, h, title, sub, color, fillLight) {
  card(s, x, y, w, h, { line: color, lw: 1.5, fill: fillLight || "FFFFFF" });
  txt(s, title, { x: x + 0.1, y: y + 0.1, w: w - 0.2, h: 0.3, fontSize: 11, bold: true, color, align: "center" });
  if (sub) txt(s, sub, { x: x + 0.1, y: y + 0.4, w: w - 0.2, h: h - 0.5, fontSize: 9, color: MUTED, align: "center" });
}
function arrow(s, x, y, w) {
  s.addShape(pres.ShapeType.rightArrow, { x, y, w, h: 0.18, fill: { color: "A8B2BB" }, line: { color: "A8B2BB" } });
}
function src(s, text) {
  txt(s, text, { x: 0.55, y: 6.62, w: 12.2, h: 0.3, fontSize: 8.5, color: "9AA5AF", italic: true });
}

// =====================================================================
// 1. TITLE
// =====================================================================
pres.addSection({ title: "Objective" });
let s = pres.addSlide({ masterName: "TITLE_DARK", sectionTitle: "Objective" });
txt(s, "MASTER'S CAPSTONE PROJECT", { x: 0.8, y: 1.55, w: 11.7, h: 0.35, fontSize: 12, bold: true, color: "7FB3DC", charSpacing: 3 });
s.addText("An Autonomous Agentic AI System for Chest X-ray Reading Using Frozen Medical Vision-Language Models", { placeholder: "title" });
s.addText("MedSigLIP · MedGemma · Agent Controller · Human-in-the-Loop\nComplete research journey: experiments, failures, investigations and current architecture", { placeholder: "body" });
txt(s, "1 December 2026", { x: 0.8, y: 6.3, w: 5, h: 0.3, fontSize: 11, color: "8795A1" });
s.addNotes("Introduce the project in one sentence: we are building an agent that reads chest X-rays using two frozen Google medical models, and decides when to answer and when to ask a human.\n\nSet expectations honestly up front: this presentation includes our failures and the investigations that followed them. The headline finding is that high internal accuracy did not survive contact with other hospitals, and that combining two models did not fix it.\n\nEvery number in this deck was verified against saved result files in the project. Where something could not be verified it is marked.");

// =====================================================================
// 2. EXECUTIVE SUMMARY
// =====================================================================
s = pres.addSlide({ masterName: "CONTENT", sectionTitle: "Objective" });
s.addText("What we found", { placeholder: "title" });
const exec = [
  ["1", "Internal accuracy was a shortcut", "A classifier using only file size and image dimensions - no pixels - reached 98.00% on our own data.", SIGLIP],
  ["2", "Fixing the dataset helped a lot", "Source-balanced training took Indiana pneumonia detection from 12/40 to 33/40.", SIGLIP],
  ["3", "It still does not transfer fully", "CheXpert: 90% sensitivity but 60% specificity. Bangladesh: both models near 60%.", WRONG],
  ["4", "Two models did not beat one", "On the 64-image test MedSigLIP alone scored 56/64; no hybrid configuration beat it.", AGENT],
  ["5", "The agent answered nothing", "On 200 Bangladesh images the scope checker sent 100% to human review.", HUMAN],
];
exec.forEach((r, i) => {
  const y = 1.25 + i * 1.07;
  s.addShape(pres.ShapeType.ellipse, { x: 0.6, y: y + 0.12, w: 0.5, h: 0.5, fill: { color: r[3] }, line: { color: r[3] } });
  txt(s, r[0], { x: 0.6, y: y + 0.19, w: 0.5, h: 0.36, fontSize: 15, bold: true, color: "FFFFFF", align: "center" });
  txt(s, r[1], { x: 1.3, y: y + 0.08, w: 11.4, h: 0.33, fontSize: 15, bold: true, color: INK });
  txt(s, r[2], { x: 1.3, y: y + 0.44, w: 11.4, h: 0.45, fontSize: 12, color: MUTED });
});
src(s, "Sources: research/03_medsiglip_model, research/06_chexpert_check/chexpert_test, research/05_hybrid_model, research/08_final_test_bangladesh/first_run");
s.addNotes("This is the whole deck in five lines. Say them plainly and do not soften point five.\n\nPoints one and two are the success story: we diagnosed a real defect and fixed a large part of it. Points three, four and five are the open problems, and they are the reason this is still a research prototype.\n\nIf the professor only remembers one thing, it should be point one - because it explains why the original 95.63% was never what it appeared to be.");

// =====================================================================
// 3. THE PROBLEM
// =====================================================================
s = pres.addSlide({ masterName: "CONTENT", sectionTitle: "Objective" });
s.addText("Why chest X-ray classification is hard", { placeholder: "title" });
const probs = [
  ["Different hospitals look different", "Machine, exposure, patient position and processing all change the image before any disease does."],
  ["Labels are often machine-made", "NIH and CheXpert labels come from software reading reports, not a radiologist reviewing the image."],
  ["“No Finding” is not “healthy”", "It means the report mentioned nothing. A missed finding looks identical to a normal chest."],
  ["Classes can hide their source", "If one class comes from one hospital, a model can score highly by recognising the hospital."],
  ["Some distinctions are not learnable", "COVID-19 versus other viral pneumonia is not reliably separable on a plain radiograph."],
];
probs.forEach((p, i) => {
  const x = 0.55 + (i % 3) * 4.12, y = 1.3 + Math.floor(i / 3) * 1.95;
  card(s, x, y, 3.85, 1.7, { fill: PANEL, line: PANEL });
  txt(s, p[0], { x: x + 0.22, y: y + 0.2, w: 3.4, h: 0.5, fontSize: 13, bold: true, color: INK });
  txt(s, p[1], { x: x + 0.22, y: y + 0.75, w: 3.4, h: 0.85, fontSize: 11, color: MUTED });
});
card(s, 9.0, 3.25, 3.75, 1.7, { fill: "FDF3E7", line: HUMAN, lw: 1.5 });
txt(s, "Why a human stays in the loop", { x: 9.22, y: 3.45, w: 3.3, h: 0.3, fontSize: 13, bold: true, color: HUMAN });
txt(s, "A wrong confident answer is worse than no answer. The system must be able to say “I do not know” and escalate.", { x: 9.22, y: 3.8, w: 3.3, h: 0.95, fontSize: 11, color: MUTED });
src(s, "Verified in: research/02_finding_the_cause/pneumonia_external_investigation/findings.txt, research/06_chexpert_check/normal_misclassification_analysis/findings.md");
s.addNotes("Spend most of the time on the fourth box - the hidden source problem. That is the defect we actually found in our own data, and everything in Parts 3 and 4 follows from it.\n\nThe fifth box matters for scope: we deliberately narrowed the final work to Normal versus Pneumonia because COVID versus other viral pneumonia is not reliably separable on a plain film. If a model appears to do it well, that is a warning sign, not a success.\n\nThe orange box is the argument for the agent: the value is not only accuracy, it is knowing when to stop.");

// =====================================================================
// 4. WHY THESE MODELS
// =====================================================================
s = pres.addSlide({ masterName: "CONTENT", sectionTitle: "Objective" });
s.addText("Why MedSigLIP, MedGemma and an agent", { placeholder: "title" });
card(s, 0.55, 1.25, 3.9, 2.5, { line: SIGLIP, lw: 1.5 });
txt(s, "MedSigLIP", { x: 0.78, y: 1.45, w: 3.4, h: 0.35, fontSize: 17, bold: true, color: SIGLIP, fontFace: "Cambria" });
txt(s, "google/medsiglip-448", { x: 0.78, y: 1.8, w: 3.4, h: 0.25, fontSize: 9.5, color: MUTED, italic: true });
s.addText([
  { text: "Trained on medical images and text", options: { bullet: true, breakLine: true } },
  { text: "Gives a 1,152-number embedding", options: { bullet: true, breakLine: true } },
  { text: "Beat DINOv2 (88.8%) and RAD-DINO (87.9%)", options: { bullet: true } },
], { x: 0.78, y: 2.12, w: 3.45, h: 1.5, fontSize: 10.5, color: MUTED, isTextBox: true, paraSpaceAfter: 5 });

card(s, 4.7, 1.25, 3.9, 2.5, { line: GEMMA, lw: 1.5 });
txt(s, "MedGemma", { x: 4.93, y: 1.45, w: 3.4, h: 0.35, fontSize: 17, bold: true, color: GEMMA, fontFace: "Cambria" });
txt(s, "google/medgemma-1.5-4b-it", { x: 4.93, y: 1.8, w: 3.4, h: 0.25, fontSize: 9.5, color: MUTED, italic: true });
s.addText([
  { text: "A different architecture, so different errors", options: { bullet: true, breakLine: true } },
  { text: "Also gives a 1,152-number embedding", options: { bullet: true, breakLine: true } },
  { text: "Can also write a description of the image", options: { bullet: true } },
], { x: 4.93, y: 2.12, w: 3.45, h: 1.5, fontSize: 10.5, color: MUTED, isTextBox: true, paraSpaceAfter: 5 });

card(s, 8.85, 1.25, 3.9, 2.5, { line: AGENT, lw: 1.5 });
txt(s, "Agent Controller", { x: 9.08, y: 1.45, w: 3.4, h: 0.35, fontSize: 17, bold: true, color: AGENT, fontFace: "Cambria" });
txt(s, "backend + frontend/agent_review.py", { x: 9.08, y: 1.8, w: 3.4, h: 0.25, fontSize: 9.5, color: MUTED, italic: true });
s.addText([
  { text: "Detects agreement and disagreement", options: { bullet: true, breakLine: true } },
  { text: "Applies safety and reliability checks", options: { bullet: true, breakLine: true } },
  { text: "Decides: answer, or escalate to a human", options: { bullet: true } },
], { x: 9.08, y: 2.12, w: 3.45, h: 1.5, fontSize: 10.5, color: MUTED, isTextBox: true, paraSpaceAfter: 5 });

card(s, 0.55, 4.0, 12.2, 2.3, { fill: PANEL, line: PANEL });
txt(s, "Why a single prediction is not enough", { x: 0.85, y: 4.2, w: 11.6, h: 0.35, fontSize: 15, bold: true, color: INK });
txt(s, "A classifier always returns a class. It cannot say “this image is unlike anything I was trained on”. Our CheXpert investigation showed exactly that failure: the 20 misclassified healthy images were not more pneumonia-like (p = 0.94) — they were further from the training normals (p = 0.005). A second model and an explicit uncertainty path are attempts to catch that case.",
  { x: 0.85, y: 4.6, w: 11.6, h: 1.0, fontSize: 12, color: MUTED });
txt(s, "Both backbones are FROZEN throughout. Only small linear heads (21 KB) were ever trained.", { x: 0.85, y: 5.72, w: 11.6, h: 0.35, fontSize: 12, bold: true, color: SIGLIP });
src(s, "Backbone comparison: README.md | Embedding distances: research/06_chexpert_check/normal_misclassification_analysis/group_comparison.csv");
s.addNotes("Explain the colour code here, because it runs through the whole deck: blue is MedSigLIP, green is MedGemma, purple is the agent controller, orange is human review, red is an incorrect prediction.\n\nThe key sentence is in the grey box. A two-class classifier has no way to express 'this is unfamiliar'. Its score must go somewhere, so an unfamiliar healthy chest gets pushed toward pneumonia. We measured that, and it is the single most useful explanatory result in the project.\n\nStress that nothing was fine-tuned. The entire project trains only a 1,152-to-2 linear layer.");

// =====================================================================
// 5. SECTION: ORIGINAL MEDSIGLIP
// =====================================================================
pres.addSection({ title: "Original experiments" });
s = pres.addSlide({ masterName: "SECTION", sectionTitle: "Original experiments" });
s.addText("Part 2 — The original MedSigLIP experiments", { placeholder: "title" });
s.addText("Architecture, the four-class experiment, the binary experiment, and why the internal numbers misled us", { placeholder: "body" });
s.addNotes("Transition: this is where the project began, before any of the generalisation work.");

// =====================================================================
// 6. ORIGINAL ARCHITECTURE
// =====================================================================
s = pres.addSlide({ masterName: "CONTENT", sectionTitle: "Original experiments" });
s.addText("Original MedSigLIP architecture", { placeholder: "title" });
const steps = [
  ["Chest X-ray", "uploaded image", "7B8794"],
  ["Preprocess", "grayscale,\ntrim borders", "7B8794"],
  ["MedSigLIP\n(FROZEN)", "vision encoder\nnever trained", SIGLIP],
  ["1,152 numbers", "image embedding\nL2 normalised", SIGLIP],
  ["Linear head\n(TRAINED)", "nn.Linear(1152, k)\n21 KB", "C9731F"],
  ["Scores", "one per class", "7B8794"],
  ["Prediction", "highest score", INK],
];
steps.forEach((st, i) => {
  const x = 0.4 + i * 1.84;
  flowBox(s, x, 1.45, 1.6, 1.35, st[0], st[1], st[2], i === 4 ? "FDF3E7" : (i === 2 || i === 3 ? "EAF2F9" : "FFFFFF"));
  if (i < 6) arrow(s, x + 1.63, 2.03, 0.18);
});
card(s, 0.55, 3.15, 5.95, 1.55, { line: SIGLIP, lw: 1.5 });
txt(s, "Experiment A — four classes", { x: 0.8, y: 3.33, w: 5.4, h: 0.3, fontSize: 14, bold: true, color: SIGLIP });
txt(s, "Normal · Pneumonia · COVID-19 · Tuberculosis\n10,777 training / 1,994 validation / 2,791 test images\nAdam, lr 0.001, 10 epochs, best epoch on validation (epoch 7)",
  { x: 0.8, y: 3.68, w: 5.4, h: 0.9, fontSize: 11, color: MUTED });
card(s, 6.8, 3.15, 5.95, 1.55, { line: SIGLIP, lw: 1.5 });
txt(s, "Experiment B — binary", { x: 7.05, y: 3.33, w: 5.4, h: 0.3, fontSize: 14, bold: true, color: SIGLIP });
txt(s, "Normal versus Pneumonia only\n994 validation / 1,393 test images\nSame recipe; best epoch 9",
  { x: 7.05, y: 3.68, w: 5.4, h: 0.9, fontSize: 11, color: MUTED });
card(s, 0.55, 4.95, 12.2, 1.35, { fill: PANEL, line: PANEL });
txt(s, "Why freeze the backbone?", { x: 0.85, y: 5.12, w: 11.6, h: 0.3, fontSize: 13, bold: true, color: INK });
txt(s, "Earlier fine-tuning of DenseNet121 and ResNet18 was abandoned. A frozen backbone with a small trained head reached higher accuracy, trains in seconds on a laptop GPU, and keeps the pretrained medical representation intact. It also makes the comparison between backbones fair — only the head changes.",
  { x: 0.85, y: 5.45, w: 11.6, h: 0.7, fontSize: 11, color: MUTED });
src(s, "Code: training/train_probe.py, backend/predict.py | Checkpoints: models/probe_medsiglip-448.pth, models/probe_medsiglip-448_2class.pth");
s.addNotes("Walk the top row left to right - this is the architecture in seven boxes.\n\nThe two coloured boxes are the only parts that matter for the story. Blue is frozen: MedSigLIP never learns anything in this project. Orange is the only thing that trains: a single linear layer of 1,152 inputs to k outputs, about 21 kilobytes.\n\nMention the abandoned DenseNet and ResNet work briefly - it shows the frozen-backbone choice was tested, not assumed.");

// =====================================================================
// 7. ORIGINAL RESULTS
// =====================================================================
s = pres.addSlide({ masterName: "CONTENT", sectionTitle: "Original experiments" });
s.addText("Original results: excellent, and misleading", { placeholder: "title" });
tbl(s, [
  hdr(["Task", "Head", "Split", "n", "Accuracy", "Macro F1", "AUC", "Loss"]),
  ["4-class", "softmax", "Validation", "1,994", "96.19%", "0.9620", "0.9973", "0.1065"],
  [{ text: "4-class", options: { bold: true } }, { text: "softmax", options: { bold: true } }, { text: "Test", options: { bold: true } },
   { text: "2,791", options: { bold: true } }, { text: "95.63%", options: { bold: true, color: SIGLIP } },
   { text: "0.9564", options: { bold: true } }, { text: "0.9961", options: { bold: true } }, { text: "0.1223", options: { bold: true } }],
  ["4-class", "sigmoid", "Test", "2,791", "94.52%", "0.9455", "0.9931", "0.1264"],
  ["2-class", "softmax", "Validation", "994", "99.40%", "0.9940", "0.9999", "0.0178"],
  [{ text: "2-class", options: { bold: true } }, { text: "softmax", options: { bold: true } }, { text: "Test", options: { bold: true } },
   { text: "1,393", options: { bold: true } }, { text: "98.35%", options: { bold: true, color: SIGLIP } },
   { text: "0.9835", options: { bold: true } }, { text: "0.9993", options: { bold: true } }, { text: "0.0342", options: { bold: true } }],
], { x: 0.55, y: 1.25, w: 7.6, colW: [1.0, 0.85, 1.15, 0.8, 1.1, 0.95, 0.9, 0.85], rowH: 0.3 });

txt(s, "Per-class recall, 4-class test", { x: 0.55, y: 3.45, w: 7.6, h: 0.3, fontSize: 13, bold: true, color: INK });
tbl(s, [
  hdr(["Class", "n", "Precision", "Recall", "F1"]),
  ["Covid-19", "700", "0.9426", "0.9357", "0.9391"],
  ["Normal", "700", "0.9268", "0.9214", "0.9241"],
  ["Pneumonia", "693", "0.9742", "0.9812", "0.9777"],
  ["Tuberculosis", "698", "0.9819", "0.9871", "0.9845"],
], { x: 0.55, y: 3.8, w: 7.6, colW: [2.0, 1.1, 1.6, 1.5, 1.4], rowH: 0.3 });

card(s, 8.5, 1.25, 4.25, 5.05, { fill: "FBE9E7", line: WRONG, lw: 1.5 });
txt(s, "Then we tested elsewhere", { x: 8.75, y: 1.45, w: 3.75, h: 0.35, fontSize: 15, bold: true, color: WRONG, fontFace: "Cambria" });
const ext = [
  ["NIH ChestX-ray14, 4-class", "6.50%", "said COVID-19 for 179 of 200"],
  ["NIH ChestX-ray14, 2-class", "67.0%", "200 images"],
  ["Indiana, full app pipeline", "0 / 20", "pneumonia cases found"],
];
ext.forEach((e, i) => {
  const y = 1.95 + i * 1.05;
  txt(s, e[0], { x: 8.75, y, w: 3.75, h: 0.28, fontSize: 11, color: MUTED, bold: true });
  txt(s, e[1], { x: 8.75, y: y + 0.28, w: 3.75, h: 0.42, fontSize: 24, bold: true, color: WRONG, fontFace: "Cambria" });
  txt(s, e[2], { x: 8.75, y: y + 0.7, w: 3.75, h: 0.28, fontSize: 10, color: MUTED });
});
txt(s, "Mean confidence when wrong on NIH: 91%. 155 of 200 were wrong AND over 80% sure.",
  { x: 8.75, y: 5.2, w: 3.75, h: 0.9, fontSize: 11, color: WRONG, bold: true });
src(s, "Sources: outputs/softmax_vs_sigmoid_metrics.csv, outputs/nih_external_metrics.csv, research/01_old_experiment/indiana_pipeline_test/pipeline_results.csv");
s.addNotes("Give the left side about twenty seconds. The internal numbers are genuinely good and nobody disputes them.\n\nThen move to the red panel and slow down. The same model, same weights, no changes - 6.5% on NIH. It answered COVID-19 for 179 of 200 images, and when it was wrong it was on average 91% confident.\n\nThat combination - high accuracy at home, near-zero accuracy away, high confidence while wrong - is the signature of shortcut learning. Part 3 is how we proved it.");

// =====================================================================
// 8. SECTION: BIAS INVESTIGATION
// =====================================================================
pres.addSection({ title: "Dataset bias" });
s = pres.addSlide({ masterName: "SECTION", sectionTitle: "Dataset bias" });
s.addText("Part 3 — Dataset bias investigation", { placeholder: "title" });
s.addText("What we proved, what we ruled out, and what remains a possible explanation", { placeholder: "body" });
s.addNotes("Transition: we did not guess at the cause. This section is the diagnosis.");

// =====================================================================
// 9. METADATA EXPERIMENT
// =====================================================================
s = pres.addSlide({ masterName: "CONTENT", sectionTitle: "Dataset bias" });
s.addText("Proof: a model with no pixels reaches 98%", { placeholder: "title" });
txt(s, "We trained a classifier on file properties only — width, height,\naspect ratio, file size, bytes per pixel, JPEG flag. It never saw an X-ray.",
  { x: 0.55, y: 1.18, w: 6.6, h: 0.5, fontSize: 12, color: MUTED });
tbl(s, [
  hdr(["Classifier", "Normal vs Pneumonia", "Four-class"]),
  [{ text: "File properties only (no pixels)", options: { bold: true } },
   { text: "98.00%", options: { bold: true, color: WRONG, fontSize: 13 } },
   { text: "91.54%", options: { bold: true, color: WRONG, fontSize: 13 } }],
  ["MedSigLIP + trained probe", "98.35%", "95.63%"],
  ["Difference", "0.35 points", "4.09 points"],
], { x: 0.55, y: 1.75, w: 6.6, colW: [3.2, 1.8, 1.6], rowH: 0.36 });

txt(s, "The rule the decision tree learned", { x: 0.55, y: 3.45, w: 6.6, h: 0.3, fontSize: 13, bold: true, color: INK });
card(s, 0.55, 3.8, 6.6, 1.85, { fill: "1F2933", line: "1F2933" });
txt(s, "if bytes_per_pixel ≤ 0.14 and width ≤ 1718\n      →  Pneumonia\n\nif bytes_per_pixel > 0.14 and width ≤ 676\n      →  Tuberculosis\n\nif bytes_per_pixel > 0.14 and width > 676\n      →  COVID-19",
  { x: 0.8, y: 3.98, w: 6.1, h: 1.5, fontSize: 10.5, color: "C9D6DF", fontFace: "Courier New" });

txt(s, "Each class had its own file signature", { x: 7.5, y: 1.2, w: 5.25, h: 0.3, fontSize: 13, bold: true, color: INK });
tbl(s, [
  hdr(["Class", "Format", "Median size", "Ratio"]),
  ["COVID-19", "PNG 100%", "1024×999", "1.02"],
  ["Normal", "PNG 61% / JPEG 39%", "512×512", "1.00"],
  [{ text: "Pneumonia", options: { bold: true, color: WRONG } }, { text: "JPEG 100%", options: { bold: true, color: WRONG } },
   { text: "1160×776", options: { bold: true, color: WRONG } }, { text: "1.49", options: { bold: true, color: WRONG } }],
  ["Tuberculosis", "PNG 100%", "512×512", "1.00"],
], { x: 7.5, y: 1.55, w: 5.25, colW: [1.4, 1.75, 1.2, 0.9], rowH: 0.34 });
card(s, 7.5, 3.45, 5.25, 2.2, { fill: "FBE9E7", line: WRONG, lw: 1.5 });
txt(s, "And it explains the Indiana failure", { x: 7.75, y: 3.63, w: 4.75, h: 0.3, fontSize: 13, bold: true, color: WRONG });
txt(s, "Indiana images are square PNGs — the signature of our Tuberculosis and COVID-19 classes.\n\nOf 20 Indiana pneumonia cases the model called 10 Tuberculosis and 8 COVID-19. 18 of 20 went to the two square-PNG classes, and Pneumonia was never chosen.",
  { x: 7.75, y: 3.98, w: 4.75, h: 1.55, fontSize: 11, color: MUTED });
src(s, "Verified: research/02_finding_the_cause/original_pool_audit/image_inventory.csv (15,600 images) | 3,900 of 3,900 pneumonia images are JPEG; 0 of 3,900 tuberculosis images are");
s.addNotes("This is the most important slide in Part 3 and probably the strongest single result in the project.\n\nThe argument is simple: if a model that never sees a pixel can score 98.00% on our data, then our data can be separated without looking at lungs. That does not by itself prove the neural model used that route - say so - but combined with the Indiana prediction pattern on the right it is very hard to explain any other way.\n\nThe model does not read file extensions. But JPEG compression leaves visible texture, and a 1.49 ratio image is squashed differently when everything is resized to 448 square. Both are in the pixels.");

// =====================================================================
// 10. PROVEN VS POSSIBLE + LEAKAGE
// =====================================================================
s = pres.addSlide({ masterName: "CONTENT", sectionTitle: "Dataset bias" });
s.addText("Proven, ruled out, and still possible", { placeholder: "title" });
card(s, 0.55, 1.2, 3.9, 2.6, { line: SIGLIP, lw: 1.5 });
txt(s, "Proven by measurement", { x: 0.78, y: 1.38, w: 3.45, h: 0.3, fontSize: 13, bold: true, color: SIGLIP });
s.addText([
  { text: "File properties alone separate the classes (98.00%)", options: { bullet: true, breakLine: true } },
  { text: "Embeddings identify the source dataset for 40 of 40 images", options: { bullet: true, breakLine: true } },
  { text: "The score collapse is reproduced exactly by the embedding shift times the fixed weights", options: { bullet: true } },
], { x: 0.78, y: 1.72, w: 3.45, h: 1.95, fontSize: 10.5, color: MUTED, isTextBox: true, paraSpaceAfter: 6 });

card(s, 4.7, 1.2, 3.9, 2.6, { line: "7B8794", lw: 1.5 });
txt(s, "Ruled out by measurement", { x: 4.93, y: 1.38, w: 3.45, h: 0.3, fontSize: 13, bold: true, color: "5A6670" });
s.addText([
  { text: "Resolution, brightness, contrast, border crop: together under 1 point of a 41-point gap", options: { bullet: true, breakLine: true } },
  { text: "Re-styling an external image to match training does not work", options: { bullet: true, breakLine: true } },
  { text: "You can edit a file; you cannot edit a patient", options: { bullet: true } },
], { x: 4.93, y: 1.72, w: 3.45, h: 1.95, fontSize: 10.5, color: MUTED, isTextBox: true, paraSpaceAfter: 6 });

card(s, 8.85, 1.2, 3.9, 2.6, { line: HUMAN, lw: 1.5 });
txt(s, "Possible, not proven", { x: 9.08, y: 1.38, w: 3.45, h: 0.3, fontSize: 13, bold: true, color: HUMAN });
s.addText([
  { text: "Paediatric versus adult anatomy", options: { bullet: true, breakLine: true } },
  { text: "Imaging equipment and exposure", options: { bullet: true, breakLine: true } },
  { text: "Patient positioning (AP, PA, portable)", options: { bullet: true, breakLine: true } },
  { text: "These correlate with class but were not isolated", options: { bullet: true } },
], { x: 9.08, y: 1.72, w: 3.45, h: 1.95, fontSize: 10.5, color: MUTED, isTextBox: true, paraSpaceAfter: 6 });

txt(s, "We also had to correct our own first rebuild", { x: 0.55, y: 4.0, w: 12.2, h: 0.32, fontSize: 15, bold: true, color: INK });
tbl(s, [
  hdr(["Fault found by review", "Scale", "Correction"]),
  ["Original test images used in training", "239 (control) / 114 (multisource)", "Banned all 612 Guangzhou patients appearing in the Testing folder"],
  ["One NIH patient in both classes", "589 patients", "Kept them for Pneumonia only (the scarcer class)"],
  ["Byte-identical duplicates in Kermany", "3 image pairs", "Skipped; kept selecting until the quota was met"],
  ["Bootstrap resampled images, not patients", "all intervals", "Resample patient groups — one patient can give 3 images"],
], { x: 0.55, y: 4.4, w: 12.2, colW: [3.9, 2.9, 5.4], rowH: 0.36 });
src(s, "Corrected run: research/03_medsiglip_model/patient_overlap_report.json | Flawed run preserved at research/02_finding_the_cause/first_rebuild_with_leak/ with its fault documented");
s.addNotes("The three columns are the honesty of this project: what we proved, what we eliminated, and what we still cannot separate.\n\nThe middle column contains an experiment that failed and is worth describing. We tried converting external images to look like training images - resize, re-encode, match brightness. It moved under one point of a forty-one point gap. You can edit a file; you cannot edit a patient's anatomy.\n\nThe bottom table is self-criticism and you should present it as a strength. An independent review found that our first corrected dataset had test images in its training data. We fixed it, kept both runs, and documented the fault.");

// =====================================================================
// 11. SECTION: NEW MEDSIGLIP
// =====================================================================
pres.addSection({ title: "Corrected MedSigLIP" });
s = pres.addSlide({ masterName: "SECTION", sectionTitle: "Corrected MedSigLIP" });
s.addText("Part 4 — The corrected MedSigLIP model", { placeholder: "title" });
s.addText("research/03_medsiglip_model — construction, training, and performance on four external datasets", { placeholder: "body" });
s.addNotes("Transition: this is the fix, and the evidence for whether it worked.");

// =====================================================================
// 12. TRAINING WORKFLOW DIAGRAM
// =====================================================================
s = pres.addSlide({ masterName: "CONTENT", sectionTitle: "Corrected MedSigLIP" });
s.addText("Corrected training workflow", { placeholder: "title" });
// row 1 - data
flowBox(s, 0.55, 1.2, 2.5, 0.95, "Guangzhou (Kermany)", "500 Normal\n500 Pneumonia", SIGLIP, "EAF2F9");
flowBox(s, 3.3, 1.2, 2.5, 0.95, "NIH ChestX-ray14", "500 Normal\n500 Pneumonia", SIGLIP, "EAF2F9");
arrow(s, 5.95, 1.6, 0.25);
flowBox(s, 6.4, 1.2, 2.6, 0.95, "Exclusion gates", "612 test patients, 589 cross-class,\n3 duplicates removed", HUMAN, "FDF3E7");
arrow(s, 9.15, 1.6, 0.25);
flowBox(s, 9.6, 1.2, 3.15, 0.95, "Patient-group split", "350 train / 75 val / 75 test\nper source, per class", AGENT, "F1ECF7");
// row 2 - preprocessing
flowBox(s, 0.55, 2.45, 2.5, 0.95, "Normalise image", "grey → black square pad\n→ 512×512 → PNG", "7B8794");
arrow(s, 3.2, 2.85, 0.25);
flowBox(s, 3.65, 2.45, 2.5, 0.95, "MedSigLIP FROZEN", "1,152-number embedding\nL2 normalised", SIGLIP, "EAF2F9");
arrow(s, 6.3, 2.85, 0.25);
flowBox(s, 6.75, 2.45, 2.5, 0.95, "Standardise", "mean and std from\nTRAINING data only", "7B8794");
arrow(s, 9.4, 2.85, 0.25);
flowBox(s, 9.85, 2.45, 2.9, 0.95, "nn.Linear(1152, 2)", "Adam 0.001 · 10 epochs\nbest val epoch kept", HUMAN, "FDF3E7");
// gates row
card(s, 0.55, 3.7, 12.2, 1.1, { fill: PANEL, line: PANEL });
txt(s, "Three gates run before any training", { x: 0.8, y: 3.85, w: 4.0, h: 0.3, fontSize: 12, bold: true, color: INK });
txt(s, "Gate A  file properties, original files — diagnostic   →  0.710", { x: 0.8, y: 4.16, w: 4.1, h: 0.25, fontSize: 10.5, color: MUTED });
txt(s, "Gate B  file properties, after normalising — diagnostic   →  0.570", { x: 4.9, y: 4.16, w: 4.4, h: 0.25, fontSize: 10.5, color: MUTED });
txt(s, "Gate C  source-class balance — MUST PASS   →  PASSED", { x: 9.3, y: 4.16, w: 3.4, h: 0.25, fontSize: 10.5, color: SIGLIP, bold: true });
txt(s, "Gate C halted an earlier run when it found 3 duplicate images. A check that cannot stop you is decoration.", { x: 0.8, y: 4.45, w: 11.7, h: 0.25, fontSize: 10, color: MUTED, italic: true });

tbl(s, [
  hdr(["Split", "Guangzhou Normal", "Guangzhou Pneumonia", "NIH Normal", "NIH Pneumonia", "Total"]),
  ["Training", "350", "350", "350", "350", "1,400"],
  ["Validation", "75", "75", "75", "75", "300"],
  ["Testing", "75", "75", "75", "75", "300"],
], { x: 0.55, y: 5.0, w: 12.2, colW: [1.8, 2.3, 2.5, 2.0, 2.2, 1.4], rowH: 0.31 });
txt(s, "No patient group appears in two splits or in two classes. Verified, zero violations.", { x: 0.55, y: 6.28, w: 12.2, h: 0.25, fontSize: 10.5, bold: true, color: SIGLIP });
src(s, "Scripts: research/03_medsiglip_model/scripts/ | Manifest: dataset_manifest.csv (2,700 rows with before/after SHA-256)");
s.addNotes("Walk the top row first - that is data selection and the exclusion gates. Then the second row - that is what happens to each image.\n\nThe important design decision is in the third box of row two: MedSigLIP is frozen. We extract an embedding once and never touch the backbone. Standardisation statistics come from training data only, which matters because computing them on the test set would leak information.\n\nSpend a moment on the grey gate band. Gates A and B are diagnostics we expected to fail; Gate C is a hard stop and it did stop us once, on three duplicate images hidden in the source dataset.");

// =====================================================================
// 13. RESULTS ACROSS DATASETS
// =====================================================================
s = pres.addSlide({ masterName: "CONTENT", sectionTitle: "Corrected MedSigLIP" });
s.addText("Corrected model: internal and external results", { placeholder: "title" });
tbl(s, [
  hdr(["Test set", "Hospital seen in training?", "Old probe", "Control (1 source)", "Multisource", "Guangzhou-only 700"]),
  ["Original internal test (1,400)", "yes", { text: "0.985", options: { bold: true } }, "0.928", "0.916", "0.908"],
  ["New held-out test (300)", "yes", "0.850", { text: "0.907", options: { bold: true, color: SIGLIP } }, "0.897", "0.903"],
  ["Indiana 80", "no", { text: "0.650", options: { color: WRONG, bold: true } }, "0.875", "0.888", { text: "0.900", options: { bold: true, color: SIGLIP } }],
  ["Indiana 40", "no", { text: "0.600", options: { color: WRONG, bold: true } }, "0.900", "0.900", { text: "0.925", options: { bold: true, color: SIGLIP } }],
  ["NIH held-out 600", "yes", "0.625", "0.672", { text: "0.677", options: { bold: true } }, "0.670"],
  ["CheXpert 100", "no", "not tested", "not tested", { text: "0.750", options: { bold: true, color: HUMAN } }, "not tested"],
], { x: 0.55, y: 1.2, w: 12.2, colW: [3.1, 2.3, 1.6, 1.9, 1.7, 1.6], rowH: 0.33 });
txt(s, "Balanced accuracy. Each probe is given the image preparation it was trained on.", { x: 0.55, y: 3.55, w: 7, h: 0.25, fontSize: 10, color: MUTED, italic: true });

statCard(s, 0.55, 3.95, 2.9, "INDIANA PNEUMONIA", "12 → 33", "of 40 found, old → corrected", SIGLIP);
statCard(s, 3.65, 3.95, 2.9, "INTERNAL ACCURACY", "0.92", "down from 0.985 — the price of the fix", HUMAN);
statCard(s, 6.75, 3.95, 2.9, "SHORTCUT REMAINING", "57.0%", "down from 98.0%; floor is 50%", HUMAN);
statCard(s, 9.85, 3.95, 2.9, "HOSPITAL FROM EMBEDDING", "99.67%", "allowed — only class must not follow", MUTED);

card(s, 0.55, 5.6, 12.2, 0.9, { fill: PANEL, line: PANEL });
txt(s, "The finding that surprised us: mixing hospitals was not what helped.", { x: 0.85, y: 5.72, w: 11.6, h: 0.28, fontSize: 12, bold: true, color: INK });
txt(s, "The best external score came from a single-hospital probe trained on 700 images. What both corrected probes share is that source no longer predicts class. With 80 test images the top three cannot be separated — which is not the same as saying they perform equally.",
  { x: 0.85, y: 6.0, w: 11.6, h: 0.45, fontSize: 11, color: MUTED });
src(s, "research/03_medsiglip_model/results.csv, cross_source_results.csv | research/06_chexpert_check/chexpert_test/metrics.json");
s.addNotes("Read the Indiana rows first - that is the headline. 0.650 to 0.900 balanced accuracy, and 12 of 40 pneumonia cases found becoming 33 of 40.\n\nThen be honest about the first row: internal accuracy fell from 0.985 to about 0.92. Frame it correctly - the old number was partly earned by file properties, so a lower honest number that transfers is worth more.\n\nThe grey box at the bottom is where a careful professor will push. Our control probe, trained on one hospital, did as well as the two-hospital probe. So the mechanism is not diversity of hospitals - it is that source stopped predicting class. Do not claim the two are statistically equivalent; say the study cannot separate them.");

// =====================================================================
// 14. CHEXPERT
// =====================================================================
s = pres.addSlide({ masterName: "CONTENT", sectionTitle: "Corrected MedSigLIP" });
s.addText("CheXpert: a hospital never seen before", { placeholder: "title" });
txt(s, "100 images · 50 Normal, 50 Pneumonia · 100 different patients · Stanford Hospital · checked against all 16,242 X-rays used before: zero overlap",
  { x: 0.55, y: 1.18, w: 12.2, h: 0.3, fontSize: 11.5, color: MUTED });
statCard(s, 0.55, 1.6, 2.9, "SENSITIVITY", "90%", "45 of 50 pneumonia found", SIGLIP);
statCard(s, 3.65, 1.6, 2.9, "SPECIFICITY", "60%", "20 of 50 healthy called sick", WRONG);
statCard(s, 6.75, 1.6, 2.9, "ACCURACY", "0.750", "95% range 0.66 to 0.83", INK);
statCard(s, 9.85, 1.6, 2.9, "ROC-AUC", "0.876", "ranking quality", SIGLIP);

txt(s, "Confusion matrix", { x: 0.55, y: 3.35, w: 5.5, h: 0.28, fontSize: 13, bold: true, color: INK });
tbl(s, [
  [{ text: "", options: { fill: { color: "FFFFFF" } } }, ...hdr(["Predicted Normal", "Predicted Pneumonia"])],
  [{ text: "Actually Normal", options: { bold: true, fill: { color: "F2F4F6" } } },
   { text: "30", options: { bold: true, fontSize: 15, color: SIGLIP, align: "center" } },
   { text: "20", options: { bold: true, fontSize: 15, color: WRONG, align: "center" } }],
  [{ text: "Actually Pneumonia", options: { bold: true, fill: { color: "F2F4F6" } } },
   { text: "5", options: { bold: true, fontSize: 15, color: WRONG, align: "center" } },
   { text: "45", options: { bold: true, fontSize: 15, color: SIGLIP, align: "center" } }],
], { x: 0.55, y: 3.7, w: 5.9, colW: [2.1, 1.9, 1.9], rowH: 0.45 });

card(s, 6.75, 3.35, 6.0, 2.95, { fill: "FDF3E7", line: HUMAN, lw: 1.5 });
txt(s, "Accuracy 0.750 but AUC 0.876 — and that gap is the finding", { x: 7.0, y: 3.55, w: 5.5, h: 0.3, fontSize: 13, bold: true, color: HUMAN });
txt(s, "ROC-AUC ignores where the deciding line sits and only asks whether sick images score higher than healthy ones. They do. The model sorts well; the 0.5 line is simply in the wrong place for this hospital.",
  { x: 7.0, y: 3.9, w: 5.5, h: 0.8, fontSize: 11, color: MUTED });
tbl(s, [
  hdr(["Line", "False alarms", "Pneumonia found", "Bal. acc"]),
  ["0.5 (current)", "20", "45 / 50", "0.750"],
  [{ text: "0.7", options: { bold: true } }, { text: "9", options: { bold: true } }, { text: "41 / 50", options: { bold: true } }, { text: "0.820", options: { bold: true, color: HUMAN } }],
  ["0.9", "3", "29 / 50", "0.760"],
], { x: 7.0, y: 4.75, w: 5.5, colW: [1.5, 1.3, 1.5, 1.2], rowH: 0.3 });
txt(s, "We did NOT move the threshold. Choosing 0.7 from this table would use the images being scored.",
  { x: 7.0, y: 5.95, w: 5.5, h: 0.3, fontSize: 10.5, bold: true, color: WRONG });
src(s, "research/06_chexpert_check/chexpert_test/ — metrics.json, individual_predictions.csv, roc_points.csv | Source: CheXpert via HF danjacobellis/chexpert");
s.addNotes("Read the four stat cards left to right, then stop on specificity. Two false alarms for every five healthy patients would be unacceptable in a clinic.\n\nThe orange panel is the insight. Accuracy and AUC disagree, and that disagreement is informative: the model's ranking is good, its decision point is wrong for this hospital. A threshold of 0.7 would cut false alarms from 20 to 9 while still finding 41 of 50 pneumonia cases.\n\nBe emphatic about the red line at the bottom. We did not move the threshold, because choosing it from this table would be fitting to the test set. It must be chosen on separate validation data from another hospital.");

// =====================================================================
// 15. NORMAL MISCLASSIFICATION
// =====================================================================
s = pres.addSlide({ masterName: "CONTENT", sectionTitle: "Corrected MedSigLIP" });
s.addText("Why 20 healthy images were called pneumonia", { placeholder: "title" });
txt(s, "We compared the 20 wrong against the 30 right on 19 measurements.", { x: 0.55, y: 1.18, w: 12.2, h: 0.28, fontSize: 12, color: MUTED });
tbl(s, [
  hdr(["Measurement", "Wrong (20)", "Right (30)", "p-value", "Verdict"]),
  [{ text: "Closeness to training NORMAL images", options: { bold: true } }, "0.668", "0.750",
   { text: "0.005", options: { bold: true, color: SIGLIP } }, { text: "different", options: { bold: true, color: SIGLIP } }],
  [{ text: "Normal minus Pneumonia margin", options: { bold: true } }, "0.071", "0.139",
   { text: "0.001", options: { bold: true, color: SIGLIP } }, { text: "different", options: { bold: true, color: SIGLIP } }],
  [{ text: "Closeness to training PNEUMONIA images", options: { bold: true } }, "0.597", "0.611",
   { text: "0.94", options: { bold: true, color: WRONG } }, { text: "NO difference", options: { bold: true, color: WRONG } }],
  ["Age / sex / AP-PA view", "—", "—", "0.22 / 1.00 / 0.39", "no difference"],
  ["Size / aspect / contrast / sharpness", "—", "—", "0.09 – 0.91", "no difference"],
  ["Visible tubes and support devices", "9 / 20", "8 / 30", "0.23", "no difference"],
  ["Portable (“PORT”) bedside film", "5 / 20", "5 / 30", "0.49", "no difference"],
], { x: 0.55, y: 1.55, w: 7.5, colW: [2.75, 0.95, 0.95, 1.35, 1.5], rowH: 0.3 });

card(s, 8.35, 1.55, 4.4, 2.3, { fill: "EAF2F9", line: SIGLIP, lw: 1.5 });
txt(s, "The conclusion", { x: 8.6, y: 1.73, w: 3.9, h: 0.3, fontSize: 14, bold: true, color: SIGLIP, fontFace: "Cambria" });
txt(s, "The wrong images are NOT more pneumonia-like. They are further from the healthy images the model was trained on.\n\nWith only two choices, an unfamiliar healthy chest has nowhere for its score to go but Pneumonia. The model did not see pneumonia — it failed to recognise health.",
  { x: 8.6, y: 2.1, w: 3.9, h: 1.6, fontSize: 11, color: MUTED });

card(s, 8.35, 4.0, 4.4, 1.6, { fill: "FDF3E7", line: HUMAN, lw: 1.5 });
txt(s, "A hypothesis we had to drop", { x: 8.6, y: 4.16, w: 3.9, h: 0.28, fontSize: 12, bold: true, color: HUMAN });
txt(s, "The six worst errors were all portable bedside films. Reading the burned-in text on all 50 images killed it: 25% versus 17%, p = 0.49.\n\nBut portable films ARE the most confident errors (0.841 vs 0.650, p = 0.033).",
  { x: 8.6, y: 4.47, w: 3.9, h: 1.0, fontSize: 10.5, color: MUTED });

txt(s, "Limitations of this investigation", { x: 0.55, y: 4.5, w: 7.5, h: 0.28, fontSize: 12, bold: true, color: INK });
s.addText([
  { text: "20 versus 30 images — only a large difference can show", options: { bullet: true, breakLine: true } },
  { text: "19 comparisons tested; about one false positive is expected by chance", options: { bullet: true, breakLine: true } },
  { text: "Brightness was “significant” (p = 0.0025) but differs by 0.004 — significant is not important", options: { bullet: true, breakLine: true } },
  { text: "CheXpert labels are machine-made; some of the 20 may not be truly healthy", options: { bullet: true, breakLine: true } },
  { text: "No clinician reviewed these images. Region maps show score sensitivity, NOT abnormality", options: { bullet: true } },
], { x: 0.55, y: 4.82, w: 7.5, h: 1.5, fontSize: 9.5, color: MUTED, isTextBox: true, paraSpaceAfter: 2 });
src(s, "research/06_chexpert_check/normal_misclassification_analysis/ — group_comparison.csv, burned_in_text_readings.csv, findings.md");
s.addNotes("The third row of the table is the one to dwell on. The wrong images are no closer to pneumonia than the right ones, with a p-value of 0.94. That rules out the obvious explanation.\n\nWhat IS different is distance from the training normals. That is a dataset-shift problem, not a disease-recognition problem.\n\nThe orange box is a hypothesis I formed and then disproved. I thought portable bedside films were the cause, based on the six worst errors. Reading all fifty showed 25 percent versus 17 percent, nowhere near significant. Present this as the method working - the cheap check killed a wrong idea before it reached a conclusion.\n\nDo not skip the limitations list. The professor will ask about multiple comparisons, and we have already accounted for it.");

// =====================================================================
// 16. SECTION: MEDGEMMA
// =====================================================================
pres.addSection({ title: "MedGemma" });
s = pres.addSlide({ masterName: "SECTION", sectionTitle: "MedGemma" });
s.addText("Part 5 — MedGemma as a second opinion", { placeholder: "title" });
s.addText("research/04_medgemma_model — architecture, results, and why calibration became necessary", { placeholder: "body" });
s.addNotes("Transition: one model was not enough, so we built a second with a different architecture.");

// =====================================================================
// 17. MEDGEMMA ARCHITECTURE + RESULTS
// =====================================================================
s = pres.addSlide({ masterName: "CONTENT", sectionTitle: "MedGemma" });
s.addText("MedGemma: architecture and results", { placeholder: "title" });
flowBox(s, 0.55, 1.2, 2.0, 0.9, "Chest X-ray", "RGB image", "7B8794");
arrow(s, 2.7, 1.56, 0.2);
flowBox(s, 3.05, 1.2, 2.4, 0.9, "MedGemma vision\n(FROZEN)", "final vision tokens", GEMMA, "E8F2EB");
arrow(s, 5.6, 1.56, 0.2);
flowBox(s, 5.95, 1.2, 2.4, 0.9, "Mean + L2 norm", "1,152 numbers", GEMMA, "E8F2EB");
arrow(s, 8.5, 1.56, 0.2);
flowBox(s, 8.85, 1.2, 2.0, 0.9, "nn.Linear(1152,2)", "TRAINED", HUMAN, "FDF3E7");
arrow(s, 11.0, 1.56, 0.2);
flowBox(s, 11.35, 1.2, 1.4, 0.9, "Prediction", "", INK);

tbl(s, [
  hdr(["Split", "Normal", "Pneumonia", "Total"]),
  ["Training", "15", "15", "30"],
  ["Validation", "35", "35", "70"],
  ["Testing", "60", "60", "120"],
], { x: 0.55, y: 2.4, w: 4.0, colW: [1.2, 1.0, 1.1, 0.7], rowH: 0.3 });
txt(s, "One image per patient group. Adam 0.001, 20 epochs, epoch 20 selected on validation loss. Head fixed before test images were encoded.",
  { x: 0.55, y: 3.75, w: 4.0, h: 0.6, fontSize: 10, color: MUTED, italic: true });

tbl(s, [
  hdr(["Source", "Correct", "Accuracy", "Sensitivity", "Specificity", "Precision", "F1", "ROC-AUC"]),
  [{ text: "Overall", options: { bold: true } }, { text: "107 / 120", options: { bold: true } },
   { text: "89.17%", options: { bold: true, color: GEMMA } }, { text: "80.00%", options: { bold: true, color: WRONG } },
   { text: "98.33%", options: { bold: true, color: GEMMA } }, "97.96%", "0.881", "0.970"],
  ["Guangzhou", "56 / 60", "93.33%", "86.67%", "100.00%", "100.00%", "0.929", "0.996"],
  ["NIH", "51 / 60", "85.00%", "73.33%", "96.67%", "95.65%", "0.830", "0.969"],
], { x: 4.85, y: 2.4, w: 7.9, colW: [1.2, 1.0, 1.0, 1.1, 1.1, 1.0, 0.7, 0.8], rowH: 0.33 });
txt(s, "12 of its 13 errors were missed pneumonia cases.", { x: 4.85, y: 3.75, w: 7.9, h: 0.25, fontSize: 10.5, color: WRONG, bold: true });

card(s, 0.55, 4.3, 6.0, 2.0, { fill: "E8F2EB", line: GEMMA, lw: 1.5 });
txt(s, "The two models fail in opposite directions", { x: 0.8, y: 4.48, w: 5.5, h: 0.3, fontSize: 13, bold: true, color: GEMMA });
tbl(s, [
  hdr(["", "Sensitivity", "Specificity"]),
  [{ text: "MedGemma (internal test)", options: { color: GEMMA, bold: true } }, "80%", { text: "98.33%", options: { bold: true } }],
  [{ text: "MedSigLIP (CheXpert)", options: { color: SIGLIP, bold: true } }, { text: "90%", options: { bold: true } }, "60%"],
], { x: 0.8, y: 4.85, w: 5.5, colW: [2.6, 1.45, 1.45], rowH: 0.31 });
txt(s, "On paper they should complement each other. Part 7 tests whether they do.", { x: 0.8, y: 5.95, w: 5.5, h: 0.25, fontSize: 10.5, color: MUTED, italic: true });

card(s, 6.75, 4.3, 6.0, 2.0, { fill: "FDF3E7", line: HUMAN, lw: 1.5 });
txt(s, "Why calibration became necessary", { x: 7.0, y: 4.48, w: 5.5, h: 0.3, fontSize: 13, bold: true, color: HUMAN });
txt(s, "MedGemma's raw scores are compressed into a far narrower range. The saved policy records each fitted scale:",
  { x: 7.0, y: 4.78, w: 5.5, h: 0.42, fontSize: 10.5, color: MUTED });
tbl(s, [
  hdr(["Model", "Calibration scale"]),
  [{ text: "MedSigLIP", options: { color: SIGLIP, bold: true } }, "3.047"],
  [{ text: "MedGemma", options: { color: GEMMA, bold: true } }, { text: "0.029", options: { bold: true, color: HUMAN } }],
], { x: 7.0, y: 5.22, w: 5.5, colW: [2.6, 2.9], rowH: 0.26 });
txt(s, "About 107× narrower — raw scores cannot be compared or averaged directly.", { x: 7.0, y: 6.04, w: 5.5, h: 0.24, fontSize: 9.5, color: MUTED, italic: true });
src(s, "research/04_medgemma_model/findings.md, evaluation_metrics.json | Calibration: research/05_hybrid_model/controller_validation_policy.json");
s.addNotes("The architecture is deliberately the same shape as MedSigLIP's: frozen backbone, 1,152 numbers, one linear layer. Only the backbone differs. That makes the comparison fair.\n\nNote the small training set - 15 images per class. That was a deliberate low-data test.\n\nThe two coloured boxes at the bottom are the setup for the whole hybrid section. MedGemma is cautious: 98.33% specificity but only 80% sensitivity, and twelve of its thirteen errors were missed pneumonia. MedSigLIP on CheXpert was the mirror image. Two models failing in opposite directions is exactly the situation where combining them should help.\n\nThe orange box explains a technical necessity: MedGemma's raw scores span a range about 107 times narrower, so you cannot simply average the two models' outputs. They must be calibrated first.");

// =====================================================================
// 18. SECTION: HYBRID
// =====================================================================
pres.addSection({ title: "Hybrid and agent" });
s = pres.addSlide({ masterName: "SECTION", sectionTitle: "Hybrid and agent" });
s.addText("Parts 6–9 — Hybrid architecture and the agentic controller", { placeholder: "title" });
s.addText("Six configurations, the collaboration truth table, and the conditional-review workflow", { placeholder: "body" });
s.addNotes("Transition: now we combine them, and test honestly whether the combination is better.");

// =====================================================================
// 19. HYBRID ARCHITECTURE
// =====================================================================
s = pres.addSlide({ masterName: "CONTENT", sectionTitle: "Hybrid and agent" });
s.addText("Hybrid architecture and the saved policy", { placeholder: "title" });
flowBox(s, 0.55, 1.25, 2.6, 1.0, "MedSigLIP", "primary classifier\nraw score", SIGLIP, "EAF2F9");
flowBox(s, 0.55, 2.45, 2.6, 1.0, "MedGemma", "independent\nsecond opinion", GEMMA, "E8F2EB");
arrow(s, 3.3, 2.3, 0.3);
flowBox(s, 3.8, 1.25, 2.6, 1.0, "Calibrate", "centre, scale,\nslope, intercept", "7B8794");
flowBox(s, 3.8, 2.45, 2.6, 1.0, "Weight", "0.4022 MedSigLIP\n0.5978 MedGemma", AGENT, "F1ECF7");
arrow(s, 6.55, 2.3, 0.3);
flowBox(s, 7.05, 1.25, 2.7, 2.2, "Agent Controller", "agreement check\nreliability check\nsupport threshold 0.60\nminimum contrast 0.286", AGENT, "F1ECF7");
arrow(s, 9.9, 2.3, 0.3);
flowBox(s, 10.4, 1.25, 2.35, 1.0, "Answer", "Normal or Pneumonia", SIGLIP, "EAF2F9");
flowBox(s, 10.4, 2.45, 2.35, 1.0, "Escalate", "human review", HUMAN, "FDF3E7");

txt(s, "How the weights were chosen", { x: 0.55, y: 3.7, w: 6.0, h: 0.28, fontSize: 13, bold: true, color: INK });
tbl(s, [
  hdr(["Parameter", "Value", "How it was set"]),
  ["MedSigLIP weight", "0.4022", "inverse of validation out-of-fold Brier score"],
  ["MedGemma weight", "0.5978", "MedGemma was better calibrated on validation"],
  ["Support threshold", "0.60", "agreement and disagreement both"],
  ["Minimum contrast", "0.2863", "chosen on validation, 80% coverage target"],
  ["Validation coverage", "89.06%", "2 errors among answered validation cases"],
], { x: 0.55, y: 4.05, w: 6.0, colW: [1.8, 1.0, 3.2], rowH: 0.31 });

card(s, 6.85, 3.7, 5.9, 2.6, { fill: PANEL, line: PANEL });
txt(s, "Why MedGemma got the larger weight", { x: 7.1, y: 3.88, w: 5.4, h: 0.3, fontSize: 13, bold: true, color: INK });
txt(s, "Validation out-of-fold Brier score — lower is better:", { x: 7.1, y: 4.22, w: 5.4, h: 0.25, fontSize: 11, color: MUTED });
tbl(s, [
  hdr(["Model", "Brier score", "Weight"]),
  [{ text: "MedSigLIP", options: { color: SIGLIP, bold: true } }, "0.1044", "40.22%"],
  [{ text: "MedGemma", options: { color: GEMMA, bold: true } }, { text: "0.0702", options: { bold: true } }, { text: "59.78%", options: { bold: true } }],
], { x: 7.1, y: 4.55, w: 5.4, colW: [1.8, 1.8, 1.8], rowH: 0.3 });
txt(s, "Selection rule, taken verbatim from the saved policy file: “Minimise error rate among answered validation cases with at least 80% coverage.” All parameters were fitted on validation data only, then frozen before the test set was scored.",
  { x: 7.1, y: 5.5, w: 5.4, h: 0.7, fontSize: 10.5, color: MUTED, italic: true });
src(s, "research/05_hybrid_model/controller_validation_policy.json, controller.py | seed 42");
s.addNotes("Explain the three responsibilities with the colour code: blue MedSigLIP is the primary classifier, green MedGemma is an independent second opinion, purple is the controller that decides what to do with them.\n\nThe weights are not arbitrary. They come from the Brier score on validation - MedGemma was better calibrated, 0.0702 against 0.1044, so it received the larger weight of 59.78%.\n\nThe important methodological point is in the italics at the bottom right: every parameter was fitted on validation and frozen before any test image was scored. That is what makes the next slide's result trustworthy, even though the result is disappointing.");

// =====================================================================
// 20. SIX CONFIGURATIONS
// =====================================================================
s = pres.addSlide({ masterName: "CONTENT", sectionTitle: "Hybrid and agent" });
s.addText("Six configurations on the same 64 images", { placeholder: "title" });
tbl(s, [
  hdr(["#", "Configuration", "Decision rule", "Correct", "Wrong", "Uncertain", "Coverage", "Accuracy among answered"]),
  ["1", { text: "MedSigLIP only", options: { color: SIGLIP, bold: true } }, "highest calibrated MedSigLIP score",
   { text: "56", options: { bold: true, color: SIGLIP } }, "8", "0", "100%", { text: "87.50%", options: { bold: true, color: SIGLIP } }],
  ["2", { text: "MedGemma only", options: { color: GEMMA, bold: true } }, "highest calibrated MedGemma score",
   { text: "49", options: { color: WRONG, bold: true } }, { text: "15", options: { color: WRONG } }, "0", "100%", "76.56%"],
  ["3", "Equal weight", "0.50 / 0.50 average of calibrated scores", { text: "56", options: { bold: true } }, "8", "0", "100%", "87.50%"],
  ["4", "Reliability weighted", "0.4022 / 0.5978 average", "55", "9", "0", "100%", "85.94%"],
  ["5", "Agreement only", "answer only when both models agree", "47", "6", { text: "11", options: { color: HUMAN, bold: true } },
   { text: "82.81%", options: { color: HUMAN } }, "88.68%"],
  ["6", { text: "Full agentic controller", options: { color: AGENT, bold: true } }, "agreement + reliability + support threshold",
   "52", "8", { text: "4", options: { color: HUMAN, bold: true } }, { text: "93.75%", options: { color: HUMAN } }, "86.67%"],
], { x: 0.55, y: 1.2, w: 12.2, colW: [0.4, 2.0, 3.3, 1.0, 0.85, 1.15, 1.2, 2.3], rowH: 0.42 });

card(s, 0.55, 4.25, 6.0, 2.05, { fill: "FBE9E7", line: WRONG, lw: 1.5 });
txt(s, "No hybrid configuration beat MedSigLIP alone", { x: 0.8, y: 4.43, w: 5.5, h: 0.3, fontSize: 13, bold: true, color: WRONG });
txt(s, "The best hybrid matched it (56 correct, equal weight) and the rest did worse. The agentic controller answered 4 fewer images and got 4 fewer right.\n\nWe will not claim the hybrid improved performance. The results do not support it.",
  { x: 0.8, y: 4.78, w: 5.5, h: 1.3, fontSize: 11, color: MUTED });

card(s, 6.85, 4.25, 5.9, 2.05, { fill: PANEL, line: PANEL });
txt(s, "The validation-to-test flip", { x: 7.1, y: 4.43, w: 5.4, h: 0.3, fontSize: 13, bold: true, color: INK });
tbl(s, [
  hdr(["Configuration", "Validation correct", "Test correct"]),
  ["MedSigLIP only", "55", { text: "56", options: { bold: true, color: SIGLIP } }],
  ["MedGemma only", { text: "58", options: { bold: true } }, { text: "49", options: { color: WRONG, bold: true } }],
  ["Reliability weighted", { text: "59", options: { bold: true } }, "55"],
], { x: 7.1, y: 4.78, w: 5.4, colW: [2.2, 1.7, 1.5], rowH: 0.29 });
txt(s, "On validation the hybrid looked better than MedSigLIP. On test it reversed. This is why a held-out test exists.",
  { x: 7.1, y: 6.0, w: 5.4, h: 0.3, fontSize: 10.5, color: MUTED, italic: true });
src(s, "research/05_hybrid_model/results.csv (all 6 configurations × validation and test × Overall/Guangzhou/NIH) | 64 test images");
s.addNotes("Read the table row by row. Configuration one is the baseline: MedSigLIP alone, 56 correct out of 64.\n\nNow the key point: no configuration beats it. Equal weighting matches it at 56. Reliability weighting, which was the better choice on validation, drops to 55. The full agentic controller gets 52 correct and abstains on 4.\n\nThe grey box on the right is worth explaining carefully, because it is a real methodological lesson. On validation, MedGemma scored 58 and the reliability-weighted hybrid 59, both better than MedSigLIP's 55. On test it completely reversed. We selected a policy on validation that did not hold up. That is exactly what a held-out test set is for, and it is why we are not claiming an improvement.");

// =====================================================================
// 21. TRUTH TABLE 64
// =====================================================================
s = pres.addSlide({ masterName: "CONTENT", sectionTitle: "Hybrid and agent" });
s.addText("Model collaboration truth table (64 images)", { placeholder: "title" });
// 2x2 grid
const cellW = 3.1, cellH = 1.5, gx = 2.0, gy = 1.8;
txt(s, "MedGemma correct", { x: gx + cellW * 0.5, y: 1.35, w: cellW, h: 0.3, fontSize: 11, bold: true, color: GEMMA, align: "center" });
txt(s, "MedGemma wrong", { x: gx + cellW * 1.5, y: 1.35, w: cellW, h: 0.3, fontSize: 11, bold: true, color: GEMMA, align: "center" });
txt(s, "MedSigLIP\ncorrect", { x: 0.6, y: gy + 0.45, w: 1.3, h: 0.6, fontSize: 11, bold: true, color: SIGLIP, align: "right" });
txt(s, "MedSigLIP\nwrong", { x: 0.6, y: gy + cellH + 0.45, w: 1.3, h: 0.6, fontSize: 11, bold: true, color: SIGLIP, align: "right" });
const cells = [
  [gx, gy, "47", "Both correct", "EAF7EE", "2C7A4B"],
  [gx + cellW, gy, "9", "Only MedSigLIP correct", "EAF2F9", SIGLIP],
  [gx, gy + cellH, "2", "Only MedGemma correct", "E8F2EB", GEMMA],
  [gx + cellW, gy + cellH, "6", "Both wrong", "FBE9E7", WRONG],
];
cells.forEach((c) => {
  card(s, c[0], c[1], cellW, cellH, { fill: c[4], line: c[5], lw: 1.5 });
  txt(s, c[2], { x: c[0], y: c[1] + 0.25, w: cellW, h: 0.65, fontSize: 38, bold: true, color: c[5], align: "center", fontFace: "Cambria" });
  txt(s, c[3], { x: c[0] + 0.1, y: c[1] + 0.95, w: cellW - 0.2, h: 0.4, fontSize: 11, color: MUTED, align: "center" });
});
card(s, 8.6, 1.8, 4.15, 3.0, { fill: PANEL, line: PANEL });
txt(s, "What the table says", { x: 8.85, y: 1.98, w: 3.65, h: 0.3, fontSize: 13, bold: true, color: INK });
const tt = [
  ["Agreed", "53 of 64 (82.8%)"],
  ["Disagreed", "11 of 64 (17.2%)"],
  ["MedGemma could fix MedSigLIP", "2 images"],
  ["MedGemma could break it", "9 images"],
  ["Net if MedGemma always won", "−7 images"],
];
tt.forEach((t, i) => {
  txt(s, t[0], { x: 8.85, y: 2.38 + i * 0.47, w: 2.4, h: 0.3, fontSize: 10.5, color: MUTED });
  txt(s, t[1], { x: 11.25, y: 2.38 + i * 0.47, w: 1.3, h: 0.3, fontSize: 10.5, bold: true, color: i === 4 ? WRONG : INK, align: "right" });
});
card(s, 0.55, 5.0, 12.2, 1.3, { fill: "FBE9E7", line: WRONG, lw: 1.5 });
txt(s, "Agreement does not guarantee correctness", { x: 0.85, y: 5.15, w: 11.6, h: 0.3, fontSize: 14, bold: true, color: WRONG });
txt(s, "The two models agreed on 53 images — and were both wrong on 6 of them. A second model only helps where it disagrees, and here MedSigLIP was right in 9 of the 11 disagreements against MedGemma's 2. Deferring to MedGemma on disagreement would have lost 7 images.",
  { x: 0.85, y: 5.5, w: 11.6, h: 0.7, fontSize: 11.5, color: MUTED });
src(s, "Computed from research/05_hybrid_model/individual_predictions.csv (test phase, 64 images)");
s.addNotes("The 2x2 grid is the clearest way to see why the hybrid did not help.\n\nTop left: 47 images where both models are right - a second opinion adds nothing. Bottom right: 6 where both are wrong - a second opinion cannot help either. That is 53 of 64 images, 83 percent, where the collaboration is irrelevant.\n\nThe entire opportunity is the other 11 images. And there MedSigLIP is right 9 times to MedGemma's 2. So any rule that lets MedGemma override MedSigLIP loses on balance - the net is minus seven images.\n\nThe red bar at the bottom is the sentence to remember: agreement feels like confirmation but carries little information, because the two models share blind spots.");

// =====================================================================
// 22. ENHANCED AGENTIC WORKFLOW
// =====================================================================
s = pres.addSlide({ masterName: "CONTENT", sectionTitle: "Hybrid and agent" });
s.addText("Enhanced agentic workflow with conditional review", { placeholder: "title" });
flowBox(s, 5.3, 1.15, 2.7, 0.65, "Chest X-ray", "", "7B8794");
s.addShape(pres.ShapeType.downArrow, { x: 6.5, y: 1.85, w: 0.18, h: 0.2, fill: { color: "A8B2BB" }, line: { color: "A8B2BB" } });
flowBox(s, 4.3, 2.1, 2.1, 0.65, "MedSigLIP", "", SIGLIP, "EAF2F9");
flowBox(s, 6.9, 2.1, 2.1, 0.65, "MedGemma", "", GEMMA, "E8F2EB");
s.addShape(pres.ShapeType.downArrow, { x: 6.5, y: 2.8, w: 0.18, h: 0.2, fill: { color: "A8B2BB" }, line: { color: "A8B2BB" } });
flowBox(s, 5.0, 3.05, 3.3, 0.6, "Do they agree?", "", AGENT, "F1ECF7");

// agree branch
card(s, 0.55, 3.95, 5.9, 2.35, { fill: "EAF2F9", line: SIGLIP, lw: 1.5 });
txt(s, "AGREE", { x: 0.8, y: 4.1, w: 5.4, h: 0.3, fontSize: 13, bold: true, color: SIGLIP });
s.addText([
  { text: "Run the existing safety checks", options: { bullet: true, breakLine: true } },
  { text: "Check calibrated reliability and support ≥ 0.60", options: { bullet: true, breakLine: true } },
  { text: "If all pass → accept the shared prediction", options: { bullet: true, breakLine: true } },
  { text: "Otherwise → request human review", options: { bullet: true } },
], { x: 0.8, y: 4.45, w: 5.4, h: 1.7, fontSize: 11, color: MUTED, isTextBox: true, paraSpaceAfter: 6 });

// disagree branch
card(s, 6.85, 3.95, 5.9, 2.35, { fill: "FDF3E7", line: HUMAN, lw: 1.5 });
txt(s, "DISAGREE — three steps", { x: 7.1, y: 4.1, w: 5.4, h: 0.3, fontSize: 13, bold: true, color: HUMAN });
s.addText([
  { text: "1  Reliability check — calibrated scores and class-specific reliability", options: { bullet: false, breakLine: true } },
  { text: "2  Additional analysis — MedGemma's GENERATIVE path writes a description of the image, using the existing prompt", options: { bullet: false, breakLine: true } },
  { text: "3  Human-in-the-loop — show image, both predictions, scores, reliability and the written analysis; reviewer picks Normal, Pneumonia or Uncertain", options: { bullet: false } },
], { x: 7.1, y: 4.45, w: 5.4, h: 1.75, fontSize: 10.5, color: MUTED, isTextBox: true, paraSpaceAfter: 5 });

card(s, 0.55, 1.15, 3.4, 2.6, { fill: PANEL, line: PANEL });
txt(s, "Two different MedGemma paths", { x: 0.75, y: 1.3, w: 3.0, h: 0.3, fontSize: 12, bold: true, color: INK });
txt(s, "Trained linear head\nNumeric only. Gives two class scores. Used for every image.\n\nGenerative analysis\nWrites text about the image. Runs ONLY when the two models disagree.",
  { x: 0.75, y: 1.65, w: 3.0, h: 1.9, fontSize: 10.5, color: MUTED });
card(s, 9.35, 1.15, 3.4, 2.6, { fill: PANEL, line: PANEL });
txt(s, "What the agent does NOT do", { x: 9.55, y: 1.3, w: 3.0, h: 0.3, fontSize: 12, bold: true, color: INK });
txt(s, "It does not automatically resolve a disagreement.\n\nThe human decision is stored separately as unverified feedback — it never retrains a model and never overwrites a label.",
  { x: 9.55, y: 1.65, w: 3.0, h: 1.9, fontSize: 10.5, color: MUTED });
src(s, "Implementation: frontend/agent_review.py, backend/review_storage.py | Note: app_data/conditional_review/ holds no saved run — marked Not verified");
s.addNotes("Follow the diagram top to bottom. One image, two models, then the agreement question splits the path.\n\nOn the left, agreement is not enough on its own - the safety checks and the reliability threshold still have to pass. That is deliberate, because Part 8 showed the models agreed and were both wrong on six images.\n\nOn the right, the three steps. Step two is worth emphasising because it uses a capability we have not used elsewhere: MedGemma's generative side, which writes a description of the X-ray. That is a different code path from its trained classifier head, and it runs only on disagreements, because it is slow.\n\nThe box on the far right is an important design principle. The agent does not resolve disagreements by itself, and the human's answer is stored as unverified feedback - it never feeds back into training.\n\nBe honest that the conditional_review results folder is empty: this workflow is implemented but has no saved experimental run of its own.");

// =====================================================================
// 23. STREAMLIT
// =====================================================================
s = pres.addSlide({ masterName: "CONTENT", sectionTitle: "Hybrid and agent" });
s.addText("Streamlit implementation", { placeholder: "title" });
flowBox(s, 0.55, 1.25, 3.3, 1.2, "Frontend (Streamlit)", "frontend/app.py\nfrontend/agent_review.py\nupload · tabs · review form", AGENT, "F1ECF7");
arrow(s, 4.0, 1.78, 0.3);
flowBox(s, 4.5, 1.25, 3.3, 1.2, "Backend", "backend/predict.py\nbackend/medsiglip.py\nbackend/xray_check.py", SIGLIP, "EAF2F9");
arrow(s, 7.95, 1.78, 0.3);
flowBox(s, 8.45, 1.25, 4.3, 1.2, "SQLite store", "backend/review_storage.py\ntables: ai_runs, human_reviews", HUMAN, "FDF3E7");

txt(s, "Verified in code", { x: 0.55, y: 2.7, w: 6.0, h: 0.28, fontSize: 13, bold: true, color: INK });
s.addText([
  { text: "sqlite3.connect() at backend/review_storage.py:13", options: { bullet: true, breakLine: true } },
  { text: "CREATE TABLE ai_runs — the model run for each image", options: { bullet: true, breakLine: true } },
  { text: "CREATE TABLE human_reviews — reviewer decisions, stored separately", options: { bullet: true, breakLine: true } },
  { text: "Models load once and stay cached between uploads", options: { bullet: true, breakLine: true } },
  { text: "Scope failures stop the run; disagreement returns “Needs review”", options: { bullet: true } },
], { x: 0.55, y: 3.05, w: 6.0, h: 2.0, fontSize: 11, color: MUTED, isTextBox: true, paraSpaceAfter: 6 });

txt(s, "Four prediction combinations the interface must handle", { x: 6.85, y: 2.7, w: 5.9, h: 0.28, fontSize: 13, bold: true, color: INK });
tbl(s, [
  hdr(["MedSigLIP", "MedGemma", "Interface behaviour"]),
  ["Normal", "Normal", "agree → safety + reliability checks"],
  ["Pneumonia", "Pneumonia", "agree → safety + reliability checks"],
  ["Normal", "Pneumonia", "disagree → generative analysis + human review"],
  ["Pneumonia", "Normal", "disagree → generative analysis + human review"],
], { x: 6.85, y: 3.05, w: 5.9, colW: [1.5, 1.5, 2.9], rowH: 0.33 });

card(s, 0.55, 5.3, 12.2, 1.0, { fill: "FBE9E7", line: WRONG, lw: 1.5 });
txt(s, "Not verified: no interface screenshots exist in the project", { x: 0.85, y: 5.45, w: 11.6, h: 0.3, fontSize: 13, bold: true, color: WRONG });
txt(s, "A search of the whole project found no saved screenshots of the upload screen, prediction panels, agent review tab or human review form. The architecture above is read from the source code. Screenshots would need the app to be run and captured — they are not fabricated here.",
  { x: 0.85, y: 5.75, w: 11.6, h: 0.5, fontSize: 11, color: MUTED });
src(s, "Code read: frontend/app.py, frontend/agent_review.py, frontend/prompt_classifiers.py, backend/review_storage.py");
s.addNotes("This slide describes the implementation from the source code, because that is what can be verified.\n\nBe straightforward about the red box. The brief asked for screenshots of eight interface states. There are no saved screenshots anywhere in the project, and inventing them would be fabrication. If you want them in the deck, we run the Streamlit app, upload a few test X-rays, capture the four prediction combinations, and add them - that is maybe twenty minutes of work.\n\nThe SQLite detail is worth stating: human decisions go into their own table, separate from the AI runs, and are never used to retrain anything.");

// =====================================================================
// 24. BANGLADESH
// =====================================================================
pres.addSection({ title: "Bangladesh evaluation" });
s = pres.addSlide({ masterName: "CONTENT", sectionTitle: "Bangladesh evaluation" });
s.addText("Part 11 — Bangladesh external evaluation", { placeholder: "title" });
txt(s, "200 images · 100 Normal, 100 Pneumonia · seed 42 · Dhaka Medical College Hospital · no retraining, no threshold change",
  { x: 0.55, y: 1.18, w: 12.2, h: 0.28, fontSize: 11.5, color: MUTED });

txt(s, "Overall truth table", { x: 0.55, y: 1.58, w: 6.0, h: 0.28, fontSize: 13, bold: true, color: INK });
tbl(s, [
  hdr(["Outcome", "Images", "Share"]),
  [{ text: "Both correct and agree", options: { color: SIGLIP } }, { text: "106", options: { bold: true } }, "53.0%"],
  [{ text: "Both wrong and agree", options: { color: WRONG, bold: true } }, { text: "65", options: { bold: true, color: WRONG } }, { text: "32.5%", options: { color: WRONG } }],
  ["Only MedSigLIP correct", "10", "5.0%"],
  ["Only MedGemma correct", "19", "9.5%"],
], { x: 0.55, y: 1.93, w: 6.0, colW: [3.2, 1.4, 1.4], rowH: 0.32 });
txt(s, "Agreed on 171 (85.5%) · Disagreed on 29 (14.5%) · When they agreed they were right only 61.99% of the time",
  { x: 0.55, y: 3.6, w: 6.0, h: 0.5, fontSize: 10.5, color: WRONG, bold: true });

txt(s, "Split by true class — this is where it goes wrong", { x: 6.85, y: 1.58, w: 5.9, h: 0.28, fontSize: 13, bold: true, color: INK });
tbl(s, [
  hdr(["True label", "Outcome", "Images", "Share"]),
  [{ text: "Normal", options: { bold: true } }, "Both correct", "16", "16%"],
  ["Normal", { text: "Both wrong", options: { color: WRONG, bold: true } }, { text: "64", options: { bold: true, color: WRONG } }, { text: "64%", options: { color: WRONG, bold: true } }],
  ["Normal", "Only MedSigLIP correct", "7", "7%"],
  ["Normal", "Only MedGemma correct", "13", "13%"],
  [{ text: "Pneumonia", options: { bold: true } }, { text: "Both correct", options: { color: SIGLIP, bold: true } }, { text: "90", options: { bold: true, color: SIGLIP } }, { text: "90%", options: { color: SIGLIP, bold: true } }],
  ["Pneumonia", "Both wrong", "1", "1%"],
  ["Pneumonia", "Only MedSigLIP correct", "3", "3%"],
  ["Pneumonia", "Only MedGemma correct", "6", "6%"],
], { x: 6.85, y: 1.93, w: 5.9, colW: [1.5, 2.3, 1.0, 1.1], rowH: 0.28 });

card(s, 0.55, 4.6, 6.0, 1.7, { fill: "FBE9E7", line: WRONG, lw: 1.5 });
txt(s, "The same failure as CheXpert, much worse", { x: 0.8, y: 4.73, w: 5.5, h: 0.3, fontSize: 13, bold: true, color: WRONG });
tbl(s, [
  hdr(["Model", "Sensitivity", "Specificity"]),
  [{ text: "MedSigLIP", options: { color: SIGLIP, bold: true } }, "93%", { text: "23%", options: { bold: true, color: WRONG } }],
  [{ text: "MedGemma", options: { color: GEMMA, bold: true } }, "96%", { text: "29%", options: { bold: true, color: WRONG } }],
], { x: 0.8, y: 5.06, w: 5.5, colW: [2.1, 1.7, 1.7], rowH: 0.28 });
txt(s, "64 of the 65 “both wrong” images are healthy chests called pneumonia — both models fail the same way, on the same class.",
  { x: 0.8, y: 5.92, w: 5.5, h: 0.34, fontSize: 10, color: MUTED });

card(s, 6.85, 4.6, 5.9, 1.7, { fill: PANEL, line: PANEL });
txt(s, "Dataset integrity checks", { x: 7.1, y: 4.73, w: 5.4, h: 0.3, fontSize: 13, bold: true, color: INK });
s.addText([
  { text: "200 distinct publisher groups, byte hashes and pixel hashes", options: { bullet: true, breakLine: true } },
  { text: "35 publisher-marked duplicate copies excluded", options: { bullet: true, breakLine: true } },
  { text: "Compared against 19,996 prior image hashes: 0 exact matches", options: { bullet: true, breakLine: true } },
  { text: "1 possible near match found and excluded", options: { bullet: true, breakLine: true } },
  { text: "All 300 publisher Test checksums verified", options: { bullet: true } },
], { x: 7.1, y: 5.06, w: 5.4, h: 1.2, fontSize: 9.5, color: MUTED, isTextBox: true, paraSpaceAfter: 2 });
src(s, "research/08_final_test_bangladesh/first_run/ — bangladesh_summary.json, bangladesh_truth_table.csv, bangladesh_dataset_audit.json | data.mendeley.com/datasets/9mkbjw63rs/1");
s.addNotes("Start with the overall table on the left, then move straight to the class split on the right, because the overall table hides the real story.\n\nLook at the Normal rows: only 16 of 100 healthy images were correctly identified by both models, and 64 of 100 were wrong for both. Now the Pneumonia rows: 90 of 100 correct for both. The models are excellent at pneumonia and close to useless at normal.\n\nThat gives MedSigLIP 93% sensitivity and 23% specificity, MedGemma 96% and 29%. This is the same failure direction we measured on CheXpert, where specificity was 60% - here it is far worse.\n\nSo the Normal recognition problem from Part 4 is not a CheXpert quirk. It is the consistent failure of this system across two independent hospitals.");

// =====================================================================
// 25. ADDITIONAL ANALYSIS
// =====================================================================
s = pres.addSlide({ masterName: "CONTENT", sectionTitle: "Bangladesh evaluation" });
s.addText("Part 12 — What the generative analysis added", { placeholder: "title" });
txt(s, "Additional MedGemma analysis ran on the 29 disagreements only. It writes a description of the X-ray using the existing prompt.",
  { x: 0.55, y: 1.18, w: 12.2, h: 0.28, fontSize: 12, color: MUTED });
statCard(s, 0.55, 1.6, 2.9, "SUPPORTS CORRECT", "8", "27.6% of the 29", SIGLIP);
statCard(s, 3.65, 1.6, 2.9, "SUPPORTS WRONG", "3", "10.3% of the 29", WRONG);
statCard(s, 6.75, 1.6, 2.9, "INCONCLUSIVE", "18", "62.1% of the 29", HUMAN);
statCard(s, 9.85, 1.6, 2.9, "EXECUTION FAILURES", "0", "all 29 completed", MUTED);

card(s, 0.55, 3.35, 6.0, 1.5, { fill: "FBE9E7", line: WRONG, lw: 1.5 });
txt(s, "It never once leaned towards Pneumonia", { x: 0.8, y: 3.5, w: 5.5, h: 0.3, fontSize: 13, bold: true, color: WRONG });
txt(s, "Across all 29 analyses the direction was Normal 11 times and Inconclusive 18 times. Not one analysis supported a Pneumonia reading — so on this dataset the generative path could only ever push towards Normal.",
  { x: 0.8, y: 3.85, w: 5.5, h: 0.85, fontSize: 11, color: MUTED });

card(s, 6.85, 3.35, 5.9, 1.5, { fill: PANEL, line: PANEL });
txt(s, "Writing an explanation is not making a diagnosis", { x: 7.1, y: 3.5, w: 5.4, h: 0.3, fontSize: 13, bold: true, color: INK });
txt(s, "Fluent, well-structured medical prose was produced for every image. Only 8 of 29 pointed at the right answer. The quality of the writing says nothing about the correctness of the conclusion.",
  { x: 7.1, y: 3.85, w: 5.4, h: 0.85, fontSize: 11, color: MUTED });

txt(s, "Actual example from the saved results — a case where the text was judged inconclusive", { x: 0.55, y: 5.0, w: 12.2, h: 0.28, fontSize: 12, bold: true, color: INK });
card(s, 0.55, 5.33, 12.2, 1.0, { fill: PANEL, line: LINE });
txt(s, "True label: Normal  ·  MedSigLIP said Pneumonia  ·  MedGemma said Normal  ·  Analysis verdict: Inconclusive",
  { x: 0.8, y: 5.45, w: 11.6, h: 0.25, fontSize: 10, bold: true, color: MUTED });
txt(s, "“Based on the provided chest X-ray, here's a description of the visible lung abnormalities… Left Lower Lobe Opacity: There is a noticeable opacity (whiteness) in the left lower lobe of the lung. This could rep…”",
  { x: 0.8, y: 5.72, w: 11.6, h: 0.5, fontSize: 10.5, color: INK, italic: true });
src(s, "research/08_final_test_bangladesh/first_run/bangladesh_truth_table.csv (29 rows with additional_analysis_status = finished) | Generated findings are NOT clinically verified");
s.addNotes("The four cards give the outcome: 8 helpful, 3 harmful, 18 no use, 0 failures. So on a 29-image sample the generative analysis was useful about a quarter of the time.\n\nThe red box on the left is a finding I did not expect and it is worth stating. Across all 29 analyses, the written text leaned Normal 11 times and was inconclusive 18 times. It never once leaned Pneumonia. On a dataset where the models' main failure is calling healthy people sick, that bias happens to point in the helpful direction - but it is a bias, not reasoning.\n\nRead the example at the bottom aloud. It is fluent, specific, clinically-worded prose describing an opacity - on an image whose reference label is Normal. That is the point: the quality of the writing tells you nothing about the correctness of the conclusion. These generated findings are not clinically verified and must never be presented as if they were.");

// =====================================================================
// 26. COMPLETE PIPELINE WORKFLOW
// =====================================================================
s = pres.addSlide({ masterName: "CONTENT", sectionTitle: "Bangladesh evaluation" });
s.addText("Part 13 — Every one of the 200 images accounted for", { placeholder: "title" });
flowBox(s, 5.5, 1.1, 2.3, 0.55, "200 chest X-rays", "", INK);
// two branches
s.addShape(pres.ShapeType.line, { x: 3.4, y: 1.8, w: 6.5, h: 0, line: { color: "A8B2BB", width: 1.5 } });
s.addShape(pres.ShapeType.line, { x: 6.65, y: 1.65, w: 0, h: 0.15, line: { color: "A8B2BB", width: 1.5 } });
s.addShape(pres.ShapeType.downArrow, { x: 3.32, y: 1.8, w: 0.16, h: 0.18, fill: { color: "A8B2BB" }, line: { color: "A8B2BB" } });
s.addShape(pres.ShapeType.downArrow, { x: 9.82, y: 1.8, w: 0.16, h: 0.18, fill: { color: "A8B2BB" }, line: { color: "A8B2BB" } });

// agreement branch
card(s, 0.55, 2.05, 5.9, 2.5, { fill: "EAF2F9", line: SIGLIP, lw: 1.5 });
txt(s, "AGREEMENT  —  171 images (85.5%)", { x: 0.8, y: 2.2, w: 5.4, h: 0.3, fontSize: 13, bold: true, color: SIGLIP });
txt(s, "106  both correct", { x: 0.9, y: 2.58, w: 2.5, h: 0.28, fontSize: 11.5, color: INK });
txt(s, "65  both wrong", { x: 3.5, y: 2.58, w: 2.6, h: 0.28, fontSize: 11.5, color: WRONG, bold: true });
s.addShape(pres.ShapeType.downArrow, { x: 3.4, y: 2.93, w: 0.16, h: 0.2, fill: { color: "A8B2BB" }, line: { color: "A8B2BB" } });
card(s, 0.9, 3.2, 5.2, 1.2, { fill: "FBE9E7", line: WRONG, lw: 1.5 });
txt(s, "ALL 171 rejected by the class-scope checker", { x: 1.1, y: 3.33, w: 4.8, h: 0.3, fontSize: 12, bold: true, color: WRONG });
txt(s, "No agreement ever reached the reliability stage. The gate fired first, on every single one.",
  { x: 1.1, y: 3.66, w: 4.8, h: 0.6, fontSize: 10.5, color: MUTED });

// disagreement branch
card(s, 6.85, 2.05, 5.9, 2.5, { fill: "FDF3E7", line: HUMAN, lw: 1.5 });
txt(s, "DISAGREEMENT  —  29 images (14.5%)", { x: 7.1, y: 2.2, w: 5.4, h: 0.3, fontSize: 13, bold: true, color: HUMAN });
txt(s, "10  only MedSigLIP correct", { x: 7.2, y: 2.58, w: 2.7, h: 0.28, fontSize: 11.5, color: SIGLIP });
txt(s, "19  only MedGemma correct", { x: 9.9, y: 2.58, w: 2.7, h: 0.28, fontSize: 11.5, color: GEMMA });
s.addShape(pres.ShapeType.downArrow, { x: 9.7, y: 2.93, w: 0.16, h: 0.2, fill: { color: "A8B2BB" }, line: { color: "A8B2BB" } });
card(s, 7.2, 3.2, 5.2, 1.2, { fill: "FFFFFF", line: GEMMA, lw: 1.5 });
txt(s, "29 additional generative analyses", { x: 7.4, y: 3.33, w: 4.8, h: 0.3, fontSize: 12, bold: true, color: GEMMA });
txt(s, "8 supported the correct answer  ·  3 supported the wrong one  ·  18 inconclusive  ·  0 failures",
  { x: 7.4, y: 3.66, w: 4.8, h: 0.6, fontSize: 10.5, color: MUTED });

// final outcome
card(s, 0.55, 4.75, 12.2, 1.55, { fill: "1F2933", line: "1F2933" });
txt(s, "FINAL OUTCOME", { x: 0.85, y: 4.88, w: 3.0, h: 0.3, fontSize: 12, bold: true, color: "7FB3DC", charSpacing: 2 });
const fin = [
  ["Direct answers", "0", WRONG],
  ["Human review requests", "200", HUMAN],
  ["Autonomous coverage", "0%", WRONG],
  ["Review request rate", "100%", HUMAN],
  ["Completed human reviews", "0", "9AA5AF"],
  ["Direct-answer accuracy", "undefined", "9AA5AF"],
];
fin.forEach((f, i) => {
  const x = 0.85 + i * 2.03;
  txt(s, f[1], { x, y: 5.25, w: 1.9, h: 0.45, fontSize: 24, bold: true, color: f[2], fontFace: "Cambria" });
  txt(s, f[0], { x, y: 5.75, w: 1.9, h: 0.45, fontSize: 10, color: "B7C3CC" });
});
src(s, "research/08_final_test_bangladesh/first_run/bangladesh_summary.json, bangladesh_findings.md, bangladesh_truth_table.csv — all 200 rows reconciled");
s.addNotes("This is the most important slide in the deck. Take your time on it.\n\nStart at the top: 200 images in. The pipeline splits them into 171 agreements and 29 disagreements. On the left, of the 171 agreements, 106 were both correct and 65 both wrong - but look at the red box: all 171 were rejected by the class-scope checker before reliability was ever considered.\n\nOn the right, the 29 disagreements each triggered a generative analysis. 8 pointed the right way, 3 the wrong way, 18 said nothing useful.\n\nNow the black bar. Zero direct answers. Two hundred human review requests. Zero percent autonomous coverage. Direct-answer accuracy is undefined because there were no direct answers to score.\n\nThe honest framing: the agent did not make a wrong diagnosis on any image, because it did not make a diagnosis on any image. That is safe, and it is also unusable. Part 14 explains why.");

// =====================================================================
// 27. SAFETY CHECKER INVESTIGATION
// =====================================================================
s = pres.addSlide({ masterName: "CONTENT", sectionTitle: "Bangladesh evaluation" });
s.addText("Part 14 — Why no answers: the scope checker", { placeholder: "title" });
txt(s, "The safety architecture runs three gates in order. The second one is driven by the OLD four-class checkpoint — the component we have the most evidence against.",
  { x: 0.55, y: 1.18, w: 12.2, h: 0.28, fontSize: 12, color: MUTED });
tbl(s, [
  hdr(["Gate", "Driven by", "Rule", "Bangladesh result"]),
  ["1  Chest X-ray similarity", "MedSigLIP averages", "≥ 0.43", { text: "passed, all 200", options: { color: SIGLIP } }],
  [{ text: "2  Class scope", options: { bold: true, color: WRONG } }, { text: "OLD four-class probe", options: { bold: true, color: WRONG } },
   { text: "out-of-scope score < 0.20", options: { bold: true } }, { text: "FAILED — minimum seen 0.35", options: { bold: true, color: WRONG } }],
  ["3  Two-class confidence", "old binary probe", "≥ 0.80", "never reached"],
], { x: 0.55, y: 1.55, w: 6.2, colW: [1.9, 1.6, 1.6, 1.8], rowH: 0.42 });

txt(s, "Scope rejection rate by dataset", { x: 0.55, y: 3.25, w: 6.2, h: 0.28, fontSize: 13, bold: true, color: INK });
tbl(s, [
  hdr(["Cohort", "Scope stopped", "Rate"]),
  ["Original regression sample", "3 / 20", { text: "15.0%", options: { color: SIGLIP } }],
  ["Corrected Guangzhou test", "8 / 24", { text: "33.3%", options: { color: SIGLIP } }],
  ["Corrected NIH test", "40 / 40", { text: "100%", options: { color: WRONG, bold: true } }],
  ["Earlier IU Indiana test", "37 / 40", { text: "92.5%", options: { color: WRONG, bold: true } }],
  ["Earlier external NIH test", "197 / 200", { text: "98.5%", options: { color: WRONG, bold: true } }],
  ["Earlier CheXpert test", "100 / 100", { text: "100%", options: { color: WRONG, bold: true } }],
  [{ text: "Bangladesh agreements", options: { bold: true } }, { text: "171 / 171", options: { bold: true } }, { text: "100%", options: { color: WRONG, bold: true } }],
], { x: 0.55, y: 3.6, w: 6.2, colW: [3.0, 1.7, 1.5], rowH: 0.3 });

card(s, 7.05, 1.55, 5.7, 1.55, { fill: PANEL, line: PANEL });
txt(s, "Preprocessing was not the cause", { x: 7.3, y: 1.7, w: 5.2, h: 0.3, fontSize: 12.5, bold: true, color: INK });
txt(s, "Five different input preparations were tried offline. Every one still flagged 171 of 171: the existing two cleaning passes, one pass, grayscale only, removing only the publisher's black margins, and the new binary model's square preparation.",
  { x: 7.3, y: 2.03, w: 5.2, h: 0.95, fontSize: 10.5, color: MUTED });

card(s, 7.05, 3.25, 5.7, 2.2, { fill: "FDF3E7", line: HUMAN, lw: 1.5 });
txt(s, "Offline diagnostic replay — NOT the deployed pipeline", { x: 7.3, y: 3.4, w: 5.2, h: 0.3, fontSize: 12, bold: true, color: HUMAN });
txt(s, "Re-running the 200 images with the scope rule removed, keeping every other check:", { x: 7.3, y: 3.72, w: 5.2, h: 0.28, fontSize: 10.5, color: MUTED });
tbl(s, [
  hdr(["Outcome", "Count"]),
  ["Correct automatic answers", "66"],
  ["Incorrect automatic answers", { text: "28", options: { color: WRONG } }],
  ["Human review requests", "106"],
  [{ text: "Coverage / accuracy answered", options: { bold: true } }, { text: "47% / 70.21%", options: { bold: true } }],
], { x: 7.3, y: 4.05, w: 5.2, colW: [3.5, 1.7], rowH: 0.26 });

card(s, 0.55, 5.7, 12.2, 0.6, { fill: "FBE9E7", line: WRONG, lw: 1.5 });
txt(s, "Removing the safety checker would NOT solve the problem: even with the gate off, accuracy among answered cases is only 70.21% — and 28 images would receive a confident wrong diagnosis.",
  { x: 0.85, y: 5.85, w: 11.6, h: 0.35, fontSize: 11.5, bold: true, color: WRONG });
src(s, "research/08_final_test_bangladesh/first_run/scope_investigation/ — findings.md, scope_summary.json, downstream_checks.csv | config: backend/config.py OUT_OF_SCOPE_LIMIT = 0.20");
s.addNotes("The table at the top left shows the three gates. Gate two is the problem, and the detail that matters is in the second column: it is driven by the old four-class probe, not by our corrected binary model.\n\nThe rejection-rate table underneath is the evidence that this is systematic, not a Bangladesh quirk. On the original data the gate stops 15 percent. On every external dataset we have tried it stops between 92 and 100 percent. The gate was tuned on one distribution and does not transfer.\n\nThe grey box rules out the easy explanation: five different preprocessing variants all produced 171 of 171 flagged.\n\nThe orange box is a diagnostic, and you must label it as such every time you mention it. With the scope rule switched off, the agent would have answered 94 images - 66 right, 28 wrong - for 47 percent coverage at 70 percent accuracy.\n\nFinish on the red bar. Switching the gate off is not a fix. It would convert silence into 28 confident wrong diagnoses. The real work is making the gate run on the corrected binary model instead of the old four-class one.");

// =====================================================================
// 28. CONCLUSIONS
// =====================================================================
pres.addSection({ title: "Conclusions" });
s = pres.addSlide({ masterName: "CONTENT", sectionTitle: "Conclusions" });
s.addText("Part 15 — What we learned", { placeholder: "title" });
const concl = [
  ["High internal accuracy does not guarantee external generalisation", "95.63% internally, 6.50% on NIH with the same weights", SIGLIP],
  ["How a dataset is built decides what the model learns", "A no-pixel classifier reached 98.00%; fixing the construction took Indiana from 12/40 to 33/40", SIGLIP],
  ["Model agreement does not guarantee correctness", "Bangladesh: both models agreed on 171 images and were both wrong on 65", AGENT],
  ["Combining models did not improve accuracy", "No hybrid configuration beat MedSigLIP alone on the 64-image test", AGENT],
  ["Generative analysis has real limits", "8 of 29 helpful, 3 harmful, 18 inconclusive; it never once leaned Pneumonia", GEMMA],
  ["Human-in-the-loop lets uncertainty escalate safely", "The agent made zero wrong diagnoses on Bangladesh — because it made none at all", HUMAN],
  ["The safety checker needs to move to the corrected model", "It rejects 92–100% of every external cohort; removing it would create 28 wrong answers", WRONG],
];
concl.forEach((c, i) => {
  const y = 1.2 + i * 0.73;
  s.addShape(pres.ShapeType.ellipse, { x: 0.6, y: y + 0.08, w: 0.26, h: 0.26, fill: { color: c[2] }, line: { color: c[2] } });
  txt(s, c[0], { x: 1.05, y, w: 5.6, h: 0.38, fontSize: 12.5, bold: true, color: INK });
  txt(s, c[1], { x: 6.8, y: y + 0.02, w: 5.95, h: 0.6, fontSize: 11, color: MUTED });
});
card(s, 0.55, 6.35, 12.2, 0.0, { fill: "FFFFFF", line: "FFFFFF" });
src(s, "This system is a research prototype. It is NOT a clinically validated diagnostic system and must not be used for patient care.");
s.addNotes("Read the seven lines. Do not soften the fourth or the seventh.\n\nThe fourth is the one a professor is most likely to probe: we set out to show that two models collaborating beat one, and the data does not support that. Saying so clearly is better science than finding a framing that makes it look positive.\n\nThe sixth line needs care. Zero wrong diagnoses sounds like a success, and it is a safety success - but only because the system refused to answer anything. Both halves of that sentence belong together.\n\nClose on the footer: this is a research prototype, not a clinically validated system.");

// =====================================================================
// 29. FUTURE WORK
// =====================================================================
s = pres.addSlide({ masterName: "CONTENT", sectionTitle: "Conclusions" });
s.addText("Future work, in priority order", { placeholder: "title" });
const future = [
  ["1", "Move the scope gate onto the corrected binary model", "Everything in the agent line of work is blocked behind a gate driven by the four-class probe we distrust. Until this changes the hybrid cannot be measured at all.", WRONG, "highest"],
  ["2", "Fix Normal recognition, not pneumonia detection", "Specificity is 60% on CheXpert and 23–29% on Bangladesh. Sensitivity is already 90–96%. All of the remaining error is in one class.", SIGLIP, "high"],
  ["3", "Choose the decision threshold on a validation hospital", "AUC 0.876 against accuracy 0.750 says the ranking is good and the 0.5 line is misplaced. Never pick it on the test set.", HUMAN, "high"],
  ["4", "Add a third answer: “not sure”, driven by distance from training data", "Distance from the training normals already predicts the errors (p = 0.005). It is a usable uncertainty signal.", AGENT, "medium"],
  ["5", "Capture the Streamlit interface and run the conditional-review workflow", "Implemented but with no saved experimental run and no screenshots.", GEMMA, "medium"],
];
future.forEach((f, i) => {
  const y = 1.2 + i * 1.08;
  card(s, 0.55, y, 12.2, 0.95, { fill: i === 0 ? "FBE9E7" : "FFFFFF", line: f[3], lw: i === 0 ? 1.5 : 1 });
  s.addShape(pres.ShapeType.ellipse, { x: 0.78, y: y + 0.24, w: 0.46, h: 0.46, fill: { color: f[3] }, line: { color: f[3] } });
  txt(s, f[0], { x: 0.78, y: y + 0.31, w: 0.46, h: 0.32, fontSize: 14, bold: true, color: "FFFFFF", align: "center" });
  txt(s, f[1], { x: 1.45, y: y + 0.13, w: 7.6, h: 0.33, fontSize: 13, bold: true, color: INK });
  txt(s, f[2], { x: 1.45, y: y + 0.47, w: 9.6, h: 0.42, fontSize: 10.5, color: MUTED });
  txt(s, f[4], { x: 11.2, y: y + 0.18, w: 1.3, h: 0.3, fontSize: 10, bold: true, color: f[3], align: "right" });
});
txt(s, "Thank you — questions welcome", { x: 0.55, y: 6.65, w: 6.0, h: 0.3, fontSize: 13, bold: true, color: INK });
s.addNotes("Present these as a ranked list, not a wish list.\n\nItem one is the bottleneck and should be done first. It is also the cheapest: the corrected binary probe already exists and is already trained. The work is rewiring which checkpoint drives the gate, then re-running the Bangladesh 200 to see what coverage we actually get.\n\nItem two is the research question that matters. Every remaining error is in the Normal class on external data. Sensitivity is already 90 to 96 percent. Adding more pneumonia data would help nothing.\n\nItem five is honest housekeeping - the conditional review workflow is written but has no saved run, and there are no interface screenshots.\n\nThen stop and take questions.");

// =====================================================================
(async () => {
  await pres.writeFile({ fileName: "Agentic_AI_Complete_Research_Workflow.pptx" });
  await applyTheme("Agentic_AI_Complete_Research_Workflow.pptx", THEME);
  console.log("Deck written and theme applied.");
})();
