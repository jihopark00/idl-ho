// Builds the 5-minute project video deck: ../vae_done_right_talk.pptx
//
//   cd presentation && npm install pptxgenjs@3.12.0     (once)
//   node src/build_deck.js
//
// Figures come from src/make_figs.py and src/make_anim.py (../figs). Speaker notes hold the
// narration with timings (target <= 4:50; hard limit 5:00).
const fs = require("fs");
const path = require("path");
const pptxgen = require("pptxgenjs");

const ROOT = path.resolve(__dirname, "..");
const FIGS = path.join(ROOT, "figs");
const OUT = path.join(ROOT, "vae_done_right_talk.pptx");

const THEME = {
  name: "VAE Done Right",
  headFontFace: "Cambria",
  bodyFontFace: "Calibri",
  colors: {
    dk1: "16213E", lt1: "FFFFFF", dk2: "243B6B", lt2: "F3F4F6",
    accent1: "2563EB", // sketched VISReg (ours)
    accent2: "0F9488", // sketched SIGReg (ours)
    accent3: "7C3AED", // InfoVAE / MMD
    accent4: "C2410C", // VAE (KL)
    accent5: "6B7280", // gray
    accent6: "CADCFC", // ice blue (dark slides)
    hlink: "2563EB", folHlink: "7C3AED",
  },
};
const HEX = THEME.colors;
const TEAM = "Team [TEAM NAME]"; // TODO: fill in the team name
const MEMBERS = "Jiho Park  ·  Sangwon Bae  ·  Taehyeon An  ·  Sanghyun Ahn";

const pres = new pptxgen();
pres.layout = "LAYOUT_WIDE"; // 13.333 x 7.5 in
pres.theme = { headFontFace: THEME.headFontFace, bodyFontFace: THEME.bodyFontFace };
pres.title = "Variational Autoencoder Done Right?";
pres.author = "Jiho Park, Sangwon Bae, Taehyeon An, Sanghyun Ahn";
pres.company = "Carnegie Mellon University";
const C = pres.SchemeColor;
const S = pres.shapes;
const W = 13.333;
const L = 0.6; // left margin
const R = W - 0.6; // right edge

// ---------------------------------------------------------------- layouts
pres.defineSlideMaster({
  title: "TITLE_DARK",
  background: { color: C.text1 },
  objects: [
    { placeholder: { options: { name: "title", type: "title", x: 0.7, y: 1.45, w: 8.0, h: 1.65, fontSize: 44, bold: true,
      color: C.background1, valign: "bottom", align: "left", margin: 0 }, text: "" } },
    { placeholder: { options: { name: "body", type: "body", x: 0.7, y: 3.2, w: 8.0, h: 0.8, fontSize: 22,
      color: C.accent6, valign: "top", align: "left", margin: 0 }, text: "" } },
  ],
});
pres.defineSlideMaster({
  title: "CONTENT",
  background: { color: C.background1 },
  objects: [
    { placeholder: { options: { name: "title", type: "title", x: L, y: 0.68, w: R - L, h: 0.78, fontSize: 30, bold: true,
      color: C.text1, valign: "middle", align: "left", margin: 0 }, text: "" } },
    { text: { text: "Variational Autoencoder Done Right?  ·  CMU 11-785", options: { x: L, y: 7.05, w: 7, h: 0.28,
      fontSize: 10, color: C.accent5, margin: 0 } } },
  ],
  slideNumber: { x: R - 0.6, y: 7.05, w: 0.6, h: 0.28, fontSize: 10, color: C.accent5, align: "right" },
});
pres.defineSlideMaster({
  title: "CLOSING_DARK",
  background: { color: C.text1 },
  objects: [
    { placeholder: { options: { name: "title", type: "title", x: L, y: 0.6, w: R - L, h: 0.9, fontSize: 34, bold: true,
      color: C.background1, valign: "middle", align: "left", margin: 0 }, text: "" } },
  ],
  slideNumber: { x: R - 0.6, y: 7.05, w: 0.6, h: 0.28, fontSize: 10, color: C.accent6, align: "right" },
});

// ---------------------------------------------------------------- helpers
function imgSize(file) {
  const b = fs.readFileSync(file);
  if (b.toString("ascii", 1, 4) === "PNG") return { w: b.readUInt32BE(16), h: b.readUInt32BE(20) };
  if (b.toString("ascii", 0, 3) === "GIF") return { w: b.readUInt16LE(6), h: b.readUInt16LE(8) };
  throw new Error("unknown image type " + file);
}

// Fit an image inside a box, keep its aspect ratio; align: "center" | "left" | "top".
function img(slide, name, box, alt, align = "center") {
  const file = path.join(FIGS, name);
  const s = imgSize(file);
  const r = s.w / s.h;
  let w = box.w, h = box.w / r;
  if (h > box.h) { h = box.h; w = box.h * r; }
  const x = align === "left" ? box.x : box.x + (box.w - w) / 2;
  const y = align === "top" ? box.y : box.y + (box.h - h) / 2;
  slide.addImage({ path: file, x, y, w, h, altText: alt, objectName: alt.slice(0, 48) });
  return { x, y, w, h };
}

function text(slide, t, o) {
  slide.addText(t, Object.assign({ isTextBox: true, margin: 0, valign: "top", fontSize: 18, color: C.text1 }, o));
}

function chip(slide, label) {
  const w = 0.42 + label.length * 0.098;
  slide.addText(label.toUpperCase(), { shape: S.ROUNDED_RECTANGLE, rectRadius: 0.15, x: L, y: 0.3, w, h: 0.3,
    fill: { color: C.text1 }, line: { color: C.text1 }, color: C.background1, fontSize: 10.5, bold: true,
    charSpacing: 1.5, align: "center", valign: "middle", margin: 0, isTextBox: true, objectName: "Section chip" });
}

function box(slide, t, o) { // text in a rounded, filled box
  slide.addText(t, Object.assign({ shape: S.ROUNDED_RECTANGLE, rectRadius: 0.08, fill: { color: C.background2 },
    line: { color: C.background2 }, color: C.text1, fontSize: 16, align: "center", valign: "middle", margin: 0.08,
    isTextBox: true }, o));
}

function arrow(slide, x, y, w, color = C.accent5) {
  slide.addShape(S.LINE, { x, y, w, h: 0, line: { color, width: 2.25, endArrowType: "triangle" }, objectName: "Arrow" });
}

function cite(slide, t, y = 6.62) {
  text(slide, t, { x: L, y, w: R - L, h: 0.3, fontSize: 11, color: C.accent5, italic: true });
}

function content(section, label, title) {
  const s = pres.addSlide({ masterName: "CONTENT", sectionTitle: section });
  chip(s, label);
  s.addText(title, { placeholder: "title" });
  return s;
}

// ================================================================ 1. title
pres.addSection({ title: "Opening" });
{
  const s = pres.addSlide({ masterName: "TITLE_DARK", sectionTitle: "Opening" });
  text(s, "11-785 INTRODUCTION TO DEEP LEARNING  ·  FINAL PROJECT", { x: 0.7, y: 0.85, w: 8, h: 0.35, fontSize: 13,
    bold: true, charSpacing: 1.5, color: C.accent6 });
  s.addText("Variational Autoencoder Done Right?", { placeholder: "title" });
  s.addText("Matching the VAE prior with sketched distribution losses", { placeholder: "body" });
  text(s, TEAM, { x: 0.7, y: 4.35, w: 8, h: 0.45, fontSize: 22, bold: true, color: C.background1 });
  text(s, MEMBERS, { x: 0.7, y: 4.85, w: 8, h: 0.45, fontSize: 20, color: C.background1 });
  text(s, "Carnegie Mellon University", { x: 0.7, y: 5.35, w: 8, h: 0.4, fontSize: 16, color: C.accent6 });
  const g = img(s, "grid_visreg_d64.png", { x: 9.15, y: 1.45, w: 3.55, h: 3.55 }, "Nine new images decoded from random Gaussian latents");
  text(s, "New images decoded from random N(0, I) latents\n(sketched loss, latent size 64)", { x: g.x, y: g.y + g.h + 0.15,
    w: g.w, h: 0.6, fontSize: 12, color: C.accent6, align: "center" });
  s.addNotes(`[0:00-0:08 | 8 s]
Hi! We are ${TEAM.replace("Team ", "team ")}: Jiho, Sangwon, Taehyeon and Sanghyun. Our project asks whether the variational autoencoder matches its prior the right way, and how to do it better.`);
}

// ================================================================ 2. how a VAE generates
pres.addSection({ title: "Problem" });
{
  const s = content("Problem", "Problem", "A VAE makes new images by decoding random latents");
  const yA = 1.85, yB = 3.85, h = 0.62;
  text(s, "TRAINING", { x: L, y: yA + 0.18, w: 1.3, h: 0.3, fontSize: 13, bold: true, charSpacing: 1, color: C.accent5 });
  text(s, "GENERATION", { x: L, y: yB + 0.18, w: 1.3, h: 0.3, fontSize: 13, bold: true, charSpacing: 1, color: C.accent5 });
  // training row
  img(s, "strip_real.png", { x: 1.95, y: yA, w: 2.4, h }, "Four real CIFAR-10 images", "left");
  arrow(s, 4.42, yA + h / 2, 0.42);
  box(s, "Encoder", { x: 4.9, y: yA, w: 1.2, h, bold: true });
  arrow(s, 6.17, yA + h / 2, 0.42);
  box(s, "latent z\n(64 numbers)", { x: 6.65, y: yA, w: 1.35, h, fontSize: 13, bold: true, fill: { color: C.accent6 }, line: { color: C.accent6 } });
  arrow(s, 8.07, yA + h / 2, 0.42);
  box(s, "Decoder", { x: 8.55, y: yA, w: 1.2, h, bold: true });
  arrow(s, 9.82, yA + h / 2, 0.42);
  img(s, "strip_recon.png", { x: 10.3, y: yA, w: 2.4, h }, "Their reconstructions", "left");
  text(s, "real images", { x: 1.95, y: yA + h + 0.06, w: 2.4, h: 0.3, fontSize: 13, color: C.accent5, align: "center" });
  text(s, "reconstructions", { x: 10.3, y: yA + h + 0.06, w: 2.4, h: 0.3, fontSize: 13, color: C.accent5, align: "center" });
  // generation row
  text(s, "no encoder needed", { x: 1.95, y: yB + 0.17, w: 2.4, h: 0.3, fontSize: 13, italic: true, color: C.accent5, align: "center" });
  box(s, "random latent  z ~ N(0, I)", { x: 4.9, y: yB, w: 3.1, h, fontSize: 16, bold: true, fill: { color: C.accent6 }, line: { color: C.accent6 } });
  arrow(s, 8.07, yB + h / 2, 0.42);
  box(s, "Decoder", { x: 8.55, y: yB, w: 1.2, h, bold: true });
  arrow(s, 9.82, yB + h / 2, 0.42);
  img(s, "strip_prior_vae.png", { x: 10.3, y: yB, w: 2.4, h }, "New images from random latents", "left");
  text(s, "new images", { x: 10.3, y: yB + h + 0.06, w: 2.4, h: 0.3, fontSize: 13, color: C.accent5, align: "center" });
  text(s, "the prior N(0, I) + the decoder = the image generator", { x: 4.9, y: yB + h + 0.06, w: 4.85, h: 0.3, fontSize: 13, color: C.accent5, align: "center" });
  box(s, [{ text: "So generation works only if the latents of real images look like N(0, I)", options: { bold: true } },
    { text: "  — the prior.", options: {} }], { x: L, y: 5.55, w: R - L, h: 0.8, fontSize: 20, objectName: "Key message" });
  s.addNotes(`[0:08-0:30 | 22 s]
First, how does a VAE make new images? In training, an encoder compresses each image into a short list of numbers, a latent, and a decoder rebuilds the image from it. To make a new image, we skip the encoder: we draw a random latent from a standard Gaussian, N(0, I), and decode it. This only works if the latents of real images look like that Gaussian.`);
}

// ================================================================ 3. no matching -> garbage
{
  const s = content("Problem", "Problem", "If the latents don't look like N(0, I), samples fail");
  img(s, "ae_cloud.png", { x: L, y: 1.55, w: 4.9, h: 4.75 }, "Latents of a plain autoencoder are much wider than N(0, I)");
  const gx = 6.0, gw = 3.0;
  text(s, "Plain autoencoder", { x: gx, y: 1.6, w: gw, h: 0.35, fontSize: 18, bold: true, align: "center", color: C.accent5 });
  img(s, "grid_ae_d64.png", { x: gx, y: 2.05, w: gw, h: gw }, "Plain autoencoder: every random latent decodes to a gray blob");
  text(s, "FID 364", { x: gx, y: 5.15, w: gw, h: 0.4, fontSize: 20, bold: true, align: "center" });
  const vx = 9.55;
  text(s, "VAE (adds a KL term)", { x: vx, y: 1.6, w: gw, h: 0.35, fontSize: 18, bold: true, align: "center", color: C.accent4 });
  img(s, "grid_vae1_d64.png", { x: vx, y: 2.05, w: gw, h: gw }, "VAE: random latents decode to plausible images");
  text(s, "FID 85", { x: vx, y: 5.15, w: gw, h: 0.4, fontSize: 20, bold: true, align: "center" });
  text(s, "images decoded from random N(0, I) latents", { x: gx, y: 5.6, w: R - gx, h: 0.3, fontSize: 13, color: C.accent5, align: "center" });
  text(s, "Plain-autoencoder latents are ~6× wider than N(0, I) and off-center: random latents land where the decoder never learned.",
    { x: L, y: 6.05, w: R - L, h: 0.5, fontSize: 16 });
  cite(s, "FID: distance between generated and real image statistics, lower = better (Heusel et al., 2017). CIFAR-10, latent size 64.");
  s.addNotes(`[0:30-0:46 | 16 s]
Here is what happens without that. A plain autoencoder's latents, in gray, are about six times wider than the Gaussian, in teal. Random Gaussian latents all fall into a tiny region, so every sample decodes to the same gray blob. The VAE adds a KL term to prevent this.`);
}

// ================================================================ 4. the catch (key motivation)
{
  const s = content("Problem", "Problem · key idea", "The catch: the VAE's KL term is a per-image loss");
  box(s, [{ text: "Goal  ", options: { bold: true, color: C.accent2 } },
    { text: "the cloud of ALL latents, q(z), should equal N(0, I)", options: {} }],
    { x: L, y: 1.6, w: 5.95, h: 0.62, fontSize: 17, align: "left", margin: 0.15 });
  box(s, [{ text: "Loss  ", options: { bold: true, color: C.accent4 } },
    { text: "average over images of KL( q(z | x) ‖ N(0, I) ): pulls EACH image's latent toward N(0, I)", options: {} }],
    { x: 6.78, y: 1.6, w: 5.95, h: 0.62, fontSize: 15, align: "left", margin: 0.15 });
  s.addText([
    { text: "E", options: { color: C.text1 } },
    { text: "x", options: { color: C.text1, subscript: true } },
    { text: " [ KL( q(z | x) ‖ N(0, I) ) ]   =   ", options: { color: C.text1 } },
    { text: "I(x ; z)", options: { color: C.accent4, bold: true } },
    { text: "   +   ", options: { color: C.text1 } },
    { text: "KL( q(z) ‖ N(0, I) )", options: { color: C.accent2, bold: true } },
  ], { x: L, y: 2.45, w: R - L, h: 0.85, fontSize: 26, fontFace: "+mj-lt", align: "center", valign: "middle",
    fill: { color: C.background1 }, line: { color: C.text1, width: 1.5 }, shape: S.ROUNDED_RECTANGLE, rectRadius: 0.08,
    isTextBox: true, margin: 0, objectName: "ELBO surgery identity" });
  s.addText([
    { text: "I(x ; z)", options: { bold: true, color: C.accent4, breakLine: false } },
    { text: "  information the latent keeps about its image → we want it HIGH", options: { breakLine: true } },
    { text: "KL( q(z) ‖ N(0, I) )", options: { bold: true, color: C.accent2 } },
    { text: "  how far the whole cloud is from the prior → we want it LOW", options: {} },
  ], { x: L, y: 3.55, w: 6.2, h: 1.2, fontSize: 17, paraSpaceAfter: 8, isTextBox: true, margin: 0, valign: "top",
    color: C.text1 });
  text(s, [{ text: "Lowering the KL also erases information.", options: { bold: true, breakLine: true } },
    { text: "Weaken it to keep information, and q(z) no longer matches N(0, I).", options: {} }],
    { x: L, y: 4.95, w: 6.2, h: 1.1, fontSize: 18 });
  img(s, "kl_toy.png", { x: 7.05, y: 3.45, w: 5.68, h: 3.05 }, "Toy picture: latents that tile the prior vs every latent covering the whole prior");
  cite(s, "Identity: Hoffman & Johnson (2016), \"ELBO surgery\". Shown without derivation.");
  s.addNotes(`[0:46-1:28 | 42 s]
But the KL has a catch. The goal concerns the whole cloud of latents, yet the KL is computed per image: it pulls each image's own latent distribution toward the Gaussian. That is convenient, because it has a closed form. A known identity splits its average into two parts. The second part is what we want: the mismatch between the whole cloud and the prior. The first part is the mutual information, how much the latent tells about its image, and the KL penalizes it too. Its favorite solution, on the right, gives every image the whole prior: perfectly Gaussian, but useless. So in practice we weaken the KL, and the cloud stops matching the prior.`);
}

// ================================================================ 5. evidence
{
  const s = content("Problem", "Problem · evidence", "In practice, a trained VAE's latents are not N(0, I)");
  img(s, "stretch_hist_vae.png", { x: 1.2, y: 1.55, w: 10.9, h: 4.25 }, "VAE latents are too wide along one direction and too narrow along another");
  text(s, "Standard VAE on CIFAR-10 (latent size 64): along some directions the latents spread 2× wider than the prior, along others only 0.7×. Random N(0, I) latents then land where few real latents are.",
    { x: 1.2, y: 5.95, w: 10.9, h: 0.75, fontSize: 17, align: "center" });
  s.addNotes(`[1:28-1:40 | 12 s]
We see this in a trained VAE on CIFAR-10: along some directions its latents are twice as wide as the prior, along others too narrow. So random latents miss the real ones.`);
}

// ================================================================ 6. related work
pres.addSection({ title: "Approach" });
{
  const s = content("Approach", "Related work", "Can we just minimize KL( q(z) ‖ N(0, I) ) directly?");
  text(s, [{ text: "Not exactly: ", options: { bold: true } },
    { text: "q(z) is a mixture over the whole dataset, known only through samples, so its KL has no closed form. Instead, compare samples of q(z) with samples of N(0, I):", options: {} }],
    { x: L, y: 1.5, w: R - L, h: 0.62, fontSize: 16 });
  img(s, "mmd_vs_sketch.png", { x: 1.0, y: 2.15, w: 11.3, h: 3.8 }, "MMD compares all pairs; sketching compares 1-D shadows");
  text(s, "InfoVAE (Zhao et al., 2019) · WAE (Tolstikhin et al., 2018)\nadd MMD(q(z), N(0, I)) to the loss; needs a kernel width",
    { x: 0.9, y: 5.95, w: 5.6, h: 0.6, fontSize: 13, color: C.accent3, align: "center" });
  text(s, "SWAE (Kolouri et al., 2019) · CWAE (Knop et al., 2020)\nSIGReg / LeJEPA (Balestriero & LeCun, 2025) · VISReg (Wu et al., 2026)",
    { x: 6.85, y: 5.95, w: 5.6, h: 0.6, fontSize: 13, color: C.accent2, align: "center" });
  text(s, "Newest sketched tests (SIGReg, VISReg) were built for self-supervised learning. We use them as the VAE's prior loss.",
    { x: L, y: 6.62, w: R - L, h: 0.35, fontSize: 14, bold: true, align: "center" });
  s.addNotes(`[1:40-2:04 | 24 s]
So can we just minimize the second term directly? Not exactly: we only see samples of the latent cloud, so its KL has no closed form. InfoVAE pointed out the same problem and added a loss on the whole cloud, using MMD. But MMD compares every pair of latents and Gaussian samples, so its cost grows with the batch size squared. Sketched tests avoid this: they compare one-dimensional shadows of the cloud instead. The newest ones, SIGReg and VISReg, come from self-supervised learning; we use them to train VAEs.`);
}

// ================================================================ 7. our approach (animation)
{
  const s = content("Approach", "Our approach", "Our approach: sketched prior matching");
  const g = img(s, "sketch_anim.gif", { x: L, y: 1.5, w: 8.6, h: 3.6 }, "Animation: a crescent-shaped latent cloud becomes Gaussian by matching its 1-D shadows to N(0, 1)", "left");
  const steps = [
    ["Pick random directions", "new ones at every step"],
    ["Project the batch of latents", "→ 1-D shadows"],
    ["Penalize each shadow's gap from N(0, 1)", "a simple 1-D test, no kernel"],
  ];
  steps.forEach(([a, b], i) => {
    const y = 1.65 + i * 1.12;
    s.addText(String(i + 1), { shape: S.OVAL, x: 9.55, y, w: 0.55, h: 0.55, fill: { color: C.accent1 }, line: { color: C.accent1 },
      color: C.background1, fontSize: 20, bold: true, align: "center", valign: "middle", margin: 0, isTextBox: true,
      objectName: `Step ${i + 1} marker` });
    text(s, [{ text: a, options: { bold: true, breakLine: true } }, { text: b, options: { color: C.accent5, fontSize: 14 } }],
      { x: 10.25, y: y - 0.04, w: 2.5, h: 0.95, fontSize: 16 });
  });
  s.addText([
    { text: "loss  =  reconstruction error  +  λ × ", options: { color: C.text1 } },
    { text: "sketched mismatch", options: { color: C.accent1, bold: true } },
  ], { x: L, y: g.y + g.h + 0.25, w: 8.6, h: 0.7, fontSize: 24, fontFace: "+mj-lt", align: "center", valign: "middle",
    shape: S.ROUNDED_RECTANGLE, rectRadius: 0.08, fill: { color: C.background2 }, line: { color: C.background2 },
    isTextBox: true, margin: 0, objectName: "Loss" });
  text(s, "No per-image KL → nothing pushes information out of the latent.  Cost grows linearly with the batch.",
    { x: L, y: g.y + g.h + 1.05, w: 8.6, h: 0.4, fontSize: 15, align: "center" });
  text(s, "Why it works: a cloud is N(0, I) exactly when every 1-D shadow is N(0, 1) (Cramér–Wold theorem).",
    { x: 9.55, y: 5.15, w: 3.2, h: 1.1, fontSize: 14, italic: true, color: C.accent5 });
  cite(s, "Sketched tests: SIGReg (Balestriero & LeCun, 2025), VISReg (Wu et al., 2026). Encoder is deterministic: latent = encoder(image).");
  s.addNotes(`[2:04-2:42 | 38 s]
Here is our approach. Take a batch of latents, pick a random direction, and look at the latents' shadow on it: a one-dimensional histogram. If the cloud is Gaussian, every shadow is a standard bell curve, and the reverse is also true. So we measure how far each shadow is from the bell and nudge the latents to close the gap, with fresh directions at every step. In the animation, a crescent turns into a Gaussian. Our loss is reconstruction error plus lambda times this sketched mismatch. There is no per-image KL, so nothing pushes information out of the latent.`);
}

// ================================================================ 8. setup
pres.addSection({ title: "Experiments" });
{
  const s = content("Experiments", "Setup", "Experimental setup");
  s.addText([
    { text: "Data  ", options: { bold: true } }, { text: "CIFAR-10, 32×32 color images (45k train / 5k validation)", options: { breakLine: true } },
    { text: "Model  ", options: { bold: true } }, { text: "convolutional autoencoder (Ghosh et al., 2020); latent size d = 64 and 128; 100 epochs, batch 256", options: { breakLine: true } },
    { text: "Prior losses  ", options: { bold: true } },
    { text: "VAE (KL)", options: { bold: true, color: C.accent4 } }, { text: " · ", options: {} },
    { text: "InfoVAE (MMD)", options: { bold: true, color: C.accent3 } }, { text: " · sketched ", options: {} },
    { text: "SIGReg", options: { bold: true, color: C.accent2 } }, { text: ", ", options: {} },
    { text: "VISReg", options: { bold: true, color: C.accent1 } }, { text: " (ours) · plain AE (none)", options: { breakLine: true } },
    { text: "Metric  ", options: { bold: true } }, { text: "FID of 10k images decoded from random N(0, I) latents (lower = better)", options: { breakLine: true } },
    { text: "Seeds  ", options: { bold: true } }, { text: "3 per compared setting (unless marked)", options: {} },
  ], { x: L, y: 1.6, w: 6.3, h: 4.4, fontSize: 17, paraSpaceAfter: 14, isTextBox: true, margin: 0, valign: "top", color: C.text1 });
  const g = img(s, "strip_cifar16.png", { x: 7.3, y: 1.65, w: 5.43, h: 1.4 }, "Sixteen CIFAR-10 validation images");
  text(s, "CIFAR-10 validation images", { x: 7.3, y: g.y + g.h + 0.08, w: 5.43, h: 0.3, fontSize: 13, color: C.accent5, align: "center" });
  box(s, [{ text: "Fair comparison: matched reconstruction", options: { bold: true, breakLine: true } },
    { text: "Every method has a weight λ: stronger prior matching → worse reconstruction. We sweep λ and compare FID at the same reconstruction quality (PSNR ≈ plain AE − 0.5 dB).", options: { fontSize: 15 } }],
  { x: 7.3, y: 3.65, w: 5.43, h: 2.0, fontSize: 17, align: "left", valign: "middle", margin: 0.2 });
  s.addNotes(`[2:42-3:02 | 20 s]
We train a convolutional autoencoder on CIFAR-10 with 64- or 128-dimensional latents, and compare the VAE's KL, InfoVAE's MMD, and two sketched losses, SIGReg and VISReg. Each method has a weight that trades reconstruction against prior matching, so we sweep it and compare at equal reconstruction quality. Our metric is FID of images decoded from random latents: lower is better.`);
}

// ================================================================ 9. result 1: prior match
{
  const s = content("Experiments", "Result 1", "The latents now actually follow N(0, I)");
  img(s, "stretch_hist.png", { x: L, y: 1.6, w: 8.9, h: 3.6 }, "VAE latents 2x too wide; VISReg latents match N(0,1)");
  text(s, "10×", { x: 9.9, y: 1.7, w: 2.8, h: 1.1, fontSize: 66, bold: true, color: C.accent1, fontFace: "+mj-lt", align: "center" });
  text(s, "smaller mismatch between the latent cloud and N(0, I) than the standard VAE", { x: 9.9, y: 2.85, w: 2.8, h: 1.0, fontSize: 16, align: "center" });
  text(s, "Gaussian-fit KL (d = 64):\nVAE 0.063 · VISReg 0.005\nSIGReg 0.006 · MMD 0.008", { x: 9.9, y: 3.95, w: 2.8, h: 0.95, fontSize: 13, color: C.accent5, align: "center" });
  box(s, "The VAE reaches this match only with a 17× stronger KL weight, and that erases information (next slide).",
    { x: L, y: 5.55, w: R - L, h: 0.7, fontSize: 17 });
  cite(s, "Gaussian-fit KL = KL(N(mean, covariance of latents) ‖ N(0, I)) per dimension, 5k validation latents, mean of 3 seeds.");
  s.addNotes(`[3:02-3:16 | 14 s]
Result one: the sketched loss makes the latents really follow the prior. On their most stretched direction, VISReg's latents match the bell curve while the VAE's are twice too wide. Overall, the mismatch is about ten times smaller.`);
}

// ================================================================ 10. result 2: qualitative
{
  const s = content("Experiments", "Result 2", "Same reconstruction quality, sharper samples");
  text(s, "Random samples, latent size 64. All models: reconstruction PSNR ≈ 20.8 dB and the same prior match.",
    { x: L, y: 1.5, w: R - L, h: 0.35, fontSize: 16, color: C.accent5 });
  const cols = [
    ["VAE (strong KL, β = 17)", "grid_vae_matched_d64.png", C.accent4, "FID 122"],
    ["Sketched: SIGReg (ours)", "grid_sigreg_d64.png", C.accent2, "FID 86.1"],
    ["Sketched: VISReg (ours)", "grid_visreg_d64.png", C.accent1, "FID 85.7"],
  ];
  const gw = 3.2, gap = (R - L - 3 * gw) / 2;
  cols.forEach(([name, file, col, fid], i) => {
    const x = L + i * (gw + gap);
    text(s, name, { x, y: 1.95, w: gw, h: 0.35, fontSize: 17, bold: true, color: col, align: "center" });
    img(s, file, { x, y: 2.35, w: gw, h: gw }, `${name}: random samples`);
    text(s, fid, { x, y: 2.35 + gw + 0.08, w: gw, h: 0.4, fontSize: 20, bold: true, align: "center" });
  });
  text(s, "To match the prior this well, the VAE must raise its KL weight, which blurs every sample. The sketched losses don't.",
    { x: L, y: 6.08, w: R - L, h: 0.4, fontSize: 16, align: "center" });
  cite(s, "FID (lower = better): mean of 3 seeds; samples from seed 0. CIFAR-10. InfoVAE (MMD) is compared in the numbers on the next slide.");
  s.addNotes(`[3:16-3:32 | 16 s]
Result two: here the models reconstruct equally well and match the prior equally well. To get there, the VAE needs a seventeen times stronger KL weight, which erases information: its samples are blurry, FID 122. Both sketched losses stay sharp, around 86.`);
}

// ================================================================ 11. result 3: reconstruction vs generation
{
  const s = content("Experiments", "Result 3", "Same reconstruction, better generation");
  text(s, "Each line is one method swept over its prior weight. Lower right is better.",
    { x: L, y: 1.5, w: R - L, h: 0.35, fontSize: 16, color: C.accent5 });
  img(s, "frontier_talk.png", { x: L, y: 1.95, w: R - L, h: 4.6 },
    "Reconstruction PSNR vs prior-sample FID: as the VAE raises its KL weight its FID climbs fast; the sketched losses stay low. Same PSNR: FID 122 to 86 at d = 64, 102 to 93 at d = 128.");
  cite(s, "CIFAR-10, mean of 3 seeds (hollow = 1 seed). SIGReg slices: 256 at d = 64, 4,096 at d = 128. InfoVAE (MMD) lands on the sketched curves (d = 64: FID 86.4); cost is compared in Result 5.", 6.6);
  s.addNotes(`[3:32-3:52 | 20 s]
Here is the whole trade-off: right is better reconstruction, down is better samples. To match the prior, the VAE must raise its KL weight, and its FID climbs fast. At the same reconstruction, the sketched losses cut FID from 122 to 86 with 64-dimensional latents, and from 102 to 93 with 128. InfoVAE's MMD lands on the same curves.`);
}

// ================================================================ 11b. result 4: linear probe
{
  const s = content("Experiments", "Result 4", "The latents also keep more meaning");
  text(s, "Linear probe: train a linear classifier on the frozen latents (CIFAR-10 train), report test accuracy. Chance = 10%.",
    { x: L, y: 1.5, w: R - L, h: 0.35, fontSize: 16, color: C.accent5 });
  const cats = ["VAE, default (β = 1)", "VAE, same PSNR", "Sketched: SIGReg", "Sketched: VISReg"];
  const panels = [
    ["Latent size 64", [40.2, 38.2, 43.4, 42.7], "+5", "points vs the VAE at the same PSNR (SIGReg 43.4 vs 38.2)"],
    ["Latent size 128", [42.4, 40.8, 45.4, 46.2], "+5", "points vs the VAE at the same PSNR (VISReg 46.2 vs 40.8)"],
  ];
  const pw = 5.85, pg = R - L - 2 * pw;
  panels.forEach(([title, vals, big, sub], i) => {
    const x = L + i * (pw + pg);
    s.addChart(pres.charts.BAR, [{ name: "Linear-probe accuracy (%)", labels: cats, values: vals }], {
      x, y: 1.95, w: pw, h: 3.55, barDir: "bar", barGapWidthPct: 45, catAxisOrientation: "maxMin",
      chartColors: ["F2B49A", HEX.accent4, HEX.accent2, HEX.accent1],
      showTitle: true, title, titleFontSize: 15, titleColor: HEX.dk1, titleFontFace: "+mn-lt",
      showValue: true, dataLabelPosition: "outEnd", dataLabelFormatCode: "0.0", dataLabelFontSize: 13,
      dataLabelColor: HEX.dk1, dataLabelFontFace: "+mn-lt", showLegend: false,
      catAxisLabelFontSize: 13, catAxisLabelColor: HEX.dk1, catAxisLabelFontFace: "+mn-lt",
      valAxisHidden: true, valAxisMinVal: 0, valAxisMaxVal: 55,
      valGridLine: { style: "none" }, catGridLine: { style: "none" },
    });
    text(s, "longer bar  →", { x: x + 1.6, y: 5.5, w: pw - 1.6, h: 0.3, fontSize: 13, bold: true, color: C.accent5, align: "center" });
    text(s, [{ text: big, options: { bold: true, color: C.accent1, fontSize: 26, fontFace: "+mj-lt" } },
      { text: `  ${sub}`, options: { fontSize: 14 } }],
    { x, y: 5.85, w: pw, h: 0.55, align: "center", valign: "middle" });
  });
  text(s, "Mean of 3 seeds. Same PSNR: 20.8–20.9 dB (d = 64); 22.9–23.0 dB (d = 128; SIGReg with 4,096 slices interpolated). Default VAE: 21.4 / 23.7 dB. Plain AE: 41.6 / 41.4. InfoVAE (MMD): 43.9 / 45.0. On MNIST (d = 16) the VAE is ahead: see Limitations.",
    { x: L, y: 6.5, w: R - L, h: 0.45, fontSize: 11, color: C.accent5, italic: true });
  s.addNotes(`[3:52-4:06 | 14 s]
Do the latents also keep more meaning? We train a linear classifier on the frozen latents. At the same reconstruction, the sketched latents are about five points more accurate than the VAE's, and they even beat the default VAE, which reconstructs better.`);
}

// ================================================================ 12. result 5: cost
{
  const s = content("Experiments", "Result 5", "Sketched losses stay cheap as the batch grows");
  const labels = ["256", "512", "1,024", "2,048", "4,096"];
  s.addChart(pres.charts.LINE, [
    { name: "InfoVAE (MMD)", labels, values: [8.9, 10.2, 13.3, 67.2, 282.6] },
    { name: "Sketched: SIGReg (256 slices)", labels, values: [3.1, 4.6, 6.3, 11.6, 22.2] },
    { name: "Sketched: VISReg (512 slices)", labels, values: [2.5, 2.7, 5.3, 9.3, 8.6] },
  ], {
    x: L, y: 1.5, w: 7.6, h: 4.85, chartColors: [HEX.accent3, HEX.accent2, HEX.accent1], lineSize: 3,
    lineDataSymbol: "circle", lineDataSymbolSize: 8,
    showTitle: true, title: "Time per loss evaluation, forward + backward (ms), latent size 128", titleFontSize: 14,
    titleColor: HEX.dk1, titleFontFace: "+mn-lt",
    showLegend: true, legendPos: "b", legendFontSize: 13, legendFontFace: "+mn-lt", legendColor: HEX.dk1,
    showCatAxisTitle: true, catAxisTitle: "batch size", catAxisTitleFontSize: 13, catAxisTitleColor: HEX.accent5,
    catAxisLabelFontSize: 12, catAxisLabelColor: HEX.accent5, catAxisLabelFontFace: "+mn-lt",
    valAxisLabelFontSize: 11, valAxisLabelColor: HEX.accent5, valAxisLabelFontFace: "+mn-lt",
    valAxisMinVal: 0, valAxisMaxVal: 300, valAxisMajorUnit: 50,
    valGridLine: { color: HEX.lt2, size: 0.75 }, catGridLine: { style: "none" },
  });
  text(s, "At batch 4,096", { x: 8.75, y: 1.7, w: 4.0, h: 0.4, fontSize: 16, bold: true, color: C.accent5 });
  const rows = [["283 ms", "InfoVAE (MMD)", C.accent3], ["22 ms", "SIGReg: 13× faster", C.accent2], ["8.6 ms", "VISReg: 33× faster", C.accent1]];
  rows.forEach(([v, lab, col], i) => {
    const y = 2.2 + i * 1.0;
    text(s, v, { x: 8.75, y, w: 1.85, h: 0.7, fontSize: 30, bold: true, color: col, fontFace: "+mj-lt" });
    text(s, lab, { x: 10.6, y: y + 0.18, w: 2.13, h: 0.5, fontSize: 15 });
  });
  text(s, [{ text: "Cost grows with the number of slices. ", options: { bold: true } },
    { text: "With 4,096 slices (Result 3, d = 128) SIGReg takes ~500 ms at batch 4,096, more than MMD (~360 ms); it wins only past batch ≈ 32·d. In our training (batch 256, RTX 3090) every loss is small next to the network: 46 vs 45 ms per step.", options: {} }],
    { x: 8.75, y: 5.1, w: 3.98, h: 1.45, fontSize: 12, color: C.accent5 });
  cite(s, "Measured on a laptop GPU (Apple MPS); MMD with the IMQ kernel as in WAE. Mean of 5 repeats. At batch 8,192: SIGReg (256) 44 ms, VISReg 18 ms; MMD ran out of memory.");
  s.addNotes(`[4:06-4:20 | 14 s]
On cost: MMD grows with the batch squared, sketched losses grow linearly, and at batch 4096 they are thirteen to thirty-three times cheaper. With 4096 slices SIGReg is not, but in our training every loss is small next to the network.`);
}

// ================================================================ 13. limitations
pres.addSection({ title: "Wrap-up" });
{
  const s = content("Wrap-up", "Limitations", "What didn't work (yet)");
  img(s, "spectrum_d256.png", { x: L, y: 1.55, w: 6.1, h: 4.0 }, "At d = 256 the sketched loss leaves 42 directions squashed");
  text(s, "Spread of the latents along every direction, d = 256", { x: L, y: 5.6, w: 6.1, h: 0.3, fontSize: 13, color: C.accent5, align: "center" });
  s.addText([
    { text: "Large latents (d = 256): ", options: { bold: true, bullet: true } },
    { text: "sketched losses leave some directions squashed; random 1-D shadows barely notice a few flat directions. FID: SIGReg 133, CWAE 123 vs VAE 114.", options: { breakLine: true } },
    { text: "Small latents (d = 64): ", options: { bold: true, bullet: true } },
    { text: "a default VAE already reaches the same FID (85), even though its latents don't follow N(0, I).", options: { breakLine: true } },
    { text: "KL + sketched together: ", options: { bold: true, bullet: true } },
    { text: "no gain so far.", options: { breakLine: true } },
    { text: "MNIST, 16-d latents: ", options: { bold: true, bullet: true } },
    { text: "the VAE wins at similar reconstruction (21.8 vs 22.0 dB): FID 124 vs 216 (SIGReg), linear probe 88.6% vs 86.6%.", options: {} },
  ], { x: 7.1, y: 1.6, w: 5.63, h: 4.6, fontSize: 16, paraSpaceAfter: 12, isTextBox: true, margin: 0, valign: "top",
    color: C.text1 });
  s.addNotes(`[4:20-4:38 | 18 s]
What didn't work: with 256-dimensional latents, random shadows miss a few flat directions, and FID falls behind the VAE. At 64 dimensions a default VAE reaches the same FID. On MNIST with 16-dimensional latents, the VAE does better. And KL plus a sketched loss did not help so far.`);
}

// ================================================================ 14. takeaways
{
  const s = pres.addSlide({ masterName: "CLOSING_DARK", sectionTitle: "Wrap-up" });
  s.addText("Takeaways", { placeholder: "title" });
  const items = [
    ["The VAE's KL is a per-image loss", "it penalizes information, not just the mismatch between the latent cloud and N(0, I)."],
    ["Sketched losses match the whole cloud", "via random 1-D shadows: latents follow N(0, I); at equal reconstruction, sharper samples and more linearly decodable latents; cost linear in batch."],
    ["Next", "keep high-dimensional latents from collapsing (variance-aware sketches, more directions), more seeds, larger images."],
  ];
  items.forEach(([a, b], i) => {
    const y = 1.85 + i * 1.5;
    s.addText(String(i + 1), { shape: S.OVAL, x: L, y, w: 0.7, h: 0.7, fill: { color: C.accent1 }, line: { color: C.accent1 },
      color: C.background1, fontSize: 24, bold: true, align: "center", valign: "middle", margin: 0, isTextBox: true,
      objectName: `Takeaway ${i + 1} marker` });
    text(s, [{ text: a, options: { bold: true, breakLine: true, fontSize: 22 } }, { text: b, options: { color: C.accent6 } }],
      { x: L + 1.0, y: y - 0.05, w: 11.1, h: 1.2, fontSize: 18, color: C.background1 });
  });
  text(s, "Thank you!", { x: L, y: 6.3, w: R - L, h: 0.5, fontSize: 22, bold: true, color: C.background1, align: "right" });
  s.addNotes(`[4:38-4:54 | 16 s]
To sum up: the VAE's KL works per image and erases information. Sketched losses match the whole cloud to the prior through random shadows, with sharper samples and more meaningful latents at equal reconstruction. Next, we will fix the high-dimensional case. Thank you!`);
}

// ================================================================ 15. references
{
  const s = content("Wrap-up", "References", "References");
  const refs = [
    "Kingma & Welling. Auto-Encoding Variational Bayes. ICLR 2014.",
    "Hoffman & Johnson. ELBO Surgery: Yet Another Way to Carve Up the Variational Evidence Lower Bound. NIPS AABI Workshop 2016.",
    "Zhao, Song & Ermon. InfoVAE: Balancing Learning and Inference in Variational Autoencoders. AAAI 2019.",
    "Tolstikhin, Bousquet, Gelly & Schölkopf. Wasserstein Auto-Encoders. ICLR 2018.",
    "Kolouri, Pope, Martin & Rohde. Sliced Wasserstein Auto-Encoders. ICLR 2019.",
    "Knop, Spurek, Tabor, Podolak, Mazur & Jastrzębski. Cramer–Wold Auto-Encoder. JMLR 2020.",
    "Balestriero & LeCun. LeJEPA: Provable and Scalable Self-Supervised Learning Without the Heuristics. arXiv:2511.08544, 2025.",
    "Wu, Balestriero & Levine. VISReg: Variance-Invariance-Sketching Regularization for JEPA Training. arXiv:2606.02572, 2026.",
    "Ghosh, Sajjadi, Vergari, Black & Schölkopf. From Variational to Deterministic Autoencoders. ICLR 2020.",
    "Heusel, Ramsauer, Unterthiner, Nessler & Hochreiter. GANs Trained by a Two Time-Scale Update Rule Converge to a Local Nash Equilibrium (FID). NeurIPS 2017.",
    "Krizhevsky. Learning Multiple Layers of Features from Tiny Images (CIFAR-10). Tech. report, 2009.",
    "Cramér & Wold. Some Theorems on Distribution Functions. J. London Math. Society, 1936.",
  ];
  s.addText(refs.map((r, i) => ({ text: r, options: { breakLine: i < refs.length - 1, bullet: { type: "number" } } })),
    { x: L, y: 1.6, w: R - L, h: 5.2, fontSize: 13, paraSpaceAfter: 6, isTextBox: true, margin: 0, valign: "top",
      color: C.text1 });
  s.addNotes(`[4:54-4:57 | 3 s]
(No narration: show the references briefly. Total: about 4:57.)`);
}

pres.writeFile({ fileName: OUT }).then(async () => {
  let applyTheme = null;
  const local = process.env.PPTX_APPLY_THEME; // path to the pptx skill's scripts/apply_theme.js, if available
  if (local && fs.existsSync(local)) ({ applyTheme } = require(local));
  if (applyTheme) await applyTheme(OUT, THEME);
  else console.warn("apply_theme.js not found: theme colors fall back to Office defaults for scheme colors. Set PPTX_APPLY_THEME.");
  console.log("wrote", OUT);
});
