import base64, os, html

FIG_DIR = "web_figs"
OUT = "/private/tmp/claude-501/-Users-onukrom-Downloads-naeemML/f912021f-5517-4714-bf82-f6deb8fef819/scratchpad/odir_report.html"

def b64img(name):
    with open(os.path.join(FIG_DIR, name), "rb") as f:
        return base64.b64encode(f.read()).decode("ascii")

IMG = {n.split(".")[0]: b64img(n) for n in os.listdir(FIG_DIR) if n.endswith(".jpg")}

def fig(id_, cap_num, title, caption, span="full"):
    return (
        '\n    <figure class="fig fig-' + span + '">\n'
        '      <img src="data:image/jpeg;base64,' + IMG[id_] + '" alt="' + html.escape(title) + '" loading="lazy">\n'
        '      <figcaption><span class="fig-num">Fig. ' + str(cap_num) + '</span> ' + caption + '</figcaption>\n'
        '    </figure>'
    )

TEMPLATE = r"""<!doctype html>
<title>BiCA-XNet</title>
<meta charset="utf-8">
<link rel="preconnect" href="https://fonts.googleapis.com">
<link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>
<link href="https://fonts.googleapis.com/css2?family=Fraunces:opsz,wght@9..144,400;9..144,500;9..144,600;9..144,700&family=IBM+Plex+Sans:wght@400;500;600;700&family=IBM+Plex+Mono:wght@400;500&display=swap" rel="stylesheet">
<style>
:root {
  --paper: #f4f6f6;
  --surface: #ffffff;
  --ink: #14191d;
  --ink-soft: #454e54;
  --ink-faint: #7c868c;
  --line: #dde2e3;
  --line-soft: #e9edee;
  --amber: #b0501f;
  --amber-ink: #8a3c15;
  --amber-tint: #f6e9dd;
  --teal: #206a63;
  --teal-tint: #e2eeec;
  --code-bg: #eef1f1;
  --shadow: 0 1px 2px rgba(20,25,29,0.04), 0 8px 24px rgba(20,25,29,0.05);
}
@media (prefers-color-scheme: dark) {
  :root:not([data-theme="light"]) {
    --paper: #14181a;
    --surface: #1b2022;
    --ink: #eef1f1;
    --ink-soft: #b7c0c3;
    --ink-faint: #838d90;
    --line: #2c3336;
    --line-soft: #262c2e;
    --amber: #e0813f;
    --amber-ink: #f0a066;
    --amber-tint: #2f2119;
    --teal: #5cb0a5;
    --teal-tint: #172624;
    --code-bg: #20272a;
    --shadow: 0 1px 2px rgba(0,0,0,0.3), 0 8px 24px rgba(0,0,0,0.35);
  }
}
:root[data-theme="dark"] {
  --paper: #14181a;
  --surface: #1b2022;
  --ink: #eef1f1;
  --ink-soft: #b7c0c3;
  --ink-faint: #838d90;
  --line: #2c3336;
  --line-soft: #262c2e;
  --amber: #e0813f;
  --amber-ink: #f0a066;
  --amber-tint: #2f2119;
  --teal: #5cb0a5;
  --teal-tint: #172624;
  --code-bg: #20272a;
  --shadow: 0 1px 2px rgba(0,0,0,0.3), 0 8px 24px rgba(0,0,0,0.35);
}

* { box-sizing: border-box; }
body {
  margin: 0;
  background: var(--paper);
  color: var(--ink);
  font-family: "IBM Plex Sans", -apple-system, sans-serif;
  font-size: 16px;
  line-height: 1.62;
  -webkit-font-smoothing: antialiased;
}
h1, h2, h3, .display {
  font-family: "Fraunces", Georgia, serif;
  text-wrap: balance;
  font-weight: 600;
  letter-spacing: -0.01em;
  color: var(--ink);
}
a { color: var(--amber-ink); }
.wrap { max-width: 920px; margin: 0 auto; padding: 0 28px; }

header.masthead {
  border-bottom: 1px solid var(--line);
  padding: 64px 0 40px;
  background:
    radial-gradient(ellipse 900px 400px at 15% -20%, var(--amber-tint) 0%, transparent 60%),
    radial-gradient(ellipse 700px 400px at 100% -10%, var(--teal-tint) 0%, transparent 55%);
}
.kicker {
  font-family: "IBM Plex Mono", monospace;
  font-size: 12.5px;
  letter-spacing: 0.09em;
  text-transform: uppercase;
  color: var(--amber-ink);
  font-weight: 500;
  margin: 0 0 18px;
  display: flex;
  align-items: center;
  gap: 10px;
}
.kicker::before {
  content: "";
  width: 7px; height: 7px; border-radius: 50%;
  background: var(--amber);
  display: inline-block;
}
h1.title {
  font-size: clamp(28px, 4.4vw, 42px);
  line-height: 1.12;
  margin: 0 0 20px;
  max-width: 15ch;
}
.subtitle {
  font-size: 18px;
  color: var(--ink-soft);
  max-width: 62ch;
  margin: 0 0 28px;
}
.meta-row {
  display: flex;
  flex-wrap: wrap;
  gap: 8px 10px;
  font-family: "IBM Plex Mono", monospace;
  font-size: 12.5px;
  color: var(--ink-faint);
}
.meta-row .pill {
  border: 1px solid var(--line);
  background: var(--surface);
  padding: 4px 10px;
  border-radius: 100px;
}

.stats {
  display: grid;
  grid-template-columns: repeat(4, 1fr);
  gap: 1px;
  background: var(--line);
  border: 1px solid var(--line);
  border-radius: 12px;
  overflow: hidden;
  margin: 40px 0 0;
  box-shadow: var(--shadow);
}
.stat {
  background: var(--surface);
  padding: 22px 20px;
}
.stat .num {
  font-family: "Fraunces", serif;
  font-size: 30px;
  font-weight: 600;
  font-variant-numeric: tabular-nums;
  color: var(--amber-ink);
  line-height: 1;
  margin-bottom: 8px;
}
.stat .lbl {
  font-size: 13px;
  color: var(--ink-soft);
  line-height: 1.4;
}
@media (max-width: 700px) { .stats { grid-template-columns: repeat(2, 1fr); } }

nav.toc {
  display: flex;
  flex-wrap: wrap;
  gap: 4px 4px;
  padding: 16px 0 0;
  margin-bottom: 8px;
}
nav.toc a {
  font-family: "IBM Plex Mono", monospace;
  font-size: 12.5px;
  color: var(--ink-soft);
  text-decoration: none;
  padding: 7px 12px;
  border-radius: 7px;
  border: 1px solid transparent;
}
nav.toc a:hover { border-color: var(--line); background: var(--surface); }

main { padding: 44px 0 100px; }
section { margin-bottom: 72px; scroll-margin-top: 24px; }
.eyebrow {
  font-family: "IBM Plex Mono", monospace;
  font-size: 12px;
  letter-spacing: 0.08em;
  text-transform: uppercase;
  color: var(--teal);
  font-weight: 500;
  margin: 0 0 10px;
}
h2 { font-size: 27px; margin: 0 0 8px; }
h3 { font-size: 19px; margin: 34px 0 10px; }
.lede {
  font-size: 17px;
  color: var(--ink-soft);
  max-width: 68ch;
  margin: 0 0 26px;
}
p { max-width: 72ch; margin: 0 0 16px; }
.prose p { color: var(--ink-soft); }
.prose strong { color: var(--ink); font-weight: 600; }
ul.findings { max-width: 72ch; padding-left: 0; margin: 0 0 16px; list-style: none; }
ul.findings li {
  position: relative;
  padding-left: 26px;
  margin-bottom: 12px;
  color: var(--ink-soft);
}
ul.findings li::before {
  content: "";
  position: absolute; left: 0; top: 9px;
  width: 8px; height: 8px; border-radius: 2px;
  background: var(--amber);
}
ul.findings li strong { color: var(--ink); }

.callout {
  border: 1px solid var(--line);
  background: var(--surface);
  border-left: 3px solid var(--teal);
  border-radius: 4px;
  padding: 18px 22px;
  margin: 24px 0;
  box-shadow: var(--shadow);
}
.callout .callout-label {
  font-family: "IBM Plex Mono", monospace;
  font-size: 11.5px;
  text-transform: uppercase;
  letter-spacing: 0.07em;
  color: var(--teal);
  font-weight: 500;
  margin-bottom: 8px;
  display: block;
}
.callout p { margin: 0; color: var(--ink-soft); }
.callout.warn { border-left-color: var(--amber); }
.callout.warn .callout-label { color: var(--amber-ink); }

.fig { margin: 26px 0; }
.fig img {
  width: 100%;
  display: block;
  border-radius: 8px;
  border: 1px solid var(--line);
  background: var(--surface);
}
.fig figcaption {
  font-size: 13.5px;
  color: var(--ink-faint);
  margin-top: 10px;
  line-height: 1.5;
}
.fig-num {
  font-family: "IBM Plex Mono", monospace;
  color: var(--ink);
  font-weight: 500;
}
.fig-grid {
  display: grid;
  grid-template-columns: 1fr 1fr;
  gap: 24px;
}
@media (max-width: 700px) { .fig-grid { grid-template-columns: 1fr; } }

.table-wrap { overflow-x: auto; margin: 20px 0 28px; border: 1px solid var(--line); border-radius: 8px; }
table {
  border-collapse: collapse;
  width: 100%;
  font-size: 14px;
  background: var(--surface);
}
caption { caption-side: top; text-align: left; padding: 14px 16px 4px; font-size: 13.5px; color: var(--ink-soft); }
th, td {
  padding: 10px 14px;
  text-align: right;
  border-bottom: 1px solid var(--line-soft);
  font-variant-numeric: tabular-nums;
  white-space: nowrap;
}
th:first-child, td:first-child { text-align: left; white-space: normal; }
thead th {
  font-family: "IBM Plex Mono", monospace;
  font-size: 11.5px;
  text-transform: uppercase;
  letter-spacing: 0.04em;
  color: var(--ink-faint);
  font-weight: 500;
  border-bottom: 1px solid var(--line);
}
tbody tr:last-child td { border-bottom: none; }
tbody tr.hl td { background: var(--amber-tint); font-weight: 600; }
td.best { color: var(--amber-ink); font-weight: 600; }

.diagram-card {
  border: 1px solid var(--line);
  background: var(--surface);
  border-radius: 12px;
  padding: 28px;
  margin: 20px 0 28px;
  box-shadow: var(--shadow);
}
.diagram-card svg { width: 100%; height: auto; display: block; }
.diagram-card .dg-cap { font-size: 13px; color: var(--ink-faint); margin-top: 16px; }

footer {
  border-top: 1px solid var(--line);
  padding: 40px 0 60px;
}
footer p { color: var(--ink-faint); font-size: 13.5px; }
code {
  font-family: "IBM Plex Mono", monospace;
  background: var(--code-bg);
  padding: 2px 6px;
  border-radius: 4px;
  font-size: 0.9em;
}
</style>

<header class="masthead">
  <div class="wrap">
    <p class="kicker">Research pipeline &middot; ODIR&#8209;5K &middot; August 2026</p>
    <h1 class="title">Bilateral Cross-Attention Networks for Multi-Label Ocular Disease Classification</h1>
    <p class="subtitle">Class-imbalance-aware learning with faithfulness-evaluated explainability &mdash; a full, reproducible study built on real training runs, not illustrative mockups.</p>
    <div class="meta-row">
      <span class="pill">3,500 patients &middot; 7,000 fundus images</span>
      <span class="pill">8 classes, multi-label</span>
      <span class="pill">8 trained configurations</span>
      <span class="pill">ResNet18 &middot; MPS (Apple Silicon)</span>
    </div>
    <div class="stats">
      <div class="stat"><div class="num">44.7%</div><div class="lbl">of patients leak across folds under naive image-level splitting</div></div>
      <div class="stat"><div class="num">0.633</div><div class="lbl">ODIR score, proposed model, leakage-free patient split</div></div>
      <div class="stat"><div class="num">4&times;</div><div class="lbl">rare-class F1 recovered by Class-Balanced Focal loss (0.08&rarr;0.32)</div></div>
      <div class="stat"><div class="num">p=0.54</div><div class="lbl">our proposed explainability metric: an honestly-reported null result</div></div>
    </div>
  </div>
</header>

<nav class="toc">
  <div class="wrap" style="display:flex; flex-wrap:wrap; gap:4px;">
    <a href="#abstract">Abstract</a>
    <a href="#gap">The gap</a>
    <a href="#data">Dataset</a>
    <a href="#method">Method</a>
    <a href="#results">Results</a>
    <a href="#perclass">Per-class</a>
    <a href="#leakage">Leakage study</a>
    <a href="#literature">vs. literature</a>
    <a href="#xai">Explainability</a>
    <a href="#discussion">Discussion</a>
    <a href="#repro">Reproduce it</a>
  </div>
</nav>

<main class="wrap">

<section id="abstract">
  <p class="eyebrow">Abstract</p>
  <div class="prose">
    <p>Multi-label ocular disease classification on ODIR-5K is well studied &mdash; but auditing that literature surfaced two under-scrutinized gaps rather than an opening for a third re-application of bilateral fusion plus Grad-CAM: <strong>unstated train/test split granularity</strong>, and <strong>purely qualitative explanation figures</strong>. We propose <strong>BiCA-XNet</strong>, a weight-shared dual-stream network with bidirectional Cross-Eye Attention and a novel <strong>Cross-Eye Attention Symmetry (CEAS)</strong> regularizer, evaluated under a leakage-audited, patient-level split with a controlled ablation across four class-imbalance losses. Bilateral fusion improves over a matched single-eye baseline by 5&ndash;6 ODIR-score points, and Cross-Eye Attention modestly outperforms naive concatenation &mdash; but the full proposed configuration does not exceed a plain-BCE ablation baseline on held-out test data despite leading throughout validation, a validation/test gap we report and analyze rather than obscure. A separate leakage-sensitivity experiment shows the common practice of splitting at the image rather than patient level inflates every metric by 3&ndash;9% with an <em>identical</em> model. We additionally apply deletion/insertion faithfulness testing and a proposed Bilateral Explanation Agreement diagnostic to our Grad-CAM++ explanations, surfacing a genuine methodological confound in adapting single-image faithfulness metrics to multi-input models, and a null result for our own diagnostic. We report these mixed and negative findings transparently, with full per-class and per-configuration numbers, believing that more useful to the field than another qualitative-only bilateral-CNN-plus-Grad-CAM paper.</p>
  </div>
</section>

<section id="gap">
  <p class="eyebrow">01 &middot; The gap we found</p>
  <h2>Two directions are already well-trodden</h2>
  <p class="lede">Bilateral (two-eye) fusion and qualitative Grad-CAM overlays each already have a substantial ODIR-5K literature. We went looking for what that literature was <em>not</em> checking.</p>
  <div class="prose">
    <p><strong>Evaluation-protocol opacity.</strong> Several papers report ODIR &ldquo;final scores&rdquo; well above 0.90 without stating whether a patient's two eyes can appear on both sides of the train/test split. Because two eyes of one person share genetics, systemic disease state, and often the same imaging session, a model can partly recognize the <em>patient</em> instead of the <em>disease</em> if this isn't controlled for.</p>
    <p><strong>Unevaluated explanations.</strong> Grad-CAM figures in prior ODIR-5K work are shown qualitatively, with no check that the highlighted region is actually causally responsible for the prediction rather than merely plausible-looking to a human reader.</p>
  </div>
  <div class="callout warn">
    <span class="callout-label">Measured, not assumed</span>
    <p>Under a naive image-level random split, <strong>44.7% of the 3,500 patients</strong> in ODIR-5K have their left and right eye assigned to different folds &mdash; a direct identity leak we quantified rather than took on faith (Fig. 5).</p>
  </div>
</section>

<section id="data">
  <p class="eyebrow">02 &middot; Dataset</p>
  <h2>3,500 patients, 8 classes, real imbalance</h2>
  <p class="lede">ODIR-5K's 8-class taxonomy (Normal, Diabetic retinopathy, Glaucoma, Cataract, AMD, Hypertensive retinopathy, Myopia, Other) is genuinely multi-label &mdash; 16.3% of patients carry two or three co-occurring diagnoses &mdash; and genuinely imbalanced: Normal outnumbers Hypertensive retinopathy roughly 11:1.</p>
  __FIG1__
  <div class="fig-grid">
    __FIG2__
    __FIG3__
  </div>
  __FIG4__
  __FIG5__
</section>

<section id="method">
  <p class="eyebrow">03 &middot; Method</p>
  <h2>BiCA-XNet: a Siamese backbone with Cross-Eye Attention</h2>
  <p class="lede">A single, weight-shared ResNet18 encodes both eyes. A bidirectional attention block lets each eye's representation be informed by the other &mdash; motivated by how strongly correlated bilateral conditions actually are in the label co-occurrence data above &mdash; and a novel regularizer pushes the two resulting attention relations toward mutual consistency.</p>

  <div class="diagram-card">
    <svg viewBox="0 0 960 360" xmlns="http://www.w3.org/2000/svg" role="img" aria-label="BiCA-XNet architecture diagram">
      <defs>
        <marker id="arrow" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto-start-reverse">
          <path d="M0,0 L10,5 L0,10 z" fill="var(--ink-faint)"></path>
        </marker>
      </defs>
      <style>
        .box { fill: var(--surface); stroke: var(--line); stroke-width: 1.3; }
        .box-accent { fill: var(--amber-tint); stroke: var(--amber); stroke-width: 1.3; }
        .box-teal { fill: var(--teal-tint); stroke: var(--teal); stroke-width: 1.3; }
        .lbl { font-family: 'IBM Plex Sans', sans-serif; font-size: 13px; fill: var(--ink); }
        .lbl-sm { font-family: 'IBM Plex Mono', monospace; font-size: 10.5px; fill: var(--ink-faint); }
        .edge { stroke: var(--ink-faint); stroke-width: 1.3; fill: none; marker-end: url(#arrow); }
        .edge-dash { stroke: var(--teal); stroke-width: 1.3; stroke-dasharray: 4 3; fill: none; marker-end: url(#arrow); }
      </style>

      <rect x="20" y="30" width="120" height="46" rx="6" class="box"></rect>
      <text x="80" y="58" text-anchor="middle" class="lbl">Left eye x_L</text>

      <rect x="20" y="284" width="120" height="46" rx="6" class="box"></rect>
      <text x="80" y="312" text-anchor="middle" class="lbl">Right eye x_R</text>

      <rect x="200" y="30" width="150" height="46" rx="6" class="box-teal"></rect>
      <text x="275" y="58" text-anchor="middle" class="lbl">ResNet18 &#966;</text>
      <rect x="200" y="284" width="150" height="46" rx="6" class="box-teal"></rect>
      <text x="275" y="312" text-anchor="middle" class="lbl">ResNet18 &#966;</text>
      <text x="275" y="170" text-anchor="middle" class="lbl-sm">shared weights (Siamese)</text>
      <path d="M 350 53 Q 380 170 350 307" class="edge-dash"></path>

      <path d="M140,53 H200" class="edge"></path>
      <path d="M140,307 H200" class="edge"></path>
      <path d="M350,53 H430" class="edge"></path>
      <path d="M350,307 H430" class="edge"></path>

      <rect x="430" y="120" width="190" height="120" rx="8" class="box-accent"></rect>
      <text x="525" y="148" text-anchor="middle" class="lbl" font-weight="600">Cross-Eye</text>
      <text x="525" y="166" text-anchor="middle" class="lbl" font-weight="600">Attention</text>
      <text x="525" y="190" text-anchor="middle" class="lbl-sm">L&#8594;R and R&#8594;L</text>
      <text x="525" y="204" text-anchor="middle" class="lbl-sm">multi-head, bidirectional</text>
      <text x="525" y="222" text-anchor="middle" class="lbl-sm">A_L&#8594;R , A_R&#8594;L</text>

      <rect x="470" y="10" width="220" height="34" rx="6" class="box"></rect>
      <text x="580" y="32" text-anchor="middle" class="lbl-sm">CEAS: 1&minus;cos(A_L&#8594;R, A_R&#8594;L&#7488;)</text>
      <path d="M545,120 Q560,60 570,44" class="edge-dash"></path>

      <path d="M620,180 H700" class="edge"></path>

      <rect x="700" y="140" width="120" height="80" rx="6" class="box"></rect>
      <text x="760" y="170" text-anchor="middle" class="lbl">Fusion</text>
      <text x="760" y="188" text-anchor="middle" class="lbl-sm">[a_L;a_R;g_L;g_R]</text>

      <path d="M820,180 H870" class="edge"></path>
      <rect x="870" y="150" width="70" height="60" rx="6" class="box-accent"></rect>
      <text x="905" y="176" text-anchor="middle" class="lbl-sm">MLP</text>
      <text x="905" y="192" text-anchor="middle" class="lbl-sm">head</text>

      <text x="905" y="240" text-anchor="middle" class="lbl" font-weight="600">8 logits</text>
      <path d="M905,210 V228" class="edge"></path>
    </svg>
    <p class="dg-cap">Both eyes pass through the <em>same</em> ResNet18 (Siamese &mdash; no doubled parameters). Cross-Eye Attention lets each eye's tokens attend to the other's; the resulting directional attention maps are pulled toward mutual consistency by the CEAS regularizer (dashed teal), a label-free structural signal absent from prior bilateral-fusion architectures we reviewed.</p>
  </div>

  <h3>Four losses, one architecture</h3>
  <div class="prose">
    <p>To isolate the effect of loss choice from architecture choice, four imbalance-handling losses were trained on the <em>identical</em> BiCA-XNet architecture: plain <strong>BCE</strong>; <strong>Focal loss</strong>; <strong>Class-Balanced Focal</strong> (re-weighting by inverse effective sample count &mdash; a "H"-positive patient is 1 of only 72 in training, versus roughly 2,300 easy negatives); and <strong>Asymmetric Loss</strong>, which decouples positive/negative focusing to down-weight the many easy negatives inherent to an 8-way sigmoid head.</p>
  </div>
</section>

<section id="results">
  <p class="eyebrow">04 &middot; Results</p>
  <h2>No single configuration wins everything</h2>
  <p class="lede">Bilateral fusion helps unambiguously. Which <em>loss</em> is "best" depends entirely on whether you care more about the frequent-class-dominated official metric or rare-class recall &mdash; and we report both rather than picking the flattering one.</p>

  <div class="table-wrap">
    <table>
      <caption><strong>Table 1</strong> &middot; architecture &amp; loss ablation, held-out patient-level test set</caption>
      <thead><tr><th>Model</th><th>Loss</th><th>ODIR&nbsp;score</th><th>Macro-F1 (tuned thr.)</th><th>mAP</th><th>Kappa</th></tr></thead>
      <tbody>
        <tr><td>Monocular (baseline)</td><td>BCE</td><td>0.586</td><td>0.511</td><td>0.506</td><td>0.410</td></tr>
        <tr><td>Bilateral Concat</td><td>BCE</td><td>0.636</td><td>0.573</td><td>0.585</td><td>0.474</td></tr>
        <tr><td>BiCA-XNet</td><td>BCE</td><td class="best">0.644</td><td>0.568</td><td class="best">0.583</td><td class="best">0.483</td></tr>
        <tr><td>BiCA-XNet</td><td>Focal</td><td>0.605</td><td>0.559</td><td>0.570</td><td>0.431</td></tr>
        <tr><td>BiCA-XNet</td><td>CB-Focal</td><td>0.561</td><td class="best">0.587</td><td>0.559</td><td>0.370</td></tr>
        <tr><td>BiCA-XNet</td><td>ASL</td><td>0.630</td><td>0.561</td><td>0.557</td><td>0.458</td></tr>
        <tr class="hl"><td>BiCA-XNet <em>(proposed)</em></td><td>ASL+CEAS</td><td>0.633</td><td>0.521</td><td>0.559</td><td>0.461</td></tr>
      </tbody>
    </table>
  </div>

  __FIG10__
  <div class="callout">
    <span class="callout-label">Read plainly</span>
    <p>Class-Balanced Focal roughly <strong>quadruples the rarest class's F1</strong> relative to the proposed loss (0.08 &rarr; 0.32) &mdash; at the cost of the lowest overall kappa in the ablation. Neither ranking is wrong; they answer different clinical questions.</p>
  </div>
  __FIG6__
</section>

<section id="perclass">
  <p class="eyebrow">05 &middot; Per-class behavior</p>
  <h2>Myopia is nearly solved. Hypertensive retinopathy is not.</h2>
  <p class="lede">Aggregate scores hide enormous per-class spread. Pathological myopia (AUC 0.992) and cataract (AUC 0.926) have strong, distinctive visual signatures. Hypertensive retinopathy &mdash; rare, diffuse, easily confused with early diabetic change &mdash; is caught in just 1 of 21 test-set cases at its tuned threshold.</p>
  <div class="fig-grid">
    __FIG7__
    __FIG8__
  </div>
  __FIG9__
  __FIG12__
</section>

<section id="leakage">
  <p class="eyebrow">06 &middot; The leakage-sensitivity experiment</p>
  <h2>Same model, same data, different split &mdash; different score</h2>
  <p class="lede">Training the <em>identical</em> architecture and loss under a naive image-level split instead of our patient-level protocol inflates every reported metric, with zero change to the model, optimizer, or training budget.</p>
  __FIG11__
  <div class="callout warn">
    <span class="callout-label">Why this matters</span>
    <p>This is a <strong>measured lower bound</strong>. We did not claim it explains the full gap to the highest self-reported literature numbers &mdash; but it demonstrates that protocol choice alone, isolated from every other factor, produces real, reproducible score inflation on this exact dataset.</p>
  </div>
</section>

<section id="literature">
  <p class="eyebrow">07 &middot; Comparison with prior work</p>
  <h2>A landscape view, not a leaderboard</h2>
  <div class="table-wrap">
    <table>
      <caption><strong>Table 2</strong> &middot; literature-reported numbers (0&ndash;100 scale) &mdash; protocols mostly unstated; not a like-for-like benchmark</caption>
      <thead><tr><th>Method</th><th>AUC</th><th>F1</th><th>Kappa</th><th>ODIR score</th><th>Split protocol</th></tr></thead>
      <tbody>
        <tr><td>Shallow CNN</td><td>80.5</td><td>85.0</td><td>&mdash;</td><td>&mdash;</td><td>unspecified</td></tr>
        <tr><td>Two-input VGG-16</td><td>84.9</td><td>85.6</td><td>&mdash;</td><td>&mdash;</td><td>unspecified</td></tr>
        <tr><td>ResNet-101</td><td>93.0</td><td>91.3</td><td>&mdash;</td><td>&mdash;</td><td>unspecified</td></tr>
        <tr><td>EfficientNet+ML-Decoder</td><td>94.0</td><td>92.5</td><td>69.0</td><td>85.2</td><td>3-fold CV, unspecified</td></tr>
        <tr><td>DKCNet (InceptionResNet)</td><td>96.1</td><td>94.3</td><td>81.0</td><td>90.5</td><td>unspecified</td></tr>
        <tr class="hl"><td>BiCA-XNet+ASL+CEAS <em>(ours)</em></td><td>88.2</td><td>55.6</td><td>46.1</td><td>63.3</td><td><strong>patient-level, leakage-audited</strong></td></tr>
      </tbody>
    </table>
  </div>
  <div class="prose">
    <p>Our AUC is competitive with the mid-tier literature entries; F1/kappa/ODIR-score sit well below every prior result we found. None of the nine compared results states its splitting granularity. We report ours under a fully specified, leakage-audited protocol as a more conservative but more trustworthy reference point &mdash; not as evidence that the architecture underperforms.</p>
  </div>
</section>

<section id="xai">
  <p class="eyebrow">08 &middot; Explainability, evaluated &mdash; not just shown</p>
  <h2>Grad-CAM++, checked for whether it's actually true</h2>
  <p class="lede">Every prior ODIR-5K paper we reviewed shows Grad-CAM as a picture and stops there. We additionally ask: does the highlighted region actually drive the prediction (deletion/insertion), and is bilateral attention consistency actually informative (a new metric, honestly reported when it wasn't)?</p>
  __FIG13__
  <div class="fig-grid">
    __FIG14__
    __FIG15__
  </div>
  <div class="callout">
    <span class="callout-label">Reported, not hidden</span>
    <p>We treat identifying these two open problems &mdash; a faithfulness-metric confound for multi-input models, and a bilateral consistency metric that doesn't yet discriminate correctness &mdash; as more valuable than tuning either until it looks better.</p>
  </div>
</section>

<section id="discussion">
  <p class="eyebrow">09 &middot; Discussion</p>
  <h2>What we'd flag before anyone builds on this</h2>
  <ul class="findings">
    <li><strong>Not the official test set.</strong> Our test split is a 20% patient-level partition of the 3,500 publicly labeled patients &mdash; not ODIR-2019's separate, server-evaluated 1,000-image set, whose ground truth was never released.</li>
    <li><strong>Small rare-class support.</strong> With 21 "H" patients in the test fold, one additional correct prediction moves recall by ~5 points.</li>
    <li><strong>Compute-constrained design.</strong> Every architecture/resolution choice was forced by training all 8 configurations on a single Apple Silicon machine with no discrete GPU &mdash; ResNet18 over EfficientNet-B0 after direct benchmarking (2&times; faster), 176px over 224px input. No larger-scale control was run.</li>
    <li><strong>CEAS weight set once, not swept.</strong> &lambda;=1 was chosen from the loss term's measured scale on synthetic attention maps, before and independent of any test result, then never re-tuned against the outcome.</li>
    <li><strong>The leakage control covers one configuration.</strong> We measured it for MonocularNet+BCE only; the effect could plausibly be larger for bilateral models with twice the correlated input pixels.</li>
  </ul>
</section>

<section id="repro">
  <p class="eyebrow">10 &middot; Reproduce it</p>
  <h2>Everything here comes from a real, runnable pipeline</h2>
  <div class="prose">
    <p>Full source (data prep, preprocessing, model/loss/training code, evaluation, explainability, and every figure script), the trained checkpoints, and the complete paper draft are in <code>odir_project/</code>. Nothing in this report is illustrative &mdash; every number traces back to a saved <code>results/*_test_metrics.json</code> from an actual training run, and <code>run_experiments.sh</code> reproduces all 8 configurations end to end.</p>
  </div>
</section>

</main>

<footer>
  <div class="wrap">
    <p>Built on the ODIR-5K dataset (Peking University "Intelligent Eye" challenge, 2019; Kaggle mirror <code>andrewmvd/ocular-disease-recognition-odir5k</code>). All experiments, figures, and numbers in this report were generated in this session &mdash; see <code>paper_draft.md</code> and <code>references.md</code> for the full text and literature citations.</p>
  </div>
</footer>
"""

replacements = {
    "__FIG1__": fig("fig1_class_distribution", 1, "Class distribution", "Per-class patient counts across the 3,500-patient labeled set. The rarest class (H) has 103 patients against Normal's 1,140 &mdash; an 11.1:1 imbalance ratio."),
    "__FIG2__": fig("fig2_cooccurrence_heatmap", 2, "Label co-occurrence", "Off-diagonal counts show real comorbidity &mdash; e.g. 303 patients share Diabetic retinopathy and “Other abnormalities.”", span="half"),
    "__FIG3__": fig("fig3_cardinality_demographics", 3, "Multi-label structure &amp; demographics", "586 of 3,500 patients (16.3%) carry 2&ndash;3 disease labels simultaneously.", span="half"),
    "__FIG4__": fig("fig4_sample_images", 4, "Preprocessing", "One example fundus image per class, raw (top) vs. our crop + CLAHE pipeline (bottom), which recovers vasculature and lesion contrast lost in the raw capture."),
    "__FIG5__": fig("fig5_leakage_audit", 5, "The leakage audit", "The concrete number motivating this paper's evaluation-protocol argument: under naive image-level splitting, 44.7% of patients have their two eyes separated across train/val/test."),
    "__FIG6__": fig("fig6_training_curves", 6, "Training dynamics", "Validation curves across all seven configurations. ASL and ASL+CEAS lead throughout validation, yet finish behind plain BCE on the independent test set &mdash; a validation/test gap discussed openly rather than hidden."),
    "__FIG7__": fig("fig7_roc_curves", 7, "Per-class ROC", "AUC ranges from 0.695 (Other) to 0.992 (Myopia).", span="half"),
    "__FIG8__": fig("fig8_pr_curves", 8, "Per-class Precision-Recall", "Plotted against class prevalence, the honest baseline under imbalance &mdash; not 0.5.", span="half"),
    "__FIG9__": fig("fig9_confusion_matrices", 9, "Confusion matrices", "At validation-tuned per-class thresholds. Hypertensive retinopathy: 20 of 21 true positives missed."),
    "__FIG10__": fig("fig10_ablation_bars", 10, "Ablation results", "The full seven-way comparison across four metrics. Plain BCE wins the official ODIR score; Class-Balanced Focal wins macro-F1 &mdash; a genuine trade-off, not a bug."),
    "__FIG11__": fig("fig11_leakage_sensitivity", 11, "Evaluation-protocol sensitivity", "ODIR score rises 0.586→0.615 (+4.9% relative) purely from letting a patient's two eyes land in different folds &mdash; the only variable changed."),
    "__FIG12__": fig("fig12_tsne_embeddings", 12, "Learned embedding space (t-SNE)", "Myopia forms a tight, fully separated cluster &mdash; the representational counterpart of its near-perfect classification. Normal/Diabetic/Other overlap heavily, consistent with their weaker per-class AUC."),
    "__FIG13__": fig("fig13_gradcam_panel", 13, "Grad-CAM++ explanations", "One example per class. Glaucoma attention concentrates on the optic disc &mdash; anatomically correct for cup-to-disc-ratio assessment. Cataract highlights a large contiguous opacity region."),
    "__FIG14__": fig("fig14_faithfulness", 14, "Deletion/insertion faithfulness", "Insertion AUC clearly favors the proposed model (0.71 vs. 0.49). Deletion AUC favors the monocular baseline for a structural reason explained in the paper: a bilateral model can stay confident from its untouched second eye.", span="half"),
    "__FIG15__": fig("fig15_bilateral_agreement", 15, "Bilateral Explanation Agreement", "Our own proposed metric, reported as a null result: no significant difference between correct and incorrect predictions (p=0.54) in its current raw form.", span="half"),
}

html_out = TEMPLATE
for token, value in replacements.items():
    html_out = html_out.replace(token, value)

with open(OUT, "w") as f:
    f.write(html_out)
print("wrote", OUT, len(html_out) / 1024 / 1024, "MB")
