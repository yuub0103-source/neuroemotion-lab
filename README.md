# NEUROEMOTION · Emotion Classification Lab

**CBS4702 Final Project — Interactive Web Application**

A fully English, self-contained web console that classifies short English texts into six
emotion channels — **sadness, joy, love, anger, fear, surprise** — and walks through the full
project lifecycle: dataset exploration, baseline vs. improved model comparison, error analysis,
single- and batch inference, a generative mood poster, two interactive games, and an open-world
field simulation that reuses the in-browser inference engine.

## Live deployment

- GitHub Pages: <https://yuub0103-source.github.io/neuroemotion-lab/>
- Surge mirror: <https://neuroemotion-lab.surge.sh/>
- Source repository: <https://github.com/yuub0103-source/neuroemotion-lab>

---

## 1. What the application does

| Page | Function |
|------|----------|
| **Dashboard** | Project overview, dataset headline statistics, six emotion channels, quick links. |
| **Single Analyzer** | Type one sentence, pick a model configuration, inspect per-channel probabilities and a five-step pre-processing trace (raw → tokens → top cues). |
| **Batch Analyzer** | Paste many sentences (one per line) or upload a **CSV / TXT / XLSX** file; score all sentences at once, summarise the emotion distribution, filter by channel, and download a CSV report. |
| **Data Explorer** | Class distribution by split, text-length profile, distinctive high-weight words per class, vocabulary overlap and duplicate counts. |
| **Model Lab** | Three baselines and four improved configurations on the held-out test split: test accuracy, macro-F1, per-class F1, and the stop-word kept-vs-removed controlled experiment. |
| **Error Analysis** | Confusion matrix for the best configuration, recurring error types, and twelve inspected misclassified examples grouped by cause. |
| **Mood Canvas** | Generates a one-of-a-kind procedural scene from a sentence and its predicted emotion; the sentence, label, confidence and seed are rendered onto the poster; save as PNG. |
| **Emotion City · The Decoder** | Open-world field simulation: walk the block, approach residents, run the classifier on their lines, submit your call, earn decode points to unlock deeper districts, collect three echo clues and recover the hidden narrative. |
| **Emotion Blitz** | Ten-round reaction quiz with timer, combo multiplier, particle bursts, a jump-scare on a miss, and a persistent personal best. |
| **Methods** | Pre-processing pipeline, model configurations, and the evaluation/reproducibility protocol. |

Additional features: a WebAudio generative music sequencer that adapts to the predicted emotion
(toggle in the sidebar), Matrix-style boot loader, and persistent local progress for the games.

## 2. Dataset and models

- **Dataset:** `dair-ai/emotion`, **20,000** annotated English texts.
- **Official split:** 16,000 train / 2,000 validation / 2,000 test.
- **Six labels:** sadness, joy, love, anger, fear, surprise.
- **Configurations:** 3 baselines (BoW + LR, TF-IDF + LR, BoW + Multinomial NB) and 4 improved
  variants (TF-IDF word pairs + LR; stop-words kept; stop-words removed; tuned regularisation C).
- **Best model (Config C):** TF-IDF 1-gram + 2-gram + Logistic Regression, C = 100 —
  **test accuracy 0.8820**, **macro-F1 0.8358**.

All benchmark numbers shown in the UI are the real results computed by the training notebooks
(`notebooks/`). The in-browser engine is a lightweight demonstration classifier that mirrors the
Section 1 pre-processing pipeline; it is not the trained notebook model.

### Model artifacts

| File | Contents |
|------|----------|
| `artifacts/model-metrics.json` | Dataset splits, EDA headline facts, top-weighted words per class, and all seven model configurations with accuracy / macro-F1 / per-class metrics. |
| `artifacts/lexicon.json` | Six label definitions and colours, the cue-word lexicon (291 entries) and bigram phrase bonuses used by the in-browser engine. |

## 3. Project structure

```
submission/
├── README.md                     ← this file
├── src/                          ← application source code (vanilla HTML / CSS / JS)
│   ├── index.html                 ← page skeleton and DOM
│   ├── styles.css                 ← dark-tech theme, layout, animations
│   ├── data.js                    ← embedded dataset facts, metrics, lexicon, city data
│   ├── app.js                     ← inference engine, routing, pages, games, city engine
│   └── build.py                   ← inline CSS/JS/data into one standalone dist/index.html
├── dist/
│   └── index.html                 ← built single-file application (no build step needed to run)
├── artifacts/
│   ├── model-metrics.json         ← dataset + model benchmark results
│   └── lexicon.json                ← label metadata, cue lexicon, bigrams
├── notebooks/                     ← training / analysis Colab notebooks (Sections 1–3)
│   ├── Mon_GrpPj_Section1_Colab.ipynb
│   ├── Mon_GrpPj_Section2_Colab.ipynb
│   └── Mon_GrpPj_Section3_Colab.ipynb
├── screenshots/                   ← screen captures of every main function
└── demo/
    ├── DEMO_SCRIPT.md             ← timed walkthrough / narration plan
    └── video/
        └── demo-emotion-lab.mp4   ← screen-recorded demonstration (~32 s, under 3 minutes)
```

## 4. Requirements

- **Runtime:** any modern browser (Chrome, Edge, Firefox, Safari).
- **Dependencies:** none for the core application. It is plain HTML, CSS and JavaScript — no
  framework, no build tool, no package manager.
- **Optional:** Python 3 (only if you prefer to serve the files over HTTP instead of opening the
  file directly).
- **Internet connection:** required only to load the small SheetJS parser used for **XLSX** uploads.
  CSV and TXT uploads, the analyzer, the poster, the games and the music work fully offline.

## 5. Install and run locally

### Option A — open the built file (fastest)

Open `dist/index.html` directly in a browser. Everything — styles, scripts and embedded data —
is already in this one file.

### Option B — run the source over a local web server

```bash
# from the submission/src directory
cd src
python3 -m http.server 8000
# then open http://localhost:8000 in your browser
```

### Option C — rebuild the standalone single file (optional)

The source is split into `index.html`, `styles.css`, `data.js` and `app.js`. To inline them into a
single distributable HTML file:

```bash
cd src
python3 build.py
# output: dist/index.html (created in the current directory)
```

No `npm install` or `pip install` step is required for the web application.

## 6. Screenshots

| # | Page | Capture |
|---|------|---------|
| 1 | Dashboard | `screenshots/01-dashboard.png` |
| 2 | Single Analyzer | `screenshots/02-analyze.png` |
| 3 | Batch Analyzer | `screenshots/03-batch.png` |
| 4 | Data Explorer | `screenshots/04-explore.png` |
| 5 | Model Lab | `screenshots/05-models.png` |
| 6 | Error Analysis | `screenshots/06-errors.png` |
| 7 | Mood Canvas | `screenshots/07-poster.png` |
| 8 | Emotion City · map | `screenshots/08-city.png` |
| 9 | Emotion City · resident panel | `screenshots/09-city-panel.png` |
| 10 | Emotion Blitz · intro | `screenshots/10-game-intro.png` |
| 11 | Emotion Blitz · round | `screenshots/11-game-round.png` |
| 12 | Methods | `screenshots/12-about.png` |

## 7. Demonstration video

A short screen-recorded demonstration is included at
`demo/video/demo-emotion-lab.mp4` (≈ 32 seconds, well within the 3-minute limit). It tours the
dashboard, single inference, batch analysis, data explorer, model lab, error analysis, mood
canvas, Emotion City and Emotion Blitz. The timed narration plan is in `demo/DEMO_SCRIPT.md`.

## 8. Technology notes

- **Front-end:** vanilla HTML5, CSS3 (custom properties, flex/grid, transitions, canvas),
  ES6 JavaScript.
- **Audio:** Web Audio API generative sequencer — chord pads, bass, arpeggio, lead, drum kit and
  delay feedback, profiled per emotion.
- **Graphics:** 2D Canvas for the boot loader, mood poster, city map and particle bursts.
- **File parsing:** SheetJS (CDN) for `.xlsx`; built-in parser for `.csv` / `.txt`.
- **Persistence:** `localStorage` for game best scores and Emotion City progress.

## 9. Notes and limitations

- The on-screen benchmark metrics (accuracy, F1, confusion matrix) come from the training
  notebooks; the browser-side demo engine reproduces the pre-processing and cue-matching logic for
  live interaction rather than re-running the trained classifiers in JavaScript.
- The DistilBERT fine-tuned configuration described in the Methods page was trained in a GPU
  environment and is not bundled into the browser build.
- Surge is a free mirror; the primary permanent deployment is the GitHub Pages site above.
