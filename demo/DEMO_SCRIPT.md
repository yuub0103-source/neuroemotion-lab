# Demonstration Plan — NEUROEMOTION Lab

**Length target:** under 3 minutes. The pre-recorded tour in `video/demo-emotion-lab.mp4` runs
about 32 seconds; the table below gives a recommended narration and timing for a live showcase.

| Time | Section | What to show | Narration cue |
|------|---------|--------------|---------------|
| 0:00 – 0:03 | Boot / Dashboard | Wait for the Matrix boot loader, then land on the dashboard. | "This is the NEUROEMOTION console for our emotion-classification project. It handles 20,000 English texts across six emotion channels." |
| 0:03 – 0:07 | Single Analyzer | Type a nervous/worried sentence, run inference, point to the top channel, probability bars and pre-processing trace. | "One sentence goes through the same five-step pre-processing as the trained models; the engine returns a probability for every channel and highlights the cue tokens." |
| 0:07 – 0:12 | Batch Analyzer | Paste six varied sentences (or upload a CSV/TXT/XLSX), run "Analyze all", show the distribution bars and the per-sentence table. | "For bulk inference we score a whole corpus at once, summarise the dominant channel and mean confidence, filter by emotion, and export a CSV report." |
| 0:12 – 0:15 | Data Explorer | Scroll through class distribution, length histogram, distinctive words, overlap/duplicate stats. | "This section covers our Section 1 EDA: class imbalance, text-length profile and the words that most distinguish each class." |
| 0:15 – 0:18 | Model Lab | Highlight the seven configurations, best Config C row, per-class F1 bars, stop-word experiment. | "We compared three baselines against four improved variants; the tuned TF-IDF word-pair logistic regression reaches 88.2% test accuracy and 0.836 macro-F1." |
| 0:18 – 0:21 | Error Analysis | Show the confusion matrix, recurring error types, and a couple of misclassified example cards. | "Where the best model still fails, confusions concentrate between valence-neighbouring classes — love/joy, fear/surprise, anger/sadness — plus negation and mixed emotions." |
| 0:21 – 0:25 | Mood Canvas | Generate a poster from an amazed/surprised sentence; point to the rendered sentence, label, confidence and seed. | "The predicted emotion drives a procedural scene; the wording seeds the composition, and the result can be saved as a PNG." |
| 0:25 – 0:29 | Emotion City | Walk to a resident, open the panel, run the classifier, show the six-channel readout and the six call options; mention decode points and unlocked districts. | "In this open-world simulation we act as emotion investigators: sample a resident's line, let the model score it, then confirm or override the call to unlock deeper districts and the hidden echo narrative." |
| 0:29 – 0:32 | Emotion Blitz | Start a mission, show the timer, combo and six options; note the jump-scare on a miss. | "The Blitz quiz tests quick recognition under time pressure, with a combo multiplier and a persistent personal best." |
| 0:32 – 0:34 | Methods | Open the pipeline and evaluation protocol. | "Finally, the Methods page documents the fixed pre-processing order, every configuration, and the fair evaluation protocol: vocabulary and IDF learned on train only, the test split scored once." |

## Recording checklist

- [ ] Browser window maximised; sidebar fully visible.
- [ ] Sound toggle on for the ambient generative music (optional).
- [ ] Batch run completes before panning to the results table.
- [ ] In Emotion City, click "Run classifier" before choosing an emotion.
- [ ] Recording ends on the Methods page; total length stays under 3:00.
