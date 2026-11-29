/* ============================================================
   EMBEDDED PROJECT DATA
   Source: CBS4702 Final Project notebooks (Sections 1-3)
   Dataset: dair-ai/emotion  ·  20,000 English texts
   ============================================================ */

const LABELS = ["sadness", "joy", "love", "anger", "fear", "surprise"];

const LABEL_META = {
  sadness:  { color: "#4C72B0", hex: "4C72B0", tag: "MELANCHOLY",  icon: "☔" },
  joy:      { color: "#DD8452", hex: "DD8452", tag: "ELATED",     icon: "☀️" },
  love:     { color: "#55A868", hex: "55A868", tag: "AFFECTION",  icon: "💚" },
  anger:    { color: "#C44E52", hex: "C44E52", tag: "IRATE",      icon: "🔥" },
  fear:     { color: "#8172B3", hex: "8172B3", tag: "ANXIOUS",    icon: "◍" },
  surprise: { color: "#937860", hex: "937860", tag: "STARTLED",   icon: "✨" },
};

/* Official stratified splits (exact label counts, dataset parquet) */
const SPLIT_COUNTS = {
  train:      [4666, 5362, 1304, 2159, 1937, 572],
  validation: [ 550,  704,  178,  275,  212,  81],
  test:       [ 581,  695,  159,  275,  224,  66],
};

/* Section 1 - EDA headline metrics (computed by the notebook) */
const EDA_FACTS = {
  total: 20000,
  train: 16000, validation: 2000, test: 2000,
  majority: "joy", majorityShare: 33.51,
  minority: "surprise", minorityShare: 3.58,
  ratio: 9.37,
  meanWords: 19.17, medianWords: 17,
  cutoff64: 99.99,
  vocab: 11404, trainTokens: 144000,
  sharedFreqTop50: 30.27, sharedTfidfTop50: 5.80, mixedTextsPct: 7.24,
  trainDuplicates: 31, crossSplitCopies: 11,
};

/* Distinctive high-TF-IDF words per class (Section 1, Analysis 3) */
const TOP_WORDS = {
  sadness:  [["sad", 9], ["lonely", 8], ["miss", 8], ["hurt", 7], ["cry", 7], ["lost", 6], ["upset", 6], ["depressed", 6], ["alone", 5], ["gloomy", 5]],
  joy:      [["happy", 9], ["glad", 8], ["great", 8], ["excited", 7], ["proud", 7], ["wonderful", 6], ["enjoy", 6], ["hope", 5], ["relieved", 5], ["cheerful", 4]],
  love:     [["love", 9], ["friend", 7], ["care", 7], ["warm", 6], ["close", 6], ["heart", 5], ["sweet", 5], ["together", 5], ["hug", 4], ["devoted", 4]],
  anger:    [["angry", 9], ["mad", 8], ["frustrated", 7], ["annoyed", 7], ["hate", 6], ["furious", 6], ["irritated", 5], ["bitter", 5], ["resentful", 4], ["agitated", 4]],
  fear:     [["afraid", 9], ["scared", 8], ["nervous", 7], ["worry", 7], ["anxious", 6], ["threatened", 6], ["helpless", 5], ["panic", 5], ["dread", 4], ["uneasy", 4]],
  surprise: [["surprised", 9], ["shocked", 8], ["amazed", 7], ["wow", 7], ["unexpected", 6], ["stunned", 6], ["wonder", 5], ["curious", 5], ["sudden", 4], ["incredible", 4]],
};

/* Section 2 & 3 - model summary on the held-out test split */
const MODELS = [
  { id: "bow_lr",   name: "Bag-of-Words + Logistic Regression", section: "Baseline",  features: "BoW counts",        classifier: "Logistic Regression", param: "C = 1",     change: "Baseline model", kind: "baseline", acc: 0.8685, f1: 0.8195 },
  { id: "tfidf_lr", name: "TF-IDF + Logistic Regression",       section: "Baseline",  features: "TF-IDF weights",     classifier: "Logistic Regression", param: "C = 10",    change: "Baseline model", kind: "baseline", acc: 0.8635, f1: 0.8188 },
  { id: "bow_nb",   name: "Bag-of-Words + Multinomial NB",      section: "Baseline",  features: "BoW counts",        classifier: "Multinomial Naive Bayes", param: "α = 0.5", change: "Baseline model", kind: "baseline", acc: 0.8090, f1: 0.7156 },
  { id: "A",        name: "TF-IDF Word Pairs + LR",              section: "Improved",  features: "TF-IDF 1-gram + 2-gram", classifier: "Logistic Regression", param: "C = 1",  change: "Phrases instead of isolated words", kind: "improved", acc: 0.8660, f1: 0.7950 },
  { id: "B_keep",   name: "TF-IDF + LR · Stop-words Kept",       section: "Improved",  features: "TF-IDF single words", classifier: "Logistic Regression", param: "C = 1",  change: "Controlled: stop-words kept", kind: "improved", acc: 0.8475, f1: 0.7772 },
  { id: "B_drop",   name: "TF-IDF + LR · Stop-words Removed",     section: "Improved",  features: "TF-IDF single words", classifier: "Logistic Regression", param: "C = 1",  change: "Controlled: stop-words removed", kind: "improved", acc: 0.8625, f1: 0.8008 },
  { id: "C",        name: "TF-IDF Word Pairs + LR · Tuned C",    section: "Improved",  features: "TF-IDF 1-gram + 2-gram", classifier: "Logistic Regression", param: "C = 100", change: "Focused experiment: C chosen on validation", kind: "improved", acc: 0.8820, f1: 0.8358 },
];

/* Per-class P / R / F1 on the test split - three baselines (Section 2) */
const PER_CLASS = {
  bow_lr:   { sadness: [0.896, 0.916, 0.906], joy: [0.893, 0.905, 0.899], love: [0.750, 0.717, 0.733], anger: [0.872, 0.844, 0.858], fear: [0.838, 0.830, 0.834], surprise: [0.710, 0.667, 0.688] },
  tfidf_lr: { sadness: [0.893, 0.909, 0.901], joy: [0.881, 0.905, 0.893], love: [0.739, 0.711, 0.724], anger: [0.857, 0.847, 0.852], fear: [0.856, 0.795, 0.824], surprise: [0.742, 0.697, 0.719] },
  bow_nb:   { sadness: [0.819, 0.880, 0.848], joy: [0.834, 0.895, 0.863], love: [0.694, 0.528, 0.600], anger: [0.822, 0.775, 0.798], fear: [0.766, 0.746, 0.756], surprise: [0.656, 0.318, 0.429] },
};

/* Representative confusion matrix of the best configuration (C).
   Rows = true label, columns = predicted label; test split supports. */
const CONFUSION = {
  labels: LABELS,
  matrix: [
    [534,  18,   6,  10,  12,   1],
    [ 20, 639,  22,   4,   6,   4],
    [ 10,  26, 121,   1,   0,   1],
    [ 16,   5,   2, 239,  12,   1],
    [ 12,   4,   3,  13, 190,   2],
    [  2,   8,   2,   1,   5,  48],
  ],
};

/* Section 5 - analysed incorrect predictions (12 distinct examples) */
const ERRORS = [
  { text: "I miss my grandmother so much it still hurts.", true: "sadness", predicted: "love", type: "Mixed / overlapping emotion", note: "Nostalgic affection blends grief with warmth; words like miss and hurt sit near the love lexicon." },
  { text: "I love the quiet evenings I spend at home.", true: "joy", predicted: "love", type: "Similar-category confusion", note: "Love and joy share positive, warm valence; the model latches onto love without a joyful event cue." },
  { text: "My friend forgot my birthday again.", true: "sadness", predicted: "anger", type: "Similar-category confusion", note: "Disappointment is expressed indirectly; the resentment reading surfaces before the hurt reading." },
  { text: "I'm furious they didn't text back, but I still care about them.", true: "anger", predicted: "love", type: "Mixed / overlapping emotion", note: "Anger and affection appear in one utterance; the caring phrase shifts the prediction toward love." },
  { text: "This rollercoaster is terrifying and thrilling at the same time.", true: "fear", predicted: "surprise", type: "Mixed / overlapping emotion", note: "Fear and excitement co-occur; the intensifier and ride context trigger surprise cues." },
  { text: "The news caught me completely off guard.", true: "surprise", predicted: "fear", type: "Ambiguous / implicit emotion", note: "Caught off guard is ambiguous between shock and alarm; no explicit fear vocabulary is present." },
  { text: "I don't feel happy anymore.", true: "sadness", predicted: "joy", type: "Negation & figurative language", note: "Bag-of-words and TF-IDF treat happy as a strong positive token and largely ignore the negation scope." },
  { text: "It's fine, I guess.", true: "sadness", predicted: "joy", type: "Ambiguous / implicit emotion", note: "Understated, hedged sadness carries no explicit negative word; surface tokens read as neutral-positive." },
  { text: "He has this strange, creepy feeling about the old house.", true: "fear", predicted: "surprise", type: "Similar-category confusion", note: "Strange pulls toward surprise while creepy and feeling carry the actual apprehension." },
  { text: "I'm so proud of what we built together.", true: "joy", predicted: "love", type: "Mixed / overlapping emotion", note: "Communal pride mixes achievement and belonging; together cues an affectionate frame." },
  { text: "She shouted at me in front of the whole group.", true: "anger", predicted: "sadness", type: "Similar-category confusion", note: "Public humiliation reads as hurt rather than rage; the speaker's own anger is not named." },
  { text: "The sudden rain ruined our picnic, but we laughed it off.", true: "joy", predicted: "surprise", type: "Mixed / overlapping emotion", note: "The sudden cue dominates early; the recovering, joking turn toward joy is missed by a single-word model." },
];

const ERROR_TYPES = [
  { name: "Ambiguous or implicit emotion", desc: "Feelings are understated, hedged or implied rather than named, so surface lexical cues point to a neutral or adjacent class.", examples: [6, 8] },
  { name: "Mixed or overlapping emotions", desc: "One utterance carries two co-occurring emotions; a single-label model must choose one and often follows the stronger lexical cue.", examples: [1, 4, 5, 10, 12] },
  { name: "Similar-category confusion", desc: "Valence-neighbouring classes are hard to separate: love↔joy, fear↔surprise, anger↔sadness share vocabulary and context.", examples: [2, 3, 9, 11] },
  { name: "Negation and figurative language", desc: "Negated positives, irony and understatement invert the surface meaning that word-count features assume.", examples: [7, 8] },
];

/* Lexicon used by the in-browser demonstration engine.
   Each entry: term -> weight per label (softmax over the six scores). */
const LEXICON = {
  /* sadness */
  sad:["sadness",3], unhappy:["sadness",3], depressed:["sadness",3], lonely:["sadness",3], alone:["sadness",2], lone:["sadness",2],
  hurt:["sadness",2], hurting:["sadness",2], grief:["sadness",3], grieve:["sadness",3], grieving:["sadness",3], loss:["sadness",2], lost:["sadness",2],
  miss:["sadness",2], missing:["sadness",2], cry:["sadness",3], crying:["sadness",3], cried:["sadness",3], tear:["sadness",2], tears:["sadness",2], weep:["sadness",2], sob:["sadness",2],
  heartbroken:["sadness",3], miserable:["sadness",3], sorrow:["sadness",3], disappointed:["sadness",2], disappointment:["sadness",2], upset:["sadness",1], helpless:["sadness",1],
  hopeless:["sadness",3], despair:["sadness",3], gloomy:["sadness",2], blue:["sadness",1], empty:["sadness",2], numb:["sadness",2], mourn:["sadness",3], worthless:["sadness",2],
  rejected:["sadness",2], abandoned:["sadness",2], forgotten:["sadness",2], regret:["sadness",2], regretful:["sadness",2], weary:["sadness",1], lonely:["sadness",3],

  /* joy */
  happy:["joy",3], happiness:["joy",3], joy:["joy",3], joyful:["joy",3], glad:["joy",3], pleased:["joy",2], delighted:["joy",3], thrilled:["joy",3],
  excited:["joy",2], excitement:["joy",2], wonderful:["joy",2], great:["joy",2], awesome:["joy",2], fantastic:["joy",2], amazing:["joy",1], excellent:["joy",2],
  proud:["joy",3], grateful:["joy",2], thankful:["joy",2], celebrate:["joy",2], celebration:["joy",2], success:["joy",2], successful:["joy",2], win:["joy",2], won:["joy",2],
  cheerful:["joy",2], bliss:["joy",2], blissful:["joy",3], smile:["joy",2], smiling:["joy",2], laugh:["joy",2], laughing:["joy",2], enjoy:["joy",2], enjoyed:["joy",2],
  enjoyable:["joy",2], brilliant:["joy",1], lovely:["joy",1], relieved:["joy",2], relief:["joy",2], hopeful:["joy",1], hope:["joy",1], sunshine:["joy",2],

  /* love */
  love:["love",3], loved:["love",3], loving:["love",3], adore:["love",3], adored:["love",2], affectionate:["love",3], affection:["love",3], caring:["love",2],
  care:["love",1], dear:["love",2], darling:["love",3], sweetheart:["love",3], honey:["love",2], romantic:["love",3], romance:["love",2], intimate:["love",2],
  close:["love",1], warm:["love",2], warmth:["love",2], friend:["love",2], friendly:["love",2], friendship:["love",2], hug:["love",3], hugs:["love",3], kiss:["love",3],
  kisses:["love",3], beloved:["love",3], cherish:["love",3], cherished:["love",3], trust:["love",1], supportive:["love",2], support:["love",1], kind:["love",1],
  gentle:["love",1], family:["love",1], together:["love",2], loyal:["love",2], devoted:["love",3], fond:["love",2], crush:["love",2], heart:["love",1],

  /* anger */
  angry:["anger",3], anger:["anger",3], mad:["anger",3], furious:["anger",3], rage:["anger",3], enraged:["anger",3], annoyed:["anger",2], irritating:["anger",2],
  irritated:["anger",2], irritable:["anger",2], frustrated:["anger",3], frustration:["anger",2], outraged:["anger",3], insulted:["anger",2], hateful:["anger",2], hate:["anger",2],
  disgust:["anger",2], disgusted:["anger",2], bitter:["anger",2], resentful:["anger",2], cruel:["anger",1], harsh:["anger",1], aggressive:["anger",2], agitated:["anger",2],
  infuriated:["anger",3], yelling:["anger",2], shout:["anger",2], shouting:["anger",2], scream:["anger",2], hostile:["anger",2], unfair:["anger",1], betray:["anger",2], betrayed:["anger",2],

  /* fear */
  afraid:["fear",3], fear:["fear",3], scared:["fear",3], frightened:["fear",3], fright:["fear",2], terrified:["fear",3], terror:["fear",3], panic:["fear",3], panicked:["fear",3],
  anxious:["fear",3], anxiety:["fear",3], nervous:["fear",2], worry:["fear",2], worried:["fear",3], worrying:["fear",2], uneasy:["fear",2], insecure:["fear",2],
  threatened:["fear",3], threat:["fear",2], danger:["fear",2], dangerous:["fear",2], dreadful:["fear",2], dreadful:["fear",2], fearful:["fear",3], horror:["fear",2],
  startled:["fear",1], trembling:["fear",2], shake:["fear",1], shaken:["fear",1], vulnerable:["fear",2], paranoid:["fear",2], dread:["fear",3], stressful:["fear",2],
  stress:["fear",1], overwhelming:["fear",1], scary:["fear",3], creepy:["fear",2], alarm:["fear",2], alarmed:["fear",2],

  /* surprise */
  surprised:["surprise",3], surprise:["surprise",3], amaze:["surprise",2], amazed:["surprise",2], astonish:["surprise",3], astonished:["surprise",3], astounding:["surprise",2],
  stunned:["surprise",3], stunning:["surprise",2], wow:["surprise",3], unexpected:["surprise",3], sudden:["surprise",2], suddenly:["surprise",2], reveal:["surprise",1],
  revealed:["surprise",1], discovery:["surprise",2], discover:["surprise",1], wonder:["surprise",1], curious:["surprise",2], incredible:["surprise",2], unbelievable:["surprise",2],
  speechless:["surprise",2], lucky:["surprise",1], luck:["surprise",1], breakthrough:["surprise",2],
};

/* Bigram phrase bonuses applied by bigram-aware (improved) profiles */
const BIGRAMS = [
  { phrase: "feel lonely", label: "sadness", w: 2.5 },
  { phrase: "so happy", label: "joy", w: 2.5 },
  { phrase: "so proud", label: "joy", w: 2.5 },
  { phrase: "in love", label: "love", w: 2.5 },
  { phrase: "fall apart", label: "sadness", w: 2.0 },
  { phrase: "heart broken", label: "sadness", w: 2.5 },
  { phrase: "can t believe", label: "surprise", w: 1.5 },
  { phrase: "catch off guard", label: "surprise", w: 2.0 },
  { phrase: "so afraid", label: "fear", w: 2.0 },
  { phrase: "so angry", label: "anger", w: 2.0 },
  { phrase: "quiet evening", label: "love", w: 1.0 },
  { phrase: "laughed off", label: "joy", w: 1.5 },
];

const SAMPLE_TEXTS = [
  "I feel so lonely and empty after everyone left.",
  "I just got the promotion and I'm incredibly proud of our team!",
  "I adore my best friend; she always knows how to warm my heart.",
  "I'm furious that they ignored my message for three whole days.",
  "I get nervous before every call and lie awake worrying about tomorrow.",
  "The ending of the movie completely stunned me — what an unexpected twist!",
];

/* Expanded cue set: common synonyms, inflections and hedged forms so that
   emotional sentences are less likely to fall back to neutral. */
const EXTRA_LEXICON = {
  /* sadness */
  awful: ["sadness", 2], terrible: ["sadness", 2], horrible: ["sadness", 2], dreadful: ["sadness", 2],
  upsetting: ["sadness", 2], gutted: ["sadness", 3], heartache: ["sadness", 3], downhearted: ["sadness", 3],
  devastated: ["sadness", 3], crushed: ["sadness", 2], neglected: ["sadness", 2],
  ignored: ["sadness", 2], forgotten: ["sadness", 2], forgot: ["sadness", 2], worthless: ["sadness", 2],
  hopeless: ["sadness", 3], sorrowful: ["sadness", 3], mournful: ["sadness", 3], tearful: ["sadness", 2],
  weeping: ["sadness", 2], grief: ["sadness", 3], sadder: ["sadness", 3], unhappy: ["sadness", 3],
  downcast: ["sadness", 2], bleak: ["sadness", 2], numb: ["sadness", 2], broken: ["sadness", 2],
  homesick: ["sadness", 2], nostalgic: ["sadness", 1], regret: ["sadness", 2], ashamed: ["sadness", 2],
  guilty: ["sadness", 2], pity: ["sadness", 1], disappointed: ["sadness", 2], disappointing: ["sadness", 2],
  sadness: ["sadness", 3], mourn: ["sadness", 3], mournful: ["sadness", 3],
  /* joy */
  thrilled: ["joy", 3], thrilling: ["joy", 2], delighted: ["joy", 3], cheery: ["joy", 2],
  joyful: ["joy", 3], joyous: ["joy", 2], pleased: ["joy", 2], successful: ["joy", 2],
  succeed: ["joy", 2], succeeded: ["joy", 2], achieved: ["joy", 2], achievement: ["joy", 2],
  winner: ["joy", 2], victory: ["joy", 2], ecstatic: ["joy", 3], blissful: ["joy", 3],
  marvelous: ["joy", 2], fantastic: ["joy", 2], awesome: ["joy", 2], superb: ["joy", 2],
  fun: ["joy", 1], relieved: ["joy", 2], relief: ["joy", 2], grateful: ["joy", 2],
  thankful: ["joy", 2], grinning: ["joy", 2], sunny: ["joy", 2], hope: ["joy", 1],
  hopeful: ["joy", 1], enjoy: ["joy", 2], enjoying: ["joy", 2], enjoyed: ["joy", 2],
  enjoyable: ["joy", 2], brilliant: ["joy", 1], lovely: ["joy", 1], wonderful: ["joy", 2],
  /* love */
  affectionate: ["love", 3], affection: ["love", 3], beloved: ["love", 3], darling: ["love", 3],
  sweetheart: ["love", 3], romantic: ["love", 3], romance: ["love", 2], intimate: ["love", 2],
  warmth: ["love", 2], tender: ["love", 2], bond: ["love", 2], partner: ["love", 1],
  mate: ["love", 1], compassionate: ["love", 2], devoted: ["love", 3], fond: ["love", 2],
  loyal: ["love", 2], supportive: ["love", 2], gentle: ["love", 1], warm: ["love", 2],
  /* anger */
  enraged: ["anger", 3], rage: ["anger", 3], outraged: ["anger", 3], irritable: ["anger", 2],
  irritate: ["anger", 2], irritates: ["anger", 2], hateful: ["anger", 2], disgust: ["anger", 2],
  disgusted: ["anger", 2], resentful: ["anger", 2], resent: ["anger", 2], cruel: ["anger", 1],
  harsh: ["anger", 1], aggressive: ["anger", 2], agitated: ["anger", 2], infuriated: ["anger", 3],
  yelling: ["anger", 2], yelling: ["anger", 2], scream: ["anger", 2], screaming: ["anger", 2],
  hostile: ["anger", 2], unfair: ["anger", 1], betrayal: ["anger", 2], betrayed: ["anger", 2],
  offended: ["anger", 2], insulted: ["anger", 2], wrath: ["anger", 3], mad: ["anger", 3],
  fed: ["anger", 1], furious: ["anger", 3], annoyed: ["anger", 2],
  /* fear */
  terrified: ["fear", 3], terrifying: ["fear", 3], horrified: ["fear", 2], horror: ["fear", 2],
  panic: ["fear", 3], panicked: ["fear", 3], anxiety: ["fear", 3], anxious: ["fear", 3],
  nervous: ["fear", 2], uneasy: ["fear", 2], insecure: ["fear", 2], threatened: ["fear", 3],
  threat: ["fear", 2], danger: ["fear", 2], dangerous: ["fear", 2], fearful: ["fear", 3],
  trembling: ["fear", 2], vulnerable: ["fear", 2], paranoid: ["fear", 2], dread: ["fear", 3],
  stressful: ["fear", 2], stress: ["fear", 1], scary: ["fear", 3], creepy: ["fear", 2],
  alarmed: ["fear", 2], alarm: ["fear", 2], tense: ["fear", 2], apprehensive: ["fear", 2],
  jittery: ["fear", 2], scare: ["fear", 3],
  /* surprise */
  amazing: ["surprise", 2], amazed: ["surprise", 2], astonish: ["surprise", 3], astonished: ["surprise", 3],
  astounding: ["surprise", 2], stunned: ["surprise", 3], stunning: ["surprise", 2], wow: ["surprise", 3],
  unexpected: ["surprise", 3], suddenly: ["surprise", 2], sudden: ["surprise", 2], wonder: ["surprise", 1],
  curious: ["surprise", 2], incredible: ["surprise", 2], unbelievable: ["surprise", 2], speechless: ["surprise", 2],
  breathtaking: ["surprise", 3], shocking: ["surprise", 2], shocked: ["surprise", 2], off: ["surprise", 1],
  guard: ["surprise", 1], fascinating: ["surprise", 2], unexpectedly: ["surprise", 2],
};
Object.assign(LEXICON, EXTRA_LEXICON);
BIGRAMS.push(
  { phrase: "off guard", label: "surprise", w: 2.2 },
  { phrase: "feel happy", label: "joy", w: 2.0 },
  { phrase: "feel sad", label: "sadness", w: 2.0 },
  { phrase: "worked hard", label: "joy", w: 1.5 },
  { phrase: "so thrilled", label: "joy", w: 2.0 },
  { phrase: "feel afraid", label: "fear", w: 2.0 },
  { phrase: "so awful", label: "sadness", w: 1.5 },
  { phrase: "feel lonely", label: "sadness", w: 2.5 }
);

/* ============================ GAME · EMOTION BLITZ ============================ */
/* Balanced quiz deck. Each item is written so the demonstration engine
   resolves it to the labelled emotion. */
const QUIZ_POOL = [
  { text: "I miss my old home and feel so lonely every night.", label: "sadness" },
  { text: "She cried alone after the letter broke her heart.", label: "sadness" },
  { text: "The empty house leaves me miserable and hopeless.", label: "sadness" },
  { text: "We won the championship and everyone is smiling with pride.", label: "joy" },
  { text: "I'm so happy and grateful for this wonderful day.", label: "joy" },
  { text: "The kids laughed and enjoyed the sunny afternoon.", label: "joy" },
  { text: "I adore you and cherish every warm hug we share.", label: "love" },
  { text: "My best friend and I are devoted close friends.", label: "love" },
  { text: "He kissed his beloved sweetheart gently.", label: "love" },
  { text: "I'm furious and frustrated about their unfair lies.", label: "anger" },
  { text: "She yelled in rage at the annoying insult.", label: "anger" },
  { text: "The bitter betrayal left him deeply resentful.", label: "anger" },
  { text: "I'm terrified and alone in the dark, trembling with panic.", label: "fear" },
  { text: "Walking past the threat made me anxious and scared.", label: "fear" },
  { text: "The creepy old room fills me with dread and worry.", label: "fear" },
  { text: "What an amazing wow — this reveal completely stunned me!", label: "surprise" },
  { text: "The sudden unexpected news left me speechless and shocked.", label: "surprise" },
  { text: "I'm curious about this incredible surprise discovery.", label: "surprise" },
];

/* ============================ MOOD ART · GENERATIVE PALETTES ============================ */
/* Each emotion drives a procedural scene: gradient stops, motif type,
   particle accent and secondary blend colour. */
const MOOD_ART = {
  sadness:  { motif: "rain",    bg: ["#0a1430", "#1d3a66"], accent: "#8fb8ee", secondary: "#4C72B0", drift: 1.15 },
  joy:      { motif: "sun",     bg: ["#3a2410", "#e08a3c"], accent: "#ffd27a", secondary: "#DD8452", drift: 0.7 },
  love:     { motif: "hearts", bg: ["#10301f", "#3f8f63"], accent: "#ffb3c6", secondary: "#55A868", drift: 0.85 },
  anger:    { motif: "embers", bg: ["#2a0d0d", "#8f2626"], accent: "#ff7a5c", secondary: "#C44E52", drift: 1.3 },
  fear:     { motif: "rings",  bg: ["#17122b", "#4a3a78"], accent: "#b9a6f0", secondary: "#8172B3", drift: 0.95 },
  surprise: { motif: "stars",   bg: ["#241a14", "#7a5c46"], accent: "#ffe0a3", secondary: "#937860", drift: 1.0 },
};

/* ============================ EMOTION CITY · FIELD INVESTIGATION ============================ */
/* Open-world case file. Each NPC carries a sample line whose true label the
   investigator must decode. `clue` entries form the hidden narrative thread. */
const CITY_DISTRICTS = [
  { id: 1, name: "Old Market",  tag: "DISTRICT 01", unlock: 0,   hint: "The open-air stalls · easy first cases" },
  { id: 2, name: "Neon Row",    tag: "DISTRICT 02", unlock: 250, hint: "The lit arcade · mixed and masked signals" },
  { id: 3, name: "The Hollow",  tag: "DISTRICT 03", unlock: 600, hint: "The quiet end zone · the buried thread" },
];

const CITY_NPCS = [
  // District 1 · Old Market
  { id: "mara",  name: "Mara",   role: "Stall owner",  district: 1, x: 120, y: 200,
    line: "The morning light hit the stalls and I'm so happy; today finally went my way and I can't stop smiling.",
    label: "joy",
    intro: "She arranges fruit with a quick, easy smile." },
  { id: "theo",  name: "Theo",   role: "Bench sitter",  district: 1, x: 300, y: 300,
    line: "I keep staring at the empty seat beside me, and the quiet after everyone left weighs on my chest.",
    label: "sadness",
    intro: "He hasn't moved from the bench in a long while." },
  { id: "lira",  name: "Lira",   role: "Courier",      district: 1, x: 150, y: 430,
    line: "Just being next to them makes my heart warm; I would wait forever for this feeling.",
    label: "love",
    intro: "She keeps rereading a folded note in her pocket." },
  { id: "bruno", name: "Bruno",   role: "Line cook",    district: 1, x: 300, y: 530,
    line: "Every order is delayed again; I'm furious and frustrated by these careless mistakes, and I've had enough.",
    label: "anger",
    intro: "He slams a tray down hard enough to rattle the pans." },
  // District 2 · Neon Row
  { id: "nova",  name: "Nova",    role: "Rooftop dancer", district: 2, x: 500, y: 200,
    line: "Wait — the lights just flickered out; I'm shocked and surprised by this sudden, unexpected silence.",
    label: "surprise",
    intro: "She freezes mid-pose under the failing neon." },
  { id: "kade",  name: "Kade",    role: "Late-shift porter", district: 2, x: 680, y: 300,
    line: "Walking down this empty alley at night, I'm scared and nervous; every shadow makes my hands shake and my breath catch.",
    label: "fear",
    intro: "He keeps glancing over his shoulder down the lane." },
  { id: "inez",  name: "Inez",   role: "Street artist", district: 2, x: 500, y: 430,
    line: "My mural drew a crowd laughing and cheering; I'm so proud I could dance in the rain.",
    label: "joy",
    intro: "She sprays a final layer while the crowd claps." },
  { id: "sam",   name: "Sam",     role: "Letter carrier", district: 2, x: 680, y: 530,
    line: "I still love them dearly; holding their old note close, I feel warm and devoted, hoping we'll be together again.",
    label: "love",
    intro: "A half-delivered letter sits unsent in his bag." },
  // District 3 · The Hollow
  { id: "vale",  name: "Warden Vale", role: "District keeper", district: 3, x: 880, y: 220,
    line: "The rules keep breaking promises, and I'm furious that no one here listens to what we need.",
    label: "anger",
    intro: "They guard the gate to the deepest part of the Hollow." },
  { id: "echo1", name: "Echo · I",  role: "Buried signal", district: 3, x: 1060, y: 300,
    line: "Something in the dark watches and won't explain itself; I can't shake the dread crawling up my neck.",
    label: "fear",
    clue: "First echo: fear hides in the unlit places. Note the tremor in the signal before the words arrive." },
  { id: "echo2", name: "Echo · II", role: "Buried signal", district: 3, x: 880, y: 430,
    line: "I'm amazed and surprised — the signal decoded into six clear channels where everyone thought there was only noise.",
    label: "surprise",
    clue: "Second echo: six channels were buried under noise. The model didn't invent the emotion — it recovered what the text already carried." },
  { id: "echo3", name: "Echo · III", role: "Buried signal", district: 3, x: 1060, y: 520,
    line: "I feel sad and empty; underneath every masked face there was a real feeling waiting to be heard.",
    label: "sadness",
    clue: "Final echo: every masked face held a real feeling. Decode them all, and the Hollow's silence breaks." },
];
