// AI fixer for the mixed mic: after each sentence Chrome hears, ask Gemini (free tier, your own key) which words
// were really English and how they are spelled. The key stays in this browser (localStorage) and goes only to Google.
(function (root) {
  const KEY = 'benglish-gemini-key';
  const MODELS = ['gemini-flash-lite-latest', 'gemini-3.5-flash-lite', 'gemini-flash-latest'];
  let model = 0;
  const BN = /[ঀ-৿]/, LATIN = /[A-Za-z]/;

  const PROMPT = `You fix speech-recognition output for a Bengali speaker who mixes English into Bengali speech.
The recognizer wrote everything in Bengali script, so English words came out as Bengali-letter transliterations
(for example অপশন = option, বাট = but, এক্স্যাক্টলি = exactly, সাবস্ট = supposed, এম = am, বি = be, উইল = will).
You get WORDS, a JSON array, and CONTEXT, the text just before it.
For each word, in order:
- if the speaker said it in English: give the correct English spelling in Latin letters;
- if it is a Bengali word: give it back exactly unchanged;
- if it is an English word with a Bengali ending attached (অফিসের, প্ল্যানটা): English word + the Bengali ending (officeএর, planটা);
- if it is already in Latin letters: keep it (fix only its spelling).
Never translate Bengali into English. Return exactly one item per input word: same count, same order, no merging, splitting, adding or removing.`;

  const hasKey = () => !!localStorage.getItem(KEY);
  const setKey = k => k ? localStorage.setItem(KEY, k.trim()) : localStorage.removeItem(KEY);

  // Consonant outline in coarse sound classes, so "সাবস্ট" ~ "supposed" passes but a translation (আমি -> I, ভালো -> good) does not
  const COARSE = { B: 'P', P: 'P', V: 'P', F: 'P', K: 'K', G: 'K', Q: 'K', C: 'C', J: 'C', T: 'T', D: 'T', X: 'T', W: 'T', S: 'S', Z: 'S' };
  const coarse = s => [...s].map(c => COARSE[c] || c).join('');
  const bnOutline = w => coarse(root.Mix.bnUnits(w).replace(/[^A-Z]|Y/g, ''));
  function enOutline(w) {
    w = w.toLowerCase().replace(/[^a-z]/g, '').replace(/tch|ch/g, 'C').replace(/sh/g, 'S').replace(/th/g, 'T').replace(/ph/g, 'F')
      .replace(/wh/g, 'H').replace(/ck|qu|q/g, 'K').replace(/x/g, 'KS').replace(/ng/g, 'Q').replace(/c(?=[eiy])/g, 'S').replace(/c/g, 'K')
      .replace(/g(?=[eiy])/g, 'J').replace(/([a-z])\1/g, '$1');
    return coarse(w.replace(/[aeiouwy]/g, '').toUpperCase());
  }
  function dist(a, b) {
    const d = Array.from({ length: a.length + 1 }, (_, i) => [i]);
    for (let j = 1; j <= b.length; j++) d[0][j] = j;
    for (let i = 1; i <= a.length; i++) for (let j = 1; j <= b.length; j++)
      d[i][j] = Math.min(d[i - 1][j] + 1, d[i][j - 1] + 1, d[i - 1][j - 1] + (a[i - 1] === b[j - 1] ? 0 : 1));
    return d[a.length][b.length];
  }
  function soundsAlike(bn, en) {
    const core = bn.replace(/(গুলো|গুলি|টার|টা|টি|কে|তে|ের|এর|রা|ে)$/, '');      // ignore a Bengali ending
    const latin = en.replace(/[\u0980-\u09FF]+$/, '');
    if (!root.Mix) return true;
    const outlines = [bnOutline(bn), bnOutline(core)], e = enOutline(latin);
    return outlines.some(b => { const d = dist(b, e);
      return d === 0 || (b.length > 0 && e.length > 0 && d <= Math.max(1, Math.floor(Math.max(b.length, e.length) / 2))); });
  }

  // Per word: keep the AI's choice only if it changed nothing but the script of a word it judged English,
  // and the English word sounds like what was heard. Rejected words come back as null (keep ours).
  function valid(input, out) {
    if (!Array.isArray(out) || out.length !== input.length) return null;
    return out.map((o, i) => {
      const w = input[i];
      if (typeof o !== 'string' || !o || /\s/.test(o)) return null;
      if (o === w) return null;                                                      // unchanged: keep our own guess
      if (LATIN.test(w)) return LATIN.test(o) && !BN.test(o) ? o : null;            // a Latin word stays Latin
      if (root.Mix && root.Mix.isNative(w)) return null;                             // common Bengali word: never
      return BN.test(w) && LATIN.test(o) && soundsAlike(w, o) ? o : null;
    });
  }

  async function fix(words, context) {
    const key = localStorage.getItem(KEY);
    if (!key || !words.length || !words.some(w => BN.test(w))) return null;
    const body = {
      systemInstruction: { parts: [{ text: PROMPT }] },
      contents: [{ role: 'user', parts: [{ text: 'CONTEXT: ' + (context || '(none)') + '\nWORDS: ' + JSON.stringify(words) }] }],
      generationConfig: { temperature: 0, responseMimeType: 'application/json',
        responseSchema: { type: 'ARRAY', items: { type: 'STRING' } } },
    };
    for (; model < MODELS.length; model++) {
      const res = await fetch(`https://generativelanguage.googleapis.com/v1beta/models/${MODELS[model]}:generateContent`, {
        method: 'POST', headers: { 'content-type': 'application/json', 'x-goog-api-key': key }, body: JSON.stringify(body) });
      if (res.status === 404) continue;                                   // model name retired: try the next one
      if (!res.ok) { const e = new Error('AI fix ' + res.status); e.status = res.status; throw e; }
      const data = await res.json();
      const text = data?.candidates?.[0]?.content?.parts?.map(p => p.text || '').join('') || '';
      let out; try { out = JSON.parse(text); } catch (_) { return null; }
      return valid(words, out);
    }
    throw new Error('AI fix: no model available');
  }

  root.AIFix = { hasKey, setKey, fix, valid };
})(typeof window !== 'undefined' ? window : globalThis);
