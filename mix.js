// Mixed dictation: decide, word by word, whether a Bengali-script word Chrome heard is really an English word.
// 1. Known cases first (hand list, Bengali words that only sound English, letters English loans never use).
// 2. Spelling check: the word is how Google writes that English word in Bengali letters.
// 3. Sound check: the word sounds like a common English word (CMU pronouncing dictionary).
(function (root) {
  let D = null, protect = null;
  const CONS = {};
  for (const [chars, k] of [['কখ','K'],['গঘ','G'],['চছ','C'],['জঝয','J'],['টঠ','T'],['তথৎ','X'],['ডঢ','D'],['দধ','W'],['নণঞ','N'],['প','P'],['ফ','F'],
    ['ব','B'],['ভ','V'],['ম','M'],['র','R'],['ল','L'],['শষস','S'],['হ','H']]) for (const c of chars) CONS[c] = k;
  const IND_V = {'অ':'a','আ':'a','ই':'i','ঈ':'i','উ':'u','ঊ':'u','এ':'e','ও':'o','ঐ':'oi','ঔ':'ou','ঋ':'Ri'};
  const SIGN_V = {'া':'a','ি':'i','ী':'i','ু':'u','ূ':'u','ে':'e','ো':'o','ৈ':'oi','ৌ':'ou','ৃ':'Ri'};
  const VCLASS = {a:'ao', x:'aey', e:'ey', i:'ie', o:'ou', u:'uo', '*':'aeiouy', w:'ou', j:'ie'};
  const PRIMARY = {a:'a', x:'y', e:'e', i:'i', o:'o', u:'u'};
  const OPTIONAL = '*wj';
  // Letters and marks that English borrowings essentially never use in Bengali spelling
  const NATIVE_RE = /[ঘঝঢধঠখছঞঋৎঁণষঃঊূঐৈঔৌঈী]|(?<!্)য(?!়)|ড়/;
  // Shapes of Bengali grammar that English loans are not written in: -ের / -ে endings (English -er is ার, -y is ি),
  // verb endings right after a bare consonant (মারল, হারবে, করলাম), imperative -উন (মারুন)
  const NATIVE_SHAPE = /(ের|ে|[ক-হড়ঢ়য়](ল|লো|লাম|বো|ব|ছি|ছ)|ুন)$/;
  const NOUN_SUFFIXES = ['গুলোর','গুলোকে','গুলো','গুলি','টাকে','টার','টা','টিকে','টির','টি','কে','তে','ের','রা'];
  const SUFFIXES = ['গুলোর','গুলোকে','গুলো','গুলি','টাকে','টার','টাও','টাই','টা','টিকে','টির','টি','কে','তে','ের','এর','রা','ও','ই'];

  function bnUnits(w) {
    w = w.normalize('NFD').replace(/য়/g, '~').replace(/[ডঢ]়/g, 'র').normalize('NFC');
    const out = []; let i = 0; const n = w.length;
    while (i < n) {
      const c = w[i];
      if (CONS[c]) {
        out.push(CONS[c]); i++;
        if (w[i] === '্' && w[i + 1] === 'য') { i += 2; if (w[i] === 'া') { out.push('y'); i++; continue; } }
        if (w[i] === '্') { i++; continue; }
        if (SIGN_V[w[i]]) { out.push(...SIGN_V[w[i]]); i++; } else out.push('@');
      } else if ((c === 'অ' || c === 'এ') && w.slice(i + 1, i + 4) === '্যা') { out.push('y'); i += 4; }
      else if (IND_V[c]) { out.push(...IND_V[c]); i++; }
      else if (c === '~') { out.push('Y'); i++; if (SIGN_V[w[i]]) { out.push(...SIGN_V[w[i]]); i++; } }
      else if (c === 'ং' || c === 'ঙ') { out.push('Q'); i++; }
      else if (c === 'ঃ') { out.push('H'); i++; }
      else i++;
    }
    if (out[out.length - 1] === '@') out.pop();     // final inherent vowel is silent
    return out.join('');
  }
  const skel = u => u.replace(/[^A-Z]|Y/g, '').replace(/X/g, 'T').replace(/W/g, 'D');   // ত/দ share a slot with ট/ড for lookup

  // Best alignment score (bn vowels that hit the English vowel exactly), or -1 if the sounds do not line up
  function score(b, e) {
    const memo = new Map();
    const go = (i, j) => {
      if (i === b.length && j === e.length) return 0;
      const key = i * 64 + j; if (memo.has(key)) return memo.get(key);
      let best = -1;
      if (j < e.length && OPTIONAL.includes(e[j])) best = Math.max(best, go(i, j + 1));
      if (i < b.length && (b[i] === '@' || b[i] === 'Y')) best = Math.max(best, go(i + 1, j));
      if (i < b.length && j < e.length) {
        const x = b[i], y = e[j]; let ok = false, gain = 0;
        if (x === '@') ok = y === 'a' || y === '*' || y === 'o';
        else if (x === 'Y') ok = y === 'j' || y === 'w';
        else if (x >= 'a' && x <= 'z') { ok = !!VCLASS[y] && VCLASS[y].includes(x); gain = PRIMARY[y] === x ? 1 : 0; }
        else ok = x === y || (y === 'Z' && (x === 'J' || x === 'S')) || (x === 'Q' && y === 'N')
          || (x === 'T' && y === 'X') || (x === 'D' && y === 'W');   // English t/d are written ট/ড, never ত/দ
        if (ok) { const r = go(i + 1, j + 1); if (r >= 0) best = Math.max(best, r + gain); }
      }
      memo.set(key, best); return best;
    };
    return go(0, 0);
  }

  function known(b) {                                // exact hits: hand list, or Google's spelling of an English word
    if (D.hand[b]) return D.hand[b];
    if (protect.has(b) || NATIVE_RE.test(b.normalize('NFD'))) return null;
    return D.spell[b] || null;
  }
  function sounds(b) {                               // sound-alike of a common English word
    if (protect.has(b) || NATIVE_RE.test(b.normalize('NFD'))) return null;
    const u = bnUnits(b), sk = skel(u);
    if (sk.length < 3) return null;                  // short words need the spelling check
    if (NATIVE_SHAPE.test(b) || (u.match(/@/g) || []).length >= 2) return null;
    const list = D.idx[sk]; if (!list) return null;
    let best = null, bestScore = -1;
    for (const ent of list.split(' ')) {             // listed most common first
      const k = ent.indexOf(':'), w = ent.slice(0, k), s = score(u, ent.slice(k + 1));
      // if we know how Google spells this English word, the heard word must be (almost) that spelling
      if (s > bestScore && (!rev.has(w) || rev.get(w).some(v => near(v, b)))) { bestScore = s; best = w; }
    }
    return best;
  }

  // "অফিসের" = office + ের: English stem, Bengali ending. Only for stems with 2+ consonants, so আমরা / রাতে stay Bengali.
  function split(b, how, list = SUFFIXES) {
    for (const s of list) {
      if (!b.endsWith(s)) continue;
      const st = b.slice(0, -s.length);
      if (skel(bnUnits(st)).length < 2) continue;
      if (s === 'তে' && !/[\u09be-\u09cc]$/.test(st)) continue;
      const w = how(st);
      if (w) return w + (s === 'ের' ? 'এর' : s);
    }
    return null;
  }
  function splitE(b) {                               // কম্পিউটারে = computer + এ (exact hits only: this ending is too common)
    if (!b.endsWith('ে')) return null;
    const st = b.slice(0, -1);
    if (/[তলবছ]$/.test(st)) return null;            // verb forms: বলতে, করলে, যাবে, আছে
    const w = skel(bnUnits(st)).length >= 2 && known(st);
    return w ? w + 'এ' : null;
  }
  function decide(word) {
    const b = word.normalize('NFC');
    if (protect.has(b)) return null;
    if (b.endsWith('ের')) { const w = split(b, known) || split(b, sounds, NOUN_SUFFIXES); if (w) return w; }   // প্রজেক্টের = project + এর, not "projector"
    const k = known(b); if (k) return k;
    const a1 = split(b, known), a2 = splitE(b);
    if (a1 || a2) return !a2 ? a1 : !a1 ? a2 : (a2.length - 1 >= a1.replace(/[\u0980-\u09ff]+$/, '').length ? a2 : a1);
    return sounds(b) || split(b, sounds, NOUN_SUFFIXES);
  }

  // Replace each Bengali-script word that is really English; keep punctuation and spacing
  function fix(text) {
    if (!D || !text) return text;
    return text.split(/(\s+)/).map(tok => {
      const m = /^([^ঀ-৿]*)([ঀ-৿]+)([^ঀ-৿]*)$/.exec(tok);
      const w = m && decide(m[2]);
      return w ? m[1] + w + m[3] : tok;
    }).join('');
  }

  let rev = null, native = null;                                    // English word -> its usual Bengali spellings
  function load(data) {
    D = data; protect = new Set(data.protect); native = new Set(data.native || []); rev = new Map();
    for (const [b, w] of Object.entries(data.spell)) { if (!rev.has(w)) rev.set(w, []); rev.get(w).push(b); }
  }
  function near(a, b) {                              // edit distance <= 1
    if (Math.abs(a.length - b.length) > 1) return false;
    let i = 0, j = 0, d = 0;
    while (i < a.length && j < b.length) {
      if (a[i] === b[j]) { i++; j++; continue; }
      if (++d > 1) return false;
      if (a.length > b.length) i++; else if (b.length > a.length) j++; else { i++; j++; }
    }
    return d + (a.length - i) + (b.length - j) <= 1;
  }
  root.Mix = { load, fix, decide, bnUnits, ready: () => !!D, isNative: w => !!native && native.has(w.normalize('NFC')) };
})(typeof window !== 'undefined' ? window : globalThis);
