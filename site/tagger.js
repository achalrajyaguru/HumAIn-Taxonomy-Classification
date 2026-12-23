// Runs the exported tagger in the browser (or in node for tests).
// Mirrors tagger/text.py and scikit-learn's TfidfVectorizer + logistic
// regression step by step, so predictions match the Python model.
;(function (root, factory) {
  if (typeof module === 'object' && module.exports) module.exports = factory(require('./vendor/snowball-english.js'))
  else root.Tagger = factory(root.snowballEnglish)
})(typeof self !== 'undefined' ? self : this, function (snowball) {
  'use strict'

  const CODE = /<pre[^>]*>[\s\S]*?<\/pre>|<code>[\s\S]*?<\/code>/gi
  const TAGS = /<[^>]+>/g
  const TOKEN = /[a-z][a-z0-9+#]*/g
  // shortcut: only the common HTML entities are decoded (Python decodes all of them); pasted questions are plain text anyway.
  const ENTITIES = { amp: '&', lt: '<', gt: '>', quot: '"', apos: "'", nbsp: ' ' }
  const unescape = (s) =>
    s.replace(/&(#x[0-9a-f]+|#\d+|[a-z]+);/gi, (m, e) => {
      if (e[0] === '#') return String.fromCodePoint(e[1] === 'x' || e[1] === 'X' ? parseInt(e.slice(2), 16) : parseInt(e.slice(1), 10))
      return ENTITIES[e.toLowerCase()] ?? m
    })

  function create(model) {
    const stop = new Set(model.stop_words)
    const keepShort = new Set(model.keep_short)
    const index = new Map(model.vocab.map((term, i) => [term, i]))
    const cache = new Map()
    const stem = (w) => {
      let s = cache.get(w)
      if (s === undefined) cache.set(w, (s = snowball.stem(w)))
      return s
    }
    // Per-term weights for each tag, so explaining a prediction is cheap.
    const weights = model.weights.map((pairs) => new Map(pairs))

    function tokens(textIn) {
      const t = unescape(String(textIn || '').replace(CODE, ' ').replace(TAGS, ' ')).toLowerCase()
      const out = []
      for (const w of t.match(TOKEN) || []) {
        if (stop.has(w) || (w.length === 1 && !keepShort.has(w))) continue
        out.push(stem(w))
      }
      return out
    }

    // TF-IDF vector as Map<featureIndex, value>: sublinear tf, idf, l2 norm.
    function vectorize(title, body) {
      const t = tokens(title)
      const toks = []
      for (let i = 0; i < model.title_weight; i++) toks.push(...t)
      toks.push(...tokens(body))
      const counts = new Map()
      const [lo, hi] = model.ngram_range
      for (let n = lo; n <= hi; n++) {
        for (let i = 0; i + n <= toks.length; i++) {
          const j = index.get(toks.slice(i, i + n).join(' '))
          if (j !== undefined) counts.set(j, (counts.get(j) || 0) + 1)
        }
      }
      const vec = new Map()
      let norm = 0
      for (const [j, c] of counts) {
        const v = (1 + Math.log(c)) * model.idf[j]
        vec.set(j, v)
        norm += v * v
      }
      norm = Math.sqrt(norm) || 1
      for (const [j, v] of vec) vec.set(j, v / norm)
      return vec
    }

    function predict(title, body) {
      const x = vectorize(title, body)
      const scored = model.tags.map((tag, k) => {
        let z = model.intercept[k]
        const contributions = []
        for (const [j, v] of x) {
          const w = weights[k].get(j)
          if (w) {
            z += w * v
            contributions.push([model.vocab[j], w * v])
          }
        }
        contributions.sort((a, b) => b[1] - a[1])
        return { tag, p: 1 / (1 + Math.exp(-z)), because: contributions.filter((c) => c[1] > 0).slice(0, 3).map((c) => c[0]) }
      })
      scored.sort((a, b) => b.p - a.p)
      // Same rule as tagger.train.decide: the top tag, plus any above the threshold, up to max_tags.
      const chosen = scored.filter((s, i) => i === 0 || (s.p >= model.threshold && i < model.max_tags))
      // Show the words as typed ("keras"), not as stems ("kera").
      const shown = new Map()
      for (const w of unescape(String(title) + ' ' + String(body)).toLowerCase().match(TOKEN) || []) {
        const st = stem(w)
        if (!shown.has(st)) shown.set(st, w)
      }
      for (const s of scored) s.because = s.because.map((term) => term.split(' ').map((st) => shown.get(st) || st).join(' '))
      return { tags: chosen, ranked: scored, known: x.size }
    }

    return { tokens, vectorize, predict, model }
  }

  return { create }
})
