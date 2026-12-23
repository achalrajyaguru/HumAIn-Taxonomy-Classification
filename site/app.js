// Wires the page to the tagger: predict as you type, load drawer examples,
// fill in the score table.
'use strict'

const $ = (id) => document.getElementById(id)
const pct = (p) => `${Math.round(p * 100)}%`
let tagger = null
let current = null // the drawer example being shown, if any

function render() {
  if (!tagger) return
  const title = $('title').value
  const body = $('body').value
  if (!title.trim() && !body.trim()) {
    $('tags').replaceChildren()
    $('empty').hidden = false
    $('others-wrap').hidden = true
    $('actual').hidden = true
    $('status').textContent = 'Ready'
    return
  }
  const r = tagger.predict(title, body)
  $('empty').hidden = true
  $('status').textContent = r.known ? `${r.known} known terms` : 'No words it knows yet'

  const actual = new Set(current?.tags || [])
  $('tags').replaceChildren(
    ...r.tags.map((t) => {
      const li = document.createElement('li')
      const hit = actual.size ? (actual.has(t.tag) ? 'hit' : 'miss') : ''
      li.className = hit
      li.innerHTML = `
        <span class="tag-line"><span class="tag-name"></span><span class="tag-p">${pct(t.p)}</span></span>
        <span class="bar" style="--p:${t.p.toFixed(3)}"></span>
        <span class="because"></span>`
      li.querySelector('.tag-name').textContent = t.tag
      li.querySelector('.because').textContent = t.because.length ? `because of: ${t.because.join(', ')}` : ''
      if (hit) li.querySelector('.tag-line').insertAdjacentHTML('beforeend', `<span class="mark">${hit === 'hit' ? 'on the site too' : 'not on the site'}</span>`)
      return li
    }),
  )

  const chosen = new Set(r.tags.map((t) => t.tag))
  const others = r.ranked.filter((t) => !chosen.has(t.tag)).slice(0, 6)
  $('others').replaceChildren(
    ...others.map((t) => {
      const li = document.createElement('li')
      li.innerHTML = `<span></span><span>${pct(t.p)}</span>`
      li.firstChild.textContent = t.tag
      return li
    }),
  )
  $('others-wrap').hidden = false

  if (current) {
    const known = new Set(tagger.model.tags)
    const items = current.tags.map((t) => {
      const cls = chosen.has(t) ? 'got' : known.has(t) ? 'missed' : 'unknown'
      return `<li class="${cls}"></li>`
    })
    $('actual').innerHTML = `<p>Tagged on the site <a>(see the original)</a>:</p><ul>${items.join('')}</ul>
      <p class="legend"><span class="got">found</span> <span class="missed">missed</span> <span class="unknown">not one of the ${known.size} tags it knows</span></p>`
    $('actual').querySelector('a').href = current.url
    $('actual').querySelectorAll('li').forEach((li, i) => (li.textContent = current.tags[i]))
    $('actual').hidden = false
  } else {
    $('actual').hidden = true
  }
}

let timer = 0
const schedule = () => {
  clearTimeout(timer)
  timer = setTimeout(render, 120)
}
for (const id of ['title', 'body']) {
  $(id).addEventListener('input', () => {
    current = null
    document.querySelectorAll('.tabs button').forEach((b) => b.setAttribute('aria-pressed', 'false'))
    schedule()
  })
}
$('form').addEventListener('submit', (e) => e.preventDefault())

function examples(list) {
  $('examples').replaceChildren(
    ...list.map((ex) => {
      const b = document.createElement('button')
      b.type = 'button'
      b.setAttribute('aria-pressed', 'false')
      b.innerHTML = '<span class="tab-n"></span><span class="tab-title"></span>'
      b.querySelector('.tab-n').textContent = `#${ex.id}`
      b.querySelector('.tab-title').textContent = ex.title
      b.addEventListener('click', () => {
        $('title').value = ex.title
        $('body').value = ex.body
        current = ex
        document.querySelectorAll('.tabs button').forEach((x) => x.setAttribute('aria-pressed', String(x === b)))
        render()
        if (window.matchMedia('(max-width: 860px)').matches) $('result-title').scrollIntoView({ behavior: 'smooth', block: 'start' })
      })
      return b
    }),
  )
}

function scores(report) {
  const rows = Object.entries(report.models)
  const best = 'logistic regression, tuned threshold'
  $('scores').tBodies[0].innerHTML = rows
    .map(([name, m]) => `<tr class="${name === best ? 'best' : ''}"><th scope="row"></th>
      <td>${m.micro_f1.toFixed(2)}</td><td>${m.micro_precision.toFixed(2)}</td><td>${m.micro_recall.toFixed(2)}</td><td>${pct(m.exact_match)}</td></tr>`)
    .join('')
  ;[...$('scores').tBodies[0].rows].forEach((tr, i) => (tr.cells[0].textContent = rows[i][0]))
  $('report-note').textContent =
    `Scores on ${report.test.toLocaleString()} held-out questions, predicting the ${report.tags_used} most common tags ` +
    `(${pct(report.questions_with_a_kept_tag)} of questions have at least one of them). Micro-F1 balances getting tags right against missing them.`
  document.querySelector('[data-n="train"]').textContent = report.train.toLocaleString()
}

Promise.all(['model.json', 'examples.json', 'metrics.json'].map((f) => fetch(f).then((r) => r.json())))
  .then(([model, ex, report]) => {
    tagger = Tagger.create(model)
    examples(ex)
    scores(report)
    $('status').textContent = 'Ready'
    render()
  })
  .catch(() => {
    $('status').textContent = 'Could not load the model'
  })
