import { $, api, make, say } from './api.js'

// The same colour for the same chord as in the app.
const hue = { C: 18, 'C#': 262, D: 44, 'D#': 300, E: 168, F: 350, 'F#': 210, G: 96, 'G#': 240, A: 30, 'A#': 325, B: 190 }
const colour = chord => `hsl(${hue[chord.replace('m', '')] ?? 0} ${chord.endsWith('m') ? 45 : 78}% ${chord.endsWith('m') ? 78 : 72}%)`
const styles = { rock: 'Rock', half: 'Half time', funk: 'Funk', punk: 'Punk', song: 'Song' }
const zone = Intl.DateTimeFormat().resolvedOptions().timeZone
const day = new Intl.DateTimeFormat(undefined, { weekday: 'short', month: 'short', day: 'numeric', hour: 'numeric', minute: '2-digit' })
const short = new Intl.DateTimeFormat(undefined, { month: 'short', day: 'numeric', timeZone: 'UTC' })
const length = s => `${Math.floor(s / 60)}:${String(s % 60).padStart(2, '0')}`
const trouble = error => error.status === 401 ? location.assign('/signin') : say($('say'), error.message, 'band bad')

// Dangerous buttons ask once more, right where they are.
function twice(button, question, action) {
  const before = button.textContent
  button.onclick = async () => {
    if (button.dataset.sure) return action().catch(trouble)
    button.dataset.sure = 1
    button.textContent = question
    setTimeout(() => { delete button.dataset.sure; button.textContent = before }, 3500)
  }
}

async function stats() {
  const s = await api('/stats?zone=' + encodeURIComponent(zone))
  const minutes = Math.round(s.seconds / 60), hours = minutes >= 600
  $('total').textContent = hours ? Math.round(minutes / 60) : minutes
  $('totalUnit').textContent = hours ? 'hours played' : minutes === 1 ? 'minute played' : 'minutes played'
  $('streak').textContent = s.streak
  $('streakUnit').textContent = s.streak === 1 ? 'day in a row' : 'days in a row'
  $('count').textContent = s.jams
  $('countUnit').textContent = s.jams === 1 ? 'jam' : 'jams'
  $('empty').hidden = s.jams > 0
  $('full').hidden = s.jams === 0
  const most = Math.max(10, ...s.weeks.map(w => w.minutes))
  $('weeks').replaceChildren(...s.weeks.map(w => {
    const box = make('div'), bar = make('i')
    bar.style.height = `${w.minutes / most * 70}%`
    box.append(make('span', w.minutes || ''), bar, make('span', short.format(new Date(w.week + 'T00:00Z'))))
    return box
  }))
  $('chords').replaceChildren(...s.chords.map(c => {
    const box = make('li')
    box.style.background = colour(c.chord)
    box.append(make('b', c.chord), make('span', c.jams === 1 ? '1 jam' : `${c.jams} jams`))
    return box
  }))
}

let oldest
async function jams(more) {
  const found = await api('/jams' + (more ? '?before=' + encodeURIComponent(oldest) : ''))
  if (!more) $('list').replaceChildren()
  for (const jam of found) {
    const row = make('li'), what = make('div'), tags = make('div', null, 'tags'), keys = make('div'), title = make('h3', jam.title)
    what.append(title, make('small', `${day.format(new Date(jam.started_at))}, ${length(jam.seconds)}`, 'dim'))
    for (const chord of jam.chords) {
      const tag = make('span', chord)
      tag.style.background = colour(chord)
      tags.append(tag)
    }
    tags.append(make('small', `${styles[jam.style]}${jam.bpm ? `, ${Math.round(jam.bpm)} BPM` : ''}`, 'dim'))
    const rename = make('button', 'Rename', 'plain'), remove = make('button', 'Delete', 'plain bad')
    rename.onclick = () => {
      const box = make('input')
      box.value = title.textContent
      box.maxLength = 80
      box.setAttribute('aria-label', 'New name')
      title.replaceWith(box)
      box.select()
      let finished = false
      const finish = async save => {
        if (finished) return
        finished = true
        const name = box.value.trim()
        try {
          if (save && name && name !== title.textContent) title.textContent = (await api('/jams/' + jam.id, 'PATCH', { title: name })).title
        } catch (error) { trouble(error) }
        box.replaceWith(title)
      }
      box.onblur = () => finish(true)
      box.onkeydown = event => { if (event.key === 'Enter') finish(true); if (event.key === 'Escape') finish(false) }
    }
    twice(remove, 'Really delete?', async () => { await api('/jams/' + jam.id, 'DELETE'); row.remove(); await stats() })
    keys.append(rename, remove)
    row.append(what, tags, keys)
    $('list').append(row)
    oldest = jam.started_at
  }
  $('more').hidden = found.length < 20
}

async function devices() {
  const found = await api('/devices')
  if (!found.length) return $('devices').replaceChildren(make('li', 'None yet. Press Connect in the app.', 'dim'))
  $('devices').replaceChildren(...found.map(device => {
    const row = make('li'), off = make('button', 'Disconnect', 'plain bad')
    twice(off, 'Really disconnect?', async () => { await api('/devices/' + device.id, 'DELETE'); await devices() })
    row.append(make('span', `${device.name}, ${device.last_used_at ? 'last used ' + day.format(new Date(device.last_used_at)) : 'not used yet'}`), off)
    return row
  }))
}

$('more').onclick = () => jams(true).catch(trouble)
$('out').onclick = async () => { await api('/signout', 'POST').catch(() => {}); location.assign('/') }
$('bye').onsubmit = async event => {
  event.preventDefault()
  try {
    await api('/delete-account', 'POST', { password: $('byePass').value })
    location.assign('/')
  } catch (error) { say($('say'), error.message, 'band bad') }
}

const me = await api('/me').catch(() => null)
if (!me) location.assign('/signin')
else {
  $('hello').textContent = `Hi ${me.name}`
  $('email').textContent = me.email
  await Promise.all([stats(), jams(), devices()]).catch(trouble)
}
