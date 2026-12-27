// Runs the whole website against a real PostgreSQL. With TEST_DATABASE_URL it uses that server
// (and EMPTIES it, so never give it the real one),
// otherwise PostgreSQL inside Node.   npm test
import assert from 'node:assert/strict'
import { randomUUID } from 'node:crypto'
import { after, before, test } from 'node:test'
import { createApp } from '../src/app.js'
import { openDatabase } from '../src/db.js'

let db, server, home
const mails = []

before(async () => {
  db = await openDatabase({ url: process.env.TEST_DATABASE_URL })
  await db.run('truncate users, tries, device_codes cascade')
  await new Promise(ready => { server = createApp({ db, address: 'http://site.test', sendMail: async (...m) => mails.push(m) }).listen(0, '127.0.0.1', ready) })
  home = `http://127.0.0.1:${server.address().port}`
})
after(async () => { server.closeAllConnections(); server.close(); await db.close() })

// A pretend browser with its own cookie.
function browser(origin = 'http://site.test') {
  let cookie = ''
  return async (method, path, body, headers = {}) => {
    const r = await fetch(home + path, {
      method, body: body === undefined ? undefined : typeof body === 'string' ? body : JSON.stringify(body),
      headers: { ...(cookie && { cookie }), ...(method !== 'GET' && { ...(origin && { origin }), 'content-type': 'application/json' }), ...headers },
    })
    const set = r.headers.get('set-cookie')
    if (set) cookie = set.split(';')[0]
    const words = await r.text()
    return { status: r.status, headers: r.headers, set, body: words.startsWith('{') || words.startsWith('[') || words === 'null' ? JSON.parse(words) : words }
  }
}
const clear = () => db.query('delete from tries')
async function person(name) {
  await clear()
  const go = browser(), email = `${randomUUID().slice(0, 8)}@example.com`
  assert.equal((await go('POST', '/api/signup', { email, name, password: 'correct horse 9' })).status, 201)
  return { go, email }
}
async function connect(go) {
  const app = browser(null), { body: start } = await app('POST', '/api/device/start', { name: 'Test Mac' })
  assert.deepEqual((await app('POST', '/api/device/token', { secret: start.secret })).body, { waiting: true })
  assert.equal((await go('GET', '/api/device/code/' + start.code)).body.name, 'Test Mac')
  assert.equal((await go('POST', '/api/device/approve', { code: start.code.toLowerCase() })).status, 200)
  const { body: { token } } = await app('POST', '/api/device/token', { secret: start.secret })
  return { token, start, send: jam => app('POST', '/api/jams', jam, { authorization: `Bearer ${token}` }) }
}
const jam = (daysAgo = 0, more = {}) => ({ id: randomUUID(), title: 'Free jam', style: 'funk', seconds: 120, bpm: 92.5, chords: ['Am', 'F#m'], started_at: new Date(Date.now() - daysAgo * 86400_000).toISOString(), ...more })

test('sign up, sign out, sign in', async () => {
  const { go, email } = await person('Ada')
  assert.equal((await go('GET', '/api/me')).body.name, 'Ada')
  await go('POST', '/api/signout')
  assert.equal((await go('GET', '/api/me')).body, null)
  assert.equal((await go('POST', '/api/signin', { email, password: 'wrong password' })).status, 401)
  assert.equal((await go('POST', '/api/signin', { email: email.toUpperCase(), password: 'correct horse 9' })).status, 200)
  assert.equal((await go('GET', '/api/me')).body.email, email)
})

test('signing out really ends the session, even for a stolen cookie', async () => {
  const { go } = await person('Bo')
  const stolen = (await go('POST', '/api/signin', { email: 'x@y.z', password: 'nope' })).status
  assert.equal(stolen, 401)
  const { rows: [before] } = await db.query('select count(*)::int as n from sessions')
  await go('POST', '/api/signout')
  const { rows: [now] } = await db.query('select count(*)::int as n from sessions')
  assert.equal(now.n, before.n - 1)
})

test('the cookie is hidden from scripts, and nothing secret is stored readable', async () => {
  await clear()
  const go = browser(), r = await go('POST', '/api/signup', { email: 'safe@example.com', name: 'S', password: 'correct horse 9' })
  assert.match(r.set, /HttpOnly/)
  assert.match(r.set, /SameSite=Lax/)
  const token = r.set.split(';')[0].split('=')[1]
  const { rows: [user] } = await db.query(`select password_hash from users where email = 'safe@example.com'`)
  assert.match(user.password_hash, /^scrypt\$/)
  const { rows } = await db.query('select encode(token_hash, \'hex\') as h from sessions')
  assert.ok(!rows.some(x => x.h === token))
})

test('on the live site the cookie only travels over https', async () => {
  await clear()
  const live = createApp({ db, address: 'https://rubato.example', sendMail: async () => {} })
  const s = await new Promise(ready => { const x = live.listen(0, '127.0.0.1', () => ready(x)) })
  const r = await fetch(`http://127.0.0.1:${s.address().port}/api/signup`, { method: 'POST', headers: { origin: 'https://rubato.example', 'content-type': 'application/json' }, body: JSON.stringify({ email: 'live@example.com', name: 'L', password: 'correct horse 9' }) })
  assert.match(r.headers.get('set-cookie'), /^__Host-rubato=.*Secure/)
  assert.ok(r.headers.get('strict-transport-security'))
  s.closeAllConnections(); s.close()
})

test('bad input is refused politely', async () => {
  await clear()
  const go = browser()
  for (const wrong of [{}, { email: 'a@b.c', name: 'x', password: 'short' }, { email: 'nope', name: 'x', password: 'correct horse 9' }, { email: 'a@b.c', name: 'x', password: 'aaaaaaaaaaaa' }, { email: ['a@b.c'], name: {}, password: 5 }]) {
    assert.equal((await go('POST', '/api/signup', wrong)).status, 400)
  }
  assert.equal((await go('POST', '/api/signin', '{broken')).status, 400)
  assert.equal((await go('POST', '/api/signin', { email: 'a@b.c', password: 'x'.repeat(30_000) })).status, 413)
  assert.equal((await go('GET', '/api/jams?before=%00')).status, 401)
})

test('SQL in a text box is just text', async () => {
  const { go } = await person("Robert'); drop table users;--")
  assert.equal((await go('GET', '/api/me')).body.name, "Robert'); drop table users;--")
})

test('other websites can not use your cookie', async () => {
  const { go } = await person('Cy')
  assert.equal((await go('POST', '/api/signout', {}, { origin: 'https://evil.example' })).status, 403)
  assert.equal((await go('POST', '/api/signout', {}, { origin: 'null' })).status, 403)
  assert.equal((await browser(null)('POST', '/api/signout')).status, 403)
  assert.equal((await go('GET', '/api/me')).body.name, 'Cy')
})

test('guessing passwords gets blocked', async () => {
  const { go, email } = await person('Di')
  let last
  for (let i = 0; i < 11; i++) last = await go('POST', '/api/signin', { email, password: 'guess number ' + i })
  assert.equal(last.status, 429)
  await clear()
})

test('a forgotten password: the link works once and signs everyone out', async () => {
  const { go, email } = await person('Eve')
  const { send } = await connect(go)
  const other = browser()
  assert.deepEqual((await other('POST', '/api/forgot', { email: 'nobody@example.com' })).body, (await other('POST', '/api/forgot', { email })).body)
  const token = /#reset-([0-9a-f]{64})/.exec(mails.at(-1)[2])[1]
  assert.equal((await other('POST', '/api/reset', { token, password: 'a brand new one 1' })).status, 200)
  assert.equal((await go('GET', '/api/me')).body, null)
  assert.equal((await send(jam())).status, 401)
  assert.equal((await other('POST', '/api/reset', { token, password: 'a brand new one 2' })).status, 400)
  assert.equal((await browser()('POST', '/api/signin', { email, password: 'a brand new one 1' })).status, 200)
})

test('the app connects with a code, once', async () => {
  const { go } = await person('Flo')
  const { start, send } = await connect(go)
  assert.equal((await browser()('POST', '/api/device/token', { secret: start.secret })).status, 410)
  assert.equal((await go('POST', '/api/device/approve', { code: start.code })).status, 404)
  assert.equal((await send(jam())).status, 201)
  const { body: [device] } = await go('GET', '/api/devices')
  await go('DELETE', '/api/devices/' + device.id)
  assert.equal((await send(jam())).status, 401)
})

test('sending the same jam twice saves it once', async () => {
  const { go } = await person('Gus'), { send } = await connect(go), one = jam()
  await send(one); await send(one)
  assert.equal((await go('GET', '/api/jams')).body.length, 1)
})

test('strange jams are refused', async () => {
  const { go } = await person('Hal'), { send } = await connect(go)
  for (const wrong of [{ style: 'jazz' }, { seconds: -1 }, { seconds: '60' }, { chords: ['<b>'] }, { chords: Array(25).fill('A') }, { started_at: 'soon' }, { id: '1' }, { title: '' }, { bpm: 1e9 }]) {
    assert.equal((await send(jam(0, wrong))).status, 400, JSON.stringify(wrong))
  }
})

test('nobody sees or changes the jams of someone else', async () => {
  const a = await person('Ivy'), b = await person('Jo'), { send } = await connect(a.go), one = jam()
  await send(one)
  assert.deepEqual((await b.go('GET', '/api/jams')).body, [])
  assert.equal((await b.go('PATCH', '/api/jams/' + one.id, { title: 'mine' })).status, 404)
  await b.go('DELETE', '/api/jams/' + one.id)
  const { body: [device] } = await a.go('GET', '/api/devices')
  await b.go('DELETE', '/api/devices/' + device.id)
  assert.equal((await a.go('GET', '/api/jams')).body[0].title, 'Free jam')
  assert.equal((await a.go('GET', '/api/devices')).body.length, 1)
  assert.equal((await a.go('PATCH', '/api/jams/' + one.id, { title: '<b>New</b>' })).body.title, '<b>New</b>')
})

test('the numbers add up', async () => {
  const { go } = await person('Kim'), { send } = await connect(go)
  for (const d of [0, 1, 1, 2, 4, 5, 6, 7, 30]) await send(jam(d, { chords: d ? ['Am'] : ['Am', 'C'] }))
  const { body: s } = await go('GET', '/api/stats?zone=America/Toronto')
  assert.equal(s.jams, 9)
  assert.equal(s.seconds, 1080)
  assert.equal(s.streak, 3)                                  // today, yesterday, the day before
  assert.equal(s.weeks.length, 8)
  assert.equal(s.weeks.reduce((sum, w) => sum + w.minutes, 0), 18)
  assert.deepEqual(s.chords, [{ chord: 'Am', jams: 9 }, { chord: 'C', jams: 1 }])
  assert.equal((await go('GET', "/api/stats?zone='; drop table jams")).status, 200)
})

test('leaving takes everything with you', async () => {
  const { go, email } = await person('Lu'), { send } = await connect(go)
  await send(jam())
  assert.equal((await go('GET', '/api/export')).body.jams.length, 1)
  const { rows: [{ id }] } = await db.query('select id from users where email = $1', [email])
  assert.equal((await go('POST', '/api/delete-account', { password: 'wrong password' })).status, 401)
  assert.equal((await go('POST', '/api/delete-account', { password: 'correct horse 9' })).status, 200)
  for (const table of ['jams', 'devices', 'sessions']) {
    assert.equal((await db.query(`select count(*)::int as n from ${table} where user_id = $1`, [id])).rows[0].n, 0)
  }
})

test('pages load with a strict policy, and the server code stays private', async () => {
  const go = browser()
  for (const page of ['/', '/signin', '/jams', '/link', '/privacy']) {
    const r = await go('GET', page)
    assert.equal(r.status, 200, page)
    assert.match(r.headers.get('content-security-policy'), /script-src 'self' 'sha256-/)
  }
  for (const path of ['/server.js', '/../server.js', '/%2e%2e/schema.sql', '/nothing']) assert.equal((await go('GET', path)).status, 404)
})
