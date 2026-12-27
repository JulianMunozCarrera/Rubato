// Sign up, sign in, sign out, forgotten passwords, and leaving.
import { Router } from 'express'
import { Refused, checkPassword, email, fingerprint, hashPassword, limit, newToken, password, text } from './security.js'

const DAYS = 30

export function accounts({ db, address, secure, sendMail }) {
  const router = Router()
  const cookie = secure ? '__Host-rubato' : 'rubato'
  const cookieRules = { httpOnly: true, sameSite: 'lax', secure, path: '/', maxAge: DAYS * 86400_000 }
  const nobody = hashPassword(newToken())       // to compare with when the email is unknown

  const cookieOf = req => (req.headers.cookie || '').split('; ').find(c => c.startsWith(cookie + '='))?.slice(cookie.length + 1)

  async function signIn(res, userId) {
    const token = newToken()
    await db.query(`insert into sessions values ($1, $2, now() + make_interval(days => $3))`, [fingerprint(token), userId, DAYS])
    res.cookie(cookie, token, cookieRules)
  }

  // Puts the signed in person on every request, as req.user.
  async function whoIsThis(req, res, next) {
    const token = cookieOf(req)
    if (token) {
      const { rows } = await db.query(
        `select u.id, u.email, u.name from sessions s join users u on u.id = s.user_id
         where s.token_hash = $1 and s.expires_at > now()`, [fingerprint(token)])
      req.user = rows[0]
    }
    next()
  }

  function signedIn(req, res, next) {
    if (!req.user) throw new Refused(401, 'Please sign in.')
    next()
  }

  router.get('/me', (req, res) => res.json(req.user ? { name: req.user.name, email: req.user.email } : null))

  router.post('/signup', async (req, res) => {
    const who = email(req.body.email), name = text(req.body.name, 'Name', 60), secret = password(req.body.password)
    await limit(db, `signup ${req.ip}`, 10, 60)
    const { rows } = await db.query(
      `insert into users (email, name, password_hash) values ($1, $2, $3) on conflict (email) do nothing returning id`,
      [who, name, await hashPassword(secret)])
    if (!rows.length) throw new Refused(409, 'That email already has an account. Sign in instead.')
    await signIn(res, rows[0].id)
    res.status(201).json({ ok: true })
  })

  router.post('/signin', async (req, res) => {
    const who = email(req.body.email), secret = String(req.body.password || '').slice(0, 200)
    await limit(db, `signin ${req.ip}`, 30, 15)
    await limit(db, `signin ${who}`, 10, 15)
    const { rows: [user] } = await db.query('select id, password_hash from users where email = $1', [who])
    // Do the slow check even if the email is unknown. Otherwise a fast "no" tells
    // a stranger which emails have an account.
    const right = await checkPassword(secret, user ? user.password_hash : await nobody)
    if (!user || !right) throw new Refused(401, 'Wrong email or password.')
    await db.query('delete from tries where key = $1', [`signin ${who}`])
    await signIn(res, user.id)
    res.json({ ok: true })
  })

  router.post('/signout', async (req, res) => {
    const token = cookieOf(req)
    if (token) await db.query('delete from sessions where token_hash = $1', [fingerprint(token)])
    res.clearCookie(cookie, { ...cookieRules, maxAge: undefined })
    res.json({ ok: true })
  })

  router.post('/forgot', async (req, res) => {
    const who = email(req.body.email)
    await limit(db, `forgot ${req.ip}`, 10, 60)
    await limit(db, `forgot ${who}`, 3, 60)
    const { rows: [user] } = await db.query('select id, name from users where email = $1', [who])
    if (user) {
      const token = newToken()
      await db.query(`insert into password_resets values ($1, $2, now() + interval '30 minutes')`, [fingerprint(token), user.id])
      sendMail(who, 'Choose a new Rubato password',
        `Hi ${user.name},\n\nOpen this link to choose a new password. It works once, for 30 minutes.\n\n${address}/signin#reset-${token}\n\nIf you didn't ask for this, you can ignore it.`)
        .catch(error => console.error('Mail failed:', error.message))
    }
    res.json({ ok: true })         // the same answer either way
  })

  router.post('/reset', async (req, res) => {
    const secret = password(req.body.password)
    await limit(db, `reset ${req.ip}`, 20, 60)
    const hash = await hashPassword(secret)
    const userId = await db.together(async tx => {
      const { rows } = await tx.query('delete from password_resets where token_hash = $1 and expires_at > now() returning user_id',
        [fingerprint(req.body.token)])
      if (!rows.length) throw new Refused(400, 'That link has expired. Ask for a new one.')
      const user = rows[0].user_id
      await tx.query('update users set password_hash = $2 where id = $1', [user, hash])
      await tx.query('delete from password_resets where user_id = $1', [user])
      await tx.query('delete from sessions where user_id = $1', [user])       // sign out everywhere
      await tx.query('delete from devices where user_id = $1', [user])
      return user
    })
    await signIn(res, userId)
    res.json({ ok: true })
  })

  // Your data is yours: take it with you, or take it away.
  router.get('/export', signedIn, async (req, res) => {
    const { rows: jams } = await db.query(
      'select id, title, style, seconds, bpm, chords, started_at from jams where user_id = $1 order by started_at', [req.user.id])
    const { rows: devices } = await db.query('select name, created_at, last_used_at from devices where user_id = $1', [req.user.id])
    res.attachment('rubato-data.json').json({ name: req.user.name, email: req.user.email, jams, devices })
  })

  router.post('/delete-account', signedIn, async (req, res) => {
    await limit(db, `delete ${req.user.id}`, 10, 15)
    const { rows: [user] } = await db.query('select password_hash from users where id = $1', [req.user.id])
    if (!await checkPassword(String(req.body.password || '').slice(0, 200), user.password_hash)) throw new Refused(401, 'Wrong password.')
    await db.query('delete from users where id = $1', [req.user.id])            // everything else goes with it
    res.clearCookie(cookie, { ...cookieRules, maxAge: undefined })
    res.json({ ok: true })
  })

  return { router, whoIsThis, signedIn }
}
