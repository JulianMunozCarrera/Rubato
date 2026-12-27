// Connecting the Mac app to an account, without ever typing a password into it.
//
//   1. The app asks for a code, and shows it:          BKLM-RSTV
//   2. You sign in on the website and press "Connect".
//   3. The app, which kept asking, now gets its own key.
//
// TVs do the same ("go to this page and type this code"). It is called the OAuth device flow.
import { Router } from 'express'
import { Refused, fingerprint, id, limit, newToken, newUserCode, text } from './security.js'

export function devices({ db, address, signedIn }) {
  const router = Router()
  const tidy = code => String(code || '').toUpperCase().replace(/[^A-Z]/g, '').replace(/^(.{4})(.{4})$/, '$1-$2')

  router.post('/device/start', async (req, res) => {
    await limit(db, `device ${req.ip}`, 20, 15)
    const secret = newToken(), code = newUserCode(), name = text(req.body.name, 'Name', 60)
    await db.query(`insert into device_codes values ($1, $2, $3, null, now() + interval '10 minutes')`, [fingerprint(secret), code, name])
    res.json({ secret, code, page: `${address}/link#${code}`, seconds: 600 })
  })

  router.post('/device/token', async (req, res) => {
    const secret = fingerprint(req.body.secret)
    const token = newToken()
    const done = await db.together(async tx => {
      const { rows: [wait] } = await tx.query('select user_id, device_name from device_codes where secret_hash = $1 and expires_at > now() for update', [secret])
      if (!wait) throw new Refused(410, 'That code has expired. Start again.')
      if (!wait.user_id) return false
      await tx.query('insert into devices (user_id, name, token_hash) values ($1, $2, $3)', [wait.user_id, wait.device_name, fingerprint(token)])
      await tx.query('delete from device_codes where secret_hash = $1', [secret])
      return true
    })
    res.json(done ? { token } : { waiting: true })
  })

  router.get('/device/code/:code', signedIn, async (req, res) => {
    await limit(db, `code ${req.user.id}`, 20, 15)
    const { rows } = await db.query('select device_name as name from device_codes where user_code = $1 and user_id is null and expires_at > now()', [tidy(req.params.code)])
    if (!rows.length) throw new Refused(404, 'I don\'t know that code. Check it, or get a new one in the app.')
    res.json(rows[0])
  })

  router.post('/device/approve', signedIn, async (req, res) => {
    await limit(db, `code ${req.user.id}`, 20, 15)
    const { rows } = await db.query('update device_codes set user_id = $2 where user_code = $1 and user_id is null and expires_at > now() returning 1 as ok', [tidy(req.body.code), req.user.id])
    if (!rows.length) throw new Refused(404, 'That code has expired. Get a new one in the app.')
    res.json({ ok: true })
  })

  router.get('/devices', signedIn, async (req, res) => {
    const { rows } = await db.query('select id, name, created_at, last_used_at from devices where user_id = $1 order by created_at', [req.user.id])
    res.json(rows)
  })

  router.delete('/devices/:id', signedIn, async (req, res) => {
    await db.query('delete from devices where user_id = $1 and id = $2', [req.user.id, id(req.params.id)])
    res.json({ ok: true })
  })

  // The app shows its key instead of a cookie.
  async function fromApp(req, res, next) {
    const token = /^Bearer ([0-9a-f]{64})$/.exec(req.headers.authorization || '')?.[1]
    const { rows } = token ? await db.query(
      'update devices set last_used_at = now() where token_hash = $1 returning id, user_id', [fingerprint(token)]) : { rows: [] }
    if (!rows.length) throw new Refused(401, 'This computer is not connected any more.')
    req.device = rows[0]
    next()
  }

  // The app can disconnect itself.
  router.post('/device/leave', fromApp, async (req, res) => {
    await db.query('delete from devices where id = $1', [req.device.id])
    res.json({ ok: true })
  })

  return { router, fromApp }
}
