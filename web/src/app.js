// Puts the website together. Each part gets the database handed to it, which makes it easy to test.
import { createHash } from 'node:crypto'
import { readFileSync } from 'node:fs'
import { fileURLToPath } from 'node:url'
import express from 'express'
import { accounts } from './accounts.js'
import { devices } from './devices.js'
import { jams } from './jams.js'
import { Refused, safeHeaders, sameSiteOnly } from './security.js'

const PAGES = fileURLToPath(new URL('../public/', import.meta.url))

// The landing page has its script inside the page. Allow exactly that script and no other.
function scriptsIn(page) {
  return [...readFileSync(PAGES + page, 'utf8').matchAll(/<script>([\s\S]*?)<\/script>/g)]
    .map(([, code]) => `'sha256-${createHash('sha256').update(code).digest('base64')}'`)
}

export function createApp({ db, address = 'http://localhost:3000', proxies = 0, sendMail }) {
  const secure = address.startsWith('https://')
  const app = express()
  app.disable('x-powered-by')
  app.set('trust proxy', proxies)             // how many servers of ours stand between us and the visitor
  app.use(safeHeaders({ secure, scripts: scriptsIn('index.html') }))

  app.get('/health', async (req, res) => {
    await db.query('select 1')
    res.json({ ok: true })
  })

  const account = accounts({ db, address, secure, sendMail })
  const device = devices({ db, address, signedIn: account.signedIn })
  app.use('/api', (req, res, next) => { res.set('Cache-Control', 'no-store'); next() },
    sameSiteOnly(address), express.json({ limit: '20kb' }), (req, res, next) => { req.body ??= {}; next() }, account.whoIsThis)
  app.use('/api', account.router, device.router, jams({ db, signedIn: account.signedIn, fromApp: device.fromApp }))
  app.use('/api', () => { throw new Refused(404, 'Not found.') })

  app.use(express.static(PAGES, { extensions: ['html'], maxAge: '5m' }))
  app.use((req, res) => res.status(404).sendFile('404.html', { root: PAGES }))

  app.use((error, req, res, next) => {
    const status = error.status >= 400 && error.status < 500 ? error.status : 500
    if (status === 500) console.error(error)        // the details are for us, not for visitors
    res.status(status).json({ error: error instanceof Refused ? error.message : status === 500 ? 'Something went wrong on our side.' : 'That request is not right.' })
  })
  return app
}

export async function tidyUp(db) {
  for (const [table, column] of [['sessions', 'expires_at'], ['device_codes', 'expires_at'], ['password_resets', 'expires_at'], ['tries', 'resets_at']]) {
    await db.query(`delete from ${table} where ${column} < now()`)
  }
}
