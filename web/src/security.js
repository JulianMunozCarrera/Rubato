// Everything that keeps accounts safe, in one place.
import { createHash, randomBytes, randomInt, scrypt, timingSafeEqual } from 'node:crypto'
import { promisify } from 'node:util'

const slowHash = promisify(scrypt)
const COST = { N: 2 ** 16, r: 8, p: 2, maxmem: 200 * 1024 * 1024 }   // about 64 MB of memory per try

export class Refused extends Error {
  constructor(status, message) {
    super(message)
    this.status = status
  }
}

// ---- passwords ----
// We never store a password, only the result of a slow one-way calculation.
// Slow is the point: guessing a billion passwords becomes far too expensive.

export async function hashPassword(password) {
  const salt = randomBytes(16)
  const hash = await slowHash(password.normalize('NFKC'), salt, 32, COST)
  return `scrypt$${COST.N}$${COST.r}$${COST.p}$${salt.toString('base64')}$${hash.toString('base64')}`
}

export async function checkPassword(password, stored) {
  const [, N, r, p, salt, hash] = stored.split('$')
  const wanted = Buffer.from(hash, 'base64')
  const got = await slowHash(password.normalize('NFKC'), Buffer.from(salt, 'base64'), wanted.length,
    { N: +N, r: +r, p: +p, maxmem: COST.maxmem })
  return timingSafeEqual(got, wanted)
}

// ---- tokens ----

export const newToken = () => randomBytes(32).toString('hex')
export const fingerprint = token => createHash('sha256').update(String(token)).digest()

const LETTERS = 'BCDFGHJKLMNPQRSTVWXZ'        // no vowels, so no words, and nothing that looks like a number
export function newUserCode() {
  const code = Array.from({ length: 8 }, () => LETTERS[randomInt(LETTERS.length)]).join('')
  return `${code.slice(0, 4)}-${code.slice(4)}`
}

// ---- too many tries ----

export async function limit(db, key, most, minutes) {
  const { rows: [row] } = await db.query(
    `insert into tries as t (key, count, resets_at) values ($1, 1, now() + make_interval(mins => $2))
     on conflict (key) do update set
       count     = case when t.resets_at < now() then 1 else t.count + 1 end,
       resets_at = case when t.resets_at < now() then excluded.resets_at else t.resets_at end
     returning count`, [key, minutes])
  if (row.count > most) throw new Refused(429, 'Too many tries. Wait a few minutes and try again.')
}

// ---- what a browser may do with our pages ----

export function safeHeaders({ secure, scripts }) {
  const policy = [
    "default-src 'none'",
    `script-src 'self' ${scripts.join(' ')}`.trim(),       // only our own code can run
    "style-src 'self' 'unsafe-inline'",
    "font-src 'self'", "img-src 'self' data:", "connect-src 'self'", "media-src 'self' data: blob:",
    "form-action 'self'", "base-uri 'none'", "frame-ancestors 'none'",
  ].join('; ')
  return (req, res, next) => {
    res.set({
      'Content-Security-Policy': policy,
      'X-Content-Type-Options': 'nosniff',
      'Referrer-Policy': 'same-origin',
      'Cross-Origin-Opener-Policy': 'same-origin',
      'Permissions-Policy': 'camera=(), microphone=(), geolocation=()',
    })
    if (secure) res.set('Strict-Transport-Security', 'max-age=31536000; includeSubDomains')
    next()
  }
}

// Another website must not be able to press our buttons with your cookie (CSRF).
export function sameSiteOnly(address) {
  return (req, res, next) => {
    if (['GET', 'HEAD'].includes(req.method) || req.headers.authorization) return next()
    if (['/device/start', '/device/token'].includes(req.path)) return next()      // the app, which has no cookie
    if (req.headers.origin !== address) throw new Refused(403, 'This request did not come from the Rubato website.')
    next()
  }
}

// ---- checking what people send ----

export function text(value, name, most, least = 1) {
  const clean = typeof value === 'string' ? value.trim() : ''
  if (clean.length < least || clean.length > most || /[\u0000-\u001f\u007f]/.test(clean)) {
    throw new Refused(400, least > 1 ? `${name} needs ${least} to ${most} characters.` : `${name} is missing or too long.`)
  }
  return clean
}

export function email(value) {
  const clean = text(value, 'Email', 254).toLowerCase()
  if (!/^[^\s@]+@[^\s@]+\.[^\s@]+$/.test(clean)) throw new Refused(400, 'That email address does not look right.')
  return clean
}

export function password(value) {
  if (typeof value !== 'string' || value.length < 10) throw new Refused(400, 'Use at least 10 characters for your password.')
  if (value.length > 200) throw new Refused(400, 'That password is too long.')
  if (new Set(value).size < 4) throw new Refused(400, 'That password is too easy to guess.')
  return value
}

export function id(value) {
  if (typeof value !== 'string' || !/^[0-9a-f]{8}(-[0-9a-f]{4}){3}-[0-9a-f]{12}$/i.test(value)) throw new Refused(400, 'Unknown id.')
  return value.toLowerCase()
}
