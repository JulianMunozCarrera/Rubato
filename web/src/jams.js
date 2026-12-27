// Your jams, and what they add up to.
import { Router } from 'express'
import { Refused, id, limit, text } from './security.js'

const STYLES = ['rock', 'half', 'funk', 'punk', 'song']

function number(value, name, low, high) {
  if (typeof value !== 'number' || !(value >= low && value <= high)) throw new Refused(400, `${name} is not right.`)
  return value
}

function timeZone(name) {
  try {
    return new Intl.DateTimeFormat('en', { timeZone: String(name) }).resolvedOptions().timeZone
  } catch {
    return 'UTC'
  }
}

export function jams({ db, signedIn, fromApp }) {
  const router = Router()

  router.post('/jams', fromApp, async (req, res) => {
    await limit(db, `jams ${req.device.user_id}`, 300, 60)
    const jam = req.body, started = new Date(jam.started_at)
    if (!STYLES.includes(jam.style)) throw new Refused(400, 'Unknown style.')
    if (isNaN(started) || started > Date.now() + 86400_000 || started < Date.UTC(2020)) throw new Refused(400, 'That date is not right.')
    if (!Array.isArray(jam.chords) || jam.chords.length > 24 || !jam.chords.every(c => typeof c === 'string' && /^[A-G]#?m?$/.test(c))) {
      throw new Refused(400, 'Those chords are not right.')
    }
    await db.query(
      `insert into jams (user_id, id, title, style, seconds, bpm, chords, started_at) values ($1, $2, $3, $4, $5, $6, $7, $8)
       on conflict (user_id, id) do nothing`,
      [req.device.user_id, id(jam.id), text(jam.title, 'Title', 80), jam.style, Math.round(number(jam.seconds, 'Length', 1, 86400)),
        jam.bpm == null ? null : number(jam.bpm, 'Speed', 20, 400), jam.chords, started.toISOString()])
    res.status(201).json({ ok: true })
  })

  router.get('/jams', signedIn, async (req, res) => {
    const before = new Date(req.query.before || Date.now() + 86400_000)
    if (isNaN(before)) throw new Refused(400, 'That date is not right.')
    const { rows } = await db.query(
      `select id, title, style, seconds, bpm, chords, started_at from jams
       where user_id = $1 and started_at < $2 order by started_at desc limit 20`, [req.user.id, before.toISOString()])
    res.json(rows)
  })

  router.patch('/jams/:id', signedIn, async (req, res) => {
    const { rows } = await db.query('update jams set title = $3 where user_id = $1 and id = $2 returning title',
      [req.user.id, id(req.params.id), text(req.body.title, 'Title', 80)])
    if (!rows.length) throw new Refused(404, 'I can\'t find that jam.')
    res.json(rows[0])
  })

  router.delete('/jams/:id', signedIn, async (req, res) => {
    await db.query('delete from jams where user_id = $1 and id = $2', [req.user.id, id(req.params.id)])
    res.json({ ok: true })
  })

  router.get('/stats', signedIn, async (req, res) => {
    const zone = timeZone(req.query.zone), me = req.user.id

    const totals = db.query(
      `select count(*)::int as jams, coalesce(sum(seconds), 0)::int as seconds, coalesce(max(seconds), 0)::int as longest
       from jams where user_id = $1`, [me])

    // Days in a row. Number the days you played 1, 2, 3... and subtract that number from
    // the date. Days that follow each other all give the same answer, so they form a group.
    const streak = db.query(
      `with days as (
         select distinct (started_at at time zone $2)::date as day from jams where user_id = $1
       ), runs as (
         select day, day - (row_number() over (order by day))::int as run from days
       )
       select count(*)::int as days from runs group by run
       having max(day) >= (now() at time zone $2)::date - 1`, [me, zone])

    // Minutes for each of the last 8 weeks. The empty weeks have to show up too.
    const weeks = db.query(
      `with weeks as (
         select generate_series(date_trunc('week', now() at time zone $2) - interval '7 weeks',
                                date_trunc('week', now() at time zone $2), interval '1 week') as week
       )
       select to_char(w.week, 'YYYY-MM-DD') as week, coalesce(round(sum(j.seconds) / 60.0), 0)::int as minutes
       from weeks w left join jams j
         on j.user_id = $1 and date_trunc('week', j.started_at at time zone $2) = w.week
       group by w.week order by w.week`, [me, zone])

    const chords = db.query(
      `select chord, count(*)::int as jams from jams, unnest(chords) as chord
       where user_id = $1 group by chord order by jams desc, chord limit 6`, [me])

    const [a, b, c, d] = await Promise.all([totals, streak, weeks, chords])
    res.json({ ...a.rows[0], streak: b.rows[0]?.days ?? 0, weeks: c.rows, chords: d.rows })
  })

  return router
}
