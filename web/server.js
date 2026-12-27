// Starts the website:  npm start
import { createApp, tidyUp } from './src/app.js'
import { openDatabase } from './src/db.js'
import { mailer } from './src/mail.js'

const { DATABASE_URL, RESEND_API_KEY, MAIL_FROM, NODE_ENV } = process.env
const port = Number(process.env.PORT || 3000)
const address = (process.env.ADDRESS || `http://localhost:${port}`).replace(/\/$/, '')
const live = NODE_ENV === 'production'

if (live && (!DATABASE_URL || !address.startsWith('https://') || !RESEND_API_KEY || !MAIL_FROM)) {
  console.error('A live website needs DATABASE_URL, ADDRESS (https://...), RESEND_API_KEY and MAIL_FROM.')
  process.exit(1)
}

const db = await openDatabase({ url: DATABASE_URL, folder: new URL('./data', import.meta.url).pathname })
const app = createApp({ db, address, proxies: Number(process.env.PROXIES || 0), sendMail: mailer({ key: RESEND_API_KEY, from: MAIL_FROM }) })
const cleaning = setInterval(() => tidyUp(db).catch(error => console.error(error.message)), 3600_000)

const server = app.listen(port, live ? '0.0.0.0' : '127.0.0.1', error => {
  if (error) throw error
  console.log(`Rubato website: ${address}`)
  console.log(DATABASE_URL ? 'Database: PostgreSQL server' : 'Database: PostgreSQL inside Node, saved in web/data')
})

for (const signal of ['SIGINT', 'SIGTERM']) {
  process.once(signal, () => {
    clearInterval(cleaning)
    server.close(async () => { await db.close(); process.exit(0) })
    server.closeAllConnections()
  })
}
