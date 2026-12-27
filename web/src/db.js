// The database. The real website uses a PostgreSQL server (set DATABASE_URL).
// On your own computer you don't need one: PGlite is real PostgreSQL that runs inside Node.
import { readFile } from 'node:fs/promises'

const SCHEMA = new URL('../schema.sql', import.meta.url)

export async function openDatabase({ url, folder } = {}) {
  let db
  if (url) {
    const { default: pg } = await import('pg')
    const pool = new pg.Pool({ connectionString: url, max: 10 })
    pool.on('error', error => console.error('Database connection lost:', error.message))
    db = {
      query: (text, values) => pool.query(text, values),
      run: text => pool.query(text),
      close: () => pool.end(),
      // Everything inside happens completely, or not at all.
      async together(work) {
        const client = await pool.connect()
        try {
          await client.query('begin')
          const result = await work({ query: (text, values) => client.query(text, values) })
          await client.query('commit')
          return result
        } catch (error) {
          await client.query('rollback')
          throw error
        } finally {
          client.release()
        }
      },
    }
  } else {
    const { PGlite } = await import('@electric-sql/pglite')
    const lite = await PGlite.create(folder)
    db = {
      query: (text, values) => lite.query(text, values),
      run: text => lite.exec(text),
      close: () => lite.close(),
      together: work => lite.transaction(tx => work({ query: (text, values) => tx.query(text, values) })),
    }
  }
  await db.run(await readFile(SCHEMA, 'utf8'))
  return db
}
