# The Rubato website

Accounts, practice history, and connecting the Mac app.

## Run it on your computer

```bash
cd web
npm install
npm start
```

Open http://localhost:3000. You don't need to install a database: without `DATABASE_URL` it uses PGlite, which is PostgreSQL running inside Node. Your data is in `web/data`. "Forgot your password" emails are printed in Terminal.

Run the tests with `npm test`.

## How it fits together

```
Mac app  --- summary of a jam --->  Express server  <--->  PostgreSQL
                                          ^
browser  --- sign in, see your jams ------+
```

| File | What it does |
|---|---|
| `schema.sql` | The tables |
| `src/app.js` | Puts everything together |
| `src/accounts.js` | Sign up, sign in, forgotten passwords, deleting an account |
| `src/devices.js` | Connecting the app with a code |
| `src/jams.js` | Saving jams, and the SQL behind the dashboard |
| `src/security.js` | Password hashing, tokens, limits, checking input |
| `public/` | The pages |

## How it stays safe

- Passwords go through scrypt, so not even we can read them.
- Cookies and app keys are random. The database only has their SHA-256 hash.
- Every SQL query uses parameters, and every query about jams asks for the user's id.
- Other websites can't use your cookie: it is `SameSite`, and the server checks where a request came from.
- Pages may only run our own scripts (Content Security Policy).
- Too many tries get blocked, for each address and each account.

## Settings for the live site

| Name | Example |
|---|---|
| `NODE_ENV` | `production` |
| `ADDRESS` | `https://your-site.com` |
| `DATABASE_URL` | From your PostgreSQL host. Use one that needs a password and an encrypted connection |
| `RESEND_API_KEY`, `MAIL_FROM` | From resend.com, for password emails |
| `PROXIES` | How many proxies the host puts in front, often `1`. Wrong means the try limits count the wrong visitor |

It refuses to start if one of the first five is missing. Never put these in GitHub.
