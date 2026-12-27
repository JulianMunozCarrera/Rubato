// Sends email through Resend. Without a key (on your own computer) it prints the email instead.
export function mailer({ key, from, print = console.log }) {
  return async (to, subject, body) => {
    if (!key) return print(`\n--- Email to ${to} ---\n${subject}\n\n${body}\n---\n`)
    const answer = await fetch('https://api.resend.com/emails', {
      method: 'POST',
      headers: { Authorization: `Bearer ${key}`, 'Content-Type': 'application/json' },
      body: JSON.stringify({ from, to, subject, text: body }),
      signal: AbortSignal.timeout(10_000),
    })
    if (!answer.ok) throw new Error(`the mail service answered ${answer.status}`)
  }
}
