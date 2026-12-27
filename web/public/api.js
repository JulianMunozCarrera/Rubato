// Talks to our server. Throws an Error with a message that is fine to show.
export async function api(path, method = 'GET', body) {
  let answer
  try {
    answer = await fetch('/api' + path, {
      method, headers: method === 'GET' ? {} : { 'Content-Type': 'application/json' },
      body: method === 'GET' ? undefined : JSON.stringify(body ?? {}),
    })
  } catch {
    throw new Error("I can't reach the website. Check your internet.")
  }
  const data = await answer.json().catch(() => ({}))
  if (!answer.ok) throw Object.assign(new Error(data?.error || 'Something went wrong.'), { status: answer.status })
  return data
}

export const $ = id => document.getElementById(id)

export function make(tag, text, look) {
  const element = document.createElement(tag)
  if (text != null) element.textContent = text      // text, never HTML, so nobody can sneak code in
  if (look) element.className = look
  return element
}

export function say(element, text, look = '') {
  element.textContent = text
  element.className = 'say ' + look
}

// The front page and the pages after signing in are the only places we ever send you.
export const goHome = () => location.assign(sessionStorage.getItem('after') === 'link' ? '/link' : '/jams')
