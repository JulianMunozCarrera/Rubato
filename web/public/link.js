import { $, api, say } from './api.js'

let code = location.hash.slice(1) || sessionStorage.getItem('code') || ''
const forget = () => { sessionStorage.removeItem('code'); sessionStorage.removeItem('after') }

async function check() {
  say($('say'), '')
  try {
    const { name } = await api('/device/code/' + encodeURIComponent(code))
    $('device').textContent = name
    $('shown').textContent = code.toUpperCase()
    $('ask').hidden = true
    $('sure').hidden = false
  } catch (error) {
    say($('say'), error.message, 'bad')
  }
}

$('ask').onsubmit = event => { event.preventDefault(); code = $('code').value; check() }
$('no').onclick = () => { forget(); location.assign('/jams') }
$('yes').onclick = async () => {
  $('yes').disabled = true
  try {
    await api('/device/approve', 'POST', { code })
    $('sure').hidden = true
    $('title').textContent = 'Connected'
    say($('say'), 'Go back to the app. Your next jam will show up here.', 'good')
  } catch (error) {
    say($('say'), error.message, 'bad')
  }
  forget()
}

if (!await api('/me').catch(() => null)) {
  sessionStorage.setItem('code', code)          // come back here after signing in
  sessionStorage.setItem('after', 'link')
  location.assign('/signin')
} else {
  history.replaceState(null, '', '/link')
  if (code) check()
}
