import { $, api, goHome, say } from './api.js'

const views = {
  in: { title: 'Sign in', go: 'Sign in', other: 'Make an account', to: 'up' },
  up: { title: 'Make an account', go: 'Make my account', other: 'I already have one', to: 'in', lead: 'Free. See your practice time, streak and favourite chords.' },
  forgot: { title: 'New password', go: 'Email me a link', other: 'Back to sign in', to: 'in', lead: 'We will send you a link to choose a new one.' },
  reset: { title: 'Choose a new password', go: 'Save it', other: 'Back to sign in', to: 'in', lead: 'This signs you out everywhere else.' },
}
let view = 'in', resetToken = ''

function show(name) {
  view = name
  const v = views[name], needsPassword = name !== 'forgot', fresh = name === 'up' || name === 'reset'
  $('title').textContent = v.title
  $('go').textContent = v.go
  $('other').textContent = v.other
  $('lead').textContent = v.lead || ''
  $('lead').hidden = !v.lead
  $('nameBox').hidden = name !== 'up'
  $('name').required = name === 'up'
  $('emailBox').hidden = name === 'reset'
  $('email').required = name !== 'reset'
  $('passBox').hidden = !needsPassword
  $('password').required = needsPassword
  $('password').autocomplete = fresh ? 'new-password' : 'current-password'
  $('password').minLength = fresh ? 10 : 0
  $('passLabel').textContent = fresh ? 'Password, at least 10 characters' : 'Password'
  $('forgot').hidden = name !== 'in'
  say($('say'), '')
}

$('other').onclick = () => show(views[view].to)
$('forgot').onclick = () => show('forgot')

$('form').onsubmit = async event => {
  event.preventDefault()
  $('go').disabled = true
  say($('say'), 'One moment...')
  const email = $('email').value, password = $('password').value
  try {
    if (view === 'forgot') {
      await api('/forgot', 'POST', { email })
      say($('say'), 'If that email has an account, a link is on its way.', 'good')
    } else {
      if (view === 'in') await api('/signin', 'POST', { email, password })
      if (view === 'up') await api('/signup', 'POST', { email, password, name: $('name').value })
      if (view === 'reset') await api('/reset', 'POST', { token: resetToken, password })
      goHome()
    }
  } catch (error) {
    say($('say'), error.message, 'bad')
  }
  $('go').disabled = false
}

if (location.hash.startsWith('#reset-')) {
  resetToken = location.hash.slice(7)
  history.replaceState(null, '', '/signin')          // so the secret does not stay in the address bar
  show('reset')
} else {
  show(location.hash === '#new' ? 'up' : 'in')
  if (await api('/me').catch(() => null)) goHome()
}
