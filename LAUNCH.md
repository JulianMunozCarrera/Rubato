# How to launch Rubato

Do these in order. Don't take money before step 5 is done.

## 1. Make the Mac app

```bash
git tag v0.1.0
git push origin v0.1.0
```

GitHub builds the app on a Mac, checks that it starts, and puts `Rubato-Mac.zip` on the Releases page. Follow it under the Actions tab.

The app isn't signed by Apple yet, so a Mac blocks it the first time. People can allow it in System Settings, Privacy & Security, "Open Anyway".

## 2. Let 10 guitar players try it

Watch them without helping. Write down where they get stuck, and whether they open it again a week later. That second number matters most.

## 3. Get it signed

Join the Apple Developer Program (paid, yearly), so the app opens without a warning.

## 4. Put the website online

The website is in `web/`. It needs a host that runs Node (or the `Dockerfile`) and a PostgreSQL database. `web/README.md` lists the settings.

Then put the address in `LIVE` in `rubato/account.py` and tag a new version, so the Mac app shows the Connect button.

Add a 60 second video of you playing to the front page. Before strangers sign up: turn on database backups, and try "Forgot your password" yourself.

## 5. Check the licences with someone who knows

- **The song splitter is the problem.** Its code is MIT, but it was trained on MUSDB18, which is for educational use only. Before you charge money, get a splitter that clearly allows commercial use, or leave "Play along to a song" out of the paid app.
- Rubato's own code is public with an MIT licence. Anyone may copy it, sell it, or remove the Pro check. Decide if you want that before you launch Pro.
- Basic Pitch is Apache 2.0, POP909 is MIT, and the drum and bass sounds are CC0. Keep the credits.
- `web/public/privacy.html` says honestly what is saved, but a lawyer has not read it. You also need terms and a refund rule.

## 6. Switch on Pro

1. Open a store at Lemon Squeezy. They handle cards, sales tax and cancelling.
2. Make a subscription product and turn on licence keys for it.
3. Put the checkout link in `CHECKOUT` and the product number in `PRODUCT`, both in `rubato/plan.py`.
4. Buy it yourself in test mode. Try a good key, a wrong key and a cancelled one.
5. Tag a new version, like in step 1.

Until then everything is unlocked for everyone.
