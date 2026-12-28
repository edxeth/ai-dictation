# Willow sign-in

The `willow` backend needs a Willow account.

## Sign in with Google

1. Run `local-ai-dictation willow-session login`. Your browser opens Willow's Google login.
2. After the login, copy the full `https://willowvoice.com/success-open-app?code=...` address from the browser.
3. Paste it into the waiting terminal. Do not paste it anywhere else, because it contains a login code.
4. Select the backend:

   ```bash
   local-ai-dictation backend set willow --restart-bridge
   ```

## Import a login from the Willow app

Use this method for an account with an email and password. Sign in to the official Willow app, then import its session file:

```bash
local-ai-dictation willow-session import /path/to/supabase-session.json
local-ai-dictation backend set willow --restart-bridge
```

| System | Session file |
| --- | --- |
| Windows | `%APPDATA%\willow-voice\supabase-session.json` |
| macOS | `~/Library/Application Support/willow-voice/supabase-session.json` |
| Wine | `$WINEPREFIX/drive_c/users/$USER/AppData/Roaming/willow-voice/supabase-session.json` |
| Windows, from WSL | `/mnt/c/Users/<windows-user>/AppData/Roaming/willow-voice/supabase-session.json` |

## The saved login

The app keeps the access token, the refresh token, the expiry time, and the user ID in `~/.local/state/local-ai-dictation/willow-session.json`. Only you can read the file. The app refreshes the login by itself.

- To check the login, run `local-ai-dictation willow-session status`.
- If the login expires, sign in or import again.
- To sign out on this machine, delete the file.
- Sign in separately on each device. Do not copy the file between devices.

For a temporary environment, set `WILLOW_ACCESS_TOKEN` and, optionally, `WILLOW_USER_ID` instead.
