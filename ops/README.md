# Running the server on its own (launchd)

`com.muni.listenexplain.plist` starts the server when I log in to the Mac.
If the server stops or crashes, launchd starts it again after 10 seconds.

- Host and port come from `server/.env` (127.0.0.1:8765).
- Logs: `~/Library/Logs/ListenExplain/server.log`. A new file starts at 5 MB. At most 5 files are kept (25 MB).
- The logs never hold transcript text. They only show requests, like `POST /explain/stream 200`.
- Postgres and Ollama start by themselves too (`brew services`). Tailscale Serve keeps its setting after a restart.

## Install (one time)

First stop the server if it runs in a terminal (Ctrl+C). Then:

```
mkdir -p ~/Library/Logs/ListenExplain
cp ~/Projects/listen-and-explain/ops/com.muni.listenexplain.plist ~/Library/LaunchAgents/
launchctl bootstrap gui/$(id -u) ~/Library/LaunchAgents/com.muni.listenexplain.plist
```

Check that it runs:

```
launchctl print gui/$(id -u)/com.muni.listenexplain | grep -E "state|pid"
curl http://127.0.0.1:8765/health
```

## Every day use

Restart after a code change (or after editing `.env`):

```
launchctl kickstart -k gui/$(id -u)/com.muni.listenexplain
```

See the last log lines, and follow new ones (Ctrl+C to stop watching):

```
tail -f ~/Library/Logs/ListenExplain/server.log
```

If the server does not start at all, look here:

```
cat ~/Library/Logs/ListenExplain/launchd.log
```

## Run it by hand again (for coding)

Stop the service first, so the port is free:

```
launchctl bootout gui/$(id -u)/com.muni.listenexplain
```

Then run `uvicorn app.main:app --host 127.0.0.1 --port 8765` in `server/` as before.
To go back to the service, run the `launchctl bootstrap` line from Install.

## Remove

```
launchctl bootout gui/$(id -u)/com.muni.listenexplain
rm ~/Library/LaunchAgents/com.muni.listenexplain.plist
```

## After a power cut

FileVault is on, so the Mac waits at the login screen until I type my password.
After I log in, launchd starts everything. Nothing runs before that.
