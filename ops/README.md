# Running the server on its own (launchd)

`com.muni.listenexplain.plist` starts the server when I log in to the Mac.
If the server stops or crashes, launchd starts it again after 10 seconds.

- Host and port come from `server/.env` (127.0.0.1:8765).
- Logs: `~/Library/Logs/ListenExplain/server.log`. A new file starts at 5 MB. At most 5 files are kept (25 MB).
- The logs never hold transcript text. They only show requests, like `POST /explain/stream 200`.
- Postgres and Ollama start by themselves too (`brew services`). Tailscale Serve keeps its setting after a restart.

## Install (one time)

The two `.plist` files have my home folder in their paths (`/Users/muniprathapmurari`).
If you use this on your own Mac, change that to your home folder first.

The voice model for "who is speaking" is not in git. Download it once (38 MB):

```
mkdir -p ~/Projects/listen-and-explain/server/models
curl -L -o ~/Projects/listen-and-explain/server/models/nemo_en_titanet_small.onnx https://github.com/k2-fsa/sherpa-onnx/releases/download/speaker-recongition-models/nemo_en_titanet_small.onnx
```

The speech-to-text model (Parakeet, 1.2 GB) and the speaker model (Nemotron-3-Diarization,
0.7 GB) download themselves the first time the server starts with `WHISPER_OFFLINE=false`
in `server/.env`. Set it back to `true` after that.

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

## Daily backup

`backup.sh` saves the `listen` database to `~/Backups/ListenExplain/listen-YYYY-MM-DD.dump`.
`com.muni.listenexplain.backup.plist` runs it every day at 3:00. The newest 14 backups are kept.

- Each backup is checked (`pg_restore --list`) before it gets its real name.
- Only my Mac user can read the folder. FileVault encrypts the disk.
- The backups are on the same disk as the database. For a disk failure, copy the folder to an external drive now and then. Never to a cloud folder (no iCloud Drive, no Dropbox).
- Log: `~/Library/Logs/ListenExplain/backup.log`.

Install (one time):

```
cp ~/Projects/listen-and-explain/ops/com.muni.listenexplain.backup.plist ~/Library/LaunchAgents/
launchctl bootstrap gui/$(id -u) ~/Library/LaunchAgents/com.muni.listenexplain.backup.plist
```

Make a backup now (also a good test):

```
launchctl kickstart gui/$(id -u)/com.muni.listenexplain.backup
```

```
ls -lh ~/Backups/ListenExplain
cat ~/Library/Logs/ListenExplain/backup.log
```

### Check a backup (safe: uses a new, separate database)

Put the date of the backup in `FILE`:

```
export PATH="/opt/homebrew/opt/postgresql@17/bin:$PATH"
FILE=~/Backups/ListenExplain/listen-2026-11-05.dump
createdb -h 127.0.0.1 listen_restore_check
pg_restore --no-owner -h 127.0.0.1 -d listen_restore_check "$FILE"
psql -h 127.0.0.1 -d listen_restore_check -c "SELECT count(*) FROM lines;"
dropdb -h 127.0.0.1 listen_restore_check
```

### Restore for real (this REPLACES the database)

Only if the real database is lost or broken. Stop the server first.

```
export PATH="/opt/homebrew/opt/postgresql@17/bin:$PATH"
FILE=~/Backups/ListenExplain/listen-2026-11-05.dump
launchctl bootout gui/$(id -u)/com.muni.listenexplain
dropdb -h 127.0.0.1 listen
createdb -h 127.0.0.1 -O listen listen
pg_restore --no-owner --role=listen -h 127.0.0.1 -d listen "$FILE"
launchctl bootstrap gui/$(id -u) ~/Library/LaunchAgents/com.muni.listenexplain.plist
```

## After a power cut

FileVault is on, so the Mac waits at the login screen until I type my password.
After I log in, launchd starts everything. Nothing runs before that.
