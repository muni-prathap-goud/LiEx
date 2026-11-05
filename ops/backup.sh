#!/bin/bash
# Daily backup of the "listen" database to a local folder. Keeps the newest 14.
# launchd runs this every day at 3:00 (com.muni.listenexplain.backup.plist).
# Run by hand: bash ops/backup.sh
#
# Settings (optional, from the environment):
#   BACKUP_DIR  where to save (default: ~/Backups/ListenExplain)
#   KEEP        how many backups to keep (default: 14)
# The database address comes from DATABASE_URL in server/.env.

set -euo pipefail

PROJECT_DIR="$(cd "$(dirname "$0")/.." && pwd)"
BACKUP_DIR="${BACKUP_DIR:-$HOME/Backups/ListenExplain}"
KEEP="${KEEP:-14}"
PG_BIN="/opt/homebrew/opt/postgresql@17/bin"

log() { echo "$(date '+%Y-%m-%d %H:%M:%S') $*"; }

# Read DATABASE_URL from server/.env, or use the same default as the server.
DB_URL="$(grep -E '^DATABASE_URL=' "$PROJECT_DIR/server/.env" 2>/dev/null | tail -1 | cut -d= -f2- || true)"
DB_URL="${DB_URL:-postgresql://listen@127.0.0.1:5432/listen}"

# Only this Mac user can open the folder and the files.
mkdir -p "$BACKUP_DIR"
chmod 700 "$BACKUP_DIR"
umask 077

TODAY="$(date '+%Y-%m-%d')"
FINAL="$BACKUP_DIR/listen-$TODAY.dump"
TEMP="$FINAL.part"

# Write to a temp file first. Only a full, checked backup gets the real name.
"$PG_BIN/pg_dump" --format=custom --file="$TEMP" "$DB_URL"
"$PG_BIN/pg_restore" --list "$TEMP" > /dev/null
mv -f "$TEMP" "$FINAL"
log "Saved $FINAL ($(du -h "$FINAL" | cut -f1))"

# Keep the newest $KEEP backups. Names sort by date, so the oldest come first.
COUNT="$(ls -1 "$BACKUP_DIR"/listen-*.dump | wc -l | tr -d ' ')"
if [ "$COUNT" -gt "$KEEP" ]; then
  ls -1 "$BACKUP_DIR"/listen-*.dump | sort | head -n "$((COUNT - KEEP))" | while read -r file; do
    rm -f "$file"
    log "Removed old backup $file"
  done
fi
