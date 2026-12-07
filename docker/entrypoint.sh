#!/bin/sh
# Create the database tables before running the container's command.
# The UI and API containers share one SQLite volume and start together; SQLAlchemy's create_all is not atomic across
# processes ("table ... already exists"), so retry: the second attempt sees the finished tables and succeeds.
# Set WARP_LAB_SKIP_INIT=1 to skip (e.g. for a read-only or throwaway run).
set -e
if [ -z "${WARP_LAB_SKIP_INIT:-}" ]; then
  attempt=1
  until python -c "from warp_lab.db.session import init_db; init_db()" 2>/tmp/init_db.err; do
    if [ "$attempt" -ge 5 ]; then
      echo "database initialisation failed after $attempt attempts:" >&2
      cat /tmp/init_db.err >&2
      exit 1
    fi
    attempt=$((attempt + 1))
    sleep 1
  done
fi
exec "$@"
