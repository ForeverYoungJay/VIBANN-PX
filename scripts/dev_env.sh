# Source this file, do not execute it:  source scripts/dev_env.sh
#
# The project tree lives inside a OneDrive-synced folder. OneDrive rewrites
# symlinks as plain text files, which silently corrupts any virtual environment
# created in-tree: `.venv/bin/python` stops being an interpreter and pyvenv.cfg
# can end up pointing at a different Python than the installed packages.
#
# The environment therefore lives outside the synced tree and uv is told where
# to find it. Keep VIBANN_ENV out of any cloud-synced directory.
VIBANN_ENV="${VIBANN_ENV:-$HOME/.venvs/vibann-px}"

case "$VIBANN_ENV" in
  *CloudStorage*|*OneDrive*|*Dropbox*|*"Google Drive"*)
    echo "refusing to use a cloud-synced environment path: $VIBANN_ENV" >&2
    return 1 2>/dev/null || exit 1
    ;;
esac

if [ ! -x "$VIBANN_ENV/bin/python" ]; then
  echo "creating $VIBANN_ENV" >&2
  uv venv --python 3.12 "$VIBANN_ENV" || return 1 2>/dev/null || exit 1
  uv pip install --python "$VIBANN_ENV/bin/python" -e '.[dev]' || return 1 2>/dev/null || exit 1
fi

export UV_PROJECT_ENVIRONMENT="$VIBANN_ENV"
# shellcheck disable=SC1091
. "$VIBANN_ENV/bin/activate"

echo "VIBANN-PX environment: $(python -c 'import sys; print(sys.executable, sys.version.split()[0])')"
echo "use 'uv run --no-sync ...' so uv reuses this environment instead of recreating .venv in the tree"
