#!/usr/bin/env bash
# Build Jarvis.app — a proper macOS bundle you can drag into /Applications
#
# Usage:
#   ./scripts/build_app.sh
# Output:
#   dist/Jarvis.app
set -euo pipefail

cd "$(dirname "$0")/.."

if [ ! -d .venv-live ]; then
  echo "error: .venv-live does not exist. Create it first:" >&2
  echo "  python3.12 -m venv .venv-live && source .venv-live/bin/activate && pip install -e '.[dev,macos]'" >&2
  exit 1
fi

# shellcheck disable=SC1091
source .venv-live/bin/activate

pip install --quiet 'py2app>=0.28'

# py2app expects a setup.py file — generate a minimal one in-tree.
cat > setup_app.py <<'PY'
from setuptools import setup
APP = ['app/jarvis_app.py']
OPTIONS = {
    'argv_emulation': False,
    'plist': {
        'CFBundleName': 'Jarvis',
        'CFBundleDisplayName': 'Jarvis',
        'CFBundleIdentifier': 'ai.jarvis.app',
        'CFBundleVersion': '0.1.0',
        'CFBundleShortVersionString': '0.1.0',
        'NSHighResolutionCapable': True,
        'LSUIElement': False,    # keep in the Dock for now
        'NSMicrophoneUsageDescription':
            'Jarvis listens for your voice commands.',
        'NSCameraUsageDescription':
            'Jarvis uses the camera only if you ask it to.',
        'NSAppleEventsUsageDescription':
            'Jarvis uses AppleScript to control native Mac apps.',
    },
    # py2app's default resource discovery misses our static folder and weights
    'resources': [
        'src/jarvis/hud/static',
    ],
    # Tell py2app about packages whose imports are hard to analyse.
    'packages': [
        'jarvis',
        'starlette', 'uvicorn', 'httpx',
        'pydantic', 'lancedb', 'pyarrow', 'numpy',
        'webview', 'faster_whisper',
    ],
    'includes': [
        'Quartz', 'AppKit', 'ApplicationServices',
    ],
    'excludes': [
        'tkinter', 'test', 'unittest',
    ],
}
setup(
    name='Jarvis',
    app=APP,
    options={'py2app': OPTIONS},
    setup_requires=['py2app'],
)
PY

echo "--- Building Jarvis.app (this can take 1-2 minutes) ---"
rm -rf build dist
python setup_app.py py2app --quiet

if [ -d dist/Jarvis.app ]; then
  echo ""
  echo "✓ built: dist/Jarvis.app"
  echo "  size: $(du -sh dist/Jarvis.app | cut -f1)"
  echo ""
  echo "Drag it into /Applications, or run it in place:"
  echo "  open dist/Jarvis.app"
else
  echo "error: py2app did not produce dist/Jarvis.app" >&2
  exit 2
fi
