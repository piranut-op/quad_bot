#!/usr/bin/env bash
# Regenerate the GitHub Pages console from the canonical frontend
# (app/gui/templates/index.html + app/gui/static/*). Run after editing the GUI.
set -e
cd "$(dirname "$0")/.."
python3 - <<'PY'
src = open("app/gui/templates/index.html").read()
src = src.replace("{{ url_for('static', filename='style.css') }}", "style.css")
connbar = open("docs/.connbar.html").read()
src = src.replace("<script>const CFG = {{ cfg|tojson }};</script>", connbar)
boot = open("docs/.boot.html").read()
src = src.replace("<script src=\"{{ url_for('static', filename='app.js') }}\"></script>", boot)
assert "{{" not in src, "Jinja left in console.html"
open("docs/console.html","w").write(src)
PY
cp -f app/gui/static/app.js docs/app.js
cp -f app/gui/static/style.css docs/style.css
cat docs/.remote.css >> docs/style.css
echo "docs/ console re-synced from the frontend."
