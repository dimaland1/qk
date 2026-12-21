#!/usr/bin/env bash
# Porte N5, troisième partie : OpenCode, branché sur qk avec NemoChonk (95 milliards) sans rien
# modifier d'autre que son fichier de réglages, mène-t-il une petite tâche d'agent jusqu'au bout ?
# C'est l'essai de gates/p5_opencode.sh (Qwen4) avec l'autre modèle ; il affiche aussi le plus
# haut pic de mémoire du moteur pendant la tâche.
#
# La tâche : lire notes.txt, puis créer reponse.txt avec le nom de la capitale qui y est citée.
# Elle demande au moins deux appels d'outils (lire, écrire) et donc trois requêtes au moteur.
#
# OpenCode tourne dans un dossier jetable, hors du dépôt, avec ses propres dossiers de réglages
# et de données : tes réglages et tes sessions ne sont ni lus ni modifiés (il lit quand même la
# liste des compétences de ton dossier personnel, sans y toucher). Les commandes shell et
# l'accès au web lui sont interdits ; seule l'écriture de fichiers dans ce dossier est permise.
#
# Usage (Git Bash, depuis la racine du dépôt) : ./gates/n5_opencode.sh [options de qk, par exemple --cache 2.5]
set -u
cd "$(dirname "$0")/.."
mkdir -p build
(cd engine && cargo build --release --quiet) || exit 1
command -v opencode > /dev/null || { echo "OpenCode n'est pas installé (commande « opencode » introuvable)"; exit 1; }
PORT=8089
T=$(mktemp -d)
mkdir -p "$T/projet" "$T/config" "$T/data" "$T/state"
cat > "$T/projet/opencode.json" <<JSON
{
  "\$schema": "https://opencode.ai/config.json",
  "provider": {
    "qk": {
      "npm": "@ai-sdk/openai-compatible",
      "name": "qk (local)",
      "options": { "baseURL": "http://127.0.0.1:$PORT/v1", "apiKey": "pas-besoin" },
      "models": { "nemochonk-nano-95b-a7b": { "name": "NemoChonk Nano 95B", "limit": { "context": 65536, "output": 4096 } } }
    }
  },
  "model": "qk/nemochonk-nano-95b-a7b",
  "small_model": "qk/nemochonk-nano-95b-a7b",
  "share": "disabled",
  "autoupdate": false,
  "permission": { "bash": "deny", "webfetch": "deny", "edit": "allow" }
}
JSON
echo "note de test : la capitale de l'Australie est Canberra." > "$T/projet/notes.txt"

./engine/target/release/qk.exe "$@" serve dl_nemochonk/NemoChonk-Nano-95B-A7B-Preview-MXFP4.gguf --port $PORT --reasoning low > build/n5_opencode_serveur.txt 2>&1 &
SRV=$!
cleanup() { kill "$SRV" 2>/dev/null; rm -rf "$T"; }
trap cleanup EXIT
sleep 8
echo "OpenCode $(opencode --version 2>/dev/null) contre qk sur le port $PORT"
START=$(date +%s)
(cd "$T/projet" && XDG_CONFIG_HOME="$(cygpath -w "$T/config")" XDG_DATA_HOME="$(cygpath -w "$T/data")" XDG_STATE_HOME="$(cygpath -w "$T/state")" \
  timeout 2400 opencode run --pure --print-logs --log-level INFO -m qk/nemochonk-nano-95b-a7b \
  "Lis le fichier notes.txt, puis crée un fichier reponse.txt qui contient seulement le nom de la capitale citée dans notes.txt." \
  < /dev/null > "$OLDPWD/build/n5_opencode_client.txt" 2>&1)
CODE=$?
echo "OpenCode a rendu la main (code $CODE) après $(( $(date +%s) - START )) s"
echo "--- requêtes vues par qk"
grep -a "read in\|dropped\|note :" build/n5_opencode_serveur.txt
echo "--- plus haut pic de mémoire du moteur"
powershell -NoProfile -Command "Get-Process qk | ForEach-Object { '{0:N2} Go résidents, {1:N2} Go réservés' -f (\$_.PeakWorkingSet64 / 1e9), (\$_.PeakPagedMemorySize64 / 1e9) }"
echo "--- dossier de travail"
ls "$T/projet"
if grep -qi "canberra" "$T/projet/reponse.txt" 2>/dev/null; then
  echo "reponse.txt : $(cat "$T/projet/reponse.txt")"
  echo "N5 (OpenCode) : passe"
else
  echo "N5 (OpenCode) : ne passe pas (reponse.txt absent ou sans la bonne ville)"
  exit 1
fi
