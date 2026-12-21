#!/usr/bin/env bash
# Branche experimentale, idée 4 : OpenCode relit-il encore la réponse du moteur après l'écriture d'un fichier ?
#
# Même montage que gates/p5_opencode.sh, avec le raisonnement au niveau normal et une tâche qui
# fait écrire un fichier d'une soixantaine de lignes : lire notes.txt, créer quiz.py, puis créer
# reponse.txt avec le nom de la capitale citée. À lancer sans puis avec --keep-reasoning : le
# journal du serveur (build/e4_opencode_serveur.txt) dit combien de mots sont lus à chaque demande.
#
# OpenCode tourne dans un dossier jetable, hors du dépôt, avec ses propres dossiers de réglages
# et de données : tes réglages et tes sessions ne sont ni lus ni modifiés (il lit quand même la
# liste des compétences de ton dossier personnel, sans y toucher). Les commandes shell et
# l'accès au web lui sont interdits ; seule l'écriture de fichiers dans ce dossier est permise.
#
# Usage (Git Bash, depuis la racine du dépôt) : ./gates/e4_opencode.sh [options de qk, par exemple --mtp <module>]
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
      "models": { "qwen4-35b-a3b": { "name": "Qwen4 35B A3B", "limit": { "context": 65536, "output": 4096 } } }
    }
  },
  "model": "qk/qwen4-35b-a3b",
  "small_model": "qk/qwen4-35b-a3b",
  "share": "disabled",
  "autoupdate": false,
  "permission": { "bash": "deny", "webfetch": "deny", "edit": "allow" }
}
JSON
echo "note de test : la capitale de l'Australie est Canberra." > "$T/projet/notes.txt"

./engine/target/release/qk.exe "$@" serve dl_qwen4/Qwen4-35B-A3B-Q4_K_M-00001-of-00003.gguf --port $PORT --reasoning high > build/e4_opencode_serveur.txt 2>&1 &
SRV=$!
cleanup() { kill "$SRV" 2>/dev/null; rm -rf "$T"; }
trap cleanup EXIT
sleep 8
echo "OpenCode $(opencode --version 2>/dev/null) contre qk sur le port $PORT"
START=$(date +%s)
(cd "$T/projet" && XDG_CONFIG_HOME="$(cygpath -w "$T/config")" XDG_DATA_HOME="$(cygpath -w "$T/data")" XDG_STATE_HOME="$(cygpath -w "$T/state")" \
  timeout 2400 opencode run --pure --print-logs --log-level INFO -m qk/qwen4-35b-a3b \
  "Lis le fichier notes.txt. Crée ensuite un fichier quiz.py : un quiz en Python d au moins 60 lignes sur les capitales du monde, qui pose dix questions et compte les points. Enfin, crée un fichier reponse.txt qui contient seulement le nom de la capitale citée dans notes.txt." \
  < /dev/null > "$OLDPWD/build/p5_opencode_client.txt" 2>&1)
CODE=$?
echo "OpenCode a rendu la main (code $CODE) après $(( $(date +%s) - START )) s"
echo "--- requêtes vues par qk"
grep -a "read in\|dropped\|note :" build/e4_opencode_serveur.txt
echo "--- dossier de travail"
ls "$T/projet"
if grep -qi "canberra" "$T/projet/reponse.txt" 2>/dev/null; then
  echo "reponse.txt : $(cat "$T/projet/reponse.txt")"
  echo "P5.1 (OpenCode) : passe"
else
  echo "P5.1 (OpenCode) : ne passe pas (reponse.txt absent ou sans la bonne ville)"
  exit 1
fi
