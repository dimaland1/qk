#!/usr/bin/env bash
# Phase 5, le démarrage, étape 1 : quelle part du premier message d'OpenCode est identique d'une
# session à l'autre et d'un dossier à l'autre ? C'est elle qu'une lecture déjà faite peut éviter.
#
# OpenCode est lancé trois fois contre un faux serveur qui enregistre ses requêtes sans rien
# calculer (gates/p5_capture.py) : deux sessions dans le même dossier, une dans un autre dossier. Chaque
# lancement a ses propres dossiers de réglages et de données, comme dans gates/p5_opencode.sh.
#
# Usage (Git Bash, depuis la racine du dépôt) : ./gates/p5_prefixe.sh [deny|ask|allow]
# L'argument règle la permission des commandes shell et du web dans OpenCode (défaut : deny) :
# avec « deny », OpenCode retire ces outils de son message, avec « ask » ou « allow » il les garde.
set -u
PERM=${1:-deny}
cd "$(dirname "$0")/.."
PORT=8087
OUT="$PWD/build/p5_capture"
rm -rf "$OUT"; mkdir -p "$OUT"
T=$(mktemp -d)
python -I gates/p5_capture.py sers $PORT "$OUT/en_cours" > "$OUT/serveur.txt" 2>&1 &
SRV=$!
trap 'kill "$SRV" 2>/dev/null; rm -rf "$T"' EXIT
sleep 2
config() {
  cat > "$1/opencode.json" <<JSON
{
  "\$schema": "https://opencode.ai/config.json",
  "provider": { "qk": { "npm": "@ai-sdk/openai-compatible", "name": "qk (local)",
    "options": { "baseURL": "http://127.0.0.1:$PORT/v1", "apiKey": "pas-besoin" },
    "models": { "qwen4-35b-a3b": { "name": "Qwen4 35B A3B", "limit": { "context": 65536, "output": 4096 } } } } },
  "model": "qk/qwen4-35b-a3b", "small_model": "qk/qwen4-35b-a3b", "share": "disabled", "autoupdate": false,
  "permission": { "bash": "$PERM", "webfetch": "$PERM", "edit": "allow" }
}
JSON
}
# lance <nom de la capture> <dossier du projet> <dossier des réglages>
lance() {
  mkdir -p "$3/config" "$3/data" "$3/state"
  (cd "$2" && XDG_CONFIG_HOME="$(cygpath -w "$3/config")" XDG_DATA_HOME="$(cygpath -w "$3/data")" XDG_STATE_HOME="$(cygpath -w "$3/state")" \
    timeout 300 opencode run --pure -m qk/qwen4-35b-a3b "Lis le fichier notes.txt et dis-moi ce qu'il contient." < /dev/null > "$OUT/$1.txt" 2>&1)
  sleep 1
  mv "$OUT/en_cours" "$OUT/$1"; mkdir -p "$OUT/en_cours"
  echo "$1 : $(ls "$OUT/$1" | wc -l) requêtes enregistrées"
}
mkdir -p "$T/projet_a" "$T/un_autre_dossier/sous_dossier"
echo "note : Canberra" > "$T/projet_a/notes.txt"; config "$T/projet_a"
echo "note : Lyon" > "$T/un_autre_dossier/sous_dossier/notes.txt"; echo "x" > "$T/un_autre_dossier/sous_dossier/autre.md"; config "$T/un_autre_dossier/sous_dossier"
lance a1 "$T/projet_a" "$T/xdg_a"
lance a2 "$T/projet_a" "$T/xdg_a"
lance b1 "$T/un_autre_dossier/sous_dossier" "$T/xdg_b"
# la plus grosse requête de chaque lancement est le premier message de l'agent
gros() { ls -S "$OUT/$1"/requete_*.json | head -1; }
python -I gates/p5_capture.py compare dl_qwen4/Qwen4-35B-A3B-Q4_K_M-00001-of-00003.gguf engine/target/release/qk.exe "$(gros a1)" "$(gros a2)" "$(gros b1)" | tee "$OUT/verdict.txt"
