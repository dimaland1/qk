#!/usr/bin/env bash
# Porte P5.5 : combien de temps avant que qk commence à répondre au premier message d'OpenCode ?
#
# Trois lancements d'OpenCode à la suite, le serveur qk relancé avant chacun :
#   1. premier lancement : rien n'est gardé sur le disque, tout le mode d'emploi est à lire ;
#   2. lancement suivant, même dossier, autre demande : la lecture gardée est reprise ;
#   3. lancement suivant, autre dossier : la lecture est reprise jusqu'à l'endroit où OpenCode
#      écrit le nom du dossier.
# La durée relevée est celle que le serveur écrit dans son journal : de l'arrivée de la demande
# au premier mot de la réponse (une demande de titre passée avant compte aussi). Les trois
# lancements partagent les mêmes dossiers de réglages et de données d'OpenCode, comme chez
# quelqu'un qui s'en sert tous les jours.
#
# Réglage d'OpenCode (premier argument) :
#   defaut : rien d'autre que le branchement sur qk ;
#   leger  : sans les outils dont un modèle local se passe (web, sous-agents, liste de tâches,
#            compétences) et sans la demande de titre ;
#   court  : le réglage léger, avec un mode d'emploi de quelques lignes à la place de celui
#            d'OpenCode.
# OpenCode tourne dans des dossiers jetables, avec ses propres dossiers de réglages et de
# données, comme dans gates/p5_opencode.sh.
#
# Usage (Git Bash, depuis la racine du dépôt) : ./gates/p5_demarrage.sh <defaut|leger|court> [options de qk]
set -u
cd "$(dirname "$0")/.."
REGLAGE=${1:?réglage attendu : defaut, leger ou court}; shift
(cd engine && cargo build --release --quiet) || exit 1
PORT=8091
OUT="$PWD/build/p5_demarrage_$REGLAGE"
LECTURES="$OUT/lectures"
rm -rf "$OUT"; mkdir -p "$OUT"
T=$(mktemp -d)
SRV=
trap '[ -n "$SRV" ] && kill "$SRV" 2>/dev/null; rm -rf "$T"' EXIT

MODE_D_EMPLOI="You are a coding agent working in the user's project folder through tools. Read a file before you change it. Act with the tools instead of describing what you would do. Make the smallest change that does what was asked, and nothing else. When the task is done, say so in one or two sentences, in the user's language."
case $REGLAGE in
  defaut) SUITE='"permission": { "bash": "ask", "webfetch": "ask", "edit": "allow" }' ;;
  leger)  SUITE='"permission": { "bash": "ask", "edit": "allow", "webfetch": "deny", "skill": "deny", "task": "deny", "todowrite": "deny" },
  "agent": { "title": { "disable": true } }' ;;
  court)  SUITE='"permission": { "bash": "ask", "edit": "allow", "webfetch": "deny", "skill": "deny", "task": "deny", "todowrite": "deny" },
  "agent": { "title": { "disable": true }, "build": { "prompt": "'"$MODE_D_EMPLOI"'" } }' ;;
  *) echo "réglage inconnu : $REGLAGE (defaut, leger ou court)"; exit 2 ;;
esac
# projet <dossier> : un dossier de travail avec son fichier de réglages et une note à lire
projet() {
  mkdir -p "$1"
  cat > "$1/opencode.json" <<JSON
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
  $SUITE
}
JSON
  echo "note de test : la capitale de l'Australie est Canberra." > "$1/notes.txt"
}
# lance <nom> <dossier> <demande> : serveur neuf, une demande d'OpenCode, serveur arrêté
lance() {
  ./engine/target/release/qk.exe "$@" --saved "$LECTURES" serve dl_qwen4/Qwen4-35B-A3B-Q4_K_M-00001-of-00003.gguf --port $PORT --reasoning low > "$OUT/$NOM.serveur.txt" 2>&1 &
  SRV=$!
  sleep 8
  mkdir -p "$T/x/config" "$T/x/data" "$T/x/state"
  (cd "$DOSSIER" && XDG_CONFIG_HOME="$(cygpath -w "$T/x/config")" XDG_DATA_HOME="$(cygpath -w "$T/x/data")" XDG_STATE_HOME="$(cygpath -w "$T/x/state")" \
    timeout 2400 opencode run --pure -m qk/qwen4-35b-a3b "$DEMANDE" < /dev/null > "$OUT/$NOM.client.txt" 2>&1)
  kill "$SRV" 2>/dev/null; wait "$SRV" 2>/dev/null; SRV=
}
projet "$T/projet_a"; projet "$T/ailleurs/projet_b"
# (sans commande shell : lancé sans personne devant, OpenCode refuse celles qui demandent un accord et s'arrête)
ECRIRE="Lis le fichier notes.txt, puis crée un fichier reponse.txt qui contient seulement le nom de la capitale citée dans notes.txt. N'utilise aucune commande shell."
NOM=1_premier DOSSIER="$T/projet_a" DEMANDE="$ECRIRE" lance "$@"
NOM=2_suivant DOSSIER="$T/projet_a" DEMANDE="Lis le fichier notes.txt et dis-moi en une phrase ce qu'il contient. N'utilise aucune commande shell." lance "$@"
NOM=3_ailleurs DOSSIER="$T/ailleurs/projet_b" DEMANDE="$ECRIRE" lance "$@"
A=$(grep -ci canberra "$T/projet_a/reponse.txt" 2>/dev/null); B=$(grep -ci canberra "$T/ailleurs/projet_b/reponse.txt" 2>/dev/null)
python -I - "$OUT" "$REGLAGE" "${A:-0}" "${B:-0}" <<'PY' | tee "$OUT/verdict.txt"
import re, sys
sys.stdout.reconfigure(encoding="utf-8")
out, reglage, a, b = sys.argv[1], sys.argv[2], int(sys.argv[3]), int(sys.argv[4])
print(f"réglage {reglage}")
delais = []
for nom, titre in (("1_premier", "premier lancement, rien de gardé"), ("2_suivant", "lancement suivant, même dossier"), ("3_ailleurs", "lancement suivant, autre dossier")):
    journal = open(f"{out}/{nom}.serveur.txt", encoding="utf-8", errors="replace").read()
    req = [(int(m[1]), int(m[2]), float(m[3]), float(m[4])) for m in re.finditer(r"(\d+) prompt tokens, (\d+) read in ([\d.]+) s .*? tokens written in ([\d.]+) s", journal)]
    outils = [int(m[1]) for m in re.finditer(r"received, \d+ messages, (\d+) tools", journal)]
    gros = next((i for i, n in enumerate(outils[:len(req)]) if n > 0), None)  # la première demande de l'agent : elle a des outils, la demande de titre non
    if gros is None:
        print(f"  {titre} : aucune demande d'agent servie"); delais.append(None); continue
    delai = sum(r[2] + r[3] for r in req[:gros]) + req[gros][2]
    delais.append(delai)
    garde = "; ".join(m[1] for m in re.finditer(r"read (resumed from disk: \d+ tokens already read|saved to disk: .*)", journal))
    print(f"  {titre} : {req[gros][0]} mots de prompt, {req[gros][1]} lus, réponse commencée après {delai:.0f} s ({len(req)} demandes en tout) ; {garde}")
print(f"  tâche menée au bout (reponse.txt contient Canberra) : premier lancement {'oui' if a else 'NON'}, autre dossier {'oui' if b else 'NON'}")
ok = delais[0] is not None and delais[0] < 120 and a and b
print(f"P5.5 ({reglage}) : " + (f"passe, premier lancement en {delais[0]:.0f} s" if ok else "ne passe pas" + (f" (premier lancement en {delais[0]:.0f} s, seuil 120 s)" if delais[0] else "")))
PY
