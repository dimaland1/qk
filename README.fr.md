# qk

*[English version](README.md)*

Un moteur d'inférence écrit en Rust, sans aucune dépendance, pour faire tourner de grands modèles à mélange d'experts sur un PC sans carte graphique : **NemoChonk Nano 95B** de Mistral (95 milliards de paramètres, fichier GGUF MXFP4 de 53,4 Go, depuis la version 0.7.0) **Qwen4-35B-A3B** (35 milliards, fichier GGUF Q4_K_M de 32,9 Go) et, depuis la version 0.8.1, **Ming-3.0-audio-tiny** d'inclusionAI, à qui on pose une question à voix haute et qui répond à voix haute : son oreille, son modèle de langage et sa voix tournent tous dans qk. But : le faire tenir sous 8 Go de mémoire vive en lisant les experts du modèle directement sur le SSD, et aller plus vite que llama.cpp dans ces conditions.

Le projet avance par phases. Chaque phase se termine par des portes : des seuils chiffrés, mesurés par une commande rangée dans ce dépôt. La [version anglaise](README.md) est la référence : elle est mise à jour en premier et liste les limites connues.

## Où en est le projet

| Phase | Objet | État |
|---|---|---|
| 0 | Valider le projet avant d'écrire le moteur | faite |
| 1 | Un moteur juste | faite, 4 portes sur 4 |
| 2 | Sous 8 Go | faite, 3 portes sur 3 |
| 3 | La vitesse | fermée sur la version 0.3.1 (étiquette `v0.3.1`) : plus rapide que llama.cpp sous 8 Go, 2 portes sur 5, les 3 seuils de vitesse non atteints |
| 4 | MTP (plusieurs mots par passe) | fermée sur la version 0.4.0 (étiquette `v0.4.0`) : texte identique avec et sans le module ; 13,99 mots/s sous 8 Go contre 10,78 sans, soit 1,298 fois pour un seuil de 1,3 |
| 5 | Le produit | faite, 4 portes sur 4 (étiquette `v0.5.0`) : outils dans l'API, OpenCode mène une tâche au bout, toutes les portes précédentes repassent ; sous 8 Go et avec 2 cœurs occupés par d'autres programmes, 13,26 mots/s contre 8,59 pour llama.cpp. Puis le démarrage (étiquette `v0.6.0`) : la lecture est gardée sur le disque, le premier message d'OpenCode reçoit sa réponse après 89 s au tout premier lancement et 5 s ensuite ; la version 0.6.1 (ce dépôt, moteur en anglais) a repassé toute la batterie le 19 décembre 2026 : 10,92 mots/s sous 8 Gio, 14,45 avec le module MTP, réponse au premier message d'OpenCode après 74 s puis 4 s |
| 6 | Publication | ce dépôt |
| chantier | Linux et carte Nvidia | fait (version 0.8.2). Le même exécutable se compile et tourne sous Linux (texte ; micro et haut-parleurs sous Windows seulement), et se sert d'une carte Nvidia quand la machine en a une (`--device auto\|cpu\|gpu`), sans aucune bibliothèque : appels directs au pilote, fonctions de la carte en CUDA C embarquées. Sur des machines Linux louées, Qwen4 « abliterated » : **51,39 mots par seconde sur une RTX 5090**, 28,32 sur un quart de RTX PRO 6000, banc de 150 mots, **mêmes bits que le processeur** (4 empreintes identiques ; 40 000 calculs refaits sur le processeur, 0 différent ; exponentielle vérifiée sur les 4 294 967 296 nombres). Limites : lecture d'une question lente (environ 90 mots par seconde), côté Windows de la carte jamais exécuté, pas d'essai OpenCode, un seul essai par chiffre |
| chantier | Idées expérimentales | lecture en avance des experts, copie depuis la conversation, routage vers le cache, réflexion gardée, trois formats d'experts de plus : chacune mesurée, toutes éteintes par défaut (voir la version anglaise) |
| chantier | NemoChonk Nano 95B | fait (version 0.7.0, étiquette `v0.7.0`, batterie complète repassée le 21 décembre 2026 : Qwen4 à 10,65 mots par seconde sous 8 Gio, 14,12 avec le module MTP) : sous un plafond de 8 Gio, 5,2 mots par seconde et 7,34 Go au plus ; mêmes réponses avec et sans plafond ; même mot préféré que llama.cpp b13526 sur 97,5 % de 3 175 mots ; API, client OpenAI officiel (15 sur 15) et OpenCode. Non fait : le module MTP de ce modèle, et la sauvegarde des lectures sur disque |
| chantier | Ming : écouter et parler | fait (version 0.8.1). Un échange parlé entier (trois questions prises au micro, données comme fichiers de son) tient sous un plafond de 8 Gio sans rien régler (pic 6,95 Gio), sous 6 Gio avec `--cache 1` (4,65), sous 4 Gio avec le cache au minimum (3,87) : mêmes réponses et même son, à l'octet près. Même mot préféré que le programme officiel sur 91,68 % de 3 740 positions, perplexité à 1,47 % (l'écart comprend l'arrondi des experts à 4 bits). La voix demande 0,8 à 1,0 s de calcul par seconde de son une fois chargée. Limites : l'écoute est plus lente que le temps réel, environ 17 s avant sa voix au premier tour, pas de détection de fin de parole, Ming ne passe pas par l'API |
| chantier | Socle commun | fait : un moteur pour trois modèles. Le calcul partagé se prouve sans aucun modèle sur le disque, chaque modèle a sa fiche de sorties attendues (`gates/empreintes/`), et une seule batterie, `./gates/batterie.sh`, vérifie les modèles présents |
| version | 0.8.1 (ce dépôt, étiquette `v0.8.1`) | batterie passée le 23 décembre 2026 (`./gates/g1_gel.sh`). NemoChonk sous 8 Gio : 5,35 mots par seconde sur trois essais, 7,36 Go au plus, 24 tâches justes sur 24. Qwen4 sous 8 Gio : 9,92 mots par seconde, 6,91 Go au plus, 23 tâches justes sur 24, mesuré sur un second fichier du modèle, la variante « abliterated » publiée par huihui-ai et quantifiée par Unsloth (UD-Q4_K_M, 35,2 Go, experts en Q4_K, Q5_K, Q6_K et IQ4_XS mélangés), plus lente parce que ses experts sont plus lourds. Le fichier d'origine n'était plus sur la machine : ses chiffres sur cette page sont ceux de la version 0.7.0 |

Fin de phase 1, mesuré contre llama.cpp b13435 :

- chaque opération des 40 couches colle à celle de llama.cpp à 0,026 % près, avec les mêmes experts choisis ;
- sur 3 267 mots, le moteur choisit le même mot que llama.cpp dans 93,5 % des cas, exactement comme llama.cpp comparé à lui-même (ce modèle amplifie les arrondis) ;
- le client OpenAI officiel discute avec le moteur sans modification.

Phase 2, mesuré sous un plafond de 8 Gio, le reste de la mémoire de la machine verrouillé :

- le moteur occupe au plus 7,1 Go, en lisant les experts directement sur le SSD et en en gardant 4 Go en mémoire ;
- ses sorties sont identiques, au bit près, à celles de la phase 1 ;
- il attend le SSD 21 ms par mot écrit.

Phase 3, sous le même plafond de 8 Gio :

- le moteur écrit 10,8 mots par seconde, contre 2,5 en fin de phase 2. llama.cpp, sous le même plafond, en écrit 8,8 ;
- ses sorties sont toujours identiques, au bit près, à celles de la phase 1 ;
- le seuil visé par le plan (11,2 mots par seconde) n'est pas atteint. Le calcul est limité par le débit de la mémoire, et les lectures du SSD par le débit du SSD ;
- sans limite de mémoire : 12,4 mots par seconde en écriture (llama.cpp : 14,2) et 37,6 en lecture du prompt (llama.cpp : 65,9).

Phase 5, sur la version 0.5.0 :

- l'API gère les outils (appels de fonctions) et les séquences d'arrêt ; le client OpenAI officiel passe 15 vérifications sur 15, et OpenCode mène une petite tâche d'agent au bout (lire un fichier, en écrire un autre) ;
- un seul exécutable de 1,01 Mo, aucune bibliothèque externe, 6 570 lignes de Rust ;
- sous 8 Gio avec le module MTP : 13,72 mots par seconde sur machine calme, 13,26 quand d'autres programmes occupent 2 cœurs sur 6. llama.cpp dans les mêmes conditions : 8,78 et 8,59 ;
- limite connue : la lecture d'un long prompt reste lente (37 mots par seconde, 31 sur les 10 700 mots du premier message d'OpenCode, qui attend donc près de 6 minutes).

Le démarrage, après la version 0.5.0 :

- le moteur garde sur le disque la lecture du mode d'emploi et des outils d'un agent, et la reprend aux lancements suivants. Avec le réglage d'OpenCode conseillé plus bas, la réponse au premier message commence après 89 s au tout premier lancement, puis après 5 s ;
- la réponse est la même, au bit près, qu'avec une lecture complète.

Chaque version figée passe une batterie de contrôle (`./gates/batterie.sh` depuis la version 0.8.1, avec `./gates/p3_batterie.sh` et `./gates/n6_batterie.sh` pour la vitesse et les tâches vérifiables ; `./gates/p5_3.sh` avant) : calcul identique au bit près, même tirage donc même réponse quels que soient les réglages, vitesse stable sur trois essais, et 8 tâches vérifiables (du code Rust compilé et testé, des questions sur de vrais fichiers) réussies sur 3 tirages.

Ce que le moteur ne fait pas : les images, les sorties contraintes (`response_format`), plusieurs requêtes à la fois (elles passent l'une après l'autre), l'outil imposé (`tool_choice` autre que `none` : le modèle décide). Il tourne sous Windows et, depuis la version 0.8.2, sous Linux (les empreintes n'y sont pas les mêmes : les deux systèmes ne calculent pas l'exponentielle au même dernier bit). L'AVX-512 n'est pas obligatoire pour Qwen4 : sans lui, le moteur prend de lui-même son noyau AVX2 (il lui faut AVX2, FMA et F16C). Vérifié avec un exécutable compilé sans AVX-512 : mêmes sorties au bit près qu'avec le noyau AVX-512, et sur le fichier Q4_K_M de Qwen4 la même vitesse d'écriture (10,89 mots par seconde contre 10,95, sans limite de mémoire, PC en cours d'utilisation), parce que l'écriture bute sur la mémoire et le SSD, pas sur la largeur des registres ; la lecture d'un prompt est plus lente (3 267 mots en 102 s contre 86 s). Deux limites : le noyau AVX2 couvre Q4_K, Q4_0, Q8_0, BF16 et F32, donc NemoChonk (MXFP4) et les experts en Q5_K, Q6_K ou IQ4_XS se rabattent sur un calcul simple, juste mais lent ; et il n'a tourné que sur la machine de mesure, forcé par `--kernel avx2`, jamais sur un processeur qui n'a vraiment pas l'AVX-512.

## Compiler

Il faut Rust (testé avec 1.98), sous Windows ou Linux, et le fichier du modèle, qui n'est pas dans ce dépôt : les fichiers viennent de `ggml-org/Qwen4-35B-A3B-GGUF` sur Hugging Face (les trois parties `Q4_K_M` et, pour le module MTP, `mtp-Qwen4-35B-A3B-Q4_0.gguf`). Ming vient de `inclusionAI/Ming-3.0-audio-tiny`, en fichiers d'origine que qk convertit une fois : `qk convert <dossier du modèle> <ming.gguf>`, puis `qk convert <dossier talker> <voix.gguf> q8` pour sa voix.

```
cd engine
cargo build --release
```

L'exécutable est `engine/target/release/qk.exe` (un peu moins de 1 Mo, aucune bibliothèque externe).

## S'en servir

Discuter dans le terminal :

```
qk chat <modèle.gguf> --reasoning off
```

Ouvrir l'API locale compatible OpenAI (`http://127.0.0.1:8080/v1`) :

```
qk serve <modèle.gguf>
```

Pour NemoChonk sous 8 Go : `qk serve <NemoChonk.gguf> --cache 2.5`. Ses niveaux de réflexion sont `low`, `high` et `max`, et son nom dans l'API est `nemochonk-nano-95b-a7b`.

Parler avec Ming : `qk chat <ming.gguf> --mic --speak <voix.gguf>`. Entrée, tu parles, Entrée ; la réponse s'écrit, puis elle est dite morceau par morceau (`q` pour sortir). Sans `--mic`, tu tapes la question et il répond à voix haute. `--language fr` règle la langue de la voix, `--sound <réponse.wav>` écrit aussi la réponse dans un fichier, `--silent` ne joue rien. `qk speak <voix.gguf> <son.wav> <texte>` dit un texte dans un fichier.

Options communes : `--saved <dossier>|off` (où le serveur garde ses lectures, voir plus bas), `--reasoning off|low|high|xhigh`, `--temp`, `--top-k`, `--top-p`, `--max`, `--seed`, `--system`, `--port`, `--cache <Go>` pour la mémoire donnée au cache d'experts (4 par défaut ; le moteur occupe environ 3 Go de plus) et `--threads <N>` pour le nombre de fils de calcul (un par cœur par défaut).

Plusieurs mots par passe (phase 4) : `--mtp <module.gguf>` joint le module MTP du modèle (fichier `mtp-…gguf` publié à côté du modèle). Le module propose les mots suivants, le modèle les vérifie dans la même passe et ne garde que ceux qu'il aurait écrits lui-même : le texte est le même que sans le module, au mot près. Réglages : `--ahead <N>` (mots proposés par passe, 2 par défaut ; 0 pour ne rien proposer), `--sure <P>` (ne proposer que si le module est sûr à ce point, 0.7 par défaut), `--shortlist <N>` (le module ne note que ses N meilleurs mots, 256 par défaut ; 0 pour tout le vocabulaire).

### Les outils et OpenCode

L'API accepte les outils du format OpenAI (`tools`, réponses `tool_calls`, messages `tool`), d'un bloc comme au fil de l'eau. Les outils sont présentés au modèle exactement comme le fait le gabarit de son fichier, et ses appels sont rendus au client en JSON, chaque argument au type que l'outil déclare.

Pour brancher OpenCode, un fichier `opencode.json` à la racine du projet où tu travailles suffit. Voici le réglage conseillé :

```json
{
  "$schema": "https://opencode.ai/config.json",
  "provider": {
    "qk": {
      "npm": "@ai-sdk/openai-compatible",
      "name": "qk (local)",
      "options": { "baseURL": "http://127.0.0.1:8080/v1", "apiKey": "pas-besoin" },
      "models": { "qwen4-35b-a3b": { "name": "Qwen4 35B A3B", "limit": { "context": 65536, "output": 4096 } } }
    }
  },
  "model": "qk/qwen4-35b-a3b",
  "small_model": "qk/qwen4-35b-a3b",
  "permission": { "bash": "ask", "edit": "allow", "webfetch": "deny", "skill": "deny", "task": "deny", "todowrite": "deny" },
  "agent": {
    "title": { "disable": true },
    "build": { "prompt": "You are a coding agent working in the user's project folder through tools. Read a file before you change it. Act with the tools instead of describing what you would do. Make the smallest change that does what was asked, and nothing else. When the task is done, say so in one or two sentences, in the user's language." }
  }
}
```

Les trois dernières lignes de réglage servent à raccourcir le premier message, que le moteur doit lire en entier avant de répondre :

- `permission` retire les outils dont un modèle local se passe (web, sous-agents, liste de tâches, compétences). Restent les commandes shell (OpenCode te demande avant chacune), la lecture, la recherche et l'écriture de fichiers.
- `agent.title` : OpenCode ne demande plus au modèle un titre pour chaque discussion. Cette demande passait avant ton message.
- `agent.build.prompt` : un mode d'emploi de quelques lignes à la place de celui d'OpenCode, qui fait 2 000 mots. Enlève cette ligne pour garder celui d'OpenCode : c'est le réglage « léger » du tableau.

**Le premier message.** Temps entre l'envoi de ton premier message et le début de la réponse, mesuré avec OpenCode 1.18.31 et le module MTP, le moteur relancé avant chaque essai (`./gates/p5_demarrage.sh`) :

| Réglage d'OpenCode | Premier message | Tout premier lancement | Lancements suivants | Premier changement de dossier |
|---|---|---|---|---|
| conseillé (court) | 3 422 mots | 89 s | 5 s | 17 s |
| léger | 5 181 mots | 2 min 41 | 5 s | 34 s |
| aucun (seulement le branchement) | 12 369 mots | 6 min 43 | 11 s | 3 min 19 |

Le tout premier lancement lit tout le mode d'emploi et les outils : c'est la vitesse de lecture du moteur, environ 35 mots par seconde. Ensuite le moteur ne le relit plus, même après un redémarrage : **il garde sa lecture sur le disque**.

- Pendant qu'il lit un long début de discussion, le moteur écrit l'état de sa mémoire à quelques endroits du texte. Quand une discussion commence par les mêmes mots, il recharge le point le plus loin possible et ne lit que la suite. L'état rechargé est le même, au bit près, que celui d'une lecture complète : la réponse est la même (`python -I p5_garde.py`).
- OpenCode écrit le nom de ton dossier de travail et la date du jour dans son mode d'emploi. Tout ce qui vient après doit être relu quand l'un des deux change. Avec le réglage conseillé il ne vient presque rien après ; sans réglage, il y vient la liste de tes compétences (5 000 mots sur la machine de mesure).
- Les lectures sont dans un dossier `qk-saved` à côté du modèle : de 0,2 à 1,5 Go chacune, 6 Go au plus, les plus anciennes partent d'elles-mêmes. Elles contiennent les mots du début de tes discussions. `--saved <dossier>` les range ailleurs, `--saved off` n'en garde aucune.

Dans une même discussion, les messages suivants ne relisent que ce qui est nouveau : le moteur garde en mémoire ce qu'il a lu, et un repère posé à la fin de chaque prompt lui évite de tout relire quand le client renvoie la réponse précédente sans sa réflexion. Pendant une longue lecture, le serveur envoie un signe de vie au client. La mémoire grandit d'environ 58 Mo par millier de mots de discussion : avec le cache de 4 Go, le moteur reste sous 8 Go jusque vers 15 000 mots ; au-delà, baisse `--cache`.

Autres commandes, pour vérifier et mesurer le moteur : `qk info`, `qk tok`, `qk verify`, `qk chain`, `qk agree`, `qk template`, `qk bench`, `qk kernels`.

## Ce qu'il y a dans le dépôt

| Chemin | Contenu |
|---|---|
| `engine/` | le moteur `qk`, en Rust : la seule partie nécessaire pour le compiler et le lancer |
| `gates/` | les scripts qui vérifient et mesurent le moteur, un préfixe par phase (`p0_` à `p5_`), `e` pour les idées expérimentales, `n` pour NemoChonk, `m` et `vm` pour Ming et sa voix, `s` pour le socle commun ; voir [gates/README.md](gates/README.md) |
| `prototypes/` | premiers essais de noyaux de calcul en C (AVX2, AVX-512), écrits avant le moteur ; voir [prototypes/README.md](prototypes/README.md) |

Les scripts des portes se lancent depuis la racine du dépôt (`./gates/p5_3.sh exact`) et attendent llama.cpp b13435 dans `dl_llamacpp/` et le modèle dans `dl_qwen4/` ; ceux de NemoChonk attendent llama.cpp b13526 dans `dl_llamacpp_b13526/` et le modèle dans `dl_nemochonk/`. Depuis la version 0.8.1, le fichier de chaque modèle et ses sorties attendues sont écrits dans une fiche sous `gates/empreintes/`, et les portes de Ming qui rejouent le programme officiel attendent son Python dans la variable `QK_MING_PYTHON`. Ces dossiers ne sont pas versionnés.

Licence MIT, voir [LICENSE](LICENSE). Les tables Unicode de `engine/src/unicode_data.rs` sont générées à partir de celles de llama.cpp (licence MIT, voir [THIRD_PARTY.md](THIRD_PARTY.md)).
