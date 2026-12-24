# Gates

These scripts check and measure the engine. A "gate" is a test the engine had to pass before the
next phase could start; every number in the main [README](../README.md) comes from one of them.

Their names, comments and output are in French: this is the workshop the engine was built in.

## Running them

Run them from the repository root, in Git Bash on Windows:

```
./gates/p5_3.sh exact      # everything that measures no speed (the machine can be used meanwhile)
./gates/p5_3.sh vitesse    # the speed measurements, on an idle machine
```

They expect, at the repository root:

- `dl_qwen4/`: the model (`Qwen4-35B-A3B-Q4_K_M-0000x-of-00003.gguf`);
- `dl_mtp/`: the MTP module (`mtp-Qwen4-35B-A3B-Q4_0.gguf`);
- `dl_llamacpp/`: llama.cpp b13435, binaries in `bin/` and sources in `src_b13435/`;
- for the NemoChonk gates: `dl_nemochonk/` (the model, `NemoChonk-Nano-95B-A7B-Preview-MXFP4.gguf`) and `dl_llamacpp_b13526/` (llama.cpp b13526, binaries in `bin/` and sources in `src/`);
- `gcc`, `g++` and Python 3 on the path.

Their results go to `build/`.

## What each file does

| Phase | File | Role |
|---|---|---|
| 0 | `p0_protocole.sh` | llama.cpp's speed under a memory cap |
| 0 | `p0_cap.c` | runs a command under a Windows memory cap and reports the peaks reached |
| 0 | `p0_ballast.c` | fills memory so that Windows cannot keep the model in its file cache |
| 0 | `p0_jobtest.c` | what a Windows memory limit really restricts |
| 0 | `p0_trace.cpp` | records which experts llama.cpp's router picks, token by token |
| 0 | `p0_sim.py` | expert-cache simulator, fed by that record |
| 0 | `p0_questions.txt` | the four question sets used by every speed measurement |
| 1 | `p1_1.sh` | gate P1.1: the tokenizer against llama.cpp's |
| 1 | `p1_corpus.py`, `p1_tokref.cpp`, `p1_compare.py` | the corpus, llama.cpp's reference split, the comparison |
| 1 | `p1_2.sh` | gate P1.2: every operation against llama.cpp's internal values |
| 1 | `p1_dump.cpp` | dumps llama.cpp's internal values |
| 1 | `p1_3.sh` | gate P1.3: same top token as llama.cpp on an imposed text |
| 1 | `p1_3_texte.txt`, `p1_bruit.py`, `p1_3_verdict.py` | the imposed text, the noise between two dumps, the verdict |
| 1 | `p1_4_gabarit.py` | gate P1.4: the chat template, 52 renderings |
| 1 | `p1_4_client.py` | gate P1.4: the official OpenAI client against the local API |
| 2 | `p2_2.sh` | gate P2.2: outputs bit-identical to phase 1 |
| 2 | `p2_protocole.sh` | speed and memory under the cap |
| 2 | `p2_questions.py` | builds the four questions |
| 3 | `p3_batterie.sh` | the control battery of a version: computation, sampling, speed, accuracy |
| 3 | `p3_justesse.py` | 8 checkable tasks, 3 samplings each |
| 5 | `p5_3.sh` | every gate at once |
| 5 | `p5_opencode.sh` | an agent task carried through by OpenCode |
| 5 | `p5_demarrage.sh` | time before the first answer |
| 5 | `p5_capture.py`, `p5_prefixe.sh` | what OpenCode sends, and how much of it repeats between sessions |
| 5 | `p5_garde.py` | a read resumed from disk against a complete read |
| 5 | `p5_repere.py` | the end-of-prompt checkpoint against a complete read |
| 5 | `p5_charge.sh`, `p5_charge.c` | speed while other programs keep the processor busy |
| experimental | `e3_copie.txt` | two files to edit, for the `--lookup` option (copying from the conversation) |
| experimental | `e4_opencode.sh`, `e4_raisonnement.py` | the `--keep-reasoning` option: what OpenCode makes the engine read again after a file is written, without and with it |
| experimental | `e5_formats.sh` | gate P1.3 again on a file whose experts are in Q5_K, Q6_K and IQ4_XS |
| NemoChonk | `n1_mots.sh`, `n1_textes.py` | gate N1: Mistral's tokenizer against llama.cpp's |
| NemoChonk | `n3_accord.sh` | gate N3: every operation, and the same top token as llama.cpp on the imposed text |
| NemoChonk | `n4_8gio.sh` | gate N4: speed and memory under the 8 GiB cap |
| NemoChonk | `n5_gabarit.py`, `n5_client.py`, `n5_opencode.sh` | gate N5: Mistral's chat template, the official OpenAI client, an agent task carried through by OpenCode |
| NemoChonk | `n6_batterie.sh` | gate N6: the control battery of a version, for this model |
| base | `s1_preuve.sh` | gate S1: today's engine gives what the frozen version 0.7.0 gave |
| base | `s2_socle.sh`, `s2_contre_epreuve.py` | gate S2: the tests that need no model, then nine errors put in on purpose, each of which must turn a test red |
| base | `batterie.sh`, `empreintes/` | gate S3: the one battery. Each model carries a sheet (`empreintes/<name>.fiche`: where its file is, where it comes from, what it must give); a model that is not on the disk is skipped, not failed |
| base | `s4_oblitere.sh` | gate S4: the abliterated Qwen4 becomes the working Qwen4 (fingerprints taken twice, the MTP module tried with it, then the battery on its sheet) |
| base | `s6_voix.sh` | gate S6: the voice gates (V-M4, V-M5, V-M6) before and after a change, compared byte for byte, sounds included |
| base | `c1_cache.sh`, `c1_cache.py`, `cache/` | a measurement, not a gate: the share of experts found in the cache over a long conversation (one topic, twelve topics, a long document), read from the engine's `QK_CACHE_TRACE` |
| Ming | `m6_plafond.sh` | the small Ming's memory under an imposed ceiling: a whole spoken exchange (listening, answer, voice) replayed free, then under 8, 6 and 4 GiB; same answers and same sound, byte for byte |
| Candidate | `z1_entetes.py` | ZONOS3-Small read from its headers only (two small config files and the header of two weight files, no weights): layers, formats, shapes, the weight of one expert and of one step |
| ZONOS3 | `z2_fichiers.py` | gate Z2: downloads the seven files of the 4-bit version of ZONOS3-Small (42.3 GB), resuming an interrupted file, and checks each size and SHA-256 against the published manifest |
| Curve | `c2_courbe.sh` | memory → speed: the speed protocol under a ceiling replayed at 8, 12, 16 and 24 GiB on NemoChonk and the working Qwen4, all the extra memory given to the expert cache; a size is skipped when the machine lacks the free memory |
| Freeze | `g1_gel.sh` | the controls of a frozen version (0.8.1) on the working models: `batterie.sh`, then 3 speed trials under 8 GiB and 24 correctness tasks for the working Qwen4 (`p3_batterie.sh`) and for NemoChonk (`n6_batterie.sh`) |

Phase 4 (the MTP module) has no file of its own: it is measured by `p2_protocole.sh` with the
`--mtp` option, and by `p5_3.sh`. Gate N2 (the MXFP4 kernels) is `qk kernels`.
