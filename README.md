# qk

*[Version française](README.fr.md)*

An inference engine written from scratch in Rust, with no dependency at all, that runs large mixture-of-experts models on a PC **without a graphics card, in under 8 GB of RAM**:

- **NemoChonk Nano 95B** from Mistral: 95 billion parameters, a 53.4 GB GGUF file (MXFP4), since version 0.7.0;
- **Qwen4-35B-A3B**: 35 billion parameters, a 32.9 GB GGUF file (Q4_K_M);
- **Ming-3.0-audio-tiny** from inclusionAI, since version 0.8.1: you ask it a question aloud and it answers aloud. Its ears, its language model and its voice all run in qk.

It does so by keeping only a few gigabytes of the model's experts in memory and reading the others straight from the SSD, with its own AVX-512 and AVX2 kernels, and it speaks the OpenAI API, tools included, so a coding agent such as OpenCode can use it.

Since version 0.8.2 the same executable also **builds and runs under Linux**, and **uses an NVIDIA graphics card when the machine has one**: on a rented RTX 5090 the 35-billion model writes at **51.39 tokens per second, with the same bits as the processor**. A card is still not needed: without one, nothing changes.

This is a learning project. Every number below was measured on one machine, by a script kept in this repository, against llama.cpp on the same machine (Ming is checked against its official program instead).

## Numbers

Machine: Ryzen 5 7600 (6 cores, AVX-512), 32 GB of DDR5-6000, NVMe SSD (Crucial P3 Plus), Windows 11. 4 questions, 600 tokens written per question.

### NemoChonk Nano 95B

**Under an 8 GiB memory cap** (hard limit on the process, and the rest of the machine's memory locked by another program so the file cache cannot help), with a 2.5 GB expert cache:

| | qk |
|---|---|
| Writing, tokens per second | **5.35** (5.33 to 5.36 over three runs, version 0.8.1) |
| Peak memory | 7.36 GB |
| Reading the prompt, tokens per second | 28 to 31 |

- The file is 53.4 GB: 47.9 GB of experts (14,336 of them, 3.3 MB each) and a 5.4 GB trunk. On 28 of its 40 layers the model uses 10 experts out of 512 for each token. qk keeps the trunk and 2.5 GB of experts in memory, finds there 52 % of the experts a token asks for, and reads the others from the SSD: 135 experts, 452 MB per token. A token costs 187 ms, 67 of them spent waiting for the SSD.
- The answers do not depend on memory: same text, token for token, with and without the cap, and whatever the number of threads, the cache size and the kernel.
- With 4 GB more cache (no cap): 6.6 tokens per second, on a shorter measurement (150 tokens per question).
- Checked against llama.cpp b13526 on the same file: every operation of the 40 layers under the threshold on a forced read; over 3,175 tokens, same top token 97.5 % of the time (llama.cpp's AVX-512 path against its own AVX2 path: 97.4 %), perplexity within 0.09 %.
- The official OpenAI client passes 15 checks out of 15, and OpenCode carries an agent task through with this model.

### Qwen4-35B-A3B

Same model file for both engines. llama.cpp is build b13435, driven through its library, without the MTP module. These tables were measured on version 0.7.0.

**Under an 8 GiB memory cap** (hard limit on the process, and the rest of the machine's memory locked by another program so the file cache cannot help):

| | qk | llama.cpp |
|---|---|---|
| Writing, tokens per second | **10.7** | 8.8 |
| Writing, with the model's MTP module | **14.1** | not measured |
| Peak memory | 7.1 GB (7.4 with the module) | |

**Without a memory limit**, llama.cpp is the faster of the two:

| | qk | llama.cpp |
|---|---|---|
| Writing, tokens per second | 12.7 | **14.2** |
| Reading the prompt, tokens per second | 40 | **65.9** |

The rest:

- qk's outputs match llama.cpp's: every operation of the 40 layers within 0.026 %, same experts chosen; over 3,267 tokens it picks the same token as llama.cpp 93.5 % of the time, which is exactly how often llama.cpp agrees with itself from one run to the next (this model amplifies rounding).
- With the MTP module the text is identical, token for token, to the text without it: the module only proposes, the model checks.
- A single executable of about 1.4 MB, no external library, about 9,500 lines of Rust plus generated Unicode tables.
- The official OpenAI client talks to it unmodified, and OpenCode carries agent tasks through (read files, write files, run commands).
- Since version 0.8.1 the control battery runs on a second file of this model: the abliterated variant published by huihui-ai, quantized by Unsloth (UD-Q4_K_M, 35.2 GB, experts in Q4_K, Q5_K, Q6_K and IQ4_XS mixed from one layer to the next). Under the same 8 GiB cap: 9.92 tokens per second over three runs (9.90 to 9.95), 6.91 GB at most. It is slower than the file above because its experts are heavier.

### Ming-3.0-audio-tiny: a spoken question, a spoken answer

The model comes as 17.8 GB of original files; `qk convert` turns them into one GGUF file with the experts on 4 bits. Its voice (the `talker` directory published with the model, 3 GB) is converted the same way, to 8 bits by default.

A whole spoken exchange, three questions recorded at a microphone and given as sound files: the engine listens, writes its answer and says it into a sound file. Replayed four times with the same sampling, under a cap that Windows sets on the process:

| Cap | Setting | Peak memory | Answers and sound |
|---|---|---|---|
| none | default (4 GB expert cache) | 6.95 GiB | the reference |
| **8 GiB** | default | 6.95 GiB | the same, byte for byte |
| 6 GiB | `--cache 1` | 4.65 GiB | the same, byte for byte |
| 4 GiB | cache at its minimum | 3.87 GiB | the same, byte for byte |

- Checked against the official program on an imposed text of 3,740 positions: same top token 91.68 % of the time; perplexity 5.7640 against 5.6803 (+1.47 %). The gap includes qk's rounding of the experts to 4 bits.
- It writes 13 to 26 tokens per second with the default cache, 7.6 under the 4 GiB cap, where no expert stays in memory (measured with the PC in use).
- The voice takes 0.8 to 1.0 s of computing per second of sound once loaded: real time, with no margin, on this processor. A voice file on 4 bits is about 10 % slower than the 8-bit one and takes 0.56 GiB of memory instead of 0.99.
- On a long text said in 114 pieces: none said twice, none cut (`gates/vm6_arret.sh`).

### On an NVIDIA card (version 0.8.2)

If the machine has an NVIDIA card, qk uses it (`--device auto`, the default; `--device cpu` and `--device gpu` force one or the other). No library is added: the engine calls the NVIDIA driver directly, and its card functions are CUDA C (`engine/src/gpu.cu`) compiled once to a text embedded in the executable (`engine/src/gpu.ptx`).

Measured on rented Linux machines, on the "abliterated" variant of Qwen4-35B-A3B from huihui-ai (Unsloth's UD-Q4_K_M mix, 35.2 GB), with the 20.1 GB of experts in the card's memory (it fits a 24 GB card). 4 questions, 150 tokens written per question, one run each:

| Card | Writing, tokens per second |
|---|---|
| A quarter of an RTX PRO 6000 Blackwell (a 24 GB slice), EPYC 9554, about 7 cores | 28.32 |
| RTX 5090 (32 GB), Ryzen 9 9950X | **51.39** (19.5 ms per token) |

- **Same bits as the processor.** The four fingerprints of the bench (`qk bench gates/empreintes/banc.txt`) are those of the processor path under Linux, on both cards. With `QK_CARD_CHECK=1` every whole computation done on the card is redone on the processor of the same machine and compared: 40,000 computations, 0 different, on both cards. `qk card` compares the products one by one (731,640 values, 0 different), and `qk card exp` checks the card's exponential against the processor's on all 4,294,967,296 32-bit numbers (0 different, 23 s).
- What stays on the card from one step to the next: stream mixing, linear attention (its memories live on the card) and the experts half of a layer (rounding, shared expert, picked experts, weighted sum). Still on the processor: the router that picks the experts, sparse attention, sampling, and the reading of a prompt. The steps of the evening, on the quarter card: 22.45 tokens per second with only the products on the card, 25.50 with linear attention whole on it, 28.32 with the experts half.
- Through the API, from another machine over the internet, with a key: 52.7 tokens per second on a short question. With a 25 KB document in the conversation (about 6,000 tokens, estimated): 72 s before the first token, then 38 tokens per second.
- **Limits of this path.** Reading a prompt is slow (about 90 tokens per second): it is the next thing to move to the card. Measured under Linux only, on rented machines: the Windows side of the card path is written but has never run (the development PC has a Radeon). Not tried with OpenCode, not measured at 600 tokens per question, one run per number. Only Qwen4 was tried on a card (dense Q8_0, experts in Q4_K, Q5_K, Q6_K and IQ4_XS).

## Limits

Read these before you try it:

- **Windows and Linux, x86-64.** Linux since version 0.8.2, for text: the microphone and the speakers are Windows only. Checked in WSL and on rented machines (`gates/l1_linux.sh`): kernels at 0 different, the tests, Ming's agreement with its official program, and Qwen4 "abliterated" (35.2 GB) on a rented machine with 8 GB of memory and 2 real cores: 3.07 tokens per second, peak 6.5 GB. The fingerprints under Linux are not those under Windows: the two systems do not compute the exponential to the same last bit, and each keeps its own. Under Windows, version 0.8.2 gives the same bits as 0.8.1: the battery (`gates/batterie.sh`: 30 tests, kernels at 0 different, the fingerprints of the three models, 8 identical answers under 8 settings) passes on it; the speed and task checks under the memory cap were not run again, the numbers above are those of 0.8.1.
- **AVX-512 is not required for Qwen4.** The fastest kernels need AVX-512 with VNNI (AMD Zen 4 or later; on Intel, the processors that still have AVX-512). Without it the engine picks its **AVX2 kernel** on its own (it needs AVX2, FMA and F16C). Checked with an executable built without AVX-512: the same outputs, bit for bit, as the AVX-512 kernel, and on Qwen4's Q4_K_M file the same writing speed (10.89 tokens per second against 10.95, no memory cap, PC in use), because writing is limited by memory and the SSD, not by the width of the registers. Reading a prompt is slower (3,267 tokens in 102 s against 86 s). Two limits. The AVX2 kernel covers Q4_K, Q4_0, Q8_0, BF16 and F32: NemoChonk (MXFP4) and experts in Q5_K, Q6_K or IQ4_XS fall back on a simple computation, correct but slow. And it has only run on the test machine, forced with `--kernel avx2`: never on a processor that really lacks AVX-512.
- **Three models**: Qwen4-35B-A3B (Q4_K_M), NemoChonk Nano 95B (MXFP4) and Ming-3.0-audio-tiny (converted by `qk convert`). It is not a general GGUF runner. For Qwen4, experts may also be in Q5_K, Q6_K or IQ4_XS, which is what the Unsloth quantization of the same model mixes (`gates/e5_formats.sh`); these three formats and MXFP4 have an AVX-512 kernel only, a processor without it falls back to the reference computation.
- **Reading a prompt is slow**: 35 to 40 tokens per second for Qwen4, against 66 for llama.cpp, and 28 to 31 for NemoChonk. An agent's first message (thousands of tokens of instructions and tools) therefore waits: for Qwen4, 76 s with the OpenCode setting recommended below, more than 6 minutes without it. For Qwen4 the engine saves that read to disk, so it is paid once (see below).
- **NemoChonk is behind Qwen4 on three points**: its reads are not saved to disk yet, so OpenCode's own first message (10,222 tokens) waits 334 s after every engine start; its MTP module is not supported (3.5 GB, it would not fit under 8 GB with the rest); and its chat template has no "reasoning off" (`low` is the lowest level). Its memory also grows with the conversation: 7.9 GB at 10,500 tokens with the 2.5 GB cache.
- **In an agent loop, the engine reads its own previous answer again** when the client sends it back without its reasoning. After writing a 3,000-token file, the next step waits about 95 s before it starts. The `--keep-reasoning` option below avoids it, at the price of a conversation that keeps the reasoning.
- **Ming's spoken exchange is a first version.** Listening is slower than real time (a 4 s question is heard in 5.3 s). At the first turn, about 17 s pass between the end of the question and the start of the voice, voice loading included (measured once). There is no end-of-speech detection: the Enter key starts and stops the recording. The intonation changes from one piece of the answer to the next. Only a short exchange was measured for memory, and Ming is used from the terminal, not through the API.
- Three speed thresholds I had set myself were not reached (they are listed with the others below).
- One request at a time. No images, no constrained outputs (`response_format`), no forced tool (`tool_choice` other than `none`: the model decides).

## Build

You need Rust (tested with 1.98) on Windows or Linux.

```
cd engine
cargo build --release
```

The executable is `engine/target/release/qk.exe` (`qk` under Linux). The card functions are already compiled in the repository; NVIDIA's `nvcc` is needed only to change `gpu.cu` (`nvcc -ptx -O3 -fmad=false -arch=sm_61 src/gpu.cu -o src/gpu.ptx`).

To serve the API from a rented machine, give it a key: `QK_KEY=<a secret of at least 16 characters> qk --public serve <model.gguf> --port 8001`. Without `--public` the server listens on its own machine only; with it, every request must carry the key.

The model is not in this repository. The files come from `ggml-org/Qwen4-35B-A3B-GGUF` on Hugging Face: the three `Qwen4-35B-A3B-Q4_K_M-0000x-of-00003.gguf` parts and, for the MTP module, `mtp-Qwen4-35B-A3B-Q4_0.gguf`. Give qk the first part; it finds the others. NemoChonk is one file, `NemoChonk-Nano-95B-A7B-Preview-MXFP4.gguf`, published by ggml-org on Hugging Face.

Ming comes from `inclusionAI/Ming-3.0-audio-tiny` on Hugging Face, as original files that qk converts once:

```
qk convert <Ming model directory> <ming.gguf>
qk convert <talker directory> <voice.gguf> q8
```

## Use

Chat in the terminal:

```
qk chat <model.gguf> --reasoning off
```

Open the local OpenAI-compatible API (`http://127.0.0.1:8080/v1`):

```
qk serve <model.gguf>
```

Common options: `--saved <dir>|off` (where the server keeps its saved reads, see below), `--reasoning off|low|high|xhigh`, `--temp`, `--top-k`, `--top-p`, `--max`, `--seed`, `--system`, `--port`, `--cache <GB>` for the memory given to the expert cache (4 by default; the engine takes about 3 GB more) and `--threads <N>` for the number of compute threads (one per core by default).

NemoChonk under 8 GB: `qk serve <NemoChonk.gguf> --cache 2.5`. Its reasoning levels are `low`, `high` and `max`, and its name in the API is `nemochonk-nano-95b-a7b`. The options of the next four paragraphs and the saved reads are for Qwen4, except `--keep-reasoning`, which works with both.

Talking with Ming: `qk chat <ming.gguf> --mic --speak <voice.gguf>`. Press Enter, speak, press Enter again; the answer is written, then said piece by piece, each piece played as soon as it is made (`q` to leave). Without `--mic` you type the question and it answers aloud. `--language fr` sets the language of the voice, `--sound <answer.wav>` also writes the answer to a file, `--silent` plays nothing. `qk speak <voice.gguf> <sound.wav> <text>` says a text into a file.

Several tokens per pass: `--mtp <module.gguf>` joins the model's MTP module. The module proposes the next tokens, the model checks them in the same pass and keeps only those it would have written itself. Settings: `--ahead <N>` (tokens proposed per pass, 2 by default; 0 to propose none), `--sure <P>` (propose only when the module is at least this sure, 0.7 by default), `--shortlist <N>` (the module scores only its N best tokens, 256 by default; 0 for the whole vocabulary).

Reading ahead: `--lookahead <N>` guesses, for each layer, the N experts the next layer will most likely ask for and reads them from the SSD while the current layer computes (6 is the measured optimum; 0, the default, reads nothing ahead). A guess only changes what is in memory when the layer arrives: the answers stay the same, token for token.

Copying from the conversation: `--lookup <N>` proposes up to N tokens per pass when the text being written already appears earlier in the conversation (a file being rewritten, a name repeated), and the model checks them in the same pass. The answers stay the same, token for token. Measured on two files to edit: 9.76 → 11.37 tokens/s without the MTP module, no gain with it (8 is a good setting; 0, the default, copies nothing).

Routing toward the cache (changes the answers): `--prefer-cached <B>` raises by B the router's score of the experts already in memory, so fewer experts are read from the SSD. Under 4 GiB: 8.34 tokens/s without, 9.93 with 0.25, 11.24 with 0.5; measured cost on a 3,267-token text: perplexity +2.1 % and +4.3 %. Off by default (0).

Keeping the reasoning: with `--keep-reasoning`, when an agent sends the conversation back, the server puts each of its own past responses back exactly as the model wrote it, reasoning included, instead of the form the agent sends (reasoning removed). The conversation then extends what is already in memory and only the new messages are read. With OpenCode, after the model wrote a 60-line file: 1,382 tokens re-read in 33.8 s without the option, 28 tokens in 1.3 s with it. The model then sees the reasoning of its earlier turns, which the usual chat template removes, and the conversation grows by that much. Off by default.

### Tools and OpenCode

The API accepts tools in the OpenAI format (`tools`, `tool_calls` answers, `tool` messages), in one block as well as streamed. Tools are shown to the model exactly as the template in its file does, and its calls are returned to the client as JSON, each argument with the type the tool declares.

To plug in OpenCode, an `opencode.json` file at the root of the project you work in is enough. Here is the recommended setting:

```json
{
  "$schema": "https://opencode.ai/config.json",
  "provider": {
    "qk": {
      "npm": "@ai-sdk/openai-compatible",
      "name": "qk (local)",
      "options": { "baseURL": "http://127.0.0.1:8080/v1", "apiKey": "not-needed" },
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

The last three settings shorten the first message, which the engine has to read in full before it answers:

- `permission` removes the tools a local model can do without (web, sub-agents, to-do list, skills). What remains: shell commands (OpenCode asks you before each one), and reading, searching and writing files.
- `agent.title`: OpenCode no longer asks the model for a title for each conversation. That request went before your message.
- `agent.build.prompt`: instructions of a few lines instead of OpenCode's own, which are 2,000 tokens long. Remove this line to keep OpenCode's: that is the "light" setting of the table.

**The first message.** Time between sending your first message and the start of the answer, measured with OpenCode 1.18.31 and the MTP module, the engine restarted before each run (`./gates/p5_demarrage.sh`):

| OpenCode setting | First message | Very first launch | Later launches | First change of folder |
|---|---|---|---|---|
| recommended (short) | 3,430 tokens | 76 s | 4 s | 12 s |
| light | 5,181 tokens | 2 min 41 | 5 s | 34 s |
| none (only the provider) | 12,369 tokens | 6 min 43 | 11 s | 3 min 19 |

The first row was measured on version 0.7.0, the other two on version 0.6.0.

The very first launch reads all the instructions and tools, at the engine's reading speed. After that the engine does not read them again, even after a restart: **it saves its read to disk**.

- While it reads a long conversation start, the engine writes the state of its memory at a few places in the text. When a conversation starts with the same tokens, it reloads the furthest checkpoint and reads only what follows. The reloaded state is the same, bit for bit, as that of a complete read: the answer is the same (`python -I p5_garde.py`).
- OpenCode writes the name of your working folder and today's date in its instructions. Everything after them has to be read again when either changes. With the recommended setting almost nothing comes after.
- The reasoning level is written at the very start of the prompt: a read saved with one `--reasoning` level does not serve another.
- Saved reads live in a `qk-saved` folder next to the model: 0.2 to 1.5 GB each, 6 GB at most, the oldest leave by themselves. They contain the tokens of the start of your conversations. `--saved <dir>` keeps them elsewhere, `--saved off` keeps none.

Within one conversation, later messages only read what is new. Memory grows by about 58 MB per thousand tokens of conversation: with the 4 GB cache, the engine stays under 8 GB up to about 15,000 tokens; beyond that, lower `--cache`.

Other commands, to verify and measure the engine: `qk info`, `qk tok`, `qk verify`, `qk chain`, `qk agree`, `qk template`, `qk bench`, `qk kernels`.

## How it was built and measured

The project moved in phases. Each phase ended with gates: numeric thresholds written down before the work, each measured by a script of this repository. Gates that were not reached are listed as such.

| Phase | Purpose | Result |
|---|---|---|
| 0 | Validate the idea before writing the engine | llama.cpp measured under the same memory cap; expert cache simulated from real traces |
| 1 | A correct engine | 4 gates out of 4: tokenizer, every operation against llama.cpp, same text, OpenAI API |
| 2 | Under 8 GB | 3 gates out of 3: 7.1 GB at most, outputs bit-identical to phase 1, 21 ms of SSD wait per token |
| 3 | Speed | 2 gates out of 5: faster than llama.cpp under 8 GB, but my three speed thresholds were not reached (11.2 tokens/s under the cap; llama.cpp's speed without a cap, for writing and for reading) |
| 4 | MTP (several tokens per pass) | identical text with and without the module; 1.298 times faster when the phase closed, for a threshold of 1.3; 1.33 on the current version |
| 5 | The product | 4 gates out of 4: tools in the API, OpenCode carries a task through, every earlier gate passes again; then the start-up (reads saved to disk) |

Two worksites followed, with their own gates:

| Worksite | Purpose | Result |
|---|---|---|
| Experimental ideas (`e` files) | reading ahead, copying from the conversation, routing toward the cache, keeping the reasoning, three more expert formats | each one measured (see the options above); all are off by default |
| NemoChonk (`n` files) | a 95-billion-parameter model under 8 GB | 6 gates: tokenizer (1,227 texts split identically), MXFP4 kernels (0 difference with the simple computation), agreement with llama.cpp b13526, the 8 GiB protocol, chat, API and OpenCode, and the control battery. One item of the plan was left out: the model's MTP module |
| Ming (`m` and `vm` files) | a model that listens and speaks, under 8 GB | the language model against the official program on an imposed text, the listening side, then the voice in six gates (each stage against the official program, then speed, 8-bit and 4-bit voice files, the end of a sentence), and the whole spoken exchange under a memory cap |
| Common base (`s` files) | one engine for three models, not a Qwen4 engine with additions | 6 gates: the shared computation proven with no model on disk (9 planted errors out of 9 caught), one record sheet of expected outputs per model, and a single battery, `./gates/batterie.sh`, that checks whichever models are present |

Each frozen version passes a control battery (`./gates/batterie.sh` since version 0.8.1, with `./gates/p3_batterie.sh` and `./gates/n6_batterie.sh` for speed and for the checkable tasks; `./gates/p5_3.sh` before that): bit-identical computation, same sampling hence same answer whatever the settings (threads, cache size, kernel), stable speed over three runs, and 8 checkable tasks (Rust code compiled and tested, questions about real files) passed on 3 samplings.

The code in this repository is version 0.8.1, which passed its battery on December 23, 2026 (`./gates/g1_gel.sh`):

- the engine's 29 tests; every fast kernel against the simple computation: 10,243,476 results compared, 0 different;
- each model present returns the outputs written in its record sheet, and the same answer under 8 different settings (threads, cache size, kernel); Ming agrees with its official program as above;
- NemoChonk under the 8 GiB cap: 5.35 tokens/s over three runs (5.33 to 5.36), 7.36 GB at most, same outputs at the three runs; 24 checkable tasks right out of 24;
- Qwen4, on the abliterated file described above, under the 8 GiB cap: 9.92 tokens/s over three runs (9.90 to 9.95), 6.91 GB at most; 23 checkable tasks right out of 24 (the one miss is an answer cut by the token limit).

The original Qwen4 file was not on the test machine any more for version 0.8.1: its numbers at the top of this page, the comparisons with llama.cpp and the two lists below are those of version 0.7.0, which passed the whole battery on December 21, 2026.

Qwen4-35B-A3B:

- tokenizer: 1,208 texts split identically out of 1,208;
- every operation against llama.cpp: under the threshold; same top token as llama.cpp on 93.48 % of 3,267 positions (llama.cpp against itself: 93.48 %);
- chat template: 52 renderings identical out of 52; official OpenAI client: 15 checks out of 15;
- outputs bit-identical to phase 1; same answer under 7 different settings; 24 checkable tasks right out of 24;
- saved read against complete read: same memory, same answer;
- under the 8 GiB cap: 10.65 tokens/s over three runs (10.63 to 10.68), 7.07 GB at most; with the MTP module 14.12 tokens/s, 7.38 GB at most, 20 ms of SSD wait per token, same answers as without the module;
- without a memory limit: 12.70 tokens/s when writing, 3,267 tokens read in 81 s;
- OpenCode's first message with the recommended setting: 76 s at the very first launch, 4 s afterwards.

These speeds are about 2.5 % under those of version 0.6.1, measured two days earlier (10.92, 14.45 and 13.04 tokens/s). The answers are the same, token for token. I have not found the cause; a web browser was open during the 0.7.0 runs.

NemoChonk Nano 95B (`./gates/n6_batterie.sh`):

- MXFP4 and the other kernels against the simple computation: 10,243,476 results compared, 0 different;
- every operation against llama.cpp b13526: under the threshold; same top token on 97.54 % of 3,175 positions; perplexity 4.6543 against 4.6503;
- same answer under 8 different settings (threads, cache size, kernel);
- under the 8 GiB cap: 5.20 tokens/s over three runs (5.19 to 5.20), 7.34 GB at most, same outputs at the three runs;
- 24 checkable tasks right out of 24;
- chat template: 42 renderings identical out of 42; official OpenAI client: 15 checks out of 15; OpenCode task carried through (these three were run on December 20, on the same engine code).

## What is in the repository

| Path | Content |
|---|---|
| `engine/` | the `qk` engine, in Rust: the only part you need to build and run it |
| `gates/` | the scripts that check and measure the engine, one prefix per phase (`p0_` to `p5_`), `e` for the experimental ideas, `n` for NemoChonk, `m` and `vm` for Ming and its voice, `s` for the common base; see [gates/README.md](gates/README.md) |
| `prototypes/` | first attempts at compute kernels in C (AVX2, AVX-512), written before the engine; see [prototypes/README.md](prototypes/README.md) |

The engine's code, comments and messages are in English. The gate scripts are my workshop: their names, comments and output are in French. They are run from the repository root (`./gates/p5_3.sh exact`) and expect llama.cpp b13435 in `dl_llamacpp/` and the model in `dl_qwen4/`; the NemoChonk gates expect llama.cpp b13526 in `dl_llamacpp_b13526/` and the model in `dl_nemochonk/`. Since version 0.8.1 each model's file and expected outputs are written in a record sheet under `gates/empreintes/`, and the Ming gates that replay the official program expect its Python in the `QK_MING_PYTHON` variable.

## License

MIT, see [LICENSE](LICENSE). The Unicode tables in `engine/src/unicode_data.rs` are generated from llama.cpp's (MIT, see [THIRD_PARTY.md](THIRD_PARTY.md)).
