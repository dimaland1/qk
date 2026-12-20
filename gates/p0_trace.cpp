/*
 * Phase 0 — enregistreur d'experts.
 *
 * Fait tourner llama.cpp (bibliothèques officielles b13435, non modifiées) sur
 * le modèle et note, pour chaque mot et chaque couche, les experts choisis par
 * le routeur. llama.cpp expose ce choix sous le nom "ffn_moe_topk-<couche>" à
 * la fonction d'observation cb_eval.
 *
 * Usage :
 *   p0_trace <modele-00001-of-N.gguf> <questions.txt> <sortie.bin> <mots a generer> <dossier des DLL> [threads]
 *
 * questions.txt : une question par bloc, blocs séparés par une ligne "=====".
 *                 La première ligne d'un bloc est sa catégorie (fr, en, code, chat).
 *
 * sortie.bin    : "QKT1", int32 couches, int32 experts par mot, puis par mot :
 *                 int32 n° de question, int32 1 si généré / 0 si lu, puis
 *                 couches x experts int32.
 *
 * Compiler : voir build.ps1 -Phase0
 */
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>

#include "ggml-backend.h"
#include "ggml.h"
#include "llama.h"

struct trace_state {
    int n_layer = 0;
    int n_used = 0;
    int n_tok = 0;                           /* mots du passage en cours */
    std::vector<std::vector<int32_t>> layer; /* [couche] -> n_used x n_tok */
    long bad = 0;
};

static bool on_node(struct ggml_tensor *t, bool ask, void *ud)
{
    static const char key[] = "ffn_moe_topk-";
    const char *name = ggml_get_name(t);
    if (strncmp(name, key, sizeof key - 1) != 0) return ask ? false : true;
    if (ask) return true;

    trace_state *st = (trace_state *)ud;
    int il = atoi(name + sizeof key - 1);
    if (t->type != GGML_TYPE_I32 || il < 0 || il >= st->n_layer || (int)t->ne[0] != st->n_used) {
        st->bad++;
        return true;
    }
    if ((int)t->ne[1] > st->n_tok) st->n_tok = (int)t->ne[1];
    /* Le tenseur est une vue sur le tri complet des 256 experts : ses lignes
       ne sont pas contigues, il faut suivre les pas nb[0] et nb[1]. */
    if (!t->data) { st->bad++; return true; }
    st->layer[il].resize((size_t)t->ne[0] * (size_t)t->ne[1]);
    for (int64_t j = 0; j < t->ne[1]; j++)
        for (int64_t k = 0; k < t->ne[0]; k++)
            memcpy(&st->layer[il][(size_t)(j * t->ne[0] + k)],
                   (const char *)t->data + j * t->nb[1] + k * t->nb[0], sizeof(int32_t));
    return true;
}

static void quiet_log(enum ggml_log_level level, const char *text, void *)
{
    static const bool verbose = getenv("QK_VERBOSE") != nullptr;
    if (verbose || level == GGML_LOG_LEVEL_ERROR || level == GGML_LOG_LEVEL_WARN) fputs(text, stderr);
}

int main(int argc, char **argv)
{
    if (argc < 6) {
        fprintf(stderr, "usage : p0_trace <modele> <questions.txt> <sortie.bin> <mots a generer> <dossier DLL> [threads]\n");
        return 2;
    }
    const char *model_path = argv[1];
    int n_gen = atoi(argv[4]);
    int n_threads = argc > 6 ? atoi(argv[6]) : 6;

    /* questions */
    std::vector<std::pair<std::string, std::string>> qs; /* (catégorie, texte) */
    {
        std::ifstream f(argv[2], std::ios::binary);
        if (!f) { fprintf(stderr, "questions introuvables\n"); return 2; }
        std::string line, cat, body;
        bool first = true;
        auto flush = [&]() {
            if (!body.empty()) qs.push_back({ cat, body });
            cat.clear(); body.clear(); first = true;
        };
        while (std::getline(f, line)) {
            if (!line.empty() && line.back() == '\r') line.pop_back();
            if (line == "=====") { flush(); continue; }
            if (first) { cat = line; first = false; continue; }
            body += line; body += '\n';
        }
        flush();
    }

    llama_log_set(quiet_log, nullptr);
    ggml_backend_load_all_from_path(argv[5]);
    llama_backend_init();

    llama_model_params mp = llama_model_default_params();
    mp.n_gpu_layers = 0;
    /* QK_NO_REPACK=1 : pas de recopie des poids en memoire ordinaire (comme llama-bench --repack 0) */
    if (getenv("QK_NO_REPACK")) mp.use_extra_bufts = false;
    auto t_load0 = std::chrono::steady_clock::now();
    llama_model *model = llama_model_load_from_file(model_path, mp);
    if (!model) { fprintf(stderr, "chargement du modele impossible\n"); return 1; }
    double t_load = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_load0).count();
    const llama_vocab *vocab = llama_model_get_vocab(model);

    trace_state st;
    st.n_layer = llama_model_n_layer(model);
    st.n_used = 8;
    st.layer.resize(st.n_layer);

    llama_context_params cp = llama_context_default_params();
    cp.n_ctx = 4096;
    cp.n_batch = 512;
    cp.n_threads = n_threads;
    cp.n_threads_batch = n_threads * 2;
    /* QK_NO_TRACE=1 : mesure de vitesse seule, sans observer les experts */
    const bool tracing = getenv("QK_NO_TRACE") == nullptr;
    if (tracing) {
        cp.cb_eval = on_node;
        cp.cb_eval_user_data = &st;
    }
    llama_context *ctx = llama_init_from_model(model, cp);
    if (!ctx) { fprintf(stderr, "creation du contexte impossible\n"); return 1; }

    llama_sampler *smpl = llama_sampler_chain_init(llama_sampler_chain_default_params());
    llama_sampler_chain_add(smpl, llama_sampler_init_top_k(20));
    llama_sampler_chain_add(smpl, llama_sampler_init_top_p(0.95f, 1));
    llama_sampler_chain_add(smpl, llama_sampler_init_temp(1.0f));
    llama_sampler_chain_add(smpl, llama_sampler_init_dist(1234));

    FILE *out = fopen(argv[3], "wb");
    if (!out) { fprintf(stderr, "sortie impossible\n"); return 2; }
    int32_t hdr[2] = { st.n_layer, st.n_used };
    fwrite("QKT1", 1, 4, out);
    fwrite(hdr, 4, 2, out);

    /* Pendant la lecture d'une question, llama.cpp ne calcule la derniere couche
       que pour les mots dont il lui faut la sortie (le dernier). Une couche peut
       donc avoir moins de colonnes que de mots : les mots manquants sont notes -1. */
    auto dump = [&](int q, int generated) -> bool {
        std::vector<int32_t> none(st.n_used, -1);
        for (int il = 0; il < st.n_layer; il++) {
            int cols = (int)st.layer[il].size() / st.n_used;
            if (cols == 0 || cols > st.n_tok || (generated && cols != st.n_tok)) {
                fprintf(stderr, "couche %d : %d colonnes recues pour %d mots\n", il, cols, st.n_tok);
                return false;
            }
        }
        for (int t = 0; t < st.n_tok; t++) {
            int32_t h[2] = { q, generated };
            fwrite(h, 4, 2, out);
            for (int il = 0; il < st.n_layer; il++) {
                int cols = (int)st.layer[il].size() / st.n_used;
                int c = t - (st.n_tok - cols);
                fwrite(c >= 0 ? &st.layer[il][(size_t)c * st.n_used] : none.data(), 4, st.n_used, out);
            }
        }
        for (auto &l : st.layer) l.clear();
        st.n_tok = 0;
        return true;
    };

    long total_gen = 0, total_prompt = 0;
    double secs_gen = 0;
    for (int q = 0; q < (int)qs.size(); q++) {
        llama_memory_clear(llama_get_memory(ctx), true);
        std::string text = "<|im_start|>user\n" + qs[q].second + "<|im_end|>\n<|im_start|>assistant\n<think>";
        std::vector<llama_token> toks(text.size() + 16);
        int n = llama_tokenize(vocab, text.c_str(), (int)text.size(), toks.data(), (int)toks.size(), true, true);
        if (n <= 0) { fprintf(stderr, "decoupage en mots impossible\n"); return 1; }
        toks.resize(n);

        if (llama_decode(ctx, llama_batch_get_one(toks.data(), n)) != 0) { fprintf(stderr, "lecture de la question impossible\n"); return 1; }
        if (tracing && !dump(q, 0)) return 1;
        total_prompt += n;

        std::string answer;
        int produced = 0;
        auto t0 = std::chrono::steady_clock::now();
        for (; produced < n_gen; produced++) {
            llama_token id = llama_sampler_sample(smpl, ctx, -1);
            if (llama_vocab_is_eog(vocab, id)) break;
            char piece[256];
            int len = llama_token_to_piece(vocab, id, piece, sizeof piece, 0, true);
            if (len > 0) answer.append(piece, len);
            if (llama_decode(ctx, llama_batch_get_one(&id, 1)) != 0) { fprintf(stderr, "generation interrompue\n"); return 1; }
            if (tracing && !dump(q, 1)) return 1;
        }
        double dt = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        secs_gen += dt;
        total_gen += produced;
        fflush(out);
        printf("[%d/%d] %-5s question %4d mots, reponse %4d mots, %.2f mots/s\n", q + 1, (int)qs.size(),
               qs[q].first.c_str(), n, produced, produced / dt);
        std::string head = answer.substr(0, 160);
        for (char &c : head) if (c == '\n' || c == '\r') c = ' ';
        printf("        debut : %s\n", head.c_str());
        fflush(stdout);
    }
    fclose(out);
    printf("chargement %.1f s | %ld mots lus, %ld mots generes | generation %.2f mots/s%s\n",
           t_load, total_prompt, total_gen, total_gen / secs_gen, tracing ? " (experts observes)" : "");
    if (st.bad) printf("ATTENTION : %ld tenseurs d'experts de forme inattendue\n", st.bad);

    llama_sampler_free(smpl);
    llama_free(ctx);
    llama_model_free(model);
    return 0;
}
