/*
 * Phase 1 — référence de la porte P1.2 : valeurs intermédiaires de llama.cpp b13435.
 *
 * Fait lire un texte au modèle et enregistre les tenseurs demandés, par leur nom
 * dans le graphe de llama.cpp. Un nom terminé par « * » est un préfixe.
 *
 * Fichier produit : suite d'enregistrements
 *   u32 longueur du nom, nom, u32 type (0 = f32, 1 = i32), 4 × i64 dimensions, données.
 * Le premier enregistrement, « tokens », contient les numéros des mots lus.
 *
 * Usage : p1_dump <modele.gguf> <texte.txt> <sortie.bin> <dossier des DLL> <noms,separes,par,des,virgules> [threads]
 */
#include "llama.h"
#include "ggml.h"
#include "ggml-backend.h"

#include <cstdint>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

struct State {
    std::vector<std::string> names;
    FILE *out = nullptr;
    int written = 0;
    std::vector<int32_t> ids; /* le texte, pour savoir quel est le vrai mot suivant */
    int64_t pos = 0;          /* position du premier mot du paquet en cours */
};

static void quiet(enum ggml_log_level, const char *, void *) {}

static bool wanted(const State &st, const char *name)
{
    const size_t len = strlen(name);
    for (const auto &n : st.names) {
        if (n.empty()) continue;
        if (n.back() == '*') {            /* « debut* » : tout ce qui commence ainsi */
            if (strncmp(name, n.c_str(), n.size() - 1) == 0) return true;
        } else if (n.front() == '*') {    /* « *fin » : tout ce qui finit ainsi */
            if (len >= n.size() - 1 && strcmp(name + len - (n.size() - 1), n.c_str() + 1) == 0) return true;
        } else if (n == name) return true;
    }
    return false;
}

static void write_record(FILE *out, const char *name, uint32_t type, const int64_t ne[4], const void *data, size_t bytes)
{
    uint32_t len = (uint32_t)strlen(name);
    fwrite(&len, 4, 1, out);
    fwrite(name, 1, len, out);
    fwrite(&type, 4, 1, out);
    fwrite(ne, 8, 4, out);
    fwrite(data, 1, bytes, out);
}

static bool on_node(struct ggml_tensor *t, bool ask, void *user)
{
    State *st = (State *)user;
    if (!wanted(*st, t->name)) return ask ? false : true;
    if (ask) return true;
    if (strcmp(t->name, "result_output") == 0 && t->type == GGML_TYPE_F32) {
        /* Les notes de tous les mots du vocabulaire : trop gros. On garde, par position,
           le mot prefere (« top1 ») et son avance sur le deuxieme (« marge »). */
        const int64_t nv = t->ne[0], nt = t->ne[1];
        std::vector<int32_t> best((size_t)nt);
        std::vector<float> gap((size_t)nt), logp((size_t)nt, 0.0f);
        for (int64_t i = 0; i < nt; i++) {
            const float *col = (const float *)((const char *)t->data + i * t->nb[1]);
            int64_t b = 0;
            for (int64_t j = 1; j < nv; j++) if (col[j] > col[b]) b = j;
            float second = -INFINITY;
            for (int64_t j = 0; j < nv; j++) if (j != b && col[j] > second) second = col[j];
            best[(size_t)i] = (int32_t)b;
            gap[(size_t)i] = col[b] - second;
            /* logarithme de la probabilite donnee au vrai mot suivant */
            const size_t next = (size_t)(st->pos + i + 1);
            if (next < st->ids.size()) {
                double sum = 0.0;
                for (int64_t j = 0; j < nv; j++) sum += exp((double)(col[j] - col[b]));
                logp[(size_t)i] = (float)((double)(col[st->ids[next]] - col[b]) - log(sum));
            }
        }
        st->pos += nt;
        const int64_t ne[4] = { nt, 1, 1, 1 };
        write_record(st->out, "top1", 1, ne, best.data(), best.size() * 4);
        write_record(st->out, "marge", 0, ne, gap.data(), gap.size() * 4);
        write_record(st->out, "logp", 0, ne, logp.data(), logp.size() * 4);
        st->written += 3;
        return true;
    }
    if (t->type != GGML_TYPE_F32 && t->type != GGML_TYPE_I32) {
        fprintf(stderr, "%s : type %s non enregistre\n", t->name, ggml_type_name(t->type));
        return true;
    }
    /* Le tenseur peut etre une vue a pas irreguliers : on recopie element par element. */
    std::vector<uint32_t> flat((size_t)(t->ne[0] * t->ne[1] * t->ne[2] * t->ne[3]));
    size_t k = 0;
    for (int64_t i3 = 0; i3 < t->ne[3]; i3++)
        for (int64_t i2 = 0; i2 < t->ne[2]; i2++)
            for (int64_t i1 = 0; i1 < t->ne[1]; i1++)
                for (int64_t i0 = 0; i0 < t->ne[0]; i0++)
                    memcpy(&flat[k++], (const char *)t->data + i0 * t->nb[0] + i1 * t->nb[1] + i2 * t->nb[2] + i3 * t->nb[3], 4);
    write_record(st->out, t->name, t->type == GGML_TYPE_F32 ? 0 : 1, t->ne, flat.data(), flat.size() * 4);
    st->written++;
    return true;
}

int main(int argc, char **argv)
{
    if (argc < 6) { fprintf(stderr, "usage : p1_dump <modele.gguf> <texte.txt> <sortie.bin> <dossier des DLL> <noms> [threads]\n"); return 2; }
    const int threads = argc > 6 ? atoi(argv[6]) : 6;

    State st;
    for (char *tok = strtok(argv[5], ","); tok; tok = strtok(nullptr, ",")) st.names.push_back(tok);

    std::string text;
    {
        FILE *f = fopen(argv[2], "rb");
        if (!f) { fprintf(stderr, "texte inaccessible\n"); return 1; }
        char buf[4096];
        size_t n;
        while ((n = fread(buf, 1, sizeof buf, f)) > 0) text.append(buf, n);
        fclose(f);
    }

    if (!getenv("QK_VERBOSE")) llama_log_set(quiet, nullptr);
    llama_backend_init();
    ggml_backend_load_all_from_path(argv[4]);

    llama_model_params mp = llama_model_default_params();
    mp.n_gpu_layers = 0;
    mp.use_extra_bufts = false; /* pas de recopie des poids en memoire ordinaire */
    llama_model *model = llama_model_load_from_file(argv[1], mp);
    if (!model) { fprintf(stderr, "chargement du modele impossible\n"); return 1; }
    const llama_vocab *vocab = llama_model_get_vocab(model);

    std::vector<llama_token> ids(text.size() + 16);
    int n = llama_tokenize(vocab, text.data(), (int32_t)text.size(), ids.data(), (int32_t)ids.size(), false, true);
    if (n <= 0) { fprintf(stderr, "decoupage impossible\n"); return 1; }
    ids.resize((size_t)n);

    st.out = fopen(argv[3], "wb");
    if (!st.out) { fprintf(stderr, "sortie inaccessible\n"); return 1; }
    const int64_t ne[4] = { n, 1, 1, 1 };
    write_record(st.out, "tokens", 1, ne, ids.data(), ids.size() * 4);
    st.ids.assign(ids.begin(), ids.end());

    llama_context_params cp = llama_context_default_params();
    cp.n_ctx = (uint32_t)n + 64;
    cp.n_batch = (uint32_t)n;
    /* QK_UBATCH : nombre de mots traites a la fois (par defaut, tout le texte d'un coup). */
    cp.n_ubatch = getenv("QK_UBATCH") ? (uint32_t)atoi(getenv("QK_UBATCH")) : (uint32_t)n;
    cp.n_threads = threads;
    cp.n_threads_batch = threads;
    cp.cb_eval = on_node;
    cp.cb_eval_user_data = &st;
    llama_context *ctx = llama_init_from_model(model, cp);
    if (!ctx) { fprintf(stderr, "contexte impossible\n"); return 1; }

    /* QK_TOUT : demander la sortie du modele a chaque position, pas seulement a la derniere. */
    llama_batch batch = llama_batch_init(n, 0, 1);
    for (int i = 0; i < n; i++) {
        batch.token[i] = ids[(size_t)i];
        batch.pos[i] = i;
        batch.n_seq_id[i] = 1;
        batch.seq_id[i][0] = 0;
        batch.logits[i] = (getenv("QK_TOUT") != nullptr) || i == n - 1;
    }
    batch.n_tokens = n;
    if (llama_decode(ctx, batch) != 0) { fprintf(stderr, "calcul refuse\n"); return 1; }
    fclose(st.out);
    printf("%d mots lus, %d tenseurs enregistres\n", n, st.written);
    return 0;
}
