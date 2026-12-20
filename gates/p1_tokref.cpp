/*
 * Phase 1 — référence de la porte P1.1 : le découpage en mots de llama.cpp b13435.
 *
 * Lit le même corpus que `qk tok` (enregistrements « longueur sur 4 octets, puis
 * le texte ») et écrit le même format (une ligne de numéros par texte).
 *
 * Usage : p1_tokref <modele.gguf> <corpus> <sortie> <dossier des DLL> [special]
 */
#include "llama.h"
#include "ggml-backend.h"

#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

static void quiet(enum ggml_log_level, const char *, void *) {}

int main(int argc, char **argv)
{
    if (argc < 5) { fprintf(stderr, "usage : p1_tokref <modele.gguf> <corpus> <sortie> <dossier des DLL> [special]\n"); return 2; }
    const bool special = argc > 5 && strcmp(argv[5], "special") == 0;

    llama_log_set(quiet, nullptr);
    llama_backend_init();
    ggml_backend_load_all_from_path(argv[4]);

    llama_model_params mp = llama_model_default_params();
    mp.vocab_only = true;
    llama_model *model = llama_model_load_from_file(argv[1], mp);
    if (!model) { fprintf(stderr, "chargement du vocabulaire impossible\n"); return 1; }
    const llama_vocab *vocab = llama_model_get_vocab(model);

    FILE *in = fopen(argv[2], "rb");
    FILE *out = fopen(argv[3], "wb");
    if (!in || !out) { fprintf(stderr, "fichier inaccessible\n"); return 1; }

    std::string text;
    std::vector<llama_token> ids;
    uint32_t len;
    long texts = 0, words = 0;
    while (fread(&len, 4, 1, in) == 1) {
        text.resize(len);
        if (len && fread(&text[0], 1, len, in) != len) { fprintf(stderr, "corpus tronque\n"); return 1; }
        ids.resize(len + 16);
        int n = llama_tokenize(vocab, text.data(), (int32_t)len, ids.data(), (int32_t)ids.size(), false, special);
        if (n < 0) {
            ids.resize((size_t)-n);
            n = llama_tokenize(vocab, text.data(), (int32_t)len, ids.data(), (int32_t)ids.size(), false, special);
        }
        if (n < 0) { fprintf(stderr, "decoupage refuse pour le texte %ld\n", texts); return 1; }
        for (int i = 0; i < n; i++) fprintf(out, i ? " %d" : "%d", ids[i]);
        fputc('\n', out);
        texts++;
        words += n;
    }
    fclose(out);
    printf("%ld textes, %ld mots, vocabulaire de %d\n", texts, words, llama_vocab_n_tokens(vocab));
    return 0;
}
