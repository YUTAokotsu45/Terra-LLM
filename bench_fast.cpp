// Prototype : MÊME formule que KreamUpscale (mêmes voisins, mêmes poids, même arrondi),
// mais on ne parcourt que la petite fenêtre de voisins au lieu de 3 lignes entières.
#include <cmath>
#include <algorithm>
#include <vector>
#include <cstdio>
#include <chrono>
#include <cstdlib>
#include "bench_core.h"

static void KreamUpscaleFenetre(const float* src, int w, int h, int ch, float fixed, float* out,
                                float rayon = 0.75f, float puissance = 1.0f) {
    const int S = 2, W = w * S, H = h * S;
    #pragma omp parallel for schedule(static)
    for (int Y = 0; Y < H; Y++) {
        const float y = (Y + 0.5f) / S - 0.5f;
        const int py0 = std::max(0, (int)std::ceil(y - rayon)), py1 = std::min(h - 1, (int)std::floor(y + rayon));
        for (int X = 0; X < W; X++) {
            const float x = (X + 0.5f) / S - 0.5f;
            const int px0 = std::max(0, (int)std::ceil(x - rayon)), px1 = std::min(w - 1, (int)std::floor(x + rayon));
            for (int k = 0; k < ch; k++) {
                float sn = 0.f, so = 0.f;
                for (int py = py0; py <= py1; py++)
                    for (int px = px0; px <= px1; px++) {
                        float dx = x - px, dy = y - py;
                        float d = dx * dx + dy * dy;
                        int v = (int)std::lround(src[(py * w + px) * ch + k] * fixed);
                        float wgt = (puissance == 1.0f) ? 1.0f / (d + 0.0001f) : 1.0f / std::pow(d + 0.0001f, puissance);
                        sn += (float)v * wgt; so += wgt;
                    }
                out[(Y * W + X) * ch + k] = (sn / so) / fixed;
            }
        }
    }
}

int main() {
    struct Res { int w, h; const char* nom; };
    Res tests[] = { {160, 90, "160x90 -> 320x180"}, {320, 180, "320x180 -> 640x360"},
                    {640, 360, "640x360 -> 1280x720"}, {1280, 720, "1280x720 -> 2560x1440"} };
    const int CH = 4;
    for (auto& t : tests) {
        int w = t.w, h = t.h;
        std::vector<float> small((size_t)w * h * CH);
        srand(42);
        for (size_t i = 0; i < small.size(); i++) small[i] = (float)(((i / CH) % w) * 255 / w ^ (rand() & 15));
        std::vector<float> big((size_t)w * 2 * h * 2 * CH), ref(big.size());
        KreamUpscaleFenetre(small.data(), w, h, CH, 1.0f, big.data());   // échauffement
        int iters = 20; double tot = 0, worst = 0;
        for (int i = 0; i < iters; i++) {
            auto t0 = std::chrono::steady_clock::now();
            KreamUpscaleFenetre(small.data(), w, h, CH, 1.0f, big.data());
            double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
            tot += ms; worst = std::max(worst, ms);
        }
        double diff = -1;
        if (w <= 320) {   // vérifie que le résultat est IDENTIQUE à l'original
            KreamUpscale(small.data(), w, h, CH, 1.0f, ref.data());
            diff = 0; for (size_t i = 0; i < big.size(); i++) diff = std::max(diff, (double)std::fabs(big[i] - ref[i]));
        }
        printf("%-24s moy %8.2f ms  max %8.2f ms   ecart max vs original : %s\n", t.nom, tot / iters, worst,
               diff < 0 ? "(non verifie)" : (std::to_string(diff)).c_str());
    }
}
