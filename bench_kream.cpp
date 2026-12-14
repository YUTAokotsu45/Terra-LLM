// bench_kream.cpp — Benchmark de KreamVinci (super-résolution x2) en C++ pur, sans Python.
// Les fonctions Kream ci-dessous sont COPIÉES telles quelles depuis kream_engine
// (seuls __declspec(dllexport) et pybind11 sont retirés). Aucune logique modifiée.
#include <cmath>
#include <algorithm>
#include <vector>
#include <cstdint>
#include <cstdio>
#include <chrono>
#include <cstdlib>

struct Point {
    float x; float y; int cluster; int raduis; int top3[3]; int value; char label;
};

float KreamRegression(float test_x, float test_y, Point* dataset,
                      int size_dataset, float search_radius = 300.0, float param = 1.0f) {
    static thread_local std::vector<float> neighboor_dist;
    static thread_local std::vector<int> neighboor_value;
    neighboor_dist.clear();
    neighboor_value.clear();
    for (int index = 0; index < size_dataset; index++) {
        if (test_x < dataset[index].x - search_radius || test_x > dataset[index].x + search_radius ||
            test_y < dataset[index].y - search_radius || test_y > dataset[index].y + search_radius) {
            continue;
        } else {
            float dx = test_x - dataset[index].x;
            float dy = test_y - dataset[index].y;
            float distance = (dx * dx) + (dy * dy);
            neighboor_dist.push_back(distance);
            neighboor_value.push_back(dataset[index].value);
        }
    }
    if (neighboor_dist.empty()) return dataset[0].value;
    float sigma_neigh = 0.0f, sigma_one = 0.0f;
    for (size_t i = 0; i < neighboor_dist.size(); i++) {
        float weight = 1.0f / std::pow(neighboor_dist[i] + 0.0001f, param);
        sigma_neigh += static_cast<float>(neighboor_value[i]) * weight;
        sigma_one += weight;
    }
    if (sigma_one == 0.0f) return dataset[0].value;
    return sigma_neigh / sigma_one;
}

static const int   KREAM_SCALE  = 2;
static const float KREAM_RADIUS = 0.75f;

static void KreamUpscale(const float* src, int w, int h, int ch, float fixed, float* out,
                         float rayon = KREAM_RADIUS, float puissance = 1.0f) {
    const int S = KREAM_SCALE;
    const int W = w * S, H = h * S;
    const int total_pixels = w * h;
    std::vector<std::vector<Point>> pts(ch);
    for (int k = 0; k < ch; k++) pts[k].reserve(total_pixels);
    for (int i = 0; i < total_pixels; i++) {
        float x = static_cast<float>(i % w);
        float y = static_cast<float>(i / w);
        for (int k = 0; k < ch; k++) {
            int v = static_cast<int>(std::lround(src[i * ch + k] * fixed));
            pts[k].push_back({x, y, 0, 0, {}, v, static_cast<char>('0' + k)});
        }
    }
    const int r = static_cast<int>(std::ceil(rayon));
    for (int index = 0; index < H * W; index++) {
        int X = index % W;
        int Y = index / W;
        float x = (X + 0.5f) / S - 0.5f;
        float y = (Y + 0.5f) / S - 0.5f;
        const int yi    = std::min(h - 1, std::max(0, static_cast<int>(std::lround(y))));
        const int y_min = std::max(0,     yi - r);
        const int y_max = std::min(h - 1, yi + r);
        const int start = y_min * w;
        const int count = (y_max - y_min + 1) * w;
        for (int k = 0; k < ch; k++)
            out[index * ch + k] = KreamRegression(x, y, pts[k].data() + start, count, rayon, puissance) / fixed;
    }
}

static void KreamErrorMap(const float* small, int w, int h, int ch, const float* big, float* err) {
    const int S = KREAM_SCALE, W = w * S;
    const float inv = 1.0f / (S * S);
    for (int y = 0; y < h; y++)
        for (int x = 0; x < w; x++)
            for (int k = 0; k < ch; k++) {
                float sum = 0.f;
                for (int dy = 0; dy < S; dy++)
                    for (int dx = 0; dx < S; dx++)
                        sum += big[((y * S + dy) * W + (x * S + dx)) * ch + k];
                err[(y * w + x) * ch + k] = small[(y * w + x) * ch + k] - sum * inv;
            }
}

// Pipeline complet de KreamVinci (sans chargement de fichier ni Python)
static void VinciCore(const std::vector<float>& small, int w, int h, int CH, int ibp_iter,
                      std::vector<float>& big) {
    KreamUpscale(small.data(), w, h, CH, 1.0f, big.data());
    std::vector<float> err(small.size());
    std::vector<float> correction(big.size());
    for (int it = 0; it < ibp_iter; it++) {
        KreamErrorMap(small.data(), w, h, CH, big.data(), err.data());
        KreamUpscale(err.data(), w, h, CH, 16.0f, correction.data());
        for (size_t i = 0; i < big.size(); i++) big[i] += correction[i];
    }
}

static double ms_since(std::chrono::steady_clock::time_point t0) {
    return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
}

int main(int argc, char** argv) {
    // Résolutions SOURCE testées (sortie = x2)
    struct Res { int w, h; const char* nom; };
    Res tests[] = { {160, 90, "160x90 -> 320x180"}, {320, 180, "320x180 -> 640x360"},
                    {640, 360, "640x360 -> 1280x720"}, {1280, 720, "1280x720 -> 2560x1440"} };
    const int CH = 4;                 // RGBA comme KreamVinci
    int max_tests = (argc > 1) ? atoi(argv[1]) : 4;

    printf("%-24s %8s | %12s %12s | %12s\n", "Resolution", "iters", "Upscale moy", "Upscale max", "Vinci (IBP=2)");
    for (int t = 0; t < max_tests; t++) {
        int w = tests[t].w, h = tests[t].h;
        std::vector<float> small((size_t)w * h * CH);
        srand(42);
        for (size_t i = 0; i < small.size(); i++)                       // image synthétique : dégradé + bruit
            small[i] = (float)(((i / CH) % w) * 255 / w ^ (rand() & 15));
        std::vector<float> big((size_t)w * 2 * h * 2 * CH);

        int iters = (w <= 160) ? 20 : (w <= 320) ? 10 : (w <= 640) ? 3 : 1;
        // échauffement
        KreamUpscale(small.data(), w, h, CH, 1.0f, big.data());

        double total = 0, worst = 0;
        for (int i = 0; i < iters; i++) {
            auto t0 = std::chrono::steady_clock::now();
            KreamUpscale(small.data(), w, h, CH, 1.0f, big.data());
            double ms = ms_since(t0);
            total += ms; worst = std::max(worst, ms);
        }
        auto t0 = std::chrono::steady_clock::now();
        VinciCore(small, w, h, CH, 2, big);
        double vinci = ms_since(t0);

        printf("%-24s %8d | %9.1f ms %9.1f ms | %9.1f ms\n", tests[t].nom, iters, total / iters, worst, vinci);
        fflush(stdout);
    }
    return 0;
}
