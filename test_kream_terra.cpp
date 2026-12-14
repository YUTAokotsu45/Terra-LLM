// Test Kream x Terra : HR -> /2 -> (bilineaire | Kream | KreamVinci) -> Terra (bords + nettete) -> PSNR
// Kream : copie telle quelle de bench_kream.cpp ; Terra : fonctions de stochatique.cpp
#include <cmath>
#include <algorithm>
#include <vector>
#include <cstdint>
#include <cstdio>
#include <chrono>
#include <cstdlib>
#define STB_IMAGE_IMPLEMENTATION
#include "stb_image.h"
#define STB_IMAGE_WRITE_IMPLEMENTATION
#include "stb_image_write.h"

// Taille de l'image testee (paire). Change ici, ou compile avec -DIMG_H=... -DIMG_W=...
#ifndef IMG_H
#define IMG_H 250
#endif
#ifndef IMG_W
#define IMG_W 444
#endif
constexpr int H_IN = IMG_H;
constexpr int W_IN = IMG_W;

// ───────────── Kream (bench_kream.cpp) ─────────────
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


// ───────────── Terra (stochatique.cpp) ─────────────
// Carte des bords : force du bord de chaque pixel (meme taille que l'image)
void BorderRECON(const unsigned char* img, int nb_canaux, float bords[H_IN * W_IN]) {
    const float kernel[3][3] = { {-1, -1, -1}, {-1, 8, -1}, {-1, -1, -1} };

    for (int y = 0; y < H_IN; y++) {
        for (int x = 0; x < W_IN; x++) {
            float somme = 0.f;

            for (int ky = -1; ky <= 1; ky++) {
                for (int kx = -1; kx <= 1; kx++) {
                    // Coordonnees bloquees dans l'image (padding par recopie du bord)
                    int yy = y + ky;  yy = yy < 0 ? 0 : (yy >= H_IN ? H_IN - 1 : yy);
                    int xx = x + kx;  xx = xx < 0 ? 0 : (xx >= W_IN ? W_IN - 1 : xx);

                    // Luminosite du pixel voisin, entre 0 et 1
                    const unsigned char* p = img + (yy * W_IN + xx) * nb_canaux;
                    float gris = (nb_canaux >= 3)
                        ? (0.299f * p[0] + 0.587f * p[1] + 0.114f * p[2]) / 255.f
                        : p[0] / 255.f;

                    somme += kernel[ky + 1][kx + 1] * gris;
                }
            }

            // Le kernel donne + d'un cote du bord et - de l'autre :
            // la valeur absolue garde seulement la FORCE du bord
            bords[y * W_IN + x] = std::fabs(somme);
        }
    }
}

void GaussianBlur(const float in[H_IN * W_IN], float out[H_IN * W_IN], int K_size, float sigma) {
    int centre = K_size / 2;
    std::vector<float> kernel(K_size * K_size);
    float somme = 0.0f;

    // 1. Générer le noyau gaussien (de taille K_size x K_size)
    for (int ky = 0; ky < K_size; ++ky) {
        for (int kx = 0; kx < K_size; ++kx) {
            float dx = static_cast<float>(kx - centre);
            float dy = static_cast<float>(ky - centre);
            
            // Correction : addition (+) des carrés et non soustraction
            float poids = std::exp(-(dx * dx + dy * dy) / (2.0f * sigma * sigma));
            kernel[ky * K_size + kx] = poids;
            somme += poids;
        }
    }

    // 2. Normaliser le noyau (diviser par somme, pas par 2)
    for (int i = 0; i < K_size * K_size; ++i) {
        kernel[i] /= somme;
    }

    for (int y = 0; y < H_IN; ++y) {
        for (int x = 0; x < W_IN; ++x) {
            float somme = 0.f ;
            for (int kx = 0 ; kx < K_size ; kx ++) {
                for (int ky = 0 ; ky < K_size ; ky ++) {
                    int voisin_y = std::clamp(y + (ky - centre), 0, H_IN - 1);
                    int voisin_x = std::clamp(x + (kx - centre), 0, W_IN - 1);

                    float pixel = in[voisin_y * W_IN + voisin_x] ;
                    float poids = kernel[ky * K_size + kx] ; 

                    somme += pixel * poids ;
                }
            }

            out[y * W_IN + x] = somme ; 
        }
    }
}

void Affine (
    float bords[H_IN * W_IN], float outg[H_IN * W_IN], 
    float ing[H_IN * W_IN] , float strenght, 
    float out[H_IN * W_IN]
) {

    for (int i = 0 ; i < H_IN * W_IN ; i ++) {
        float detail = ing[i] - outg[i] ; 
        float result = ing[i] + strenght * detail * bords[i] ; 
        result = std::clamp(result, 0.f, 1.f);
        out[i] = result ; 
    }
}

void HSVPipe (
    const float img[3][H_IN * W_IN], float pixel_out[3][H_IN * W_IN],
    float contraste, float luminosite, float gamma, float k, float temperature
) {
    for (int i = 0 ; i < H_IN * W_IN ; i++ ) {
        
        float r = img[0][i] * (1 + temperature) ;
        float g = img[1][i] ;
        float b = img[2][i] * (1 - temperature) ; 

        r = std::pow(r, gamma) ; 
        g = std::pow(g, gamma) ; 
        b = std::pow(b, gamma) ; 
            
        r = contraste * (r - 0.5f) + 0.5f + luminosite ;
        g = contraste * (g - 0.5f) + 0.5f + luminosite ;
        b = contraste * (b - 0.5f) + 0.5f + luminosite ; 

        float gris = 0.299f * r + 0.587f * g + 0.114f * b;

        r = std::clamp(gris + (r - gris) * k, 0.0f, 1.0f);
        g = std::clamp(gris + (g - gris) * k, 0.0f, 1.0f);
        b = std::clamp(gris + (b - gris) * k, 0.0f, 1.0f);

        pixel_out[0][i] = r ; 
        pixel_out[1][i] = g ;
        pixel_out[2][i] = b ;
    }
}

void NetUpgrade (
    const float in[H_IN * W_IN], 
    float out[H_IN * W_IN], 
    int K_size,      // Taille du noyau (ex: 3 ou 5)
    float sigma,     // Rayon du flou (ex: 1.0f)
    float intensite,
    float untounch   // Seuil anti-bruit (ex: 0.02f)
) {
    std::vector<float> temp(H_IN * W_IN); 
    GaussianBlur(in, temp.data(), K_size, sigma) ;

    for (int i = 0 ; i < H_IN * W_IN ; i ++) {
        float detail = in[i] - temp[i]; // <-- Original moins Flou

        // Detail trop petit = probablement du bruit : on ne touche pas
        if (std::fabs(detail) < untounch) {
            out[i] = in[i];
            continue;
        }

        float net = in[i] + intensite * detail ;
        out[i] = std::clamp(net, 0.0f, 1.0f);
    }
}


// ───────────── Outils du test ─────────────
using Img = float[3][H_IN * W_IN];
static Img hr, bili, kream_img, vinci, sortie, floue;
static float bords[H_IN * W_IN];

double PSNR(const Img& a, const Img& b) {
    double m = 0; for (int c = 0; c < 3; c++) for (int i = 0; i < H_IN * W_IN; i++) { double d = a[c][i] - b[c][i]; m += d * d; }
    m /= 3.0 * H_IN * W_IN; return 10 * std::log10(1.0 / m);
}
void Ecrire(const char* nom, const Img& im) {
    static unsigned char o[H_IN * W_IN * 3];
    for (int i = 0; i < H_IN * W_IN; i++) for (int c = 0; c < 3; c++) o[i*3+c] = (unsigned char)(std::clamp(im[c][i], 0.f, 1.f) * 255.f + 0.5f);
    stbi_write_png(nom, W_IN, H_IN, 3, o, W_IN * 3);
}
static double ms(std::chrono::steady_clock::time_point t0) { return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count(); }

// Terra sans l'etape couleurs : bords puis nettete
double Terra(const Img& in, Img& out, float force, float intensite, float seuil, bool couleurs = false) {
    auto t0 = std::chrono::steady_clock::now();
    static unsigned char oct[H_IN * W_IN * 3];
    static Img e1;
    for (int i = 0; i < H_IN * W_IN; i++) for (int c = 0; c < 3; c++) oct[i*3+c] = (unsigned char)(std::clamp(in[c][i], 0.f, 1.f) * 255.f + 0.5f);
    BorderRECON(oct, 3, bords);
    for (int c = 0; c < 3; c++) { GaussianBlur(in[c], floue[c], 5, 1.1f); Affine(bords, floue[c], (float*)in[c], force, e1[c]); }
    static Img e2;
    if (couleurs) HSVPipe(e1, e2, 1.18f, 0.01f, 0.92f, 1.25f, 0.04f);   // tes reglages couleurs
    else for (int c = 0; c < 3; c++) for (int i = 0; i < H_IN * W_IN; i++) e2[c][i] = e1[c][i];
    for (int c = 0; c < 3; c++) NetUpgrade(e2[c], out[c], 3, 1.0f, intensite, seuil);
    return ms(t0);
}

int main(int argc, char** argv) {
    const char* entree = argc > 1 ? argv[1] : "jeu.png";   // image haute resolution (la verite)
    const char* pre    = argc > 2 ? argv[2] : "jeu";       // prefixe des images ecrites
    int w, h, n; unsigned char* px = stbi_load(entree, &w, &h, &n, 3);
    if (!px || w < W_IN || h < H_IN) { printf("image invalide\n"); return 1; }
    for (int y = 0; y < H_IN; y++) for (int x = 0; x < W_IN; x++) for (int c = 0; c < 3; c++) hr[c][y*W_IN+x] = px[(y*w+x)*3+c] / 255.f;
    stbi_image_free(px);

    // Basse resolution : moyenne 2x2 (le meme modele que KreamErrorMap)
    const int sw = W_IN / 2, sh = H_IN / 2;
    std::vector<float> small((size_t)sw * sh * 3);   // entrelace, 0..255 (format de Kream)
    for (int y = 0; y < sh; y++) for (int x = 0; x < sw; x++) for (int c = 0; c < 3; c++)
        small[(y*sw+x)*3+c] = 255.f * 0.25f * (hr[c][(2*y)*W_IN+2*x] + hr[c][(2*y)*W_IN+2*x+1] + hr[c][(2*y+1)*W_IN+2*x] + hr[c][(2*y+1)*W_IN+2*x+1]);

    // Bilineaire
    for (int y = 0; y < H_IN; y++) for (int x = 0; x < W_IN; x++) {
        float sy = (y+0.5f)/2.f-0.5f, sx = (x+0.5f)/2.f-0.5f; int y0 = (int)std::floor(sy), x0 = (int)std::floor(sx); float fy = sy-y0, fx = sx-x0;
        int a0 = std::clamp(y0,0,sh-1), a1 = std::clamp(y0+1,0,sh-1), b0 = std::clamp(x0,0,sw-1), b1 = std::clamp(x0+1,0,sw-1);
        for (int c = 0; c < 3; c++) bili[c][y*W_IN+x] = ((small[(a0*sw+b0)*3+c]*(1-fx)+small[(a0*sw+b1)*3+c]*fx)*(1-fy)+(small[(a1*sw+b0)*3+c]*(1-fx)+small[(a1*sw+b1)*3+c]*fx)*fy)/255.f;
    }

    // Kream seul et KreamVinci (IBP = 2)
    std::vector<float> big((size_t)W_IN * H_IN * 3);
    auto t0 = std::chrono::steady_clock::now();
    KreamUpscale(small.data(), sw, sh, 3, 1.0f, big.data());
    double t_kream = ms(t0);
    for (int i = 0; i < H_IN * W_IN; i++) for (int c = 0; c < 3; c++) kream_img[c][i] = big[i*3+c] / 255.f;
    t0 = std::chrono::steady_clock::now();
    VinciCore(small, sw, sh, 3, 2, big);
    double t_vinci = ms(t0);
    for (int i = 0; i < H_IN * W_IN; i++) for (int c = 0; c < 3; c++) vinci[c][i] = big[i*3+c] / 255.f;

    char nom[128];
    printf("=== %s (%dx%d -> %dx%d) ===\n", entree, sw, sh, W_IN, H_IN);
    printf("Bilineaire seul              : %.2f dB\n", PSNR(bili, hr));
    printf("Kream seul                   : %.2f dB   (%.1f ms)\n", PSNR(kream_img, hr), t_kream);
    printf("KreamVinci (IBP 2)           : %.2f dB   (%.1f ms)\n", PSNR(vinci, hr), t_vinci);
    struct P { const char* nom; float f, net; bool coul; };
    const P ps[] = {
        {"bords 0.3, net 0    , SANS couleurs", 0.3f, 0.f,  false},
        {"bords 0.3, net 0    , AVEC couleurs", 0.3f, 0.f,  true},
        {"bords 1.6, net 0.6  , SANS couleurs", 1.6f, 0.6f, false},
        {"bords 1.6, net 0.6  , AVEC couleurs", 1.6f, 0.6f, true},
        {"bords 0  , net 0    , AVEC couleurs", 0.f,  0.f,  true},   // couleurs seules
    };
    double best = -1; float bestf = 0, bestn = 0;
    for (const P& q : ps) {
        double tt = Terra(vinci, sortie, q.f, q.net, 0.02f, q.coul); double p = PSNR(sortie, hr);
        printf("Vinci x Terra (%s) : %.2f dB (%.1f ms)\n", q.nom, p, tt);
        if (p > best) { best = p; bestf = q.f; bestn = q.net; }
    }
    Terra(vinci, sortie, 1.6f, 0.6f, 0.02f, true);
    snprintf(nom, sizeof nom, "%s_4_vinci_terra_couleurs.png", pre); Ecrire(nom, sortie);

    snprintf(nom, sizeof nom, "%s_0_vrai.png", pre); Ecrire(nom, hr);
    snprintf(nom, sizeof nom, "%s_1_bili.png", pre); Ecrire(nom, bili);
    snprintf(nom, sizeof nom, "%s_2_vinci.png", pre); Ecrire(nom, vinci);
    Terra(vinci, sortie, bestf, bestn, 0.02f);
    snprintf(nom, sizeof nom, "%s_3_vinci_terra.png", pre); Ecrire(nom, sortie);
    return 0;
}
