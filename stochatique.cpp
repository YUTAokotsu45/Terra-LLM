#include <cstdint>
#include <random>
#include <cstdio>
#include <cmath>
#include <random>
#include <vector>
#include <algorithm>
#include <chrono>
#include <immintrin.h>
#include <windows.h>
#include <fcntl.h>
#include <io.h>        // Windows : _open, _read, _close (pas de <unistd.h>)
#include <sys/stat.h>
#include <vector>
#include <cmath>

// stb : lecture / ecriture d'images (un seul .h chacun)
#define STB_IMAGE_IMPLEMENTATION
#include "stb_image.h"
#define STB_IMAGE_WRITE_IMPLEMENTATION
#include "stb_image_write.h"

// ── La SEULE ligne à changer pour la précision ──
constexpr int N    = 4096 ;     // bits par flux
constexpr int MOTS = N / 64 ;   // mots de 64 bits

struct Flux { uint64_t bits[MOTS] ; } ;

constexpr int L_IN    = 16;   // longueur de la séquence d'entrée
constexpr int K       = 3;    // taille du kernel (fenêtre glissante)

// ── Conv 2D ──
// Taille de l'image testee (paire). Change ici, ou compile avec -DIMG_H=... -DIMG_W=...
#ifndef IMG_H
#define IMG_H 250
#endif
#ifndef IMG_W
#define IMG_W 444
#endif
constexpr int H_IN = IMG_H;  // hauteur de l'image d'entree
constexpr int W_IN = IMG_W;  // largeur de l'image d'entree

constexpr int Channel = 4 ; 
int R = 1 ; 
constexpr int Ky = 3;      // hauteur du kernel
constexpr int Kx = 3;      // largeur du kernel

constexpr int H_OUT = H_IN - Ky + 1; // 254 (sans padding, stride = 1)
constexpr int W_OUT = W_IN - Kx + 1; // 254

constexpr int POOL2D = 2;                // MaxPool 2D sur des carres 2x2
constexpr int PH_OUT = H_OUT / POOL2D;   // 127
constexpr int PW_OUT = W_OUT / POOL2D;   // 127

constexpr int FILTRES = 4;    // nombre de filtres différents
constexpr int L_OUT   = L_IN - K + 1; // 14 (sans padding, stride = 1)

constexpr int POOL   = 4;
constexpr int L_POOL = L_OUT / POOL; // 3

constexpr int ENTREES = FILTRES * L_POOL; // 12 entrées venant du MaxPool1D aplati
constexpr int CACHES  = 64;

static_assert(CACHES % 8 == 0, "CACHES doit etre un multiple de 8 (AVX = 8 floats)");


struct NetWork {
    float w1[ENTREES][CACHES] ;
    float b1[CACHES] ;
    float w2[CACHES] ;
    float b2 ;
} ;

struct Conv1D {
    float w[FILTRES][K];
    float b[FILTRES];
};

struct Conv2D {
    float w[FILTRES][Channel][Ky][Kx];
    float b[FILTRES];
};

struct Train {
    std::vector<char> train;
    std::vector<char> test ;  
} ;

#include <vector>
#include <random>
#include <cmath>
#include <cstdlib>

void softmax(const std::vector<float>& Z, int b, int V, std::vector<float>& P) {
    P.resize(b * V);
    for (int i = 0; i < b; i++) {                 // chaque question
        const float* z = &Z[i * V];               // ses V scores
        float* p = &P[i * V];                     // ses V probabilités

        float max = z[0];                         // 1. le plus grand score
        for (int c = 1; c < V; c++) if (z[c] > max) max = z[c];

        float somme = 0;                          // 2. exponentielles + somme
        for (int c = 0; c < V; c++) { p[c] = expf(z[c] - max); somme += p[c]; }

        for (int c = 0; c < V; c++) p[c] /= somme;   // 3. division
    }
}
void tanh_forward(const std::vector<float>& H, std::vector<float>& A) {
    A.resize(H.size()) ; 
    for (int i = 0 ; i < A.size() ; i++) {
        A[i] = std::tanh(H[i]) ; 
    }
}

// Proposition : MatMulSimd en ordre i-k-j (accès B contigus, aucune lecture d'une colonne de B)
void MatMulSimd(const std::vector<float>& A, const std::vector<float>& B,
                std::vector<float>& C, int M, int K, int N)
{
    C.assign((size_t)M * N, 0.f);
     #pragma omp parallel for schedule(static) 
    for (int i = 0; i < M; ++i) {
        float* c = &C[(size_t)i * N];                 // ligne i de C
        for (int k = 0; k < K; ++k) {
            __m256 a = _mm256_set1_ps(A[(size_t)i * K + k]);   // A[i][k] copié sur les 8 voies
            const float* b = &B[(size_t)k * N];       // ligne k de B : contiguë en mémoire
            int j = 0;
            for (; j + 8 <= N; j += 8)                // 8 colonnes de C d'un coup
                _mm256_storeu_ps(c + j, _mm256_fmadd_ps(a, _mm256_loadu_ps(b + j), _mm256_loadu_ps(c + j)));
            for (; j < N; ++j)                        // reste (N non multiple de 8)
                c[j] += A[(size_t)i * K + k] * b[j];
        }
    }
}

// C (Kdim x Ndim) = Aᵀ · B    avec A : M x Kdim , B : M x Ndim   (sert à grad_weight = inputᵀ · grad_output)
// Même principe i-k-j que MatMulSimd : B et C sont lus ligne par ligne, toujours de façon contiguë.
// C (Kdim x Ndim) = Aᵀ · B    avec A : M x Kdim , B : M x Ndim   (sert à grad_weight = inputᵀ · grad_output)
// Parallélisé sur k : chaque thread possède des LIGNES ENTIÈRES de C -> aucune écriture partagée.
void MatMulTNSimd(const std::vector<float>& A, const std::vector<float>& B,
                  std::vector<float>& C, int M, int Kdim, int Ndim)
{
    C.assign((size_t)Kdim * Ndim, 0.f);
    #pragma omp parallel for schedule(static)
    for (int k = 0; k < Kdim; ++k) {
        float* c = &C[(size_t)k * Ndim];           // ligne k de C, écrite par UN seul thread
        for (int i = 0; i < M; ++i) {
            float av = A[(size_t)i * Kdim + k];    // A[i][k]
            __m256 a = _mm256_set1_ps(av);         // copié sur les 8 voies
            const float* b = &B[(size_t)i * Ndim]; // ligne i de B : contiguë
            int j = 0;
            for (; j + 8 <= Ndim; j += 8)
                _mm256_storeu_ps(c + j, _mm256_fmadd_ps(a, _mm256_loadu_ps(b + j), _mm256_loadu_ps(c + j)));
            for (; j < Ndim; ++j)
                c[j] += av * b[j];
        }
    }
}

// Somme des 8 floats d'un registre AVX
static inline float hsum256(__m256 v) {
    __m128 s = _mm_add_ps(_mm256_castps256_ps128(v), _mm256_extractf128_ps(v, 1));  // 8 -> 4
    s = _mm_add_ps(s, _mm_movehl_ps(s, s));                                        // 4 -> 2
    s = _mm_add_ss(s, _mm_shuffle_ps(s, s, 1));                                    // 2 -> 1
    return _mm_cvtss_f32(s);
}

// C (M x Kdim) = A · Bᵀ    avec A : M x Ndim , B : Kdim x Ndim   (sert à grad_input = grad_output · weightᵀ)
// Chaque case de C est un produit scalaire entre une ligne de A et une ligne de B : deux lectures contiguës.
void MatMulNTSimd(const std::vector<float>& A, const std::vector<float>& B,
                  std::vector<float>& C, int M, int Kdim, int Ndim)
{
    C.assign((size_t)M * Kdim, 0.f);
    #pragma omp parallel for schedule(static) 
    for (int i = 0; i < M; ++i) {
        const float* a = &A[(size_t)i * Ndim];
        for (int k = 0; k < Kdim; ++k) {
            const float* b = &B[(size_t)k * Ndim];
            __m256 acc = _mm256_setzero_ps();
            int j = 0;
            for (; j + 8 <= Ndim; j += 8)
                acc = _mm256_fmadd_ps(_mm256_loadu_ps(a + j), _mm256_loadu_ps(b + j), acc);
            float s = hsum256(acc);
            for (; j < Ndim; ++j) s += a[j] * b[j];   // reste
            C[(size_t)i * Kdim + k] = s;
        }
    }
}

void AdamUpdate(
    std::vector<float>& params,
    const std::vector<float>& grads,
    std::vector<float>& m,
    std::vector<float>& v,
    int t,                       // numéro du step, commence à 1
    float lr = 0.001f,
    float beta1 = 0.9f,
    float beta2 = 0.999f,
    float eps = 1e-8f
) {
    // [Adam] corrections de démarrage : calculées UNE fois, pas pour chaque poids
    float corr1 = 1.0f - std::pow(beta1, (float)t);
    float corr2 = 1.0f - std::pow(beta2, (float)t);

    for (size_t i = 0 ; i < params.size() ; i ++) {
        m[i] = beta1 * m[i] + (1.f - beta1) * grads[i] ;               // direction lissée
        v[i] = beta2 * v[i] + (1.f - beta2) * grads[i] * grads[i] ;    // [Adam] corrigé : beta2 et v[i]

        float m_hat = m[i] / corr1 ;
        float v_hat = v[i] / corr2 ;

        params[i] -= lr * m_hat / (std::sqrt(v_hat) + eps) ;
    }
}

// ======================= EMBEDDING =======================
class Embendding {
    public : 
        int v ;                        // nombre de flèches (lettres)
        int d ;                        // nombres par flèche
        std::vector<float> arrows;     // toutes les flèches : v × d
        std::vector<float> grad_arrows ;
        std::vector<float> m_a , v_a ;          // [Adam] mémoire d'Adam pour les flèches
        // [corrigé] int au lieu de float : ce sont des tailles
        Embendding(int _V, int _D) {
            v = _V ; 
            d = _D ; 
            arrows.resize(v * d) ;
            for (float& e : arrows) {
                // [corrigé] RAND_MAX au lieu de 32768
                e = ((float)rand() / RAND_MAX - 0.5f) * 0.2f;
            }
            m_a.assign(arrows.size(), 0.f) ;    // [Adam] tout à 0 au départ
            v_a.assign(arrows.size(), 0.f) ;
        }

        void forward(const std::vector<int>& x, int b, int n, std::vector<float>& X) {
            X.resize(b * n * d) ;                  // [corrigé] manquait
            for (int i = 0 ; i < b ; i ++) {
                for (int k = 0 ; k < n ; k ++) {   // [corrigé] k < n (était i < n → boucle infinie)
                    int lettre = x[i * n + k] ;
                    for (int j = 0 ; j < d ; j++) {
                        X[(i * n + k) * d + j] = arrows[lettre * d + j] ;
                    }
                }
            }
        }

        void ArrowRewind (
            const std::vector<int>& x,
            const std::vector<float>& grad_output,
            int b,
            int n
        ) {
            grad_arrows.assign(arrows.size(), 0.0f);

            for (int i = 0 ; i < b ; i ++) {
                for (int k = 0 ; k < n ; k ++) {   // [corrigé] k < n (était i < n → boucle infinie)
                    int lettre = x[i * n + k] ;
                    for (int j = 0 ; j < d ; j++) {
                        grad_arrows[lettre * d + j] += grad_output[(i * n + k) * d + j] ;
                    }
                }
            }
        }

        void Update(float lr, int t) {          // [Adam] reçoit aussi le numéro du step
            AdamUpdate(arrows, grad_arrows, m_a, v_a, t, lr) ;
        }
};                                                 // [corrigé] ; manquant

// ======================= LINEAR =======================
// [corrigé] classe séparée : avant, c'était une méthode de Embendding
class Linear {

    private : 
        std::vector<float> input;

    public :
        int entree ;                   // nombres en entrée
        int sortie ;                   // nombre de neurones
        std::vector<float> weight ;    // [corrigé] déclaré DANS la classe : entree × sortie
        std::vector<float> biais ;     // [corrigé] déclaré DANS la classe : un par neurone
        std::vector<float> grad_weight;
        std::vector<float> grad_biais;
        std::vector<float> grad_input;
        std::vector<float> m_w , v_w ;          // [Adam] mémoire pour weight
        std::vector<float> m_b , v_b ;          // [Adam] mémoire pour biais

        Linear (int _entree, int _sortie) {
            entree = _entree ;
            sortie = _sortie ;

            weight.resize(entree * sortie) ;     // [corrigé] resize au lieu de variables locales
            biais.resize(sortie) ;               // resize met déjà tout à 0

            // [corrigé] static : un seul générateur pour toutes les couches
            static std::mt19937 rng(42);

            float limite = 1.0f / sqrt((float)entree) ; 
            std::uniform_real_distribution<float> rand(-limite, limite);
            
            for (float& w : weight) {
                w = rand(rng);
            }

            m_w.assign(weight.size(), 0.f) ;    // [Adam] mémoire pour weight
            v_w.assign(weight.size(), 0.f) ;
            m_b.assign(biais.size(), 0.f) ;     // [Adam] mémoire pour biais
            v_b.assign(biais.size(), 0.f) ;
        }

        void forward (const std::vector<float>& X, int b, std::vector<float>& Y) {
            MatMulSimd(X, weight, Y, b, entree, sortie);   // Y (b x sortie) = X (b x entree) · W (entree x sortie)

            for (int i = 0 ; i < b ; i ++) {                // + biais sur chaque ligne
                float* y = &Y[(size_t)i * sortie] ;
                for (int s = 0 ; s < sortie ; s ++)
                    y[s] += biais[s] ;
            }
            input = X ;
        }

        void Rewind(const std::vector<float>& grad_output, int b) {
            // dW (entree x sortie) = inputᵀ (entree x b) · dY (b x sortie)
            MatMulTNSimd(input, grad_output, grad_weight, b, entree, sortie);

            // dX (b x entree) = dY (b x sortie) · Wᵀ (sortie x entree)
            MatMulNTSimd(grad_output, weight, grad_input, b, entree, sortie);

            // db = somme des lignes de dY
            grad_biais.assign(sortie, 0.f);
            for (int i = 0 ; i < b ; i ++) {
                const float* g = &grad_output[(size_t)i * sortie] ;
                for (int s = 0 ; s < sortie ; s ++)
                    grad_biais[s] += g[s] ;
            }
        }

        void TanhRewind (
            const std::vector<float>& A,
            const std::vector<float>& grad_output,
            std::vector<float>& grad_input
        ) {
            grad_input.resize(A.size());

            for (int i = 0 ; i < A.size() ; i ++) {
                grad_input[i] = grad_output[i] * (1.f - A[i] * A[i]) ; 
            }
        }

        void Update(float lr, int t) {
            AdamUpdate(weight, grad_weight, m_w, v_w, t, lr);
            AdamUpdate(biais,  grad_biais,  m_b, v_b, t, lr);
        }
};

// ======================= SELF-ATTENTION =======================
class SelfAttention {
    public :
        Linear W_Q ;                       // fabrique les Query  (la question)
        Linear W_K ;                       // fabrique les Key    (l'étiquette)
        Linear W_V ;                       // fabrique les Value  (l'information)

        // [assemblage] gardés pour le backward (avant : variables locales perdues)
        std::vector<float> Q, K, V ;       // b × n × d chacun
        std::vector<float> attention ;     // b × n × n : les pourcentages
        std::vector<float> grad_input ;    // gradient renvoyé vers l'entrée X

        SelfAttention(int d)
            : W_Q(d, d),
              W_K(d, d),
              W_V(d, d)
        {}

        // ===== FORWARD =====
        void StepAttention(
            const std::vector<float>& X,   // entrée : b × n × d
            int b,
            int n,
            int d,
            std::vector<float>& Y,         // sortie : b × n × d
            float masque = -1e9f           // [assemblage] renommé (ce n'était pas un epsilon)
        ) {
            // 1. les trois flèches de chaque position
            W_Q.forward(X, b * n, Q);
            W_K.forward(X, b * n, K);
            W_V.forward(X, b * n, V);

            float sqrt_d = std::sqrt(static_cast<float>(d));

            // 2. scores = Q · K / √d, avec le masque du futur
            std::vector<float> scores(b * n * n, 0.0f);
            #pragma omp parallel for schedule(static) 
            for (int batch = 0; batch < b; batch++) {
                for (int i = 0; i < n * n; i++) {
                    int query = i / n;
                    int key   = i % n;

                    float score = 0.0f;
                    for (int k = 0; k < d; k++) {
                        score += Q[(batch * n + query) * d + k]
                               * K[(batch * n + key)   * d + k];
                    }
                    score /= sqrt_d;

                    if (key > query) score = masque;   // interdit de regarder le futur

                    scores[batch * n * n + i] = score;
                }
            }

            // 3. softmax : une ligne de n scores par lettre qui pose sa question
            softmax(scores, b * n, n, attention);

            // 4. mélange des Value pondéré par les pourcentages
            Y.assign(b * n * d, 0.0f);
            #pragma omp parallel for schedule(static) 
            for (int batch = 0; batch < b; batch++) {
                for (int i = 0; i < n * n; i++) {
                    int query = i / n;
                    int key   = i % n;

                    float poids = attention[batch * n * n + i];

                    for (int k = 0; k < d; k++) {
                        Y[(batch * n + query) * d + k] +=
                            poids * V[(batch * n + key) * d + k];
                    }
                }
            }
        }

        // ===== BACKWARD, étape 1 : à travers le mélange Y = A · V =====
        void RewindAttention(
            const std::vector<float>& dY,
            std::vector<float>& dV,
            std::vector<float>& dA,
            int b, int n, int d
        ) {
            dV.assign(b * n * d, 0.f);
            dA.assign(b * n * n, 0.f);
            #pragma omp parallel for schedule(static) 
            for (int batch = 0; batch < b; batch++) {
                for (int i = 0; i < n; i++) {          // position qui pose la question
                    for (int j = 0; j < n; j++) {      // position regardée
                        float grad = 0.f;

                        for (int k = 0; k < d; k++) {
                            // dA[i][j] = dY_i · V_j
                            grad += dY[(batch * n + i) * d + k]
                                  * V [(batch * n + j) * d + k];

                            // dV_j += A[i][j] × dY_i
                            dV[(batch * n + j) * d + k] +=
                                attention[batch * n * n + i * n + j]
                              * dY[(batch * n + i) * d + k];
                        }

                        dA[batch * n * n + i * n + j] = grad;
                    }
                }
            }
        }

        // ===== BACKWARD, étape 2 : à travers le softmax =====
        // [assemblage] traite les b × n lignes (avant : une seule question)
        void RewindSoftmax(
            const std::vector<float>& dA,
            std::vector<float>& dScores,
            int b, int n
        ) {
            dScores.assign(b * n * n, 0.f);
             #pragma omp parallel for schedule(static) 
            for (int ligne = 0; ligne < b * n; ligne++) {
                const float* a  = &attention[ligne * n];
                const float* da = &dA[ligne * n];
                float*       ds = &dScores[ligne * n];

                float somme = 0.f;                      // Σ dA × A sur la ligne
                for (int j = 0; j < n; j++) somme += da[j] * a[j];

                for (int j = 0; j < n; j++)
                    ds[j] = a[j] * (da[j] - somme);     // dérivée du softmax
            }
        }

        // ===== BACKWARD, étape 3 : à travers les scores = Q · K / √d =====
        // [assemblage] ajout de la boucle sur le batch
        void RewindScore(
            const std::vector<float>& dScores,
            std::vector<float>& dQ,
            std::vector<float>& dK,
            int b, int n, int d
        ) {
            dQ.assign(b * n * d, 0.f);
            dK.assign(b * n * d, 0.f);

            float sqrt_d = std::sqrt(static_cast<float>(d));
             #pragma omp parallel for schedule(static) 
            for (int batch = 0; batch < b; batch++) {
                for (int i = 0; i < n; i++) {
                    for (int j = 0; j < n; j++) {
                        float g = dScores[batch * n * n + i * n + j] / sqrt_d;

                        for (int k = 0; k < d; k++) {
                            dQ[(batch * n + i) * d + k] += g * K[(batch * n + j) * d + k];
                            dK[(batch * n + j) * d + k] += g * Q[(batch * n + i) * d + k];
                        }
                    }
                }
            }
        }

        // ===== BACKWARD COMPLET =====
        // [assemblage] enchaîne les 3 étapes, puis les 3 Linear
        void Rewind(const std::vector<float>& dY, int b, int n, int d) {
            std::vector<float> dV, dA, dScores, dQ, dK;

            RewindAttention(dY, dV, dA, b, n, d);      // dY      → dV, dA
            RewindSoftmax(dA, dScores, b, n);          // dA      → dScores
            RewindScore(dScores, dQ, dK, b, n, d);     // dScores → dQ, dK

            W_Q.Rewind(dQ, b * n);                     // chaque Linear calcule ses gradients
            W_K.Rewind(dK, b * n);
            W_V.Rewind(dV, b * n);

            // X a servi 3 fois (pour Q, K et V) : son gradient est la SOMME des 3
            grad_input.assign(b * n * d, 0.f);
            for (size_t i = 0; i < grad_input.size(); i++) {
                grad_input[i] = W_Q.grad_input[i]
                              + W_K.grad_input[i]
                              + W_V.grad_input[i];
            }
        }

        // ===== CORRECTION (Adam) =====
        void Update(float lr, int t) {
            W_Q.Update(lr, t);
            W_K.Update(lr, t);
            W_V.Update(lr, t);
        }
};

// ======================= LAYERNORM =======================
class LayerNorm {
    public :
        int d ;                                   // taille des flèches
        float eps = 1e-5f ;                       // évite la division par 0

        std::vector<float> gamma , beta ;         // paramètres appris (d chacun)
        std::vector<float> grad_gamma , grad_beta ;
        std::vector<float> m_g , v_g , m_bt , v_bt ;   // mémoire d'Adam

        // gardés pour le backward
        std::vector<float> xhat ;                 // flèches normalisées : lignes × d
        std::vector<float> inv_std ;              // 1 / écart-type de chaque flèche
        std::vector<float> grad_input ;

        LayerNorm(int _d) {
            d = _d ;
            gamma.assign(d, 1.f) ;                // au départ : ne change rien
            beta.assign(d, 0.f) ;
            m_g.assign(d, 0.f) ;  v_g.assign(d, 0.f) ;
            m_bt.assign(d, 0.f) ; v_bt.assign(d, 0.f) ;
        }

        // ===== FORWARD =====
        void forward(const std::vector<float>& X, int lignes, std::vector<float>& Y) {
            Y.resize(lignes * d) ;
            xhat.resize(lignes * d) ;
            inv_std.resize(lignes) ;

            for (int i = 0 ; i < lignes ; i ++) {
                const float* x = &X[i * d] ;

                float moy = 0.f ;                         // 1. moyenne de la flèche
                for (int j = 0 ; j < d ; j ++) moy += x[j] ;
                moy /= d ;

                float var = 0.f ;                         // 2. variance
                for (int j = 0 ; j < d ; j ++) var += (x[j] - moy) * (x[j] - moy) ;
                var /= d ;

                float is = 1.f / std::sqrt(var + eps) ;   // 3. 1 / écart-type
                inv_std[i] = is ;

                for (int j = 0 ; j < d ; j ++) {          // 4. normaliser, puis gamma et beta
                    float xh = (x[j] - moy) * is ;
                    xhat[i * d + j] = xh ;
                    Y[i * d + j] = gamma[j] * xh + beta[j] ;
                }
            }
        }

        // ===== BACKWARD =====
        void Rewind(const std::vector<float>& dY, int lignes) {
            grad_gamma.assign(d, 0.f) ;
            grad_beta.assign(d, 0.f) ;
            grad_input.resize(lignes * d) ;

            for (int i = 0 ; i < lignes ; i ++) {
                const float* dy = &dY[i * d] ;
                const float* xh = &xhat[i * d] ;

                // gradients de gamma et beta (+= : partagés par toutes les lignes)
                for (int j = 0 ; j < d ; j ++) {
                    grad_gamma[j] += dy[j] * xh[j] ;
                    grad_beta[j]  += dy[j] ;
                }

                // gradient de l'entrée : la moyenne et l'écart-type dépendent
                // de TOUS les x de la flèche, d'où les deux sommes
                float somme1 = 0.f , somme2 = 0.f ;
                for (int j = 0 ; j < d ; j ++) {
                    float dxh = dy[j] * gamma[j] ;
                    somme1 += dxh ;
                    somme2 += dxh * xh[j] ;
                }
                for (int j = 0 ; j < d ; j ++) {
                    float dxh = dy[j] * gamma[j] ;
                    grad_input[i * d + j] =
                        inv_std[i] * (dxh - somme1 / d - xh[j] * somme2 / d) ;
                }
            }
        }

        // ===== CORRECTION (Adam) =====
        void Update(float lr, int t) {
            AdamUpdate(gamma, grad_gamma, m_g,  v_g,  t, lr) ;
            AdamUpdate(beta,  grad_beta,  m_bt, v_bt, t, lr) ;
        }
};

// ======================= UN BLOC DE TRANSFORMER =======================
//   R1 = X  + Attention( LayerNorm1(X)  )
//   Y  = R1 + MLP      ( LayerNorm2(R1) )
class Bloc {
    public :
        int d ;
        LayerNorm ln1 , ln2 ;
        SelfAttention att ;
        Linear mlp1 , mlp2 ;

        // gardés pour le backward
        std::vector<float> N1 , A1 , R1 , N2 , H , Ht , M ;
        std::vector<float> dH , dR1 , grad_input ;

        Bloc(int _d, int h)
            : d(_d), ln1(_d), ln2(_d), att(_d), mlp1(_d, h), mlp2(h, _d) {}

        // ===== FORWARD =====
        void forward(const std::vector<float>& X, int bb, int n, std::vector<float>& Y) {
            int lignes = bb * n ;

            ln1.forward(X, lignes, N1) ;                 // normaliser
            att.StepAttention(N1, bb, n, d, A1) ;        // attention
            R1.resize(X.size()) ;
            for (size_t i = 0 ; i < X.size() ; i ++)
                R1[i] = X[i] + A1[i] ;                   // résiduel 1

            ln2.forward(R1, lignes, N2) ;                // normaliser
            mlp1.forward(N2, lignes, H) ;                // MLP
            tanh_forward(H, Ht) ;
            mlp2.forward(Ht, lignes, M) ;
            Y.resize(R1.size()) ;
            for (size_t i = 0 ; i < R1.size() ; i ++)
                Y[i] = R1[i] + M[i] ;                    // résiduel 2
        }

        // ===== BACKWARD (ordre inverse) =====
        void Rewind(const std::vector<float>& dY, int bb, int n) {
            int lignes = bb * n ;

            // branche MLP :  Y = R1 + MLP(LN2(R1))
            mlp2.Rewind(dY, lignes) ;
            mlp2.TanhRewind(Ht, mlp2.grad_input, dH) ;
            mlp1.Rewind(dH, lignes) ;
            ln2.Rewind(mlp1.grad_input, lignes) ;

            dR1.resize(dY.size()) ;
            for (size_t i = 0 ; i < dY.size() ; i ++)
                dR1[i] = dY[i] + ln2.grad_input[i] ;     // résiduel : 2 chemins

            // branche attention :  R1 = X + Att(LN1(X))
            att.Rewind(dR1, bb, n, d) ;
            ln1.Rewind(att.grad_input, lignes) ;

            grad_input.resize(dR1.size()) ;
            for (size_t i = 0 ; i < dR1.size() ; i ++)
                grad_input[i] = dR1[i] + ln1.grad_input[i] ;   // résiduel : 2 chemins
        }

        void Update(float lr, int t) {
            ln1.Update(lr, t) ;  att.Update(lr, t) ;
            ln2.Update(lr, t) ;  mlp1.Update(lr, t) ;  mlp2.Update(lr, t) ;
        }

        // nombre de paramètres du bloc
        long nb_params() const {
            auto lin = [](const Linear& L) { return (long)L.weight.size() + (long)L.biais.size() ; } ;
            return lin(att.W_Q) + lin(att.W_K) + lin(att.W_V)
                 + lin(mlp1) + lin(mlp2)
                 + 2L * ln1.d + 2L * ln2.d ;             // gamma + beta de chaque LayerNorm
        }
};

// Comme batch, mais avec une réponse pour CHAQUE position :
// pour "Jean Valj", on prédit e après J, a après Je, n après Jea...
void batch_seq(
    const std::vector<int>& data, size_t debut, size_t fin,
    int b, int n, std::vector<int>& x, std::vector<int>& y
) {
    x.resize(b * n);
    y.resize(b * n);                                  // n réponses par question (avant : 1)

    static std::mt19937 rng(42);
    std::uniform_int_distribution<size_t> tirage(debut, fin - n - 1);

    for (int i = 0 ; i < b ; i ++) {
        size_t p = tirage(rng);
        for (int k = 0 ; k < n ; k ++) {
            x[i * n + k] = data[p + k] ;              // la lettre à la position k
            y[i * n + k] = data[p + k + 1] ;          // la lettre juste après = la réponse
        }
    }
}
void EncodePosition (
    std::vector<float>& X,
    int b,
    int n,
    int d
) {
    for (int i = 0; i < b; i++) {
        for (int s = 0; s < n; s++) {
            for (int j = 0; j < d; j++) {

                float pos = s;
                float pe;

                int paire = j / 2;

                float angle = pos /
                    std::pow(10000.0f, (2.0f * paire) / d);

                if (j % 2 == 0) {
                    pe = std::sin(angle);
                }
                else {
                    pe = std::cos(angle);
                }

                X[(i * n + s) * d + j] += pe;
            }
        }
    }
}

float loss(const std::vector<float>& P, const std::vector<int>& y, int b, int V) {
    float t = 0 ; 
    for (int i = 0 ; i < b ; i ++) {
        float p_good = P[i * V + y[i]] ; 
        t += -logf(p_good) ;
    }

    return t / b ;
}

void softmax_backward(
    const std::vector<float>& P,
    const std::vector<int>& y,
    int b,
    int V,
    std::vector<float>& dZ
) {

    dZ.resize(P.size()) ;

    for (int i = 0 ; i < b ; i ++) {
        for (int j = 0 ; j < V ; j ++) {
            dZ[i * V + j] = P[i * V + j] / b ;  
        }
        dZ[i * V + y[i]] -= 1.0f / b;
    }   
}

// Compte les bits à 1 (entier exact)
int Count(const Flux& f) {
    int n = 0 ;
    for (int i = 0 ; i < MOTS ; i ++) n += __builtin_popcountll(f.bits[i]) ;
    return n ;
}

Flux Encode(std::mt19937& hasard, float p) {
    Flux f = {} ;
    std::uniform_real_distribution<float> u(0.f, 1.f) ;
    for (int i = 0 ; i < N ; i ++)
        if (u(hasard) < p) f.bits[i / 64] |= (1ULL << (i % 64)) ;
    return f ;
}

Flux Multiply(const Flux& a, const Flux& b) {
    Flux r = {} ;
    for (int i = 0 ; i < MOTS ; i ++) r.bits[i] = a.bits[i] & b.bits[i] ;
    return r ;
}

float Decode(const Flux& f) { return Count(f) / (float)N ; }

Flux BiENC(std::mt19937& hasard, float v) {
    return Encode(hasard, (v + 1.f) / 2.f) ;
}

Flux BiMul(const Flux& a, const Flux& b) {
    Flux r = {} ;
    for (int i = 0 ; i < MOTS ; i ++) r.bits[i] = ~(a.bits[i] ^ b.bits[i]) ;
    return r ;
}

float BiDEC(const Flux& f) { return 2.f * Count(f) / (float)N - 1.f ; }

float BiNeuron(const Flux* x, const Flux* w, int n, const Flux& b) {
    int total = 0 ;
    for (int i = 0 ; i < n ; i ++) total += Count(BiMul(x[i], w[i])) ;
    total += Count(b) ;
    return 2.f * total / (float)N - (n + 1) ;
}

float Forward(const NetWork& r, const float x[ENTREES], float h[CACHES]){
    float z = r.b2 ;
    // Les neurones caches sont traites par paquets de 8 (un registre AVX)
    for (int p = 0 ; p < CACHES ; p += 8) {
        __m256 s = _mm256_loadu_ps(r.b1 + p) ;
        for (int i = 0 ; i < ENTREES ; i ++) {
            __m256 weights = _mm256_loadu_ps(r.w1[i] + p) ; 
            __m256 x_regist = _mm256_set1_ps(x[i]) ; 
            s = _mm256_fmadd_ps(x_regist, weights, s) ; 
        }
        _mm256_storeu_ps(h + p, s) ; 
    }

    for (int j = 0 ; j < CACHES ; j ++) {
        h[j] = std::tanh(h[j]) ; 
        z += h[j] * r.w2[j] ; 
    }
    return std::tanh(z) ;
}

void Init(NetWork& r, std::mt19937& hasard) {
    std::uniform_real_distribution<float> u(-0.5f, 0.5f) ;
    for (int i = 0 ; i < CACHES ; i ++) {
        for (int j = 0 ; j < ENTREES ; j ++)
            r.w1[j][i] = u(hasard) ;
        r.w2[i] = u(hasard) ;
        r.b1[i] = 0.f ;
    }
    r.b2 = 0.f ;
}

void ConvReLU (
    const float in[16 * H_IN * W_IN], 
    float out[16 * H_IN * W_IN]
) {
    for (int i = 0 ; i < 16 * H_IN * W_IN ; i ++) {
        if (in[i] < 0) out[i] = 0.f ; 
        else out[i] = in[i];
    }
}

inline float BiasOutDeriv(float y, float true_y) {
    return 2.0f * (y - true_y) * (1.0f - y * y);
}

inline float ParamCalc(float weight, float lr , float grad_param) {
    return weight - lr * grad_param ;
}

void Backward(
    NetWork& r,
    const float x[ENTREES],
    const float h[CACHES],
    float y,
    float cible,
    float grad_x[ENTREES],
    float& mistake,
    float lr
) {
    mistake = (y - cible) * (y - cible);
    float grad_y = BiasOutDeriv(y, cible);

    for (int j = 0; j < ENTREES; j++) grad_x[j] = 0.0f;

    r.b2 = ParamCalc(r.b2, lr, grad_y);

    __m256 mgy = _mm256_set1_ps(grad_y) ; 
    __m256 mlr = _mm256_set1_ps(lr) ; 
    __m256 one = _mm256_set1_ps(1.f) ;

    // Un paquet de 8 neurones caches a la fois
    for (int p = 0 ; p < CACHES ; p += 8) {
        __m256 mh = _mm256_loadu_ps(h + p) ; 
        __m256 mw = _mm256_loadu_ps(r.w2 + p) ;   // anciens w2 (= old_w2)
        __m256 mb = _mm256_loadu_ps(r.b1 + p) ;  

        __m256 grade_w2 = _mm256_mul_ps(mgy, mh); 
        _mm256_storeu_ps(r.w2 + p, _mm256_sub_ps(mw , _mm256_mul_ps(mlr, grade_w2))) ;

        __m256 grad_h = _mm256_mul_ps(mgy, mw);
        __m256 square_h = _mm256_mul_ps(mh, mh) ; 
        __m256 one_square = _mm256_sub_ps(one, square_h) ;  
        __m256 dz1 = _mm256_mul_ps(grad_h, one_square);
        _mm256_storeu_ps(r.b1 + p, _mm256_sub_ps(mb , _mm256_mul_ps(mlr, dz1))) ;

        for (int j = 0; j < ENTREES; j++) {
            __m256 mv2 = _mm256_loadu_ps(r.w1[j] + p) ;   // anciens w1
            __m256 mx = _mm256_set1_ps(x[j]) ; 
            __m256 grad = _mm256_mul_ps(dz1, mx) ; 
            __m256 mul2 = _mm256_mul_ps(grad, mlr) ; 
            __m256 new_weight = _mm256_sub_ps(mv2, mul2) ;
            _mm256_storeu_ps(r.w1[j] + p, new_weight) ; 

            // grad_x[j] : somme horizontale, chaque paquet y contribue
            __m256 wyx = _mm256_mul_ps(dz1, mv2) ; 
            float tmp[8] ; 
            _mm256_storeu_ps(tmp, wyx) ; 
            for (int i = 0 ; i < 8 ; i ++) {
                grad_x[j] += tmp[i];
            }
        }
    }
}

void Conv1D_Forward(const Conv1D& conv, const float x[L_IN], float out[FILTRES][L_OUT]) {
    for (int i = 0; i < FILTRES; i++) {
        for (int j = 0; j < L_OUT; j++) {
            float somme = conv.b[i];
            for (int k = 0; k < K; k++) {
                somme += conv.w[i][k] * x[j + k];
            }
            out[i][j] = std::tanh(somme);
        }
    }
}

void Conv2DForward(const Conv2D& conv, int channel,const float x[H_IN * W_IN], float out[FILTRES][H_OUT * W_OUT]) {
    for (int i = 0; i < FILTRES; i++) {
        for (int y = 0; y < H_OUT; y++) {
            for (int x_pos = 0; x_pos < W_OUT; x_pos++) {
                float somme = conv.b[i];

                // Le kernel est pose sur la case (y, x_pos)
                for (int ky = 0; ky < Ky; ky++) {
                    for (int kx = 0; kx < Kx; kx++) {
                        somme += conv.w[i][channel][ky][kx] * x[(y + ky) * W_IN + (x_pos + kx)];
                    }
                }

                out[i][y * W_OUT + x_pos] = std::tanh(somme);
            }
        }
    }
}

void MaxPool1D(const float in[FILTRES][L_OUT], float out[FILTRES][L_POOL]) {
    for (int i = 0; i < FILTRES; i++) {
        for (int j = 0; j < L_POOL; j++) {
            float v = in[i][j * POOL];
            for (int k = 1; k < POOL; k++) {
                float m = in[i][j * POOL + k];
                if (v < m) v = m;
            }
            out[i][j] = v;
        }
    }
}
void Pool2D(const float in[FILTRES][H_OUT * W_OUT], float out[FILTRES][PH_OUT * PW_OUT]) {
    for (int i = 0; i < FILTRES; i++) {
        for (int y = 0; y < PH_OUT; y++) {
            for (int x_pos = 0; x_pos < PW_OUT; x_pos++) {
                // Max sur le carre POOL2D x POOL2D
                float v = in[i][(y * POOL2D) * W_OUT + (x_pos * POOL2D)];
                for (int ky = 0; ky < POOL2D; ky++) {
                    for (int kx = 0; kx < POOL2D; kx++) {
                        float m = in[i][(y * POOL2D + ky) * W_OUT + (x_pos * POOL2D + kx)];
                        if (v < m) v = m;
                    }
                }
                out[i][y * PW_OUT + x_pos] = v;
            }
        }
    }
}

void MaxPool1D_Backward(
    const float in[FILTRES][L_OUT],
    const float grad_out[FILTRES][L_POOL],
    float grad_in[FILTRES][L_OUT]
) {
    for (int i = 0; i < FILTRES; i++) {
        for (int j = 0; j < L_OUT; j++) grad_in[i][j] = 0.0f;

        for (int p = 0; p < L_POOL; p++) {
            int max_idx = p * POOL;
            for (int k = 1; k < POOL; k++) {
                if (in[i][p * POOL + k] > in[i][max_idx]) {
                    max_idx = p * POOL + k;
                }
            }
            grad_in[i][max_idx] = grad_out[i][p];
        }
    }
}
void Pool2DBackward(
    const float in[FILTRES][H_OUT * W_OUT],
    const float grad_out[FILTRES][PH_OUT * PW_OUT],
    float grad_in[FILTRES][H_OUT * W_OUT]
) {
    for (int i = 0; i < FILTRES; i++) {
        for (int idx = 0; idx < H_OUT * W_OUT; idx++) {
            grad_in[i][idx] = 0.0f;
        }

        for (int y = 0; y < PH_OUT; y++) {
            for (int x_pos = 0; x_pos < PW_OUT; x_pos++) {
                // Le gradient ne passe que par la case qui etait le max
                int best_idx = (y * POOL2D) * W_OUT + (x_pos * POOL2D);
                float best_val = in[i][best_idx];

                for (int ky = 0; ky < POOL2D; ky++) {
                    for (int kx = 0; kx < POOL2D; kx++) {
                        int cur_idx = (y * POOL2D + ky) * W_OUT + (x_pos * POOL2D + kx);
                        if (in[i][cur_idx] > best_val) {
                            best_val = in[i][cur_idx];
                            best_idx = cur_idx;
                        }
                    }
                }

                grad_in[i][best_idx] += grad_out[i][y * PW_OUT + x_pos];
            }
        }
    }
}

void InitConv(Conv1D& conv, std::mt19937& rng) {
    std::uniform_real_distribution<float> dist(-0.5f, 0.5f);
    for (int i = 0; i < FILTRES; i++) {
        conv.b[i] = 0.0f;
        for (int k = 0; k < K; k++) {
            conv.w[i][k] = dist(rng);
        }
    }
}

void InitConv2D(Conv2D& conv, int channel,std::mt19937& rng) {
    std::uniform_real_distribution<float> dist(-0.5f, 0.5f);
    for (int i = 0; i < FILTRES; i++) {
        conv.b[i] = 0.0f;
        for (int ky = 0; ky < Ky; ky++)
            for (int kx = 0; kx < Kx; kx++)
                conv.w[i][channel][ky][kx] = dist(rng);
    }
}

void Conv1D_Backward(
    Conv1D& conv,
    const float x[L_IN],
    const float out[FILTRES][L_OUT],
    const float grad_out[FILTRES][L_OUT],
    float grad_x[L_IN],
    float lr
) {
    for (int idx = 0; idx < L_IN; idx++) grad_x[idx] = 0.f;

    for (int i = 0; i < FILTRES; i++) {
        float grad_b = 0.f;
        float grad_w[K] = { 0.0f };

        for (int j = 0; j < L_OUT; j++) {
            float dz = grad_out[i][j] * (1.f - out[i][j] * out[i][j]);
            grad_b += dz;

            for (int k = 0; k < K; k++) {
                grad_w[k] += dz * x[j + k];
                grad_x[j + k] += dz * conv.w[i][k];
            }
        }

        conv.b[i] -= lr * grad_b;
        for (int k = 0; k < K; k++) {
            conv.w[i][k] -= lr * grad_w[k];
        }
    }
}

void Conv2DBackward(
    Conv2D& conv,
    const float x[H_IN * W_IN],
    const float out[FILTRES][H_OUT * W_OUT],
    const float grad_out[FILTRES][H_OUT * W_OUT],
    int channel ,
    float grad_x[H_IN * W_IN],
    float lr
) {
    for (int idx = 0; idx < H_IN * W_IN; idx++) grad_x[idx] = 0.f;

    for (int i = 0; i < FILTRES; i++) {
        float grad_b = 0.f;
        float grad_w[Ky][Kx] = {};

        for (int y = 0; y < H_OUT; y++) {
            for (int x_pos = 0; x_pos < W_OUT; x_pos++) {
                // Derivee du tanh : 1 - out^2
                float o  = out[i][y * W_OUT + x_pos];
                float dz = grad_out[i][y * W_OUT + x_pos] * (1.f - o * o);
                grad_b += dz;

                for (int ky = 0; ky < Ky; ky++) {
                    for (int kx = 0; kx < Kx; kx++) {
                        int pix = (y + ky) * W_IN + (x_pos + kx);   // pixel recouvert
                        grad_w[ky][kx] += dz * x[pix];
                        grad_x[pix]    += dz * conv.w[i][channel][ky][kx];   // anciens poids
                    }
                }
            }
        }

        // Mise a jour apres avoir tout accumule
        conv.b[i] -= lr * grad_b;
        for (int ky = 0; ky < Ky; ky++)
            for (int kx = 0; kx < Kx; kx++)
                conv.w[i][channel][ky][kx] -= lr * grad_w[ky][kx];
    }
}

float ForwardComplet(
    const Conv1D& conv,
    const NetWork& net,
    const float x[L_IN],
    float out_conv[FILTRES][L_OUT],
    float out_pool[FILTRES][L_POOL],
    float flat[ENTREES],
    float h[CACHES]
) {
    Conv1D_Forward(conv, x, out_conv);
    MaxPool1D(out_conv, out_pool);

    int idx = 0;
    for (int i = 0; i < FILTRES; i++) {
        for (int j = 0; j < L_POOL; j++) {
            flat[idx++] = out_pool[i][j];
        }
    }
    return Forward(net, flat, h);
}

void BackwardComplet(
    Conv1D& conv,
    NetWork& net,
    const float x[L_IN],
    const float out_conv[FILTRES][L_OUT],
    const float flat[ENTREES],
    const float h[CACHES],
    float y_pred,
    float cible,
    float& mistake,
    float lr
) {
    float grad_flat[ENTREES];
    Backward(net, flat, h, y_pred, cible, grad_flat, mistake, lr);

    float grad_pool[FILTRES][L_POOL];
    int idx = 0;
    for (int i = 0; i < FILTRES; i++) {
        for (int j = 0; j < L_POOL; j++) {
            grad_pool[i][j] = grad_flat[idx++];
        }
    }

    float grad_conv_out[FILTRES][L_OUT];
    MaxPool1D_Backward(out_conv, grad_pool, grad_conv_out);

    float grad_x[L_IN];
    Conv1D_Backward(conv, x, out_conv, grad_conv_out, grad_x, lr);
}

/*void PixelShuffle(
    const float in[4 * R * R][H_IN * W_IN],
    float out[4][(H_IN * R) * (W_IN * R)]
) {
    for (int c = 0; c < C_OUT; c++) {
        for (int y_in = 0; y_in < H_IN; y_in++) {
            for (int r_y = 0; r_y < 2; r_y++) {
                int x_in = 0;
                for (; x_in + 8 <= W_IN; x_in += 8) {

                }
                for (; x_in < W_IN; x_in++) {

                }
            }
        }
    }
}*/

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

void OpenText (std::vector<unsigned char>& itos, std::vector<int>& stoi, std::vector<int>& data) {
    int fd = _open("les_miserables.txt", _O_RDONLY | _O_BINARY) ; 
    if (fd < 0) return ; 

    struct _stat st ; 
    _fstat(fd, &st) ;

    std::vector<unsigned char> octets(st.st_size);

    int lu = _read(fd, octets.data(), (unsigned)st.st_size);
    _close(fd);

    bool present[256] = {} ; 

    // [corrigé 1] on marque les octets qui apparaissent DANS LE TEXTE
    for (unsigned char o : octets) present[o] = true ; 

    // [corrigé 5] stoi : 256 cases, toutes à -1
    stoi.assign(256, -1) ;

    // [corrigé 2] construction de itos et stoi (manquait)
    for (int o = 0 ; o < 256 ; o ++) {
        if (present[o]) {
            stoi[o] = itos.size() ;   // indice AVANT le push_back
            itos.push_back(o) ;
        }
    }

    // [corrigé 3] V calculé APRÈS le remplissage de itos
    int V = itos.size() ; 

    data.resize(octets.size()) ;
    
    // [corrigé 4] on encode TOUT le texte, pas 256 octets
    for (size_t i = 0 ; i < octets.size() ; i ++) {
        data[i] = stoi[octets[i]] ; 
    }
    
    for (int i = 0 ; i < 300 ; i ++) {
        if (itos[data[i]] != octets[i]){ 
            printf("Erreur octet") ;
            return ;
        }
    }
}

void batch(
    const std::vector<int>& data, size_t debut, size_t fin,
    int b, int n, std::vector<int>& x, std::vector<int>& y
) {
    x.resize(b * n);
    y.resize(b);

    static std::mt19937 rng(42); 

    std::uniform_int_distribution<size_t> tirage(debut, fin - n - 1);
    
    for (int i = 0 ; i < b ; i ++) {
        size_t p = tirage(rng);

        for (int k = 0 ; k < n ; k ++)
            x[i * n + k] = data[p + k] ; 

        y[i] = data[p + n] ; 
    }
}

int main () {
    setvbuf(stdout, NULL, _IONBF, 0);
    SetConsoleOutputCP(CP_UTF8);

    // ===== 1. CHARGER LE TEXTE =====
    std::vector<unsigned char> itos;
    std::vector<int> stoi;
    std::vector<int> data;

    OpenText(itos, stoi, data);
    printf("Taille du texte : %zu octets, V = %zu\n", data.size(), itos.size());

    size_t coupure = data.size() * 9 / 10;            // 90 % train, 10 % validation

    // ===== 2. RÉGLAGES =====
    int V = itos.size();
    int B = 16;                                       // séquences par batch
    int n = 128;                                       // lettres de contexte
    int d = 128;                                       // taille des flèches (avant : 32)
    int NB_BLOCS = 4;                                 // blocs empilés (avant : 1)
    int H_MLP = 4 * d;                                // neurones du MLP de chaque bloc
    int STEPS = 30000;                                // d'abord un run court pour chronométrer
    float lr = 0.001f;
    float temperature = 0.7f;
    int R = B * n;                                    // lignes = une par position

    float L_lisse = logf((float)V);                   // loss de départ attendue : ln(V)

    // ===== 3. LE MODÈLE =====
    Embendding emb(V, d);
    std::vector<Bloc> blocs;
    for (int k = 0; k < NB_BLOCS; k++) blocs.emplace_back(d, H_MLP);
    LayerNorm lnf(d);                                 // LayerNorm finale (comme GPT-2)
    Linear sortie(d, V);

    // --- nombre de paramètres ---
    long total = (long)emb.arrows.size();
    for (auto& bl : blocs) total += bl.nb_params();
    total += 2L * d;                                  // lnf
    total += (long)sortie.weight.size() + (long)sortie.biais.size();
    printf("Parametres : %ld  (d = %d, %d blocs)\n", total, d, NB_BLOCS);

    std::vector<int> x, y, xv, yv;
    std::vector<std::vector<float>> act(NB_BLOCS + 1);   // act[k] = entrée du bloc k
    std::vector<float> NF, Z, P, dZ, g;

    // ===== FORWARD COMPLET =====
    auto avancer = [&](const std::vector<int>& xb, int bb) {
        int lignes = bb * n;

        emb.forward(xb, bb, n, act[0]);               // flèches des lettres
        EncodePosition(act[0], bb, n, d);             // + flèches de position

        for (int k = 0; k < NB_BLOCS; k++)            // les blocs, l'un après l'autre
            blocs[k].forward(act[k], bb, n, act[k + 1]);

        lnf.forward(act[NB_BLOCS], lignes, NF);       // normalisation finale
        sortie.forward(NF, lignes, Z);                // scores
        softmax(Z, lignes, V, P);                     // probabilités
    };

    auto debut_chrono = std::chrono::steady_clock::now();

    // ===== 4. ENTRAÎNEMENT =====
    for (int step = 0; step <= STEPS; step++) {
        lr = (step < STEPS * 2 / 3) ? 0.001f : (step < STEPS * 5 / 6) ? 0.0003f : 0.0001f;

        // --- forward ---
        batch_seq(data, 0, coupure, B, n, x, y);
        avancer(x, B);
        float L = loss(P, y, R, V);
        L_lisse = 0.99f * L_lisse + 0.01f * L;

        // --- backward (ordre inverse) ---
        softmax_backward(P, y, R, V, dZ);
        sortie.Rewind(dZ, R);
        lnf.Rewind(sortie.grad_input, R);
        g = lnf.grad_input;                           // gradient qui remonte

        for (int k = NB_BLOCS - 1; k >= 0; k--) {     // les blocs, du dernier au premier
            blocs[k].Rewind(g, B, n);
            g = blocs[k].grad_input;
        }

        emb.ArrowRewind(x, g, B, n);                  // l'encodage de position n'a pas de poids

        // --- correction (Adam) ---
        sortie.Update(lr, step + 1);
        lnf.Update(lr, step + 1);
        for (auto& bl : blocs) bl.Update(lr, step + 1);
        emb.Update(lr, step + 1);

        // --- validation ---
        if (step % 1000 == 0) {
            batch_seq(data, coupure, data.size(), 32, n, xv, yv);
            avancer(xv, 32);
            float L_val = loss(P, yv, 32 * n, V);
            printf("step %5d   train = %.4f   val = %.4f   lr = %.4f\n", step, L_lisse, L_val, lr);
        }
    }

    auto fin_chrono = std::chrono::steady_clock::now();
    double sec = std::chrono::duration<double>(fin_chrono - debut_chrono).count();
    printf("Temps : %.1f s  (%.2f ms par step)\n", sec, 1000.0 * sec / STEPS);

    // ===== 5. GÉNÉRATION =====
    printf("\n--- Texte genere (temperature = %.2f) ---\n", temperature);

    std::vector<int> contexte(data.begin(), data.begin() + n);
    std::mt19937 rng_gen(123);
    std::uniform_real_distribution<float> hasard(0.f, 1.f);
    std::vector<float> z_der, p_der;

    for (int t = 0; t < 400; t++) {
        avancer(contexte, 1);

        z_der.assign(Z.begin() + (n - 1) * V, Z.begin() + n * V);   // dernière position
        for (float& z : z_der) z /= temperature;
        softmax(z_der, 1, V, p_der);

        float r = hasard(rng_gen);
        float cumul = 0.f;
        int choisi = V - 1;
        for (int c = 0; c < V; c++) {
            cumul += p_der[c];
            if (r < cumul) { choisi = c; break; }
        }

        putchar(itos[choisi]);
        contexte.erase(contexte.begin());
        contexte.push_back(choisi);
    }
    printf("\n");
}
