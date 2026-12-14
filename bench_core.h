#include <string>
#include <cstdint>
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

