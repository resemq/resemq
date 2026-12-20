#include <algorithm>
#include <cmath>
#include <random>
#include <vector>
using namespace std;
constexpr int W = 1672, H = 941, N = W * H;
static inline float sat(float x) { return min(1.f, max(x, 0.f)); }
static inline float s(float x) {
  x = sat(x);
  return x * x * (3 - 2 * x);
}
static inline float lerp(float a, float b, float q) { return a + q * (b - a); }
struct Knot {
  float x, y, t, w;
};
struct Hair {
  float time = 20, cover = 0, pigment = 0, dry = 0;
};
static Hair (*paint)[N];
struct Drop {
  float x, y, dx, dy, t, r, k;
};
static vector<Drop> drops;
static mt19937 gen(2312);
float U() { return (gen() >> 8) / 16777216.f; }
float R() { return U() * 2 - 1; }
float cubic(float a, float b, float c, float d, float q) {
  return b + .5f * q * (c - a + q * (2 * a - 5 * b + 4 * c - d + q * (3 * (b - c) + d - a)));
}
Knot sample(vector<Knot> &ks, float u) {
  int i = min(int(u), int(ks.size()) - 2);
  float q = u - i;
  auto a = ks[max(0, i - 1)], b = ks[i], c = ks[i + 1], d = ks[min(i + 2, int(ks.size() - 1))];
  return {cubic(a.x, b.x, c.x, d.x, q), cubic(a.y, b.y, c.y, d.y, q), cubic(a.t, b.t, c.t, d.t, q),
          cubic(a.w, b.w, c.w, d.w, q)};
}
struct Pt {
  float x, y, t, w, nx, ny;
};
static void stroke(vector<Knot> ks, int layer, float density, float load, float accent = 0) {
  vector<Pt> path;
  for (int i = 0; i < int(ks.size() - 1); i++) {
    int count = int(1.7 * hypot(ks[i + 1].x - ks[i].x, ks[i + 1].y - ks[i].y)) + 1;
    for (int j = 0; j < count; j++) {
      float u = i + float(j) / count;
      auto a = sample(ks, u), b = sample(ks, u + .0003f);
      float dx = b.x - a.x, dy = b.y - a.y, len = max(.001f, hypot(dx, dy));
      path.push_back({a.x, a.y, a.t, a.w, -dy / len, dx / len});
    }
  }
  for (int i = 0; i < density; i++) {
    // The head is a loose fan of clumps, each with its own drag, split and paint load.
    float across = R(), seed = U() * 32, lag = U() * .091f + .118f * across * across,
          f = R() * .085f;
    bool stray = U() < .19;
    if (stray)
      across *= 1.34f;
    float primary = accent ? accent : ((U() < .036f) ? .85f : U() * .53f);
    for (int strand = 0; strand < 4; strand++) {
      float width = (.45 + powf(U(), 2) * 3.7f) * (stray ? .39f : 1) * min(1.f, density / 40);
      float off = across + R() * .045f, delay = lag + R() * .019f;
      float hue = primary + R() * .042f, opacity = (.29f + .68f * U()) * load;
      float phase = U() * 53;
      float dry = (.44 + .4 * U()) * (stray ? .68 : 1);
      int size = path.size();
      for (int j = 0; j < size; j++) {
        auto p = path[j];
        float q = float(j) / size;
        float broom = off + .067f * sinf(.008f * j + seed) + f * sinf(.016f * j + .1f * seed) +
                      .012f * sinf(.041f * j + phase);
        float radius = width * (.72f + .24f * sinf(.023f * j + phase) +
                                .16f * sinf(.086f * j + .7f * phase) + .23f * R());
        float blob =
            clamp(.65f + .35f * sinf(.017f * j + seed) + .17f * sinf(j * .13f + phase) + .18f * R(),
                  0.f, 1.f);
        float cov = opacity * (dry + .62 * blob) * s((1 - q) * 20) * s(q * 32);
        if (stray)
          cov *= blob;
        float d = p.w * broom + .34f * R(), x = p.x + d * p.nx, y = p.y + d * p.ny;
        if (j == size - 1 || cov < .025f)
          continue;
        int x0 = max(0, int(x - radius)), x1 = min(W - 1, int(x + radius + 1));
        int y0 = max(0, int(y - radius)), y1 = min(H - 1, int(y + radius + 1));
        float stamp = p.t + delay + .015f * sinf(j * .009f + seed);
        if (stray && U() < .00031f && q > .12 && q < .96 && abs(broom) > .7) {
          float speed = 35 + 120 * U(), dist = R() * 56;
          drops.push_back({x, y, -speed * p.ny + dist * p.nx, speed * p.nx + dist * p.ny, stamp,
                           .6f + U() * 1.7f, U()});
        }
        for (int v = y0; v <= y1; v++)
          for (int u = x0; u <= x1; u++) {
            float dist = sqrtf((u - x) * (u - x) + (v - y) * (v - y));
            float k = sat(radius + .64f - dist) * cov;
            if (k < .015)
              continue;
            auto &a = paint[layer][v * W + u];
            if (k > a.cover || (stamp < a.time - .109f && k > .42f)) {
              a.time = stamp;
              a.cover = sat(k);
              a.pigment = hue;
              a.dry = blob;
            }
          }
      }
    }
  }
}
extern "C" void brushes() {
  paint = new Hair[3][N];
  stroke({{1020, 832, 1.14, 1},
          {1130, 805, 1.44, 15},
          {1320, 736, 1.75, 44},
          {1490, 623, 2.01, 62},
          {1608, 483, 2.24, 64},
          {1656, 318, 2.49, 71},
          {1617, 201, 2.70, 74},
          {1505, 111, 2.93, 58},
          {1322, 47, 3.15, 54},
          {1104, 46, 3.42, 46},
          {980, 79, 3.67, 39},
          {865, 112, 3.90, 9},
          {831, 119, 4.00, 0}},
         0, 131, .99);
  stroke({{1088, 876, 1.32, 1},
          {1276, 792, 1.68, 16},
          {1460, 705, 1.94, 14},
          {1588, 614, 2.10, 23},
          {1690, 459, 2.48, 2}},
         1, 43, .88);
  stroke({{1234, 695, 1.99, 2},
          {1446, 579, 2.28, 23},
          {1562, 440, 2.55, 39},
          {1570, 330, 2.74, 46},
          {1505, 232, 2.97, 52},
          {1355, 159, 3.23, 63},
          {1161, 105, 3.48, 66},
          {1016, 107, 3.67, 47},
          {857, 151, 3.99, 33},
          {712, 205, 4.2, 13},
          {601, 234, 4.42, 5},
          {523, 252, 4.50, 0}},
         1, 117, 1);
  stroke({{1587, 387, 2.74, 0},
          {1544, 314, 2.95, 32},
          {1458, 253, 3.13, 22},
          {1308, 195, 3.42, 32},
          {1199, 162, 3.61, 12},
          {1076, 141, 3.77, 0}},
         2, 63, .79);
  stroke({{1328, 33, 3.12, 2},
          {1094, 15, 3.43, 37},
          {847, 21, 3.64, 68},
          {624, 49, 3.86, 77},
          {486, 99, 4.07, 67},
          {405, 169, 4.28, 31},
          {427, 222, 4.44, 9},
          {497, 251, 4.61, 1}},
         2, 149, 1);
  stroke({{1030, 21, 3.28, 0},
          {820, -3, 3.56, 29},
          {577, 4, 3.82, 42},
          {396, 67, 4.10, 21},
          {293, 142, 4.32, .1f}},
         1, 53, .84);
  stroke({{1514, 188, 2.9, 1}, {1624, 273, 3.05, 10}, {1693, 399, 3.37, 0}}, 2, 24, .58);
  stroke({{1060, 813, 1.19, 0}, {1227, 762, 1.52, 8}, {1404, 680, 1.78, 4}, {1509, 607, 1.98, .5f}},
         2, 24, .98, 1.5);
  stroke({{985, 794, 1.16, .5},
          {1095, 774, 1.42, 11},
          {1310, 709, 1.69, 23},
          {1446, 640, 1.82, 21},
          {1540, 544, 2.1, 3}},
         1, 45, .95);
  stroke({{1120, 833, 1.51, 0}, {1350, 772, 1.79, 4}, {1514, 687, 2.01, 8}, {1663, 525, 2.36, 2}},
         2, 24, .83);
  stroke({{1649, 212, 2.65, 1},
          {1502, 85, 2.91, 13},
          {1300, 20, 3.2, 17},
          {1120, 12, 3.47, 5},
          {1064, 25, 3.6, .1}},
         1, 48, .71);
  stroke({{850, 64, 3.86, 1},
          {630, 57, 4.1, 20},
          {466, 117, 4.27, 29},
          {410, 197, 4.47, 12},
          {478, 246, 4.67, 4},
          {524, 251, 4.76, .3}},
         1, 67, .94);
}
static inline void blend(float &a, float &b, float &c, float r, float g, float v, float u) {
  a += u * (r - a);
  b += u * (g - b);
  c += u * (v - c);
}
using byte8 = unsigned char;
inline byte8 u8(float a) { return byte8(min(255.f, max(0.f, a + .5f))); }
extern "C" void expose(float t, const float *field, byte8 *im) {
  for (int i = 0; i < N; i++) {
    int x = i % W, y = i / W;
    auto p = field + i * 12;
    auto rgb = im + i * 3;
    float m = p[6], tm = p[7], light = p[8], line = p[9], n = p[10], lock = p[11];
    float r = rgb[0], g = rgb[1], b = rgb[2];
    bool hold = (x < 835 && y > 500) || (x < 903 && y > 460 && y < 810) || (y > 895) ||
                (y > 740 && x > 1530);
    if (hold)
      continue;
    if (x > 895 && x < 1390 && y > 652 && y < 843 && m < .001f && t < 1.09f)
      continue;
    float wave = s((t - light + 1.23f) * .51f);
    float ar = lerp(p[0], p[3], wave), ag = lerp(p[1], p[4], wave), ab = lerp(p[2], p[5], wave);
    if (!m && (wave == 1 || y > 600)) {
      ar = r;
      ag = g;
      ab = b;
    }
    float tt = t - tm;
    // Architectural drafting follows the loaded brush rather than the silhouette frontier.
    float ink = 0;
    if (t > 1.07 && t < 5.53)
      for (int layer = 0; layer < 3; layer++) {
        const Hair &h = paint[layer][i];
        float dt = t - h.time;
        if (dt < -.013 || dt > 1.23)
          continue;
        float a = s((dt + .013f) * 19) * h.cover * (1 - lock) * sat(.96f + n * .125f);
        if (y > 630 && x < 1550)
          a *= s((float(x) - 987) / 107) * s((864 - y) * .06);
        float edge = 1 - s((dt - .22f) * 1.72f);
        float d = h.pigment;
        float warm = d > 1.25f ? 1.f : 0.f;
        float pick = d * 43 + 6 * n + 9 * h.dry;
        float R = 11 + pick + warm * 133, G = 12 + pick * .89 + warm * 37,
              B = 35 + pick * 1.52 + warm * (-62);
        float shine = (1 - s((dt - .016) * 9)) * max(0.f, d - .32f) * .28f;
        blend(ar, ag, ab, R + shine * 160, G + shine * 104, B + shine * 33, a * edge);
        ink = max(ink, a * edge);
      }
    float f = s((tt + .10f + line * .11f) * 3.3f);
    float dark = s((tt + .27f) * 7.0f) * (1 - s((tt - .08f) * 3.5f));
    float architecture = m * s((float(x) - 520) / 200) * s((370.f - y) * .023f);
    float mass = s((158 - r) / 58);
    float pigment = dark * architecture * mass;
    blend(ar, ag, ab, 26 + n * 8, 24 + n * 6, 47 + n * 10, pigment * (.39f + .56f * line));
    float pen = s((tt + .38f) * 10) * (1 - f) * line * architecture;
    blend(ar, ag, ab, 27, 24, 51, pen * .85f);
    float color = s((tt - .018f) * 2.34f);
    float cr = lerp(23 + r * .42f, r, color), cg = lerp(16 + g * .49f, g, color),
          cb = lerp(34 + b * .56f, b, color);
    float a = architecture * mass;
    float F = f * (1 - .86f * ink);
    blend(ar, ag, ab, lerp(r, cr, a), lerp(g, cg, a), lerp(b, cb, a), F);
    rgb[0] = u8(ar);
    rgb[1] = u8(ag);
    rgb[2] = u8(ab);
  }
  for (auto d : drops) {
    float q = t - d.t;
    if (q < 0 || q > .49)
      continue;
    float x = d.x + q * d.dx, y = d.y + q * d.dy + q * q * 83;
    float r = d.r * (1 - .76f * q);
    for (int yy = max(0, int(y - 4)); yy <= min(H - 1, int(y + 4)); yy++)
      for (int xx = max(0, int(x - 4)); xx <= min(W - 1, int(x + 4)); xx++) {
        auto pix = im + (xx + yy * W) * 3;
        float k =
            sat(r + .55f - hypot(xx - x, yy - y)) * s(q * 20) * (1 - s((q - .11f) / .35f)) * .87f;
        pix[0] = u8(lerp(pix[0], 18, k));
        pix[1] = u8(lerp(pix[1], 19, k));
        pix[2] = u8(lerp(pix[2], 37, k));
      }
  }
}
