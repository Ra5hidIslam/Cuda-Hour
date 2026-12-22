// CPU test for md_combine. Build and run:  g++ -O2 -Wall -Wextra md_combine_test.cpp -o md_test && ./md_test
// The function below is a copy of md_combine in softmax.cu, without __device__ __forceinline__.
#include <cmath>
#include <cstdio>

struct MD { float m, d; };

MD md_combine(MD a, MD b) {
    float d; 
    float m = fmaxf(a.m,b.m);
    if (m == -INFINITY){    
        d = 0;
        a.d = d;
        a.m = m;
        return a;
    }
    d = a.d * expf(a.m - m) + b.d * expf(b.m - m);
    a.d = d;
    a.m = m;
    return a;
}

static int fails = 0;

static bool same(float got, float want) {
    if (std::isnan(want)) return std::isnan(got);
    if (std::isinf(want)) return got == want;
    return std::fabs(got - want) <= 1e-6f * std::fmax(1.0f, std::fabs(want));
}

static void check(const char* name, MD a, MD b, float want_m, float want_d) {
    MD r = md_combine(a, b);
    bool ok = same(r.m, want_m) && same(r.d, want_d);
    if (!ok) fails++;
    printf("%s  %-32s got (m=%g, d=%g)  want (m=%g, d=%g)\n",
           ok ? "PASS" : "FAIL", name, r.m, r.d, want_m, want_d);
}

int main() {
    const float NI = -INFINITY;
    check("two normal parts",              {1, 1},    {2, 1},    2,   expf(-1.0f) + 1.0f);
    check("same max on both sides",        {3, 2},    {3, 5},    3,   7);
    check("empty + normal",                {NI, 0},   {2, 1},    2,   1);
    check("normal + empty",                {2, 1},    {NI, 0},   2,   1);
    check("empty + empty",                 {NI, 0},   {NI, 0},   NI,  0);
    check("empty + (-inf, 1)  [v1 case]",  {NI, 0},   {NI, 1},   NI,  0);
    check("(-100, 5) + (100, 1)",          {-100, 5}, {100, 1},  100, 1);
    printf("\n%d case(s) failed\n", fails);
    return fails ? 1 : 0;
}
