// Reuse a prepared PSF after an allocation fails while making its responses.
// With one thread the allocations of a call occur in a fixed order.
#include "mtmfs_clean.hpp"

#include <cstdlib>
#include <new>
#include <vector>

static thread_local int remaining = -1;

void* operator new(std::size_t n) {
    if (remaining > 0 && --remaining == 0) throw std::bad_alloc();
    if (void* p = std::malloc(n ? n : 1)) return p;
    throw std::bad_alloc();
}
void operator delete(void* p) noexcept { std::free(p); }
void operator delete(void* p, std::size_t) noexcept { std::free(p); }

int main() {
    constexpr int n = 48, size = n * n, centre = (n / 2) * (n + 1);
    std::vector<float> psf(3 * size), image(2 * size);
    psf[centre] = psf[2 * size + centre] = 1.0f;
    image[centre] = 1.0f;
    image[centre + n + 1] = image[size + centre] = 0.2f;
    const std::vector<float> scales{0.0f, 3.0f, 6.0f};
    const auto prepare = [&] { return mtmfs::prepare_psf(psf.data(), 2, n, n, scales, 1); };
    const auto run = [&](const auto& prepared, int fail = -1) {
        auto residual = image;
        std::vector<float> model(2 * size);
        remaining = fail;
        mtmfs::clean<float>(residual.data(), model.data(), nullptr, {}, 2, n, n, scales, 0.6f, 5, 0.2f, 0.0f, 0.0f,
                            {}, {}, false, 1, true, false, prepared.get());
        remaining = -1;
        return model;
    };
    const auto expected = run(prepare());
    if (expected == std::vector<float>(2 * size)) return 1;
    for (int fail = 1; fail < 1000; ++fail) {
        const auto prepared = prepare();
        try {
            const auto actual = run(prepared, fail);
            return fail > 1 && actual == expected ? 0 : 2;
        } catch (const std::bad_alloc&) {
            remaining = -1;
            if (run(prepared) != expected) return 3;
        }
    }
    return 4;
}
