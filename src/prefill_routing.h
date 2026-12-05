#ifndef RTX_PREFILL_ROUTING_H
#define RTX_PREFILL_ROUTING_H

#include <stdbool.h>
#include <stdint.h>

/* Pageable host restore measured on PCIe 5.0 x16. Unknown links use x4. */
static inline double rtx_pcie_host_bytes_per_ms(double link)
{
    return 40400000.0 * (link > 0 ? link : 128) / 512;
}

static inline double rtx_pcie_staged_bytes_per_ms(double input_link, double output_link)
{
    return 1 / (1 / rtx_pcie_host_bytes_per_ms(input_link) + 1 / rtx_pcie_host_bytes_per_ms(output_link));
}

/* Measured on the x16 RTX PRO 6000 (Gemma 4 31B, production FP8 MTP4).
 * Each entry bounds configurations no larger in either dimension. Single-token
 * prefill uses its own attention kernel. Times are rounded up to microseconds.
 * Dominated entries, and entries already outside the 500 ms budget, are omitted. */
static inline bool rtx_local_prefill_allowed(uint32_t cached, uint32_t fresh, double transfer_ms)
{
    static const struct
    {
        uint32_t prefix, suffix, microseconds;
    } measured[] = {
        {0, 1, 21494},
        {0, 32, 24925},
        {0, 128, 33995},
        {0, 300, 68155},
        {0, 512, 93809},
        {0, 768, 141869},
        {0, 1024, 180797},
        {0, 1536, 277315},
        {0, 2048, 361067},
        {0, 2364, 427863},
        {16384, 1, 23428},
        {16384, 32, 57978},
        {16384, 128, 64743},
        {16384, 300, 106398},
        {16384, 512, 158760},
        {16384, 768, 226435},
        {16384, 1024, 276258},
        {16384, 1515, 416163},
        {16384, 1536, 425000},
        {16384, 1686, 453015},
        {32768, 1260, 453992},
        {65536, 1, 25056},
        {65536, 32, 138740},
        {65536, 128, 145406},
        {65536, 300, 185122},
        {65536, 512, 321614},
        {65536, 675, 384646},
        {131072, 1, 27054},
        {131072, 32, 245577},
        {131072, 128, 253729},
        {131072, 300, 304693},
        {196608, 1, 28891},
        {196608, 32, 353230},
        {196608, 128, 361880},
        {196608, 300, 433790},
        {196608, 316, 439014},
        {229376, 214, 447294},
        {253952, 1, 31786},
        {253952, 32, 446747},
    };

    /* Restoration and first-token selection still need the reserve on an exact hit. */
    double transfer_limit_us = 500000.0 - 43746.0;
    if (!(transfer_ms >= 0 && transfer_ms < transfer_limit_us / 1000.0))
        return false;
    if (fresh == 0)
        return true;
    for (unsigned i = 0; i < sizeof(measured) / sizeof(measured[0]); i++)
        if (cached <= measured[i].prefix && fresh <= measured[i].suffix &&
            (fresh == 1) == (measured[i].suffix == 1) &&
            transfer_ms < (transfer_limit_us - measured[i].microseconds) / 1000.0)
            return true;
    return false;
}

/* Single-request cold prefill on the same target. T(end) - T(start)
 * estimates remaining work for FIFO preemption, independently of local admission.
 * Interpolate cumulative wall time, including the final 2 Ki extrapolated from
 * the last two measured prefixes. Inputs to this helper are validated tokens. */
static inline double rtx_cold_prefill_ms(uint32_t tokens)
{
    static const struct { uint32_t tokens, ms; } cold[] = {
        {0, 0}, {2048, 343}, {16384, 3590}, {65536, 22574},
        {131072, 67069}, {196608, 136336}, {260096, 225461}
    };
    for (unsigned i = 1; i < sizeof(cold) / sizeof(cold[0]); i++)
        if (tokens <= cold[i].tokens || i == sizeof(cold) / sizeof(cold[0]) - 1)
            return cold[i - 1].ms + ((double)tokens - cold[i - 1].tokens) *
                (cold[i].ms - cold[i - 1].ms) / (cold[i].tokens - cold[i - 1].tokens);
    return 0;
}

static inline double rtx_prefill_estimated_ms(uint32_t cached, uint32_t fresh)
{
    return rtx_cold_prefill_ms(cached + fresh) - rtx_cold_prefill_ms(cached);
}

#endif
