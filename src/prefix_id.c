#include "prefix_id.h"

#include <assert.h>
#include <string.h>

#if defined(__SHA__) && defined(__SSSE3__)
#include <immintrin.h>
#endif

/* FIPS 180-4, sections 4.2.2 and 6.2. */
static const uint32_t sha256_constants[64] = {
    0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1, 0x923f82a4, 0xab1c5ed5,
    0xd807aa98, 0x12835b01, 0x243185be, 0x550c7dc3, 0x72be5d74, 0x80deb1fe, 0x9bdc06a7, 0xc19bf174,
    0xe49b69c1, 0xefbe4786, 0x0fc19dc6, 0x240ca1cc, 0x2de92c6f, 0x4a7484aa, 0x5cb0a9dc, 0x76f988da,
    0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7, 0xc6e00bf3, 0xd5a79147, 0x06ca6351, 0x14292967,
    0x27b70a85, 0x2e1b2138, 0x4d2c6dfc, 0x53380d13, 0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85,
    0xa2bfe8a1, 0xa81a664b, 0xc24b8b70, 0xc76c51a3, 0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070,
    0x19a4c116, 0x1e376c08, 0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a, 0x5b9cca4f, 0x682e6ff3,
    0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208, 0x90befffa, 0xa4506ceb, 0xbef9a3f7, 0xc67178f2,
};

#if defined(__SHA__) && defined(__SSSE3__)
static void sha256_blocks(uint32_t state[8], const uint8_t *data, size_t blocks)
{
    /* SHA256RNDS2 takes ABEF and CDGH in descending lane order. */
    const __m128i swap_bytes = _mm_setr_epi8(3, 2, 1, 0, 7, 6, 5, 4, 11, 10, 9, 8, 15, 14, 13, 12);
    __m128i abef = _mm_set_epi32((int)state[0], (int)state[1], (int)state[4], (int)state[5]);
    __m128i cdgh = _mm_set_epi32((int)state[2], (int)state[3], (int)state[6], (int)state[7]);
    for (size_t block = 0; block < blocks; ++block, data += 64)
    {
        __m128i start_abef = abef, start_cdgh = cdgh;
        __m128i words[4];
        for (unsigned i = 0; i < 4; ++i)
            words[i] = _mm_shuffle_epi8(_mm_loadu_si128((const __m128i *)(data + i * 16)), swap_bytes);

        for (unsigned group = 0; group < 16; ++group)
        {
            unsigned oldest = group % 4;
            if (group >= 4)
            {
                __m128i next = words[(group + 1) % 4], middle = words[(group + 2) % 4], latest = words[(group + 3) % 4];
                __m128i partial = _mm_add_epi32(_mm_sha256msg1_epu32(words[oldest], next), _mm_alignr_epi8(latest, middle, 4));
                words[oldest] = _mm_sha256msg2_epu32(partial, latest);
            }
            __m128i rounds = _mm_add_epi32(words[oldest], _mm_loadu_si128((const __m128i *)(sha256_constants + group * 4)));
            cdgh = _mm_sha256rnds2_epu32(cdgh, abef, rounds);
            abef = _mm_sha256rnds2_epu32(abef, cdgh, _mm_srli_si128(rounds, 8));
        }
        abef = _mm_add_epi32(abef, start_abef);
        cdgh = _mm_add_epi32(cdgh, start_cdgh);
    }
    abef = _mm_shuffle_epi32(abef, _MM_SHUFFLE(0, 1, 2, 3));
    cdgh = _mm_shuffle_epi32(cdgh, _MM_SHUFFLE(0, 1, 2, 3));
    _mm_storeu_si128((__m128i *)state, _mm_unpacklo_epi64(abef, cdgh));
    _mm_storeu_si128((__m128i *)(state + 4), _mm_unpackhi_epi64(abef, cdgh));
}
#else
static uint32_t rotate_right(uint32_t value, unsigned shift)
{
    return (value >> shift) | (value << (32 - shift));
}

static void sha256_blocks(uint32_t state[8], const uint8_t *data, size_t blocks)
{
    for (size_t block = 0; block < blocks; ++block, data += 64)
    {
        uint32_t words[64];
        for (unsigned i = 0; i < 16; ++i)
            words[i] = (uint32_t)data[4 * i] << 24 | (uint32_t)data[4 * i + 1] << 16 |
                (uint32_t)data[4 * i + 2] << 8 | data[4 * i + 3];
        for (unsigned i = 16; i < 64; ++i)
        {
            uint32_t left = words[i - 15], right = words[i - 2];
            uint32_t sigma0 = rotate_right(left, 7) ^ rotate_right(left, 18) ^ (left >> 3);
            uint32_t sigma1 = rotate_right(right, 17) ^ rotate_right(right, 19) ^ (right >> 10);
            words[i] = words[i - 16] + sigma0 + words[i - 7] + sigma1;
        }

        uint32_t a = state[0], b = state[1], c = state[2], d = state[3];
        uint32_t e = state[4], f = state[5], g = state[6], h = state[7];
        for (unsigned i = 0; i < 64; ++i)
        {
            uint32_t sum1 = rotate_right(e, 6) ^ rotate_right(e, 11) ^ rotate_right(e, 25);
            uint32_t choose = (e & f) ^ (~e & g);
            uint32_t t1 = h + sum1 + choose + sha256_constants[i] + words[i];
            uint32_t sum0 = rotate_right(a, 2) ^ rotate_right(a, 13) ^ rotate_right(a, 22);
            uint32_t majority = (a & b) ^ (a & c) ^ (b & c);
            h = g;
            g = f;
            f = e;
            e = d + t1;
            d = c;
            c = b;
            b = a;
            a = t1 + sum0 + majority;
        }
        state[0] += a;
        state[1] += b;
        state[2] += c;
        state[3] += d;
        state[4] += e;
        state[5] += f;
        state[6] += g;
        state[7] += h;
    }
}
#endif

void rtx_sha256_init(RtxSha256 *sha)
{
    static const uint32_t initial[8] = {0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a, 0x510e527f, 0x9b05688c, 0x1f83d9ab, 0x5be0cd19};
    memcpy(sha->state, initial, sizeof(initial));
    sha->length = 0;
}

void rtx_sha256_update(RtxSha256 *sha, const void *data, size_t length)
{
    if (length == 0)
        return;
    const uint8_t *bytes = data;
    size_t buffered = (size_t)(sha->length % 64);
    sha->length += length;
    if (buffered != 0)
    {
        size_t copy = length < 64 - buffered ? length : 64 - buffered;
        memcpy(sha->block + buffered, bytes, copy);
        if (buffered + copy != 64)
            return;
        sha256_blocks(sha->state, sha->block, 1);
        bytes += copy;
        length -= copy;
    }
    if (length >= 64)
    {
        sha256_blocks(sha->state, bytes, length / 64);
        bytes += length - length % 64;
        length %= 64;
    }
    if (length != 0)
        memcpy(sha->block, bytes, length);
}

void rtx_sha256_finish(RtxSha256 *sha, uint8_t digest[32])
{
    size_t buffered = (size_t)(sha->length % 64);
    sha->block[buffered++] = 0x80;
    if (buffered > 56)
    {
        memset(sha->block + buffered, 0, 64 - buffered);
        sha256_blocks(sha->state, sha->block, 1);
        buffered = 0;
    }
    memset(sha->block + buffered, 0, 56 - buffered);
    uint64_t bits = sha->length * 8;
    for (unsigned i = 0; i < 8; ++i)
        sha->block[63 - i] = (uint8_t)(bits >> (i * 8));
    sha256_blocks(sha->state, sha->block, 1);
    for (unsigned i = 0; i < 32; ++i)
        digest[i] = (uint8_t)(sha->state[i / 4] >> (24 - i % 4 * 8));
}

static void hash_le(RtxSha256 *sha, uint64_t value, unsigned width)
{
    uint8_t bytes[8];
    for (unsigned i = 0; i < width; ++i)
        bytes[i] = (uint8_t)(value >> (i * 8));
    rtx_sha256_update(sha, bytes, width);
}

static uint8_t model_digest[32];
static bool model_bound;

bool rtx_prefix_bind_model(const RtxModel *model, RtxError *error)
{
    size_t shards = rtx_model_shard_count(model);
    if (model_bound || shards == 0)
    {
        rtx_error(error, "Prefix IDs require one loaded target model per server process");
        return false;
    }

    static const char domain[] = "rtx6000-llm-inference/target-safetensors/1";
    RtxSha256 sha;
    rtx_sha256_init(&sha);
    rtx_sha256_update(&sha, domain, sizeof(domain));
    for (size_t i = 0; i < shards; ++i)
    {
        const char *name;
        size_t size;
        const void *data = rtx_model_shard_at(model, i, &name, &size);
        assert(data != NULL && size != 0);
        size_t name_length = strlen(name);
        hash_le(&sha, name_length, 8);
        rtx_sha256_update(&sha, name, name_length);
        hash_le(&sha, size, 8);
        rtx_sha256_update(&sha, data, size);
    }
    rtx_sha256_finish(&sha, model_digest);
    model_bound = true;
    return true;
}

bool rtx_prefix_id(const uint32_t *tokens, uint32_t count, char id[65])
{
    if (!model_bound || (tokens == NULL && count != 0))
    {
        id[0] = '\0';
        return false;
    }

    /* Revision covers the production prefill arithmetic and serialized checkpoint layout. */
    static const char domain[] = "rtx6000-llm-inference/text-prefix/gemma4-31b-fp8-parallel-single-p-prefill-kv1";
    RtxSha256 sha;
    rtx_sha256_init(&sha);
    rtx_sha256_update(&sha, domain, sizeof(domain));
    rtx_sha256_update(&sha, model_digest, sizeof(model_digest));
    hash_le(&sha, count, 4);
#if defined(__BYTE_ORDER__) && __BYTE_ORDER__ == __ORDER_LITTLE_ENDIAN__
    rtx_sha256_update(&sha, tokens, (size_t)count * sizeof(*tokens));
#else
    for (uint32_t i = 0; i < count; ++i)
        hash_le(&sha, tokens[i], 4);
#endif

    static const char hex[] = "0123456789abcdef";
    uint8_t digest[32];
    rtx_sha256_finish(&sha, digest);
    for (size_t i = 0; i < sizeof(digest); ++i)
    {
        id[i * 2] = hex[digest[i] >> 4];
        id[i * 2 + 1] = hex[digest[i] & 15];
    }
    id[64] = '\0';
    return true;
}
