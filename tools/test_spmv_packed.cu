/* Independent CPU-oracle checks for every CSR format and SpMV direction.
   nvcc -O2 -arch=sm_120 -DVBITS=128 -DDISABLE_NVTX -I. -Icub \
       tools/test_spmv_packed.cu -o /tmp/test_spmv_packed
   Run for VBITS=64,128,256. No production matrix or job files are used. */
#include <cuda_runtime.h>
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>
#include "cub/spmv_engine.h"
#include "cub/spmv_format.h"

extern "C" void *spmv_engine_init(int *);
extern "C" void spmv_engine_free(void *);
extern "C" void spmv_engine_set_kernel(void *, int);
extern "C" void spmv_engine_run_csr(void *, spmv_data_t *, uint32_t, uint32_t);
extern "C" void spmv_engine_run_trans_csr(void *, spmv_data_t *, uint32_t, uint32_t);
extern "C" void spmv_engine_run_bits(void *, spmv_data_t *, uint32_t, uint32_t);
extern "C" void spmv_engine_run_trans_bits(void *, spmv_data_t *, uint32_t, uint32_t);

#define CHECK(x) do { if (!(x)) { fprintf(stderr, "FAIL line %d: %s\n", __LINE__, #x); exit(1); } } while (0)
#define GPU(x) do { cudaError_t e = (x); if (e != cudaSuccess) { fprintf(stderr, "%s: %s\n", #x, cudaGetErrorString(e)); exit(1); } } while (0)

static uint64_t state = 0x8b713ccaaa234defULL;
static uint64_t random_word() {
    state ^= state << 13; state ^= state >> 7; state ^= state << 17;
    return state;
}

static void test_codecs() {
    for (uint32_t count = 0; count < 513; count++) {
        std::vector<uint32_t> encoded((3 * count + 3) / 4 + 1, 0);
        std::vector<uint32_t> values(count);
        uint8_t *out = (uint8_t *)encoded.data();
        for (uint32_t j = 0; j < count; j++) {
            values[j] = j % 7 == 0 ? 0xffffff : random_word() & 0xffffff;
            spmv_col24_put(out, j, values[j]);
            for (uint32_t k = 0; k < 3; k++)
                CHECK(out[3 * j + k] == ((values[j] >> (8 * k)) & 255));
        }
        for (uint32_t j = 0; j < count; j++) CHECK(spmv_col24_at(encoded.data(), j) == values[j]);
    }
    // 24-bit columns only for blocks whose every local index fits
    CHECK(spmv_col_bytes(1, 0) == 3);
    CHECK(spmv_col_bytes(1, 1u << 24) == 3);
    CHECK(spmv_col_bytes(1, (1u << 24) + 1) == 4);
    CHECK(spmv_col_bytes(1, UINT32_MAX) == 4);
    CHECK(spmv_col_bytes(0, 100) == 4);
}

static uint32_t colbits_pattern(uint32_t idx, uint32_t mask) {
    if (idx == 0) return 0u;
    if (idx == 1) return mask;
    if (idx == 2) return 1u & mask;
    if (idx == 3) return (mask - 1u) & mask;
    uint32_t x = idx ^ 0x9e3779b9u;
    x ^= x >> 16;
    x *= 0x85ebca6bu;
    x ^= x >> 13;
    x *= 0xc2b2ae35u;
    x ^= x >> 16;
    return x & mask;
}

__global__ void decode_colbits_all_kernel(const uint32_t * __restrict__ packed,
                                          uint32_t * __restrict__ out,
                                          uint32_t nnz, uint32_t bits,
                                          uint32_t mask) {
    uint32_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < nnz)
        out[idx] = spmv_colbits_at(packed, idx, bits, mask);
}

__global__ void decode_colbits_packed_kernel(const uint32_t * __restrict__ packed,
                                             uint32_t * __restrict__ out,
                                             uint32_t nnz, uint32_t bits,
                                             uint32_t mask) {
    uint32_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < nnz)
        out[idx] = spmv_colbits_at_packed(packed, idx, bits, mask);
}

__global__ void decode_colbits_indexed_kernel(const uint32_t * __restrict__ packed,
                                              const uint32_t * __restrict__ indices,
                                              uint32_t * __restrict__ out,
                                              uint32_t count, uint32_t bits,
                                              uint32_t mask) {
    uint32_t tid = blockIdx.x * blockDim.x + threadIdx.x;
    if (tid < count)
        out[tid] = spmv_colbits_at_packed(packed, indices[tid], bits, mask);
}

static void test_colbits_host() {
    // Bit-width boundaries across 0..UINT32_MAX, including exact powers of two.
    CHECK(spmv_col_bits(0u) == 1u);
    CHECK(spmv_col_bits(1u) == 1u);
    CHECK(spmv_col_bits(2u) == 1u);
    CHECK(spmv_col_bits(3u) == 2u);
    CHECK(spmv_col_bits(4u) == 2u);
    CHECK(spmv_col_bits(5u) == 3u);
    for (uint32_t b = 1; b <= 31; ++b) {
        uint32_t pow2 = 1u << b;
        CHECK(spmv_col_bits(pow2) == b);
        CHECK(spmv_col_bits(pow2 + 1u) == b + 1u);
        CHECK(spmv_col_mask(b) == ((b == 31) ? 0x7fffffffu : ((1u << b) - 1u)));
    }
    CHECK(spmv_col_bits(UINT32_MAX) == 32u);
    CHECK(spmv_col_mask(0u) == 0u);
    CHECK(spmv_col_mask(32u) == UINT32_MAX);
    CHECK(spmv_col_mask(64u) == UINT32_MAX);

    // nnz == 0 safety and 32-bit passthrough word counts.
    for (uint32_t b : {0u, 1u, 16u, 20u, 31u, 32u}) {
        CHECK(spmv_colbits_words(0, b) == 0);
        spmv_colbits_packer_t empty;
        spmv_colbits_packer_init(&empty, nullptr, b);
        CHECK(spmv_colbits_packer_finish(&empty) == 0);
    }
    CHECK(spmv_colbits_words(137, 32) == 137);

    // Host pack/decode across all bit widths 1..32 and boundary counts,
    // verifying uninitialized buffer overwrite, +1 zero word, idempotent
    // finish, overflow rejection, and no OOB store. Uses colbits_pattern()
    // exclusively so the shared random_word() stream stays identical for
    // test_rowbits() and test_matrix().
    for (uint32_t bits = 1; bits <= 32; ++bits) {
        const uint32_t mask = spmv_col_mask(bits);
        for (uint32_t nnz : {1u, 2u, 3u, 31u, 32u, 33u, 63u, 64u, 65u, 129u, 513u}) {
            const size_t words = spmv_colbits_words(nnz, bits);
            CHECK(words > 0);
            std::vector<uint32_t> values(nnz);
            for (uint32_t j = 0; j < nnz; ++j)
                values[j] = colbits_pattern(j, mask);
            std::vector<uint32_t> packed(words + 2, 0xdeadbeefu);
            spmv_colbits_packer_t packer;
            spmv_colbits_packer_init(&packer, packed.data(), bits);
            for (uint32_t j = 0; j < nnz; ++j)
                spmv_colbits_packer_push(&packer, values[j]);
            CHECK(spmv_colbits_packer_finish(&packer) == words);
            CHECK(!packer.overflow);
            // A second finish call must be a no-op and never write past words.
            CHECK(spmv_colbits_packer_finish(&packer) == words);
            // Trailing +1 padding word must be zeroed for 1..31 bits, and
            // sentinel words past spmv_colbits_words must remain untouched.
            if (bits < 32)
                CHECK(packed[words - 1] == 0u);
            CHECK(packed[words] == 0xdeadbeefu);
            CHECK(packed[words + 1] == 0xdeadbeefu);
            for (uint32_t j = 0; j < nnz; ++j)
                CHECK(spmv_colbits_at_host(packed.data(), j, bits, mask) == values[j]);

            // Array wrapper parity against streaming packer.
            std::vector<uint32_t> packed2(words + 1, 0xfeedfaceu);
            CHECK(spmv_pack_colbits(packed2.data(), values.data(), nnz, bits) == 0);
            CHECK(packed2[words] == 0xfeedfaceu);
            CHECK(memcmp(packed.data(), packed2.data(), words * sizeof(uint32_t)) == 0);
        }
        // Out-of-range column index (mask + 1) must be rejected, not truncated.
        if (bits < 32) {
            uint32_t bad_vals[3] = {0u, mask + 1u, 1u};
            std::vector<uint32_t> out(spmv_colbits_words(3, bits) + 1, 0u);
            spmv_colbits_packer_t bad;
            spmv_colbits_packer_init(&bad, out.data(), bits);
            for (uint32_t v : bad_vals)
                spmv_colbits_packer_push(&bad, v);
            CHECK(bad.overflow == 1);
            CHECK(spmv_colbits_packer_finish(&bad) == 0);
            CHECK(spmv_pack_colbits(out.data(), bad_vals, 3, bits) == -1);
        }
    }
    uint32_t zero_val = 0u;
    CHECK(spmv_pack_colbits(&zero_val, &zero_val, 1, 0) == -1);
    CHECK(spmv_colbits_at_host(&zero_val, 0, 0, 0) == 0u);
}

static void test_colbits_gpu() {
    // Round-trip parity across original values, host decoder, and GPU decoder
    // (including bits == 32 passthrough without a +1 padding word, and bits == 0),
    // with exact device allocations so compute-sanitizer --tool memcheck catches
    // any out-of-bounds read.
    {
        uint32_t *d_out = nullptr;
        uint32_t host_out = 0x12345678u;
        GPU(cudaMalloc(&d_out, sizeof(uint32_t)));
        decode_colbits_all_kernel<<<1, 1>>>(nullptr, d_out, 1, 0, 0);
        GPU(cudaGetLastError());
        GPU(cudaMemcpy(&host_out, d_out, sizeof(uint32_t), cudaMemcpyDeviceToHost));
        CHECK(host_out == 0u);
        GPU(cudaFree(d_out));
    }
    for (uint32_t bits : {1u, 2u, 10u, 16u, 19u, 20u, 21u, 24u, 25u, 31u, 32u}) {
        const uint32_t mask = spmv_col_mask(bits);
        for (uint32_t nnz : {1u, 2u, 31u, 32u, 33u, 64u, 65u, 513u, 4099u}) {
            const size_t words = spmv_colbits_words(nnz, bits);
            std::vector<uint32_t> values(nnz), packed(words, 0xffffffffu), gpu_out(nnz, 0u);
            bool saw_straddle = false;
            for (uint32_t j = 0; j < nnz; ++j) {
                values[j] = colbits_pattern(j, mask);
                uint32_t shift = (uint32_t)(((uint64_t)j * bits) & 31ULL);
                if (shift + bits > 32u)
                    saw_straddle = true;
            }
            // Every width < 32 that does not divide 32 must exercise
            // word-straddling indices once nnz >= 32.
            if (bits < 32u && nnz >= 32u && (32u % bits) != 0)
                CHECK(saw_straddle);
            CHECK(spmv_pack_colbits(packed.data(), values.data(), nnz, bits) == 0);
            for (uint32_t j = 0; j < nnz; ++j)
                CHECK(spmv_colbits_at_host(packed.data(), j, bits, mask) == values[j]);

            uint32_t *d_packed = nullptr, *d_out = nullptr;
            GPU(cudaMalloc(&d_packed, words * sizeof(uint32_t)));
            GPU(cudaMalloc(&d_out, (size_t)nnz * sizeof(uint32_t)));
            GPU(cudaMemcpy(d_packed, packed.data(), words * sizeof(uint32_t),
                           cudaMemcpyHostToDevice));
            int blocks = (int)((nnz + 255u) / 256u);
            decode_colbits_all_kernel<<<blocks, 256>>>(d_packed, d_out, nnz, bits, mask);
            GPU(cudaGetLastError());
            GPU(cudaMemcpy(gpu_out.data(), d_out, (size_t)nnz * sizeof(uint32_t),
                           cudaMemcpyDeviceToHost));
            CHECK(gpu_out[0] == values[0]);
            CHECK(gpu_out[nnz - 1] == values[nnz - 1]);
            for (uint32_t j = 0; j < nnz; ++j)
                CHECK(gpu_out[j] == values[j]);
            if (bits < 32u) {
                GPU(cudaMemset(d_out, 0xff, (size_t)nnz * sizeof(uint32_t)));
                decode_colbits_packed_kernel<<<blocks, 256>>>(d_packed, d_out, nnz, bits, mask);
                GPU(cudaGetLastError());
                GPU(cudaMemcpy(gpu_out.data(), d_out, (size_t)nnz * sizeof(uint32_t),
                               cudaMemcpyDeviceToHost));
                for (uint32_t j = 0; j < nnz; ++j)
                    CHECK(gpu_out[j] == values[j]);
            }
            GPU(cudaFree(d_out));
            GPU(cudaFree(d_packed));
        }
    }
}

static void test_colbits_4g(bool use_gpu, bool require_gpu = false) {
    // Real > 2^32 bit-offset test: nnz = 200,000,000, bits = 22 ->
    // max bit_off = 4.4e9 (> 2^32 = 4.2949e9), ~550 MB packed buffer.
    // Run last in GPU mode so smaller packed-CSR matrix tests always run
    // first; if another GPU job leaves < ~550 MB free VRAM, skip the device
    // upload with a notice unless --require-4g was requested.
    const uint32_t nnz  = 200000000u;
    const uint32_t bits = 22u;
    const uint32_t mask = spmv_col_mask(bits);
    const size_t words  = spmv_colbits_words(nnz, bits);
    CHECK((uint64_t)(nnz - 1u) * bits > (1ULL << 32));
    uint32_t *d_packed = nullptr;
    if (use_gpu) {
        cudaError_t alloc_err = cudaMalloc(&d_packed, words * sizeof(uint32_t));
        if (alloc_err == cudaErrorMemoryAllocation && !require_gpu) {
            cudaGetLastError();
            printf("SKIP >2^32-bit colbits GPU probe (insufficient free VRAM)\n");
            return;
        }
        GPU(alloc_err);
    }

    std::vector<uint32_t> packed(words, 0xffffffffu);
    spmv_colbits_packer_t packer;
    spmv_colbits_packer_init(&packer, packed.data(), bits);
    for (uint32_t j = 0; j < nnz; ++j)
        spmv_colbits_packer_push(&packer, colbits_pattern(j, mask));
    CHECK(spmv_colbits_packer_finish(&packer) == words);
    CHECK(!packer.overflow);
    CHECK(packed[words - 1] == 0u);

    // Probe start [0, 4096), across the 2^32-bit boundary, and end [nnz-4096, nnz).
    const uint32_t cross = (uint32_t)((1ULL << 32) / bits);
    std::vector<uint32_t> probes;
    probes.reserve(12288);
    for (uint32_t j = 0; j < 4096u; ++j)
        probes.push_back(j);
    for (uint32_t j = cross - 2048u; j < cross + 2048u; ++j)
        probes.push_back(j);
    for (uint32_t j = nnz - 4096u; j < nnz; ++j)
        probes.push_back(j);

    bool saw_high_straddle = false;
    for (uint32_t idx : probes) {
        uint64_t bit_off = (uint64_t)idx * bits;
        if (bit_off > (1ULL << 32) && ((uint32_t)(bit_off & 31ULL) + bits > 32u))
            saw_high_straddle = true;
        CHECK(spmv_colbits_at_host(packed.data(), idx, bits, mask) ==
              colbits_pattern(idx, mask));
    }
    CHECK(saw_high_straddle);

    if (!use_gpu)
        return;

    uint32_t *d_probes = nullptr, *d_out = nullptr;
    const uint32_t count = (uint32_t)probes.size();
    std::vector<uint32_t> gpu_out(count, 0u);
    GPU(cudaMalloc(&d_probes, (size_t)count * sizeof(uint32_t)));
    GPU(cudaMalloc(&d_out, (size_t)count * sizeof(uint32_t)));
    GPU(cudaMemcpy(d_packed, packed.data(), words * sizeof(uint32_t),
                   cudaMemcpyHostToDevice));
    GPU(cudaMemcpy(d_probes, probes.data(), (size_t)count * sizeof(uint32_t),
                   cudaMemcpyHostToDevice));
    decode_colbits_indexed_kernel<<<(count + 255u) / 256u, 256>>>(
            d_packed, d_probes, d_out, count, bits, mask);
    GPU(cudaGetLastError());
    GPU(cudaMemcpy(gpu_out.data(), d_out, (size_t)count * sizeof(uint32_t),
                   cudaMemcpyDeviceToHost));
    for (uint32_t i = 0; i < count; ++i)
        CHECK(gpu_out[i] == colbits_pattern(probes[i], mask));
    GPU(cudaFree(d_out));
    GPU(cudaFree(d_probes));
    GPU(cudaFree(d_packed));
}

static void test_tile_rows() {
    // Leading, interior and trailing empty rows, a split long row,
    // an exact boundary, and a final partial tile.
    for (const auto &ptr : {std::vector<uint32_t>{0, 0, 0},
                            std::vector<uint32_t>{0, 0, 512, 512, 512, 2048, 2048},
                            std::vector<uint32_t>{0, 0, 512, 512, 512, 2048, 2051, 2051}}) {
        const size_t entries = (ptr.back() + 511) / 512;
        CHECK(spmv_tile_row_bytes(ptr.back()) == entries * sizeof(uint32_t));
        std::vector<uint32_t> tiles(entries + 1, UINT32_MAX);
        spmv_pack_tile_rows(tiles.data(), ptr.data(), ptr.size() - 1);
        for (size_t t = 0; t < entries; ++t) {
            auto next = std::upper_bound(ptr.begin(), ptr.end(), t * 512);
            CHECK(tiles[t] == next - ptr.begin() - 1);
        }
        CHECK(tiles.back() == UINT32_MAX);
    }
}

static void test_rowbits() {
    std::vector<uint32_t> ptr(1537, 0);
    for (size_t r = 0; r + 1 < ptr.size(); ++r) {
        uint32_t len = r < 128 || (r >= 256 && r < 512) || r >= 1500 ?
                       0 : random_word() % 65;
        if (r == 600) len = 70000;
        ptr[r + 1] = ptr[r] + len;
    }
    const uint32_t rows = (uint32_t)ptr.size() - 1;
    const size_t bytes = spmv_rowbits_bytes(ptr.back(), rows);
    CHECK(bytes == ((ptr.back() + rows + 31) / 32) * 4);
    std::vector<uint32_t> packed(bytes / 4 + 1, 0x13579bdf);
    spmv_pack_rowbits(packed.data(), ptr.data(), rows);
    CHECK(packed.back() == 0x13579bdf);
    std::vector<uint32_t> decoded(ptr.size());
    spmv_unpack_rowbits(decoded.data(), packed.data(), rows);
    CHECK(decoded == ptr);

    auto row_at = [&](uint32_t j) {
        return (uint32_t)(std::upper_bound(ptr.begin(), ptr.end(), j) - ptr.begin() - 1);
    };
    for (uint32_t begin = 0; begin < ptr.back(); begin += SPMV_TILE_NNZ) {
        const uint32_t first = row_at(begin);
        const uint32_t end = std::min(begin + SPMV_TILE_NNZ, ptr.back());
        for (uint32_t stride : {1u, 4u, 16u, 32u}) {
            for (uint32_t group = 0; group < stride; ++group) {
                spmv_rowbits_cursor cursor(packed.data(), first, begin);
                for (uint32_t j = begin + group; j < end; j += stride)
                    CHECK(cursor.at(j) == row_at(j));
            }
        }
        spmv_rowbits_cursor cursor(packed.data(), first, begin);
        for (uint32_t j = begin; j < end;) {
            const uint32_t row = row_at(j);
            CHECK(cursor.at(j) == row);
            const uint32_t next = cursor.segment_end(end);
            CHECK(next == std::min(ptr[row + 1], end));
            j = next;
        }
    }
    CHECK(spmv_rowbits_bytes(UINT32_MAX, 33) == 536870916);
}

static void test_matrix(uint32_t rows, uint32_t cols, int shape,
                        bool prime_empty, bool indexed) {
    std::vector<uint32_t> ptr(rows + 1, 0), idx;
    for (uint32_t r = 0; r < rows; r++) {
        uint32_t len = shape == 0 ? (r % 7 == 0 ? 0 : random_word() % 13) :
                       shape == 1 ? 1024 : shape == 2 ? 2200 :
                       shape == 4 ? random_word() % 41 : 0;
        if (shape == 0 && r == 129) len = 70000;  // wide row group, warp splits
        if (shape == 0 && (r < 64 || (r >= 256 && r < 512))) len = 0;
        if (r + 1 == rows) len = 0;               // trailing empty row
        for (uint32_t j = 0; j < len; j++) {
            uint32_t c = random_word() % cols;
            // shape 4: a block 2^24 columns wide, the widest that keeps
            // 24-bit columns; indices at the top end and with a high byte
            // of 0xff exercise every byte of the device decoder
            if (shape == 4 && j % 4 == 0) c = cols - 1 - random_word() % 256;
            if (shape == 4 && j % 4 == 1) c = (0xff0000u | (uint32_t)random_word()) % cols;
            idx.push_back(c);
        }
        ptr[r + 1] = idx.size();
    }
    std::vector<v_t> input(std::max(rows, cols));
    for (v_t &v : input) for (int w = 0; w < VWORDS; w++) v.w[w] = random_word();
    v_t *dx, *dy;
    GPU(cudaMalloc(&dx, input.size() * sizeof(v_t)));
    GPU(cudaMalloc(&dy, input.size() * sizeof(v_t)));
    GPU(cudaMemcpy(dx, input.data(), input.size() * sizeof(v_t), cudaMemcpyHostToDevice));
    for (uint32_t cb : {4u, 3u}) for (uint32_t rf : {SPMV_ROWS_U32, SPMV_ROWS_BITS}) {
        if (rf == SPMV_ROWS_BITS && !indexed) continue;
        size_t rb = rf == SPMV_ROWS_BITS ? spmv_rowbits_bytes(ptr.back(), rows) :
                    ptr.size() * 4;
        std::vector<uint32_t> row((rb + 3) / 4, 0);
        if (rf == SPMV_ROWS_BITS) spmv_pack_rowbits(row.data(), ptr.data(), rows);
        else memcpy(row.data(), ptr.data(), rb);
        size_t words = spmv_col_words(idx.size(), cb);
        size_t tile_words = indexed ? spmv_tile_row_bytes(idx.size()) / 4 : 0;
        std::vector<uint32_t> col(std::max((size_t)1, words + tile_words), 0);
        if (cb == 4 && !idx.empty()) memcpy(col.data(), idx.data(), idx.size() * 4);
        else for (size_t j = 0; j < idx.size(); j++)
            spmv_col24_put(col.data(), j, idx[j]);
        if (indexed)
            spmv_pack_tile_rows(col.data() + words, ptr.data(), rows);
        const uint32_t format = rf | (indexed ? SPMV_ROWS_TILE_INDEX : 0);
        uint32_t *dr, *dc;
        GPU(cudaMalloc(&dr, rb)); GPU(cudaMalloc(&dc, col.size() * 4));
        GPU(cudaMemcpy(dr, row.data(), rb, cudaMemcpyHostToDevice));
        GPU(cudaMemcpy(dc, col.data(), col.size() * 4, cudaMemcpyHostToDevice));
        int bits;
        void *engine = spmv_engine_init(&bits);
        CHECK(bits == VBITS);
        spmv_data_t data = {};
        data.vector_in = (CUdeviceptr)dx; data.vector_out = (CUdeviceptr)dy;
        data.col_entries = (CUdeviceptr)dc; data.row_entries = (CUdeviceptr)dr;
        data.num_rows = rows; data.num_col_entries = idx.size();
        if (prime_empty) {
            uint32_t *empty;
            GPU(cudaMalloc(&empty, ptr.size() * 4)); GPU(cudaMemset(empty, 0, ptr.size() * 4));
            spmv_data_t zero = data; zero.row_entries = (CUdeviceptr)empty; zero.num_col_entries = 0;
            spmv_engine_run_csr(engine, &zero, 4, SPMV_ROWS_U32);
            GPU(cudaDeviceSynchronize()); GPU(cudaFree(empty));
        }
        auto matches_oracle = [&](int mode, int transpose) {
            spmv_engine_set_kernel(engine, mode);
            size_t n = transpose ? cols : rows;
            std::vector<v_t> expected(n), actual(n);
            for (v_t &v : expected) for (int w = 0; w < VWORDS; w++) v.w[w] = random_word();
            GPU(cudaMemcpy(dy, expected.data(), n * sizeof(v_t), cudaMemcpyHostToDevice));
            for (uint32_t r = 0; r < rows; r++) for (uint32_t j = ptr[r]; j < ptr[r + 1]; j++)
                for (int w = 0; w < VWORDS; w++)
                    expected[transpose ? idx[j] : r].w[w] ^= input[transpose ? r : idx[j]].w[w];
            if (transpose) spmv_engine_run_trans_csr(engine, &data, cb, format);
            else spmv_engine_run_csr(engine, &data, cb, format);
            GPU(cudaMemcpy(actual.data(), dy, n * sizeof(v_t), cudaMemcpyDeviceToHost));
            return memcmp(actual.data(), expected.data(), n * sizeof(v_t)) == 0;
        };
        for (int mode = 0; mode <= 2; mode++) for (int transpose = 0; transpose <= 1; transpose++)
            CHECK(matches_oracle(mode, transpose));
        if (indexed && rf != SPMV_ROWS_BITS && !idx.empty()) {
            // Point every tile at the last row (empty in every shape). That
            // stays in bounds, but every kernel that reads the index now
            // credits all nonzeros to that row, so a pass here would mean
            // the index was never used.
            std::vector<uint32_t> wrong(tile_words, rows - 1);
            GPU(cudaMemcpy(dc + words, wrong.data(), tile_words * 4, cudaMemcpyHostToDevice));
            for (int mode = 0; mode <= 2; mode++) for (int transpose = 0; transpose <= 1; transpose++)
                CHECK(!matches_oracle(mode, transpose));
        }
        spmv_engine_free(engine); GPU(cudaFree(dr)); GPU(cudaFree(dc));
    }

    // Verify spmv_engine_run_bits / spmv_engine_run_trans_bits on the identical
    // matrix and input vector across minimum bit-width, non-byte-aligned widths,
    // 24-bit, 31-bit, and 32-bit passthrough. Save and restore PRNG state so
    // the random sequence seen by subsequent test_matrix() calls is unchanged.
    const uint64_t saved_state = state;
    const uint32_t min_bits = spmv_col_bits(cols);
    std::vector<uint32_t> bit_widths = {min_bits};
    for (uint32_t cand : {20u, 24u, 25u, 31u, 32u}) {
        if (cand > min_bits)
            bit_widths.push_back(cand);
    }
    for (uint32_t cbits : bit_widths) for (uint32_t rf : {SPMV_ROWS_U32, SPMV_ROWS_BITS}) {
        if (rf == SPMV_ROWS_BITS && !indexed) continue;
        size_t rb = rf == SPMV_ROWS_BITS ? spmv_rowbits_bytes(ptr.back(), rows) :
                    ptr.size() * 4;
        std::vector<uint32_t> row((rb + 3) / 4, 0);
        if (rf == SPMV_ROWS_BITS) spmv_pack_rowbits(row.data(), ptr.data(), rows);
        else memcpy(row.data(), ptr.data(), rb);
        size_t words = spmv_colbits_words((uint32_t)idx.size(), cbits);
        size_t tile_words = indexed ? spmv_tile_row_bytes(idx.size()) / 4 : 0;
        std::vector<uint32_t> col(std::max((size_t)1, words + tile_words), 0xdeadbeefu);
        if (!idx.empty())
            CHECK(spmv_pack_colbits(col.data(), idx.data(), (uint32_t)idx.size(), cbits) == 0);
        else
            col[0] = 0;
        if (indexed)
            spmv_pack_tile_rows(col.data() + words, ptr.data(), rows);
        const uint32_t format = rf | (indexed ? SPMV_ROWS_TILE_INDEX : 0);
        uint32_t *dr, *dc;
        GPU(cudaMalloc(&dr, rb)); GPU(cudaMalloc(&dc, col.size() * 4));
        GPU(cudaMemcpy(dr, row.data(), rb, cudaMemcpyHostToDevice));
        GPU(cudaMemcpy(dc, col.data(), col.size() * 4, cudaMemcpyHostToDevice));
        int bits;
        void *engine = spmv_engine_init(&bits);
        CHECK(bits == VBITS);
        spmv_data_t data = {};
        data.vector_in = (CUdeviceptr)dx; data.vector_out = (CUdeviceptr)dy;
        data.col_entries = (CUdeviceptr)dc; data.row_entries = (CUdeviceptr)dr;
        data.num_rows = rows; data.num_col_entries = idx.size();
        if (prime_empty) {
            uint32_t *empty;
            GPU(cudaMalloc(&empty, ptr.size() * 4)); GPU(cudaMemset(empty, 0, ptr.size() * 4));
            spmv_data_t zero = data; zero.row_entries = (CUdeviceptr)empty; zero.num_col_entries = 0;
            spmv_engine_run_bits(engine, &zero, cbits, SPMV_ROWS_U32);
            GPU(cudaDeviceSynchronize()); GPU(cudaFree(empty));
        }
        auto matches_oracle_bits = [&](int mode, int transpose) {
            spmv_engine_set_kernel(engine, mode);
            size_t n = transpose ? cols : rows;
            std::vector<v_t> expected(n), actual(n);
            for (v_t &v : expected) for (int w = 0; w < VWORDS; w++) v.w[w] = random_word();
            GPU(cudaMemcpy(dy, expected.data(), n * sizeof(v_t), cudaMemcpyHostToDevice));
            for (uint32_t r = 0; r < rows; r++) for (uint32_t j = ptr[r]; j < ptr[r + 1]; j++)
                for (int w = 0; w < VWORDS; w++)
                    expected[transpose ? idx[j] : r].w[w] ^= input[transpose ? r : idx[j]].w[w];
            if (transpose) spmv_engine_run_trans_bits(engine, &data, cbits, format);
            else spmv_engine_run_bits(engine, &data, cbits, format);
            GPU(cudaMemcpy(actual.data(), dy, n * sizeof(v_t), cudaMemcpyDeviceToHost));
            return memcmp(actual.data(), expected.data(), n * sizeof(v_t)) == 0;
        };
        for (int mode = 0; mode <= 2; mode++) for (int transpose = 0; transpose <= 1; transpose++)
            CHECK(matches_oracle_bits(mode, transpose));
        if (indexed && rf != SPMV_ROWS_BITS && !idx.empty()) {
            std::vector<uint32_t> wrong(tile_words, rows - 1);
            GPU(cudaMemcpy(dc + words, wrong.data(), tile_words * 4, cudaMemcpyHostToDevice));
            for (int mode = 0; mode <= 2; mode++) for (int transpose = 0; transpose <= 1; transpose++)
                CHECK(!matches_oracle_bits(mode, transpose));
        }
        spmv_engine_free(engine); GPU(cudaFree(dr)); GPU(cudaFree(dc));
    }
    state = saved_state;
    GPU(cudaFree(dx)); GPU(cudaFree(dy));
}

int main(int argc, char **argv) {
    bool host_only = false, run_host_4g = false, require_4g = false;
    for (int i = 1; i < argc; ++i) {
        if (strcmp(argv[i], "--host-only") == 0) host_only = true;
        else if (strcmp(argv[i], "--4g") == 0) run_host_4g = true;
        else if (strcmp(argv[i], "--require-4g") == 0) require_4g = true;
    }
    test_codecs();
    test_colbits_host();
    test_tile_rows();
    test_rowbits();
    if (host_only) {
        if (run_host_4g)
            test_colbits_4g(false);
        printf("PASS packed CSR host codecs\n"); return 0;
    }
    GPU(cudaSetDevice(0));
    test_colbits_gpu();
    for (bool indexed : {false, true}) {
        test_matrix(4097, 2053, 0, false, indexed);
        test_matrix(4097, 2053, 0, true, indexed);  // an empty first block must not fix the tuning
        test_matrix(257, 2053, 1, false, indexed);  // 1024-item tiles
        test_matrix(129, 2053, 2, false, indexed);  // 2048-item tiles
        test_matrix(137, 19, 3, false, indexed);   // no nonzeros
        test_matrix(301, 1u << 24, 4, false, indexed);  // full 24-bit range
    }
    // Narrow and non-byte-aligned column widths for colbits (appended after the
    // historical matrix sequence so earlier PRNG streams remain unchanged).
    for (bool indexed : {false, true}) {
        test_matrix(513, 1, 0, false, indexed);               // 1-bit (single column)
        test_matrix(513, 2, 0, false, indexed);               // 1-bit (two columns)
        test_matrix(513, 1024, 0, false, indexed);            // 10-bit (exact power of two)
        test_matrix(257, (1u << 19) + 5, 4, false, indexed);  // 20-bit word-straddling range
    }
    test_colbits_4g(true, require_4g);
    printf("PASS packed CSR: VBITS=%d, both directions, with and without tile index "
           "(a wrong index is detected)\n", VBITS);
}

/* One CUDA translation unit: lanczos_gpu_core.h contains device definitions
   that cannot be linked from two separately compiled CUDA sources. */
#include "../cub/spmv_engine.cu"
