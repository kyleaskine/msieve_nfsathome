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
extern "C" void spmv_engine_run_packed(void *, spmv_data_t *, uint32_t, uint32_t);
extern "C" void spmv_engine_run_trans_packed(void *, spmv_data_t *, uint32_t, uint32_t);

#define CHECK(x) do { if (!(x)) { fprintf(stderr, "FAIL line %d: %s\n", __LINE__, #x); exit(1); } } while (0)
#define GPU(x) do { cudaError_t e = (x); if (e != cudaSuccess) { fprintf(stderr, "%s: %s\n", #x, cudaGetErrorString(e)); exit(1); } } while (0)

static uint64_t state = 0x8b713ccaaa234defULL;
static uint64_t random_word() {
    state ^= state << 13; state ^= state >> 7; state ^= state << 17;
    return state;
}

static void test_codecs() {
    for (uint32_t rows : {0u, 1u, 126u, 127u, 128u, 129u, 255u, 256u, 513u}) {
        std::vector<uint32_t> ptr((size_t)rows + 1);
        CHECK(spmv_row16_bytes(ptr.data(), rows) == spmv_row16_min_bytes(rows));
        ptr[0] = 0xf0000000u;
        for (uint32_t r = 0; r < rows; r++)
            ptr[r + 1] = ptr[r] + ((r % 129 == 64) ? 70000 : (random_word() % 5));
        size_t bytes = spmv_row16_bytes(ptr.data(), rows);
        CHECK(bytes >= spmv_row16_min_bytes(rows));
        std::vector<uint32_t> packed((bytes + 3) / 4 + 1, 0xdeadbeef);
        spmv_pack_rows(packed.data(), ptr.data(), rows);
        CHECK(packed.back() == 0xdeadbeef);
        // the autotuner sizes its copy from the last header word alone
        CHECK(spmv_row16_bytes_from_last(rows,
                packed[2 * spmv_row_groups(rows) - 1]) == bytes);
        spmv_row_cursor<SPMV_ROWS_BASE16> cursor(packed.data());
        spmv_row_cursor<SPMV_ROWS_U32> raw(ptr.data());
        for (uint32_t r = 0; r <= rows; r++) {
            CHECK(spmv_row16_at(packed.data(), r) == ptr[r]);
            CHECK(cursor.at(r) == ptr[r]);
            CHECK(raw.at(r) == ptr[r]);
        }
        // Nonmonotone accesses also reload metadata at a group boundary.
        for (uint32_t j = 0; j < 1024; j++) {
            uint32_t r = random_word() % (rows + 1);
            CHECK(cursor.at(r) == ptr[r]);
        }
    }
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
    for (uint32_t cb : {4u, 3u}) for (uint32_t rf : {SPMV_ROWS_U32, SPMV_ROWS_BASE16, SPMV_ROWS_BITS}) {
        if (rf == SPMV_ROWS_BITS && !indexed) continue;
        size_t rb = rf == SPMV_ROWS_BASE16 ? spmv_row16_bytes(ptr.data(), rows) :
                    rf == SPMV_ROWS_BITS ? spmv_rowbits_bytes(ptr.back(), rows) :
                    ptr.size() * 4;
        std::vector<uint32_t> row((rb + 3) / 4, 0);
        if (rf == SPMV_ROWS_BASE16) spmv_pack_rows(row.data(), ptr.data(), rows);
        else if (rf == SPMV_ROWS_BITS) spmv_pack_rowbits(row.data(), ptr.data(), rows);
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
            spmv_engine_run_packed(engine, &zero, 4, SPMV_ROWS_U32);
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
            if (transpose) spmv_engine_run_trans_packed(engine, &data, cb, format);
            else spmv_engine_run_packed(engine, &data, cb, format);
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
    GPU(cudaFree(dx)); GPU(cudaFree(dy));
}

int main(int argc, char **argv) {
    test_codecs();
    test_tile_rows();
    test_rowbits();
    if (argc > 1 && strcmp(argv[1], "--host-only") == 0) {
        printf("PASS packed CSR host codecs\n"); return 0;
    }
    GPU(cudaSetDevice(0));
    for (bool indexed : {false, true}) {
        test_matrix(4097, 2053, 0, false, indexed);
        test_matrix(4097, 2053, 0, true, indexed);  // an empty first block must not fix the tuning
        test_matrix(257, 2053, 1, false, indexed);  // 1024-item tiles
        test_matrix(129, 2053, 2, false, indexed);  // 2048-item tiles
        test_matrix(137, 19, 3, false, indexed);   // no nonzeros
        test_matrix(301, 1u << 24, 4, false, indexed);  // full 24-bit range
    }
    printf("PASS packed CSR: VBITS=%d, both directions, with and without tile index "
           "(a wrong index is detected)\n", VBITS);
}

/* One CUDA translation unit: lanczos_gpu_core.h contains device definitions
   that cannot be linked from two separately compiled CUDA sources. */
#include "../cub/spmv_engine.cu"
