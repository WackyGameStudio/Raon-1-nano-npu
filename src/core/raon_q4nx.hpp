#pragma once

#include "bf16_math.hpp"

#include <cstddef>
#include <cstdint>
#include <string>
#include <unordered_map>
#include <vector>

namespace raon {

constexpr size_t kQ4nxRows = 32;
constexpr size_t kQ4nxCols = 256;
constexpr size_t kQ4nxGroup = 32;
constexpr size_t kQ4nxGroupsPerBlock = kQ4nxCols / kQ4nxGroup;  // 8
constexpr size_t kQ4kBlockBytes = 4736;
constexpr size_t kQ8NpuBlockBytes = 8704;

enum class TensorDType {
    kInt8,
    kUInt8,
    kBF16,
    kFP32,
};

struct TensorEntry {
    std::string name;
    TensorDType dtype = TensorDType::kBF16;
    std::vector<size_t> shape;
    const uint8_t* data = nullptr;
    size_t byte_size = 0;
};

struct Q4KView {
    const int8_t* data = nullptr;
    size_t rows = 0;
    size_t cols = 0;
    size_t p_blocks = 0;
    size_t q_blocks = 0;
};

struct Q8NpuView {
    const int8_t* data = nullptr;
    size_t rows = 0;
    size_t cols = 0;
    size_t p_blocks = 0;
    size_t q_blocks = 0;
};

struct Q8RowMajorView {
    const int8_t* q = nullptr;
    const float* scale = nullptr;
    size_t rows = 0;
    size_t cols = 0;
};

struct Q4RowMajorView {
    const uint8_t* q = nullptr;
    const bf16_t* scale = nullptr;
    size_t rows = 0;
    size_t cols = 0;
};

struct BF16View {
    const bf16_t* data = nullptr;
    size_t numel = 0;
    size_t rows = 0;
    size_t cols = 0;
};

struct FP32View {
    const float* data = nullptr;
    size_t numel = 0;
};

/// Read-only memory-mapped Q4NX (safetensors) container reader.
class Q4NXReader {
public:
    Q4NXReader() = default;
    ~Q4NXReader();

    Q4NXReader(const Q4NXReader&) = delete;
    Q4NXReader& operator=(const Q4NXReader&) = delete;

    void open(const std::string& file_path);
    void close();

    const std::string& metadata(const std::string& key, const std::string& fallback = "") const;
    bool has(const std::string& name) const;
    const TensorEntry& get(const std::string& name) const;

    Q4KView get_q4k(const std::string& name) const;
    Q8NpuView get_q8_npu(const std::string& name) const;
    Q8RowMajorView get_q8_rowmajor(const std::string& name) const;
    Q4RowMajorView get_q4_rowmajor(const std::string& name) const;
    BF16View get_bf16(const std::string& name) const;
    FP32View get_fp32(const std::string& name) const;

private:
    const uint8_t* mapped_base_ = nullptr;
    size_t file_size_ = 0;
    void* win_file_ = nullptr;
    void* win_mapping_ = nullptr;
    int posix_fd_ = -1;

    std::unordered_map<std::string, std::string> metadata_;
    std::unordered_map<std::string, TensorEntry> tensors_;
};

}  // namespace raon
