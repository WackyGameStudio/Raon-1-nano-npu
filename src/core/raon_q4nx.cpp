#include "raon_q4nx.hpp"

#include <nlohmann/json.hpp>

#include <cstdint>
#include <cstring>
#include <filesystem>
#include <stdexcept>

#ifdef _WIN32
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#else
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#endif

namespace raon {

namespace {

TensorDType parse_dtype(const std::string& s) {
    if (s == "I8") return TensorDType::kInt8;
    if (s == "U8") return TensorDType::kUInt8;
    if (s == "BF16") return TensorDType::kBF16;
    if (s == "F32") return TensorDType::kFP32;
    throw std::runtime_error("Unsupported Q4NX tensor dtype: " + s);
}

size_t dtype_elem_size(TensorDType dt) {
    switch (dt) {
        case TensorDType::kInt8: return 1;
        case TensorDType::kUInt8: return 1;
        case TensorDType::kBF16: return 2;
        case TensorDType::kFP32: return 4;
    }
    return 1;
}

}  // namespace

Q4NXReader::~Q4NXReader() {
    close();
}

void Q4NXReader::close() {
#ifdef _WIN32
    if (mapped_base_) {
        UnmapViewOfFile(mapped_base_);
        mapped_base_ = nullptr;
    }
    if (win_mapping_) {
        CloseHandle(static_cast<HANDLE>(win_mapping_));
        win_mapping_ = nullptr;
    }
    if (win_file_) {
        CloseHandle(static_cast<HANDLE>(win_file_));
        win_file_ = nullptr;
    }
#else
    if (mapped_base_) {
        munmap(const_cast<uint8_t*>(mapped_base_), file_size_);
        mapped_base_ = nullptr;
    }
    if (posix_fd_ >= 0) {
        ::close(posix_fd_);
        posix_fd_ = -1;
    }
#endif
    file_size_ = 0;
    metadata_.clear();
    tensors_.clear();
}

void Q4NXReader::open(const std::string& file_path) {
    close();

#ifdef _WIN32
    const std::wstring wpath = std::filesystem::path(file_path).wstring();
    HANDLE fh = CreateFileW(
        wpath.c_str(),
        GENERIC_READ,
        FILE_SHARE_READ,
        nullptr,
        OPEN_EXISTING,
        FILE_ATTRIBUTE_NORMAL,
        nullptr);
    if (fh == INVALID_HANDLE_VALUE) {
        throw std::runtime_error("Failed to open Q4NX file: " + file_path);
    }
    LARGE_INTEGER li{};
    if (!GetFileSizeEx(fh, &li) || li.QuadPart < 8) {
        CloseHandle(fh);
        throw std::runtime_error("Invalid Q4NX file size: " + file_path);
    }
    file_size_ = static_cast<size_t>(li.QuadPart);
    HANDLE mh = CreateFileMappingW(fh, nullptr, PAGE_READONLY, 0, 0, nullptr);
    if (!mh) {
        CloseHandle(fh);
        throw std::runtime_error("CreateFileMappingW failed for: " + file_path);
    }
    const void* view = MapViewOfFile(mh, FILE_MAP_READ, 0, 0, 0);
    if (!view) {
        CloseHandle(mh);
        CloseHandle(fh);
        throw std::runtime_error("MapViewOfFile failed for: " + file_path);
    }
    win_file_ = fh;
    win_mapping_ = mh;
    mapped_base_ = static_cast<const uint8_t*>(view);
#else
    const int fd = ::open(file_path.c_str(), O_RDONLY);
    if (fd < 0) {
        throw std::runtime_error("Failed to open Q4NX file: " + file_path);
    }
    struct stat st{};
    if (::fstat(fd, &st) != 0 || st.st_size < 8) {
        ::close(fd);
        throw std::runtime_error("Invalid Q4NX file size: " + file_path);
    }
    file_size_ = static_cast<size_t>(st.st_size);
    void* view = ::mmap(nullptr, file_size_, PROT_READ, MAP_PRIVATE, fd, 0);
    if (view == MAP_FAILED) {
        ::close(fd);
        throw std::runtime_error("mmap failed for: " + file_path);
    }
    posix_fd_ = fd;
    mapped_base_ = static_cast<const uint8_t*>(view);
#endif

    uint64_t header_len = 0;
    std::memcpy(&header_len, mapped_base_, sizeof(header_len));
    if (header_len == 0 || 8 + header_len > file_size_) {
        close();
        throw std::runtime_error("Corrupt Q4NX header length");
    }

    const char* hdr_ptr = reinterpret_cast<const char*>(mapped_base_ + 8);
    const nlohmann::json header = nlohmann::json::parse(hdr_ptr, hdr_ptr + header_len);
    const size_t data_base = 8 + static_cast<size_t>(header_len);

    if (header.contains("__metadata__") && header["__metadata__"].is_object()) {
        for (auto it = header["__metadata__"].begin(); it != header["__metadata__"].end(); ++it) {
            if (it.value().is_string()) {
                metadata_[it.key()] = it.value().get<std::string>();
            }
        }
    }

    for (auto it = header.begin(); it != header.end(); ++it) {
        if (it.key() == "__metadata__") continue;
        const auto& info = it.value();
        TensorEntry entry;
        entry.name = it.key();
        entry.dtype = parse_dtype(info.at("dtype").get<std::string>());
        for (const auto& dim : info.at("shape")) {
            entry.shape.push_back(dim.get<size_t>());
        }
        const auto& offs = info.at("data_offsets");
        const size_t begin = offs.at(0).get<size_t>();
        const size_t end = offs.at(1).get<size_t>();
        if (end < begin || data_base + end > file_size_) {
            close();
            throw std::runtime_error("Out-of-bounds tensor offsets for " + entry.name);
        }
        size_t expected_elems = 1;
        for (size_t d : entry.shape) expected_elems *= d;
        const size_t expected_bytes = expected_elems * dtype_elem_size(entry.dtype);
        if (end - begin != expected_bytes) {
            close();
            throw std::runtime_error("Tensor byte size mismatch for " + entry.name);
        }
        entry.data = mapped_base_ + data_base + begin;
        entry.byte_size = end - begin;
        tensors_.emplace(entry.name, std::move(entry));
    }
}

const std::string& Q4NXReader::metadata(const std::string& key, const std::string& fallback) const {
    const auto it = metadata_.find(key);
    return it != metadata_.end() ? it->second : fallback;
}

bool Q4NXReader::has(const std::string& name) const {
    return tensors_.find(name) != tensors_.end();
}

const TensorEntry& Q4NXReader::get(const std::string& name) const {
    const auto it = tensors_.find(name);
    if (it == tensors_.end()) {
        throw std::runtime_error("Missing tensor in Q4NX: " + name);
    }
    return it->second;
}

Q4KView Q4NXReader::get_q4k(const std::string& name) const {
    const auto& e = get(name);
    if (e.dtype != TensorDType::kInt8 || e.shape.size() != 3 || e.shape[2] != kQ4kBlockBytes) {
        throw std::runtime_error("Tensor is not NPU Q4_K: " + name);
    }
    return {
        reinterpret_cast<const int8_t*>(e.data),
        e.shape[0] * kQ4nxRows,
        e.shape[1] * kQ4nxCols,
        e.shape[0],
        e.shape[1],
    };
}

Q8NpuView Q4NXReader::get_q8_npu(const std::string& name) const {
    const auto& e = get(name);
    if (e.dtype != TensorDType::kInt8 || e.shape.size() != 3 || e.shape[2] != kQ8NpuBlockBytes) {
        throw std::runtime_error("Tensor is not NPU Q8_0: " + name);
    }
    return {
        reinterpret_cast<const int8_t*>(e.data),
        e.shape[0] * kQ4nxRows,
        e.shape[1] * kQ4nxCols,
        e.shape[0],
        e.shape[1],
    };
}

Q8RowMajorView Q4NXReader::get_q8_rowmajor(const std::string& name) const {
    const auto& q_entry = get(name);
    const auto& s_entry = get(name + ".scale");
    if (q_entry.dtype != TensorDType::kInt8 || s_entry.dtype != TensorDType::kFP32) {
        throw std::runtime_error("Invalid row-major Q8_0 pair: " + name);
    }
    if (q_entry.shape.empty() || q_entry.shape.back() % kQ4nxGroup != 0) {
        throw std::runtime_error("Invalid row-major Q8_0 shape: " + name);
    }
    const size_t cols = q_entry.shape.back();
    size_t rows = 1;
    for (size_t i = 0; i + 1 < q_entry.shape.size(); ++i) {
        rows *= q_entry.shape[i];
    }
    return {
        reinterpret_cast<const int8_t*>(q_entry.data),
        reinterpret_cast<const float*>(s_entry.data),
        rows,
        cols,
    };
}

Q4RowMajorView Q4NXReader::get_q4_rowmajor(const std::string& name) const {
    const auto& q_entry = get(name);
    const auto& s_entry = get(name + ".scale");
    if (q_entry.dtype != TensorDType::kUInt8 || s_entry.dtype != TensorDType::kBF16) {
        throw std::runtime_error("Invalid row-major Q4_0 pair: " + name);
    }
    if (q_entry.shape.empty() || s_entry.shape.size() != q_entry.shape.size()) {
        throw std::runtime_error("Invalid row-major Q4_0 shape: " + name);
    }
    const size_t q_cols = q_entry.shape.back();
    const size_t cols = q_cols * 2;
    if (cols == 0 || (cols % kQ4nxGroup) != 0 || s_entry.shape.back() != (cols / kQ4nxGroup)) {
        throw std::runtime_error("Invalid row-major Q4_0 group alignment: " + name);
    }
    size_t rows = 1;
    for (size_t i = 0; i + 1 < q_entry.shape.size(); ++i) {
        if (q_entry.shape[i] != s_entry.shape[i]) {
            throw std::runtime_error("Mismatched row-major Q4_0 row count: " + name);
        }
        rows *= q_entry.shape[i];
    }
    return {
        q_entry.data,
        reinterpret_cast<const bf16_t*>(s_entry.data),
        rows,
        cols,
    };
}

BF16View Q4NXReader::get_bf16(const std::string& name) const {
    const auto& e = get(name);
    if (e.dtype != TensorDType::kBF16) {
        throw std::runtime_error("Tensor is not BF16: " + name);
    }
    size_t numel = 1;
    for (size_t d : e.shape) numel *= d;
    size_t rows = 1;
    size_t cols = numel;
    if (e.shape.size() >= 2) {
        cols = e.shape.back();
        rows = numel / cols;
    }
    return {reinterpret_cast<const bf16_t*>(e.data), numel, rows, cols};
}

FP32View Q4NXReader::get_fp32(const std::string& name) const {
    const auto& e = get(name);
    if (e.dtype != TensorDType::kFP32) {
        throw std::runtime_error("Tensor is not FP32: " + name);
    }
    size_t numel = 1;
    for (size_t d : e.shape) numel *= d;
    return {reinterpret_cast<const float*>(e.data), numel};
}

}  // namespace raon
