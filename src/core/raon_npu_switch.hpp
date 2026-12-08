#pragma once

#ifdef RAON_HAS_XRT

#include "npu_utils/npu_utils.hpp"

#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iterator>
#include <map>
#include <memory>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

#if defined(_WIN32)
#include <windows.h>
#else
#include <fcntl.h>
#include <sys/file.h>
#include <sys/stat.h>
#include <unistd.h>
#endif

namespace raon {

/// Cross-process mutex guarding NPU array state across control-packet switch windows.
class RaonArrayLock {
#if defined(_WIN32)
    HANDLE handle_ = nullptr;
#else
    int fd_ = -1;
#endif
public:
    explicit RaonArrayLock(bool enabled = true) {
        if (!enabled) {
            return;
        }
#if defined(_WIN32)
        handle_ = CreateMutexA(nullptr, FALSE, "Global\\flm_d3_array");
        if (handle_) {
            const DWORD rc = WaitForSingleObject(handle_, INFINITE);
            if (rc != WAIT_OBJECT_0 && rc != WAIT_ABANDONED) {
                CloseHandle(handle_);
                handle_ = nullptr;
            }
        }
#else
        const char* tmp = std::getenv("TMPDIR");
        const std::string path =
            std::string(tmp && tmp[0] ? tmp : "/tmp") + "/flm_d3_array.lock";
        const mode_t old = umask(0);
        fd_ = open(path.c_str(), O_CREAT | O_RDWR | O_CLOEXEC, 0666);
        umask(old);
        if (fd_ >= 0 && flock(fd_, LOCK_EX) != 0) {
            close(fd_);
            fd_ = -1;
        }
#endif
    }

    ~RaonArrayLock() {
#if defined(_WIN32)
        if (handle_) {
            ReleaseMutex(handle_);
            CloseHandle(handle_);
        }
#else
        if (fd_ >= 0) {
            close(fd_);
        }
#endif
    }

    RaonArrayLock(const RaonArrayLock&) = delete;
    RaonArrayLock& operator=(const RaonArrayLock&) = delete;
};

/// Owns one registered xclbin's XRT hw_context and exposes device/context/kernel_name
/// for control-packet guest launches inside the same hw_context.
#if !defined(FLM_USE_HRX)
class RaonXclbinContext {
public:
    RaonXclbinContext(
        npu_device device_gen,
        xrt::device* device,
        const std::string& xclbin_path,
        bool enable_preemption = false)
        : device_gen_(device_gen),
          device_(device),
          xclbin_path_(xclbin_path),
          enable_preemption_(enable_preemption) {
        if (!device_) {
            throw std::invalid_argument("RaonXclbinContext: device must not be null");
        }
        if (xclbin_path_.empty()) {
            throw std::invalid_argument("RaonXclbinContext: xclbin_path must not be empty");
        }
#ifndef __WINDOWS__
        enable_preemption_ = false;
#endif
        xrt::xclbin xclbin(xclbin_path_);
        const std::string prefix = "MLIR_AIE";
        auto xkernels = xclbin.get_kernels();
        auto it = std::find_if(xkernels.begin(), xkernels.end(), [&](xrt::xclbin::kernel& k) {
            return k.get_name().rfind(prefix, 0) == 0;
        });
        if (it == xkernels.end()) {
            throw std::runtime_error("RaonXclbinContext: MLIR_AIE kernel not found in " + xclbin_path_);
        }
        kernel_name_ = it->get_name();
        device_->register_xclbin(xclbin);
        context_ = std::make_unique<xrt::hw_context>(*device_, xclbin.get_uuid());
    }

    npu_app create_app() const {
        return npu_app(device_gen_, device_, context_.get(), kernel_name_, enable_preemption_);
    }

    template <typename T>
    buffer<T> create_bo_buffer(size_t size) const {
        return buffer<T>(*device_, size);
    }

    xrt::runlist create_runlist() const {
        if (enable_preemption_) {
            throw std::runtime_error("RaonXclbinContext: xrt::runlist is unsupported with preemption");
        }
        return xrt::runlist(*context_);
    }

    xrt::device* device() const noexcept { return device_; }
    xrt::hw_context* context() const noexcept { return context_.get(); }
    const std::string& kernel_name() const noexcept { return kernel_name_; }
    const std::string& xclbin_path() const noexcept { return xclbin_path_; }

private:
    npu_device device_gen_ = device_npu2;
    xrt::device* device_ = nullptr;
    std::string xclbin_path_;
    bool enable_preemption_ = false;
    std::string kernel_name_;
    std::unique_ptr<xrt::hw_context> context_;
};

/// Loads packed `RNSW1` offline control-packet switch blobs into an existing XRT hw_context.
class RaonSwitchSet {
public:
    struct SwitchKernel {
        std::unique_ptr<xrt::elf> elf;
        std::unique_ptr<xrt::module> mod;
        std::unique_ptr<xrt::ext::kernel> kernel;
        xrt::bo pkt_bo;
        int pkt_arg = -1;
        size_t txn_bytes = 0;
        size_t pkt_bytes = 0;
    };

    void load_file(const std::string& path, const RaonXclbinContext& ctx) {
        std::ifstream f(path, std::ios::binary);
        if (!f) {
            throw std::runtime_error("RaonSwitchSet: cannot read " + path);
        }
        const std::vector<char> buf(
            (std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
        size_t pos = 0;
        auto next_line = [&]() -> std::string {
            const void* nl = std::memchr(buf.data() + pos, '\n', buf.size() - pos);
            if (!nl) {
                throw std::runtime_error("RaonSwitchSet: truncated header in " + path);
            }
            const size_t len = static_cast<const char*>(nl) - (buf.data() + pos);
            std::string line(buf.data() + pos, len);
            if (!line.empty() && line.back() == '\r') {
                line.pop_back();
            }
            pos += len + 1;
            return line;
        };

        if (next_line() != "RNSW1") {
            throw std::runtime_error("RaonSwitchSet: invalid magic in " + path);
        }

        struct Entry {
            std::string name;
            int packet_arg = -1;
            size_t txn_bytes = 0;
            size_t pkt_bytes = 0;
        };
        std::vector<Entry> entries;
        for (std::string line = next_line(); line != "END"; line = next_line()) {
            std::istringstream is(line);
            Entry e{};
            if (!(is >> e.name >> e.packet_arg >> e.txn_bytes >> e.pkt_bytes)) {
                throw std::runtime_error("RaonSwitchSet: malformed entry '" + line + "' in " + path);
            }
            entries.push_back(std::move(e));
        }

        kernels_.clear();
        for (const Entry& e : entries) {
            if (e.txn_bytes > buf.size() - pos ||
                e.pkt_bytes > buf.size() - pos - e.txn_bytes) {
                throw std::runtime_error("RaonSwitchSet: truncated blob for '" + e.name + "' in " + path);
            }
            add_kernel(
                e.name,
                e.packet_arg,
                buf.data() + pos,
                e.txn_bytes,
                buf.data() + pos + e.txn_bytes,
                e.pkt_bytes,
                ctx);
            pos += e.txn_bytes + e.pkt_bytes;
        }
        ready_ = true;
    }

    bool ready() const noexcept { return ready_; }

    bool has(const std::string& name) const noexcept {
        return kernels_.find(name) != kernels_.end();
    }

    const SwitchKernel& get(const std::string& name) const {
        return kernels_.at(name);
    }

    xrt::run make_run(const std::string& name) const {
        const SwitchKernel& sk = kernels_.at(name);
        xrt::run r(*sk.kernel);
        r.set_arg(0, 3);
        r.set_arg(1, 0);
        r.set_arg(2, 0);
        if (sk.pkt_arg >= 3) {
            r.set_arg(sk.pkt_arg, sk.pkt_bo);
        }
        return r;
    }

    void reset() {
        ready_ = false;
        kernels_.clear();
    }

private:
    void add_kernel(
        const std::string& name,
        int packet_arg,
        const char* txn_data,
        size_t txn_bytes,
        const char* pkt_data,
        size_t pkt_bytes,
        const RaonXclbinContext& ctx) {
        void* elf_buf = nullptr;
        const int elf_size = aiebu_assembler_get_elf(
            aiebu_assembler_buffer_type_blob_instr_transaction,
            txn_data,
            txn_bytes,
            nullptr,
            0,
            &elf_buf,
            nullptr,
            0,
            "",
            "",
            nullptr,
            0);
        if (elf_size <= 0 || !elf_buf) {
            throw std::runtime_error("RaonSwitchSet: aiebu_assembler_get_elf failed for " + name);
        }

        SwitchKernel sk;
        sk.elf = std::make_unique<xrt::elf>(static_cast<char*>(elf_buf), static_cast<size_t>(elf_size));
        std::free(elf_buf);
        sk.mod = std::make_unique<xrt::module>(*sk.elf);
        sk.kernel = std::make_unique<xrt::ext::kernel>(*ctx.context(), *sk.mod, ctx.kernel_name());
        sk.txn_bytes = txn_bytes;
        sk.pkt_bytes = pkt_bytes;
        if (packet_arg >= 0) {
            sk.pkt_arg = 3 + packet_arg;
            const size_t bo_bytes = std::max<size_t>(pkt_bytes, 4);
            sk.pkt_bo = xrt::bo(
                *ctx.device(),
                bo_bytes,
                XRT_BO_FLAGS_HOST_ONLY,
                sk.kernel->group_id(sk.pkt_arg));
            if (pkt_bytes > 0) {
                std::memcpy(sk.pkt_bo.map<void*>(), pkt_data, pkt_bytes);
            } else {
                std::memset(sk.pkt_bo.map<void*>(), 0, bo_bytes);
            }
            sk.pkt_bo.sync(XCL_BO_SYNC_BO_TO_DEVICE);
        }
        kernels_.emplace(name, std::move(sk));
    }

    bool ready_ = false;
    std::map<std::string, SwitchKernel> kernels_;
};
#endif  // !FLM_USE_HRX

}  // namespace raon

#endif  // RAON_HAS_XRT
