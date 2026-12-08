// Offline control-packet switch builder for Raon-1-nano (aie2p-launchlib).
// Usage:
//   make_raon_switches --package DIR --out FILE --mode prefill|decode
// Output format (RNSW1):
//   "RNSW1\n"
//   per kernel: "<name> <packet_arg> <txn_bytes> <pkt_bytes>\n"
//   "END\n"
//   followed by <txn_bytes> + <pkt_bytes> raw blobs for each kernel in order.

#include "launch/launch.hpp"

#include <cstdio>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

int main(int argc, char** argv) {
    std::string package_dir;
    std::string out_file;
    std::string mode;
    for (int i = 1; i + 1 < argc; i += 2) {
        const std::string opt = argv[i];
        if (opt == "--package") {
            package_dir = argv[i + 1];
        } else if (opt == "--out") {
            out_file = argv[i + 1];
        } else if (opt == "--mode") {
            mode = argv[i + 1];
        }
    }
    if (package_dir.empty() || out_file.empty() || (mode != "prefill" && mode != "decode")) {
        std::cerr << "Usage: make_raon_switches --package DIR --out FILE --mode prefill|decode\n";
        return 2;
    }

    try {
        launch::ConfigList list{package_dir, launch::Transport::ctrlpkt, {}, {}};
        launch::SequenceMap seqs;
        const auto none = [](launch::Rt&) {};

        if (mode == "prefill") {
            list.configs = {
                launch::cold("mm", "cold_mm"),
                launch::cold("mla", "cold_mla"),
                launch::warm("mm", "mla", {}, "mm_then_mla"),
                launch::warm("mla", "mm", {}, "mla_then_mm"),
            };
            seqs["mm"] = none;
            seqs["mla"] = none;
        } else {
            list.configs = {
                launch::cold("dec_q4k", "cold_dec_q4k"),
                launch::cold("dec_mla", "cold_dec_mla"),
                launch::warm("dec_q4k", "dec_mla", {}, "dec_q4k_then_dec_mla"),
                launch::warm("dec_mla", "dec_q4k", {}, "dec_mla_then_dec_q4k"),
                launch::warm("dec_q4k", "dec_mla", {.program_only = true}, "dec_q4k_then_dec_mla_pm"),
                launch::warm("dec_mla", "dec_q4k", {.program_only = true}, "dec_mla_then_dec_q4k_pm"),
            };
            seqs["dec_q4k"] = none;
            seqs["dec_mla"] = none;
        }

        // launch::build() with Transport::ctrlpkt defaults to CtrlPktOptions::check = true,
        // replaying every kernel against the switch model and its TXN twin before returning.
        const launch::Result r = launch::build(list, seqs);

        std::string header = "RNSW1\n";
        for (const launch::Kernel& k : r.kernels) {
            const size_t txn_bytes = k.words.size() * sizeof(uint32_t);
            const size_t pkt_bytes = k.packets.size() * sizeof(uint32_t);
            header += k.name + " " + std::to_string(k.packet_arg) + " " +
                      std::to_string(txn_bytes) + " " + std::to_string(pkt_bytes) + "\n";
            std::printf(
                "  %-28s ops=%4zu txn=%6zu B pkt=%6zu B packet_arg=%d est=%.1f us\n",
                k.name.c_str(),
                k.stats.ops,
                txn_bytes,
                pkt_bytes,
                k.packet_arg,
                launch::estimate_us(k));
        }
        header += "END\n";

        std::ofstream out(out_file, std::ios::binary);
        if (!out) {
            throw std::runtime_error("cannot open output file: " + out_file);
        }
        out.write(header.data(), static_cast<std::streamsize>(header.size()));
        for (const launch::Kernel& k : r.kernels) {
            out.write(reinterpret_cast<const char*>(k.words.data()),
                      static_cast<std::streamsize>(k.words.size() * sizeof(uint32_t)));
            out.write(reinterpret_cast<const char*>(k.packets.data()),
                      static_cast<std::streamsize>(k.packets.size() * sizeof(uint32_t)));
        }
        out.close();
        if (!out) {
            throw std::runtime_error("failed while writing output file: " + out_file);
        }
        std::printf("[PASS] Wrote %s (%s mode, %zu kernels)\n", out_file.c_str(), mode.c_str(), r.kernels.size());
        return 0;
    } catch (const std::exception& e) {
        std::cerr << "error: " << e.what() << "\n";
        return 1;
    }
}
