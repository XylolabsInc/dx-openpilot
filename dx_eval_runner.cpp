// Multi-input DX-RT v3.5.0 accuracy and latency verifier for openpilot .dxnn models.
// Build: g++ -O2 -std=c++17 dx_eval_runner.cpp -I$DXROOT/include -L$DXROOT/lib -Wl,-rpath,$DXROOT/lib -ldxrt -o dx_eval_runner
#include <algorithm>
#include <chrono>
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <map>
#include <string>
#include <vector>
#include "dxrt/dxrt_cxx_api.h"

static std::vector<uint8_t> read_file(const std::string& path) {
    std::ifstream ifs(path, std::ios::binary | std::ios::ate);
    if (!ifs) {
        std::cerr << "ERROR: cannot open " << path << "\n";
        std::exit(2);
    }
    size_t sz = static_cast<size_t>(ifs.tellg());
    ifs.seekg(0, std::ios::beg);
    std::vector<uint8_t> buf(sz);
    if (sz > 0 && !ifs.read(reinterpret_cast<char*>(buf.data()), sz)) std::exit(2);
    return buf;
}

int main(int argc, char** argv) {
    if (argc < 5) {
        std::cerr << "Usage: " << argv[0] << " <model.dxnn> <in_dir> <num_samples> <out_dir>\n";
        return 1;
    }
    std::string model_path = argv[1], in_dir = argv[2], out_dir = argv[4];
    int num_samples = std::atoi(argv[3]);

    dxrt::InferenceOption opt;
    opt.useORT = false;
    dxrt::InferenceEngine ie(model_path, opt);

    auto in_tensors = ie.GetInputs();
    for (const auto& t : in_tensors) {
        std::cout << "  in: " << t.name() << " " << dxrt::DataTypeToString(t.type())
                  << " bytes=" << t.size_in_bytes() << "\n";
    }

    std::vector<double> times_ms;
    for (int i = 0; i < num_samples; ++i) {
        std::vector<std::vector<uint8_t>> storage(in_tensors.size());
        std::map<std::string, void*> feed_map;
        for (size_t k = 0; k < in_tensors.size(); ++k) {
            storage[k] = read_file(in_dir + "/" + in_tensors[k].name() + "_" + std::to_string(i) + ".bin");
            if (storage[k].size() != in_tensors[k].size_in_bytes()) {
                std::cerr << "Wrong input size for " << in_tensors[k].name() << "\n";
                return 2;
            }
            feed_map[in_tensors[k].name()] = storage[k].data();
        }
        if (i == 0) {
            ie.RunMultiInput(feed_map);
            ie.RunMultiInput(feed_map);
        }
        auto t0 = std::chrono::steady_clock::now();
        auto outs = ie.RunMultiInput(feed_map);
        auto t1 = std::chrono::steady_clock::now();
        times_ms.push_back(std::chrono::duration<double, std::milli>(t1 - t0).count());

        for (size_t o = 0; o < outs.size(); ++o) {
            std::ofstream ofs(out_dir + "/" + outs[o]->name() + "_" + std::to_string(i) + ".bin", std::ios::binary);
            ofs.write(reinterpret_cast<const char*>(outs[o]->data()), outs[o]->size_in_bytes());
        }
    }
    std::sort(times_ms.begin(), times_ms.end());
    double sum = 0;
    for (double x : times_ms) sum += x;
    std::cout << "Timing (" << num_samples << " samples): min=" << times_ms.front()
              << " ms, median=" << times_ms[times_ms.size() / 2]
              << " ms, mean=" << (sum / times_ms.size()) << " ms, max=" << times_ms.back() << " ms\n";
    return 0;
}
