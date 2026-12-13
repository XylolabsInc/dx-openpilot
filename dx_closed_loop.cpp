// Closed-loop 20 Hz autoregressive openpilot driving_supercombo runner on DEEPX DX-M1.
// Feeds DX-M1's own hidden_state [2066:2578] and action [2062:2064] back into state_feat_q and action_t.
// Build: g++ -O2 -std=c++17 dx_closed_loop.cpp -I$DXROOT/include -L$DXROOT/lib -Wl,-rpath,$DXROOT/lib -ldxrt -o dx_closed_loop
#include <algorithm>
#include <chrono>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iostream>
#include <map>
#include <string>
#include <vector>
#include "dxrt/dxrt_cxx_api.h"

int main(int argc, char** argv) {
    if (argc < 5) {
        std::cerr << "Usage: " << argv[0] << " <model.dxnn> <frames_norm_f32.bin> <n_frames> <out_f32.bin>\n";
        return 1;
    }
    std::string model_path = argv[1], frames_path = argv[2], out_path = argv[4];
    int n_frames = std::atoi(argv[3]);
    const size_t img_elems = 24ULL * 128ULL * 256ULL;

    std::ifstream ifs(frames_path, std::ios::binary);
    if (!ifs) {
        std::cerr << "ERROR: cannot open " << frames_path << "\n";
        return 2;
    }

    dxrt::InferenceOption opt;
    opt.useORT = false;
    dxrt::InferenceEngine ie(model_path, opt);

    const auto outputs = ie.GetOutputs();
    if (outputs.size() != 1 || outputs[0].size_in_bytes() != 2580 * sizeof(float)) {
        std::cerr << "This runner requires the 2580-value driving output with an action head.\n";
        return 2;
    }
    std::vector<float> imgs(img_elems, 0.0f);
    std::vector<float> desire_hist(33 * 8, 0.0f);
    std::vector<float> state_feat_q(128 * 512, 0.0f);
    std::vector<float> feat_hist(32 * 512, 0.0f);
    std::vector<float> traffic_conv = {1.0f, 0.0f};
    std::vector<float> action_t = {0.0f, 0.0f};
    std::map<std::string, void*> feed = {
        {"imgs", imgs.data()},
        {"desire_hist", desire_hist.data()},
        {"feat_hist", feat_hist.data()},
        {"traffic_convention", traffic_conv.data()},
        {"action_t", action_t.data()},
    };
    ie.RunMultiInput(feed);
    ie.RunMultiInput(feed);

    std::ofstream ofs(out_path, std::ios::binary);
    std::vector<double> times_ms;
    for (int step = 0; step < n_frames; ++step) {
        ifs.read(reinterpret_cast<char*>(imgs.data()), img_elems * sizeof(float));
        if (!ifs) {
            std::cerr << "ERROR: short read at step " << step << "\n";
            return 2;
        }
        for (int k = 0; k < 32; ++k) {
            std::memcpy(&feat_hist[k * 512], &state_feat_q[(k * 4) * 512], 512 * sizeof(float));
        }
        auto t0 = std::chrono::steady_clock::now();
        auto outs = ie.RunMultiInput(feed);
        auto t1 = std::chrono::steady_clock::now();
        times_ms.push_back(std::chrono::duration<double, std::milli>(t1 - t0).count());

        const float* out_f = reinterpret_cast<const float*>(outs[0]->data());
        ofs.write(reinterpret_cast<const char*>(out_f), 2580 * sizeof(float));

        std::memmove(state_feat_q.data(), state_feat_q.data() + 512, 127 * 512 * sizeof(float));
        std::memcpy(state_feat_q.data() + 127 * 512, out_f + 2066, 512 * sizeof(float));
        action_t[0] = out_f[2062];
        action_t[1] = out_f[2063];
    }
    std::sort(times_ms.begin(), times_ms.end());
    double sum = 0;
    for (double x : times_ms) sum += x;
    std::cout << "CLOSED-LOOP " << n_frames << " frames: min=" << times_ms.front()
              << " ms, median=" << times_ms[times_ms.size() / 2]
              << " ms, mean=" << (sum / times_ms.size())
              << " ms, p95=" << times_ms[(times_ms.size() * 95) / 100]
              << " ms (" << (1000.0 / (sum / times_ms.size())) << " Hz)\n";
    return 0;
}
