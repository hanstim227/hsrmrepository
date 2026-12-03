// ============================================================
// main.cpp —— 前哨站整体旋转状态估计与距离滤波（Visual Studio + OpenCV 5）
//
// 两种运行模式：
//   1) 视频运行（默认）：逐帧检测/PnP → 质量筛选 → 板号关联 → 状态估计
//      → 分板距离滤波，输出 observations.csv / states.csv / run_log.txt
//        OutpostStateCpp.exe --out output_normal
//        OutpostStateCpp.exe --out output_masked --mask 1200 1260
//   2) 滤波定量测试：生成题目给定的人工序列，输出 filter_test.csv 与指标
//        OutpostStateCpp.exe --filter-test --out output
//
// 程序只读视频文件，允许慢于视频帧率；第 k 帧只使用第 k 帧及之前的观测。
// ============================================================
#define WIN32_LEAN_AND_MEAN
#define NOMINMAX
#include <windows.h>

#include "config.h"
#include "detect.h"
#include "distfilter.h"
#include "state_est.h"

#include <opencv2/videoio.hpp>
#include <opencv2/imgproc.hpp>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <map>
#include <string>
#include <vector>

using namespace cfg;

// ---------------------------------------------------------------- CSV 工具

static std::string fmtNum(double x, int nd) {
    if (!std::isfinite(x)) return "";
    char buf[64];
    std::snprintf(buf, sizeof(buf), "%.*f", nd, x);
    return buf;
}

static std::string fmtNullable(bool has, double x, int nd) {
    return has ? fmtNum(x, nd) : "";
}

// ---------------------------------------------------------------- 单帧候选元信息

struct CandMeta {
    ArmorCandidate cand;
    int level = -1;
    std::string plateId = "unknown";
    bool pnpValid = false;
    std::string reason;
    int usedState = 0;
    int usedDist = 0;
    bool hasDist = false;
    double distRaw = 0, distFilt = 0;
};

// ---------------------------------------------------------------- 视频运行

static int runVideo(const std::string& videoPath, const std::string& outDir,
                    int maskLo, int maskHi, int maxFrames) {
    namespace fs = std::filesystem;
    std::error_code ec;
    fs::create_directories(outDir, ec);

    cv::VideoCapture cap(videoPath);
    if (!cap.isOpened()) {
        std::cout << "[错误] 视频打开失败: " << videoPath << std::endl;
        return 2;
    }

    std::vector<std::string> runLog;
    double fps = cap.get(cv::CAP_PROP_FPS);
    if (!(std::isfinite(fps) && fps > 1e-3)) {
        fps = REF_FPS;
        char buf[160];
        std::snprintf(buf, sizeof(buf),
                      "视频未读到有效帧率，使用参考帧率 %.6f", fps);
        runLog.push_back(buf);
    }
    const int framesMeta = int(cap.get(cv::CAP_PROP_FRAME_COUNT));

    if (maskLo >= 0 && maskHi > maskLo) {
        char buf[128];
        std::snprintf(buf, sizeof(buf), "屏蔽区间: frame_id in [%d, %d)", maskLo, maskHi);
        runLog.push_back(buf);
    }

    std::cout << "===== 前哨站旋转状态估计 =====" << std::endl;
    std::cout << "视频: " << videoPath << std::endl;
    std::cout << "帧率: " << fmtNum(fps, 6) << " FPS   元数据帧数: " << framesMeta
              << "   输出目录: " << outDir << std::endl;
    for (const auto& s : runLog) std::cout << "  [运行记录] " << s << std::endl;

    StateEstimator est;
    std::vector<DistanceFilter1D> filters;
    const int fitWin = int(std::lround(DFLT_FIT_WIN_S * fps));
    for (int k = 0; k < 3; ++k)
        filters.emplace_back(DFLT_MED_K, fitWin, DFLT_POLY_ORD, DFLT_GAP_REINIT_S);
    std::cout << "距离滤波: 中值" << DFLT_MED_K << " + " << fitWin
              << " 点滑动平均（" << fmtNum(DFLT_FIT_WIN_S, 2) << " s）" << std::endl;

    std::vector<std::string> obsRows;    // 已格式化的 CSV 行
    std::vector<std::string> stateRows;
    obsRows.reserve(20000);
    stateRows.reserve(4500);

    int decoded = 0;
    int nValid = 0;
    int nCand = 0;
    const auto t0 = std::chrono::steady_clock::now();

    cv::Mat frame;
    while (true) {
        if (!cap.read(frame) || frame.empty()) break;
        const int fid = decoded;
        const double tS = fid / fps;
        const bool masked = (maskLo >= 0 && fid >= maskLo && fid < maskHi);

        // ---------------- 屏蔽帧：只写一条 masked 状态，不产生候选 ----------------
        if (masked) {
            char row[256];
            std::snprintf(row, sizeof(row), "%d,%.6f,masked,,,,,,,,,,,", fid, tS);
            stateRows.emplace_back(row);
            ++decoded;
            continue;
        }

        // ---------------- 单帧检测 + PnP ----------------
        std::vector<ArmorCandidate> cands = detectFrame(frame);
        std::vector<CandMeta> metas;
        metas.reserve(cands.size());
        std::vector<ObsPoint> qualityPass;

        for (size_t k = 0; k < cands.size(); ++k) {
            CandMeta m;
            m.cand = cands[k];
            m.pnpValid = cands[k].pnp_valid;
            if (!m.pnpValid) {
                m.reason = cands[k].reason.empty() ? "pnp_failed" : cands[k].reason;
            } else {
                const cv::Vec3d& tv = cands[k].tvec;
                m.hasDist = true;
                m.distRaw = std::sqrt(tv[0] * tv[0] + tv[1] * tv[1] + tv[2] * tv[2]);
                std::string why;
                if (qualityCheck(cands[k], why)) {
                    m.reason = "ok";
                    ObsPoint o;
                    o.t = tS;
                    o.p = cands[k].tvec;
                    o.level = -1;
                    o.cid = int(k);
                    o.reproj = cands[k].reproj_px;
                    o.vPx = cands[k].center.y;
                    qualityPass.push_back(o);
                } else {
                    m.reason = why;
                }
            }
            metas.push_back(m);
        }

        // ---------------- 状态估计（只用本帧及历史） ----------------
        const FrameResult res = est.processFrame(tS, qualityPass);
        const bool valid = (res.status == "valid");

        if (valid) {
            ++nValid;
            for (const auto& a : res.accepted) {
                metas[a.cid].level = a.level;
                metas[a.cid].plateId = levelName(a.level);
            }
            // 距离滤波：每块板每帧只取重投影误差最小的已关联候选
            int bestCid[3] = {-1, -1, -1};
            double bestRp[3] = {1e30, 1e30, 1e30};
            for (const auto& a : res.accepted) {
                if (a.level < 0 || a.level > 2) continue;
                if (a.reproj < bestRp[a.level] ||
                    (a.reproj == bestRp[a.level] && a.cid < bestCid[a.level])) {
                    bestRp[a.level] = a.reproj;
                    bestCid[a.level] = a.cid;
                }
            }
            for (int lvl = 0; lvl < 3; ++lvl) {
                const int cid = bestCid[lvl];
                if (cid < 0) continue;
                CandMeta& m = metas[cid];
                m.usedDist = 1;
                m.distFilt = filters[lvl].step(tS, m.distRaw);
            }
            for (const auto& a : res.accepted) metas[a.cid].usedState = 1;
        }

        // 板号标注：valid 时对通过质量检查但未参与估计的候选做轴向投影判定
        std::map<int, std::string> rejReason;
        for (const auto& r : res.rejected) rejReason[r.first] = r.second;
        if (valid) {
            const FitModel& mdl = est.model();
            for (auto& m : metas) {
                if (m.usedState) continue;
                if (m.reason != "ok") continue;
                const double s = mdl.axialCoord(m.cand.tvec);
                int q = 0;
                double bd = std::fabs(s - H_BY_LEVEL[0]);
                for (int k = 1; k < 3; ++k) {
                    const double d = std::fabs(s - H_BY_LEVEL[k]);
                    if (d < bd) { bd = d; q = k; }
                }
                if (bd <= PLATE_AXIAL_TOL_M) m.plateId = levelName(q);
            }
        }
        if (valid || res.status == "association_uncertain") {
            for (int k = 0; k < int(metas.size()); ++k) {
                auto it = rejReason.find(k);
                if (it != rejReason.end()) metas[k].reason = it->second;
            }
        }

        // ---------------- observations.csv 行 ----------------
        for (int k = 0; k < int(metas.size()); ++k) {
            const CandMeta& m = metas[k];
            std::string row;
            char head[128];
            std::snprintf(head, sizeof(head), "%d,%.6f,%d,", fid, tS, k);
            row += head;
            for (int i = 0; i < 4; ++i)
                row += fmtNum(m.cand.corners[i].x, 3) + "," +
                       fmtNum(m.cand.corners[i].y, 3) + ",";
            row += fmtNum(m.cand.center.x, 3) + "," + fmtNum(m.cand.center.y, 3) + ",";
            row += m.plateId + ",";
            row += m.pnpValid ? "1," : "0,";
            if (m.pnpValid) {
                row += fmtNum(m.cand.tvec[0], 6) + "," +
                       fmtNum(m.cand.tvec[1], 6) + "," +
                       fmtNum(m.cand.tvec[2], 6) + "," +
                       fmtNum(m.cand.reproj_px, 4) + ",";
            } else {
                row += ",,,,";
            }
            row += (m.usedState ? "1," : "0,");
            row += (m.usedDist ? "1," : "0,");
            row += fmtNullable(m.hasDist, m.distRaw, 6) + ",";
            row += fmtNullable(m.usedDist != 0, m.distFilt, 6) + ",";
            row += m.reason;
            obsRows.push_back(row);
            ++nCand;
        }

        // ---------------- states.csv 行 ----------------
        {
            char row[512];
            if (valid) {
                const FitModel& mdl = est.model();
                std::string primary = "";
                if (res.primaryLevel >= 0 && res.primaryLevel <= 2)
                    primary = levelName(res.primaryLevel);
                std::snprintf(
                    row, sizeof(row), "%d,%.6f,valid,%d,%s,%s,%s,%s,%s,%s,%s,%s,%s",
                    fid, tS, est.segmentId(), primary.c_str(),
                    fmtNum(mdl.C[0], 6).c_str(), fmtNum(mdl.C[1], 6).c_str(),
                    fmtNum(mdl.C[2], 6).c_str(), fmtNum(mdl.a[0], 6).c_str(),
                    fmtNum(mdl.a[1], 6).c_str(), fmtNum(mdl.a[2], 6).c_str(),
                    fmtNum(mdl.thetaAt(tS), 6).c_str(),
                    fmtNum(mdl.omega, 6).c_str());
            } else {
                std::snprintf(row, sizeof(row), "%d,%.6f,%s,,,,,,,,,,,", fid, tS,
                              res.status.c_str());
            }
            stateRows.emplace_back(row);
        }

        ++decoded;
        if (decoded % 500 == 0) {
            const double el = std::chrono::duration<double>(
                std::chrono::steady_clock::now() - t0).count();
            std::cout << "  已处理 " << decoded << " 帧, 已用时 " << fmtNum(el, 1)
                      << " s" << std::endl;
        }
        if (maxFrames > 0 && decoded >= maxFrames) break;
    }
    cap.release();

    const double elapsed = std::chrono::duration<double>(
        std::chrono::steady_clock::now() - t0).count();

    // ---------------- 写文件 ----------------
    {
        std::ofstream f(outDir + "/observations.csv");
        f << "frame_id,time_s,candidate_id,"
             "corner0_u_px,corner0_v_px,corner1_u_px,corner1_v_px,"
             "corner2_u_px,corner2_v_px,corner3_u_px,corner3_v_px,"
             "center_u_px,center_v_px,plate_id,pnp_valid,"
             "tvec_x_m,tvec_y_m,tvec_z_m,reprojection_error_px,"
             "used_for_state,used_for_distance_filter,distance_raw_m,"
             "distance_filtered_m,reason\n";
        for (const auto& s : obsRows) f << s << "\n";
    }
    {
        std::ofstream f(outDir + "/states.csv");
        f << "frame_id,time_s,state_status,segment_id,primary_plate_id,"
             "rotation_center_x_m,rotation_center_y_m,rotation_center_z_m,"
             "axis_x,axis_y,axis_z,theta_rad,omega_rad_s\n";
        for (const auto& s : stateRows) f << s << "\n";
    }
    {
        std::ofstream f(outDir + "/run_log.txt");
        f << "video=" << videoPath << "\n";
        f << "fps_used=" << fmtNum(fps, 6) << "\n";
        f << "frames_meta=" << framesMeta << "\n";
        f << "frames_decoded=" << decoded << "\n";
        for (const auto& s : runLog) f << s << "\n";
        if (est.hasMappingRmses()) {
            f << "mapping_rmse_A=" << fmtNum(est.rmseA(), 6) << "\n";
            f << "mapping_rmse_B=" << fmtNum(est.rmseB(), 6) << "\n";
            f << "mapping_obs_A=" << est.obsCountA() << "\n";
            f << "mapping_obs_B=" << est.obsCountB() << "\n";
            const DeltaMap& dm = est.chosenDelta();
            f << "selected_delta_minus=" << fmtNum(dm.d[0], 6) << "\n";
            f << "selected_delta_plus=" << fmtNum(dm.d[2], 6) << "\n";
        }
        if (est.segmentId() >= 0) f << "final_segment_id=" << est.segmentId() << "\n";
        if (est.hasModel()) {
            const FitModel& m = est.model();
            f << "final_model_C=" << fmtNum(m.C[0], 6) << "," << fmtNum(m.C[1], 6)
              << "," << fmtNum(m.C[2], 6) << "\n";
            f << "final_model_a=" << fmtNum(m.a[0], 6) << "," << fmtNum(m.a[1], 6)
              << "," << fmtNum(m.a[2], 6) << "\n";
            f << "final_model_omega=" << fmtNum(m.omega, 6) << "\n";
        }
        f << "elapsed_s=" << fmtNum(elapsed, 1) << "\n";
    }

    // ---------------- 终端汇总 ----------------
    std::cout << "\n----- 运行汇总 -----" << std::endl;
    std::cout << "解码帧数: " << decoded << "（参考帧数 " << REF_FRAMES << "）"
              << std::endl;
    std::cout << "候选记录: " << nCand << " 行" << std::endl;
    std::cout << "状态有效帧: " << nValid << "  比例: "
              << fmtNum(nValid * 100.0 / std::max(decoded, 1), 1) << "%" << std::endl;
    if (est.hasMappingRmses()) {
        std::cout << "相位映射 RMSE: A=" << fmtNum(est.rmseA(), 4)
                  << " m, B=" << fmtNum(est.rmseB(), 4) << " m  (观测数 "
                  << est.obsCountA() << ")" << std::endl;
        const DeltaMap& dm = est.chosenDelta();
        std::cout << "选定映射: delta_minus=" << fmtNum(dm.d[0], 4)
                  << " rad, delta_plus=" << fmtNum(dm.d[2], 4) << " rad" << std::endl;
    }
    if (est.hasModel()) {
        const FitModel& m = est.model();
        std::cout << "旋转中心 C = (" << fmtNum(m.C[0], 3) << ", " << fmtNum(m.C[1], 3)
                  << ", " << fmtNum(m.C[2], 3) << ") m" << std::endl;
        std::cout << "旋转轴 a = (" << fmtNum(m.a[0], 4) << ", " << fmtNum(m.a[1], 4)
                  << ", " << fmtNum(m.a[2], 4) << ")" << std::endl;
        std::cout << "角速度 omega = " << fmtNum(m.omega, 4) << " rad/s   估计段 segment_id = "
                  << est.segmentId() << std::endl;
    }
    std::cout << "用时: " << fmtNum(elapsed, 1) << " s" << std::endl;
    std::cout << "输出: " << outDir << "/observations.csv, states.csv, run_log.txt"
              << std::endl;
    return 0;
}

// ---------------------------------------------------------------- 滤波定量测试

static int runFilterTest(const std::string& outDir) {
    namespace fs = std::filesystem;
    std::error_code ec;
    fs::create_directories(outDir, ec);

    const int N = 601;
    std::vector<int> n(N);
    std::vector<double> t(N), ref(N), obs(N), filt(N);

    for (int i = 0; i < N; ++i) {
        n[i] = i;
        t[i] = i / 100.0;
        ref[i] = (i < 200) ? 2.50 : 3.00;
        obs[i] = ref[i] + 0.02 * std::sin(6.0 * PI * t[i]) +
                 0.01 * std::sin(34.0 * PI * t[i]);
    }
    obs[150] += 0.40;

    DistanceFilter1D f(TEST_MED_K, int(std::lround(TEST_FIT_WIN_S * 100.0)),
                       DFLT_POLY_ORD, DFLT_GAP_REINIT_S);
    for (int i = 0; i < N; ++i) filt[i] = f.step(t[i], obs[i]);

    {
        std::ofstream o(outDir + "/filter_test.csv");
        o << "n,time_s,reference_m,observed_m,filtered_m\n";
        for (int i = 0; i < N; ++i)
            o << n[i] << "," << fmtNum(t[i], 2) << "," << fmtNum(ref[i], 3) << ","
              << fmtNum(obs[i], 6) << "," << fmtNum(filt[i], 6) << "\n";
    }

    auto mae = [&](int lo, int hi, const std::vector<double>& seq) {
        double s = 0;
        for (int i = lo; i < hi; ++i) s += std::fabs(seq[i] - ref[i]);
        return s / double(hi - lo);
    };
    const double rawMae1 = mae(0, 100, obs), fltMae1 = mae(0, 100, filt);
    const double rawMae2 = mae(300, 400, obs), fltMae2 = mae(300, 400, filt);
    const double rawOut = std::fabs(obs[150] - ref[150]);
    const double fltOut = std::fabs(filt[150] - ref[150]);

    std::string delay = "未达到";
    double delaySec = -1;
    for (int i = 200; i + 2 < N; ++i) {
        if (std::fabs(filt[i] - 3.00) <= 0.05 &&
            std::fabs(filt[i + 1] - 3.00) <= 0.05 &&
            std::fabs(filt[i + 2] - 3.00) <= 0.05) {
            delaySec = (i - 200) / 100.0;
            delay = fmtNum(delaySec, 2) + " s";
            break;
        }
    }

    std::cout << "===== 距离滤波定量测试（n=0..600, 100 Hz）=====" << std::endl;
    std::cout << "参数: 中值" << TEST_MED_K << " + "
              << int(std::lround(TEST_FIT_WIN_S * 100.0)) << " 点滑动平均 ("
              << fmtNum(TEST_FIT_WIN_S, 2) << " s)" << std::endl;
    std::cout << "稳定段1 (n=0..99)    MAE: 原始 " << fmtNum(rawMae1, 4)
              << " m -> 滤波 " << fmtNum(fltMae1, 4) << " m  "
              << ((fltMae1 < rawMae1) ? "达标" : "未达标") << std::endl;
    std::cout << "稳定段2 (n=300..399) MAE: 原始 " << fmtNum(rawMae2, 4)
              << " m -> 滤波 " << fmtNum(fltMae2, 4) << " m  "
              << ((fltMae2 < rawMae2) ? "达标" : "未达标") << std::endl;
    std::cout << "异常点 (n=150)      误差: 原始 " << fmtNum(rawOut, 4)
              << " m -> 滤波 " << fmtNum(fltOut, 4) << " m  "
              << ((fltOut < rawOut) ? "达标" : "未达标") << std::endl;
    std::cout << "阶跃响应延迟: " << delay << "  "
              << ((delaySec >= 0 && delaySec <= 0.25) ? "达标" : "未达标")
              << std::endl;

    {
        std::ofstream o(outDir + "/filter_test_metrics.txt");
        o << "filter test metrics\n";
        o << "stable1_mae_raw=" << fmtNum(rawMae1, 6) << "\n";
        o << "stable1_mae_filtered=" << fmtNum(fltMae1, 6) << "\n";
        o << "stable2_mae_raw=" << fmtNum(rawMae2, 6) << "\n";
        o << "stable2_mae_filtered=" << fmtNum(fltMae2, 6) << "\n";
        o << "outlier_err_raw=" << fmtNum(rawOut, 6) << "\n";
        o << "outlier_err_filtered=" << fmtNum(fltOut, 6) << "\n";
        o << "step_delay_s=" << delay << "\n";
    }
    std::cout << "输出: " << outDir << "/filter_test.csv, filter_test_metrics.txt"
              << std::endl;
    return 0;
}

// ---------------------------------------------------------------- 拟合自检
//
// 读取 dump_init.csv（k,t,px,py,pz,level），用同一套拟合代码分别按两种相位
// 映射拟合，打印 (C, a, theta0, omega, RMSE)。用于核对拟合结果与离线工具一致。
static int runProbeFit(const std::string& csvPath) {
    std::ifstream in(csvPath);
    if (!in) {
        std::cout << "打不开: " << csvPath << std::endl;
        return 2;
    }
    std::string line;
    std::getline(in, line);   // 表头
    std::vector<cv::Vec3d> P;
    std::vector<double> T;
    std::vector<int> lv;
    while (std::getline(in, line)) {
        if (line.empty()) continue;
        double k, t, px, py, pz;
        int level;
        if (std::sscanf(line.c_str(), "%lf,%lf,%lf,%lf,%lf,%d",
                        &k, &t, &px, &py, &pz, &level) != 6) continue;
        P.emplace_back(px, py, pz);
        T.push_back(t);
        lv.push_back(level);
    }
    std::cout << "观测数: " << P.size() << std::endl;
    for (int m = 0; m < 2; ++m) {
        const DeltaMap& dm = (m == 0) ? MAP_A : MAP_B;
        FitModel mdl;
        if (!fitConstantModel(P, T, lv, dm, mdl)) {
            std::cout << (m == 0 ? "A" : "B") << ": 拟合失败" << std::endl;
            continue;
        }
        std::cout << (m == 0 ? "A" : "B") << ": RMSE=" << fmtNum(mdl.rmse, 5)
                  << " m  C=(" << fmtNum(mdl.C[0], 3) << "," << fmtNum(mdl.C[1], 3)
                  << "," << fmtNum(mdl.C[2], 3) << ")  a=(" << fmtNum(mdl.a[0], 4)
                  << "," << fmtNum(mdl.a[1], 4) << "," << fmtNum(mdl.a[2], 4)
                  << ")  omega=" << fmtNum(mdl.omega, 3) << " rad/s" << std::endl;
    }
    return 0;
}

// ---------------------------------------------------------------- 入口

static void printUsage() {
    std::cout << "用法:\n"
                 "  OutpostStateCpp.exe --out <目录>                  正常运行\n"
                 "  OutpostStateCpp.exe --out <目录> --mask 1200 1260 屏蔽运行\n"
                 "  OutpostStateCpp.exe --filter-test [--out <目录>]   滤波定量测试\n"
                 "  OutpostStateCpp.exe --probe-fit <csv>              拟合自检（读观测导出）\n"
                 "可选: --video <视频路径>  --max-frames <N>\n";
}

int main(int argc, char** argv) {
    SetConsoleOutputCP(CP_UTF8);
    SetConsoleCP(CP_UTF8);

    std::string outDir = "output_normal";
    std::string video = VIDEO_PATH;
    int maskLo = -1, maskHi = -1, maxFrames = 0;
    bool filterTest = false;
    bool outGiven = false;
    std::string probeCsv;

    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        if (a == "--out" && i + 1 < argc) {
            outDir = argv[++i];
            outGiven = true;
        } else if (a == "--video" && i + 1 < argc) {
            video = argv[++i];
        } else if (a == "--mask" && i + 2 < argc) {
            maskLo = std::atoi(argv[++i]);
            maskHi = std::atoi(argv[++i]);
        } else if (a == "--max-frames" && i + 1 < argc) {
            maxFrames = std::atoi(argv[++i]);
        } else if (a == "--filter-test") {
            filterTest = true;
        } else if (a == "--probe-fit" && i + 1 < argc) {
            probeCsv = argv[++i];
        } else if (a == "-h" || a == "--help") {
            printUsage();
            return 0;
        } else {
            std::cout << "未知参数: " << a << std::endl;
            printUsage();
            return 1;
        }
    }

    if (!probeCsv.empty()) return runProbeFit(probeCsv);
    if (filterTest) return runFilterTest(outGiven ? outDir : "output");
    return runVideo(video, outDir, maskLo, maskHi, maxFrames);
}
