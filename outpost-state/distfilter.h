#pragma once
// ============================================================
// distfilter.h —— 一维距离滤波器
//
// 算法：中值3预滤波（抗单点异常）+ 过去窗滑动平均（因果、抗噪、阶跃快）
//  - 只使用当前及此前的样本（因果滤波）；
//  - 中值3：最近 3 个原始样本的中值，单点毛刺（如 +0.40 m 异常）被完全剔除；
//  - 滑动平均：最近 W 个预滤波样本的均值，取为当前时刻输出；
//  - 初始化规则：样本不足 1 个时输出当前中值预滤波值（首个样本输出其原始值）；
//  - 同一块板缺测超过 gap_reinit_s 时重置滤波状态（视为新的一段测量）。
// 视频与定量测试使用同一算法，仅按采样率折算窗长（0.21 s）。
// ============================================================
#include <utility>
#include <vector>

class DistanceFilter1D {
public:
    explicit DistanceFilter1D(int medK = 3, int fitWin = 21, int polyOrd = 0,
                               double gapReinitS = 0.20);
    void reset();
    // 输入一个测量 (time_s, observed_m)，返回滤波输出（m）
    double step(double t, double z);

private:
    int medK_, fitWin_, polyOrd_;
    double gapReinitS_;
    std::vector<std::pair<double, double>> raw_;   // (t, z) 原始样本
    std::vector<std::pair<double, double>> med_;   // (t, z_med) 预滤波样本
    double lastT_ = 0;
    bool hasLast_ = false;
};
