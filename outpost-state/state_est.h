#pragma once
// ============================================================
// state_est.h —— 前哨站旋转状态估计
//
// 模型（题目给定，固定相机 + 固定旋转轴）：
//   P_i(t) = C + h_i * a + R * [e0*cos(theta+delta_i) + e90*sin(theta+delta_i)]
//   theta(t) = theta0 + omega * (t - t0)
//
// 轴向正负约定：按 a_y、a_x、a_z 顺序找到第一个 |分量|>1e-6 的分量并取负。
// 零角方向 e0：相机正 X 方向投影到垂直于 a 的平面并归一化（长度不足改用正 Z）。
// e90 = a × e0，从 e0 转向 e90 为正方向。
//
// 拟合：恒角速度联合拟合 (C, a, theta0, omega)。给定 (C, a) 后各观测的径向角
// 已知，按时间顺序展开后可线性最小二乘解出 (theta0, omega)；因此非线性部分
// 只有 5 个参数 (C, 轴倾角 2 个)，用有限差分雅可比的 Levenberg-Marquardt 求解。
// ============================================================
#include <opencv2/core.hpp>
#include <string>
#include <utility>
#include <vector>

// 相位映射：minus/middle/plus 三层的 delta_i
struct DeltaMap {
    double d[3];   // 0=minus, 1=middle, 2=plus
};

extern const DeltaMap MAP_A;   // minus=+2π/3, plus=-2π/3
extern const DeltaMap MAP_B;   // minus=-2π/3, plus=+2π/3

// 一次拟合得到的旋转模型
struct FitModel {
    cv::Vec3d C{0, 0, 0};      // 旋转中心（相机坐标系，m）
    cv::Vec3d a{0, -1, 0};     // 旋转轴单位向量（已按题目规则固定正负）
    cv::Vec3d e0{1, 0, 0};     // 零角方向
    cv::Vec3d e90{0, 0, 1};    // a × e0，正方向
    double theta0 = 0, omega = 0, t0 = 0;
    double rmse = 0;           // 位置残差 RMSE（m）
    int nObs = 0;
    DeltaMap delta{{0, 0, 0}};

    void setAxis(const cv::Vec3d& ax);            // 归一化 + 固定正负 + 重建 (e0,e90)
    double thetaAt(double t) const { return theta0 + omega * (t - t0); }
    cv::Vec3d predict(int level, double t) const; // 模型预测中心 P_i(t)
    double radialAngle(const cv::Vec3d& p) const; // 径向角 atan2((p-C)·e90,(p-C)·e0)
    double axialCoord(const cv::Vec3d& p) const;  // (p-C)·a
};

// 恒角速度联合拟合：给定观测位置/时间/所属层级与相位映射
bool fitConstantModel(const std::vector<cv::Vec3d>& P, const std::vector<double>& T,
                      const std::vector<int>& level, const DeltaMap& dm,
                      FitModel& out);
// 带初值版本（逐帧重拟合用当前模型作起点）
bool fitConstantModel(const std::vector<cv::Vec3d>& P, const std::vector<double>& T,
                      const std::vector<int>& level, const DeltaMap& dm,
                      const FitModel& init, FitModel& out);

// 一条参与状态估计的观测
struct ObsPoint {
    double t = 0;        // 视频时间（s）
    cv::Vec3d p{0, 0, 0};// PnP 位置（相机坐标系，m）
    int level = -1;      // 层级（-1 = 未定）
    int cid = 0;         // 帧内候选编号
    double reproj = 0;   // 重投影误差（px）
    double vPx = 0;      // 图像 v 坐标（初始化阶段用于分层聚类）
};

struct AcceptedObs {
    int cid = 0;
    cv::Vec3d p{0, 0, 0};
    int level = -1;
    double reproj = 0;
};

// 一帧的状态估计结果
struct FrameResult {
    std::string status;   // valid / initializing / no_observation / association_uncertain
    int segmentId = -1;   // -1 表示尚无段（全部状态无效时留空）
    int primaryCid = -1;  // 主板号候选（valid 时）
    int primaryLevel = -1;
    std::vector<AcceptedObs> accepted;                    // 参与状态估计的观测
    std::vector<std::pair<int, std::string>> rejected;    // 被拒候选及原因
};

class StateEstimator {
public:
    StateEstimator();

    // 处理一帧：obs 为本帧通过 PnP+质量检查的候选
    FrameResult processFrame(double t, const std::vector<ObsPoint>& obs);

    bool   hasModel() const { return phase_ == Phase::Running; }
    const FitModel& model() const { return model_; }
    int    segmentId() const { return segmentId_; }
    bool   hasMappingRmses() const { return mappingRmsesValid_; }
    double rmseA() const { return rmseA_; }
    double rmseB() const { return rmseB_; }
    int    obsCountA() const { return obsA_; }
    int    obsCountB() const { return obsB_; }
    const DeltaMap& chosenDelta() const { return deltaFixed_; }

private:
    enum class Phase { Init, Running };

    bool tryInit_(double nowT);
    void startReinit_();
    void trimWindow_(double keepS);
    void normalizeThetaNow_(double nowT);
    void refitFull_();
    void updateThetaOmega_();
    void pickPrimary_(const std::vector<AcceptedObs>& acc);
    double phaseSpanDeg_(const FitModel& m, int level) const;

    Phase phase_ = Phase::Init;
    FitModel model_;
    int segmentId_ = -1;
    std::vector<ObsPoint> window_;
    double lastAcceptedT_ = -1e9;
    bool hasLastAccepted_ = false;
    int framesSinceRefit_ = 0;
    int framesSinceInitTry_ = 0;
    int lastTryN_ = -1000000000;

    bool mappingRmsesValid_ = false;
    double rmseA_ = 0, rmseB_ = 0;
    int obsA_ = 0, obsB_ = 0;
    bool mappingChosen_ = false;
    DeltaMap deltaFixed_{{0, 0, 0}};

    // 本帧结果缓存（供预测/输出）
    FrameResult cur_;
};

// 工具函数
cv::Vec3d unitVec(const cv::Vec3d& v);
cv::Vec3d canonicalizeAxis(cv::Vec3d a);
void frameFromAxis(const cv::Vec3d& a, cv::Vec3d& e0, cv::Vec3d& e90);
double wrapToPi(double th);

// 初始化阶段：按图像 v 坐标一维 3 类聚类指派层级
bool assignLevelsByImageV(const std::vector<double>& vv, std::vector<int>& lab);
