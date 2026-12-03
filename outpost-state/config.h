#pragma once
// ============================================================
// config.h —— 全部参数集中管理（唯一调参入口）
//
// 相机参数、装甲板模型、检测/配对阈值、PnP 质量筛选、
// 状态估计初始化与更新参数、距离滤波参数。
// 正常运行与屏蔽运行使用同一份配置。
// ============================================================
#include <opencv2/core.hpp>
#include <array>
#include <cstring>

namespace cfg {

// ---------------- 相机（题目给定） ----------------
const double K_DATA[9] = {1781.053454, 0.0,         510.5751561,
                          0.0,         1781.686873, 472.9735763,
                          0.0,         0.0,         1.0};
const double D_DATA[5] = {-0.04420740074, -0.1081537096, -0.0006506219039,
                          0.0002357380215, 0.466737247};

// 参考帧率与参考帧数（视频读不到有效帧率时使用参考帧率并在运行记录注明）
const double REF_FPS = 119.997728;
const int    REF_FRAMES = 4210;
const int    IMG_W = 1280, IMG_H = 1024;

// ---------------- 装甲板模型（题目给定） ----------------
const double ARMOR_W = 0.135;   // m，宽（局部 x）
const double ARMOR_H = 0.056;   // m，高（局部 y）
const double RADIUS  = 0.275;   // m，三块板旋转半径
const double H_MINUS = -0.102;  // m，负向层级轴向偏移
const double H_PLUS  = +0.102;  // m，正向层级轴向偏移
const double PI = 3.14159265358979323846;
const double PHI_STEP = 2.0 * PI / 3.0;   // 相邻板相位差 2π/3

// 角点顺序：0 左上, 1 右上, 2 右下, 3 左下（装甲板局部坐标，m）
inline const std::array<std::array<double, 3>, 4>& objectCorners() {
    static const std::array<std::array<double, 3>, 4> P = {{
        {{-ARMOR_W / 2.0, -ARMOR_H / 2.0, 0.0}},
        {{+ARMOR_W / 2.0, -ARMOR_H / 2.0, 0.0}},
        {{+ARMOR_W / 2.0, +ARMOR_H / 2.0, 0.0}},
        {{-ARMOR_W / 2.0, +ARMOR_H / 2.0, 0.0}},
    }};
    return P;
}

// 层级编号 0=minus, 1=middle, 2=plus；h_i 为沿轴的偏移
const double H_BY_LEVEL[3] = {H_MINUS, 0.0, H_PLUS};
inline const char* levelName(int lvl) {
    static const char* N[3] = {"minus", "middle", "plus"};
    return (lvl >= 0 && lvl <= 2) ? N[lvl] : "unknown";
}
inline int levelFromName(const char* s) {
    if (!s) return -1;
    if (strcmp(s, "minus") == 0) return 0;
    if (strcmp(s, "middle") == 0) return 1;
    if (strcmp(s, "plus") == 0) return 2;
    return -1;
}

// ---------------- 灯条检测 ----------------
// HSV 双区间（红/橙跨 0 点）；H∈[0,40] ∪ [155,180]
const int HSV_RED_LO1[3] = {0, 60, 90};
const int HSV_RED_HI1[3] = {40, 255, 255};
const int HSV_RED_LO2[3] = {155, 60, 90};
const int HSV_RED_HI2[3] = {180, 255, 255};
// 二次检测（侧对时变暗的远端灯条）
const int HSV_DIM_LO1[3] = {0, 60, 45};
const int HSV_DIM_HI1[3] = {40, 255, 255};
const int HSV_DIM_LO2[3] = {155, 60, 45};
const int HSV_DIM_HI2[3] = {180, 255, 255};

const int   MORPH_CLOSE_W = 3, MORPH_CLOSE_H = 9;   // 竖向闭运算连接灯珠
const int   MORPH_OPEN_W = 3,  MORPH_OPEN_H = 3;

const double BAR_MIN_AREA = 12.0;      // px^2
const double BAR_MIN_LEN  = 14.0;      // px，长边
const double BAR_MIN_WID  = 2.0;       // px，短边
const double BAR_MAX_TILT_DEG = 30.0;  // 与竖直方向夹角上限

const double DIM_BAR_MIN_AREA = 6.0;
const double DIM_BAR_MIN_LEN  = 12.0;
const double DIM_BAR_MIN_WID  = 1.5;
const double DIM_BAR_MAX_TILT_DEG = 30.0;

// 相机与装置固定：三条旋转椭圆带所在的图像窗口（原图像素坐标）
const int ROI_U0 = 455, ROI_U1 = 880;
const int ROI_V0 = 585, ROI_V1 = 845;

// ---------------- 灯条配对 ----------------
const double PAIR_LEN_RATIO = 1.6;          // 两灯条长度比上限
const double PAIR_DV_MAX_FRAC = 0.45;       // |Δv| / 平均灯条长
const double PAIR_GAP_MIN_FRAC = 0.45;      // 水平间距 / 平均灯条长（下限）
const double PAIR_GAP_MAX_FRAC = 3.4;       // 水平间距 / 平均灯条长（上限）
const double PAIR_TILT_DIFF_MAX_DEG = 18.0;
const double PAIR_DIM_LEN_RATIO = 2.4;      // 亮-暗配对
const double PAIR_DIM_TILT_DIFF_MAX_DEG = 25.0;
const double PAIR_TYPICAL_GAP_FRAC = 2.2;   // 得分用的典型间距 / L
const double PAIR_DIM_PENALTY = 0.6;        // 亮-暗配对得分加罚

// ---------------- PnP 与质量筛选 ----------------
const double PNP_REPROJ_MAX_PX = 1.6;   // 四角平均重投影误差上限
const double PNP_DIST_MIN_M = 1.2;      // 距离合理范围
const double PNP_DIST_MAX_M = 5.0;
const double PNP_TZ_MIN_M = 0.1;        // tz > 0 的数值下限
const double PNP_MIN_WH_RATIO = 0.5;    // 投影宽/高比下限（排除近侧向小四边形）

// ---------------- 状态估计 ----------------
const int    INIT_MIN_OBS_PER_LEVEL = 10;    // 每层最少观测
const double INIT_MIN_PHASE_SPAN_DEG = 90.0; // 每层连续相位跨度
const double INIT_MIN_TIME_SPAN_S = 0.5;     // 拟合时间跨度
const double INIT_RMSE_RATIO = 0.9;          // 映射选择：min <= 0.9 * max
const int    INIT_MIN_WINDOW = 30;           // 尝试初始化所需最少观测

const double FIT_WINDOW_S = 4.0;      // 逐帧更新窗口（当前段内）
const double INIT_KEEP_S = 3.0;       // 初始化阶段观测保留窗长
const int    INIT_TRY_EVERY = 20;     // 初始化尝试限频（帧）
const int    FIT_REFIT_CA_EVERY = 400;// C/a 全量重拟合周期（帧）
const double PLATE_AXIAL_TOL_M = 0.055;  // 轴向投影归属层级容差（层间距 0.102）
const double VIS_MIN_RADIAL = 0.05;      // 可见性门槛（径向方向·指向相机方向）
const double CONT_DEV_MAX_RAD = 0.6;     // 接续检查：与预测最大偏差
const double CONT_GAP_REINIT_S = 1.2;    // 缺观测超过该时长重新初始化

// 初始化时图像 v 坐标一维 3 类聚类的可用性判据
const double VCLUST_MIN_GAP_PX = 30.0;
const double VCLUST_MAX_STD_PX = 30.0;
const int    VCLUST_MIN_PER_CLASS = 3;

// ---------------- 距离滤波 ----------------
const int    DFLT_MED_K = 3;       // 中值预滤波窗口（点数）
const int    DFLT_POLY_ORD = 0;    // 过去窗拟合阶数（0 = 滑动平均）
const double DFLT_FIT_WIN_S = 0.21;// 平滑窗时长（s），点数 = round(窗长 * 采样率)
const double DFLT_GAP_REINIT_S = 0.20; // 同一块板缺测超过该时长则重置滤波状态
const double TEST_FIT_WIN_S = 0.21;    // 定量测试（100 Hz）
const int    TEST_MED_K = 3;

// ---------------- 视频路径（命令行 --video 可覆盖） ----------------
const char* const VIDEO_PATH = "C:/Users/lenovo/Downloads/outpost.avi";

}  // namespace cfg
