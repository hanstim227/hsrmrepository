#pragma once
// ============================================================
// detect.h —— 单帧装甲板检测：HSV 灯条分割 → 灯条筛选 → 几何配对
//             → 四角点 → PnP 位姿解算 → 质量筛选
//
// 继承前一阶段 ArmorDetect（静态图片）的流程与阈值设计，并针对本视频改进：
// 1. 角点取灯条中线端点（模型 w=0.135 m 为灯条中心距，h=0.056 m 为灯条长度）；
// 2. 双阈值二次检测：严格阈值找亮灯条，放宽阈值补找侧对时变暗的远端灯条，
//    暗灯条角点由"轮廓质心 + 伙伴灯条长度/轴向"重建，保证四角点与模型一致；
// 3. 在固定 ROI 内检测（相机与装置固定，三条旋转带在该窗口内）。
// 全部角点输出为原图像素坐标，PnP 使用题目给定的相机参数。
// ============================================================
#include <opencv2/opencv.hpp>
#include <opencv2/core.hpp>
#include <opencv2/imgproc.hpp>
#include <opencv2/geometry.hpp>   // OpenCV 5：contourArea/minAreaRect/boxPoints
#include <opencv2/calib3d.hpp>    // OpenCV 5：solvePnPGeneric/solvePnPRefineLM/projectPoints
#include <array>
#include <string>
#include <vector>

// 一根灯条（由轮廓的 minAreaRect 与轮廓投影得到）
struct Bar {
    double cx = 0, cy = 0;      // 中心（像素）
    double L = 0, W = 0;        // 长边/短边（像素）
    double tilt = 0;            // 最长边相对竖直方向的夹角（度）
    double area = 0;            // 轮廓面积
    cv::Point2d top, bot;       // 中线两端点（像素，top 在图像上方）
    cv::Point2d axis;           // 单位长轴方向（指向图像下方）
    bool dim = false;           // 是否二次检测（暗灯条）
};

// 一个装甲板候选：四角点 + PnP 结果
struct ArmorCandidate {
    std::array<cv::Point2d, 4> corners;   // 0左上 1右上 2右下 3左下（原图像素）
    cv::Point2d center;                   // 四角点算术平均
    cv::Vec3d tvec{0, 0, 0};              // 装甲板中心位置（相机坐标系，m）
    cv::Vec3d rvec{0, 0, 0};              // 姿态（Rodrigues）
    double reproj_px = 0;                 // 四角点平均欧氏像素误差
    bool pnp_valid = false;
    std::string reason;                   // pnp_valid=0 时的失败原因
};

// 单帧检测：返回按 (center_u, center_v) 升序编号的候选列表
std::vector<ArmorCandidate> detectFrame(const cv::Mat& img);

// 灯条提取（内部暴露给调试/自测）
std::vector<Bar> findBars(const cv::Mat& img);

// 测量质量筛选：返回 true 表示通过；reason 给出原因
bool qualityCheck(const ArmorCandidate& cand, std::string& reason);
