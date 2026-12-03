// ============================================================
// detect.cpp —— 灯条分割/筛选/配对、四角点构造、PnP 与质量筛选的实现
// ============================================================
#include "detect.h"
#include "config.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <numeric>

using namespace cfg;

namespace {

// 最长边相对竖直方向的夹角（度）与该灯条四条边长
double barTilt(const std::array<cv::Point2f, 4>& box, std::array<double, 4>& edge) {
    for (int i = 0; i < 4; ++i) {
        const cv::Point2f d = box[i] - box[(i + 1) % 4];
        edge[i] = std::sqrt(double(d.x) * d.x + double(d.y) * d.y);
    }
    int i0 = 0;
    for (int i = 1; i < 4; ++i)
        if (edge[i] > edge[i0]) i0 = i;
    const cv::Point2f d = box[i0] - box[(i0 + 1) % 4];
    return std::atan2(std::fabs(d.x), std::fabs(d.y)) * 180.0 / PI;
}

// 灯条中线两端点：沿最长边方向取轮廓投影的极值点
void barEndpoints(const std::vector<cv::Point>& contour,
                  const std::array<cv::Point2f, 4>& box,
                  cv::Point2d& top, cv::Point2d& bot, cv::Point2d& axis) {
    std::array<double, 4> edge;
    barTilt(box, edge);
    int i0 = 0;
    for (int i = 1; i < 4; ++i)
        if (edge[i] > edge[i0]) i0 = i;

    cv::Point2f d = box[(i0 + 1) % 4] - box[i0];
    double n = std::sqrt(double(d.x) * d.x + double(d.y) * d.y);
    if (n < 1e-9) n = 1e-9;
    cv::Point2d ax(d.x / n, d.y / n);
    if (ax.y < 0) ax = -ax;                     // 让长轴指向图像下方

    double pmin = 1e30, pmax = -1e30;
    for (const auto& p : contour) {
        double pr = p.x * ax.x + p.y * ax.y;
        if (pr < pmin) { pmin = pr; top = cv::Point2d(p.x, p.y); }
        if (pr > pmax) { pmax = pr; bot = cv::Point2d(p.x, p.y); }
    }
    axis = ax;
}

// RotatedRect 的四个角点（按"宽度轴旋转 angle"的数学定义实现）。
// OpenCV 5 的 minAreaRect 返回 angle ∈ [-90, 0]：宽度轴 u = (cosθ, sinθ)，
// 高度轴 v = (-sinθ, cosθ)。只用边长与最长边方向，角点顺序不影响后续计算。
std::array<cv::Point2f, 4> rotRectCorners(const cv::RotatedRect& box) {
    const double th = box.angle * PI / 180.0;
    const double ux = std::cos(th), uy = std::sin(th);
    const double vx = -uy, vy = ux;
    const double hw = 0.5 * box.size.width, hh = 0.5 * box.size.height;
    std::array<cv::Point2f, 4> pt;
    pt[0] = cv::Point2f(float(box.center.x - hw * ux - hh * vx),
                        float(box.center.y - hw * uy - hh * vy));
    pt[1] = cv::Point2f(float(box.center.x + hw * ux - hh * vx),
                        float(box.center.y + hw * uy - hh * vy));
    pt[2] = cv::Point2f(float(box.center.x + hw * ux + hh * vx),
                        float(box.center.y + hw * uy + hh * vy));
    pt[3] = cv::Point2f(float(box.center.x - hw * ux + hh * vx),
                        float(box.center.y - hw * uy + hh * vy));
    return pt;
}

cv::Mat makeMask(const cv::Mat& hsv, const int lo1[3], const int hi1[3],
                 const int lo2[3], const int hi2[3]) {
    cv::Mat m1, m2, mask;
    cv::inRange(hsv, cv::Scalar(lo1[0], lo1[1], lo1[2]),
                cv::Scalar(hi1[0], hi1[1], hi1[2]), m1);
    cv::inRange(hsv, cv::Scalar(lo2[0], lo2[1], lo2[2]),
                cv::Scalar(hi2[0], hi2[1], hi2[2]), m2);
    cv::bitwise_or(m1, m2, mask);
    cv::Mat kClose = cv::getStructuringElement(
        cv::MORPH_RECT, cv::Size(MORPH_CLOSE_W, MORPH_CLOSE_H));
    cv::Mat kOpen = cv::getStructuringElement(
        cv::MORPH_RECT, cv::Size(MORPH_OPEN_W, MORPH_OPEN_H));
    cv::morphologyEx(mask, mask, cv::MORPH_CLOSE, kClose);
    cv::morphologyEx(mask, mask, cv::MORPH_OPEN, kOpen);
    return mask;
}

bool inRoi(double cx, double cy) {
    return cx >= ROI_U0 && cx <= ROI_U1 && cy >= ROI_V0 && cy <= ROI_V1;
}

// 由左右灯条构造候选的四角点（顺序 0左上 1右上 2右下 3左下）
void makeCorners(const Bar& left, const Bar& right, std::array<cv::Point2d, 4>& corners) {
    const double L_ref = std::max(left.L, right.L);

    // 亮灯条直接用中线端点；暗灯条用质心 + 伙伴灯条长度/轴向重建
    cv::Point2d lt, lb, rt, rb;
    if (left.dim) {
        cv::Point2d ax = right.axis;
        if (ax.y < 0) ax = -ax;
        const cv::Point2d c(left.cx, left.cy);
        lt = c - ax * (0.5 * L_ref);
        lb = c + ax * (0.5 * L_ref);
    } else {
        lt = left.top; lb = left.bot;
    }
    if (right.dim) {
        cv::Point2d ax = left.axis;
        if (ax.y < 0) ax = -ax;
        const cv::Point2d c(right.cx, right.cy);
        rt = c - ax * (0.5 * L_ref);
        rb = c + ax * (0.5 * L_ref);
    } else {
        rt = right.top; rb = right.bot;
    }
    corners[0] = lt;
    corners[1] = rt;
    corners[2] = rb;
    corners[3] = lb;
}

// PnP：IPPE 双解取重投影误差较小者，再 LM 细化
void solvePnp(ArmorCandidate& cand) {
    const auto& oc = objectCorners();
    std::vector<cv::Point3f> obj;
    std::vector<cv::Point2f> img;
    obj.reserve(4);
    img.reserve(4);
    for (int i = 0; i < 4; ++i) {
        obj.emplace_back(float(oc[i][0]), float(oc[i][1]), float(oc[i][2]));
        img.emplace_back(float(cand.corners[i].x), float(cand.corners[i].y));
    }
    const cv::Mat K(3, 3, CV_64F, const_cast<double*>(K_DATA));
    cv::Mat D(1, 5, CV_64F, const_cast<double*>(D_DATA));
    const cv::Mat Kc = K.clone(), Dc = D.clone();

    std::vector<cv::Mat> rvecs, tvecs;
    int n = 0;
    try {
        n = cv::solvePnPGeneric(obj, img, Kc, Dc, rvecs, tvecs, false,
                                cv::SOLVEPNP_IPPE);
    } catch (const cv::Exception&) {
        cand.pnp_valid = false;
        cand.reason = "pnp_exception";
        return;
    }
    if (n <= 0 || rvecs.empty() || tvecs.empty()) {
        cand.pnp_valid = false;
        cand.reason = "pnp_no_solution";
        return;
    }

    // 逐解计算四角平均重投影误差，取最小
    int best = 0;
    double bestErr = 1e30;
    std::vector<double> errs(rvecs.size(), 1e30);
    for (size_t k = 0; k < rvecs.size(); ++k) {
        std::vector<cv::Point2f> proj;
        cv::projectPoints(obj, rvecs[k], tvecs[k], Kc, Dc, proj);
        double e = 0;
        for (int i = 0; i < 4; ++i) {
            double du = double(proj[i].x) - cand.corners[i].x;
            double dv = double(proj[i].y) - cand.corners[i].y;
            e += std::sqrt(du * du + dv * dv);
        }
        errs[k] = e / 4.0;
        if (errs[k] < bestErr) { bestErr = errs[k]; best = int(k); }
    }

    cv::Mat rvec = rvecs[best].clone(), tvec = tvecs[best].clone();
    cv::solvePnPRefineLM(obj, img, Kc, Dc, rvec, tvec);

    std::vector<cv::Point2f> proj;
    cv::projectPoints(obj, rvec, tvec, Kc, Dc, proj);
    double e = 0;
    for (int i = 0; i < 4; ++i) {
        double du = double(proj[i].x) - cand.corners[i].x;
        double dv = double(proj[i].y) - cand.corners[i].y;
        e += std::sqrt(du * du + dv * dv);
    }
    cand.reproj_px = e / 4.0;

    cand.rvec = cv::Vec3d(rvec.at<double>(0), rvec.at<double>(1), rvec.at<double>(2));
    cand.tvec = cv::Vec3d(tvec.at<double>(0), tvec.at<double>(1), tvec.at<double>(2));

    const cv::Vec3d& t = cand.tvec;
    cand.pnp_valid = std::isfinite(t[0]) && std::isfinite(t[1]) && std::isfinite(t[2]) &&
                     std::isfinite(cand.rvec[0]) && std::isfinite(cand.rvec[1]) &&
                     std::isfinite(cand.rvec[2]) && std::isfinite(cand.reproj_px);
    if (!cand.pnp_valid) cand.reason = "pnp_nonfinite";
}

}  // namespace

std::vector<Bar> findBars(const cv::Mat& img) {
    cv::Mat hsv;
    cv::cvtColor(img, hsv, cv::COLOR_BGR2HSV);

    std::vector<Bar> bars;

    // --- 第一遍：严格阈值（亮灯条） ---
    cv::Mat mask = makeMask(hsv, HSV_RED_LO1, HSV_RED_HI1, HSV_RED_LO2, HSV_RED_HI2);
    std::vector<std::vector<cv::Point>> contours;
    cv::findContours(mask, contours, cv::RETR_EXTERNAL, cv::CHAIN_APPROX_SIMPLE);

    struct StrictBox { double cx, cy, L, W; };
    std::vector<StrictBox> strictBoxes;

    for (const auto& cnt : contours) {
        const double area = cv::contourArea(cnt);
        if (area < BAR_MIN_AREA) continue;
        const cv::RotatedRect rect = cv::minAreaRect(cnt);
        const std::array<cv::Point2f, 4> box = rotRectCorners(rect);
        if (!inRoi(rect.center.x, rect.center.y)) continue;

        std::array<double, 4> edge;
        const double tilt = barTilt(box, edge);
        const double L = *std::max_element(edge.begin(), edge.end());
        const double W = *std::min_element(edge.begin(), edge.end());
        if (L < BAR_MIN_LEN || W < BAR_MIN_WID) continue;
        if (tilt > BAR_MAX_TILT_DEG) continue;

        Bar b;
        barEndpoints(cnt, box, b.top, b.bot, b.axis);
        b.cx = rect.center.x; b.cy = rect.center.y;
        b.L = L; b.W = W; b.tilt = tilt; b.area = area; b.dim = false;
        bars.push_back(b);
        strictBoxes.push_back({b.cx, b.cy, L, W});
    }

    // --- 第二遍：放宽阈值找暗灯条（板侧对时的远端灯条） ---
    cv::Mat maskDim = makeMask(hsv, HSV_DIM_LO1, HSV_DIM_HI1, HSV_DIM_LO2, HSV_DIM_HI2);
    contours.clear();
    cv::findContours(maskDim, contours, cv::RETR_EXTERNAL, cv::CHAIN_APPROX_SIMPLE);

    for (const auto& cnt : contours) {
        const double area = cv::contourArea(cnt);
        if (area < DIM_BAR_MIN_AREA) continue;
        const cv::RotatedRect rect = cv::minAreaRect(cnt);
        const std::array<cv::Point2f, 4> box = rotRectCorners(rect);
        if (!inRoi(rect.center.x, rect.center.y)) continue;

        // 与已有亮灯条重叠的轮廓视为同一根灯条的光晕，跳过
        bool dup = false;
        for (const auto& sb : strictBoxes) {
            const double lim = 0.5 * (sb.L + sb.W) * 0.6;
            if (std::fabs(rect.center.x - sb.cx) < lim &&
                std::fabs(rect.center.y - sb.cy) < lim) { dup = true; break; }
        }
        if (dup) continue;

        std::array<double, 4> edge;
        const double tilt = barTilt(box, edge);
        const double L = *std::max_element(edge.begin(), edge.end());
        const double W = *std::min_element(edge.begin(), edge.end());
        if (L < DIM_BAR_MIN_LEN || W < DIM_BAR_MIN_WID) continue;
        if (tilt > DIM_BAR_MAX_TILT_DEG) continue;

        Bar b;
        barEndpoints(cnt, box, b.top, b.bot, b.axis);
        b.cx = rect.center.x; b.cy = rect.center.y;
        b.L = L; b.W = W; b.tilt = tilt; b.area = area; b.dim = true;
        bars.push_back(b);
    }
    return bars;
}

std::vector<ArmorCandidate> detectFrame(const cv::Mat& img) {
    const std::vector<Bar> bars = findBars(img);

    // ---- 同帧灯条两两配对：几何条件筛 + 得分贪心，一灯条只用一次 ----
    struct Pair { double score; int i, j; };
    std::vector<Pair> pairs;
    const int n = int(bars.size());
    for (int i = 0; i < n; ++i) {
        for (int j = i + 1; j < n; ++j) {
            const Bar* a = &bars[i];
            const Bar* b = &bars[j];
            if (a->cx > b->cx) std::swap(a, b);
            const bool dimPair = a->dim || b->dim;
            const double Lm = dimPair ? std::max(a->L, b->L) : 0.5 * (a->L + b->L);
            const double lenRatio = std::max(a->L, b->L) / std::max(std::min(a->L, b->L), 1e-6);
            const double dv = std::fabs(a->cy - b->cy);
            const double gap = b->cx - a->cx;
            const double tiltDiff = std::fabs(a->tilt - b->tilt);
            if (dimPair) {
                if (lenRatio > PAIR_DIM_LEN_RATIO) continue;
                if (tiltDiff > PAIR_DIM_TILT_DIFF_MAX_DEG) continue;
            } else {
                if (lenRatio > PAIR_LEN_RATIO) continue;
                if (tiltDiff > PAIR_TILT_DIFF_MAX_DEG) continue;
            }
            if (dv > PAIR_DV_MAX_FRAC * Lm) continue;
            if (!(gap >= PAIR_GAP_MIN_FRAC * Lm && gap <= PAIR_GAP_MAX_FRAC * Lm)) continue;
            const double score = dv / Lm
                               + std::fabs(gap / Lm - PAIR_TYPICAL_GAP_FRAC) * 0.5
                               + std::fabs(a->L - b->L) / Lm * 0.5
                               + (dimPair ? PAIR_DIM_PENALTY : 0.0);
            pairs.push_back({score, i, j});
        }
    }
    std::sort(pairs.begin(), pairs.end(),
              [](const Pair& x, const Pair& y) { return x.score < y.score; });

    std::vector<bool> used(bars.size(), false);
    std::vector<ArmorCandidate> cands;
    for (const auto& p : pairs) {
        if (used[p.i] || used[p.j]) continue;
        used[p.i] = used[p.j] = true;

        ArmorCandidate cand;
        makeCorners(bars[p.i], bars[p.j], cand.corners);
        cand.center = cv::Point2d(0, 0);
        for (int k = 0; k < 4; ++k) cand.center += cand.corners[k];
        cand.center *= 0.25;
        solvePnp(cand);
        cands.push_back(cand);
    }

    // 候选编号：按 center_u、再按 center_v 递增
    std::stable_sort(cands.begin(), cands.end(),
                     [](const ArmorCandidate& a, const ArmorCandidate& b) {
                         if (a.center.x != b.center.x) return a.center.x < b.center.x;
                         return a.center.y < b.center.y;
                     });
    return cands;
}

bool qualityCheck(const ArmorCandidate& cand, std::string& reason) {
    if (!std::isfinite(cand.reproj_px)) { reason = "reproj_nonfinite"; return false; }
    if (cand.reproj_px > PNP_REPROJ_MAX_PX) {
        char buf[64];
        std::snprintf(buf, sizeof(buf), "reproj_gt_%.1fpx", PNP_REPROJ_MAX_PX);
        reason = buf;
        return false;
    }
    const cv::Vec3d& t = cand.tvec;
    const double dist = std::sqrt(t[0] * t[0] + t[1] * t[1] + t[2] * t[2]);
    if (t[2] <= PNP_TZ_MIN_M) { reason = "tz_not_positive"; return false; }
    if (dist < PNP_DIST_MIN_M || dist > PNP_DIST_MAX_M) {
        reason = "dist_out_of_range";
        return false;
    }
    // 近侧向小四边形：投影宽/高比过小时 PnP 姿态噪声极大，剔除
    const auto& cs = cand.corners;
    auto norm = [](const cv::Point2d& d) { return std::sqrt(d.x * d.x + d.y * d.y); };
    const double width = std::max(norm(cs[1] - cs[0]), norm(cs[2] - cs[3]));
    const double height = std::max(norm(cs[3] - cs[0]), norm(cs[2] - cs[1]));
    if (width < PNP_MIN_WH_RATIO * height) { reason = "near_edge_on"; return false; }
    reason = "ok";
    return true;
}
