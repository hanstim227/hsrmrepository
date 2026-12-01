// ============================================================
// state_est.cpp —— 旋转模型拟合、相位映射选择、逐帧关联与状态更新
// ============================================================
#include "state_est.h"
#include "config.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <numeric>

using namespace cfg;

const DeltaMap MAP_A{{cfg::PHI_STEP, 0.0, -cfg::PHI_STEP}};
const DeltaMap MAP_B{{-cfg::PHI_STEP, 0.0, cfg::PHI_STEP}};

// ---------------------------------------------------------------- 基础向量

cv::Vec3d unitVec(const cv::Vec3d& v) {
    const double n = std::sqrt(v[0] * v[0] + v[1] * v[1] + v[2] * v[2]);
    if (n <= 0) return v;
    return cv::Vec3d(v[0] / n, v[1] / n, v[2] / n);
}

// 轴向符号约定：按 a_y、a_x、a_z 顺序，第一个 |分量|>1e-6 的分量取负
cv::Vec3d canonicalizeAxis(cv::Vec3d a) {
    a = unitVec(a);
    const int order[3] = {1, 0, 2};
    for (int k = 0; k < 3; ++k) {
        const int idx = order[k];
        if (std::fabs(a[idx]) > 1e-6) {
            if (a[idx] > 0) a = -a;
            break;
        }
    }
    return a;
}

// 零角方向 e0：相机正 X 投影到垂直于 a 的平面；e90 = a × e0
void frameFromAxis(const cv::Vec3d& a, cv::Vec3d& e0, cv::Vec3d& e90) {
    const cv::Vec3d x(1, 0, 0);
    cv::Vec3d t = x - a * x.dot(a);
    if (std::sqrt(t.dot(t)) < 1e-6) {
        const cv::Vec3d z(0, 0, 1);
        t = z - a * z.dot(a);
    }
    e0 = unitVec(t);
    e90 = a.cross(e0);
}

double wrapToPi(double th) {
    return std::atan2(std::sin(th), std::cos(th));
}

// ---------------------------------------------------------------- FitModel

void FitModel::setAxis(const cv::Vec3d& ax) {
    a = canonicalizeAxis(ax);
    frameFromAxis(a, e0, e90);
}

cv::Vec3d FitModel::predict(int level, double t) const {
    const double phi = thetaAt(t) + delta.d[level];
    return C + a * H_BY_LEVEL[level] +
           (e0 * std::cos(phi) + e90 * std::sin(phi)) * RADIUS;
}

double FitModel::radialAngle(const cv::Vec3d& p) const {
    const cv::Vec3d q = p - C;
    return std::atan2(q.dot(e90), q.dot(e0));
}

double FitModel::axialCoord(const cv::Vec3d& p) const {
    return (p - C).dot(a);
}

// ---------------------------------------------------------------- 相位线性拟合
//
// 给定 (C, a)：每个观测的径向角 phi_k 已知，theta_k = phi_k - delta_{i_k}。
// 按时间顺序展开（相邻观测取最近分支，必要时用上一步的角速度外推）后，
// 对 (theta0, omega) 做线性最小二乘。迭代 3 次使展开与拟合自洽。

namespace {

// 轴倾角参数上限：a ∝ (0.01·sx, -1, 0.01·sy)，sx=sy=40 对应倾角约 21.8°
const double AXIS_S_MAX = 40.0;

bool phaseFit(const cv::Vec3d& C, const cv::Vec3d& a, const DeltaMap& dm,
              const std::vector<cv::Vec3d>& P, const std::vector<double>& T,
              const std::vector<int>& lv, double T0, double& th0, double& om,
              double omSeed = 0.0) {
    cv::Vec3d e0, e90;
    frameFromAxis(a, e0, e90);
    const int N = int(P.size());
    std::vector<double> raw(N), th(N);
    for (int k = 0; k < N; ++k) {
        const cv::Vec3d q = P[k] - C;
        raw[k] = std::atan2(q.dot(e90), q.dot(e0)) - dm.d[lv[k]];
    }
    std::vector<int> ord(N);
    std::iota(ord.begin(), ord.end(), 0);
    std::stable_sort(ord.begin(), ord.end(),
                     [&](int x, int y) { return T[x] < T[y]; });

    om = omSeed;
    th0 = 0.0;
    for (int pass = 0; pass < 3; ++pass) {
        double prevTh = 0.0, prevT = 0.0;
        for (int k = 0; k < N; ++k) {
            const int i = ord[k];
            if (k == 0) {
                th[i] = raw[i];
            } else {
                const double ext = prevTh + om * (T[i] - prevT);
                th[i] = raw[i] + 2.0 * PI * std::round((ext - raw[i]) / (2.0 * PI));
            }
            prevTh = th[i];
            prevT = T[i];
        }
        double S0 = N, S1 = 0, S2 = 0, b0 = 0, b1 = 0;
        for (int k = 0; k < N; ++k) {
            const double x = T[k] - T0;
            S1 += x;
            S2 += x * x;
            b0 += th[k];
            b1 += th[k] * x;
        }
        const double det = S0 * S2 - S1 * S1;
        if (std::fabs(det) < 1e-12) {
            th0 = b0 / S0;
            om = 0.0;
        } else {
            th0 = (b0 * S2 - b1 * S1) / det;
            om = (S0 * b1 - S1 * b0) / det;
        }
        if (!std::isfinite(th0) || !std::isfinite(om)) return false;
        if (om > 40.0) om = 40.0;
        if (om < -40.0) om = -40.0;
    }
    return true;
}

// 残差向量 r = p_k - P_{i_k}(t_k)，cost = Σ||r||²
//
// 参数 x = {Cx, Cy, Cz, sx, sy, theta0, omega}，a ∝ (0.01·sx, -1, 0.01·sy)。
// theta0 是拟合窗口起点 T0 处的相位（中间层级的旋转角），omega 是角速度。
// 与 scipy least_squares 的做法一致：theta0/omega 作为自由参数直接进入残差，
// 不再依赖逐观测的相位展开分支（那会在噪声大时把一组观测锁到错误分支）。
void evalResidual7(const double x[7], const std::vector<cv::Vec3d>& P,
                   const std::vector<double>& T, const std::vector<int>& lv,
                   const DeltaMap& dm, double T0, std::vector<double>& r,
                   double& cost) {
    r.assign(P.size() * 3, 0.0);
    const cv::Vec3d C(x[0], x[1], x[2]);
    const cv::Vec3d a = unitVec(cv::Vec3d(0.01 * x[3], -1.0, 0.01 * x[4]));
    cv::Vec3d e0, e90;
    frameFromAxis(a, e0, e90);
    const double th0 = x[5], om = x[6];
    double c = 0.0;
    for (size_t k = 0; k < P.size(); ++k) {
        const double phi = th0 + om * (T[k] - T0) + dm.d[lv[k]];
        const cv::Vec3d pred = C + a * H_BY_LEVEL[lv[k]] +
                               (e0 * std::cos(phi) + e90 * std::sin(phi)) * RADIUS;
        const cv::Vec3d d = P[k] - pred;
        r[3 * k + 0] = d[0];
        r[3 * k + 1] = d[1];
        r[3 * k + 2] = d[2];
        c += d.dot(d);
    }
    cost = c;
}

// Levenberg-Marquardt（7 参数，位置残差，有限差分雅可比）
bool lmFit7(const std::vector<cv::Vec3d>& P, const std::vector<double>& T,
            const std::vector<int>& lv, const DeltaMap& dm, double T0,
            double x[7], double& rmse, int maxIter = 120) {
    std::vector<double> r, rt;
    double cost = 0;
    evalResidual7(x, P, T, lv, dm, T0, r, cost);
    if (!std::isfinite(cost)) return false;

    const double step[7] = {1e-5, 1e-5, 1e-5, 1e-4, 1e-4, 1e-6, 1e-6};
    double lambda = 1e-3;
    cv::Mat J(int(r.size()), 7, CV_64F);
    cv::Mat rm((int)r.size(), 1, CV_64F);

    for (int it = 0; it < maxIter; ++it) {
        for (size_t k = 0; k < r.size(); ++k) rm.at<double>((int)k, 0) = r[k];

        for (int c = 0; c < 7; ++c) {
            double xp[7];
            std::memcpy(xp, x, sizeof(xp));
            xp[c] += step[c];
            double ct = 0;
            evalResidual7(xp, P, T, lv, dm, T0, rt, ct);
            if (!std::isfinite(ct)) return false;
            for (size_t k = 0; k < r.size(); ++k)
                J.at<double>((int)k, c) = (rt[k] - r[k]) / step[c];
        }

        cv::Mat A = J.t() * J;
        cv::Mat g = J.t() * rm;
        for (int i = 0; i < 7; ++i) A.at<double>(i, i) *= (1.0 + lambda);

        cv::Mat dx, negG = -g;
        if (!cv::solve(A, negG, dx, cv::DECOMP_SVD)) return false;

        double xn[7];
        std::memcpy(xn, x, sizeof(xn));
        for (int i = 0; i < 7; ++i) xn[i] += dx.at<double>(i, 0);
        // 轴倾角硬边界：相机固定、前哨站竖直安装。超出该范围的解在短观测窗内
        // 是相位混叠伪解（轴几乎指向相机），物理上不成立。
        xn[3] = std::max(-AXIS_S_MAX, std::min(AXIS_S_MAX, xn[3]));
        xn[4] = std::max(-AXIS_S_MAX, std::min(AXIS_S_MAX, xn[4]));
        if (xn[6] > 40.0) xn[6] = 40.0;
        if (xn[6] < -40.0) xn[6] = -40.0;
        if (!std::isfinite(xn[5]) || !std::isfinite(xn[6])) return false;

        double ct = 0;
        evalResidual7(xn, P, T, lv, dm, T0, rt, ct);
        if (std::isfinite(ct) && ct < cost) {
            const double rel = (cost - ct) / std::max(cost, 1e-30);
            std::memcpy(x, xn, sizeof(xn));
            r.swap(rt);
            cost = ct;
            lambda = std::max(lambda * 0.3, 1e-9);
            if (rel < 1e-12) break;
        } else {
            lambda *= 10.0;
            if (lambda > 1e12) break;
        }
    }
    rmse = std::sqrt(std::max(cost, 0.0) / double(P.size()));
    return std::isfinite(rmse);
}

// 起点：用 middle 层点云拟合旋转轴方向（协方差最小特征向量）与旋转中心
// （垂直于该轴的平面内的代数圆拟合），角速度由多起点扫描给出。
void buildStart(const std::vector<cv::Vec3d>& P, const std::vector<int>& lv,
                double sxFallback, double syFallback, double out[7]) {
    std::vector<cv::Vec3d> mid;
    for (size_t k = 0; k < P.size(); ++k)
        if (lv[k] == 1) mid.push_back(P[k]);

    cv::Vec3d axis(0, -1, 0);
    cv::Vec3d cen(0, 0, 0);
    if (mid.size() >= 8) {
        for (const auto& p : mid) cen += p;
        cen *= 1.0 / double(mid.size());

        // 协方差矩阵的最小奇异向量 = 圆所在平面的法向 = 旋转轴初值
        cv::Mat cov = cv::Mat::zeros(3, 3, CV_64F);
        for (const auto& p : mid) {
            const cv::Vec3d d = p - cen;
            for (int i = 0; i < 3; ++i)
                for (int j = 0; j < 3; ++j) cov.at<double>(i, j) += d[i] * d[j];
        }
        cv::Mat w, u, vt;
        cv::SVD::compute(cov, w, u, vt);
        cv::Vec3d n(vt.at<double>(2, 0), vt.at<double>(2, 1), vt.at<double>(2, 2));
        // 只接受与竖直方向夹角不超过 35° 的法向（相机与装置固定）
        const double nrm = std::sqrt(n.dot(n));
        if (nrm > 1e-9) {
            n = n * (1.0 / nrm);
            if (n[1] > 0) n = -n;
            if (std::fabs(n[1]) > std::cos(35.0 * PI / 180.0)) axis = n;
        }
    } else {
        for (const auto& p : P) cen += p;
        cen *= 1.0 / double(P.size());
    }

    // 由轴方向换算参数 (sx, sy)：a ∝ (0.01·sx, -1, 0.01·sy)
    double sx = sxFallback, sy = syFallback;
    if (std::fabs(sxFallback) < 1e-9 && std::fabs(syFallback) < 1e-9) {
        if (std::fabs(axis[1]) > 1e-9) {
            sx = -100.0 * axis[0] / axis[1];
            sy = -100.0 * axis[2] / axis[1];
            sx = std::max(-AXIS_S_MAX, std::min(AXIS_S_MAX, sx));
            sy = std::max(-AXIS_S_MAX, std::min(AXIS_S_MAX, sy));
        }
    }
    axis = unitVec(cv::Vec3d(0.01 * sx, -1.0, 0.01 * sy));

    // 该轴朝向下的正交基，在平面内对 middle 层做代数圆拟合得到 C
    cv::Vec3d e0, e90;
    frameFromAxis(axis, e0, e90);
    cv::Vec3d C0 = cen;
    if (mid.size() >= 3) {
        cv::Vec3d mc(0, 0, 0);
        for (const auto& p : mid) mc += p;
        mc *= 1.0 / double(mid.size());
        cv::Mat A(int(mid.size()), 3, CV_64F), b(int(mid.size()), 1, CV_64F);
        for (size_t k = 0; k < mid.size(); ++k) {
            const cv::Vec3d q = mid[k] - mc;
            const double u = q.dot(e0), v = q.dot(e90);
            A.at<double>((int)k, 0) = 2.0 * u;
            A.at<double>((int)k, 1) = 2.0 * v;
            A.at<double>((int)k, 2) = 1.0;
            b.at<double>((int)k, 0) = u * u + v * v;
        }
        cv::Mat sol;
        if (cv::solve(A, b, sol, cv::DECOMP_SVD)) {
            cv::Vec3d Cc = mc + e0 * sol.at<double>(0, 0) + e90 * sol.at<double>(1, 0);
            double s = 0;
            for (const auto& q : mid) s += (q - mc).dot(axis);
            Cc = Cc - axis * (s / double(mid.size()));
            // 圆心偏移超过 1.2 m 视为圆拟合失败，退回点云质心
            if (std::sqrt((Cc - mc).dot(Cc - mc)) < 1.2) C0 = Cc;
        }
    }
    out[0] = C0[0];
    out[1] = C0[1];
    out[2] = C0[2];
    out[3] = sx;
    out[4] = sy;
    out[5] = 0.0;
    out[6] = 0.0;
}

// 给定固定的角速度 omFixed，按时间顺序展开相位并给出 theta0 的最小二乘估计
bool seedTheta0(const cv::Vec3d& C, const cv::Vec3d& a, const DeltaMap& dm,
                const std::vector<cv::Vec3d>& P, const std::vector<double>& T,
                const std::vector<int>& lv, double T0, double omFixed, double& th0) {
    cv::Vec3d e0, e90;
    frameFromAxis(a, e0, e90);
    const size_t N = P.size();
    std::vector<double> raw(N);
    for (size_t k = 0; k < N; ++k) {
        const cv::Vec3d q = P[k] - C;
        raw[k] = std::atan2(q.dot(e90), q.dot(e0)) - dm.d[lv[k]];
    }
    std::vector<int> ord(N);
    std::iota(ord.begin(), ord.end(), 0);
    std::stable_sort(ord.begin(), ord.end(),
                     [&](int x, int y) { return T[x] < T[y]; });
    std::vector<double> th(N);
    double prev = 0, prevT = 0;
    for (size_t k = 0; k < N; ++k) {
        const int i = ord[k];
        if (k == 0) {
            th[i] = raw[i];
        } else {
            const double ext = prev + omFixed * (T[i] - prevT);
            th[i] = raw[i] + 2.0 * PI * std::round((ext - raw[i]) / (2.0 * PI));
        }
        prev = th[i];
        prevT = T[i];
    }
    double s = 0;
    for (size_t k = 0; k < N; ++k) s += th[k] - omFixed * (T[k] - T0);
    th0 = s / double(N);
    return std::isfinite(th0);
}

bool distinctLevels(const std::vector<int>& lv) {
    bool seen[3] = {false, false, false};
    int n = 0;
    for (int l : lv)
        if (l >= 0 && l <= 2 && !seen[l]) { seen[l] = true; ++n; }
    return n >= 3;
}

}  // namespace

// ---------------------------------------------------------------- 联合拟合入口

bool fitConstantModel(const std::vector<cv::Vec3d>& P, const std::vector<double>& T,
                      const std::vector<int>& lv, const DeltaMap& dm,
                      FitModel& out) {
    if (P.size() < 12 || P.size() != T.size() || P.size() != lv.size()) return false;
    if (!distinctLevels(lv)) return false;

    double T0 = T[0];
    for (double t : T) T0 = std::min(T0, t);

    // 多起点：轴倾角扫描（相机与装置固定，轴接近竖直）+ 角速度种子扫描，
    // 避免相位展开取错分支造成的局部极小
    const double axisStarts[3][2] = {{0, 0}, {20, 0}, {0, 20}};
    double bestX[7] = {0, 0, 0, 0, 0, 0, 0}, bestRmse = 1e30;
    bool found = false;
    for (const auto& s : axisStarts) {
        for (double omSeed = -5.0; omSeed <= 5.0001; omSeed += 0.5) {
            double x[7];
            buildStart(P, lv, s[0], s[1], x);
            const cv::Vec3d C(x[0], x[1], x[2]);
            const cv::Vec3d a = unitVec(cv::Vec3d(0.01 * x[3], -1.0, 0.01 * x[4]));
            double th0 = 0;
            if (!seedTheta0(C, a, dm, P, T, lv, T0, omSeed, th0)) continue;
            x[5] = th0;
            x[6] = omSeed;
            double rmse = 0;
            if (!lmFit7(P, T, lv, dm, T0, x, rmse, 45)) continue;
            if (rmse < bestRmse) {
                bestRmse = rmse;
                std::memcpy(bestX, x, sizeof(bestX));
                found = true;
            }
        }
    }
    if (!found) return false;
    // 最优起点再精修（迭代次数放开）
    {
        double x[7];
        std::memcpy(x, bestX, sizeof(x));
        double rmse = 0;
        if (lmFit7(P, T, lv, dm, T0, x, rmse, 300) && rmse <= bestRmse) {
            bestRmse = rmse;
            std::memcpy(bestX, x, sizeof(bestX));
        }
    }
    if (!found) return false;

    out = FitModel();
    out.C = cv::Vec3d(bestX[0], bestX[1], bestX[2]);
    out.setAxis(cv::Vec3d(0.01 * bestX[3], -1.0, 0.01 * bestX[4]));
    out.delta = dm;
    out.t0 = T0;
    out.theta0 = bestX[5];
    out.omega = bestX[6];
    out.rmse = bestRmse;
    out.nObs = int(P.size());
    return true;
}

bool fitConstantModel(const std::vector<cv::Vec3d>& P, const std::vector<double>& T,
                      const std::vector<int>& lv, const DeltaMap& dm,
                      const FitModel& init, FitModel& out) {
    if (P.size() < 12 || P.size() != T.size() || P.size() != lv.size()) return false;
    if (!distinctLevels(lv)) return false;

    double T0 = T[0];
    for (double t : T) T0 = std::min(T0, t);

    double x[7];
    buildStart(P, lv, 0.0, 0.0, x);
    x[0] = init.C[0];
    x[1] = init.C[1];
    x[2] = init.C[2];
    if (std::fabs(init.a[1]) > 1e-9) {
        x[3] = -100.0 * init.a[0] / init.a[1];
        x[4] = -100.0 * init.a[2] / init.a[1];
    }
    x[5] = init.theta0 + init.omega * (T0 - init.t0);
    x[6] = init.omega;

    double rmse = 0;
    if (!lmFit7(P, T, lv, dm, T0, x, rmse)) return false;

    out = FitModel();
    out.C = cv::Vec3d(x[0], x[1], x[2]);
    out.setAxis(cv::Vec3d(0.01 * x[3], -1.0, 0.01 * x[4]));
    out.delta = dm;
    out.t0 = T0;
    out.theta0 = x[5];
    out.omega = x[6];
    out.rmse = rmse;
    out.nObs = int(P.size());
    return true;
}

// ---------------------------------------------------------------- 图像 v 聚类分层

bool assignLevelsByImageV(const std::vector<double>& vv, std::vector<int>& lab) {
    const int N = int(vv.size());
    if (N < 12) return false;
    double mn = vv[0], mx = vv[0], sum = 0;
    for (double v : vv) { mn = std::min(mn, v); mx = std::max(mx, v); sum += v; }
    if (mx - mn < 1e-6) return false;

    double c[3] = {mn, sum / double(N), mx};
    lab.assign(N, 0);
    for (int it = 0; it < 50; ++it) {
        for (int i = 0; i < N; ++i) {
            int best = 0;
            double bd = std::fabs(vv[i] - c[0]);
            for (int k = 1; k < 3; ++k) {
                const double d = std::fabs(vv[i] - c[k]);
                if (d < bd) { bd = d; best = k; }
            }
            lab[i] = best;
        }
        double nc[3] = {0, 0, 0};
        int cnt[3] = {0, 0, 0};
        for (int i = 0; i < N; ++i) { nc[lab[i]] += vv[i]; cnt[lab[i]]++; }
        double moved = 0;
        for (int k = 0; k < 3; ++k) {
            const double nv = cnt[k] ? nc[k] / cnt[k] : c[k];
            moved = std::max(moved, std::fabs(nv - c[k]));
            c[k] = nv;
        }
        if (moved < 1e-6) break;
    }

    int order[3] = {0, 1, 2};
    std::sort(order, order + 3, [&](int x, int y) { return c[x] < c[y]; });
    if (!(c[order[1]] - c[order[0]] >= VCLUST_MIN_GAP_PX &&
          c[order[2]] - c[order[1]] >= VCLUST_MIN_GAP_PX))
        return false;

    for (int k = 0; k < 3; ++k) {
        double s = 0, s2 = 0;
        int cnt = 0;
        for (int i = 0; i < N; ++i)
            if (lab[i] == order[k]) { s += vv[i]; s2 += vv[i] * vv[i]; cnt++; }
        if (cnt < VCLUST_MIN_PER_CLASS) return false;
        const double mean = s / cnt;
        const double var = std::max(s2 / cnt - mean * mean, 0.0);
        if (std::sqrt(var) > VCLUST_MAX_STD_PX) return false;
    }
    // v 小（图像上方）→ plus(2)，中间 → middle(1)，大（下方）→ minus(0)
    const int remap[3] = {2, 1, 0};
    for (int i = 0; i < N; ++i) {
        for (int k = 0; k < 3; ++k)
            if (lab[i] == order[k]) { lab[i] = remap[k]; break; }
    }
    return true;
}

// ---------------------------------------------------------------- 状态估计器

StateEstimator::StateEstimator() {
    model_.delta = MAP_A;
}

FrameResult StateEstimator::processFrame(double t, const std::vector<ObsPoint>& obs) {
    cur_ = FrameResult();
    cur_.segmentId = segmentId_;
    framesSinceRefit_++;

    // ---------------- 初始化阶段 ----------------
    if (phase_ == Phase::Init) {
        for (const auto& o : obs) {
            ObsPoint w = o;
            w.level = -1;
            window_.push_back(w);
        }
        trimWindow_(INIT_KEEP_S);

        framesSinceInitTry_++;
        const int grew = int(window_.size()) - lastTryN_;
        bool attempt = (framesSinceInitTry_ >= INIT_TRY_EVERY) || (grew >= 40);

        if (!attempt) {
            cur_.status = obs.empty() ? "no_observation" : "initializing";
            return cur_;
        }
        framesSinceInitTry_ = 0;
        lastTryN_ = int(window_.size());
        if (!tryInit_(t)) {
            cur_.status = obs.empty() ? "no_observation" : "initializing";
            return cur_;
        }
        // 初始化成功：本帧已入窗且已定层级的观测参与本帧状态
        std::vector<AcceptedObs> acc;
        for (const auto& w : window_)
            if (w.t == t && w.level >= 0)
                acc.push_back({w.cid, w.p, w.level, w.reproj});
        if (acc.empty()) {
            cur_.status = "no_observation";
            cur_.segmentId = segmentId_;
            return cur_;
        }
        pickPrimary_(acc);
        cur_.status = "valid";
        cur_.segmentId = segmentId_;
        return cur_;
    }

    // ---------------- 运行阶段：逐帧关联 ----------------
    std::vector<AcceptedObs> accepted;
    const FitModel& mdl = model_;

    // 各层可见性：模型预测的径向方向与"指向相机"方向的点积
    double vis[3] = {0, 0, 0};
    for (int q = 0; q < 3; ++q) {
        const double thq = mdl.thetaAt(t) + mdl.delta.d[q];
        const cv::Vec3d u = mdl.e0 * std::cos(thq) + mdl.e90 * std::sin(thq);
        const cv::Vec3d pq = mdl.predict(q, t);
        const double np = std::sqrt(pq.dot(pq));
        const cv::Vec3d dcam = pq * (-1.0 / std::max(np, 1e-9));
        vis[q] = u.dot(dcam);
    }

    for (const auto& o : obs) {
        const double s = mdl.axialCoord(o.p);
        int q = 0;
        double bd = std::fabs(s - H_BY_LEVEL[0]);
        for (int k = 1; k < 3; ++k) {
            const double d = std::fabs(s - H_BY_LEVEL[k]);
            if (d < bd) { bd = d; q = k; }
        }
        if (bd > PLATE_AXIAL_TOL_M) {
            cur_.rejected.push_back({o.cid, "assoc_axial_off"});
            continue;
        }
        if (vis[q] < VIS_MIN_RADIAL) {
            cur_.rejected.push_back({o.cid, "plate_back_side"});
            continue;
        }
        const double phi = mdl.radialAngle(o.p);
        const double thetaRaw = phi - mdl.delta.d[q];
        const double thPred = mdl.thetaAt(t);
        const double thetaK = thetaRaw + 2.0 * PI *
                              std::round((thPred - thetaRaw) / (2.0 * PI));
        if (std::fabs(thetaK - thPred) > CONT_DEV_MAX_RAD) {
            cur_.rejected.push_back({o.cid, "assoc_phase_mismatch"});
            continue;
        }
        accepted.push_back({o.cid, o.p, q, o.reproj});
    }

    if (accepted.empty()) {
        const double gap = hasLastAccepted_ ? (t - lastAcceptedT_) : 0.0;
        if (gap > CONT_GAP_REINIT_S) {
            startReinit_();
            return processFrame(t, obs);   // 重新初始化：本帧观测进入新窗口
        }
        cur_.status = obs.empty() ? "no_observation" : "association_uncertain";
        cur_.segmentId = segmentId_;
        return cur_;
    }

    for (const auto& a : accepted)
        window_.push_back({t, a.p, a.level, a.cid, a.reproj, 0.0});
    lastAcceptedT_ = t;
    hasLastAccepted_ = true;

    if (framesSinceRefit_ >= FIT_REFIT_CA_EVERY) refitFull_();
    updateThetaOmega_();

    pickPrimary_(accepted);
    cur_.status = "valid";
    cur_.segmentId = segmentId_;
    return cur_;
}

void StateEstimator::pickPrimary_(const std::vector<AcceptedObs>& acc) {
    cur_.accepted = acc;
    if (acc.empty()) return;
    const AcceptedObs* best = &acc[0];
    for (const auto& a : acc) {
        if (a.reproj < best->reproj ||
            (a.reproj == best->reproj && a.cid < best->cid))
            best = &a;
    }
    cur_.primaryCid = best->cid;
    cur_.primaryLevel = best->level;
}

void StateEstimator::trimWindow_(double keepS) {
    if (window_.empty()) return;
    double tmax = window_[0].t;
    for (const auto& w : window_) tmax = std::max(tmax, w.t);
    const double lo = tmax - keepS;
    window_.erase(std::remove_if(window_.begin(), window_.end(),
                                 [&](const ObsPoint& w) { return w.t < lo; }),
                  window_.end());
}

double StateEstimator::phaseSpanDeg_(const FitModel& m, int level) const {
    std::vector<std::pair<double, double>> ths;
    for (const auto& w : window_) {
        if (w.level != level) continue;
        ths.emplace_back(w.t, m.radialAngle(w.p) - m.delta.d[level]);
    }
    if (ths.size() < 3) return 0.0;
    std::sort(ths.begin(), ths.end(),
              [](const std::pair<double, double>& a,
                 const std::pair<double, double>& b) { return a.first < b.first; });
    double prev = ths[0].second, mn = prev, mx = prev;
    for (size_t k = 1; k < ths.size(); ++k) {
        const double raw = ths[k].second;
        const double un = raw + 2.0 * PI * std::round((prev - raw) / (2.0 * PI));
        prev = un;
        mn = std::min(mn, un);
        mx = std::max(mx, un);
    }
    return (mx - mn) * 180.0 / PI;
}

bool StateEstimator::tryInit_(double nowT) {
    if (int(window_.size()) < INIT_MIN_WINDOW) return false;

    std::vector<cv::Vec3d> P;
    std::vector<double> T, V;
    P.reserve(window_.size());
    T.reserve(window_.size());
    V.reserve(window_.size());
    for (const auto& w : window_) { P.push_back(w.p); T.push_back(w.t); V.push_back(w.vPx); }
    double tmin = T[0], tmax = T[0];
    for (double t : T) { tmin = std::min(tmin, t); tmax = std::max(tmax, t); }
    if (tmax - tmin < INIT_MIN_TIME_SPAN_S) return false;

    std::vector<int> lab;
    if (!assignLevelsByImageV(V, lab)) return false;

    int cnt[3] = {0, 0, 0};
    for (int l : lab)
        if (l >= 0 && l <= 2) cnt[l]++;
    for (int k = 0; k < 3; ++k)
        if (cnt[k] < INIT_MIN_OBS_PER_LEVEL) return false;

    FitModel chosen;
    if (!mappingChosen_) {
        FitModel ma, mb;
        const bool oka = fitConstantModel(P, T, lab, MAP_A, ma);
        const bool okb = fitConstantModel(P, T, lab, MAP_B, mb);
        if (!oka || !okb) return false;
        mappingRmsesValid_ = true;
        rmseA_ = ma.rmse;
        rmseB_ = mb.rmse;
        obsA_ = ma.nObs;
        obsB_ = mb.nObs;
        const FitModel* lo = &ma;
        const FitModel* hi = &mb;
        if (mb.rmse < ma.rmse) std::swap(lo, hi);
        if (!(lo->rmse < hi->rmse && lo->rmse <= INIT_RMSE_RATIO * hi->rmse))
            return false;
        chosen = *lo;
        deltaFixed_ = lo->delta;
        mappingChosen_ = true;
    } else {
        if (!fitConstantModel(P, T, lab, deltaFixed_, chosen)) return false;
    }

    // 用模型轴向投影重新指派层级（±0.055 m 容差），再拟合一次后重新指派
    auto reassign = [&](const FitModel& m) {
        for (auto& w : window_) {
            const double s = m.axialCoord(w.p);
            int q = 0;
            double bd = std::fabs(s - H_BY_LEVEL[0]);
            for (int k = 1; k < 3; ++k) {
                const double d = std::fabs(s - H_BY_LEVEL[k]);
                if (d < bd) { bd = d; q = k; }
            }
            w.level = (bd <= PLATE_AXIAL_TOL_M) ? q : -1;
        }
    };
    reassign(chosen);

    {
        std::vector<cv::Vec3d> P2;
        std::vector<double> T2;
        std::vector<int> L2;
        bool allKnown = true;
        for (const auto& w : window_) {
            if (w.level < 0) allKnown = false;
            P2.push_back(w.p);
            T2.push_back(w.t);
            L2.push_back(w.level);
        }
        if (allKnown && distinctLevels(L2)) {
            FitModel refined;
            if (fitConstantModel(P2, T2, L2, chosen.delta, refined) &&
                refined.rmse <= chosen.rmse * 1.5) {
                chosen = refined;
            }
            reassign(chosen);
        }
    }

    // 题目初始化条件：每层观测数与连续相位跨度
    int cnt2[3] = {0, 0, 0};
    for (const auto& w : window_)
        if (w.level >= 0) cnt2[w.level]++;
    for (int k = 0; k < 3; ++k) {
        if (cnt2[k] < INIT_MIN_OBS_PER_LEVEL) return false;
        if (phaseSpanDeg_(chosen, k) < INIT_MIN_PHASE_SPAN_DEG) return false;
    }

    model_ = chosen;
    phase_ = Phase::Running;
    if (segmentId_ < 0) segmentId_ = 0;
    lastAcceptedT_ = tmax;
    hasLastAccepted_ = true;
    framesSinceRefit_ = 0;
    normalizeThetaNow_(nowT);
    trimWindow_(FIT_WINDOW_S);
    return true;
}

void StateEstimator::normalizeThetaNow_(double nowT) {
    const double th = model_.thetaAt(nowT);
    const double w = wrapToPi(th);
    model_.theta0 -= (th - w);
}

void StateEstimator::refitFull_() {
    framesSinceRefit_ = 0;
    std::vector<cv::Vec3d> P;
    std::vector<double> T;
    std::vector<int> L;
    for (const auto& w : window_) {
        if (w.level < 0) return;
        P.push_back(w.p);
        T.push_back(w.t);
        L.push_back(w.level);
    }
    if (window_.size() < 30 || !distinctLevels(L)) return;

    FitModel mdl;
    if (!fitConstantModel(P, T, L, model_.delta, model_, mdl)) return;
    const double lim = std::max(2.0 * model_.rmse, 0.10);
    if (mdl.rmse > lim) return;

    double tNow = T[0];
    for (double t : T) tNow = std::max(tNow, t);
    const double thOld = model_.thetaAt(tNow);
    const double thNew = mdl.thetaAt(tNow);
    mdl.theta0 += 2.0 * PI * std::round((thOld - thNew) / (2.0 * PI));
    model_ = mdl;
}

void StateEstimator::updateThetaOmega_() {
    trimWindow_(FIT_WINDOW_S);
    std::vector<const ObsPoint*> ws;
    for (const auto& w : window_)
        if (w.level >= 0) ws.push_back(&w);
    if (ws.size() < 8) return;
    std::sort(ws.begin(), ws.end(),
              [](const ObsPoint* a, const ObsPoint* b) { return a->t < b->t; });

    const FitModel& mdl = model_;
    const double refT = ws[0]->t;
    double prevTh = mdl.thetaAt(refT), prevT = refT;
    std::vector<double> ts, ths;
    for (const ObsPoint* w : ws) {
        const double raw = mdl.radialAngle(w->p) - mdl.delta.d[w->level];
        const double ext = prevTh + mdl.omega * (w->t - prevT);
        const double tk = raw + 2.0 * PI * std::round((ext - raw) / (2.0 * PI));
        ts.push_back(w->t);
        ths.push_back(tk);
        prevTh = tk;
        prevT = w->t;
    }
    const int N = int(ts.size());
    double S0 = N, S1 = 0, S2 = 0, b0 = 0, b1 = 0;
    for (int k = 0; k < N; ++k) {
        const double x = ts[k] - refT;
        S1 += x;
        S2 += x * x;
        b0 += ths[k];
        b1 += ths[k] * x;
    }
    const double det = S0 * S2 - S1 * S1;
    if (std::fabs(det) < 1e-12) return;
    const double th0 = (b0 * S2 - b1 * S1) / det;
    const double om = (S0 * b1 - S1 * b0) / det;
    if (!std::isfinite(om) || std::fabs(om - mdl.omega) > 1.5) return;

    model_.theta0 = th0;
    model_.omega = om;
    model_.t0 = refT;
}

void StateEstimator::startReinit_() {
    segmentId_ = (segmentId_ < 0) ? 0 : segmentId_ + 1;
    phase_ = Phase::Init;
    window_.clear();
    model_ = FitModel();
    model_.delta = deltaFixed_;
    hasLastAccepted_ = false;
    lastAcceptedT_ = -1e9;
    framesSinceRefit_ = 0;
    framesSinceInitTry_ = 0;
    lastTryN_ = -1000000000;
}
