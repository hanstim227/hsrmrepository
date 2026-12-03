// ============================================================
// distfilter.cpp —— 一维距离滤波器实现
// ============================================================
#include "distfilter.h"

#include <algorithm>
#include <cmath>

DistanceFilter1D::DistanceFilter1D(int medK, int fitWin, int polyOrd,
                                   double gapReinitS)
    : medK_(std::max(1, medK)), fitWin_(std::max(1, fitWin)),
      polyOrd_(std::max(0, polyOrd)), gapReinitS_(gapReinitS) {}

void DistanceFilter1D::reset() {
    raw_.clear();
    med_.clear();
    hasLast_ = false;
}

double DistanceFilter1D::step(double t, double z) {
    if (hasLast_ && (t - lastT_) > gapReinitS_) reset();
    lastT_ = t;
    hasLast_ = true;
    raw_.emplace_back(t, z);

    // ---- 中值预滤波：最近 medK_ 个原始样本的中值 ----
    const int k0 = std::max(0, int(raw_.size()) - medK_);
    std::vector<double> buf;
    buf.reserve(raw_.size() - k0);
    for (int i = k0; i < int(raw_.size()); ++i) buf.push_back(raw_[i].second);
    std::sort(buf.begin(), buf.end());
    const size_t nb = buf.size();
    const double zMed = (nb % 2) ? buf[nb / 2]
                                 : 0.5 * (buf[nb / 2 - 1] + buf[nb / 2]);
    med_.emplace_back(t, zMed);

    // ---- 过去窗拟合（0 阶 = 滑动平均） ----
    const int w0 = std::max(0, int(med_.size()) - fitWin_);
    const int n = int(med_.size()) - w0;
    if (n < polyOrd_ + 1) return zMed;
    double sum = 0;
    for (int i = w0; i < int(med_.size()); ++i) sum += med_[i].second;
    return sum / double(n);
}
