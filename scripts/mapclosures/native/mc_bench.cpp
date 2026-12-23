// Benchmark binding of MapClosures (Gupta et al., IJRR 2026; github.com/PRBonn/MapClosures, tag v2.2.0).
//
// Every step of the method is the authors' code, linked from their library: AlignToLocalGround,
// GenerateDensityMap (map_closures/*.cpp of v2.2.0), RansacAlignment2D (copied below as Ransac2D with one generator
// per thread instead of one per trial; see there), the HBST tree of their release
// (srrg_hbst, SRRG_MERGE_DESCRIPTORS) and OpenCV ORB with their fixed values. This file only arranges the calls
// for a benchmark with a fixed map and many queries:
//   describe(points)            = the first half of MapClosures::MatchAndAddToDatabase (ground alignment, density
//                                 image, ORB, self-similarity pruning); returns the kept key points and descriptors.
//   Database.add(id, features)  = the second half (matchAndAdd into the tree; the matches are not used), as the
//                                 authors' pipeline builds its database.
//   Database.query(features, n) = MapClosuresInterSession::GetClosures of the authors' master branch (tree.match
//                                 without adding the query, ValidateClosure per reference map), restricted to
//                                 reference ids below n (the protocol's exclusion); all candidates, sorted by inliers.
//   SlidingMap                  = the authors' VoxelMap::AddPoints rule (0.5 m voxels, at most 20 points, a new
//                                 point kept only if no kept point of the voxel is within voxel/sqrt(20)) for a window
//                                 of frames that also drops its oldest frames (a query local map per query frame).
#include <pybind11/eigen.h>
#include <pybind11/numpy.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

#include <Eigen/Core>
#include <Eigen/Geometry>
#include <algorithm>
#include <cmath>
#include <deque>
#include <map>
#include <memory>
#include <numeric>
#include <random>
#include <opencv2/core.hpp>
#include <opencv2/features2d.hpp>
#include <unordered_map>
#include <vector>

#include "map_closures/AlignRansac2D.hpp"
#include "map_closures/DensityMap.hpp"
#include "map_closures/GroundAlign.hpp"
#include "srrg_hbst/types/binary_tree.hpp"

namespace py = pybind11;

namespace {
// The fixed values of MapClosures.cpp (v2.2.0, anonymous namespace there; copied verbatim).
constexpr int min_no_of_matches = 2;
constexpr int self_similarity_threshold = 35;
constexpr float scale_factor = 1.00f;
constexpr int n_levels = 1;
constexpr int first_level = 0;
constexpr int WTA_K = 2;
constexpr int nfeatures = 500;
constexpr int edge_threshold = 31;
constexpr int score_type = 0;
constexpr int patch_size = 31;
constexpr int fast_threshold = 35;
// VoxelMap.hpp (v2.2.0): max_points_per_normal_computation
constexpr unsigned int max_points_per_voxel = 20;

constexpr int descriptor_size_bits = 256;
using Matchable = srrg_hbst::BinaryMatchable<cv::KeyPoint, descriptor_size_bits>;
using Node = srrg_hbst::BinaryNode<Matchable>;
using Tree = srrg_hbst::BinaryTree<Node>;

// RansacAlignment2D of AlignRansac2D.cpp (v2.2.0), line by line, with one change: the authors construct
// std::mt19937{std::random_device{}()} in every one of the 688 trials; here one generator per thread is seeded once
// from std::random_device. On this machine the authors' form costs 80-300 ms per candidate map (the random device
// dominates); the sampling distribution is the same.
Eigen::Isometry2d Kabsch2D(const std::vector<map_closures::PointPair> &keypoint_pairs) {
    const map_closures::PointPair mean =
        std::reduce(keypoint_pairs.cbegin(), keypoint_pairs.cend(), map_closures::PointPair(),
                    std::plus<map_closures::PointPair>()) /
        static_cast<double>(keypoint_pairs.size());
    const Eigen::Matrix2d covariance_matrix = std::transform_reduce(
        keypoint_pairs.cbegin(), keypoint_pairs.cend(), Eigen::Matrix2d().setZero(),
        std::plus<Eigen::Matrix2d>(), [&](const map_closures::PointPair &keypoint_pair) {
            return (keypoint_pair.ref - mean.ref) * ((keypoint_pair.query - mean.query).transpose());
        });
    const Eigen::JacobiSVD<Eigen::Matrix2d> svd(covariance_matrix, Eigen::ComputeFullU | Eigen::ComputeFullV);
    const Eigen::Matrix2d &U = svd.matrixU();
    const Eigen::Matrix2d &V = svd.matrixV();
    Eigen::Matrix2d D = Eigen::Matrix2d::Identity();
    if ((V * U.transpose()).determinant() < 0.0) D(1, 1) = -1.0;
    Eigen::Isometry2d T = Eigen::Isometry2d::Identity();
    const Eigen::Matrix2d R = V * D * U.transpose();
    T.linear() = R;
    T.translation() = mean.query - R * mean.ref;
    return T;
}

std::pair<Eigen::Isometry2d, std::size_t> Ransac2D(const std::vector<map_closures::PointPair> &keypoint_pairs) {
    constexpr double sq_inliers_distance_threshold = 3.0 * 3.0;
    constexpr double inliers_ratio = 0.1;
    constexpr double probability_success = 0.999;
    constexpr int min_points = 2;
    static const int kRansacTrials = static_cast<int>(
        std::ceil(std::log(1.0 - probability_success) / std::log(1.0 - std::pow(inliers_ratio, min_points))));
    static thread_local std::mt19937 gen{std::random_device{}()};
    std::vector<map_closures::PointPair> sample(min_points);
    std::vector<int> inlier_indices, optimal;
    inlier_indices.reserve(keypoint_pairs.size());
    optimal.reserve(keypoint_pairs.size());
    int iter = 0;
    while (iter++ < kRansacTrials) {
        inlier_indices.clear();
        std::sample(keypoint_pairs.begin(), keypoint_pairs.end(), sample.begin(), min_points, gen);
        const Eigen::Isometry2d T = Kabsch2D(sample);
        int index = 0;
        for (const auto &kp : keypoint_pairs) {
            if ((T * kp.ref - kp.query).squaredNorm() < sq_inliers_distance_threshold) inlier_indices.push_back(index);
            index++;
        }
        if (inlier_indices.size() > optimal.size()) optimal = inlier_indices;
    }
    std::vector<map_closures::PointPair> inl(optimal.size());
    std::transform(optimal.cbegin(), optimal.cend(), inl.begin(), [&](int i) { return keypoint_pairs[i]; });
    return {Kabsch2D(inl), optimal.size()};
}

using Points = py::array_t<double, py::array::c_style | py::array::forcecast>;
using Bytes = py::array_t<uint8_t, py::array::c_style | py::array::forcecast>;
using Floats = py::array_t<float, py::array::c_style | py::array::forcecast>;

std::vector<Eigen::Vector3d> to_vec(const Points &a) {
    if (a.ndim() != 2 || a.shape(1) != 3) throw std::runtime_error("points must be (N, 3)");
    const auto r = a.unchecked<2>();
    std::vector<Eigen::Vector3d> v(static_cast<size_t>(a.shape(0)));
    for (py::ssize_t i = 0; i < a.shape(0); ++i) v[i] = Eigen::Vector3d(r(i, 0), r(i, 1), r(i, 2));
    return v;
}

struct Features {
    Eigen::Matrix4d T_ground = Eigen::Matrix4d::Identity();
    std::vector<cv::KeyPoint> keypoints;  // with the lower bound of the density image added (as the authors)
    cv::Mat descriptors;                   // rows of 32 bytes
    int n_orb = 0;
    int rows = 0, cols = 0;
};

Features DescribeVec(const std::vector<Eigen::Vector3d> &local_map, float res, float density_threshold) {
    static thread_local cv::Ptr<cv::ORB> orb =
        cv::ORB::create(nfeatures, scale_factor, n_levels, edge_threshold, first_level, WTA_K,
                        cv::ORB::ScoreType(score_type), patch_size, fast_threshold);
    Features f;
    if (local_map.size() < 2) return f;
    f.T_ground = map_closures::AlignToLocalGround(local_map, res);
    map_closures::DensityMap density_map =
        map_closures::GenerateDensityMap(local_map, f.T_ground, res, density_threshold);
    f.rows = density_map.grid.rows;
    f.cols = density_map.grid.cols;
    std::vector<cv::KeyPoint> kps;
    cv::Mat desc;
    orb->detectAndCompute(density_map.grid, cv::noArray(), kps, desc);
    f.n_orb = static_cast<int>(kps.size());
    if (kps.empty()) return f;
    std::vector<std::vector<cv::DMatch>> self_matches;
    cv::BFMatcher self_matcher(cv::NORM_HAMMING);
    self_matcher.knnMatch(desc, desc, self_matches, 2);
    std::vector<int> keep;
    for (const auto &m : self_matches) {
        // authors: self_match[1].distance > threshold; a single descriptor has no second neighbour (kept)
        if (m.size() < 2 || m[1].distance > self_similarity_threshold) keep.push_back(m[0].queryIdx);
    }
    f.descriptors = cv::Mat(static_cast<int>(keep.size()), desc.cols, desc.type());
    for (size_t k = 0; k < keep.size(); ++k) {
        cv::KeyPoint kp = kps[keep[k]];
        kp.pt.x = kp.pt.x + static_cast<float>(density_map.lower_bound.y());
        kp.pt.y = kp.pt.y + static_cast<float>(density_map.lower_bound.x());
        f.keypoints.push_back(kp);
        desc.row(keep[k]).copyTo(f.descriptors.row(static_cast<int>(k)));
    }
    return f;
}

py::dict FeaturesToDict(const Features &f) {
    const auto n = static_cast<py::ssize_t>(f.keypoints.size());
    Floats kp({n, (py::ssize_t)2});
    Bytes desc({n, (py::ssize_t)32});
    auto k = kp.mutable_unchecked<2>();
    auto d = desc.mutable_unchecked<2>();
    for (py::ssize_t i = 0; i < n; ++i) {
        k(i, 0) = f.keypoints[i].pt.x;
        k(i, 1) = f.keypoints[i].pt.y;
        for (int b = 0; b < 32; ++b) d(i, b) = f.descriptors.at<uint8_t>(static_cast<int>(i), b);
    }
    py::dict out;
    out["T_ground"] = f.T_ground;
    out["kp"] = kp;
    out["desc"] = desc;
    out["n_orb"] = f.n_orb;
    out["shape"] = py::make_tuple(f.rows, f.cols);
    return out;
}

std::vector<Matchable *> MakeMatchables(const Floats &kp, const Bytes &desc, uint64_t id) {
    if (kp.ndim() != 2 || kp.shape(1) != 2 || desc.ndim() != 2 || desc.shape(1) != 32 ||
        kp.shape(0) != desc.shape(0))
        throw std::runtime_error("kp (M, 2) float32 and desc (M, 32) uint8 expected");
    const auto k = kp.unchecked<2>();
    const auto d = desc.unchecked<2>();
    std::vector<Matchable *> out;
    out.reserve(static_cast<size_t>(kp.shape(0)));
    for (py::ssize_t i = 0; i < kp.shape(0); ++i) {
        cv::KeyPoint p;
        p.pt.x = k(i, 0);
        p.pt.y = k(i, 1);
        cv::Mat row(1, 32, CV_8UC1);
        for (int b = 0; b < 32; ++b) row.at<uint8_t>(0, b) = d(i, b);
        out.emplace_back(new Matchable(p, row, id));
    }
    return out;
}

class Database {
public:
    explicit Database(int hamming, float res) : hamming_(hamming), res_(res) {}

    // MatchAndAddToDatabase, second half: matchAndAdd (the tree takes ownership), the matches are dropped.
    void Add(int id, const Eigen::Matrix4d &T_ground, const Floats &kp, const Bytes &desc) {
        ground_.emplace(id, T_ground);
        std::vector<Matchable *> m = MakeMatchables(kp, desc, static_cast<uint64_t>(id));
        if (m.empty()) return;
        Tree::MatchVectorMap unused;
        tree_->matchAndAdd(m, unused, static_cast<uint32_t>(hamming_),
                           srrg_hbst::SplittingStrategy::SplitEven);
        ++n_added_;
    }

    // MapClosuresInterSession::GetClosures with ValidateClosure, reference ids below max_ref (all if < 0).
    py::dict Query(const Eigen::Matrix4d &T_ground_q, const Floats &kp, const Bytes &desc, int max_ref) const {
        std::vector<Matchable *> q = MakeMatchables(kp, desc, 0);
        Tree::MatchVectorMap matches;
        if (!q.empty() && n_added_ > 0) tree_->match(q, matches, static_cast<uint32_t>(hamming_));
        struct C {
            int id;
            size_t inl;
            size_t nm;
            Eigen::Matrix4d pose;
        };
        std::vector<C> cands;
        for (const auto &[ref_u, mv] : matches) {
            const int ref = static_cast<int>(ref_u);
            if (max_ref >= 0 && ref >= max_ref) continue;
            if (mv.size() > static_cast<size_t>(min_no_of_matches)) {
                std::vector<map_closures::PointPair> pairs(mv.size());
                std::transform(mv.cbegin(), mv.cend(), pairs.begin(), [&](const Tree::Match &m) {
                    const Eigen::Vector2d qp(m.object_query.pt.y, m.object_query.pt.x);
                    const Eigen::Vector2d rp(m.object_references[0].pt.y, m.object_references[0].pt.x);
                    return map_closures::PointPair(rp, qp);
                });
                const auto [pose2d, n_inl] = Ransac2D(pairs);
                if (n_inl < static_cast<size_t>(min_no_of_matches)) continue;
                Eigen::Matrix4d P = Eigen::Matrix4d::Identity();
                P.block<2, 2>(0, 0) = pose2d.linear();
                P.block<2, 1>(0, 3) = pose2d.translation() * res_;
                P = T_ground_q.inverse() * P * ground_.at(ref);
                cands.push_back(C{ref, n_inl, mv.size(), P});
            }
        }
        for (Matchable *m : q) delete m;
        std::sort(cands.begin(), cands.end(), [](const C &a, const C &b) {
            return a.inl != b.inl ? a.inl > b.inl : a.id < b.id;
        });
        const auto n = static_cast<py::ssize_t>(cands.size());
        py::array_t<int32_t> ids(n), inl(n), nm(n);
        py::array_t<double> poses({n, (py::ssize_t)4, (py::ssize_t)4});
        auto I = ids.mutable_unchecked<1>();
        auto L = inl.mutable_unchecked<1>();
        auto N = nm.mutable_unchecked<1>();
        auto P = poses.mutable_unchecked<3>();
        for (py::ssize_t i = 0; i < n; ++i) {
            I(i) = cands[i].id;
            L(i) = static_cast<int32_t>(cands[i].inl);
            N(i) = static_cast<int32_t>(cands[i].nm);
            for (int r = 0; r < 4; ++r)
                for (int c = 0; c < 4; ++c) P(i, r, c) = cands[i].pose(r, c);
        }
        py::dict out;
        out["ids"] = ids;          // reference map ids
        out["inliers"] = inl;      // RANSAC inliers (the authors' score)
        out["matches"] = nm;       // descriptor matches with that reference map
        out["poses"] = poses;      // T_query_ref (local map frames), as ClosureCandidate::pose
        return out;
    }

    int Size() const { return n_added_; }

private:
    int hamming_;
    float res_;
    int n_added_ = 0;
    std::unordered_map<int, Eigen::Matrix4d> ground_;
    std::unique_ptr<Tree> tree_ = std::make_unique<Tree>();
};

struct VoxelHash {
    size_t operator()(const Eigen::Vector3i &v) const {
        const uint32_t *p = reinterpret_cast<const uint32_t *>(v.data());
        return (p[0] * 73856093) ^ (p[1] * 19349669) ^ (p[2] * 83492791);
    }
};

// Window of frames with the authors' voxel rule; the result equals inserting the frames of the window, oldest first,
// into a fresh map_closures::VoxelMap (same grid).
class SlidingMap {
public:
    explicit SlidingMap(double voxel) : vs_(voxel), res2_(voxel * voxel / max_points_per_voxel) {}

    void Add(int frame, const Points &pts) {
        const auto r = pts.unchecked<2>();
        std::vector<Eigen::Vector3i> touched;
        for (py::ssize_t i = 0; i < pts.shape(0); ++i) {
            const Eigen::Vector3d p(r(i, 0), r(i, 1), r(i, 2));
            const Eigen::Vector3i key((int)std::floor(p.x() / vs_), (int)std::floor(p.y() / vs_),
                                      (int)std::floor(p.z() / vs_));
            auto [it, inserted] = map_.try_emplace(key);
            Vox &v = it->second;
            if (v.raw.empty() || v.raw.back().frame != frame) touched.push_back(key);
            v.raw.push_back(P{p.cast<float>(), frame});
            if (!v.dirty) TryAccept(v, v.raw.size() - 1);
        }
        frames_.emplace_back(frame, std::move(touched));
    }

    void DropBefore(int frame) {
        while (!frames_.empty() && frames_.front().first < frame) {
            for (const auto &key : frames_.front().second) {
                auto it = map_.find(key);
                if (it == map_.end()) continue;
                Vox &v = it->second;
                while (v.head < v.raw.size() && v.raw[v.head].frame < frame) ++v.head;
                if (v.head == v.raw.size()) {
                    map_.erase(it);
                    continue;
                }
                v.dirty = true;
                if (v.head > 64 && v.head * 2 > v.raw.size()) {
                    v.raw.erase(v.raw.begin(), v.raw.begin() + static_cast<long>(v.head));
                    v.head = 0;
                }
            }
            frames_.pop_front();
        }
    }

    // Kept points moved by T (4 x 4), in the voxel order of the hash map.
    std::vector<Eigen::Vector3d> Cloud(const Eigen::Matrix4d &T) {
        std::vector<Eigen::Vector3d> out;
        out.reserve(map_.size() * 4);
        const Eigen::Matrix3d R = T.block<3, 3>(0, 0);
        const Eigen::Vector3d t = T.block<3, 1>(0, 3);
        for (auto &[key, v] : map_) {
            if (v.dirty) Recompute(v);
            for (size_t idx : v.acc) out.emplace_back(R * v.raw[idx].p.cast<double>() + t);
        }
        return out;
    }

    size_t NumVoxels() const { return map_.size(); }
    size_t NumFrames() const { return frames_.size(); }
    size_t NumRaw() const {
        size_t n = 0;
        for (const auto &[k, v] : map_) n += v.raw.size() - v.head;
        return n;
    }

private:
    struct P {
        Eigen::Vector3f p;
        int frame;
    };
    struct Vox {
        std::vector<P> raw;
        size_t head = 0;
        std::vector<size_t> acc;
        bool dirty = false;
    };
    void TryAccept(Vox &v, size_t idx) {
        if (v.acc.size() >= max_points_per_voxel) return;
        const Eigen::Vector3d p = v.raw[idx].p.cast<double>();
        for (size_t a : v.acc)
            if ((v.raw[a].p.cast<double>() - p).squaredNorm() < res2_) return;
        v.acc.push_back(idx);
    }
    void Recompute(Vox &v) {
        v.acc.clear();
        for (size_t i = v.head; i < v.raw.size(); ++i) TryAccept(v, i);
        v.dirty = false;
    }
    double vs_, res2_;
    std::unordered_map<Eigen::Vector3i, Vox, VoxelHash> map_;
    std::deque<std::pair<int, std::vector<Eigen::Vector3i>>> frames_;
};

py::array_t<double> VecToArray(const std::vector<Eigen::Vector3d> &v) {
    py::array_t<double> a({(py::ssize_t)v.size(), (py::ssize_t)3});
    auto m = a.mutable_unchecked<2>();
    for (size_t i = 0; i < v.size(); ++i)
        for (int c = 0; c < 3; ++c) m(i, c) = v[i](c);
    return a;
}
}  // namespace

PYBIND11_MODULE(mc_bench, m) {
    m.doc() = "MapClosures v2.2.0 (authors' library) arranged for a fixed-map benchmark";
    m.def(
        "describe",
        [](const Points &pts, float res, float thr) {
            const auto v = to_vec(pts);
            Features f;
            {
                py::gil_scoped_release nogil;
                f = DescribeVec(v, res, thr);
            }
            return FeaturesToDict(f);
        },
        py::arg("points"), py::arg("res") = 0.5f, py::arg("density_threshold") = 0.05f);
    m.def(
        "voxel_cloud",
        [](const std::vector<Points> &frames, double voxel) {
            // fresh VoxelMap rule over the frames in order (oldest first); returns the kept points
            SlidingMap s(voxel);
            int k = 0;
            for (const auto &f : frames) s.Add(k++, f);
            return VecToArray(s.Cloud(Eigen::Matrix4d::Identity()));
        },
        py::arg("frames"), py::arg("voxel") = 0.5);
    py::class_<Database>(m, "Database")
        .def(py::init<int, float>(), py::arg("hamming") = 50, py::arg("res") = 0.5f)
        .def("add", &Database::Add, py::arg("id"), py::arg("T_ground"), py::arg("kp"), py::arg("desc"))
        .def("query", &Database::Query, py::arg("T_ground"), py::arg("kp"), py::arg("desc"),
             py::arg("max_ref") = -1)
        .def("size", &Database::Size);
    py::class_<SlidingMap>(m, "SlidingMap")
        .def(py::init<double>(), py::arg("voxel") = 0.5)
        .def("add", &SlidingMap::Add)
        .def("drop_before", &SlidingMap::DropBefore)
        .def("cloud", [](SlidingMap &s, const Eigen::Matrix4d &T) { return VecToArray(s.Cloud(T)); })
        .def(
            "describe",
            [](SlidingMap &s, const Eigen::Matrix4d &T, float res, float thr) {
                Features f;
                size_t n = 0;
                {
                    py::gil_scoped_release nogil;
                    const auto v = s.Cloud(T);
                    n = v.size();
                    f = DescribeVec(v, res, thr);
                }
                py::dict d = FeaturesToDict(f);
                d["n_points"] = n;
                return d;
            },
            py::arg("T"), py::arg("res") = 0.5f, py::arg("density_threshold") = 0.05f)
        .def("num_voxels", &SlidingMap::NumVoxels)
        .def("num_frames", &SlidingMap::NumFrames)
        .def("num_raw", &SlidingMap::NumRaw);
}
