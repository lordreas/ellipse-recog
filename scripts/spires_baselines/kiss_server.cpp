// KISS-Matcher (Lim et al., ICRA 2025; MIT-SPARK/KISS-Matcher v1.0.2, MIT licence) with the map side computed once.
//
//   kiss_server <map.f32>        map: float32 x y z, row-major, no header (site frame)
//   stdin : one query path per line (float32 x y z, no header); an empty line or EOF ends the server
//   stdout: "READY <map points> <map voxels> <map keypoints> <map seconds> <map voxels with <= 2 neighbours>" once,
//           then per query "RESULT <valid 0/1> <final inliers> <rotation inliers> <r00..r22> <tx ty tz>
//           <t_query_features_s> <t_match_s> <t_reject_s> <t_solve_s> <t_total_s>" (T maps query to map points).
//
// The steps are those of KISSMatcher::estimate(src = query, tgt = map) with KISSMatcherConfig() (the defaults of the
// Python package): voxel grid 0.3 m, Faster-PFH (normal radius 0.9 m, FPFH radius 1.5 m, linearity 1.0), mutual
// nearest descriptors with the ratio test (FLANN single kd-tree, leaf 15), at most 5000 pairs (best ratio), ROBIN
// max-core pruning (noise bound 0.3 m), GNC-TLS rotation and component-wise translation (noise bound 0.225 m).
// The code of ROBINMatching::match and KISSMatcher::match/solve is reproduced step by step below; only the target
// side (voxel grid, Faster-PFH, descriptor kd-tree) is taken out of the loop.
//
// Known difference to estimate(): estimate() runs Faster-PFH on the query and then on the map with the SAME FasterPFH
// object; setInputCloud() keeps `is_valid_` and `normals_` of the query for map indices below the query size, and a
// map voxel with <= 2 neighbours in 1.5 m keeps the stale flag and normal of the query voxel of the same index. Here
// the map is processed by a fresh FasterPFH (as if it were the first cloud). The number of such map voxels is printed
// in the READY line. The voxel grid of the library is not deterministic either (atomic block order); both versions
// share that.
#include <kiss_matcher/KISSMatcher.hpp>

#include <flann/flann.hpp>
#include <robin/robin.hpp>
#include <tbb/blocked_range.h>
#include <tbb/parallel_for.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <cstdio>
#include <fstream>
#include <iostream>
#include <memory>
#include <string>
#include <tuple>
#include <vector>

using namespace kiss_matcher;
using Clock   = std::chrono::steady_clock;
using KDTree  = flann::Index<flann::L2<float>>;
using Feature = std::vector<Eigen::VectorXf>;

static double sec(Clock::time_point a, Clock::time_point b) {
  return std::chrono::duration<double>(b - a).count();
}

static std::vector<Eigen::Vector3f> readPoints(const std::string &path) {
  std::ifstream f(path, std::ios::binary | std::ios::ate);
  if (!f) throw std::runtime_error("cannot open " + path);
  const std::streamsize bytes = f.tellg();
  f.seekg(0);
  std::vector<float> buf(static_cast<size_t>(bytes) / sizeof(float));
  f.read(reinterpret_cast<char *>(buf.data()), static_cast<std::streamsize>(buf.size() * sizeof(float)));
  std::vector<Eigen::Vector3f> pts(buf.size() / 3);
  for (size_t i = 0; i < pts.size(); ++i) pts[i] = Eigen::Vector3f(buf[3 * i], buf[3 * i + 1], buf[3 * i + 2]);
  return pts;
}

// ROBINMatching::buildKDTree (the data are copied into the index: reorder is on by default)
struct FeatureTree {
  std::vector<float> data;
  std::unique_ptr<KDTree> tree;
  void build(const Feature &f) {
    const int rows = static_cast<int>(f.size());
    const int dim  = static_cast<int>(f[0].size());
    data.assign(static_cast<size_t>(rows) * dim, 0.f);
    for (int i = 0; i < rows; i++)
      for (int j = 0; j < dim; j++) data[static_cast<size_t>(i) * dim + j] = f[i][j];
    flann::Matrix<float> m(data.data(), rows, dim);
    tree = std::make_unique<KDTree>(m, flann::KDTreeSingleIndexParams(15));
    tree->buildIndex();
  }
};

// ROBINMatching::searchKDTree
static void searchKDTree(const KDTree &tree, const Eigen::VectorXf &input, std::array<int, 2> &indices,
                         std::array<float, 2> &dists, int nn) {
  const size_t dim = static_cast<size_t>(input.size());
  std::vector<float> query(dim);
  for (size_t i = 0; i < dim; ++i) query[i] = input(static_cast<Eigen::Index>(i));
  flann::Matrix<float> query_mat(query.data(), 1, dim);
  flann::Matrix<int> indices_mat(indices.data(), 1, nn);
  flann::Matrix<float> dists_mat(dists.data(), 1, nn);
  flann::SearchParams params(128);
  params.cores = 1;
  tree.knnSearch(query_mat, indices_mat, dists_mat, nn, params);
}

static std::unique_ptr<RobustRegistrationSolver> makeSolver(const KISSMatcherConfig &cfg) {  // resetSolver()
  RobustRegistrationSolver::Params params;
  params.noise_bound = cfg.solver_noise_bound_;
  params.rotation_estimation_algorithm =
      cfg.use_quatro_ ? RobustRegistrationSolver::ROTATION_ESTIMATION_ALGORITHM::QUATRO
                      : RobustRegistrationSolver::ROTATION_ESTIMATION_ALGORITHM::GNC_TLS;
  return std::make_unique<RobustRegistrationSolver>(params);
}

int main(int argc, char **argv) {
  if (argc < 2) {
    std::cerr << "usage: kiss_server <map.f32>\n";
    return 2;
  }
  std::ios::sync_with_stdio(false);
  const KISSMatcherConfig cfg;  // = KISSMatcherConfig() of the Python package
  // ROBINMatching members (constants of the class)
  const float thr_ratio_test = 0.9f;
  const float sqr_thr_dist   = 30.f * 30.f;
  const bool use_ratio_test  = cfg.use_ratio_test_;  // true

  // ---- map side, once ----------------------------------------------------------------------------------------------
  const auto t0                          = Clock::now();
  const std::vector<Eigen::Vector3f> map = readPoints(argv[1]);
  std::vector<Eigen::Vector3f> tgt_processed =
      cfg.use_voxel_sampling_ ? VoxelgridSampling(map, cfg.voxel_size_) : map;
  std::vector<Eigen::Vector3f> tgt_keypoints;
  Feature tgt_descriptors;
  size_t n_sparse = 0;
  {
    FasterPFH fpfh(cfg.normal_radius_, cfg.fpfh_radius_, cfg.thr_linearity_);
    fpfh.setInputCloud(tgt_processed);
    fpfh.ComputeFeature(tgt_keypoints, tgt_descriptors);
    for (const auto &c : fpfh.corrs_fpfh_) n_sparse += c.neighboring_indices.size() <= 2;
  }
  FeatureTree tgt_tree;
  if (!tgt_descriptors.empty()) tgt_tree.build(tgt_descriptors);
  const auto t1 = Clock::now();
  std::printf("READY %zu %zu %zu %.6f %zu\n", map.size(), tgt_processed.size(), tgt_keypoints.size(), sec(t0, t1),
              n_sparse);
  std::fflush(stdout);

  // ---- queries -----------------------------------------------------------------------------------------------------
  std::string line;
  while (std::getline(std::cin, line)) {
    if (line.empty()) break;
    std::vector<Eigen::Vector3f> src;
    try {
      src = readPoints(line);
    } catch (const std::exception &e) {
      std::printf("ERROR %s\n", e.what());
      std::fflush(stdout);
      continue;
    }
    const auto q0 = Clock::now();  // the times exclude reading the file
    auto solver = makeSolver(cfg);  // KISSMatcher::reset() of run.KISS before every estimate()

    // query features (KISSMatcher::match: voxel grid, Faster-PFH with a fresh object, as after reset())
    std::vector<Eigen::Vector3f> src_processed =
        cfg.use_voxel_sampling_ ? VoxelgridSampling(src, cfg.voxel_size_) : src;
    std::vector<Eigen::Vector3f> src_keypoints;
    Feature src_descriptors;
    if (!src_processed.empty()) {
      FasterPFH fpfh(cfg.normal_radius_, cfg.fpfh_radius_, cfg.thr_linearity_);
      fpfh.setInputCloud(src_processed);
      fpfh.ComputeFeature(src_keypoints, src_descriptors);
    }
    const auto q1 = Clock::now();

    // matching (ROBINMatching::establishCorrespondences / match); side 0 = source (query), side 1 = target (map)
    std::vector<std::pair<int, int>> corres;  // (source index, target index) after pruning
    double t_reject = 0.0;
    auto q2         = q1;
    if (!src_descriptors.empty() && !tgt_descriptors.empty()) {
      FeatureTree src_tree;
      src_tree.build(src_descriptors);
      const std::vector<Eigen::Vector3f> *P[2] = {&src_keypoints, &tgt_keypoints};
      const Feature *F[2]                      = {&src_descriptors, &tgt_descriptors};
      const KDTree *T[2]                       = {src_tree.tree.get(), tgt_tree.tree.get()};
      size_t fi = 0, fj = 1;
      bool swapped = false;
      if (P[1]->size() > P[0]->size()) {  // setStatuses(): i = the larger cloud
        fi      = 1;
        fj      = 0;
        swapped = true;
      }
      const ssize_t nPti = static_cast<ssize_t>(P[fi]->size());
      const ssize_t nPtj = static_cast<ssize_t>(P[fj]->size());
      const KDTree &feature_tree_i = *T[fi];
      const KDTree &feature_tree_j = *T[fj];
      const Feature &features_i    = *F[fi];
      const Feature &features_j    = *F[fj];

      const int num_candidates = use_ratio_test ? 2 : 1;
      std::vector<std::array<int, 2>> corres_K(nPtj, {0, 0});
      std::vector<std::array<int, 2>> corres_K2(nPti, {0, 0});
      std::vector<std::array<float, 2>> dis_j(nPtj, {0.0, 0.0});
      std::vector<std::array<float, 2>> dis_i(nPti, {0.0, 0.0});
      std::vector<int> i_to_j_multi_flann(nPti, -1);
      std::vector<int> j_to_i_multi_flann(nPtj, -1);
      std::vector<std::tuple<int, int, float>> matched_pairs;

      tbb::parallel_for(tbb::blocked_range<size_t>(0, nPtj), [&](tbb::blocked_range<size_t> r) {
        for (size_t j = r.begin(); j < r.end(); ++j) {
          searchKDTree(feature_tree_i, features_j[j], corres_K[j], dis_j[j], num_candidates);
          bool is_over_ratio = use_ratio_test ? dis_j[j][0] > thr_ratio_test * dis_j[j][1] : false;
          if (dis_j[j][0] > sqr_thr_dist || is_over_ratio) continue;
          if (corres_K[j][0] >= 0 && corres_K[j][0] < nPti) {
            if (i_to_j_multi_flann[corres_K[j][0]] == -1) {
              searchKDTree(feature_tree_j, features_i[corres_K[j][0]], corres_K2[corres_K[j][0]],
                           dis_i[corres_K[j][0]], 1);
              i_to_j_multi_flann[corres_K[j][0]] = corres_K2[corres_K[j][0]][0];
            }
            j_to_i_multi_flann[j] = corres_K[j][0];
          }
        }
      });

      matched_pairs.reserve(nPti);
      for (ssize_t j = 0; j < nPtj; j++) {
        int ji = j_to_i_multi_flann[j];
        if (ji != -1 && j == i_to_j_multi_flann[ji]) {
          float ratio = use_ratio_test ? dis_j[j][0] / dis_j[j][1] : 0.0f;
          matched_pairs.emplace_back(ji, static_cast<int>(j), ratio);
        }
      }
      const size_t num_max_corr = static_cast<size_t>(cfg.num_max_corr_);
      if (matched_pairs.size() > num_max_corr) {
        if (!use_ratio_test) throw std::runtime_error("random subset not reproduced (ratio test is on by default)");
        std::sort(matched_pairs.begin(), matched_pairs.end(),
                  [](const auto &a, const auto &b) { return std::get<2>(a) < std::get<2>(b); });
        matched_pairs.resize(num_max_corr);
      }
      std::vector<std::pair<int, int>> cross;  // (i index, j index)
      cross.reserve(matched_pairs.size());
      for (const auto &m : matched_pairs) cross.emplace_back(std::get<0>(m), std::get<1>(m));
      q2 = Clock::now();

      // ROBIN max-core pruning (ROBINMatching::applyOutlierPruning, robin_mode "max_core")
      const auto r0 = Clock::now();
      if (!cross.empty()) {
        const size_t ncorr = cross.size();
        Eigen::Matrix<double, 3, Eigen::Dynamic> src_robin(3, ncorr);
        Eigen::Matrix<double, 3, Eigen::Dynamic> tgt_robin(3, ncorr);
#pragma omp parallel for
        for (size_t i = 0; i < ncorr; ++i) {
          src_robin.col(i) = (*P[fi])[cross[i].first].cast<double>();
          tgt_robin.col(i) = (*P[fj])[cross[i].second].cast<double>();
        }
        robin::IGraph *g = robin::Make3dRegInvGraph(src_robin, tgt_robin, cfg.robin_noise_bound_);
        const auto filtered = robin::FindInlierStructure(g, robin::InlierGraphStructure::MAX_CORE);
        delete g;  // the library leaks the graph; freeing it changes nothing else
        for (size_t i = 0; i < filtered.size(); ++i) {
          const auto &c = cross[filtered[i]];
          if (swapped)
            corres.emplace_back(c.second, c.first);
          else
            corres.emplace_back(c.first, c.second);
        }
      }
      t_reject = sec(r0, Clock::now());
    }
    const auto q3 = Clock::now();

    // KISSMatcher::estimate -> solve
    const size_t M = corres.size();
    Eigen::Matrix<double, 3, Eigen::Dynamic> src_m(3, M), tgt_m(3, M);
    for (size_t m = 0; m < M; ++m) {
      src_m.col(m) << src_keypoints[corres[m].first].cast<double>();
      tgt_m.col(m) << tgt_keypoints[corres[m].second].cast<double>();
    }
    RegistrationSolution sol;
    if (M < 2) {
      sol = solver->getSolution();  // invalid, identity
    } else {
      solver = makeSolver(cfg);
      solver->solve(src_m, tgt_m);
      sol = solver->getSolution();
    }
    const auto q4 = Clock::now();
    const size_t n_rot = solver->getRotationInliers().size();
    const size_t n_fin = solver->getTranslationInliers().size();
    const Eigen::Matrix3d &R = sol.rotation;
    const Eigen::Vector3d &t = sol.translation;
    std::printf("RESULT %d %zu %zu %.12g %.12g %.12g %.12g %.12g %.12g %.12g %.12g %.12g %.12g %.12g %.12g "
                "%.6f %.6f %.6f %.6f %.6f\n",
                sol.valid ? 1 : 0, n_fin, n_rot, R(0, 0), R(0, 1), R(0, 2), R(1, 0), R(1, 1), R(1, 2), R(2, 0),
                R(2, 1), R(2, 2), t(0), t(1), t(2), sec(q0, q1), sec(q1, q2), t_reject, sec(q3, q4), sec(q0, q4));
    std::fflush(stdout);
  }
  return 0;
}
