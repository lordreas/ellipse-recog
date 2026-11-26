// Native parts of the SegMatch baseline (src/ellipse_recog/methods/segmatch.py), called through ctypes.
//
// Two components are library code that the released SegMatch used, so they run here unchanged:
// - the random forest: OpenCV ml RTrees (SegMatch 2016-2017 used CvRTrees of OpenCV 2, whose successor this is;
//   the class probability is the share of trees that vote "match", as CvRTrees::predict_prob);
// - the geometric verification: pcl::GeometricConsistencyGrouping with its RANSAC rejector, called as in
//   segmatch/src/segmatch.cpp (SegMatch::filterMatches, commit 3bdff9f, 2017): correspondence i joins centroid i of
//   the query and centroid i of the map, its distance is 1 - match probability, consensus size, then the largest
//   cluster.
//
// Build: scripts/native/build_segmatch.sh (g++, system PCL 1.14 and OpenCV 4.6; no ROS).
#include <cstring>
#include <memory>
#include <vector>

#include <opencv2/core.hpp>
#include <opencv2/ml.hpp>
#include <pcl/console/print.h>
#include <pcl/correspondence.h>
#include <pcl/point_cloud.h>
#include <pcl/point_types.h>
#include <pcl/recognition/cg/geometric_consistency.h>

namespace {
struct Forest {
  cv::Ptr<cv::ml::RTrees> rt;
  int ntrees = 0;
};
}  // namespace

extern "C" {

void* sm_rf_train(const float* X, const int* y, int n, int d, int ntrees, int max_depth, int min_sample,
                  int nactive, unsigned long long seed) {
  cv::theRNG().state = seed;
  cv::Mat samples(n, d, CV_32F, const_cast<float*>(X));
  cv::Mat labels(n, 1, CV_32S, const_cast<int*>(y));
  auto data = cv::ml::TrainData::create(samples, cv::ml::ROW_SAMPLE, labels);
  auto rt = cv::ml::RTrees::create();
  rt->setMaxDepth(max_depth);
  rt->setMinSampleCount(min_sample);
  rt->setRegressionAccuracy(0.f);
  rt->setUseSurrogates(false);
  rt->setMaxCategories(10);
  rt->setCalculateVarImportance(false);
  rt->setActiveVarCount(nactive);
  rt->setTermCriteria(cv::TermCriteria(cv::TermCriteria::MAX_ITER, ntrees, 0.0));
  rt->train(data);
  auto* f = new Forest();
  f->rt = rt;
  f->ntrees = static_cast<int>(rt->getRoots().size());
  return f;
}

int sm_rf_ntrees(void* h) { return static_cast<Forest*>(h)->ntrees; }

int sm_rf_save(void* h, const char* path) {
  static_cast<Forest*>(h)->rt->save(path);
  return 0;
}

void* sm_rf_load(const char* path) {
  auto rt = cv::Algorithm::load<cv::ml::RTrees>(path);
  if (rt.empty()) return nullptr;
  auto* f = new Forest();
  f->rt = rt;
  f->ntrees = static_cast<int>(rt->getRoots().size());
  return f;
}

// prob[i] = share of the trees that vote for label 1.
void sm_rf_predict(void* h, const float* X, int n, int d, float* prob) {
  auto* f = static_cast<Forest*>(h);
  if (n == 0) return;
  cv::Mat samples(n, d, CV_32F, const_cast<float*>(X));
  cv::Mat votes;
  f->rt->getVotes(samples, votes, 0);   // row 0: class labels; row i + 1: votes of sample i per class
  int col1 = -1;
  for (int c = 0; c < votes.cols; ++c)
    if (votes.at<int>(0, c) == 1) col1 = c;
  for (int i = 0; i < n; ++i) {
    int total = 0;
    for (int c = 0; c < votes.cols; ++c) total += votes.at<int>(i + 1, c);
    prob[i] = (col1 < 0 || total == 0) ? 0.f : float(votes.at<int>(i + 1, col1)) / float(total);
  }
}

void sm_rf_free(void* h) { delete static_cast<Forest*>(h); }

// pcl::GeometricConsistencyGrouping on n correspondences (src[i] <-> tgt[i], distance 1 - conf[i]).
// Output: cluster[i] = index of the cluster that keeps correspondence i after the RANSAC rejector, else -1;
// sizes[k] and transforms[16 k .. 16 k + 15] (row-major, maps src to tgt) for k < returned count (at most
// max_clusters).
int sm_gc(const float* src, const float* tgt, const float* conf, int n, float gc_size, int gc_threshold,
          int* cluster, int* sizes, float* transforms, int max_clusters) {
  static bool quiet = (pcl::console::setVerbosityLevel(pcl::console::L_ALWAYS), true);  // RANSAC failures are expected
  (void)quiet;
  for (int i = 0; i < n; ++i) cluster[i] = -1;
  if (n == 0) return 0;
  pcl::PointCloud<pcl::PointXYZ>::Ptr a(new pcl::PointCloud<pcl::PointXYZ>());
  pcl::PointCloud<pcl::PointXYZ>::Ptr b(new pcl::PointCloud<pcl::PointXYZ>());
  pcl::CorrespondencesPtr corr(new pcl::Correspondences());
  a->resize(n);
  b->resize(n);
  for (int i = 0; i < n; ++i) {
    (*a)[i].x = src[3 * i]; (*a)[i].y = src[3 * i + 1]; (*a)[i].z = src[3 * i + 2];
    (*b)[i].x = tgt[3 * i]; (*b)[i].y = tgt[3 * i + 1]; (*b)[i].z = tgt[3 * i + 2];
    corr->push_back(pcl::Correspondence(i, i, 1.0f - conf[i]));
  }
  std::vector<Eigen::Matrix4f, Eigen::aligned_allocator<Eigen::Matrix4f>> T;
  std::vector<pcl::Correspondences> clustered;
  pcl::GeometricConsistencyGrouping<pcl::PointXYZ, pcl::PointXYZ> gc;
  gc.setGCSize(gc_size);
  gc.setGCThreshold(gc_threshold);
  gc.setInputCloud(a);
  gc.setSceneCloud(b);
  gc.setModelSceneCorrespondences(corr);
  gc.recognize(T, clustered);
  int k_out = 0;
  for (size_t k = 0; k < clustered.size() && k_out < max_clusters; ++k, ++k_out) {
    sizes[k_out] = static_cast<int>(clustered[k].size());
    for (const auto& c : clustered[k]) cluster[c.index_query] = k_out;
    for (int r = 0; r < 4; ++r)
      for (int col = 0; col < 4; ++col) transforms[16 * k_out + 4 * r + col] = T[k](r, col);
  }
  return k_out;
}

}  // extern "C"
