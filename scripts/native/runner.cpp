#include <chrono>
#include <functional>
#include <map>
#include <sstream>
#include <fstream>
#include <iomanip>
#include <sys/resource.h>
#include <tbb/global_control.h>
#ifdef USE_BTC
#include "include/btc.h"
using Manager=BtcDescManager; using Desc=BTC;
#else
#include "include/STDesc.h"
using Manager=STDescManager; using Desc=STDesc;
#endif
using Clock=std::chrono::steady_clock;
using Cloud=pcl::PointCloud<pcl::PointXYZI>;
Cloud::Ptr read_cloud(const std::string& path) {
  auto cloud=Cloud::Ptr(new Cloud); std::ifstream f(path);
  float x,y,z,r,g,b;
  while(f>>x>>y>>z>>r>>g>>b) {pcl::PointXYZI p; p.x=x;p.y=y;p.z=z;p.intensity=255*(r+g+b)/3;cloud->push_back(p);}
  if(cloud->empty()) throw std::runtime_error("Empty cloud "+path);
  return cloud;
}
void generate(Manager& m,Cloud::Ptr& c,int id,std::vector<Desc>& d) {
#ifdef USE_BTC
  m.GenerateBtcDescs(c,id,d);
#else
  m.GenerateSTDescs(c,d);
#endif
}
void add(Manager& m,const std::vector<Desc>& d) {
#ifdef USE_BTC
 m.AddBtcDescs(d);
#else
 m.AddSTDescs(d);
#endif
}

// ---- serve mode (Boreas evaluation) ---------------------------------------------------
// runner serve <map_list> <config_file>
//   map_list: one binary cloud per line (float32 x y z intensity), database ids in order
//   config_file: "name value" lines setting ConfigSetting fields
// stdin: "<query_cloud_path> <plane_icp 0|1>" per line
// stdout: "READY <keyframes> <descriptors> <build_s>" once, then per query
//         "RESULT <candidate> <score> <tx> <ty> <tz> <r00> ... <r22> <elapsed_s> <descriptors>"
//         with R * p_query + t = p_candidate.
Cloud::Ptr read_bin(const std::string& path) {
  auto cloud=Cloud::Ptr(new Cloud); std::ifstream f(path,std::ios::binary);
  float v[4];
  while(f.read(reinterpret_cast<char*>(v),sizeof(v))) {pcl::PointXYZI p; p.x=v[0];p.y=v[1];p.z=v[2];p.intensity=v[3];cloud->push_back(p);}
  if(cloud->empty()) throw std::runtime_error("Empty cloud "+path);
  return cloud;
}
void apply_config(ConfigSetting& cfg,const std::string& path) {
  std::map<std::string,std::function<void(double)>> set={
#define F(name) {#name,[&](double v){cfg.name##_=v;}}
   F(plane_merge_normal_thre),F(plane_merge_dis_thre),F(plane_detection_thre),F(voxel_size),F(voxel_init_num),
   F(proj_image_resolution),F(proj_dis_min),F(proj_dis_max),F(descriptor_near_num),F(descriptor_min_len),
   F(descriptor_max_len),F(skip_near_num),F(candidate_num),F(rough_dis_threshold),F(icp_threshold),
   F(normal_threshold),F(dis_threshold),
#ifdef USE_BTC
   F(useful_corner_num),F(proj_plane_num),F(proj_image_high_inc),F(summary_min_thre),F(line_filter_enable),
   F(similarity_threshold),
#else
   F(maximum_corner_num),F(corner_thre),F(vertex_diff_threshold),F(non_max_suppression_radius),F(std_side_resolution),
#endif
#undef F
  };
#ifdef USE_BTC
  set["max_constrait_dis"]=[&](double v){cfg.non_max_suppression_radius_=v;};
  set["triangle_resolution"]=[&](double v){cfg.std_side_resolution_=v;};
#endif
  std::ifstream f(path); std::string name; double value;
  while(f>>name>>value) {
    auto it=set.find(name);
    if(it==set.end()) throw std::runtime_error("unknown config field "+name);
    it->second(value);
  }
}
int serve(int argc,char**argv) {
  if(argc!=4){std::cerr<<"runner serve map_list config\n";return 2;}
  tbb::global_control threads(tbb::global_control::max_allowed_parallelism,1);
  ConfigSetting cfg{}; apply_config(cfg,argv[3]);
  Manager manager(cfg); std::string path; std::ifstream maps(argv[2]); int id=0; size_t records=0;
  auto build_start=Clock::now();
  while(std::getline(maps,path)){if(path.empty())continue;auto cloud=read_bin(path);std::vector<Desc>d;
   generate(manager,cloud,id,d); records+=d.size(); add(manager,d); ++id;}
  double build=std::chrono::duration<double>(Clock::now()-build_start).count();
  std::cout<<std::setprecision(12)<<"READY "<<id<<" "<<records<<" "<<build<<std::endl;
  std::string line;
  while(std::getline(std::cin,line)){
   if(line.empty())continue;
   std::istringstream in(line); int plane_icp=0; in>>path>>plane_icp;
   auto cloud=read_bin(path); std::vector<Desc>d;
   auto start=Clock::now(); generate(manager,cloud,id,d);
   std::pair<int,double> result{-1,0};std::pair<Eigen::Vector3d,Eigen::Matrix3d> pose{Eigen::Vector3d::Zero(),Eigen::Matrix3d::Identity()};
   std::vector<std::pair<Desc,Desc>> pairs; manager.SearchLoop(d,result,pose,pairs);
   if(plane_icp && result.first>=0 && manager.plane_cloud_vec_.back()->size()>=3 && manager.plane_cloud_vec_[result.first]->size()>=3)
     manager.PlaneGeomrtricIcp(manager.plane_cloud_vec_.back(),manager.plane_cloud_vec_[result.first],pose);
   double elapsed=std::chrono::duration<double>(Clock::now()-start).count();
   std::cout<<"RESULT "<<result.first<<" "<<result.second;
   for(int i=0;i<3;i++)std::cout<<" "<<pose.first[i];
   for(int i=0;i<3;i++)for(int j=0;j<3;j++)std::cout<<" "<<pose.second(i,j);
   std::cout<<" "<<elapsed<<" "<<d.size()<<std::endl;
   manager.plane_cloud_vec_.resize(id);
#ifdef USE_BTC
   manager.history_binary_list_.resize(id);
#else
   manager.corner_cloud_vec_.resize(id);
#endif
  }
  return 0;
}

// ---- online mode (loop closure, docs/lidar_benchmarks.md part A) ----------------------
// runner online <config_file>
// stdin: "<key_frame_cloud_path> <plane_icp 0|1> [skip]" per key frame, in walk order. Each key frame is described,
// searched against the database of the earlier key frames (upstream rule: frame-id difference above
// skip_near_num; the optional third value sets skip_near_num for this key frame, for an exclusion by time),
// answered, and then added to the database (the upstream online loop of the STD / BTC demos).
// stdout: "READY" once, then per key frame "RESULT ..." as in serve mode.
int online(int argc,char**argv) {
  if(argc!=3){std::cerr<<"runner online config\n";return 2;}
  tbb::global_control threads(tbb::global_control::max_allowed_parallelism,1);
  ConfigSetting cfg{}; apply_config(cfg,argv[2]);
  Manager manager(cfg); int id=0; std::string line,path;
  std::cout<<"READY"<<std::endl;
  while(std::getline(std::cin,line)){
   if(line.empty())continue;
   std::istringstream in(line); int plane_icp=0; in>>path>>plane_icp;
   int skip; if(in>>skip) manager.config_setting_.skip_near_num_=skip;
   auto cloud=read_bin(path); std::vector<Desc>d;
   auto start=Clock::now(); generate(manager,cloud,id,d);
   std::pair<int,double> result{-1,0};std::pair<Eigen::Vector3d,Eigen::Matrix3d> pose{Eigen::Vector3d::Zero(),Eigen::Matrix3d::Identity()};
   std::vector<std::pair<Desc,Desc>> pairs;
   if(id>0) manager.SearchLoop(d,result,pose,pairs);
   if(plane_icp && result.first>=0 && manager.plane_cloud_vec_.back()->size()>=3 && manager.plane_cloud_vec_[result.first]->size()>=3)
     manager.PlaneGeomrtricIcp(manager.plane_cloud_vec_.back(),manager.plane_cloud_vec_[result.first],pose);
   double elapsed=std::chrono::duration<double>(Clock::now()-start).count();
   std::cout<<std::setprecision(12)<<"RESULT "<<result.first<<" "<<result.second;
   for(int i=0;i<3;i++)std::cout<<" "<<pose.first[i];
   for(int i=0;i<3;i++)for(int j=0;j<3;j++)std::cout<<" "<<pose.second(i,j);
   std::cout<<" "<<elapsed<<" "<<d.size()<<std::endl;
   add(manager,d); ++id;
  }
  return 0;
}

int main(int argc,char**argv) {
 if(argc>1 && std::string(argv[1])=="serve") return serve(argc,argv);
 if(argc>1 && std::string(argv[1])=="online") return online(argc,argv);
 if(argc!=4){std::cerr<<"runner map_list query_list output_csv\n";return 2;}
 tbb::global_control threads(tbb::global_control::max_allowed_parallelism,1);
 ConfigSetting cfg{};
 cfg.plane_merge_normal_thre_=.1;cfg.plane_merge_dis_thre_=.3;
 cfg.voxel_size_=.8;cfg.voxel_init_num_=5;cfg.plane_detection_thre_=.015;
 cfg.proj_image_resolution_=.25;cfg.proj_dis_min_=-1;cfg.proj_dis_max_=4;
 cfg.descriptor_near_num_=10;cfg.descriptor_min_len_=.5;cfg.descriptor_max_len_=10;
 cfg.non_max_suppression_radius_=.5;cfg.std_side_resolution_=.2;
 cfg.skip_near_num_=0;cfg.candidate_num_=50;cfg.rough_dis_threshold_=.05;
 cfg.icp_threshold_=0;cfg.normal_threshold_=.2;cfg.dis_threshold_=.4;
#ifdef USE_BTC
 cfg.useful_corner_num_=100;cfg.proj_plane_num_=2;cfg.proj_image_high_inc_=.2;
 cfg.summary_min_thre_=3;cfg.similarity_threshold_=.6;
#else
 cfg.maximum_corner_num_=100;cfg.corner_thre_=3;cfg.vertex_diff_threshold_=.6;
#endif
 Manager manager(cfg); std::string path; std::ifstream maps(argv[1]);int id=0;size_t records=0;
 auto build_start=Clock::now();
 while(std::getline(maps,path)){if(path.empty())continue;auto cloud=read_cloud(path);std::vector<Desc>d;
  generate(manager,cloud,id,d); records+=d.size();add(manager,d);++id;}
 double build=std::chrono::duration<double>(Clock::now()-build_start).count();
 std::ofstream out(argv[3]);out<<std::setprecision(12);
 out<<"query,elapsed_s,descriptor_count,plane_count,candidate,score,tx,ty,tz,r00,r01,r02,r10,r11,r12,r20,r21,r22,build_s,map_descriptors,peak_rss_kb\n";
 std::ifstream queries(argv[2]);int qid=0;
 while(std::getline(queries,path)){if(path.empty())continue;auto cloud=read_cloud(path);std::vector<Desc>d;
  auto start=Clock::now();generate(manager,cloud,id,d);
  std::pair<int,double> result{-1,0};std::pair<Eigen::Vector3d,Eigen::Matrix3d> pose{Eigen::Vector3d::Zero(),Eigen::Matrix3d::Identity()};
  std::vector<std::pair<Desc,Desc>> pairs;manager.SearchLoop(d,result,pose,pairs);
  if(result.first>=0 && manager.plane_cloud_vec_.back()->size()>=3 && manager.plane_cloud_vec_[result.first]->size()>=3)
    manager.PlaneGeomrtricIcp(manager.plane_cloud_vec_.back(),manager.plane_cloud_vec_[result.first],pose);
  double elapsed=std::chrono::duration<double>(Clock::now()-start).count();struct rusage usage;getrusage(RUSAGE_SELF,&usage);
  out<<qid++<<","<<elapsed<<","<<d.size()<<","<<manager.plane_cloud_vec_.back()->size()<<","<<result.first<<","<<result.second;
  for(int i=0;i<3;i++)out<<","<<pose.first[i];for(int i=0;i<3;i++)for(int j=0;j<3;j++)out<<","<<pose.second(i,j);
  out<<","<<build<<","<<records<<","<<usage.ru_maxrss<<"\n";out.flush();
  manager.plane_cloud_vec_.resize(id);
#ifdef USE_BTC
  manager.history_binary_list_.resize(id);
#else
  manager.corner_cloud_vec_.resize(id);
#endif
 }
}
