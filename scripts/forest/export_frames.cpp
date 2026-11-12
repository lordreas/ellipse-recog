// Export the tree observations that TreeLoc++ uses, frame by frame, after its own frame preparation
// (tree selection, neighbour augmentation, stem-axis levelling). Links the unchanged TreeLoc++ library.
//
// Usage: export_frames <config.yaml> <dataset_root> <out_dir>
// Writes <out_dir>/frames.csv (index, trajectory pose, alignment transform) and <out_dir>/trees.csv
// (frame, x, y, z, dbh, reconstructed, score, number_clusters; positions in the levelled frame, i.e.
// p_levelled = A * p_body, A = alignment transform of the frame).
//
// Build (see scripts/forest/build_export.sh):
//   g++ -O2 -std=c++17 -I<treeloc++>/include -I/usr/include/eigen3 export_frames.cpp <build>/libtreelocpp.a
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>

#include "treelocpp/config.h"
#include "treelocpp/descriptors.h"

int main(int argc, char** argv) {
    if (argc != 4) {
        std::cerr << "usage: export_frames <config.yaml> <dataset_root> <out_dir>\n";
        return 1;
    }
    treelocpp::Config config;
    std::string error;
    if (!treelocpp::LoadConfig(argv[1], config, &error)) {
        std::cerr << error << "\n";
        return 1;
    }
    const std::filesystem::path root = argv[2];
    const std::filesystem::path out = argv[3];
    std::filesystem::create_directories(out);
    const treelocpp::Dataset ds = treelocpp::LoadDataset(root, config, config.neighbor_past_only);

    std::ofstream f(out / "frames.csv");
    std::ofstream t(out / "trees.csv");
    f << std::setprecision(12);
    t << std::setprecision(10);
    f << "index,stamp,x,y,z,qx,qy,qz,qw";
    for (int r = 0; r < 4; ++r)
        for (int c = 0; c < 4; ++c) f << ",a" << r << c;
    f << "\n";
    t << "frame,x,y,z,dbh,reconstructed,score,number_clusters\n";
    for (const auto& fr : ds.frames) {
        const auto& p = fr.pose;
        f << fr.index << "," << p.stamp << "," << p.x << "," << p.y << "," << p.z << "," << p.qx << ","
          << p.qy << "," << p.qz << "," << p.qw;
        for (int r = 0; r < 4; ++r)
            for (int c = 0; c < 4; ++c) f << "," << fr.alignment_transform(r, c);
        f << "\n";
        for (const auto& tr : fr.trees) {
            t << fr.index << "," << tr.x << "," << tr.y << "," << tr.z << "," << tr.dbh << ","
              << tr.reconstructed << "," << tr.score << "," << tr.number_clusters << "\n";
        }
    }
    std::cout << "frames " << ds.frames.size() << " (trajectory " << ds.trajectory.size() << ")\n";
    return 0;
}
