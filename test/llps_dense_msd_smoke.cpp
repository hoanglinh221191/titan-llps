#define TITAN_LLPS_TESTING 1

#include "titan_executor.h"
#include "titan_llps_cluster.h"

#include <cmath>
#include <iostream>

namespace {

bool near(double lhs, double rhs, double tol = 1e-6) {
  return std::fabs(lhs - rhs) <= tol;
}

} // namespace

int main() {
  TitanLLPSCluster cluster;
  cluster.debug_seed_dense_msd(
      5, 4, 0.1, 0.4, {0.0, 5.0, 8.0, 11.0, 14.0}, {0, 10, 10, 10, 10},
      {0.0, 1.0, 2.0, 3.0, 4.0}, {0, 10, 10, 10, 10},
      {0.0, 2.0, 3.2, 4.4, 5.6}, {0, 8, 8, 8, 8}, {0.0, 0.8, 1.6, 2.4, 3.2},
      {0, 8, 8, 8, 8});

  TitanExecutor executor(4);
  cluster.debug_finalize_dense_msd(executor);
  const auto &result = cluster.dense_msd();

  if (result.lag_ns.size() != 5 || result.protein_msd_nm2.size() != 5 ||
      result.rna_msd_nm2.size() != 5) {
    std::cerr << "unexpected MSD result sizes\n";
    return 1;
  }
  if (!near(result.lag_ns[1], 0.1) || !near(result.lag_ns[2], 0.2) ||
      !near(result.lag_ns[3], 0.3) || !near(result.lag_ns[4], 0.4)) {
    std::cerr << "lag times mismatch\n";
    return 1;
  }
  if (!near(result.protein_msd_nm2[1], 0.5) ||
      !near(result.protein_msd_nm2[4], 1.4) ||
      !near(result.rna_msd_nm2[1], 0.25) ||
      !near(result.rna_msd_nm2[4], 0.7)) {
    std::cerr << "MSD averages mismatch\n";
    return 1;
  }
  if (result.protein_counts[4] != 10 || result.rna_counts[4] != 8) {
    std::cerr << "MSD counts mismatch\n";
    return 1;
  }
  if (!near(result.protein_fit_start_ns, 0.1) ||
      !near(result.protein_fit_end_ns, 0.4) ||
      !near(result.rna_fit_start_ns, 0.1) ||
      !near(result.rna_fit_end_ns, 0.4)) {
    std::cerr << "fit window mismatch\n";
    return 1;
  }
  if (!near(result.protein_diffusion_nm2_per_ns, 0.5, 1e-5) ||
      !near(result.rna_diffusion_nm2_per_ns, 0.25, 1e-5)) {
    std::cerr << "diffusion mismatch\n";
    return 1;
  }

  std::cout << "llps_dense_msd_smoke PASS\n";
  return 0;
}
