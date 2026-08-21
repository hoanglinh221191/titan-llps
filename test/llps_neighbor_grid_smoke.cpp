#include "titan_llps.h"

#include <iostream>
#include <vector>

static bool run_case(TitanLLPS &llps, const std::vector<float> &pos_nm,
                     float bx, float by, float bz) {
  std::vector<std::pair<int, int>> contacts;
  llps.debug_build_contacts(pos_nm, bx, by, bz, contacts);
  return contacts.size() == 1 && contacts[0].first == 0 &&
         contacts[0].second == 1;
}

int main() {
  const std::vector<int> chain_start{0, 2};
  const std::vector<int> chain_len{2, 2};
  TitanLLPS periodic(2, chain_start, chain_len, 0.7f, 0.5f, 1, false, 0.5f);
  TitanLLPS non_periodic(2, chain_start, chain_len, 0.7f, 0.5f, 1, false,
                         0.5f);

  const std::vector<float> pos_nm{
      0.00f, 0.00f, 0.00f, 0.20f, 0.00f, 0.00f,
      0.25f, 0.00f, 0.00f, 1.00f, 0.00f, 0.00f};

  if (!run_case(periodic, pos_nm, 5.0f, 5.0f, 5.0f)) {
    std::cerr << "periodic neighbor smoke failed\n";
    return 1;
  }
  if (!run_case(periodic, pos_nm, 5.0f, 5.0f, 5.0f)) {
    std::cerr << "periodic rerun smoke failed\n";
    return 1;
  }
  if (!run_case(non_periodic, pos_nm, 0.0f, 0.0f, 0.0f)) {
    std::cerr << "non-periodic neighbor smoke failed\n";
    return 1;
  }

  std::cout << "llps_neighbor_grid_smoke PASS\n";
  return 0;
}
