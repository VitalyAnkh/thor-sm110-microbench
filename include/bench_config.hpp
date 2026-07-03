#pragma once

#include <cstdlib>
#include <string>

namespace thor {

struct BenchConfig {
  int reps = 100;
  int payload_instructions = 1024;
  std::string output;
  std::string arch = "sm_110";
};

inline BenchConfig parse_common_args(int argc, char** argv) {
  BenchConfig config;
  for (int i = 1; i < argc; ++i) {
    std::string arg = argv[i];
    if (arg == "--reps" && i + 1 < argc) {
      config.reps = std::atoi(argv[++i]);
    } else if (arg == "--payload" && i + 1 < argc) {
      config.payload_instructions = std::atoi(argv[++i]);
    } else if (arg == "--output" && i + 1 < argc) {
      config.output = argv[++i];
    } else if (arg == "--arch" && i + 1 < argc) {
      config.arch = argv[++i];
    }
  }
  if (config.reps < 1) {
    config.reps = 1;
  }
  if (config.payload_instructions < 1) {
    config.payload_instructions = 1;
  }
  return config;
}

}  // namespace thor
